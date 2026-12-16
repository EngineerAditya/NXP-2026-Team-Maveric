# Copyright 2024-2026 NXP
# Copyright 2016 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ---------------------------------------------------------------------------
# Lane perception for the B3RB buggy.
#
# Pipeline: detect tape in the camera image, follow visible borders upward,
# convert the selected image points to ground coordinates, and fit a metric
# centreline for the existing BezierTrajectory and lane outputs.
# ---------------------------------------------------------------------------
import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, CameraInfo
from std_msgs.msg import Float32, Bool, String
from synapse_msgs.msg import BezierTrajectory, BezierCurve
from b3rb_ros_line_follower.b3rb_ros_parking import find_cones, cones_to_msg

QOS_PROFILE_DEFAULT = 10
# Process the newest camera frame instead of working through an old frame
# backlog when image processing momentarily takes longer than a frame period.
QOS_LATEST = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)
# Latched QoS for /turn_intent so the one-shot intent survives publisher/
# subscriber startup ordering; must match the controller's publisher QoS.
QOS_LATCHED = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
# Fallback camera intrinsics, used only until the first /camera/camera_info.
DEFAULT_FX = 277.19135284
DEFAULT_FY = 277.19135284
DEFAULT_CX = 160.0
DEFAULT_CY = 120.0
# Camera-relative ground-distance window for lane tracking (metres).
D_NEAR = 0.45
D_FAR  = 1.20
# Forward distances (m) at which the centreline is sampled for the output curve.
# Keeping this horizon local prevents a turn seen at the far end of the camera
# image from pulling the rover into the turn before it reaches the corner.
SAMPLE_D = (0.50, 0.58, 0.68)


class EdgeVectorsPublisher(Node):
    def __init__(self):
        super().__init__('edge_vectors_publisher')
        # Tunable parameters.
        self.declare_parameter('camera_height_m', 0.151)
        self.declare_parameter('camera_pitch_deg', 0.0)    # positive is tilted down from horizontal
        self.declare_parameter('camera_x_m', 0.189)        # camera optical centre ahead of base_link
        self.declare_parameter('dark_thresh', 50)          # absolute darkness used only for the solid-obstacle check (0-255)
        self.declare_parameter('tape_color', 'black')      # 'black' or 'red', tape_max_grey
        self.declare_parameter('black_max_value', 130)     # HSV value ceiling for black tape (0-255)
        self.declare_parameter('red_hue_width', 10)        # hue distance from red at 0/179 (OpenCV HSV)
        self.declare_parameter('red_min_saturation', 80)   # reject white/grey pixels (0-255)
        self.declare_parameter('red_min_value', 40)        # reject pixels too dark for reliable hue (0-255)
        self.declare_parameter('local_contrast_thresh', 10) # minimum local background-minus-value contrast for black tape
        self.declare_parameter('local_window_px', 25)      # horizontal neighbourhood used to estimate the local road brightness
        self.declare_parameter('tape_close_rows', 5)       # bridge short vertical gaps in detected tape without joining the two borders
        if self.get_parameter('tape_color').value not in ('black', 'red'):
            raise ValueError("tape_color must be 'black' or 'red'")
        self.declare_parameter('line_buffer_px', 4)        # horizontal virtual buffer radius in camera pixels
        self.declare_parameter('alpha_poly', 0.50)         # centreline EMA weight for the newest frame (0 = frozen, 1 = no smoothing); raised to reduce turn lag
        # Exactly three near-to-far centreline samples used to form the output
        # Bezier curve.  The default ends at 0.68 m so the rover follows the
        # immediate road rather than committing to a turn at the far FOV edge.
        self.declare_parameter('trajectory_sample_distances_m', list(SAMPLE_D))
        self.declare_parameter('min_track_rows', 8)        # minimum tracked rows required to accept a fit
        self.declare_parameter('obstacle_min_width_px', 2.5) # corridor narrower than this (image px) is blocked
        self.declare_parameter('intersection_width_factor', 1.9)  # width-ratio junction threshold (reserved for tuning)
        self.declare_parameter('intersection_confirm', 3)  # consecutive open-road frames before the intersection flag latches; each frame of hysteresis is ~10-17 cm at 1.7 m/s
        self.declare_parameter('default_turn_intent', 'straight')  # branch preference at junctions until /turn_intent overrides it
        self.turn_intent = self.get_parameter('default_turn_intent').value
        self.declare_parameter('intersection_bias_frac', 0.12)  # how far off-center (0-0.5) to pull the corridor walk in open rows
        self.declare_parameter('intersection_turn_offset', 0.04) # lateral sample shift (m) into turn branch at junctions
        self.declare_parameter('open_row_streak_min', 2)        # consecutive open rows required before the bias engages, walking upward
        # Some tight turns put the outer tape border outside the camera FOV.
        # In that case follow the border that remains visible at a known lateral
        # offset instead of treating the FOV edge as the second lane border.
        self.declare_parameter('single_border_follow_enabled', True)
        self.declare_parameter('single_border_offset_m', 0.2725)  # fallback tape centre to desired lane centre (272.5 mm)
        # Camera intrinsics are updated from camera_info when available.
        self.fx, self.fy = DEFAULT_FX, DEFAULT_FY
        self.cx, self.cy = DEFAULT_CX, DEFAULT_CY
        self._observed_lane_width_m = None
        # Temporal state.
        self.ema_fit = None            # EMA-smoothed centreline polynomial
        self._intersection_count = 0   # hysteresis counter for the intersection flag
        # Subscriptions.
        self.create_subscription(CompressedImage, '/camera/image_raw/compressed',
                                 self.camera_image_callback, QOS_LATEST)
        self.create_subscription(CameraInfo, '/camera/camera_info',
                                 self.camera_info_callback, QOS_PROFILE_DEFAULT)
        self.create_subscription(String, '/turn_intent',
                                 self.turn_intent_callback, QOS_LATCHED)
        # Publishers consumed by the controller.
        self.pub_traj  = self.create_publisher(BezierTrajectory, '/bezier_trajectory', QOS_PROFILE_DEFAULT)
        self.pub_conf  = self.create_publisher(Float32, '/lane_confidence', QOS_PROFILE_DEFAULT)
        self.pub_inter = self.create_publisher(Bool, '/intersection_detected', QOS_PROFILE_DEFAULT)
        # Road geometry 'left|right|width|n' (m) — the zone stop's lidar reference.
        self.pub_edges = self.create_publisher(String, '/lane_edges', QOS_PROFILE_DEFAULT)
        # Parking-bay marker cones, 'fwd,lat;...' in base_link metres.  Read only
        # by the end-of-run parking machine.  It rides along here because this
        # node already has the decoded frame, so it costs one colour threshold
        # rather than a second JPEG decode, and because the competition harness
        # launches only vectors/detect/qr_detect/runner — a detector of its own
        # would simply never be started.
        self.pub_park_cones = self.create_publisher(String, '/parking_cones', QOS_PROFILE_DEFAULT)
        # Debug publishers.
        self.pub_obstacle = self.create_publisher(Float32, '/debug/obstacle_distance', QOS_PROFILE_DEFAULT)
        self.pub_curv     = self.create_publisher(Float32, '/debug/lane_curvature', QOS_PROFILE_DEFAULT)
        self.pub_head     = self.create_publisher(Float32, '/debug/lane_heading', QOS_PROFILE_DEFAULT)
        self.pub_vector_img = self.create_publisher(CompressedImage, '/debug_images/vector_image/compressed', QOS_PROFILE_DEFAULT)
        self.pub_mask_img = self.create_publisher(CompressedImage, '/debug_images/thresh_image/compressed', QOS_PROFILE_DEFAULT)
        self.get_logger().info('EdgeVectorsPublisher (camera-image corridor tracker) ready.')

    # ------------------------------------------------------------------
    # Ground projection of selected image points
    # ------------------------------------------------------------------
    def _camera_geometry(self, image_height):
        """Ground distance and horizontal scale of each original image row."""
        height = float(self.get_parameter('camera_height_m').value)
        pitch = math.radians(float(self.get_parameter('camera_pitch_deg').value))
        sin_p, cos_p = math.sin(pitch), math.cos(pitch)
        q = (np.arange(image_height, dtype=float) - self.cy) / self.fy
        down = sin_p + q * cos_p
        forward = cos_p - q * sin_p
        distances = np.full(image_height, np.nan, dtype=float)
        px_per_m = np.full(image_height, np.nan, dtype=float)
        valid = (down > 1e-6) & (forward > 0.0)
        distances[valid] = height * forward[valid] / down[valid]
        px_per_m[valid] = self.fx * down[valid] / height
        return distances, px_per_m

    def _v_of_D(self, distance):
        height = float(self.get_parameter('camera_height_m').value)
        pitch = math.radians(float(self.get_parameter('camera_pitch_deg').value))
        q = (height * math.cos(pitch) - distance * math.sin(pitch)) / (
            distance * math.cos(pitch) + height * math.sin(pitch))
        return self.cy + self.fy * q

    def camera_info_callback(self, msg):
        """Adopt the real camera intrinsics when they arrive."""
        fx, fy, cx, cy = msg.k[0], msg.k[4], msg.k[2], msg.k[5]
        if fx <= 0.0 or fy <= 0.0:
            return
        if (abs(fx - self.fx) > 1e-3 or abs(fy - self.fy) > 1e-3 or
                abs(cx - self.cx) > 1e-3 or abs(cy - self.cy) > 1e-3):
            self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
            self.get_logger().info(f'Camera intrinsics updated: fx={fx:.1f} cx={cx:.1f} cy={cy:.1f}')

    def turn_intent_callback(self, msg):
        """Latch the requested branch direction ('left' / 'right' / 'straight').
        The intent persists until the controller publishes the next value —
        typically 'straight' after the junction is behind us — so a sign read
        long before the junction still steers the branch when we get there.
        """
        self.turn_intent = msg.data.lower().strip()

    # ------------------------------------------------------------------
    # Core perception
    # ------------------------------------------------------------------
    def _tape_mask(self, image):
        """Find selected tape directly in the camera image."""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        color = self.get_parameter('tape_color').value
        if color == 'red':
            # Red straddles the wraparound of OpenCV's 0..179 hue channel.
            hue_width = int(self.get_parameter('red_hue_width').value)
            min_s = int(self.get_parameter('red_min_saturation').value)
            min_v = int(self.get_parameter('red_min_value').value)
            low = cv2.inRange(hsv, (0, min_s, min_v), (hue_width, 255, 255))
            high = cv2.inRange(hsv, (180 - hue_width, min_s, min_v), (179, 255, 255))
            tape = (low | high) > 0
        elif color == 'black':
            # Black has no reliable hue. Keep the local contrast check on V
            # so broad dark road regions do not automatically become borders.
            value = hsv[:, :, 2]
            win = max(3, int(self.get_parameter('local_window_px').value))
            if win % 2 == 0:
                win += 1
            local_bg = cv2.morphologyEx(
                value, cv2.MORPH_CLOSE, np.ones((1, win), dtype=np.uint8))
            contrast = cv2.subtract(local_bg, value)
            tape = ((value <= int(self.get_parameter('black_max_value').value)) &
                    (contrast >= int(self.get_parameter('local_contrast_thresh').value)))
        else:
            raise ValueError("tape_color must be 'black' or 'red'")
        # Close short gaps without eroding thin tape at this camera resolution.
        close_rows = max(1, int(self.get_parameter('tape_close_rows').value))
        if close_rows > 1:
            tape = cv2.morphologyEx(
                tape.astype(np.uint8), cv2.MORPH_CLOSE,
                np.ones((close_rows, 3), dtype=np.uint8)) > 0
        return tape

    def _corridor_track(self, wall, dark, row_D, px_per_m, obstacle_dark=None):
        """Follow visible tape from near to far in original image rows."""
        if obstacle_dark is None:
            obstacle_dark = dark
        min_w = int(self.get_parameter('obstacle_min_width_px').value)
        bias_frac = float(self.get_parameter('intersection_bias_frac').value)
        open_streak_min = int(self.get_parameter('open_row_streak_min').value)
        image_h, image_w = dark.shape
        rows, centers, widths, lreal, rreal, open_rows = [], [], [], [], [], []
        measured_widths = []
        cx = int(round(self.cx))
        obstacle_D = None
        open_streak = 0
        lane_width = self._observed_lane_width_m
        last_seen_D = None
        last_seen_center = cx
        for by in range(image_h - 1, -1, -1):
            D = row_D[by]
            if not np.isfinite(D) or not D_NEAR <= D <= D_FAR:
                continue
            c = min(max(cx, 1), image_w - 2)
            wr = wall[by]
            if obstacle_dark[by, c]:
                obstacle_D = float(D)
                break
            left = np.where(wr[:c])[0]
            xl = (left[-1] + 1) if left.size else 0
            right = np.where(wr[c + 1:])[0]
            xr = (right[0] + c) if right.size else image_w - 1
            w = xr - xl
            if w < min_w:
                if obstacle_dark[by].any():
                    obstacle_D = float(D)
                break
            is_l_real = xl > 0 and bool(dark[by, xl - 1])
            is_r_real = xr < image_w - 1 and bool(dark[by, xr + 1])
            if not (is_l_real or is_r_real):
                # A short, interior loss of both borders is a possible
                # junction. Never infer a path on a blank frame or past a
                # long unseen gap.
                half_width_px = (lane_width * px_per_m[by] / 2.0
                                 if lane_width is not None else float('inf'))
                is_open = (last_seen_D is not None and D - last_seen_D <= 0.25 and
                           c - half_width_px > 6 and
                           c + half_width_px < image_w - 6)
                if is_open:
                    open_streak += 1
                    mid = last_seen_center
                    if open_streak >= open_streak_min and self.turn_intent in ('left', 'right'):
                        shift = bias_frac * lane_width * px_per_m[by]
                        mid += int(round(-shift if self.turn_intent == 'left' else shift))
                    mid = min(max(mid, 1), image_w - 2)
                    rows.append(by); centers.append(mid)
                    widths.append(int(round(2.0 * half_width_px)))
                    lreal.append(False); rreal.append(False); open_rows.append(True)
                    cx = mid
                else:
                    open_streak = 0
                continue
            last_seen_D = float(D)
            if is_l_real and is_r_real:
                width_m = w / px_per_m[by]
                if 0.10 < width_m < 1.50:
                    measured_widths.append(width_m)
                    lane_width = width_m if lane_width is None else 0.8 * lane_width + 0.2 * width_m

            # A missing border is junction evidence only if its expected
            # position would still be well inside the camera frame.
            is_open = False
            if lane_width is not None and is_l_real != is_r_real:
                width_px = lane_width * px_per_m[by]
                margin = 6
                if is_l_real:
                    is_open = xl + width_px < image_w - margin
                else:
                    is_open = xr - width_px > margin
            if is_open:
                open_streak += 1
            else:
                open_streak = 0
            mid = (xl + xr) // 2
            if (self.get_parameter('single_border_follow_enabled').value and
                    is_l_real != is_r_real):
                half_w_m = (0.5 * lane_width if lane_width is not None else
                            float(self.get_parameter('single_border_offset_m').value))
                offset_px = half_w_m * px_per_m[by]
                if is_l_real:
                    mid = int(round((xl - 1) + offset_px))
                else:
                    mid = int(round((xr + 1) - offset_px))
            if is_open and open_streak >= open_streak_min and self.turn_intent in ('left', 'right'):
                shift = bias_frac * (lane_width * px_per_m[by])
                mid += int(round(-shift if self.turn_intent == 'left' else shift))
            mid = min(max(mid, xl + 1), xr - 1)
            rows.append(by); centers.append(mid); widths.append(w)
            lreal.append(is_l_real)
            rreal.append(is_r_real)
            open_rows.append(is_open)
            cx = mid
            last_seen_center = mid
        if measured_widths:
            width = float(np.median(measured_widths))
            self._observed_lane_width_m = (width if self._observed_lane_width_m is None else
                                           0.8 * self._observed_lane_width_m + 0.2 * width)
        return rows, centers, widths, obstacle_D, lreal, rreal, open_rows

    def process_image(self, image):
        """Track in the camera image, then fit selected points in ground metres."""
        image_h = image.shape[0]
        row_D, px_per_m = self._camera_geometry(image_h)
        valid_rows = np.isfinite(row_D) & (row_D >= D_NEAR) & (row_D <= D_FAR)

        dark_raw = self._tape_mask(image)
        dark_raw &= valid_rows[:, None]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        t_dark = int(self.get_parameter('dark_thresh').value)
        obstacle_dark = (gray < t_dark) & valid_rows[:, None]
        buf_px = int(self.get_parameter('line_buffer_px').value)
        if buf_px > 0:
            kernel = np.ones((1, 2 * buf_px + 1), dtype=np.uint8)
            dark = cv2.dilate(dark_raw.astype(np.uint8), kernel) > 0
        else:
            dark = dark_raw
        rows, centers, widths, obstacle_D, lreal, rreal, open_rows = self._corridor_track(
            dark, dark, row_D, px_per_m, obstacle_dark=obstacle_dark)
        result = {'fit': None, 'samples': None, 'confidence': 0.0,
                  'intersection': False, 'obstacle_D': obstacle_D,
                  'curvature': 0.0, 'heading': 0.0, 'image': image,
                  'dark': dark, 'dark_raw': dark_raw, 'rows': rows,
                  'centers': centers, 'edges': None, 'track_D': None,
                  'fit_D': None}

        if rows:
            solid = [(by, cn, wd) for by, cn, wd, lr, rr in
                     zip(rows, centers, widths, lreal, rreal) if lr and rr]
            if len(solid) >= 4:
                sy = np.array([s[0] for s in solid], dtype=int)
                cn = np.array([s[1] for s in solid], dtype=float)
                wd = np.array([s[2] for s in solid], dtype=float)
                scale = px_per_m[sy]
                result['edges'] = (float(np.median((self.cx - (cn - wd / 2.0)) / scale)),
                                   float(np.median(((cn + wd / 2.0) - self.cx) / scale)),
                                   float(np.median(wd / scale)), len(solid))

        min_rows = int(self.get_parameter('min_track_rows').value)
        if len(rows) < min_rows or not any(l or r for l, r in zip(lreal, rreal)):
            self._intersection_count = 0
            return result
        r = np.array(rows, dtype=int)
        d = row_D[r]
        lateral = (self.cx - np.array(centers, dtype=float)) / px_per_m[r]
        result['track_D'] = (float(d.min()), float(d.max()))

        midband = ((d > D_NEAR + 0.30 * (D_FAR - D_NEAR)) &
                   (d < D_NEAR + 0.70 * (D_FAR - D_NEAR)))
        opened = np.array(open_rows, dtype=bool)
        open_frac = float(np.mean(opened[midband])) if midband.sum() >= 4 else 0.0
        confirm = int(self.get_parameter('intersection_confirm').value)
        if open_frac > 0.5:
            self._intersection_count = min(self._intersection_count + 1, confirm)
        else:
            self._intersection_count = max(0, self._intersection_count - 1)
        result['intersection'] = self._intersection_count >= confirm

        result['confidence'] = float(np.clip((d.max() - d.min()) / (D_FAR - D_NEAR), 0.0, 1.0))

        sample_d = tuple(float(D) for D in
                         self.get_parameter('trajectory_sample_distances_m').value)
        if (len(sample_d) != 3 or any(D <= D_NEAR or D >= D_FAR for D in sample_d) or
                any(b <= a for a, b in zip(sample_d, sample_d[1:]))):
            raise ValueError(
                'trajectory_sample_distances_m must contain three strictly increasing '
                f'distances between {D_NEAR:.2f} and {D_FAR:.2f} m')
        start_D = max(sample_d[0], float(d.min()))
        max_D = float(d.max())
        if obstacle_D is not None:
            max_D = min(max_D, obstacle_D - 0.05)
        end_D = min(max(sample_d[-1], start_D + sample_d[-1] - sample_d[0]), max_D)
        if end_D - start_D < 0.10:
            result['confidence'] = 0.0
            return result
        # Shift the usual sample window into the measured region when nearby
        # borders are outside the frame; never extrapolate past tracked tape.
        samples_D = start_D + (np.array(sample_d) - sample_d[0]) * (
            (end_D - start_D) / (sample_d[-1] - sample_d[0]))
        # Fit only the region needed for the commanded path. A far corner must
        # not bend the polynomial at a nearer, still-straight sample point.
        fit_lo = max(float(d.min()), start_D - 0.12)
        fit_hi = min(float(d.max()), end_D + 0.06)
        fit_sel = (d >= fit_lo) & (d <= fit_hi)
        both_borders = np.array(lreal, dtype=bool) & np.array(rreal, dtype=bool)
        if int((fit_sel & both_borders).sum()) >= min_rows:
            # Near-frame clipping can bias a single-border offset. Once both
            # borders become visible, use them to anchor the start of the fit.
            first_solid_D = float(d[fit_sel & both_borders].min())
            fit_sel &= both_borders | (d > first_solid_D)
        if int(fit_sel.sum()) < min_rows:
            result['confidence'] = 0.0
            return result
        result['fit_D'] = (float(d[fit_sel].min()), float(d[fit_sel].max()))
        fit_d, fit_lateral = d[fit_sel], lateral[fit_sel]
        weights = 1.0 + (D_FAR - fit_d) / (D_FAR - D_NEAR)
        weights *= np.where(both_borders[fit_sel], 1.0, 0.25)
        fit = np.polyfit(fit_d, fit_lateral, 2, w=weights)
        alpha = float(self.get_parameter('alpha_poly').value)
        if self.ema_fit is None:
            self.ema_fit = fit
        else:
            self.ema_fit = alpha * fit + (1.0 - alpha) * self.ema_fit
        fit = self.ema_fit
        result['fit'] = fit
        near_slope = None
        nsel = (d >= max(float(d.min()), start_D - 0.05)) & (d <= start_D + 0.12)
        if int((nsel & both_borders).sum()) >= 4:
            nsel &= both_borders
        if int(nsel.sum()) >= 4:
            near_slope = float(np.polyfit(d[nsel], lateral[nsel], 1)[0])
        a, b, cc = fit
        xf, yf, yawf = [], [], []
        camera_x = float(self.get_parameter('camera_x_m').value)
        for i, D in enumerate(samples_D):
            L = float(a * D * D + b * D + cc)
            if result['intersection']:
                turn_off = float(self.get_parameter('intersection_turn_offset').value)
                if self.turn_intent == 'left':
                    L += turn_off
                elif self.turn_intent == 'right':
                    L -= turn_off
            slope = 2.0 * a * D + b
            if i == 0 and near_slope is not None:
                slope = near_slope
            xf.append(float(camera_x + D))
            yf.append(L)
            yawf.append(math.atan(slope))
        result['samples'] = (xf, yf, yawf)
        result['heading'] = yawf[0]
        # Compute local curvature at samples_D[0], and also evaluate a preview
        # polynomial across the full tracked range (d) so the controller can
        # brake BEFORE entering a sharp turn ahead while steering stays local.
        d1 = 2.0 * a * samples_D[0] + b
        local_curv = float(2.0 * a / (1.0 + d1 * d1) ** 1.5)
        peak_curv = local_curv
        if len(d) >= min_rows and (float(d.max()) - float(d.min()) >= 0.25):
            w_prev = np.where(both_borders, 1.0, 0.35)
            a_p, b_p, _ = np.polyfit(d, lateral, 2, w=w_prev)
            for D_eval in (samples_D[0], samples_D[-1], min(float(d.max()), 0.95)):
                d1_p = 2.0 * a_p * D_eval + b_p
                k_p = float(2.0 * a_p / (1.0 + d1_p * d1_p) ** 1.5)
                if abs(k_p) > abs(peak_curv):
                    peak_curv = k_p
        result['curvature'] = peak_curv
        return result

    # ------------------------------------------------------------------
    # ROS callback
    # ------------------------------------------------------------------
    def camera_image_callback(self, message):
        """Decode a camera frame, run perception and publish the trajectory + debug topics."""
        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.get_logger().warn('image decode failed; skipping frame', throttle_duration_sec=2.0)
            return
        try:
            res = self.process_image(image)
        except Exception as e:
            self.get_logger().error(f'process_image failed: {e}', throttle_duration_sec=2.0)
            return
        self.pub_conf.publish(Float32(data=float(res['confidence'])))
        self.pub_inter.publish(Bool(data=bool(res['intersection'])))
        if res['edges'] is not None:
            l, r, w, n = res['edges']
            self.pub_edges.publish(String(data=f'{l:.3f}|{r:.3f}|{w:.3f}|{n}'))
        self.pub_obstacle.publish(Float32(data=float(res['obstacle_D'] if res['obstacle_D'] else -1.0)))
        self.pub_curv.publish(Float32(data=float(res['curvature'])))
        self.pub_head.publish(Float32(data=float(res['heading'])))
        now = self.get_clock().now()
        sec, nsec = now.seconds_nanoseconds()
        t_ns = sec * 1_000_000_000 + nsec
        traj = BezierTrajectory()
        traj.header.frame_id = 'base_link'
        traj.header.stamp = now.to_msg()
        traj.time_start = t_ns
        if res['samples'] is not None:
            xf, yf, yawf = res['samples']
            # Exact quadratic Bezier through the three samples:
            #   C0 = P(0), C2 = P(1), C1 = 2*P(0.5) - 0.5*(C0 + C2)
            c0x, c0y = float(xf[0]), float(yf[0])
            c2x, c2y = float(xf[2]), float(yf[2])
            c1x = 2.0 * float(xf[1]) - 0.5 * (c0x + c2x)
            c1y = 2.0 * float(yf[1]) - 0.5 * (c0y + c2y)
            curve = BezierCurve()
            curve.time_stop = t_ns + int(1e9)
            curve.x = [c0x, c1x, c2x]
            curve.y = [c0y, c1y, c2y]
            curve.z = [0.0, 0.0, 0.0]
            curve.yaw = [float(yawf[0]), float(yawf[1]), float(yawf[2])]
            traj.curves.append(curve)
        self.pub_traj.publish(traj)
        self._publish_debug(res)
        self._publish_parking_cones(image)

    def _publish_parking_cones(self, image):
        """Bay marker cones for the parking bonus — additive, nothing else reads it.
        Deliberately wrapped: a fault in the bonus detector must never take the
        lane pipeline down with it, and this runs after everything the mission
        depends on has already been published.
        """
        try:
            _, cones = find_cones(image, self.fx, self.fy, self.cx, self.cy)
            self.pub_park_cones.publish(String(data=cones_to_msg(cones)))
        except Exception as e:                                # pragma: no cover
            self.get_logger().warn(f'parking cone detection failed: {e}',
                                   throttle_duration_sec=5.0)

    def _publish_debug(self, res):
        """Publish a camera-image overlay and the tape mask."""
        overlay = res['image'].copy()
        if 'dark_raw' in res and res['dark_raw'] is not None:
            buffer_mask = res['dark'] & ~res['dark_raw']
            overlay[buffer_mask] = (0, 140, 255)
            overlay[res['dark_raw']] = (0, 0, 255)
        else:
            overlay[res['dark']] = (0, 0, 255)
        if res['fit'] is not None and res['fit_D'] is not None:
            a, b, cc = res['fit']
            row_D, px_per_m = self._camera_geometry(overlay.shape[0])
            lo, hi = res['fit_D']
            for by, D in enumerate(row_D):
                if np.isfinite(D) and lo <= D <= hi:
                    x = int(round(self.cx - (a * D * D + b * D + cc) * px_per_m[by]))
                    if 0 <= x < overlay.shape[1]:
                        overlay[by, x] = (0, 255, 255)
            if res['samples'] is not None:
                camera_x = float(self.get_parameter('camera_x_m').value)
                for x_base, L in zip(res['samples'][0], res['samples'][1]):
                    D = x_base - camera_x
                    by = int(round(self._v_of_D(D)))
                    if 0 <= by < overlay.shape[0]:
                        x = int(round(self.cx - L * px_per_m[by]))
                        if 0 <= x < overlay.shape[1]:
                            cv2.circle(overlay, (x, by), 4, (255, 0, 255), -1)
        txt = "conf=%.2f obs=%s int=%d" % (
            res['confidence'],
            ('%.2fm' % res['obstacle_D']) if res['obstacle_D'] else '-',
            int(res['intersection']))
        cv2.putText(overlay, txt, (4, overlay.shape[0] - 6), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 255, 255), 1)
        self._pub_img(self.pub_vector_img, overlay)
        self._pub_img(self.pub_mask_img, (res['dark'].astype(np.uint8) * 255))

    def _pub_img(self, pub, img):
        """JPEG-encode an OpenCV image and publish it as a CompressedImage."""
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.format = 'jpeg'
        msg.data = cv2.imencode('.jpg', img)[1].tobytes()
        pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = EdgeVectorsPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()