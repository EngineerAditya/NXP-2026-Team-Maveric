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
# Pipeline:
#   1. Inverse Perspective Mapping (IPM). The ground-to-image homography is built
#      directly from the camera intrinsics (/camera/camera_info), the fixed
#      mounting height and the zero camera pitch. The result is a metrically
#      correct bird's-eye view (BEV) in which each pixel maps to a known
#      (forward, lateral) point on the ground plane.
#   2. Border detection. The black lane borders are isolated by thresholding dark
#      pixels; the white road and the light-grey ground are too close in
#      brightness to segment the road region directly.
#   3. Corridor tracking. Starting at the rover's lateral position, each BEV row
#      is scanned outward to the first border on either side and the midpoint is
#      followed upward, row by row. This tracks curves naturally, and a dark
#      object in the path stops the corridor and is reported as an obstacle
#      distance. Perception stays obstacle-tolerant; avoidance is handled by the
#      downstream controller.
#   4. Output. The tracked centreline is fit with a polynomial, smoothed across
#      frames and sampled at fixed forward distances to publish a quadratic
#      BezierTrajectory (body frame: x forward, y left), a lane-confidence value
#      and an intersection flag.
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

# Bird's-eye-view window on the ground plane (metres / pixels).
D_NEAR = 0.45     # nearest ground distance the camera can see (bottom image row)
D_FAR  = 2.20     # farthest usable distance; beyond this upright objects smear
L_MAX  = 1.00     # lateral half-width covered by the BEV
BEV_W  = 240      # BEV width  (px)
BEV_H  = 360      # BEV height (px)

# Forward distances (m) at which the centreline is sampled for the output curve.
# All must be strictly less than D_FAR.  The far point sets the preview horizon:
# 1.80 m is ~1.06 s at 1.7 m/s, so curvature-based braking can begin before the
# rover enters the turn (1.50 m gave only 0.88 s).
SAMPLE_D = (0.60, 1.20, 1.80)


class EdgeVectorsPublisher(Node):
    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # Tunable parameters.
        self.declare_parameter('camera_height_m', 0.196)   # camera height above ground (m); tune until a straight road's borders are vertical in the BEV
        self.declare_parameter('dark_thresh', 50)         # intensity at/below which a pixel is a border or obstacle (0-255)
        self.declare_parameter('line_buffer_px', 8)        # horizontal virtual buffer radius around black line (px; 8 px radius = 17 px buffer width, thicker than real line)
        self.declare_parameter('alpha_poly', 0.50)         # centreline EMA weight for the newest frame (0 = frozen, 1 = no smoothing); raised to reduce turn lag
        self.declare_parameter('min_track_rows', 8)        # minimum tracked rows required to accept a fit
        self.declare_parameter('obstacle_min_width_px', 2.5) # corridor narrower than this (px) is treated as blocked
        self.declare_parameter('intersection_width_factor', 1.9)  # width-ratio junction threshold (reserved for tuning)
        self.declare_parameter('intersection_confirm', 3)  # consecutive open-road frames before the intersection flag latches; each frame of hysteresis is ~10-17 cm at 1.7 m/s
        self.declare_parameter('default_turn_intent', 'straight')  # branch preference at junctions until /turn_intent overrides it
        self.turn_intent = self.get_parameter('default_turn_intent').value
        self.declare_parameter('intersection_bias_frac', 0.12)  # how far off-center (0-0.5) to pull the corridor walk in open rows
        self.declare_parameter('intersection_turn_offset', 0.04) # lateral sample shift (m) into turn branch at junctions
        self.declare_parameter('open_row_streak_min', 2)        # consecutive open rows required before the bias engages, walking upward
        # Roof-shadow detector.  A hospital's overhanging roof throws a band of
        # shade across the road; the zone stop uses its distance as a stop cue.
        # Separate threshold from dark_thresh so shadows never become walls.
        self.declare_parameter('shadow_thresh', 110)      # intensity below which a pixel counts as roof shade
        self.declare_parameter('shadow_span_frac', 0.6)   # fraction of the corridor a shadow must span to count as a band

        # BEV pixels per metre, derived from the window definition above.
        self.px_per_m_x = BEV_W / (2.0 * L_MAX)
        self.px_per_m_y = BEV_H / (D_FAR - D_NEAR)

        # IPM homography and FOV mask; rebuilt whenever the intrinsics change.
        self.fx, self.fy = DEFAULT_FX, DEFAULT_FY
        self.cx, self.cy = DEFAULT_CX, DEFAULT_CY
        self.M_img2bev = None
        self.fov_mask = None
        self._build_ipm()

        # Temporal state.
        self.ema_fit = None            # EMA-smoothed centreline polynomial
        self._intersection_count = 0   # hysteresis counter for the intersection flag

        # Subscriptions.
        self.create_subscription(CompressedImage, '/camera/image_raw/compressed',
                                 self.camera_image_callback, QOS_PROFILE_DEFAULT)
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
        # Distance (m) to the nearest shadow band spanning the road, or -1 if none.
        self.pub_shadow = self.create_publisher(Float32, '/shadow_distance', QOS_PROFILE_DEFAULT)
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
        self.pub_bev_img  = self.create_publisher(CompressedImage, '/debug_images/vector_image/compressed', QOS_PROFILE_DEFAULT)
        self.pub_mask_img = self.create_publisher(CompressedImage, '/debug_images/thresh_image/compressed', QOS_PROFILE_DEFAULT)

        self.get_logger().info('EdgeVectorsPublisher (physics-IPM corridor tracker) ready.')

    # ------------------------------------------------------------------
    # IPM construction
    # ------------------------------------------------------------------
    def _build_ipm(self):
        """Build the image->BEV homography and the valid-FOV mask from the current intrinsics."""
        H = float(self.get_parameter('camera_height_m').value)
        # Ground (L, D) -> image (u, v) for a pinhole at height H, zero pitch:
        #   u = cx - fx * L / D,   v = cy + fy * H / D
        Hg = np.array([[-self.fx, self.cx, 0.0],
                       [0.0,      self.cy, self.fy * H],
                       [0.0,      1.0,     0.0]], dtype=np.float64)
        # BEV pixel (bx, by) -> ground (L, D).
        Aff = np.array([[-2.0 * L_MAX / (BEV_W - 1), 0.0, L_MAX],
                        [0.0, -(D_FAR - D_NEAR) / (BEV_H - 1), D_FAR],
                        [0.0, 0.0, 1.0]], dtype=np.float64)
        M_bev2img = Hg @ Aff
        self.M_img2bev = np.linalg.inv(M_bev2img)
        # FOV mask: BEV pixels whose source pixel falls inside the real image.
        probe = np.full((240, 320), 255, np.uint8)
        self.fov_mask = cv2.warpPerspective(probe, self.M_img2bev, (BEV_W, BEV_H),
                                             flags=cv2.INTER_NEAREST) > 0

    def camera_info_callback(self, msg):
        """Adopt the real intrinsics and rebuild the IPM if they differ from the current ones."""
        fx, fy, cx, cy = msg.k[0], msg.k[4], msg.k[2], msg.k[5]
        if fx <= 0.0:
            return
        if (abs(fx - self.fx) > 1e-3 or abs(fy - self.fy) > 1e-3 or
                abs(cx - self.cx) > 1e-3 or abs(cy - self.cy) > 1e-3):
            self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
            self._build_ipm()
            self.get_logger().info(f'IPM rebuilt from camera_info: fx={fx:.1f} cx={cx:.1f} cy={cy:.1f}')

    def turn_intent_callback(self, msg):
        """Latch the requested branch direction ('left' / 'right' / 'straight').

        The intent persists until the controller publishes the next value —
        typically 'straight' after the junction is behind us — so a sign read
        long before the junction still steers the branch when we get there.
        """
        self.turn_intent = msg.data.lower().strip()

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    def _by_of_D(self, D):
        """BEV row index for a forward distance D (m)."""
        return int(round((D_FAR - D) * self.px_per_m_y))

    def _L_of_bx(self, bx):
        """Lateral offset in metres (positive = left) for a BEV column bx."""
        return L_MAX - bx / self.px_per_m_x

    # ------------------------------------------------------------------
    # Core perception
    # ------------------------------------------------------------------
    def _corridor_track(self, wall, dark, dark_raw=None):
        """Follow the drivable corridor's midline from the rover upward.

        Each BEV row is scanned outward from the current centre column to the
        first wall (a dark border, or the FOV edge) on either side, and the
        midpoint becomes the next row's starting column.

        Returns:
            rows       : BEV row indices, near (bottom) to far (top)
            centers    : corridor centre column at each row (px)
            widths     : corridor width at each row (px)
            obstacle_D : forward distance (m) of a dark object blocking the path,
                         or None if the corridor was never blocked
            lreal      : per row, True if the left wall was a real border (not the FOV edge)
            rreal      : per row, True if the right wall was a real border
        """
        if dark_raw is None:
            dark_raw = dark
        min_w = int(self.get_parameter('obstacle_min_width_px').value)
        bias_frac = float(self.get_parameter('intersection_bias_frac').value)
        open_streak_min = int(self.get_parameter('open_row_streak_min').value)
        rows, centers, widths, lreal, rreal = [], [], [], [], []
        cx = BEV_W // 2                      # the rover sits at the BEV centre column (L = 0)
        obstacle_D = None
        open_streak = 0                      # consecutive open (real-border-missing) rows walked so far
        for by in range(BEV_H - 1, -1, -1):
            if self.fov_mask[by].sum() < 6:  # skip the narrow near-apex rows
                continue
            c = min(max(cx, 1), BEV_W - 2)
            wr = wall[by]
            if dark_raw[by, c]:              # a solid object sits dead ahead in the corridor
                obstacle_D = D_FAR - by / self.px_per_m_y
                break
            left = np.where(wr[:c])[0]
            xl = (left[-1] + 1) if left.size else 0
            right = np.where(wr[c + 1:])[0]
            xr = (right[0] + c) if right.size else BEV_W - 1
            w = xr - xl
            if w < min_w:                    # corridor pinched shut -> stop tracking
                if dark_raw[by].any():
                    obstacle_D = D_FAR - by / self.px_per_m_y
                break

            is_l_real = xl > 0 and bool(dark[by, xl - 1])
            is_r_real = xr < BEV_W - 1 and bool(dark[by, xr + 1])

            # An "open" row -- at least one side has no real border, just the
            # FOV edge -- means the road has opened into a junction here. On
            # a purely-geometric midpoint, the walk drifts wherever the open
            # side happens to pull it (usually toward whichever branch is
            # wider in the BEV, not the commanded one). Once we've seen a
            # short streak of open rows (debounces a single noisy gap) and a
            # turn has been commanded, deliberately pull the walk off-centre
            # toward that branch instead of splitting the corridor 50/50.
            if not (is_l_real and is_r_real):
                open_streak += 1
            else:
                open_streak = 0

            if open_streak >= open_streak_min and self.turn_intent in ('left', 'right'):
                # frac < 0.5 pulls toward xl (more negative bx -> more left,
                # per _L_of_bx); frac > 0.5 pulls toward xr (more right).
                frac = 0.5 - bias_frac if self.turn_intent == 'left' else 0.5 + bias_frac
                mid = int(round(xl + frac * (xr - xl)))
                mid = min(max(mid, xl + 1), xr - 1)  # never actually touch a wall
            else:
                mid = (xl + xr) // 2

            rows.append(by); centers.append(mid); widths.append(w)
            lreal.append(is_l_real)
            rreal.append(is_r_real)
            cx = mid
        return rows, centers, widths, obstacle_D, lreal, rreal

    def process_image(self, image):
        """Run the full pipeline on one frame and return a result dict.

        Keys: fit, samples, confidence, intersection, obstacle_D, curvature,
        heading, plus bev/dark/rows/centers for debug rendering.
        """
        bev = cv2.warpPerspective(image, self.M_img2bev, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        t_dark = int(self.get_parameter('dark_thresh').value)
        dark_raw = gray < t_dark

        buf_px = int(self.get_parameter('line_buffer_px').value)
        if buf_px > 0:
            # 1D horizontal structuring element to expand black line horizontally without smearing vertically
            kernel = np.ones((1, 2 * buf_px + 1), dtype=np.uint8)
            dark = cv2.dilate(dark_raw.astype(np.uint8), kernel) > 0
        else:
            dark = dark_raw

        wall = dark | (~self.fov_mask)       # the corridor scan stops at a border or the FOV edge

        rows, centers, widths, obstacle_D, lreal, rreal = self._corridor_track(
            wall, dark, dark_raw=dark_raw)

        result = {'fit': None, 'samples': None, 'confidence': 0.0,
                  'intersection': False, 'obstacle_D': obstacle_D,
                  'curvature': 0.0, 'heading': 0.0, 'bev': bev,
                  'dark': dark, 'dark_raw': dark_raw,
                  'rows': rows, 'centers': centers, 'edges': None,
                  'shadow_D': -1.0}

        # Roof-shadow band: the nearest forward distance at which shade covers
        # most of the corridor.  Computed on its own threshold and used ONLY for
        # this report -- `dark`, `wall`, the corridor track, the confidence and
        # the published trajectory are all left exactly as they were.
        if rows:
            s_thr = int(self.get_parameter('shadow_thresh').value)
            need = float(self.get_parameter('shadow_span_frac').value)
            shade = (gray < s_thr) & self.fov_mask
            for by, cn, wd in zip(rows, centers, widths):   # rows run near -> far
                xl = max(int(cn - wd // 2), 0)
                xr = min(int(cn + wd // 2), BEV_W - 1)
                if xr - xl < 4:
                    continue
                if float(shade[by, xl:xr + 1].mean()) >= need:
                    result['shadow_D'] = float(D_FAR - by / self.px_per_m_y)
                    break

        # Road edges, from the rows where both borders are genuine black lines.
        # left is +ve to the left of the rover, right is +ve to its right.
        if rows:
            solid = [(cn, wd) for cn, wd, lr, rr in zip(centers, widths, lreal, rreal)
                     if lr and rr]
            if len(solid) >= 4:
                cn_a = np.array([s[0] for s in solid], dtype=float)
                wd_a = np.array([s[1] for s in solid], dtype=float)
                result['edges'] = (float(np.median(self._L_of_bx(cn_a - wd_a / 2.0))),
                                   float(-np.median(self._L_of_bx(cn_a + wd_a / 2.0))),
                                   float(np.median(wd_a) / self.px_per_m_x),
                                   len(solid))

        min_rows = int(self.get_parameter('min_track_rows').value)
        if len(rows) < min_rows:
            self._intersection_count = 0
            return result

        r = np.array(rows, dtype=float)
        c = np.array(centers, dtype=float)
        w = np.array(widths, dtype=float)
        # Weight near rows (large by) more heavily; their geometry is most reliable.
        wgt = 1.0 + (r / BEV_H)
        fit = np.polyfit(r, c, 2, w=wgt)

        # Smooth the polynomial coefficients across frames.
        alpha = float(self.get_parameter('alpha_poly').value)
        if self.ema_fit is None:
            self.ema_fit = fit
        else:
            self.ema_fit = alpha * fit + (1.0 - alpha) * self.ema_fit
        fit = self.ema_fit
        result['fit'] = fit

        # Confidence = fraction of the D_NEAR..D_FAR range the corridor was tracked over.
        tracked_D = (D_FAR - r.min() / self.px_per_m_y) - D_NEAR
        result['confidence'] = float(np.clip(tracked_D / (D_FAR - D_NEAR), 0.0, 1.0))

        # Intersection: the black borders vanish across the mid-distance band, i.e.
        # the road opens out. This is keyed on real-border presence rather than raw
        # width, because the triangular FOV already makes far rows wider than near
        # rows even on a straight road.
        lr = np.array(lreal, dtype=bool)
        rr = np.array(rreal, dtype=bool)
        midband = (r < BEV_H * 0.70) & (r > BEV_H * 0.30)
        open_frac = float(np.mean(~(lr[midband] & rr[midband]))) if midband.sum() >= 4 else 0.0
        confirm = int(self.get_parameter('intersection_confirm').value)
        if open_frac > 0.5:
            # Cap at confirm: it latches the flag already, and any higher cap
            # only delays clearing (one decrement per closed frame) long after
            # the road has closed back up — e.g. mid-corner border drift.
            self._intersection_count = min(self._intersection_count + 1, confirm)
        else:
            self._intersection_count = max(0, self._intersection_count - 1)
        result['intersection'] = self._intersection_count >= confirm

        # Do not sample the centreline beyond what was tracked, or past an obstacle.
        max_D = D_FAR - r.min() / self.px_per_m_y
        if obstacle_D is not None:
            max_D = min(max_D, obstacle_D)

        a, b, cc = fit
        # Near-field heading from a local linear fit over the nearest ~0.5 m of
        # centre points. The global parabola's slope near the rover is skewed by
        # any curve further ahead, so it is estimated locally instead.
        near_slope = None
        by_near_lim = (D_FAR - (D_NEAR + 0.5)) * self.px_per_m_y
        nsel = r >= by_near_lim
        if int(nsel.sum()) >= 4:
            near_slope = float(np.polyfit(r[nsel], c[nsel], 1)[0])

        xf, yf, yawf = [], [], []
        for i, D in enumerate(SAMPLE_D):
            Dc = min(D, max(D_NEAR + 0.05, max_D - 0.05))
            by = (D_FAR - Dc) * self.px_per_m_y
            x_bev = a * by * by + b * by + cc
            L = self._L_of_bx(x_bev)
            # Optional lateral bias toward the commanded branch at a junction.
            if result['intersection']:
                turn_off = float(self.get_parameter('intersection_turn_offset').value)
                if self.turn_intent == 'left':
                    L += turn_off
                elif self.turn_intent == 'right':
                    L -= turn_off
            dxdby = 2.0 * a * by + b
            if i == 0 and near_slope is not None:      # use the local slope for the near heading
                dxdby = near_slope
            dL_dD = (self.px_per_m_y / self.px_per_m_x) * dxdby
            yaw = math.atan(dL_dD)
            xf.append(Dc); yf.append(L); yawf.append(yaw)
        result['samples'] = (xf, yf, yawf)
        result['heading'] = yawf[0]

        # Path curvature at the near sample point (metric units).
        by0 = (D_FAR - SAMPLE_D[0]) * self.px_per_m_y
        d2 = 2.0 * a * (self.px_per_m_y ** 2 / self.px_per_m_x)
        d1 = (self.px_per_m_y / self.px_per_m_x) * (2.0 * a * by0 + b)
        result['curvature'] = float(d2 / (1.0 + d1 * d1) ** 1.5)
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
        self.pub_shadow.publish(Float32(data=float(res.get('shadow_D', -1.0))))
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
        """Render and publish the BEV overlay (buffer orange, real borders red, centreline yellow, samples magenta)."""
        bev = res['bev'].copy()
        if 'dark_raw' in res and res['dark_raw'] is not None:
            buffer_mask = (res['dark'] & ~res['dark_raw']) & self.fov_mask
            bev[buffer_mask] = (0, 140, 255)                   # virtual black line buffer in orange
            bev[res['dark_raw'] & self.fov_mask] = (0, 0, 255) # real black line in red
        else:
            bev[res['dark'] & self.fov_mask] = (0, 0, 255)     # borders / obstacles in red
        if res['fit'] is not None:
            a, b, cc = res['fit']
            for by in range(BEV_H):                          # centreline in yellow
                x = int(a * by * by + b * by + cc)
                if 0 <= x < BEV_W:
                    bev[by, x] = (0, 255, 255)
            if res['samples'] is not None:
                for D in SAMPLE_D:                           # sample points in magenta
                    by = self._by_of_D(D)
                    if 0 <= by < BEV_H:
                        x = int(a * by * by + b * by + cc)
                        if 0 <= x < BEV_W:
                            cv2.circle(bev, (x, by), 4, (255, 0, 255), -1)
        txt = "conf=%.2f obs=%s int=%d" % (
            res['confidence'],
            ('%.2fm' % res['obstacle_D']) if res['obstacle_D'] else '-',
            int(res['intersection']))
        cv2.putText(bev, txt, (4, BEV_H - 6), cv2.FONT_HERSHEY_PLAIN, 0.9, (0, 255, 255), 1)
        self._pub_img(self.pub_bev_img, bev)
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