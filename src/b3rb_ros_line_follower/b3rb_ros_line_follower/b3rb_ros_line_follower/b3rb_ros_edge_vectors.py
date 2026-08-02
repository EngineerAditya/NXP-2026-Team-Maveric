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
from sensor_msgs.msg import CompressedImage, CameraInfo
from std_msgs.msg import Float32, Bool, String
from synapse_msgs.msg import BezierTrajectory, BezierCurve

QOS_PROFILE_DEFAULT = 10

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
# All must be strictly less than D_FAR.
SAMPLE_D = (0.60, 1.00, 1.50)


class EdgeVectorsPublisher(Node):
    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # Tunable parameters.
        self.declare_parameter('camera_height_m', 0.196)   # camera height above ground (m); tune until a straight road's borders are vertical in the BEV
        self.declare_parameter('dark_thresh', 50)         # intensity at/below which a pixel is a border or obstacle (0-255)
        self.declare_parameter('alpha_poly', 0.42)         # centreline EMA weight for the newest frame (0 = frozen, 1 = no smoothing)
        self.declare_parameter('min_track_rows', 8)        # minimum tracked rows required to accept a fit
        self.declare_parameter('obstacle_min_width_px', 2.5) # corridor narrower than this (px) is treated as blocked
        self.declare_parameter('intersection_width_factor', 1.9)  # width-ratio junction threshold (reserved for tuning)
        self.declare_parameter('intersection_confirm', 4)  # consecutive open-road frames before the intersection flag latches
        self.declare_parameter('default_turn_intent', 'straight')  # branch preference at junctions until /turn_intent overrides it
        self.turn_intent = self.get_parameter('default_turn_intent').value
        self.declare_parameter('intersection_bias_frac', 0.32)  # CAP (0-0.5) for the ramped turn bias; 0.5 = hug a wall
        self.declare_parameter('open_row_streak_min', 2)        # consecutive open rows required before the bias engages, walking upward
        self.declare_parameter('turn_bias_ramp_step', 0.03)     # per-frame growth of turn_bias while the junction is opening (cost region growing)
        self.declare_parameter('turn_bias_decay_step', 0.06)    # per-frame shrink of turn_bias once the commanded lane is reacquired
        self.declare_parameter('turn_curve_k', 0.55)            # quadratic ramp (m per m^2) applied to the sampled centreline while turning

        # Roof-shadow detector.  A hospital's overhanging roof throws a band of
        # shade right across the road at the building.  It is measured on its own
        # threshold, well above dark_thresh: dark_thresh is what defines the lane
        # borders, so reusing it would turn every shadow on the track into a wall.
        self.declare_parameter('shadow_thresh', 110)      # intensity below which a pixel counts as roof shade
        self.declare_parameter('shadow_span_frac', 0.6)   # fraction of the corridor a shadow must span to count as a band

        # Set by /turn_active while the controller is executing a commanded turn.
        # The intersection flag alone is not enough: it drops as soon as the
        # junction geometry closes, which is before the rover has come round.
        self.turn_active = False

        # Progressive lateral cost bias (0 = centred, grows toward intersection_bias_frac while
        # turning, decays back to 0 once the camera reacquires a confident corridor on the
        # correct side). This is what actually pulls the rover over -- a smooth ramp rather than
        # a hard snap.
        self.turn_bias = 0.0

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
                                 self.turn_intent_callback, QOS_PROFILE_DEFAULT)
        self.create_subscription(Bool, '/turn_active',
                                 self.turn_active_callback, QOS_PROFILE_DEFAULT)

        # Publishers consumed by the controller.
        self.pub_traj  = self.create_publisher(BezierTrajectory, '/bezier_trajectory', QOS_PROFILE_DEFAULT)
        self.pub_conf  = self.create_publisher(Float32, '/lane_confidence', QOS_PROFILE_DEFAULT)
        self.pub_inter = self.create_publisher(Bool, '/intersection_detected', QOS_PROFILE_DEFAULT)
        # Road geometry, 'left|right|width|n' in metres.  The zone stop compares the
        # lidar's abeam range against this live-measured width, so stopping beside a
        # building never depends on a coordinate or on how big the QR is printed.
        self.pub_edges = self.create_publisher(String, '/lane_edges', QOS_PROFILE_DEFAULT)
        # Distance (m) to the nearest shadow band spanning the road, or -1 if none.
        self.pub_shadow = self.create_publisher(Float32, '/shadow_distance', QOS_PROFILE_DEFAULT)
        # Debug publishers.
        self.pub_obstacle = self.create_publisher(Float32, '/debug/obstacle_distance', QOS_PROFILE_DEFAULT)
        self.pub_curv     = self.create_publisher(Float32, '/debug/lane_curvature', QOS_PROFILE_DEFAULT)
        self.pub_head     = self.create_publisher(Float32, '/debug/lane_heading', QOS_PROFILE_DEFAULT)
        self.pub_bev_img  = self.create_publisher(CompressedImage, '/debug_images/vector_image/compressed', QOS_PROFILE_DEFAULT)
        self.pub_mask_img = self.create_publisher(CompressedImage, '/debug_images/thresh_image/compressed', QOS_PROFILE_DEFAULT)
        self.pub_turn_bias = self.create_publisher(Float32, '/debug/turn_bias', QOS_PROFILE_DEFAULT)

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
        """Latch the requested branch direction ('left' / 'right' / 'straight')."""
        new_intent = msg.data.lower().strip()
        if new_intent != self.turn_intent:
            self.turn_bias = 0.0   # new leg commanded -- start the cost ramp over from centre
        self.turn_intent = new_intent

    def turn_active_callback(self, msg):
        """Latch whether the controller is currently executing the commanded turn."""
        self.turn_active = bool(msg.data)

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
    def _corridor_track(self, wall, dark):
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
        min_w = int(self.get_parameter('obstacle_min_width_px').value)
        bias_cap = float(self.get_parameter('intersection_bias_frac').value)
        ramp_step = float(self.get_parameter('turn_bias_ramp_step').value)
        open_streak_min = int(self.get_parameter('open_row_streak_min').value)
        wants_turn = self.turn_intent in ('left', 'right')
        rows, centers, widths, lreal, rreal = [], [], [], [], []
        cx = BEV_W // 2                      # the rover sits at the BEV centre column (L = 0)
        obstacle_D = None
        open_streak = 0                      # consecutive open (real-border-missing) rows walked so far
        for by in range(BEV_H - 1, -1, -1):
            if self.fov_mask[by].sum() < 6:  # skip the narrow near-apex rows
                continue
            c = min(max(cx, 1), BEV_W - 2)
            wr = wall[by]
            if dark[by, c]:                  # a solid object sits dead ahead in the corridor
                obstacle_D = D_FAR - by / self.px_per_m_y
                break
            left = np.where(wr[:c])[0]
            xl = (left[-1] + 1) if left.size else 0
            right = np.where(wr[c + 1:])[0]
            xr = (right[0] + c) if right.size else BEV_W - 1
            w = xr - xl
            if w < min_w:                    # corridor pinched shut -> stop tracking
                if dark[by].any():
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

            if open_streak >= open_streak_min and wants_turn:
                # Grow the cost skew row by row as we walk deeper into the open junction --
                # each additional open row raises the "cost" of the wrong-side region a bit
                # more, so the tracked corridor drifts progressively toward the commanded
                # branch instead of snapping there in one step.
                self.turn_bias = min(bias_cap, self.turn_bias + ramp_step)
                # frac < 0.5 pulls toward xl (more negative bx -> more left,
                # per _L_of_bx); frac > 0.5 pulls toward xr (more right).
                frac = 0.5 - self.turn_bias if self.turn_intent == 'left' else 0.5 + self.turn_bias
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
        wants_turn = self.turn_intent in ('left', 'right')
        bias_cap = float(self.get_parameter('intersection_bias_frac').value)
        bev = cv2.warpPerspective(image, self.M_img2bev, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        t_dark = int(self.get_parameter('dark_thresh').value)
        dark = gray < t_dark
        wall = dark | (~self.fov_mask)       # the corridor scan stops at a border or the FOV edge

        rows, centers, widths, obstacle_D, lreal, rreal = self._corridor_track(wall, dark)

        result = {'fit': None, 'samples': None, 'confidence': 0.0,
                  'intersection': False, 'obstacle_D': obstacle_D,
                  'curvature': 0.0, 'heading': 0.0, 'bev': bev, 'dark': dark,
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
        if open_frac > 0.5:
            self._intersection_count += 1
        else:
            self._intersection_count = max(0, self._intersection_count - 1)
        result['intersection'] = self._intersection_count >= int(self.get_parameter('intersection_confirm').value)

        # Hand control back smoothly: once the junction has closed again (a single confident
        # corridor is being tracked, not an open gap) and that corridor's near heading already
        # leans the commanded way, the camera has "caught" the new path -- decay the cost bias
        # back to centre instead of holding it (or snapping it off) so the merge is smooth too.
        if not result['intersection'] and not self.turn_active and wants_turn:
            near_slope_sign = 1.0 if (c[-1] - c[0]) < 0 else -1.0  # c near->far; negative dx = leaning left in BEV
            wants_left = self.turn_intent == 'left'
            aligned = (near_slope_sign > 0) == wants_left
            if aligned:
                decay = float(self.get_parameter('turn_bias_decay_step').value)
                self.turn_bias = max(0.0, self.turn_bias - decay)
        elif not wants_turn:
            self.turn_bias = 0.0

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

        # Sample the centreline, bending it toward the commanded branch while a turn
        # is being executed.  `turn_active` is included alongside the intersection
        # flag because the flag drops as soon as the junction geometry closes, which
        # is before the rover has actually come round the corner.
        turning = bool((result['intersection'] or self.turn_active) and wants_turn)
        # The offset MUST grow with distance.  A constant sideways offset is a pure
        # translation: it leaves the path's heading untouched, so the controller
        # simply nulls the cross-track error and drives on straight, however large
        # the offset.  A quadratic ramp pins the near point on the lane centre and
        # swings the far point out, which is a real arc.  Scaled by the same ramped
        # cost bias driving the corridor walk, so perception and the published
        # trajectory grow and shrink together.
        k = float(self.get_parameter('turn_curve_k').value)
        ramp = k * (self.turn_bias / max(bias_cap, 1e-6)) if turning else 0.0

        xf, yf = [], []
        for D in SAMPLE_D:
            Dc = min(D, max(D_NEAR + 0.05, max_D - 0.05))
            by = (D_FAR - Dc) * self.px_per_m_y
            L = self._L_of_bx(a * by * by + b * by + cc)
            if ramp > 0.0:
                shift = ramp * (max(0.0, Dc - SAMPLE_D[0]) ** 2)
                L += shift if self.turn_intent == 'left' else -shift
            xf.append(Dc); yf.append(L)

        # Headings come from the SHIFTED points by finite difference.  Deriving them
        # from the unbiased fit would tell the controller "heading: straight" while
        # the points said "go left", and the turn would never be commanded.
        n = len(xf)
        yawf = []
        for i in range(n):
            if i == 0:
                dL, dD = yf[1] - yf[0], xf[1] - xf[0]
            elif i == n - 1:
                dL, dD = yf[i] - yf[i - 1], xf[i] - xf[i - 1]
            else:
                dL, dD = yf[i + 1] - yf[i - 1], xf[i + 1] - xf[i - 1]
            yaw = math.atan2(dL, dD) if abs(dD) > 1e-6 else 0.0
            # While driving straight the near heading is better estimated from a
            # local fit: the global parabola's near slope is skewed by curves
            # further ahead.  While turning the ramp defines the heading, so the
            # local estimate would fight it.
            if i == 0 and near_slope is not None and not turning:
                yaw = math.atan((self.px_per_m_y / self.px_per_m_x) * near_slope)
            yawf.append(yaw)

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
        if res.get('edges') is not None:
            l, r, w, n = res['edges']
            self.pub_edges.publish(String(data=f'{l:.3f}|{r:.3f}|{w:.3f}|{n}'))
        self.pub_shadow.publish(Float32(data=float(res.get('shadow_D', -1.0))))
        self.pub_obstacle.publish(Float32(data=float(res['obstacle_D'] if res['obstacle_D'] else -1.0)))
        self.pub_curv.publish(Float32(data=float(res['curvature'])))
        self.pub_head.publish(Float32(data=float(res['heading'])))
        self.pub_turn_bias.publish(Float32(data=float(self.turn_bias)))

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

    def _publish_debug(self, res):
        """Render and publish the BEV overlay (borders red, centreline yellow, samples magenta)."""
        bev = res['bev'].copy()
        bev[res['dark'] & self.fov_mask] = (0, 0, 255)       # borders / obstacles in red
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