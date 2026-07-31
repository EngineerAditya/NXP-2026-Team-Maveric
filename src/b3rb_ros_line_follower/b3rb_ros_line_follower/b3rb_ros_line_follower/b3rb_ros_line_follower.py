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

import rclpy
from rclpy.node import Node
import math
import numpy as np

from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String, Float32, Bool
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from synapse_msgs.msg import BezierTrajectory, ServerCommunication

QOS_PROFILE_DEFAULT = 10
PI = math.pi

# Control bounds
#
# Joy axes[1] is NOT a normalised fraction — cerebri's b3rb manual mixer computes
#   omega_fwd = CONFIG_CEREBRI_B3RB_MAX_VELOCITY_MM_S/1000 * axes[1] / wheel_radius
# with MAX_VELOCITY_MM_S = 1000, so axes[1] is numerically metres/second.
# Nothing in the chain (this node, synapse_ros, cerebri manual.c/mixing.c, or the
# Gazebo joint limits of velocity=1000/effort=1000) clamps it to 1.0, so the top
# speed is set purely by max_speed below.
SPEED_MIN = 0.0
SPEED_MAX = 1.5
TURN_MIN  = -1.0
TURN_MAX  =  1.0

# Bezier sampling resolution
N_PATH_SAMPLES = 50


class TrajectoryFollower:
    """
    Owns the full trajectory state:
      - EMA-filtered Bezier control points
      - Pre-sampled path, arc lengths, curvature per point
      - Lookahead search via arc-length
    """

    def __init__(self, alpha_ema: float = 1.0):
        self.alpha_ema  = alpha_ema

        # Filtered Bezier control points (x, y) for C0, C1, C2
        self.fc0 = self.fc1 = self.fc2 = None

        # Pre-computed when trajectory is updated
        self.sampled_path  = []   # list of (x, y) – physical metres
        self.arc_lengths   = []   # cumulative arc length at each sample
        self.curvatures    = []   # curvature κ at each sample (signed)
        self.headings      = []   # heading angle at each sample (rad)

        self.total_arc_length = 0.0

    # ------------------------------------------------------------------
    # Update + cache
    # ------------------------------------------------------------------

    def update_trajectory(self, c0, c1, c2):
        """EMA-filter the incoming Bezier points, then re-sample everything."""
        c0, c1, c2 = np.array(c0), np.array(c1), np.array(c2)

        if self.fc0 is None:
            self.fc0, self.fc1, self.fc2 = c0, c1, c2
        else:
            a = self.alpha_ema
            self.fc0 = a * c0 + (1 - a) * self.fc0
            self.fc1 = a * c1 + (1 - a) * self.fc1
            self.fc2 = a * c2 + (1 - a) * self.fc2

        self._resample()

    def _resample(self):
        """Pre-compute sampled path, arc lengths, curvatures, and headings."""
        n = N_PATH_SAMPLES
        ts = np.linspace(0.0, 1.0, n)

        # Quadratic Bezier position
        P0, P1, P2 = self.fc0, self.fc1, self.fc2
        pts = (np.outer((1 - ts)**2, P0) +
               np.outer(2 * (1 - ts) * ts, P1) +
               np.outer(ts**2, P2))          # shape (n, 2)

        # First derivative B'(t) = 2(1-t)(P1-P0) + 2t(P2-P1)
        dp = (np.outer(2 * (1 - ts), P1 - P0) +
              np.outer(2 * ts, P2 - P1))      # (n, 2)

        # Second derivative B''(t) = 2(P2 - 2P1 + P0)  (constant)
        ddp = 2.0 * (P2 - 2 * P1 + P0)       # (2,)

        # Arc lengths (cumulative)
        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc = np.concatenate([[0.0], np.cumsum(seg_lens)])

        # Curvature κ = (x'y'' - y'x'') / (x'^2 + y'^2)^1.5
        x_dot, y_dot = dp[:, 0], dp[:, 1]
        x_ddot, y_ddot = ddp[0], ddp[1]
        denom = (x_dot**2 + y_dot**2)**1.5
        denom = np.where(denom < 1e-8, 1e-8, denom)
        kappa = (x_dot * y_ddot - y_dot * x_ddot) / denom

        # Heading  θ = atan2(dy, dx)
        headings = np.arctan2(dp[:, 1], dp[:, 0])

        self.sampled_path      = list(map(tuple, pts))
        self.arc_lengths       = arc.tolist()
        self.curvatures        = kappa.tolist()
        self.headings          = headings.tolist()
        self.total_arc_length  = float(arc[-1])

    # ------------------------------------------------------------------
    # Lookahead
    # ------------------------------------------------------------------

    def get_lookahead(self, lookahead_dist: float):
        """
        Return (point, t_param, curvature, heading) at arc-length distance
        `lookahead_dist` along the path.
        Falls back to the end of the path if it is shorter than `lookahead_dist`.
        """
        if not self.sampled_path:
            return (0.0, 0.0), 0.0, 0.0, 0.0

        arc = self.arc_lengths
        n   = len(arc)
        target = min(lookahead_dist, arc[-1])

        # Binary search for the bounding segment
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if arc[mid] <= target:
                lo = mid
            else:
                hi = mid

        # Linear interpolation within the segment
        seg_len = arc[hi] - arc[lo]
        if seg_len < 1e-9:
            frac = 0.0
        else:
            frac = (target - arc[lo]) / seg_len

        px, py = self.sampled_path[lo]
        ex, ey = self.sampled_path[hi]
        pt = (px + frac * (ex - px), py + frac * (ey - py))

        # Actual Bezier parametric t (not just segment fraction)
        t_param = (lo + frac) / max(n - 1, 1)

        # Interpolate curvature (scalar — no wrap issue)
        kappa = self.curvatures[lo] + frac * (self.curvatures[hi] - self.curvatures[lo])

        # Heading: use atan2-based angular interpolation to avoid ±π wrap-around
        h_lo = self.headings[lo]
        h_hi = self.headings[hi]
        sin_h = math.sin(h_lo) + frac * (math.sin(h_hi) - math.sin(h_lo))
        cos_h = math.cos(h_lo) + frac * (math.cos(h_hi) - math.cos(h_lo))
        heading = math.atan2(sin_h, cos_h)

        return pt, t_param, kappa, heading

    # ------------------------------------------------------------------
    # Curvature at lookahead
    # ------------------------------------------------------------------

    def curvature_at_lookahead(self, lookahead_dist: float) -> float:
        _, _, kappa, _ = self.get_lookahead(lookahead_dist)
        return kappa


class StanleyController:
    """
    Stanley path tracking controller.
    steering = heading_error + arctan(k_e * cross_track_error / speed)

    Much more sensitive to road curvature than Pure Pursuit because it uses
    the HEADING of the lane (from polynomial derivative) directly, not a
    far lookahead point whose y-displacement is tiny on gentle curves.

    Wheelbase measured from simulator SDF:
      front axle x = +0.112 m, rear axle x = -0.1135 m → L = 0.2255 m
    """

    def __init__(self, max_steer_angle: float, k_e: float = 0.5,
                 max_steer_rate: float = 0.8, k_soft: float = 1.0,
                 k_ff: float = 0.0, kd_yaw: float = 0.0,
                 wheelbase: float = 0.225):
        self.max_steer_angle = max_steer_angle
        self.k_e             = k_e         # Cross-track gain
        self.max_steer_rate  = max_steer_rate
        self.k_soft          = k_soft      # Softening constant (m/s) — prevents over-sensitivity at low speed
        self.k_ff            = k_ff        # Curvature feed-forward gain
        self.kd_yaw          = kd_yaw      # Yaw-rate damping gain
        self.wheelbase       = wheelbase   # Rover wheelbase (m)
        self.prev_turn       = 0.0

    def compute_steering(self, heading: float, cte: float, speed: float, dt: float,
                         kappa: float = 0.0, omega_meas: float = 0.0) -> float:
        """
        heading    : desired road heading at the near point (rad, from polynomial dx/dy)
        cte        : cross-track error at the near point (m, positive = rover is left of center)
        speed      : current forward speed (m/s)
        dt         : time elapsed since last call (s)
        kappa      : path curvature at lookahead (1/m) — for feed-forward
        omega_meas : measured yaw rate from odometry (rad/s) — for damping
        """
        # k_soft prevents division-by-zero AND over-sensitivity at low speed
        # (paper's Eq. 5: atan2(k_e * e, k_soft + v))
        v = self.k_soft + speed

        # Stanley CTE correction
        steer = heading + math.atan2(self.k_e * cte, v)

        # Curvature feed-forward — turns wheels into curves proactively (paper's ψss)
        if abs(self.k_ff) > 1e-6:
            steer += self.k_ff * math.atan(kappa * self.wheelbase)

        # Yaw-rate damping — suppresses oscillation on curve entry/exit
        if abs(self.kd_yaw) > 1e-6:
            omega_traj = kappa * speed   # desired yaw rate on the path
            steer -= self.kd_yaw * (omega_meas - omega_traj)

        raw_turn = max(TURN_MIN, min(TURN_MAX, steer / self.max_steer_angle))

        # Rate limiter
        max_delta = self.max_steer_rate * dt
        delta = raw_turn - self.prev_turn
        delta = max(-max_delta, min(max_delta, delta))
        turn  = self.prev_turn + delta
        self.prev_turn = turn
        return turn


class SpeedController:
    """
    Lateral-acceleration-limited speed control with confidence gating and
    CTE-based boundary protection.

    If the rover drifts far enough off-center its speed is reduced
    proportionally — preventing it from running out of the lane at pace.
    """

    def __init__(self, min_speed: float, max_speed: float,
                 cte_brake_start: float = 0.12,
                 cte_brake_full:  float = 0.30,
                 a_lat_max:       float = 2.5):
        self.min_speed       = min_speed
        self.max_speed       = max_speed
        # CTE (m) at which braking begins / reaches zero speed
        self.cte_brake_start = cte_brake_start
        self.cte_brake_full  = cte_brake_full
        # Lateral acceleration budget (m/s^2) used to bound cornering speed
        self.a_lat_max       = a_lat_max

    def _curvature_speed(self, curvature: float) -> float:
        """
        Absolute cornering speed limit (m/s) from the lateral-acceleration budget:
            a_lat = v^2 * |kappa|   ->   v = sqrt(a_lat_max / |kappa|)

        This replaces the old CURVE_SPEED_MAP table of *fractions* of max_speed.
        A fraction table is wrong once max_speed is raised: it scales cornering
        speed by the same factor as straight-line speed, which the tyres cannot
        absorb.  The model's rear/front wheel friction is mu=1.0 longitudinal but
        mu2=0.5 LATERAL (b3rb model.sdf), i.e. slip begins near 0.5g ~ 4.9 m/s^2,
        so a_lat_max must stay well under that.

        Note the reported kappa inherits any scale error in the perception BEV;
        with camera_height_m=0.196 (see b3rb_ros_edge_vectors.py) distances read
        ~29% high, so kappa reads ~29% LOW and this limit is ~14% optimistic.
        The default a_lat_max keeps margin for that; raise it once the camera
        height is corrected to 0.152 m.
        """
        k = abs(curvature)
        if k < 1e-6:
            return self.max_speed
        return math.sqrt(self.a_lat_max / k)

    def _confidence_fraction(self, confidence: float) -> float:
        # Raised stop floor from 0.20 → 0.25: rover brakes sooner on lane loss
        if confidence >= 0.90:
            return 1.00
        if confidence < 0.25:
            return 0.00
        # Linear interpolation between 0.25 and 0.9
        return (confidence - 0.25) / (0.90 - 0.25) * (1.00 - 0.40) + 0.40

    def _cte_fraction(self, cte: float) -> float:
        """
        Boundary-protection speed gate.
        1.0 when |CTE| <= cte_brake_start (rover is near centre).
        0.0 when |CTE| >= cte_brake_full  (rover is dangerously far out).
        Linear ramp in between so corrections happen gradually.
        """
        c = abs(cte)
        if c <= self.cte_brake_start:
            return 1.0
        if c >= self.cte_brake_full:
            return 0.0
        return 1.0 - (c - self.cte_brake_start) / (self.cte_brake_full - self.cte_brake_start)

    def compute_speed(self, curvature: float, confidence: float = 1.0,
                      cte: float = 0.0, at_intersection: bool = False) -> float:
        # v_curve is an ABSOLUTE speed (m/s), not a fraction — see _curvature_speed.
        v_curve   = self._curvature_speed(curvature)
        conf_frac = self._confidence_fraction(confidence)
        cte_frac  = self._cte_fraction(cte)

        # Hard stop on lane-loss — don't floor to min_speed.
        if conf_frac <= 0.0:
            return 0.0

        effective_cte_frac = 1.0 if at_intersection else cte_frac
        speed = min(self.max_speed, v_curve) * conf_frac * effective_cte_frac
        return float(max(self.min_speed, min(self.max_speed, speed)))


class APFController:
    """
    Artificial Potential Fields (APF) obstacle avoidance.

    Only the REPULSIVE component is computed and blended on top of the
    Stanley lane-following signal.  The camera/Stanley controller provides
    the implicit attractive force; APF pushes the rover away from obstacles.

    Coordinate convention (ROS body frame):  x = forward, y = left.
    LaserScan angle convention:  theta = 0 points forward; CCW positive.
    """

    def __init__(self, k_rep: float, d_max: float, d_max_intersect: float,
                 angle_min_deg: float = -120.0, angle_max_deg: float = 120.0):
        self.k_rep            = k_rep
        self.d_max            = d_max
        self.d_max_intersect  = d_max_intersect
        self.angle_min_rad    = math.radians(angle_min_deg)
        self.angle_max_rad    = math.radians(angle_max_deg)

    def compute_repulsion(self, scan_msg, at_intersection: bool = False):
        """
        Accumulate repulsive forces from all LiDAR rays inside d_max.

        Parameters
        ----------
        scan_msg        : sensor_msgs/LaserScan  (may be None -> returns zeros)
        at_intersection : when True, uses d_max_intersect so gantry posts
                          don't generate huge repulsion and block the rover.

        Returns
        -------
        rep_fx        : forward component of repulsion  (+ = pushed forward)
        rep_fy        : lateral component of repulsion  (+ = pushed left)
        rep_magnitude : scalar magnitude -- for speed gating & lookahead gate
        """
        if scan_msg is None:
            return 0.0, 0.0, 0.0

        rep_fx = 0.0
        rep_fy = 0.0
        d_max  = self.d_max_intersect if at_intersection else self.d_max
        angle  = scan_msg.angle_min
        step   = scan_msg.angle_increment

        for r in scan_msg.ranges:
            angle_cur  = angle
            angle     += step

            # Gate 1: only process the forward-facing arc
            if angle_cur < self.angle_min_rad or angle_cur > self.angle_max_rad:
                continue
            # Gate 2: reject invalid, min-range clutter, out-of-influence rays
            if not math.isfinite(r) or r <= 0.05 or r >= d_max:
                continue

            # Standard APF repulsive magnitude:
            #   F = k_rep * (1/d - 1/d_max) / d^2
            f_mag = self.k_rep * (1.0 / r - 1.0 / d_max) / (r * r)

            # Obstacle position in rover body frame
            obs_x = r * math.cos(angle_cur)   # + = forward
            obs_y = r * math.sin(angle_cur)   # + = left

            # Unit vector pointing AWAY from the obstacle
            norm   = math.hypot(obs_x, obs_y) + 1e-9
            rep_fx += -f_mag * obs_x / norm
            rep_fy += -f_mag * obs_y / norm

        rep_magnitude = math.hypot(rep_fx, rep_fy)
        return rep_fx, rep_fy, rep_magnitude


class LineFollower(Node):
    """
    Core controller node for the B3RB buggy.
    Uses Pure Pursuit with arc-length lookahead and confidence-gated speed control.
    """

    def __init__(self):
        super().__init__('line_follower')

        # ---- ROS Parameters ----
        self.declare_parameter('wheelbase',        0.225)
        self.declare_parameter('max_steer_angle',  0.5)
        self.declare_parameter('max_steer_rate',   8.0)
        # stanley_k raised 0.15 -> 0.19 to hold CTE authority constant at the higher
        # speed: the CTE term is atan2(k_e*cte, k_soft + v), so the denominator goes
        # 1.0+1.0 -> 1.0+1.5 and k_e must rise by the same 2.5/2.0 ratio.
        self.declare_parameter('stanley_k',        0.19)  # Stanley CTE gain
        self.declare_parameter('stanley_k_soft',   1.0)   # Softening constant (m/s)
        self.declare_parameter('stanley_k_ff',     0.0)   # Curvature feed-forward gain
        self.declare_parameter('stanley_kd_yaw',   0.0)   # Yaw-rate damping gain (0 = disabled)
        self.declare_parameter('min_speed',        0.25)
        self.declare_parameter('max_speed',        1.50)  # m/s — see SPEED_MAX note
        self.declare_parameter('a_lat_max',        2.5)   # Cornering lateral-accel budget (m/s^2)
        self.declare_parameter('lookahead_min',    0.15)
        # lookahead = lookahead_min + lookahead_gain * speed.  Gain raised 0.20 -> 0.25
        # so preview TIME stays at the original ~0.35 s rather than shrinking to
        # 0.30 s at 1.5 m/s.  Capped in practice by the path end at SAMPLE_D[-1].
        self.declare_parameter('lookahead_gain',   0.25)
        self.declare_parameter('ema_alpha',        1.00)  # Trajectory EMA (1.0 = passthrough; edge_vectors already applies EMA)
        self.declare_parameter('timeout_ms',       150)   # 0.225 m of blind travel at 1.5 m/s (200 ms would be 0.30 m)
        # Boundary protection: CTE (m) at which speed reduction starts / reaches zero
        self.declare_parameter('cte_brake_start',  0.12)  # ~10% of half-lane
        self.declare_parameter('cte_brake_full',   0.30)  # 50% of half-lane -> full stop
        # Remove the geometric (curvature-induced) component of the measured CTE.
        # The trajectory starts ~0.6 m ahead of the axle, so a perfectly centred
        # rover on a curve still reports kappa*x0^2/2 of offset — 0.18 m at kappa=1,
        # already past cte_brake_start, which would pin speed at min_speed on every
        # corner.  Set False to restore the raw measurement.
        self.declare_parameter('cte_curvature_compensation', True)

        # ---- APF Parameters ----
        self.declare_parameter('apf_k_rep',           0.50)   # Repulsive gain
        self.declare_parameter('apf_d_max',           1.20)   # Influence radius (m) — wider = react earlier
        self.declare_parameter('apf_d_max_intersect', 0.40)   # Reduced radius at gantries (m)
        self.declare_parameter('apf_angle_min_deg',  -120.0)  # Ignore rear-left rays (deg)
        self.declare_parameter('apf_angle_max_deg',   120.0)  # Ignore rear-right rays (deg)
        self.declare_parameter('apf_steer_weight',    0.0)   # Blend weight [0=Stanley-only, 1=APF-dominant]
        self.declare_parameter('apf_speed_penalty',   0.10)   # Max fractional speed reduction from APF — keep very low
        self.declare_parameter('apf_rep_threshold',   0.50)   # rep_magnitude above which adaptive lookahead kicks in

        # ---- Subscriptions ----
        self.subscription_vectors = self.create_subscription(
            BezierTrajectory, '/bezier_trajectory',
            self.bezier_trajectory_callback, QOS_PROFILE_DEFAULT)
        self.subscription_confidence = self.create_subscription(
            Float32, '/lane_confidence',
            self.confidence_callback, QOS_PROFILE_DEFAULT)
        self.subscription_lidar = self.create_subscription(
            LaserScan, '/scan',
            self.lidar_callback, QOS_PROFILE_DEFAULT)
        self.subscription_odom = self.create_subscription(
            Odometry, '/odom',
            self.odom_callback, QOS_PROFILE_DEFAULT)
        self.subscription_server = self.create_subscription(
            ServerCommunication, '/ServerCommunication',
            self.server_communication_callback, QOS_PROFILE_DEFAULT)
        self.subscription_qr = self.create_subscription(
            String, '/qr_detection',
            self.qr_detection_callback, QOS_PROFILE_DEFAULT)
        self.subscription_signs = self.create_subscription(
            String, '/sign_board_detection',
            self.sign_board_callback, QOS_PROFILE_DEFAULT)
        self.subscription_intersection = self.create_subscription(
            Bool, '/intersection_detected',
            self.intersection_callback, QOS_PROFILE_DEFAULT)

        # ---- Publishers ----
        self.publisher_joy    = self.create_publisher(
            Joy, '/cerebri/in/joy', QOS_PROFILE_DEFAULT)
        self.publisher_server = self.create_publisher(
            ServerCommunication, '/ServerCommunication', QOS_PROFILE_DEFAULT)
        self.publisher_turn_intent = self.create_publisher(
            String, '/turn_intent', QOS_PROFILE_DEFAULT)

        # Debug publishers
        self.pub_lookahead  = self.create_publisher(
            PointStamped, '/debug/lookahead_point',  QOS_PROFILE_DEFAULT)
        self.pub_curvature  = self.create_publisher(
            Float32,       '/debug/curvature',        QOS_PROFILE_DEFAULT)
        self.pub_speed      = self.create_publisher(
            Float32,       '/debug/speed',            QOS_PROFILE_DEFAULT)
        self.pub_cte        = self.create_publisher(
            Float32,       '/debug/cte',              QOS_PROFILE_DEFAULT)
        self.pub_heading    = self.create_publisher(
            Float32,       '/debug/heading',          QOS_PROFILE_DEFAULT)
        self.pub_turn       = self.create_publisher(
            Float32,       '/debug/target_turn',      QOS_PROFILE_DEFAULT)

        # APF debug publishers
        self.pub_apf_rep_fx     = self.create_publisher(
            Float32, '/debug/apf_rep_fx',     QOS_PROFILE_DEFAULT)
        self.pub_apf_rep_fy     = self.create_publisher(
            Float32, '/debug/apf_rep_fy',     QOS_PROFILE_DEFAULT)
        self.pub_apf_repulsion  = self.create_publisher(
            Float32, '/debug/apf_repulsion',  QOS_PROFILE_DEFAULT)
        self.pub_apf_correction = self.create_publisher(
            Float32, '/debug/apf_correction', QOS_PROFILE_DEFAULT)

        # ---- Controller objects ----
        self.traj_follower = TrajectoryFollower(
            alpha_ema=self.get_parameter('ema_alpha').value)

        self.stanley = StanleyController(
            max_steer_angle=self.get_parameter('max_steer_angle').value,
            k_e             =self.get_parameter('stanley_k').value,
            max_steer_rate  =self.get_parameter('max_steer_rate').value,
            k_soft          =self.get_parameter('stanley_k_soft').value,
            k_ff            =self.get_parameter('stanley_k_ff').value,
            kd_yaw          =self.get_parameter('stanley_kd_yaw').value,
            wheelbase       =self.get_parameter('wheelbase').value)

        self.speed_controller = SpeedController(
            min_speed       =self.get_parameter('min_speed').value,
            max_speed       =self.get_parameter('max_speed').value,
            cte_brake_start =self.get_parameter('cte_brake_start').value,
            cte_brake_full  =self.get_parameter('cte_brake_full').value,
            a_lat_max       =self.get_parameter('a_lat_max').value)

        self.apf = APFController(
            k_rep           =self.get_parameter('apf_k_rep').value,
            d_max           =self.get_parameter('apf_d_max').value,
            d_max_intersect =self.get_parameter('apf_d_max_intersect').value,
            angle_min_deg   =self.get_parameter('apf_angle_min_deg').value,
            angle_max_deg   =self.get_parameter('apf_angle_max_deg').value)

        # ---- State ----
        self.target_speed    = 0.0
        self.target_turn     = 0.0
        self.lane_confidence = 1.0
        self.omega_meas      = 0.0   # measured yaw rate (rad/s) from odometry
        self.at_intersection = False  # bypasses CTE brake when True
        self.last_traj_time  = self.get_clock().now()

        # APF state — updated by lidar_callback, consumed by bezier_trajectory_callback
        self.latest_scan        = None
        self.apf_rep_fx         = 0.0
        self.apf_rep_fy         = 0.0
        self.apf_rep_magnitude  = 0.0
        self.apf_raw_correction = 0.0

        # ---- Stuck-recovery state ----
        # Triggered when the rover stops unintentionally (speed <= 0) for more
        # than STUCK_TIMEOUT_SEC seconds: reverse, then turn-and-drive forward.
        self.STUCK_TIMEOUT_SEC  = 5.0   # seconds before recovery kicks in
        self.REVERSE_DURATION   = 1.0   # seconds to reverse
        self.TURN_DURATION      = 1.0   # seconds to turn-and-drive forward
        self._stuck_since       = None  # when the rover first stopped
        self._recovery_phase    = 0     # 0=normal, 1=reversing, 2=turning-forward
        self._recovery_start    = None
        self._recovery_turn_dir = 1.0   # +1 = right, -1 = left (alternates each recovery)

        # 50 Hz drive timer — at 1.5 m/s a 20 Hz loop only updates steering every
        # 7.5 cm of travel; 50 Hz brings that down to ~3 cm.
        self.control_timer = self.create_timer(0.02, self.publish_drive_commands)
        self.get_logger().info(
            f"LineFollower ready – wheelbase={self.get_parameter('wheelbase').value:.4f} m")

    # ------------------------------------------------------------------
    # Timer callback
    # ------------------------------------------------------------------

    def _run_stuck_recovery(self, now):
        """
        Stuck-recovery state machine.

        Phases:
          0 – normal operation (not stuck).
          1 – reversing for REVERSE_DURATION seconds.
          2 – turning + driving forward for TURN_DURATION seconds.

        Returns True if a recovery override is active (caller should skip
        normal speed/turn computation and publish the recovery commands instead).
        """
        # ---------- Phase 0: watch for the rover becoming stuck ----------
        if self._recovery_phase == 0:
            if self.target_speed <= 0.0:
                # Rover is stopped unintentionally — start/keep the stuck timer.
                if self._stuck_since is None:
                    self._stuck_since = now
                else:
                    stopped_for = (now - self._stuck_since).nanoseconds / 1e9
                    if stopped_for >= self.STUCK_TIMEOUT_SEC:
                        self.get_logger().warn(
                            f"[RECOVERY] Rover stuck for {stopped_for:.1f}s — "
                            "starting recovery (reverse then turn).")
                        self._recovery_phase = 1
                        self._recovery_start = now
                        self._stuck_since = None
                        # Alternate turn direction each recovery attempt.
                        self._recovery_turn_dir *= -1.0
            else:
                # Moving normally — reset stuck timer.
                self._stuck_since = None
            return False  # no override; normal commands apply

        # ---------- Phase 1: reverse ----------
        if self._recovery_phase == 1:
            elapsed = (now - self._recovery_start).nanoseconds / 1e9
            if elapsed < self.REVERSE_DURATION:
                self.target_speed = -0.3   # reverse at 30% speed
                self.target_turn  =  0.0   # straight back
                return True
            else:
                # Transition to phase 2 (turn + forward).
                self.get_logger().info(
                    f"[RECOVERY] Reverse done — turning "
                    f"{'right' if self._recovery_turn_dir > 0 else 'left'} and moving forward.")
                self._recovery_phase = 2
                self._recovery_start = now

        # ---------- Phase 2: turn and drive forward ----------
        if self._recovery_phase == 2:
            elapsed = (now - self._recovery_start).nanoseconds / 1e9
            if elapsed < self.TURN_DURATION:
                self.target_speed =  0.4                      # gentle forward speed
                self.target_turn  =  self._recovery_turn_dir  # full turn in chosen direction
                return True
            else:
                self.get_logger().info("[RECOVERY] Recovery complete — resuming normal driving.")
                self._recovery_phase = 0
                self._recovery_start = None
                # Reset Stanley's prev_turn so it doesn't snap from recovery angle.
                self.stanley.prev_turn = self.target_turn

        return False

    def publish_drive_commands(self):
        now = self.get_clock().now()
        timeout_sec = self.get_parameter('timeout_ms').value / 1000.0
        dt = (now - self.last_traj_time).nanoseconds / 1e9

        if dt > timeout_sec:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Run stuck-recovery — if active it overrides target_speed/target_turn.
        self._run_stuck_recovery(now)

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]
        msg.axes    = [0.0, float(self.target_speed), 0.0, float(self.target_turn)]
        self.publisher_joy.publish(msg)

    # ------------------------------------------------------------------
    # Trajectory callback
    # ------------------------------------------------------------------

    def bezier_trajectory_callback(self, message):
        if not message.curves:
            return

        now = self.get_clock().now()
        dt = (now - self.last_traj_time).nanoseconds / 1e9
        if dt <= 0.0 or dt > 1.0:
            dt = 0.1  # nominal 10Hz fallback
        self.last_traj_time = now

        curve = message.curves[0]
        if len(curve.x) < 3 or len(curve.y) < 3:
            return

        c0 = (curve.x[0], curve.y[0])
        c1 = (curve.x[1], curve.y[1])
        c2 = (curve.x[2], curve.y[2])

        # 1. Update + re-sample (path cached inside TrajectoryFollower)
        self.traj_follower.update_trajectory(c0, c1, c2)

        # 2. Near-point CTE and heading (Stanley inputs)
        # Option A (Refined): Linear backward projection to the rover's axle (x = 0).
        # Quadratic extrapolation outside the Bezier's domain [0, 1] is mathematically volatile
        # and was likely yielding huge CTEs that triggered the safety brake.
        # This linear projection uses the nearest point and its tangent to find the true offset at x=0.
        if len(curve.x) >= 1 and len(curve.y) >= 1 and len(curve.yaw) >= 1:
            x0 = curve.x[0]
            y0 = curve.y[0]
            yaw0 = curve.yaw[0]
            
            # Project perpendicular distance from origin to the tangent line at (x0, y0)
            # This avoids the singularity of tan(yaw0) when yaw0 is near 90 degrees
            cte = y0 * math.cos(yaw0) - x0 * math.sin(yaw0)
            heading = yaw0

            # Subtract the curvature-induced (phantom) component.  On a road of
            # curvature k, a rover exactly on the centreline still measures
            # -k*x0^2/2 here, purely because the path is only known from x0 ahead:
            #   y(x) = k*x^2/2, yaw = k*x0  ->  cte = k*x0^2/2 - x0*(k*x0) = -k*x0^2/2
            # so add it back.  Without this the CTE brake fires on every corner and
            # caps speed at min_speed, which is fatal to the higher max_speed.
            if self.get_parameter('cte_curvature_compensation').value:
                kappa_near = self.traj_follower.curvature_at_lookahead(0.0)
                cte += 0.5 * kappa_near * x0 * x0
        else:
            cte = 0.0
            heading = 0.0

        # 3. Fix lookahead ordering bug: rough first pass to get speed-correct lookahead.
        #    Use last cycle's speed as a placeholder to get a rough kappa estimate,
        #    compute the new target_speed, then re-run lookahead with the updated speed.
        lookahead_min  = self.get_parameter('lookahead_min').value
        lookahead_gain = self.get_parameter('lookahead_gain').value

        # First pass: rough kappa using previous cycle's speed.
        # Also sample a preview point 0.10 m further ahead to catch curvature
        # that is approaching but hasn't reached the nominal lookahead yet.
        # Using max(kappa_rough, kappa_preview) triggers speed reduction ~1 frame
        # earlier — enough to start braking before the rover is already in the turn.
        rough_lookahead = lookahead_min + lookahead_gain * self.target_speed
        _, _, kappa_rough,   _ = self.traj_follower.get_lookahead(rough_lookahead)
        _, _, kappa_preview, _ = self.traj_follower.get_lookahead(rough_lookahead + 0.10)
        kappa_for_speed = kappa_rough if abs(kappa_rough) >= abs(kappa_preview) else kappa_preview

        # 4. Curvature-based + confidence-gated + CTE-boundary-protected speed
        # CTE brake is bypassed at intersections (large CTE expected while turning in)
        self.target_speed = self.speed_controller.compute_speed(
            kappa_for_speed, self.lane_confidence, cte=cte,
            at_intersection=self.at_intersection)

        # Second pass: final lookahead with this cycle's commanded speed.
        # Adaptive lookahead: shorten when APF detects a nearby obstacle so
        # the rover prioritises immediate clearance over forward progress.
        apf_rep_threshold = self.get_parameter('apf_rep_threshold').value
        if self.apf_rep_magnitude > apf_rep_threshold:
            lookahead_dist = lookahead_min          # tight horizon during avoidance
        else:
            lookahead_dist = lookahead_min + lookahead_gain * self.target_speed
        lookahead_pt, _, kappa, _ = self.traj_follower.get_lookahead(lookahead_dist)

        # 5. Stanley steering with k_soft, feed-forward, and yaw damping
        self.target_turn = self.stanley.compute_steering(
            heading, cte, self.target_speed, dt,
            kappa=kappa, omega_meas=self.omega_meas)

        # 5.5. APF fusion — blend repulsive correction additively with Stanley turn.
        #      Stanley handles lane-following; APF nudges the rover away from obstacles.
        apf_steer_weight  = self.get_parameter('apf_steer_weight').value
        apf_speed_penalty = self.get_parameter('apf_speed_penalty').value
        if self.apf_rep_magnitude > 1e-4:
            self.target_turn = max(TURN_MIN, min(TURN_MAX,
                self.target_turn + apf_steer_weight * self.apf_raw_correction))
            # Speed penalty: gentle ramp — never drops below min_speed so the rover
            # keeps moving while steering around the obstacle.
            rep_frac = min(1.0, self.apf_rep_magnitude / max(apf_rep_threshold, 1e-4))
            speed_scale = max(0.0, 1.0 - apf_speed_penalty * rep_frac)
            self.target_speed = max(
                self.speed_controller.min_speed,
                self.target_speed * speed_scale)

        # 6. Publish debug topics (use these to verify CTE sign convention)
        self.pub_curvature.publish(Float32(data=float(kappa)))
        self.pub_speed.publish(Float32(data=float(self.target_speed)))
        self.pub_cte.publish(Float32(data=float(cte)))
        self.pub_heading.publish(Float32(data=float(heading)))
        self.pub_turn.publish(Float32(data=float(self.target_turn)))

        pt_msg = PointStamped()
        pt_msg.header       = message.header
        pt_msg.point.x      = float(lookahead_pt[0])
        pt_msg.point.y      = float(lookahead_pt[1])
        pt_msg.point.z      = 0.0
        self.pub_lookahead.publish(pt_msg)

    # ------------------------------------------------------------------
    # Confidence callback
    # ------------------------------------------------------------------

    def confidence_callback(self, message):
        self.lane_confidence = float(message.data)

    def odom_callback(self, message):
        """Extract measured yaw rate from odometry for Stanley yaw damping."""
        self.omega_meas = float(message.twist.twist.angular.z)

    def intersection_callback(self, message):
        """Track whether the rover is currently at a detected intersection.
        When True the CTE brake is suspended — the rover is expected to be
        far from the lane centreline while it navigates the junction."""
        self.at_intersection = bool(message.data)

    # ------------------------------------------------------------------
    # Other callbacks (stubs for mission logic)
    # ------------------------------------------------------------------

    def lidar_callback(self, message):
        """
        Cache the latest LaserScan and pre-compute APF repulsion.

        Results are stored on self.apf_* and consumed by the next
        bezier_trajectory_callback invocation.  Publishing APF debug topics
        here keeps them at LiDAR rate for real-time monitoring.
        """
        self.latest_scan = message

        rep_fx, rep_fy, rep_magnitude = self.apf.compute_repulsion(
            message, at_intersection=self.at_intersection)

        self.apf_rep_fx         = rep_fx
        self.apf_rep_fy         = rep_fy
        self.apf_rep_magnitude  = rep_magnitude

        # Pre-compute the normalised steering correction from the repulsion direction.
        # Clamped to +-90 deg so a pure rearward push does not cause bizarre steering.
        if rep_magnitude > 1e-4:
            rep_angle = math.atan2(rep_fy, rep_fx)
            rep_angle = max(-PI / 2.0, min(PI / 2.0, rep_angle))
            # rep_fy > 0  => obstacle on right  => push left  => positive turn
            # rep_fy < 0  => obstacle on left   => push right => negative turn
            self.apf_raw_correction = max(
                TURN_MIN, min(TURN_MAX,
                              rep_angle / self.stanley.max_steer_angle))
        else:
            self.apf_raw_correction = 0.0

        # Publish APF debug topics at LiDAR rate
        self.pub_apf_rep_fx.publish(Float32(data=float(rep_fx)))
        self.pub_apf_rep_fy.publish(Float32(data=float(rep_fy)))
        self.pub_apf_repulsion.publish(Float32(data=float(rep_magnitude)))
        self.pub_apf_correction.publish(Float32(data=float(self.apf_raw_correction)))

    def server_communication_callback(self, message):
        if message.dest == 1:
            self.get_logger().info(f"Server message: {message.msg}")

    def send_server_update(self, text_msg: str):
        srv = ServerCommunication()
        srv.src  = 1
        srv.dest = 2
        srv.uid  = 100
        srv.ack  = 0
        srv.msg  = text_msg
        self.publisher_server.publish(srv)

    def qr_detection_callback(self, message):
        pass

    def sign_board_callback(self, message):
        sign_text = message.data.lower()
        intent_msg = String()
        if 'left' in sign_text:
            intent_msg.data = 'left'
            self.publisher_turn_intent.publish(intent_msg)
        elif 'right' in sign_text:
            intent_msg.data = 'right'
            self.publisher_turn_intent.publish(intent_msg)
        elif 'straight' in sign_text:
            intent_msg.data = 'straight'
            self.publisher_turn_intent.publish(intent_msg)


def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
