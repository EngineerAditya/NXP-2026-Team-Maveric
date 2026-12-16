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
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
import math
import re
import numpy as np
from enum import Enum
from typing import Tuple, List, Optional, Set, Dict

from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String, Float32, Bool
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from synapse_msgs.msg import BezierTrajectory

from b3rb_ros_line_follower.b3rb_ros_parking import ParkingPlanner

QOS_PROFILE_DEFAULT = 10
# Only the newest path is useful to the controller. Queuing old paths adds
# camera-to-actuator delay when image processing briefly falls behind.
QOS_LATEST = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)
# Latched QoS for the sign-board chain: this node starts last (8 s launch
# delay), so board readings published before t# Copyright 2024-2026 NXP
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
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
import math
import re
import numpy as np
from enum import Enum
from typing import Tuple, List, Optional, Set, Dict

from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import String, Float32, Bool
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from synapse_msgs.msg import BezierTrajectory


QOS_PROFILE_DEFAULT = 10
# Only the newest path is useful to the controller. Queuing old paths adds
# camera-to-actuator delay when image processing briefly falls behind.
QOS_LATEST = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)
# Latched QoS for the sign-board chain: this node starts last (8 s launch
# delay), so board readings published before then are only delivered if the
# topic is TRANSIENT_LOCAL on both ends.
QOS_LATCHED = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
PI = math.pi

# Control bounds
SPEED_MIN = 0.0
SPEED_MAX = 1.0
TURN_MIN  = -1.0
TURN_MAX  =  1.0

# Bezier sampling resolution
N_PATH_SAMPLES = 50

# QR Location mappings.  The server speaks UPPERCASE single letters (spec:
# msg "A"/"X"), so the letters are stored uppercase and sent verbatim.
LOC_RE = re.compile(r'\{LOC:\s*([A-Z_0-9]+)\}', re.IGNORECASE)
BUILDING_TO_LETTER = {
    'PATIENT_1': 'A', 'PATIENT_2': 'B', 'PATIENT_3': 'C',
    'HOSPITAL_1': 'X', 'HOSPITAL_2': 'Y', 'HOSPITAL_3': 'Z'
}
PATIENT_LETTERS  = {'A', 'B', 'C'}
HOSPITAL_LETTERS = {'X', 'Y', 'Z'}

# Signboard mappings
ARROW_MAP = {'L': 'left', 'R': 'right', 'U': 'straight'}


class MissionState(Enum):
    SEEKING = 1
    WAITING_ACK = 2
    WAITING_ASSIGNMENT = 3
    EXIT = 4


class MissionPhase(Enum):
    """Tracks what kind of building the rover is currently hunting."""
    PATIENT = 1   # seeking a patient building QR
    HOSPITAL = 2  # delivering to an assigned hospital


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
        self.fc0 = None
        self.fc1 = None
        self.fc2 = None

        # Pre-computed when trajectory is updated
        self.sampled_path: List[Tuple[float, float]] = []
        self.arc_lengths: List[float]   = []
        self.curvatures: List[float]    = []
        self.headings: List[float]      = []

        self.total_arc_length = 0.0

    def update_trajectory(self, c0: Tuple[float, float], c1: Tuple[float, float], c2: Tuple[float, float]) -> None:
        """EMA-filter the incoming Bezier points, then re-sample everything."""
        nc0, nc1, nc2 = np.array(c0), np.array(c1), np.array(c2)

        if self.fc0 is None:
            self.fc0, self.fc1, self.fc2 = nc0, nc1, nc2
        else:
            if self.alpha_ema == 1.0 and np.allclose(self.fc0, nc0) and np.allclose(self.fc1, nc1) and np.allclose(self.fc2, nc2):
                return
                
            a = self.alpha_ema
            self.fc0 = a * nc0 + (1 - a) * self.fc0
            self.fc1 = a * nc1 + (1 - a) * self.fc1
            self.fc2 = a * nc2 + (1 - a) * self.fc2

        self._resample()

    def _resample(self) -> None:
        """Pre-compute sampled path, arc lengths, curvatures, and headings."""
        n = N_PATH_SAMPLES
        ts = np.linspace(0.0, 1.0, n)

        P0, P1, P2 = self.fc0, self.fc1, self.fc2
        pts = (np.outer((1 - ts)**2, P0) +
               np.outer(2 * (1 - ts) * ts, P1) +
               np.outer(ts**2, P2))

        dp = (np.outer(2 * (1 - ts), P1 - P0) +
              np.outer(2 * ts, P2 - P1))

        ddp = 2.0 * (P2 - 2 * P1 + P0)

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc = np.concatenate([[0.0], np.cumsum(seg_lens)])

        x_dot, y_dot = dp[:, 0], dp[:, 1]
        x_ddot, y_ddot = ddp[0], ddp[1]
        denom = (x_dot**2 + y_dot**2)**1.5
        denom = np.where(denom < 1e-8, 1e-8, denom)
        kappa = (x_dot * y_ddot - y_dot * x_ddot) / denom

        headings = np.arctan2(dp[:, 1], dp[:, 0])

        self.sampled_path      = list(map(tuple, pts))
        self.arc_lengths       = arc.tolist()
        self.curvatures        = kappa.tolist()
        self.headings          = headings.tolist()
        self.total_arc_length  = float(arc[-1])

    def get_lookahead(self, lookahead_dist: float) -> Tuple[Tuple[float, float], float, float, float]:
        """
        Return (point, t_param, curvature, heading) at arc-length distance
        `lookahead_dist` along the path.
        """
        if not self.sampled_path:
            return (0.0, 0.0), 0.0, 0.0, 0.0

        arc = self.arc_lengths
        n   = len(arc)
        target = min(lookahead_dist, arc[-1])

        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if arc[mid] <= target:
                lo = mid
            else:
                hi = mid

        seg_len = arc[hi] - arc[lo]
        if seg_len < 1e-9:
            frac = 0.0
        else:
            frac = (target - arc[lo]) / seg_len

        px, py = self.sampled_path[lo]
        ex, ey = self.sampled_path[hi]
        pt = (px + frac * (ex - px), py + frac * (ey - py))

        # Actual Bezier parametric t (not just segment fraction)
        # Note: This is correct only because the Bezier is sampled uniformly in t
        # (via np.linspace). If we change to arc-length-uniform sampling,
        # this formula will break.
        t_param = (lo + frac) / max(n - 1, 1)

        kappa = self.curvatures[lo] + frac * (self.curvatures[hi] - self.curvatures[lo])

        h_lo = self.headings[lo]
        h_hi = self.headings[hi]
        sin_h = math.sin(h_lo) + frac * (math.sin(h_hi) - math.sin(h_lo))
        cos_h = math.cos(h_lo) + frac * (math.cos(h_hi) - math.cos(h_lo))
        heading = math.atan2(sin_h, cos_h)

        return pt, t_param, kappa, heading

    def curvature_at_lookahead(self, lookahead_dist: float) -> float:
        _, _, kappa, _ = self.get_lookahead(lookahead_dist)
        return kappa

    def max_abs_curvature(self, upto_dist: float) -> float:
        """Max |curvature| over the sampled path up to `upto_dist` arc length.

        Braking distance at 1.7 m/s is well over a metre, so the speed
        controller must see a turn long before the near-field sample does —
        otherwise it surges mid-turn whenever the local curvature momentarily
        reads straight, which is exactly the surge/brake shake.
        """
        if not self.curvatures:
            return 0.0
        k_max = 0.0
        for arc, k in zip(self.arc_lengths, self.curvatures):
            if arc > upto_dist:
                break
            if abs(k) > k_max:
                k_max = abs(k)
        return k_max


class StanleyController:
    """
    Stanley path tracking controller.
    """

    def __init__(self, max_steer_angle: float, k_e: float = 0.5,
                 max_steer_rate: float = 0.8, k_soft: float = 1.0,
                 k_ff: float = 0.0, kd_yaw: float = 0.0,
                 wheelbase: float = 0.225, k_heading: float = 1.0):
        self.max_steer_angle = max_steer_angle
        self.k_e             = k_e
        self.k_heading       = k_heading
        self.max_steer_rate  = max_steer_rate
        self.k_soft          = k_soft
        self.k_ff            = k_ff
        self.kd_yaw          = kd_yaw
        self.wheelbase       = wheelbase
        self.prev_turn       = 0.0

    def compute_steering(self, heading: float, cte: float, speed: float, dt: float,
                         kappa: float = 0.0, omega_meas: float = 0.0,
                         apf_norm: float = 0.0) -> float:
        v = self.k_soft + speed

        steer = self.k_heading * heading + math.atan2(self.k_e * cte, v)

        if abs(self.k_ff) > 1e-6:
            steer += self.k_ff * math.atan(kappa * self.wheelbase)

        if abs(self.kd_yaw) > 1e-6:
            omega_traj = kappa * speed
            steer -= self.kd_yaw * (omega_meas - omega_traj)

        raw_turn = max(TURN_MIN, min(TURN_MAX, steer / self.max_steer_angle))

        # APF repulsion is a normalized steering feed-forward; fold it in before
        # the rate limit so reactive steps cannot bypass the slew limiter (and
        # so prev_turn, set below, tracks what is actually commanded).
        if apf_norm != 0.0:
            raw_turn = max(TURN_MIN, min(TURN_MAX, raw_turn + apf_norm))

        max_delta = self.max_steer_rate * dt
        delta = raw_turn - self.prev_turn
        delta = max(-max_delta, min(max_delta, delta))
        turn  = self.prev_turn + delta
        self.prev_turn = turn
        return turn


class SpeedController:
    """
    Nonlinear curvature-based speed control with confidence gating and
    CTE-based boundary protection.
    """

    def __init__(self, min_speed: float, max_speed: float,
                 cte_brake_start: float = 0.12,
                 cte_brake_full:  float = 0.30,
                 curve_speed_k: List[float] = None,
                 curve_speed_v: List[float] = None,
                 max_accel: float = 0.35,
                 max_decel: float = 0.70):
        self.min_speed       = min_speed
        self.max_speed       = max_speed
        self.cte_brake_start = cte_brake_start
        self.cte_brake_full  = cte_brake_full
        self.max_accel       = max_accel   # m/s^2 — slower ramp-up
        self.max_decel       = max_decel   # m/s^2 — faster braking than accel
        self.prev_speed      = 0.0

        if curve_speed_k is None or curve_speed_v is None:
            self.curve_speed_map = [
                (0.00, 1.00), (0.30, 0.80), (1.00, 0.60), (2.00, 0.45), (4.00, 0.30)
            ]
        else:
            self.curve_speed_map = list(zip(curve_speed_k, curve_speed_v))

    def _curvature_fraction(self, curvature: float) -> float:
        k = abs(curvature)
        bps = self.curve_speed_map
        if k <= bps[0][0]:
            return bps[0][1]
        if k >= bps[-1][0]:
            return bps[-1][1]
        for i in range(len(bps) - 1):
            k0, s0 = bps[i]
            k1, s1 = bps[i + 1]
            if k0 <= k <= k1:
                frac = (k - k0) / (k1 - k0)
                return s0 + frac * (s1 - s0)
        return 0.0

    def _confidence_fraction(self, confidence: float) -> float:
        if confidence >= 0.90:
            return 1.00
        if confidence < 0.25:
            return 0.00
        return (confidence - 0.25) / (0.90 - 0.25) * (1.00 - 0.40) + 0.40

    def _cte_fraction(self, cte: float) -> float:
        c = abs(cte)
        if c <= self.cte_brake_start:
            return 1.0
        if c >= self.cte_brake_full:
            return 0.0
        return 1.0 - (c - self.cte_brake_start) / (self.cte_brake_full - self.cte_brake_start)

    def compute_speed(self, curvature: float, confidence: float = 1.0,
                      cte: float = 0.0, at_intersection: bool = False,
                      dt: float = 0.05, **kwargs) -> float:
        spd_frac  = self._curvature_fraction(curvature)
        conf_frac = self._confidence_fraction(confidence)
        cte_frac  = self._cte_fraction(cte)

        if conf_frac <= 0.0:
            self.prev_speed = 0.0
            return 0.0

        # Lateral offset is deliberate in any real turn (high curvature), not
        # just flagged junctions, so relax the CTE brake there too — but only
        # halfway: fully bypassing it lets the wheels ride over the border line.
        in_a_turn = at_intersection or abs(curvature) > 0.5
        effective_cte_frac = max(cte_frac, 0.5) if in_a_turn else cte_frac
        raw = float(max(self.min_speed, min(self.max_speed,
                     self.max_speed * min(spd_frac, conf_frac, effective_cte_frac))))

        # Mirror the steering slew limiter: ramp toward the curvature-commanded
        # speed with separate accel/decel, so transitions are smooth instead of
        # cliff-edged. Downstream safety overrides (turn cap, APF, front brake)
        # still cut hard past this on genuine events.
        rate = self.max_accel if raw > self.prev_speed else self.max_decel
        max_delta = rate * dt
        delta = max(-max_delta, min(max_delta, raw - self.prev_speed))
        out = self.prev_speed + delta
        self.prev_speed = out
        return out

    def sync_command(self, speed: float) -> None:
        """Start the next ramp from the speed actually sent to the rover."""
        self.prev_speed = min(self.max_speed, max(0.0, speed))


class FrontDistanceFilter:
    """Reject isolated soft-brake LiDAR rays while preserving an immediate stop.

    A close ray is acted on immediately, including any ray inside the full-stop
    distance. A farther return must have a neighbouring ray or persist in the
    next scan. Clearance is released gradually so threshold noise cannot
    alternate the throttle.
    """

    def __init__(self):
        self.distance = float('inf')
        self.raw_distance = float('inf')
        self.last_time = None
        self.last_candidate = None

    def update(self, scan: LaserScan, now_sec: float,
               brake_start: float, full_stop: float) -> float:
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        valid = ((np.abs(angles) <= math.radians(22.5)) & np.isfinite(ranges)
                 & (ranges > max(0.05, scan.range_min)))
        if math.isfinite(scan.range_max):
            valid &= ranges < scan.range_max

        nearest = float('inf')
        nearest_angle = None
        if np.any(valid):
            indices = np.flatnonzero(valid)
            nearest_idx = indices[np.argmin(ranges[indices])]
            nearest = float(ranges[nearest_idx])
            nearest_angle = float(angles[nearest_idx])
        self.raw_distance = nearest

        confirmed = float('inf')
        # Do not wait for confirmation when clearance is already limited. The
        # confirmation zone is only the outer 0.25 m of the soft-brake range.
        if nearest <= max(full_stop, brake_start - 0.25):
            confirmed = nearest
        elif nearest < brake_start:
            for i in np.flatnonzero(valid[:-1] & valid[1:]):
                a, b = ranges[i], ranges[i + 1]
                if max(a, b) < brake_start and abs(a - b) <= 0.25:
                    confirmed = min(confirmed, float(max(a, b)))
            if (self.last_candidate is not None
                    and 0.0 <= now_sec - self.last_candidate[0] <= 0.3
                    and abs(nearest_angle - self.last_candidate[1]) <= math.radians(5)
                    and abs(nearest - self.last_candidate[2]) <= 0.5):
                confirmed = min(confirmed, nearest)

        self.last_candidate = ((now_sec, nearest_angle, nearest)
                               if nearest < brake_start else None)
        if confirmed < self.distance:
            self.distance = confirmed
        elif self.last_time is not None and math.isfinite(self.distance):
            elapsed = max(0.0, min(now_sec - self.last_time, 0.2))
            self.distance = min(confirmed, self.distance + 2.0 * elapsed)
            if self.distance >= brake_start:
                self.distance = float('inf')
        self.last_time = now_sec
        return self.distance


def _apf_steer_correction(rep_fx: float, rep_fy: float, max_steer_angle: float) -> float:
    """Normalized steering away from the APF repulsion force ([-1, 1]).

    A frontal obstacle's repulsion points straight back (rep_fx < 0, rep_fy ~ 0);
    atan2(rep_fy, rep_fx) then returns ~±pi, which the ±pi/2 clamp snaps to a
    full-lock steer on whichever side the last bit of lateral noise happened to
    fall — the weave into obstacles. Using |rep_fx| as the forward baseline
    yields the true lateral angle in (-pi/2, pi/2): ~0 for a dead-ahead obstacle
    (brake instead of steer), proportional for offset obstacles.
    """
    rep_angle = math.atan2(rep_fy, abs(rep_fx))
    rep_angle = max(-PI / 2.0, min(PI / 2.0, rep_angle))
    return max(TURN_MIN, min(TURN_MAX, rep_angle / max_steer_angle))


class APFController:
    """
    Artificial Potential Fields (APF) obstacle avoidance.
    """

    def __init__(self, k_rep: float, d_max: float, d_max_intersect: float,
                 angle_min_deg: float = -120.0, angle_max_deg: float = 120.0,
                 min_dist: float = 0.05):
        self.k_rep            = k_rep
        self.d_max            = d_max
        self.d_max_intersect  = d_max_intersect
        self.angle_min_rad    = math.radians(angle_min_deg)
        self.angle_max_rad    = math.radians(angle_max_deg)
        self.min_dist         = min_dist

    def compute_repulsion(self, scan_msg: Optional[LaserScan], at_intersection: bool = False) -> Tuple[float, float, float]:
        if scan_msg is None:
            return 0.0, 0.0, 0.0

        d_max  = self.d_max_intersect if at_intersection else self.d_max
        ranges = np.array(scan_msg.ranges)
        angles = scan_msg.angle_min + np.arange(len(ranges)) * scan_msg.angle_increment
        
        valid_mask = (
            (angles >= self.angle_min_rad) & (angles <= self.angle_max_rad) &
            np.isfinite(ranges) & (ranges > self.min_dist) & (ranges < d_max)
        )
        
        valid_ranges = ranges[valid_mask]
        valid_angles = angles[valid_mask]
        
        if len(valid_ranges) == 0:
            return 0.0, 0.0, 0.0
            
        f_mag = self.k_rep * (1.0 / valid_ranges - 1.0 / d_max) / (valid_ranges ** 2)
        # Cap f_mag to prevent explosive forces very close to min_dist
        max_f_mag = self.k_rep * (1.0 / self.min_dist - 1.0 / d_max) / (self.min_dist ** 2)
        f_mag = np.clip(f_mag, 0.0, max_f_mag)
        
        obs_x = valid_ranges * np.cos(valid_angles)
        obs_y = valid_ranges * np.sin(valid_angles)
        
        norm = np.hypot(obs_x, obs_y) + 1e-9
        
        rep_fx = np.sum(-f_mag * obs_x / norm)
        rep_fy = np.sum(-f_mag * obs_y / norm)

        rep_magnitude = float(np.hypot(rep_fx, rep_fy))
        return float(rep_fx), float(rep_fy), rep_magnitude


class MissionManager:
    """
    Manages the high-level state machine, target sequencing,
    QR code detection, sign board commands, and server communication.
    """
    def __init__(self, node: Node):
        self.node = node
        self.state = MissionState.SEEKING
        self.mission_phase = MissionPhase.PATIENT  # start by looking for Patient 1

        # Target tracking — kept separate to avoid ambiguity.
        # current_patient_target: letter of the patient we are currently hunting ('A', 'B', 'C').
        # current_hospital_target: letter of the hospital the server assigned ('X', 'Y', 'Z'),
        #                          or None when not yet assigned.
        self.current_patient_target: str = 'A'          # first patient is always 'A'
        self.current_hospital_target: Optional[str] = None
        self.used_targets: Set[str] = set()

        self.qr_consecutive_count = 0
        self.last_qr: Optional[str] = None
        self.qr_thresh = self.node.get_parameter('qr_thresh').value

        self.last_sign_arrow: Optional[str] = None
        self.last_sign_map: Optional[Dict[str, str]] = None   # board that produced the lock

        # OUR uid counter: a NEW uid per new arrival message; retries of an
        # unacked arrival reuse it.  Starts at 10 so the first arrival is 11.
        self.msg_uid = 10
        self.last_sent_msg: str = ""
        self.last_arrival_msg_time = self.node.get_clock().now()
        self.hold_position = False

        # The server runs its OWN uid counter for its payloads; we echo it in
        # our acks and use it to drop duplicate deliveries (re-sent because our
        # ack was lost) without re-processing them.
        self.last_server_uid: Optional[int] = None

        self.server_retry_count = 0
        self.MAX_RETRIES = 5
        self.ack_timeout_sec = self.node.get_parameter('ack_timeout_sec').value
        self.waiting_assignment_timeout_sec = self.node.get_parameter('waiting_assignment_timeout_sec').value
        self.last_assignment_wait_time: Optional[rclpy.time.Time] = None

        self.front_distance = float('inf')
        self._drive_log_counter = 0    # throttle debug prints to ~1 Hz

    def _send_arrival(self, letter: str, now: rclpy.time.Time) -> None:
        """Report an arrival; server transport is disabled in this workspace."""
        self.node.get_logger().warn(
            f"Server communication is disabled; QR arrival '{letter}' was not sent.")

    def process_timer(self, now: rclpy.time.Time) -> None:
        """Called by the main drive loop to handle timeouts."""
        if self.state == MissionState.WAITING_ASSIGNMENT:
            # Escape hatch: if the server never sends an assignment, resume after timeout.
            if self.last_assignment_wait_time is not None:
                elapsed = (now - self.last_assignment_wait_time).nanoseconds / 1e9
                if elapsed > self.waiting_assignment_timeout_sec:
                    self.node.get_logger().warn(
                        f"No server assignment received after {elapsed:.1f}s. Resuming movement.")
                    self.hold_position = False
                    self.last_assignment_wait_time = None
                    self.state = MissionState.SEEKING

        elif self.state == MissionState.WAITING_ACK:
            if (now - self.last_arrival_msg_time).nanoseconds / 1e9 > self.ack_timeout_sec:
                self.server_retry_count += 1
                if self.server_retry_count > self.MAX_RETRIES:
                    self.node.get_logger().error(
                        "Max server retries exceeded. Unblocking rover and waiting for assignment.")
                    self.server_retry_count = 0
                    self.hold_position = False          # ← unfreeze so rover keeps moving
                    self.state = MissionState.WAITING_ASSIGNMENT
                    self.last_assignment_wait_time = now
                else:
                    self.node.get_logger().info(
                        f"ACK timeout. Resending '{self.last_sent_msg}'... (Retry {self.server_retry_count})")
                    self.send_server_update(self.last_sent_msg)
                    self.last_arrival_msg_time = now

    def send_server_update(self, text_msg: str) -> None:
        self.node.get_logger().warn(
            f"Server communication is disabled; not sending '{text_msg}'.")

    def send_ack(self, uid: int) -> None:
        self.node.get_logger().warn(
            f"Server communication is disabled; not acknowledging uid={uid}.")

    def on_qr_detected(self, raw_data: str, now: rclpy.time.Time) -> None:
        """Validate QR codes for the current mission phase and report matches."""
        self.node.get_logger().info(f"[QR_DEBUG] Received raw QR data: {raw_data}")

        # Only act in SEEKING or EXIT states; ignore while waiting for server.
        if self.state not in (MissionState.SEEKING, MissionState.EXIT):
            return

        m = LOC_RE.search(raw_data)
        qr_text = BUILDING_TO_LETTER.get(m.group(1).upper()) if m else None

        if qr_text is None:
            self.node.get_logger().info(
                f"[QR_DEBUG] Regex failed to match or mapping not found for: {raw_data}")
            return

        # Consecutive-frame debounce
        if qr_text == self.last_qr:
            self.qr_consecutive_count += 1
        else:
            self.last_qr = qr_text
            self.qr_consecutive_count = 1

        if self.qr_consecutive_count < self.qr_thresh:
            return  # not yet stable

        if self.state == MissionState.EXIT:
            return  # No further delivery QR is relevant after mission exit.

        # -------- PATIENT QR (SEEKING, PATIENT phase) --------
        if self.mission_phase == MissionPhase.PATIENT:
            if qr_text not in PATIENT_LETTERS:
                self.node.get_logger().info(
                    f"[QR_DEBUG] PATIENT phase: '{qr_text}' is not a patient QR. Ignoring.")
                return
            if qr_text != self.current_patient_target.upper():
                self.node.get_logger().info(
                    f"[QR_DEBUG] Ignored patient '{qr_text}': expected '{self.current_patient_target}'")
                return
            if qr_text in {t.upper() for t in self.used_targets}:
                self.node.get_logger().info(
                    f"[QR_DEBUG] Ignored '{qr_text}': already visited")
                return

            self.node.get_logger().info(f"Patient QR '{qr_text}' confirmed.")
            self.qr_consecutive_count = 0
            self._send_arrival(qr_text, now)
            return

        # -------- HOSPITAL QR (SEEKING, HOSPITAL phase) --------
        if self.mission_phase == MissionPhase.HOSPITAL:
            if qr_text not in HOSPITAL_LETTERS:
                self.node.get_logger().info(
                    f"[QR_DEBUG] HOSPITAL phase: '{qr_text}' is not a hospital QR. Ignoring.")
                return
            if self.current_hospital_target is None:
                self.node.get_logger().warn(
                    "[QR_DEBUG] Hospital QR scanned but current_hospital_target is None — ignoring.")
                return
            if qr_text != self.current_hospital_target.upper():
                self.node.get_logger().warn(
                    f"[QR_DEBUG] WRONG HOSPITAL: scanned '{qr_text}', assigned is "
                    f"'{self.current_hospital_target}'. NOT sending to server.")
                return

            self.node.get_logger().info(
                f"Hospital QR '{qr_text}' confirmed (matches assignment).")
            self.qr_consecutive_count = 0
            self._send_arrival(qr_text, now)


    def _start_new_leg(self) -> None:
        """Clear per-leg latches when the server hands us a new destination."""
        self.qr_consecutive_count = 0
        self.last_sign_arrow = None
        self.last_sign_map = None
        self.node.last_turn_intent = 'straight'   # last leg's direction must not steer this leg's recovery
        self.last_assignment_wait_time = None
        self.hold_position = False

    def on_server_communication(self, _message: object) -> None:
        """Server messages are unavailable in this workspace."""
        self.node.get_logger().warn(
            "Server communication is disabled; ignoring incoming server data.")

    def on_sign_board(self, raw_data: str) -> None:
        """Handle sign board messages and publish turn intent."""
        if self.state not in (MissionState.SEEKING, MissionState.EXIT):
            return

        sign_map = {}
        for tok in raw_data.split():
            parts = tok.split('=')
            if len(parts) == 2:
                sign_map[parts[0]] = parts[1]
        if not sign_map:
            return

        if self.last_sign_arrow is not None:
            if sign_map == self.last_sign_map:
                return  # same board re-read — stay locked for this junction
            # A different letter->arrow map is a NEW gantry: the locked
            # junction is behind us even if the post-turn reset has not fired
            # yet, so release the lock and read this board.
            self.last_sign_arrow = None

        # Select the sign letter based on current mission phase.
        if self.mission_phase == MissionPhase.PATIENT:
            active_target = self.current_patient_target
        elif self.mission_phase == MissionPhase.HOSPITAL:
            active_target = self.current_hospital_target
        if not active_target:
            return

        code = sign_map.get(active_target.upper())
        if code is None:
            self.node.get_logger().debug(
                f"[SIGN] No direction for '{active_target.upper()}' in: {raw_data}")
            return
        if code not in ARROW_MAP:
            return

        arrow = ARROW_MAP[code]
        self.node.pending_turn_reset = False
        self.node.publisher_turn_intent.publish(String(data=arrow))
        if arrow in ('left', 'right'):
            self.node.last_turn_intent = arrow   # stuck-recovery steers this way
        self.last_sign_arrow = arrow
        self.last_sign_map = sign_map
        self.node.get_logger().info(
            f"[SIGN] Locked '{arrow}' for target '{active_target.upper()}'")


class LineFollower(Node):
    """
    Core controller node for the B3RB buggy.
    Uses Pure Pursuit with arc-length lookahead and confidence-gated speed control.
    """

    def __init__(self):
        super().__init__('line_follower')
        self.get_logger().warn(
            "Server communication is disabled: synapse_msgs/msg/ServerCommunication "
            "is unavailable; lane following and onboard sensors remain active.")

        # ---- ROS Parameters ----
        self.declare_parameter('wheelbase',        0.225)
        self.declare_parameter('max_steer_angle',  0.50)
        # Mechanical alignment trim.  Positive is left, matching Joy axis 3.
        # The front-right wheel points slightly outward, so retain a 5 degree
        # left correction while the rover is being driven.
        self.declare_parameter('steering_bias_deg', 5.0)
        self.declare_parameter('max_steer_rate',   2.50)  # normalized turn command per second
        self.declare_parameter('stanley_heading_gain', 0.85)
        self.declare_parameter('stanley_k',        0.45)
        self.declare_parameter('stanley_k_soft',   0.55)
        self.declare_parameter('stanley_k_ff',     0.15)
        self.declare_parameter('stanley_kd_yaw',   0.20)
        self.declare_parameter('min_speed',        0.20)
        self.declare_parameter('max_speed',        0.50)
        self.declare_parameter('lookahead_min',    0.18)
        self.declare_parameter('lookahead_gain',   0.08)
        self.declare_parameter('ema_alpha',        0.40)  # reduced smoothing lag on trajectory for timely steering
        self.declare_parameter('timeout_ms',       200)
        # If the camera is still reporting frames but cannot form a lane path,
        # crawl briefly at min_speed on the last steering command to reacquire.
        # A sustained loss then falls through to normal stuck recovery.
        self.declare_parameter('no_line_crawl_duration_sec', 2.0)
        self.declare_parameter('cte_brake_start',  0.15)
        self.declare_parameter('cte_brake_full',   0.35)
        # Slow through detected turns so steering has time to track the lane.
        self.declare_parameter('turn_speed_cap',   0.30)
        # Speed-command slew limiting, mirrors the steering limiter.
        self.declare_parameter('max_accel',        2.0)   # m/s^2 — slower ramp-up
        self.declare_parameter('max_decel',        3.5)   # m/s^2 — faster braking than accel

        self.declare_parameter('curve_speed_k_breakpoints', [0.0, 0.3, 1.0, 2.0, 4.0])
        self.declare_parameter('curve_speed_v_fractions', [1.0, 0.70, 0.50, 0.40, 0.40])
        self.declare_parameter('qr_thresh', 1)
        # Spec: no server quick-ack -> resend at 1 s intervals, at least 5 messages.
        self.declare_parameter('ack_timeout_sec', 1.0)
        self.declare_parameter('waiting_assignment_timeout_sec', 15.0)

        # ---- APF Parameters ----
        # Moderated APF parameters so obstacle avoidance gives enough offset for
        # cones without steering the rover off the track.
        self.declare_parameter('apf_k_rep',           0.45)  # balanced repulsion force
        self.declare_parameter('apf_d_max',           1.00)  # lookahead obstacle range
        self.declare_parameter('apf_d_max_intersect', 0.55)
        # Narrow the APF field of view so it ignores cones safely on the side of the road.
        # This prevents it from being pushed off-track or threading between side cones.
        self.declare_parameter('apf_angle_min_deg',  -60.0)
        self.declare_parameter('apf_angle_max_deg',   60.0)
        self.declare_parameter('apf_steer_weight',    0.18)  # balanced steering weight
        self.declare_parameter('apf_speed_penalty',   0.15)
        self.declare_parameter('apf_rep_threshold',   0.30)
        self.declare_parameter('apf_min_dist',        0.05)
        # Front-obstacle emergency braking thresholds.  Wider than before so the
        # rover has enough distance to actually stop before contact.
        self.declare_parameter('front_brake_start_m', 1.10)  # begin braking (m)
        self.declare_parameter('front_full_stop_m',   0.55)  # full stop (m)

        # ---- Subscriptions ----
        self.subscription_vectors = self.create_subscription(
            BezierTrajectory, '/bezier_trajectory',
            self.bezier_trajectory_callback, QOS_LATEST)
        self.subscription_confidence = self.create_subscription(
            Float32, '/lane_confidence',
            self.confidence_callback, QOS_LATEST)
        self.subscription_lidar = self.create_subscription(
            LaserScan, '/scan',
            self.lidar_callback, QOS_PROFILE_DEFAULT)
        # Cerebri publishes odometry here; nothing publishes plain /odom in
        # this stack, which left omega_meas at 0 and disabled the yaw damping.
        self.subscription_odom = self.create_subscription(
            Odometry, '/cerebri/out/odometry',
            self.odom_callback, QOS_PROFILE_DEFAULT)
        self.subscription_qr = self.create_subscription(
            String, '/qr_detection',
            self.qr_detection_callback, QOS_PROFILE_DEFAULT)
        self.subscription_signs = self.create_subscription(
            String, '/sign_board_detection',
            self.sign_board_callback, QOS_LATCHED)
        self.subscription_intersection = self.create_subscription(
            Bool, '/intersection_detected',
            self.intersection_callback, QOS_PROFILE_DEFAULT)
        # ---- Publishers ----
        self.publisher_joy    = self.create_publisher(
            Joy, '/cerebri/in/joy', QOS_PROFILE_DEFAULT)
        self.publisher_turn_intent = self.create_publisher(
            String, '/turn_intent', QOS_LATCHED)
        # Debug publishers
        self.pub_lookahead  = self.create_publisher(PointStamped, '/debug/lookahead_point',  QOS_PROFILE_DEFAULT)
        self.pub_curvature  = self.create_publisher(Float32, '/debug/curvature', QOS_PROFILE_DEFAULT)
        self.pub_speed      = self.create_publisher(Float32, '/debug/speed', QOS_PROFILE_DEFAULT)
        self.pub_drive_speed = self.create_publisher(Float32, '/debug/drive_speed', QOS_PROFILE_DEFAULT)
        self.pub_actual_speed = self.create_publisher(Float32, '/debug/actual_speed', QOS_PROFILE_DEFAULT)
        self.pub_trajectory_age = self.create_publisher(Float32, '/debug/trajectory_age', QOS_PROFILE_DEFAULT)
        self.pub_front_distance = self.create_publisher(Float32, '/debug/front_distance', QOS_PROFILE_DEFAULT)
        self.pub_front_distance_raw = self.create_publisher(Float32, '/debug/front_distance_raw', QOS_PROFILE_DEFAULT)
        self.pub_cte        = self.create_publisher(Float32, '/debug/cte', QOS_PROFILE_DEFAULT)
        self.pub_heading    = self.create_publisher(Float32, '/debug/heading', QOS_PROFILE_DEFAULT)
        self.pub_turn       = self.create_publisher(Float32, '/debug/target_turn', QOS_PROFILE_DEFAULT)
        self.pub_apf_rep_fx     = self.create_publisher(Float32, '/debug/apf_rep_fx', QOS_PROFILE_DEFAULT)
        self.pub_apf_rep_fy     = self.create_publisher(Float32, '/debug/apf_rep_fy', QOS_PROFILE_DEFAULT)
        self.pub_apf_repulsion  = self.create_publisher(Float32, '/debug/apf_repulsion', QOS_PROFILE_DEFAULT)
        self.pub_apf_correction = self.create_publisher(Float32, '/debug/apf_correction', QOS_PROFILE_DEFAULT)
        # ---- Controller objects ----
        self.traj_follower = TrajectoryFollower(
            alpha_ema=self.get_parameter('ema_alpha').value)

        self.stanley = StanleyController(
            max_steer_angle=self.get_parameter('max_steer_angle').value,
            k_heading      =self.get_parameter('stanley_heading_gain').value,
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
            curve_speed_k   =self.get_parameter('curve_speed_k_breakpoints').value,
            curve_speed_v   =self.get_parameter('curve_speed_v_fractions').value,
            max_accel       =self.get_parameter('max_accel').value,
            max_decel       =self.get_parameter('max_decel').value)
        self.front_distance_filter = FrontDistanceFilter()

        self.apf = APFController(
            k_rep           =self.get_parameter('apf_k_rep').value,
            d_max           =self.get_parameter('apf_d_max').value,
            d_max_intersect =self.get_parameter('apf_d_max_intersect').value,
            angle_min_deg   =self.get_parameter('apf_angle_min_deg').value,
            angle_max_deg   =self.get_parameter('apf_angle_max_deg').value,
            min_dist        =self.get_parameter('apf_min_dist').value)

        self.mission_manager = MissionManager(self)
        # ---- State ----
        self.target_speed    = 0.0
        self.target_turn     = 0.0
        self.last_valid_turn = 0.0
        self.line_loss_since = None
        self.line_loss_active = False
        self.lane_confidence = 1.0
        self.omega_meas      = 0.0
        self.at_intersection = False
        self.was_in_intersection = False
        self.pending_turn_reset = False
        self.intersection_exit_time = self.get_clock().now()
        
        now = self.get_clock().now()
        self.last_traj_time  = now
        self.last_scan_time  = now
        self.last_conf_time  = now
        self.last_odom_time  = now
        self.last_intersection_time = now

        self.apf_rep_fx         = 0.0
        self.apf_rep_fy         = 0.0
        self.apf_rep_magnitude  = 0.0
        self.apf_raw_correction = 0.0
        self._drive_log_counter = 0

        # ---- Stuck-recovery state ----
        # Triggered when the rover stops unintentionally (commanded speed ~0
        # in SEEKING/EXIT with no hold) for more than STUCK_TIMEOUT_SEC:
        # reverse briefly, then turn-and-drive forward toward the last sign
        # intent.  A changed viewpoint lets the corridor tracker re-acquire,
        # breaking the confidence-zero freeze that otherwise lasts forever.
        self.STUCK_TIMEOUT_SEC  = 5.0   # seconds stopped before recovery kicks in
        self.REVERSE_DURATION   = 1.0   # seconds to reverse
        self.TURN_DURATION      = 1.0   # seconds to turn-and-drive forward
        self.REVERSE_SPEED      = 0.5   # m/s while backing up
        self.RECOVERY_FWD_SPEED = 0.7   # m/s during the turn-forward phase
        self._stuck_since       = None  # when the rover first stopped
        self._recovery_phase    = 0     # 0=normal, 1=reversing, 2=path-following forward
        self._recovery_start    = None
        self._recovery_count    = 0
        self.last_turn_intent   = 'straight'

        # Send the latest trajectory command at 20 Hz. The camera callback
        # updates the target independently whenever a fresh frame arrives.
        self.control_timer = self.create_timer(0.05, self.publish_drive_commands)
        self.get_logger().info(
            f"LineFollower ready – wheelbase={self.get_parameter('wheelbase').value:.4f} m")

    def _update_stuck_recovery(self, now: rclpy.time.Time) -> bool:
        """Reverse-and-turn escape from unintended stops.

        The confidence gate can freeze the rover with the border line filling
        the camera's near view; a stationary camera never re-acquires, so the
        stop is permanent without intervention.  Phase 1 backs straight up,
        phase 2 drives forward steering toward the last sign-board intent.
        Returns True while recovery owns speed/turn.
        """
        mm = self.mission_manager
        t = now.nanoseconds / 1e9

        # A stop caused by the front emergency brake is an intentional halt in
        # front of an obstacle, NOT "stuck". Letting recovery re-throttle here
        # drives the rover forward into the very cone that stopped it.
        front_d = self.mission_manager.front_distance
        obstacle_present = front_d < float(
            self.get_parameter('front_brake_start_m').value)

        if self._recovery_phase == 1:
            if t - self._recovery_start >= self.REVERSE_DURATION:
                self.get_logger().info(
                    '[RECOVERY] reversing done — handing Phase 2 to Stanley/edge-vector path.')
                self._recovery_phase = 2
                self._recovery_start = t
            else:
                self.target_speed = -self.REVERSE_SPEED
                self.target_turn = 0.0
                return True
        if self._recovery_phase == 2:
            if t - self._recovery_start >= self.TURN_DURATION:
                self.get_logger().info('[RECOVERY] done — resuming normal control.')
                self._recovery_phase = 0
                self._stuck_since = None
                return False
            # Phase 2: defer steering to the Stanley/Bezier path controller.
            # bezier_trajectory_callback has already written self.target_turn
            # from the live edge-vector path, so we only floor the speed here
            # to guarantee the rover actually moves when confidence is low.
            # The brake owns speed when an obstacle is ahead: never floor the
            # recovery speed above what bezier_trajectory_callback allowed.
            if not obstacle_present and self.target_speed < self.RECOVERY_FWD_SPEED:
                self.target_speed = self.RECOVERY_FWD_SPEED
            return True

        # Arm only on unintended stops, never while a mission hold is active.
        eligible = (
            mm.state in (MissionState.SEEKING, MissionState.EXIT)
            and not mm.hold_position
        )
        # obstacle_present is intentionally NOT part of this gate. A front-brake
        # stop pinned by a static obstacle would otherwise reset _stuck_since on
        # every tick forever, since front_distance cannot recover without the
        # rover moving. Phase 1 always reverses (moving away from a frontal
        # obstacle, which is safe); Phase 2 below still independently refuses to
        # floor speed forward while obstacle_present is true.
        if not eligible or abs(self.target_speed) > 0.05:
            self._stuck_since = None
            return False
        if self._stuck_since is None:
            self._stuck_since = t
            return False
        if t - self._stuck_since >= self.STUCK_TIMEOUT_SEC:
            self._recovery_count += 1
            self.get_logger().warn(
                f'[RECOVERY] #{self._recovery_count}: stopped '
                f'{self.STUCK_TIMEOUT_SEC:.0f}s in {mm.state.name} — reversing '
                f'{self.REVERSE_DURATION:.0f}s, then handing steering to Stanley/edge-vector path.')
            self._recovery_phase = 1
            self._recovery_start = t
            self._stuck_since = None
            self.target_speed = -self.REVERSE_SPEED
            self.target_turn = 0.0
            return True
        return False

    def _check_watchdogs(self, now: rclpy.time.Time) -> None:
        """Check for stale inputs and apply safe fallbacks."""
        timeout_sec = self.get_parameter('timeout_ms').value / 1000.0
        
        if (now - self.last_scan_time).nanoseconds / 1e9 > timeout_sec:
            self.apf_rep_fx = 0.0
            self.apf_rep_fy = 0.0
            self.apf_rep_magnitude = 0.0
            self.apf_raw_correction = 0.0
            
        if (now - self.last_conf_time).nanoseconds / 1e9 > timeout_sec:
            self.lane_confidence = 0.0
            
        if (now - self.last_odom_time).nanoseconds / 1e9 > timeout_sec:
            self.omega_meas = 0.0
            
        if (now - self.last_intersection_time).nanoseconds / 1e9 > timeout_sec:
            self.at_intersection = False

    def publish_drive_commands(self) -> None:
        now = self.get_clock().now()
        
        if self.pending_turn_reset:
            now_sec = now.nanoseconds / 1e9
            exit_sec = self.intersection_exit_time.nanoseconds / 1e9
            if (now_sec - exit_sec) >= 3.0:
                self.get_logger().info("Turn completed (3.0s after intersection exit) — clearing turn intent to 'straight' and resetting sign lock.")
                self.publisher_turn_intent.publish(String(data='straight'))
                self.mission_manager.last_sign_arrow = None
                self.last_turn_intent = 'straight'   # consumed — don't let recovery replay it at the next junction
                self.pending_turn_reset = False

        self._check_watchdogs(now)
        self.mission_manager.process_timer(now)

        timeout_sec = self.get_parameter('timeout_ms').value / 1000.0
        dt = (now - self.last_traj_time).nanoseconds / 1e9
        self.pub_trajectory_age.publish(Float32(data=float(dt)))

        # A fresh zero-confidence message means the camera is alive but did
        # not find a usable path. Track that separately from a dead camera or
        # stale confidence stream; only the former gets a short search crawl.
        confidence_age = (now - self.last_conf_time).nanoseconds / 1e9
        fresh_no_path = (
            confidence_age <= timeout_sec
            and self.lane_confidence < 0.25
            and dt > timeout_sec
        )
        if fresh_no_path:
            if self.line_loss_since is None:
                self.line_loss_since = now
        else:
            self.line_loss_since = None
        self.line_loss_active = fresh_no_path

        if dt > timeout_sec:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Override speed/turn based on mission state — these take priority over trajectory.
        if self.mission_manager.hold_position:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Give a briefly lost lane a small forward motion to bring the road
        # edge back into the camera's usable region. Hold the last valid turn
        # rather than introducing a lateral search sweep, especially at
        # intersections. Mission holds and obstacle
        # braking still take precedence.
        if (self.line_loss_active
                and not self.mission_manager.hold_position
                and self.mission_manager.state in
                (MissionState.SEEKING, MissionState.EXIT)):
            loss_sec = (now - self.line_loss_since).nanoseconds / 1e9
            if loss_sec <= float(
                    self.get_parameter('no_line_crawl_duration_sec').value):
                self.target_speed = float(self.get_parameter('min_speed').value)
                self.target_turn = self.last_valid_turn
                front_d = self.mission_manager.front_distance
                brake_start = float(
                    self.get_parameter('front_brake_start_m').value)
                full_stop = float(
                    self.get_parameter('front_full_stop_m').value)
                if front_d < brake_start:
                    brake_factor = max(
                        0.0, (front_d - full_stop) / (brake_start - full_stop))
                    self.target_speed *= brake_factor
            else:
                self.target_speed = 0.0
                self.target_turn = 0.0

        # Stuck recovery runs last so it judges (and may override) the final
        # commanded motion for this cycle.
        self._update_stuck_recovery(now)

        # A close obstacle must stop forward motion on the drive tick, even if
        # the next camera trajectory has not arrived yet. Reversing to clear a
        # stuck rover remains possible.
        if (self.target_speed > 0.0
                and self.mission_manager.front_distance <
                float(self.get_parameter('front_full_stop_m').value)):
            self.target_speed = 0.0

        self._drive_log_counter += 1
        if self._drive_log_counter >= 20:
            self._drive_log_counter = 0
            self.get_logger().info(
                f"[DRIVE] state={self.mission_manager.state.name}, "
                f"hold={self.mission_manager.hold_position}, "
                f"speed={self.target_speed:.2f}, turn={self.target_turn:.2f}, "
                f"front_dist={self.mission_manager.front_distance:.2f}, "
                f"traj_age={dt:.3f}s, conf={self.lane_confidence:.2f}")

        # Controllers produce a normalized turn command, while the alignment
        # correction is specified in physical steering degrees.  Convert it
        # using the configured full-scale steering angle and clamp again so a
        # bias cannot push a command past the actuator limits.  Do not hold the
        # wheels left when the rover is stopped.
        steering_bias = 0.0
        if abs(self.target_speed) > 1e-6:
            bias_rad = math.radians(self.get_parameter('steering_bias_deg').value)
            steering_bias = bias_rad / self.stanley.max_steer_angle
        commanded_turn = max(TURN_MIN, min(TURN_MAX, self.target_turn + steering_bias))

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]
        msg.axes    = [0.0, float(self.target_speed), 0.0, float(commanded_turn)]
        self.publisher_joy.publish(msg)
        self.pub_drive_speed.publish(Float32(data=float(self.target_speed)))
        self.speed_controller.sync_command(self.target_speed)

    def bezier_trajectory_callback(self, message: BezierTrajectory) -> None:
        if not message.curves:
            return

        # Do not update speed/turn while the mission manager owns the motion.
        mm = self.mission_manager
        if mm.hold_position:
            # Still update the trajectory so lookahead is fresh when we resume.
            curve = message.curves[0]
            if len(curve.x) >= 3 and len(curve.y) >= 3:
                self.traj_follower.update_trajectory(
                    (curve.x[0], curve.y[0]),
                    (curve.x[1], curve.y[1]),
                    (curve.x[2], curve.y[2]))
            self.last_traj_time = self.get_clock().now()
            return
            
        if len(message.curves) > 1:
            self.get_logger().debug("Received multiple curves; only curve 0 is used for trajectory following.")

        now = self.get_clock().now()
        dt = (now - self.last_traj_time).nanoseconds / 1e9
        # Clamp dt to avoid massive steering jumps
        dt = max(0.01, min(dt, 0.2))
        self.last_traj_time = now

        curve = message.curves[0]
        if len(curve.x) < 3 or len(curve.y) < 3:
            return

        c0 = (curve.x[0], curve.y[0])
        c1 = (curve.x[1], curve.y[1])
        c2 = (curve.x[2], curve.y[2])

        self.traj_follower.update_trajectory(c0, c1, c2)

        if len(curve.x) >= 1 and len(curve.y) >= 1 and len(curve.yaw) >= 1:
            x0 = curve.x[0]
            y0 = curve.y[0]
            yaw0 = curve.yaw[0]
            
            cte = y0 * math.cos(yaw0) - x0 * math.sin(yaw0)
            heading = yaw0
        else:
            cte = 0.0
            heading = 0.0

        lookahead_min  = self.get_parameter('lookahead_min').value
        lookahead_gain = self.get_parameter('lookahead_gain').value

        # Brake on the worst curvature within the braking distance at the
        # current speed (s^2/2a), so a long corner's tightest point ages out of
        # the window once you're past it instead of holding for its whole
        # length. The speed rate limiter below smooths the entry transition
        # that the old fixed 1.4 m window was compensating for. (The rough
        # lookahead point always lies inside this window, so no separate
        # comparison.)
        preview_dist = max(0.6, self.target_speed ** 2
                           / (2.0 * self.speed_controller.max_decel))
        kappa_window = self.traj_follower.max_abs_curvature(preview_dist)
        kappa_for_speed = kappa_window

        self.target_speed = self.speed_controller.compute_speed(
            kappa_for_speed, self.lane_confidence, cte=cte,
            at_intersection=self.at_intersection, dt=dt)

        # Hard cap through the whole turn window: whatever the instantaneous
        # curvature reads mid-turn, the speed cannot surge back to full.
        if self.at_intersection:
            self.target_speed = min(
                self.target_speed,
                float(self.get_parameter('turn_speed_cap').value))

        apf_rep_threshold = self.get_parameter('apf_rep_threshold').value
        if self.apf_rep_magnitude > apf_rep_threshold:
            lookahead_dist = lookahead_min
        else:
            lookahead_dist = lookahead_min + lookahead_gain * self.target_speed
        lookahead_pt, _, kappa, _ = self.traj_follower.get_lookahead(lookahead_dist)

        # Fold the APF correction into the steering law so it is rate-limited
        # with Stanley's output and prev_turn stays in sync with what is
        # actually commanded. Adding it after compute_steering bypassed the
        # limiter and left a stale reference, which compounded frame to frame.
        apf_steer_weight  = self.get_parameter('apf_steer_weight').value
        apf_speed_penalty = self.get_parameter('apf_speed_penalty').value
        apf_active        = self.apf_rep_magnitude > 1e-4

        self.target_turn = self.stanley.compute_steering(
            heading, cte, self.target_speed, dt,
            kappa=kappa, omega_meas=self.omega_meas,
            apf_norm=apf_steer_weight * self.apf_raw_correction if apf_active else 0.0)
        self.last_valid_turn = self.target_turn

        if apf_active:
            rep_frac = min(1.0, self.apf_rep_magnitude / max(apf_rep_threshold, 1e-4))
            speed_scale = max(0.0, 1.0 - apf_speed_penalty * rep_frac)
            self.target_speed = max(0.0, self.target_speed * speed_scale)

        # Emergency braking / speed scaling for close frontal obstacles.
        # Thresholds are parameters so they can be tuned without a code change.
        front_d      = self.mission_manager.front_distance
        brake_start  = float(self.get_parameter('front_brake_start_m').value)
        full_stop    = float(self.get_parameter('front_full_stop_m').value)
        if front_d < full_stop:
            self.target_speed = 0.0
        elif front_d < brake_start:
            brake_factor = (front_d - full_stop) / (brake_start - full_stop)
            self.target_speed *= max(0.0, brake_factor)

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

    def confidence_callback(self, message: Float32) -> None:
        self.lane_confidence = float(message.data)
        self.last_conf_time = self.get_clock().now()

    def odom_callback(self, message: Odometry) -> None:
        self.pub_actual_speed.publish(Float32(data=float(message.twist.twist.linear.x)))
        self.omega_meas = float(message.twist.twist.angular.z)
        self.last_odom_time = self.get_clock().now()

    def intersection_callback(self, message: Bool) -> None:
        is_inter = bool(message.data)
        if self.was_in_intersection and not is_inter:
            self.get_logger().info("Intersection exit detected — delaying turn intent reset by 3.0s to complete the turn.")
            self.intersection_exit_time = self.get_clock().now()
            self.pending_turn_reset = True
        self.was_in_intersection = is_inter
        self.at_intersection = is_inter
        self.last_intersection_time = self.get_clock().now()

    def lidar_callback(self, message: LaserScan) -> None:
        now = self.get_clock().now()
        self.last_scan_time = now
        self.mission_manager.front_distance = self.front_distance_filter.update(
            message, now.nanoseconds / 1e9,
            float(self.get_parameter('front_brake_start_m').value),
            float(self.get_parameter('front_full_stop_m').value))
        self.pub_front_distance_raw.publish(Float32(data=self.front_distance_filter.raw_distance))
        self.pub_front_distance.publish(Float32(data=self.mission_manager.front_distance))

        rep_fx, rep_fy, rep_magnitude = self.apf.compute_repulsion(
            message, at_intersection=self.at_intersection)

        self.apf_rep_fx         = rep_fx
        self.apf_rep_fy         = rep_fy
        self.apf_rep_magnitude  = rep_magnitude

        if rep_magnitude > 1e-4:
            self.apf_raw_correction = _apf_steer_correction(
                rep_fx, rep_fy, self.stanley.max_steer_angle)
        else:
            self.apf_raw_correction = 0.0

        self.pub_apf_rep_fx.publish(Float32(data=float(rep_fx)))
        self.pub_apf_rep_fy.publish(Float32(data=float(rep_fy)))
        self.pub_apf_repulsion.publish(Float32(data=float(rep_magnitude)))
        self.pub_apf_correction.publish(Float32(data=float(self.apf_raw_correction)))

    def qr_detection_callback(self, message: String) -> None:
        self.mission_manager.on_qr_detected(message.data.strip(), self.get_clock().now())

    def sign_board_callback(self, message: String) -> None:
        self.mission_manager.on_sign_board(message.data)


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
    main()hen are only delivered if the
# topic is TRANSIENT_LOCAL on both ends.
QOS_LATCHED = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
PI = math.pi

# Control bounds
SPEED_MIN = 0.0
SPEED_MAX = 1.0
TURN_MIN  = -1.0
TURN_MAX  =  1.0

# Bezier sampling resolution
N_PATH_SAMPLES = 50

# QR Location mappings.  The server speaks UPPERCASE single letters (spec:
# msg "A"/"X"), so the letters are stored uppercase and sent verbatim.
# 'PARK' is internal only — the parking arrival message is "PARKED".
LOC_RE = re.compile(r'\{LOC:\s*([A-Z_0-9]+)\}', re.IGNORECASE)
BUILDING_TO_LETTER = {
    'PATIENT_1': 'A', 'PATIENT_2': 'B', 'PATIENT_3': 'C',
    'HOSPITAL_1': 'X', 'HOSPITAL_2': 'Y', 'HOSPITAL_3': 'Z',
    'PARKING': 'PARK'
}
PATIENT_LETTERS  = {'A', 'B', 'C'}
HOSPITAL_LETTERS = {'X', 'Y', 'Z'}

# Signboard mappings
ARROW_MAP = {'L': 'left', 'R': 'right', 'U': 'straight'}


class MissionState(Enum):
    SEEKING = 1
    WAITING_ACK = 2
    WAITING_ASSIGNMENT = 3
    EXIT = 4
    INVALID_CREEP = 5   # server said INVALID: nudge deeper into the zone, retry once


class MissionPhase(Enum):
    """Tracks what kind of building the rover is currently hunting."""
    PATIENT = 1   # seeking a patient building QR
    HOSPITAL = 2  # delivering to an assigned hospital
    PARK = 3      # heading to the parking zone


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
        self.fc0 = None
        self.fc1 = None
        self.fc2 = None

        # Pre-computed when trajectory is updated
        self.sampled_path: List[Tuple[float, float]] = []
        self.arc_lengths: List[float]   = []
        self.curvatures: List[float]    = []
        self.headings: List[float]      = []

        self.total_arc_length = 0.0

    def update_trajectory(self, c0: Tuple[float, float], c1: Tuple[float, float], c2: Tuple[float, float]) -> None:
        """EMA-filter the incoming Bezier points, then re-sample everything."""
        nc0, nc1, nc2 = np.array(c0), np.array(c1), np.array(c2)

        if self.fc0 is None:
            self.fc0, self.fc1, self.fc2 = nc0, nc1, nc2
        else:
            if self.alpha_ema == 1.0 and np.allclose(self.fc0, nc0) and np.allclose(self.fc1, nc1) and np.allclose(self.fc2, nc2):
                return
                
            a = self.alpha_ema
            self.fc0 = a * nc0 + (1 - a) * self.fc0
            self.fc1 = a * nc1 + (1 - a) * self.fc1
            self.fc2 = a * nc2 + (1 - a) * self.fc2

        self._resample()

    def _resample(self) -> None:
        """Pre-compute sampled path, arc lengths, curvatures, and headings."""
        n = N_PATH_SAMPLES
        ts = np.linspace(0.0, 1.0, n)

        P0, P1, P2 = self.fc0, self.fc1, self.fc2
        pts = (np.outer((1 - ts)**2, P0) +
               np.outer(2 * (1 - ts) * ts, P1) +
               np.outer(ts**2, P2))

        dp = (np.outer(2 * (1 - ts), P1 - P0) +
              np.outer(2 * ts, P2 - P1))

        ddp = 2.0 * (P2 - 2 * P1 + P0)

        diffs = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        arc = np.concatenate([[0.0], np.cumsum(seg_lens)])

        x_dot, y_dot = dp[:, 0], dp[:, 1]
        x_ddot, y_ddot = ddp[0], ddp[1]
        denom = (x_dot**2 + y_dot**2)**1.5
        denom = np.where(denom < 1e-8, 1e-8, denom)
        kappa = (x_dot * y_ddot - y_dot * x_ddot) / denom

        headings = np.arctan2(dp[:, 1], dp[:, 0])

        self.sampled_path      = list(map(tuple, pts))
        self.arc_lengths       = arc.tolist()
        self.curvatures        = kappa.tolist()
        self.headings          = headings.tolist()
        self.total_arc_length  = float(arc[-1])

    def get_lookahead(self, lookahead_dist: float) -> Tuple[Tuple[float, float], float, float, float]:
        """
        Return (point, t_param, curvature, heading) at arc-length distance
        `lookahead_dist` along the path.
        """
        if not self.sampled_path:
            return (0.0, 0.0), 0.0, 0.0, 0.0

        arc = self.arc_lengths
        n   = len(arc)
        target = min(lookahead_dist, arc[-1])

        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if arc[mid] <= target:
                lo = mid
            else:
                hi = mid

        seg_len = arc[hi] - arc[lo]
        if seg_len < 1e-9:
            frac = 0.0
        else:
            frac = (target - arc[lo]) / seg_len

        px, py = self.sampled_path[lo]
        ex, ey = self.sampled_path[hi]
        pt = (px + frac * (ex - px), py + frac * (ey - py))

        # Actual Bezier parametric t (not just segment fraction)
        # Note: This is correct only because the Bezier is sampled uniformly in t
        # (via np.linspace). If we change to arc-length-uniform sampling,
        # this formula will break.
        t_param = (lo + frac) / max(n - 1, 1)

        kappa = self.curvatures[lo] + frac * (self.curvatures[hi] - self.curvatures[lo])

        h_lo = self.headings[lo]
        h_hi = self.headings[hi]
        sin_h = math.sin(h_lo) + frac * (math.sin(h_hi) - math.sin(h_lo))
        cos_h = math.cos(h_lo) + frac * (math.cos(h_hi) - math.cos(h_lo))
        heading = math.atan2(sin_h, cos_h)

        return pt, t_param, kappa, heading

    def curvature_at_lookahead(self, lookahead_dist: float) -> float:
        _, _, kappa, _ = self.get_lookahead(lookahead_dist)
        return kappa

    def max_abs_curvature(self, upto_dist: float) -> float:
        """Max |curvature| over the sampled path up to `upto_dist` arc length.

        Braking distance at 1.7 m/s is well over a metre, so the speed
        controller must see a turn long before the near-field sample does —
        otherwise it surges mid-turn whenever the local curvature momentarily
        reads straight, which is exactly the surge/brake shake.
        """
        if not self.curvatures:
            return 0.0
        k_max = 0.0
        for arc, k in zip(self.arc_lengths, self.curvatures):
            if arc > upto_dist:
                break
            if abs(k) > k_max:
                k_max = abs(k)
        return k_max


class StanleyController:
    """
    Stanley path tracking controller.
    """

    def __init__(self, max_steer_angle: float, k_e: float = 0.5,
                 max_steer_rate: float = 0.8, k_soft: float = 1.0,
                 k_ff: float = 0.0, kd_yaw: float = 0.0,
                 wheelbase: float = 0.225, k_heading: float = 1.0):
        self.max_steer_angle = max_steer_angle
        self.k_e             = k_e
        self.k_heading       = k_heading
        self.max_steer_rate  = max_steer_rate
        self.k_soft          = k_soft
        self.k_ff            = k_ff
        self.kd_yaw          = kd_yaw
        self.wheelbase       = wheelbase
        self.prev_turn       = 0.0

    def compute_steering(self, heading: float, cte: float, speed: float, dt: float,
                         kappa: float = 0.0, omega_meas: float = 0.0,
                         apf_norm: float = 0.0) -> float:
        v = self.k_soft + speed

        steer = self.k_heading * heading + math.atan2(self.k_e * cte, v)

        if abs(self.k_ff) > 1e-6:
            steer += self.k_ff * math.atan(kappa * self.wheelbase)

        if abs(self.kd_yaw) > 1e-6:
            omega_traj = kappa * speed
            steer -= self.kd_yaw * (omega_meas - omega_traj)

        raw_turn = max(TURN_MIN, min(TURN_MAX, steer / self.max_steer_angle))

        # APF repulsion is a normalized steering feed-forward; fold it in before
        # the rate limit so reactive steps cannot bypass the slew limiter (and
        # so prev_turn, set below, tracks what is actually commanded).
        if apf_norm != 0.0:
            raw_turn = max(TURN_MIN, min(TURN_MAX, raw_turn + apf_norm))

        max_delta = self.max_steer_rate * dt
        delta = raw_turn - self.prev_turn
        delta = max(-max_delta, min(max_delta, delta))
        turn  = self.prev_turn + delta
        self.prev_turn = turn
        return turn


class SpeedController:
    """
    Nonlinear curvature-based speed control with confidence gating and
    CTE-based boundary protection.
    """

    def __init__(self, min_speed: float, max_speed: float,
                 cte_brake_start: float = 0.12,
                 cte_brake_full:  float = 0.30,
                 curve_speed_k: List[float] = None,
                 curve_speed_v: List[float] = None,
                 max_accel: float = 0.35,
                 max_decel: float = 0.70):
        self.min_speed       = min_speed
        self.max_speed       = max_speed
        self.cte_brake_start = cte_brake_start
        self.cte_brake_full  = cte_brake_full
        self.max_accel       = max_accel   # m/s^2 — slower ramp-up
        self.max_decel       = max_decel   # m/s^2 — faster braking than accel
        self.prev_speed      = 0.0

        if curve_speed_k is None or curve_speed_v is None:
            self.curve_speed_map = [
                (0.00, 1.00), (0.30, 0.80), (1.00, 0.60), (2.00, 0.45), (4.00, 0.30)
            ]
        else:
            self.curve_speed_map = list(zip(curve_speed_k, curve_speed_v))

    def _curvature_fraction(self, curvature: float) -> float:
        k = abs(curvature)
        bps = self.curve_speed_map
        if k <= bps[0][0]:
            return bps[0][1]
        if k >= bps[-1][0]:
            return bps[-1][1]
        for i in range(len(bps) - 1):
            k0, s0 = bps[i]
            k1, s1 = bps[i + 1]
            if k0 <= k <= k1:
                frac = (k - k0) / (k1 - k0)
                return s0 + frac * (s1 - s0)
        return 0.0

    def _confidence_fraction(self, confidence: float) -> float:
        if confidence >= 0.90:
            return 1.00
        if confidence < 0.25:
            return 0.00
        return (confidence - 0.25) / (0.90 - 0.25) * (1.00 - 0.40) + 0.40

    def _cte_fraction(self, cte: float) -> float:
        c = abs(cte)
        if c <= self.cte_brake_start:
            return 1.0
        if c >= self.cte_brake_full:
            return 0.0
        return 1.0 - (c - self.cte_brake_start) / (self.cte_brake_full - self.cte_brake_start)

    def compute_speed(self, curvature: float, confidence: float = 1.0,
                      cte: float = 0.0, at_intersection: bool = False,
                      dt: float = 0.05, **kwargs) -> float:
        spd_frac  = self._curvature_fraction(curvature)
        conf_frac = self._confidence_fraction(confidence)
        cte_frac  = self._cte_fraction(cte)

        if conf_frac <= 0.0:
            self.prev_speed = 0.0
            return 0.0

        # Lateral offset is deliberate in any real turn (high curvature), not
        # just flagged junctions, so relax the CTE brake there too — but only
        # halfway: fully bypassing it lets the wheels ride over the border line.
        in_a_turn = at_intersection or abs(curvature) > 0.5
        effective_cte_frac = max(cte_frac, 0.5) if in_a_turn else cte_frac
        raw = float(max(self.min_speed, min(self.max_speed,
                     self.max_speed * min(spd_frac, conf_frac, effective_cte_frac))))

        # Mirror the steering slew limiter: ramp toward the curvature-commanded
        # speed with separate accel/decel, so transitions are smooth instead of
        # cliff-edged. Downstream safety overrides (turn cap, APF, front brake)
        # still cut hard past this on genuine events.
        rate = self.max_accel if raw > self.prev_speed else self.max_decel
        max_delta = rate * dt
        delta = max(-max_delta, min(max_delta, raw - self.prev_speed))
        out = self.prev_speed + delta
        self.prev_speed = out
        return out

    def sync_command(self, speed: float) -> None:
        """Start the next ramp from the speed actually sent to the rover."""
        self.prev_speed = min(self.max_speed, max(0.0, speed))


class FrontDistanceFilter:
    """Reject isolated soft-brake LiDAR rays while preserving an immediate stop.

    A close ray is acted on immediately, including any ray inside the full-stop
    distance. A farther return must have a neighbouring ray or persist in the
    next scan. Clearance is released gradually so threshold noise cannot
    alternate the throttle.
    """

    def __init__(self):
        self.distance = float('inf')
        self.raw_distance = float('inf')
        self.last_time = None
        self.last_candidate = None

    def update(self, scan: LaserScan, now_sec: float,
               brake_start: float, full_stop: float) -> float:
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        valid = ((np.abs(angles) <= math.radians(22.5)) & np.isfinite(ranges)
                 & (ranges > max(0.05, scan.range_min)))
        if math.isfinite(scan.range_max):
            valid &= ranges < scan.range_max

        nearest = float('inf')
        nearest_angle = None
        if np.any(valid):
            indices = np.flatnonzero(valid)
            nearest_idx = indices[np.argmin(ranges[indices])]
            nearest = float(ranges[nearest_idx])
            nearest_angle = float(angles[nearest_idx])
        self.raw_distance = nearest

        confirmed = float('inf')
        # Do not wait for confirmation when clearance is already limited. The
        # confirmation zone is only the outer 0.25 m of the soft-brake range.
        if nearest <= max(full_stop, brake_start - 0.25):
            confirmed = nearest
        elif nearest < brake_start:
            for i in np.flatnonzero(valid[:-1] & valid[1:]):
                a, b = ranges[i], ranges[i + 1]
                if max(a, b) < brake_start and abs(a - b) <= 0.25:
                    confirmed = min(confirmed, float(max(a, b)))
            if (self.last_candidate is not None
                    and 0.0 <= now_sec - self.last_candidate[0] <= 0.3
                    and abs(nearest_angle - self.last_candidate[1]) <= math.radians(5)
                    and abs(nearest - self.last_candidate[2]) <= 0.5):
                confirmed = min(confirmed, nearest)

        self.last_candidate = ((now_sec, nearest_angle, nearest)
                               if nearest < brake_start else None)
        if confirmed < self.distance:
            self.distance = confirmed
        elif self.last_time is not None and math.isfinite(self.distance):
            elapsed = max(0.0, min(now_sec - self.last_time, 0.2))
            self.distance = min(confirmed, self.distance + 2.0 * elapsed)
            if self.distance >= brake_start:
                self.distance = float('inf')
        self.last_time = now_sec
        return self.distance


def _apf_steer_correction(rep_fx: float, rep_fy: float, max_steer_angle: float) -> float:
    """Normalized steering away from the APF repulsion force ([-1, 1]).

    A frontal obstacle's repulsion points straight back (rep_fx < 0, rep_fy ~ 0);
    atan2(rep_fy, rep_fx) then returns ~±pi, which the ±pi/2 clamp snaps to a
    full-lock steer on whichever side the last bit of lateral noise happened to
    fall — the weave into obstacles. Using |rep_fx| as the forward baseline
    yields the true lateral angle in (-pi/2, pi/2): ~0 for a dead-ahead obstacle
    (brake instead of steer), proportional for offset obstacles.
    """
    rep_angle = math.atan2(rep_fy, abs(rep_fx))
    rep_angle = max(-PI / 2.0, min(PI / 2.0, rep_angle))
    return max(TURN_MIN, min(TURN_MAX, rep_angle / max_steer_angle))


class APFController:
    """
    Artificial Potential Fields (APF) obstacle avoidance.
    """

    def __init__(self, k_rep: float, d_max: float, d_max_intersect: float,
                 angle_min_deg: float = -120.0, angle_max_deg: float = 120.0,
                 min_dist: float = 0.05):
        self.k_rep            = k_rep
        self.d_max            = d_max
        self.d_max_intersect  = d_max_intersect
        self.angle_min_rad    = math.radians(angle_min_deg)
        self.angle_max_rad    = math.radians(angle_max_deg)
        self.min_dist         = min_dist

    def compute_repulsion(self, scan_msg: Optional[LaserScan], at_intersection: bool = False) -> Tuple[float, float, float]:
        if scan_msg is None:
            return 0.0, 0.0, 0.0

        d_max  = self.d_max_intersect if at_intersection else self.d_max
        ranges = np.array(scan_msg.ranges)
        angles = scan_msg.angle_min + np.arange(len(ranges)) * scan_msg.angle_increment
        
        valid_mask = (
            (angles >= self.angle_min_rad) & (angles <= self.angle_max_rad) &
            np.isfinite(ranges) & (ranges > self.min_dist) & (ranges < d_max)
        )
        
        valid_ranges = ranges[valid_mask]
        valid_angles = angles[valid_mask]
        
        if len(valid_ranges) == 0:
            return 0.0, 0.0, 0.0
            
        f_mag = self.k_rep * (1.0 / valid_ranges - 1.0 / d_max) / (valid_ranges ** 2)
        # Cap f_mag to prevent explosive forces very close to min_dist
        max_f_mag = self.k_rep * (1.0 / self.min_dist - 1.0 / d_max) / (self.min_dist ** 2)
        f_mag = np.clip(f_mag, 0.0, max_f_mag)
        
        obs_x = valid_ranges * np.cos(valid_angles)
        obs_y = valid_ranges * np.sin(valid_angles)
        
        norm = np.hypot(obs_x, obs_y) + 1e-9
        
        rep_fx = np.sum(-f_mag * obs_x / norm)
        rep_fy = np.sum(-f_mag * obs_y / norm)

        rep_magnitude = float(np.hypot(rep_fx, rep_fy))
        return float(rep_fx), float(rep_fy), rep_magnitude


class MissionManager:
    """
    Manages the high-level state machine, target sequencing,
    QR code detection, sign board commands, and server communication.
    """
    def __init__(self, node: Node):
        self.node = node
        self.state = MissionState.SEEKING
        self.mission_phase = MissionPhase.PATIENT  # start by looking for Patient 1

        # Target tracking — kept separate to avoid ambiguity.
        # current_patient_target: letter of the patient we are currently hunting ('A', 'B', 'C').
        # current_hospital_target: letter of the hospital the server assigned ('X', 'Y', 'Z'),
        #                          or None when not yet assigned.
        self.current_patient_target: str = 'A'          # first patient is always 'A'
        self.current_hospital_target: Optional[str] = None
        self.used_targets: Set[str] = set()

        self.qr_consecutive_count = 0
        self.last_qr: Optional[str] = None
        self.qr_thresh = self.node.get_parameter('qr_thresh').value

        self.last_sign_arrow: Optional[str] = None
        self.last_sign_map: Optional[Dict[str, str]] = None   # board that produced the lock

        # OUR uid counter: a NEW uid per new arrival message; retries of an
        # unacked arrival reuse it.  Starts at 10 so the first arrival is 11.
        self.msg_uid = 10
        self.last_sent_msg: str = ""
        self.last_arrival_msg_time = self.node.get_clock().now()
        self.hold_position = False

        # The server runs its OWN uid counter for its payloads; we echo it in
        # our acks and use it to drop duplicate deliveries (re-sent because our
        # ack was lost) without re-processing them.
        self.last_server_uid: Optional[int] = None

        self.server_retry_count = 0
        self.MAX_RETRIES = 5
        self.ack_timeout_sec = self.node.get_parameter('ack_timeout_sec').value
        self.waiting_assignment_timeout_sec = self.node.get_parameter('waiting_assignment_timeout_sec').value
        self.last_assignment_wait_time: Optional[rclpy.time.Time] = None

        # INVALID recovery (spec: creep deeper into the zone, retry once).
        self.mission_creep_sec = self.node.get_parameter('mission_creep_sec').value
        self.invalid_retry_used = False
        self.t_creep: Optional[rclpy.time.Time] = None

        self.front_distance = float('inf')
        self._drive_log_counter = 0    # throttle debug prints to ~1 Hz

        # QR-confirmed arrival letter, held until the zone stop halts the rover.
        # The zone stop owns the halt; on_zone_reached consumes this and transmits.
        self.confirmed_arrival: Optional[str] = None

        # Parking is a bonus after the last delivery, and the message for it
        # goes out exactly once however the arrival was decided (a PARKING QR,
        # or the parking planner driving into a bay).
        self.parked_sent = False

    def parking_phase(self) -> bool:
        """True once every delivery is verified and only the bonus remains."""
        return self.mission_phase == MissionPhase.PARK

    def send_parked(self, now: rclpy.time.Time) -> None:
        """Report arrival in the parking bay, at most once per run."""
        if self.parked_sent:
            return
        self.parked_sent = True
        self._send_arrival("PARKED", now)

    def wants_building(self, name: Optional[str]) -> bool:
        """True only for the building we are currently hunting."""
        letter = BUILDING_TO_LETTER.get((name or '').upper())
        if letter is None:
            return False
        if self.mission_phase == MissionPhase.PATIENT:
            active = self.current_patient_target
        elif self.mission_phase == MissionPhase.HOSPITAL:
            active = self.current_hospital_target
        else:
            return False   # PARK — the parking QR is handled without the zone stop
        return active is not None and letter.lower() == active.lower()

    def on_zone_reached(self, building: str, now: rclpy.time.Time) -> None:
        """Called once the zone stop is holding at `building` — transmit here."""
        if self.state != MissionState.SEEKING:
            return
        if not self.wants_building(building):
            self.node.get_logger().warn(
                f"[ZONE] stopped at {building} but hunting a different target — not transmitting.")
            return
        qr_text = self.confirmed_arrival
        expected = BUILDING_TO_LETTER.get(building.upper())
        if qr_text is None or expected is None or qr_text.lower() != expected.lower():
            self.node.get_logger().warn(
                f"[ZONE] holding at {building} without a confirmed QR ('{qr_text}') — not transmitting.")
            return
        self.node.get_logger().info(
            f"Zone stop holding at {building}. Contacting server with '{qr_text}'.")
        self.confirmed_arrival = None
        self._send_arrival(qr_text, now)

    def _send_arrival(self, letter: str, now: rclpy.time.Time,
                      fresh: bool = True) -> None:
        """Send an arrival message under a NEW uid; retries of it reuse the uid.

        `fresh` is False for the INVALID retry: the uid still advances (spec
        p.6 shows uid 11 -> INVALID -> resend as uid 12) but the one-retry
        latch must survive so a second INVALID gives up instead of looping.
        """
        self.node.get_logger().warn(
            f"Server communication is disabled; QR arrival '{letter}' was not sent.")
        return

        self.msg_uid = (self.msg_uid % 255) + 1  # wrap 1-255
        if fresh:
            self.invalid_retry_used = False
        self.hold_position = True
        self.send_server_update(letter)
        self.state = MissionState.WAITING_ACK
        self.last_arrival_msg_time = now
        self.server_retry_count = 0

    def process_timer(self, now: rclpy.time.Time) -> None:
        """Called by the main drive loop to handle timeouts."""
        if self.state == MissionState.INVALID_CREEP:
            # Nudge deeper into the zone, then re-send the letter under a new uid.
            if self.t_creep is not None and \
                    (now - self.t_creep).nanoseconds / 1e9 >= self.mission_creep_sec:
                self.node.get_logger().info(
                    f"INVALID creep done — re-sending '{self.last_sent_msg}' with a new uid.")
                self._send_arrival(self.last_sent_msg, now, fresh=False)
            return

        if self.state == MissionState.WAITING_ASSIGNMENT:
            # Escape hatch: if the server never sends an assignment, resume after timeout.
            if self.last_assignment_wait_time is not None:
                elapsed = (now - self.last_assignment_wait_time).nanoseconds / 1e9
                if elapsed > self.waiting_assignment_timeout_sec:
                    self.node.get_logger().warn(
                        f"No server assignment received after {elapsed:.1f}s. Resuming movement.")
                    self.hold_position = False
                    self.last_assignment_wait_time = None
                    self.state = MissionState.SEEKING

        elif self.state == MissionState.WAITING_ACK:
            if (now - self.last_arrival_msg_time).nanoseconds / 1e9 > self.ack_timeout_sec:
                self.server_retry_count += 1
                if self.server_retry_count > self.MAX_RETRIES:
                    self.node.get_logger().error(
                        "Max server retries exceeded. Unblocking rover and waiting for assignment.")
                    self.server_retry_count = 0
                    self.hold_position = False          # ← unfreeze so rover keeps moving
                    self.state = MissionState.WAITING_ASSIGNMENT
                    self.last_assignment_wait_time = now
                else:
                    self.node.get_logger().info(
                        f"ACK timeout. Resending '{self.last_sent_msg}'... (Retry {self.server_retry_count})")
                    self.send_server_update(self.last_sent_msg)
                    self.last_arrival_msg_time = now

    def send_server_update(self, text_msg: str) -> None:
        self.node.get_logger().warn(
            f"Server communication is disabled; not sending '{text_msg}'.")

    def send_ack(self, uid: int) -> None:
        self.node.get_logger().warn(
            f"Server communication is disabled; not acknowledging uid={uid}.")

    def on_qr_detected(self, raw_data: str, now: rclpy.time.Time) -> None:
        """Handle incoming QR code strings.

        Handles three cases based on mission_phase:
          PATIENT  - Hunting a patient building. On confirmed match: stop immediately,
                     send the patient letter to the server, transition to WAITING_ACK.
          HOSPITAL - Delivering to an assigned hospital. On confirmed match: verify it
                     equals current_hospital_target, stop, send hospital letter, WAITING_ACK.
          PARK     - In EXIT state. On PARKING QR: send "PARKED" message, WAITING_ACK.
        """
        self.node.get_logger().info(f"[QR_DEBUG] Received raw QR data: {raw_data}")

        # Only act in SEEKING or EXIT states; ignore while waiting for server.
        if self.state not in (MissionState.SEEKING, MissionState.EXIT):
            return

        m = LOC_RE.search(raw_data)
        qr_text = BUILDING_TO_LETTER.get(m.group(1).upper()) if m else None

        if qr_text is None:
            self.node.get_logger().info(
                f"[QR_DEBUG] Regex failed to match or mapping not found for: {raw_data}")
            return

        # Consecutive-frame debounce
        if qr_text == self.last_qr:
            self.qr_consecutive_count += 1
        else:
            self.last_qr = qr_text
            self.qr_consecutive_count = 1

        if self.qr_consecutive_count < self.qr_thresh:
            return  # not yet stable

        # -------- PARKING QR (EXIT state, PARK phase) --------
        if self.state == MissionState.EXIT and self.mission_phase == MissionPhase.PARK:
            if qr_text == "PARK":
                self.node.get_logger().info(
                    "Parking QR confirmed. Stopping and notifying server.")
                self.send_parked(now)
                self.qr_consecutive_count = 0
            else:
                self.node.get_logger().info(
                    f"[QR_DEBUG] EXIT/PARK phase: scanned '{qr_text}' — ignoring.")
            return

        if self.state == MissionState.EXIT:
            return  # In EXIT state but not PARK phase — ignore all QR scans.

        # -------- PATIENT QR (SEEKING, PATIENT phase) --------
        if self.mission_phase == MissionPhase.PATIENT:
            if qr_text not in PATIENT_LETTERS:
                self.node.get_logger().info(
                    f"[QR_DEBUG] PATIENT phase: '{qr_text}' is not a patient QR. Ignoring.")
                return
            if qr_text != self.current_patient_target.upper():
                self.node.get_logger().info(
                    f"[QR_DEBUG] Ignored patient '{qr_text}': expected '{self.current_patient_target}'")
                return
            if qr_text in {t.upper() for t in self.used_targets}:
                self.node.get_logger().info(
                    f"[QR_DEBUG] Ignored '{qr_text}': already visited")
                return

            # Confirmed patient QR — the zone stop owns the halt.  Record the
            # arrival; on_zone_reached transmits once the rover is holding
            # centred on the building.
            self.node.get_logger().info(
                f"Patient QR '{qr_text}' confirmed. Waiting for zone stop to hold.")
            self.confirmed_arrival = qr_text          # patient letter e.g. "a"
            self.qr_consecutive_count = 0
            return

        # -------- HOSPITAL QR (SEEKING, HOSPITAL phase) --------
        if self.mission_phase == MissionPhase.HOSPITAL:
            if qr_text not in HOSPITAL_LETTERS:
                self.node.get_logger().info(
                    f"[QR_DEBUG] HOSPITAL phase: '{qr_text}' is not a hospital QR. Ignoring.")
                return
            if self.current_hospital_target is None:
                self.node.get_logger().warn(
                    "[QR_DEBUG] Hospital QR scanned but current_hospital_target is None — ignoring.")
                return
            if qr_text != self.current_hospital_target.upper():
                self.node.get_logger().warn(
                    f"[QR_DEBUG] WRONG HOSPITAL: scanned '{qr_text}', assigned is "
                    f"'{self.current_hospital_target}'. NOT sending to server.")
                return

            # Confirmed hospital QR matches the assignment — the zone stop owns
            # the halt.  Record the arrival; on_zone_reached transmits once the
            # rover is holding centred on the building.
            self.node.get_logger().info(
                f"Hospital QR '{qr_text}' confirmed (matches assignment). "
                "Waiting for zone stop to hold.")
            self.confirmed_arrival = qr_text          # hospital letter e.g. "x"
            self.qr_consecutive_count = 0


    def _start_new_leg(self) -> None:
        """Clear per-leg latches when the server hands us a new destination."""
        self.qr_consecutive_count = 0
        self.confirmed_arrival = None       # stale arrival must not carry into the next leg
        self.last_sign_arrow = None
        self.last_sign_map = None
        self.node.last_turn_intent = 'straight'   # last leg's direction must not steer this leg's recovery
        self.last_assignment_wait_time = None
        self.hold_position = False

    def _on_invalid(self, now: rclpy.time.Time) -> None:
        """Server says our position does not match the letter we sent.

        Negative marking has already happened.  Spec recovery: move further
        into the zone, then re-send the letter under a NEW uid.  One retry
        only — a second INVALID means we are simply at the wrong place, so
        resume the route instead of bleeding points in a loop.
        """
        if self.invalid_retry_used:
            self.node.get_logger().warn(
                "INVALID again — abandoning this arrival and resuming the route.")
            self.state = MissionState.SEEKING
            self.hold_position = False
            return
        self.invalid_retry_used = True
        self.node.get_logger().warn(
            "Server said INVALID — creeping further into the zone, then retrying once.")
        self.state = MissionState.INVALID_CREEP
        self.t_creep = now
        self.hold_position = False        # let the rover inch ahead

    def on_server_communication(self, _message: object) -> None:
        """Server messages are unavailable in this workspace."""
        self.node.get_logger().warn(
            "Server communication is disabled; ignoring incoming server data.")

    def on_sign_board(self, raw_data: str) -> None:
        """Handle sign board messages and publish turn intent."""
        if self.state not in (MissionState.SEEKING, MissionState.EXIT):
            return

        sign_map = {}
        for tok in raw_data.split():
            parts = tok.split('=')
            if len(parts) == 2:
                sign_map[parts[0]] = parts[1]
        if not sign_map:
            return

        if self.last_sign_arrow is not None:
            if sign_map == self.last_sign_map:
                return  # same board re-read — stay locked for this junction
            # A different letter->arrow map is a NEW gantry: the locked
            # junction is behind us even if the post-turn reset has not fired
            # yet, so release the lock and read this board.
            self.last_sign_arrow = None

        # Select the sign letter based on current mission phase.
        if self.mission_phase == MissionPhase.PATIENT:
            active_target = self.current_patient_target
        elif self.mission_phase == MissionPhase.HOSPITAL:
            active_target = self.current_hospital_target
        else:
            return  # PARK phase — no sign board needed

        if not active_target:
            return

        code = sign_map.get(active_target.upper())
        if code is None:
            self.node.get_logger().debug(
                f"[SIGN] No direction for '{active_target.upper()}' in: {raw_data}")
            return
        if code not in ARROW_MAP:
            return

        arrow = ARROW_MAP[code]
        self.node.pending_turn_reset = False
        self.node.publisher_turn_intent.publish(String(data=arrow))
        if arrow in ('left', 'right'):
            self.node.last_turn_intent = arrow   # stuck-recovery steers this way
        self.last_sign_arrow = arrow
        self.last_sign_map = sign_map
        self.node.get_logger().info(
            f"[SIGN] Locked '{arrow}' for target '{active_target.upper()}'")


class LineFollower(Node):
    """
    Core controller node for the B3RB buggy.
    Uses Pure Pursuit with arc-length lookahead and confidence-gated speed control.
    """

    BUILDING_PREFIXES = ('PATIENT_', 'HOSPITAL_')

    def __init__(self):
        super().__init__('line_follower')
        self.get_logger().warn(
            "Server communication is disabled: synapse_msgs/msg/ServerCommunication "
            "is unavailable; lane following and onboard sensors remain active.")

        # ---- ROS Parameters ----
        self.declare_parameter('wheelbase',        0.225)
        self.declare_parameter('max_steer_angle',  0.50)
        # Mechanical alignment trim.  Positive is left, matching Joy axis 3.
        # The front-right wheel points slightly outward, so retain a 5 degree
        # left correction while the rover is being driven.
        self.declare_parameter('steering_bias_deg', 5.0)
        self.declare_parameter('max_steer_rate',   2.50)  # normalized turn command per second
        self.declare_parameter('stanley_heading_gain', 0.85)
        self.declare_parameter('stanley_k',        0.45)
        self.declare_parameter('stanley_k_soft',   0.55)
        self.declare_parameter('stanley_k_ff',     0.15)
        self.declare_parameter('stanley_kd_yaw',   0.20)
        self.declare_parameter('min_speed',        0.20)
        self.declare_parameter('max_speed',        0.50)
        self.declare_parameter('lookahead_min',    0.18)
        self.declare_parameter('lookahead_gain',   0.08)
        self.declare_parameter('ema_alpha',        0.40)  # reduced smoothing lag on trajectory for timely steering
        self.declare_parameter('timeout_ms',       200)
        self.declare_parameter('cte_brake_start',  0.15)
        self.declare_parameter('cte_brake_full',   0.35)
        # Slow through detected turns so steering has time to track the lane.
        self.declare_parameter('turn_speed_cap',   0.30)
        # Speed-command slew limiting, mirrors the steering limiter.
        self.declare_parameter('max_accel',        2.0)   # m/s^2 — slower ramp-up
        self.declare_parameter('max_decel',        3.5)   # m/s^2 — faster braking than accel

        self.declare_parameter('curve_speed_k_breakpoints', [0.0, 0.3, 1.0, 2.0, 4.0])
        self.declare_parameter('curve_speed_v_fractions', [1.0, 0.70, 0.50, 0.40, 0.40])
        self.declare_parameter('qr_thresh', 1)
        # Spec: no server quick-ack -> resend at 1 s intervals, at least 5 messages.
        self.declare_parameter('ack_timeout_sec', 1.0)
        self.declare_parameter('waiting_assignment_timeout_sec', 15.0)
        # Forward nudge after the server answers INVALID (spec: move further
        # into the zone, then re-send the letter with a new uid).
        self.declare_parameter('mission_creep_sec', 0.6)

        # ---- APF Parameters ----
        # Moderated APF parameters so obstacle avoidance gives enough offset for
        # cones without steering the rover off the track.
        self.declare_parameter('apf_k_rep',           0.45)  # balanced repulsion force
        self.declare_parameter('apf_d_max',           1.00)  # lookahead obstacle range
        self.declare_parameter('apf_d_max_intersect', 0.55)
        # Narrow the APF field of view so it ignores cones safely on the side of the road.
        # This prevents it from being pushed off-track or threading between side cones.
        self.declare_parameter('apf_angle_min_deg',  -60.0)
        self.declare_parameter('apf_angle_max_deg',   60.0)
        self.declare_parameter('apf_steer_weight',    0.18)  # balanced steering weight
        self.declare_parameter('apf_speed_penalty',   0.15)
        self.declare_parameter('apf_rep_threshold',   0.30)
        self.declare_parameter('apf_min_dist',        0.05)
        # Front-obstacle emergency braking thresholds.  Wider than before so the
        # rover has enough distance to actually stop before contact.
        self.declare_parameter('front_brake_start_m', 1.10)  # begin braking (m)
        self.declare_parameter('front_full_stop_m',   0.55)  # full stop (m)

        # ---- Zone-stop Parameters ----
        # Stopping beside a building must survive a map that changes, so nothing
        # here uses a coordinate.  What DOES carry across maps is the model set:
        # dream_world spawns the same sign board, the same office, the same
        # hospital and the same trolley bed in every raceway — only the poses
        # move.  The zone marker is the QR sign board itself, and the geometry
        # below is that board's, measured out of its own SDF and texture.
        self.declare_parameter('zone_stop_enable',    True)
        self.declare_parameter('zone_creep_speed',    1.5)  # m/s once a building is identified

        # ---- PRIMARY: QR range fix + odometry countdown ----
        # The sign board is a 0.6 m panel at z = 0.9 m carrying a 0.548 m printed
        # symbol, and it has NO collision geometry — the lidar cannot see the zone
        # marker at all, only the building parked a metre or so behind it.  The
        # camera can, so the range is taken there: for a vertical panel, pixel
        # HEIGHT is a clean range cue (unlike width, it is not foreshortened when
        # the board is viewed obliquely on approach).
        #
        #     range = fy * symbol_height_m / height_px
        #
        # One fix (range + bearing) pins the board as a point in the odom frame.
        # After that the stop is pure dead reckoning over ~2.3 m, which is why
        # this survives a curved approach: "abeam" is re-evaluated against the
        # rover's CURRENT heading every tick, instead of hunting for a wall in a
        # body-fixed lidar sector that swings around as the rover turns.
        self.declare_parameter('zone_qr_fix_enable',   True)
        self.declare_parameter('zone_qr_symbol_m',     0.548)  # printed symbol height (m)
        self.declare_parameter('zone_qr_fy',           277.19135284)  # camera fy (px)
        self.declare_parameter('zone_qr_cy',           120.0)  # camera cy (px)
        self.declare_parameter('zone_qr_centre_z_m',   0.9)    # symbol centre height (m)
        self.declare_parameter('zone_qr_cam_z_m',      0.1925) # camera height above ground (m)
        self.declare_parameter('zone_qr_cam_x_m',      0.189)  # camera ahead of base_link (m)
        self.declare_parameter('zone_qr_min_px',       18.0)   # reject junk boxes
        self.declare_parameter('zone_qr_min_fixes',    3)      # before the fix is trusted
        self.declare_parameter('zone_qr_max_range_m',  6.0)    # reject a board across the map
        self.declare_parameter('zone_qr_min_range_m',  0.8)
        self.declare_parameter('zone_qr_max_bearing_deg', 32.0)  # HFOV is 60 deg
        # Stop this far BEFORE the board comes abeam.  Covers the throttle->motion
        # lag and the last unobserved scan interval; the speed term adds the rest.
        self.declare_parameter('zone_stop_lead_m',     0.00)
        self.declare_parameter('zone_stop_lead_sec',   0.30)
        # Hard backstop on the fix: if the countdown somehow never reaches zero,
        # stop once we are inside this radius of the board.
        self.declare_parameter('zone_fix_radius_m',    0.40)
        self.declare_parameter('zone_default_road_width', 0.75) # default fallback road width (m)
        # Widened from 0.25: a missed zone stop (drives past, scores nothing for
        # that delivery) costs far more than an early one (worst case INVALID,
        # a mark deduction, per the competition rules) — bias this gate toward
        # firing reliably rather than precisely.
        self.declare_parameter('zone_width_tol',      0.50)  # m tolerance on "lidar range == road width"
        # The sector must be wide enough to see the WHOLE building face at road
        # width, or the centring test below saturates on long buildings.  With
        # centring on, a wide sector no longer causes early stops — the midpoint
        # condition decides, not first contact.
        self.declare_parameter('zone_side_halfwidth', 52.0)  # deg either side of abeam to search
        self.declare_parameter('zone_min_rays',       4)     # rays that must agree — rejects thin-post spikes
        # Stop when the wall's angular midpoint reaches perpendicular, i.e. the
        # rover is abeam of the CENTRE of the visible face, whatever its length.
        # False restores the old behaviour of stopping at first contact with the
        # leading edge.  The offset trims the resting point: positive = stop
        # while the midpoint is still ahead (further back), negative = let it
        # drift behind perpendicular first (further forward).
        self.declare_parameter('zone_center_stop',       True)
        self.declare_parameter('zone_center_offset_deg', 30.0)
        # Camera-only backstop, used when no range fix was ever obtained.  It is
        # a DISTANCE, not a duration: the QR always clips out of frame at the
        # same 2.27 m (fixed board height, fixed camera height, same models in
        # every map), so "how far past the last sighting" is a constant of the
        # geometry.  The old 2.5 s timer overshot by 2.5 m at the old 1.0 m/s
        # creep, which is most of why a missed primary trigger ended up parked
        # well past the zone.
        self.declare_parameter('zone_backstop_m',     1.80)
        self.declare_parameter('zone_hold_sec',       3.0)   # s to sit still in the zone
        self.declare_parameter('zone_cooldown_sec',   25.0)  # s before the same building can re-trigger
        self.declare_parameter('zone_max_approach_sec', 12.0)  # give up if arrival never confirms

        # ---- Subscriptions ----
        self.subscription_vectors = self.create_subscription(
            BezierTrajectory, '/bezier_trajectory',
            self.bezier_trajectory_callback, QOS_LATEST)
        self.subscription_confidence = self.create_subscription(
            Float32, '/lane_confidence',
            self.confidence_callback, QOS_LATEST)
        self.subscription_lidar = self.create_subscription(
            LaserScan, '/scan',
            self.lidar_callback, QOS_PROFILE_DEFAULT)
        # Cerebri publishes odometry here; nothing publishes plain /odom in
        # this stack, which left omega_meas at 0 and disabled the yaw damping.
        self.subscription_odom = self.create_subscription(
            Odometry, '/cerebri/out/odometry',
            self.odom_callback, QOS_PROFILE_DEFAULT)
        self.subscription_qr = self.create_subscription(
            String, '/qr_detection',
            self.qr_detection_callback, QOS_PROFILE_DEFAULT)
        self.subscription_signs = self.create_subscription(
            String, '/sign_board_detection',
            self.sign_board_callback, QOS_LATCHED)
        self.subscription_intersection = self.create_subscription(
            Bool, '/intersection_detected',
            self.intersection_callback, QOS_PROFILE_DEFAULT)
        self.subscription_qr_geom = self.create_subscription(
            String, '/qr_geometry',
            self.qr_geometry_callback, QOS_PROFILE_DEFAULT)
        self.subscription_lane_edges = self.create_subscription(
            String, '/lane_edges',
            self.lane_edges_callback, QOS_PROFILE_DEFAULT)
        # Parking-bay marker cones, in base_link metres.  Listened to for the
        # whole run so a bay driven past before the final OK is still known
        # about when the bonus becomes available.
        self.subscription_park_cones = self.create_subscription(
            String, '/parking_cones',
            self.parking_cones_callback, QOS_PROFILE_DEFAULT)

        # ---- Publishers ----
        self.publisher_joy    = self.create_publisher(
            Joy, '/cerebri/in/joy', QOS_PROFILE_DEFAULT)
        self.publisher_turn_intent = self.create_publisher(
            String, '/turn_intent', QOS_LATCHED)
        self.publisher_zone = self.create_publisher(
            String, '/zone_status', QOS_PROFILE_DEFAULT)

        # Debug publishers
        self.pub_lookahead  = self.create_publisher(PointStamped, '/debug/lookahead_point',  QOS_PROFILE_DEFAULT)
        self.pub_curvature  = self.create_publisher(Float32, '/debug/curvature', QOS_PROFILE_DEFAULT)
        self.pub_speed      = self.create_publisher(Float32, '/debug/speed', QOS_PROFILE_DEFAULT)
        self.pub_drive_speed = self.create_publisher(Float32, '/debug/drive_speed', QOS_PROFILE_DEFAULT)
        self.pub_actual_speed = self.create_publisher(Float32, '/debug/actual_speed', QOS_PROFILE_DEFAULT)
        self.pub_trajectory_age = self.create_publisher(Float32, '/debug/trajectory_age', QOS_PROFILE_DEFAULT)
        self.pub_front_distance = self.create_publisher(Float32, '/debug/front_distance', QOS_PROFILE_DEFAULT)
        self.pub_front_distance_raw = self.create_publisher(Float32, '/debug/front_distance_raw', QOS_PROFILE_DEFAULT)
        self.pub_cte        = self.create_publisher(Float32, '/debug/cte', QOS_PROFILE_DEFAULT)
        self.pub_heading    = self.create_publisher(Float32, '/debug/heading', QOS_PROFILE_DEFAULT)
        self.pub_turn       = self.create_publisher(Float32, '/debug/target_turn', QOS_PROFILE_DEFAULT)
        self.pub_apf_rep_fx     = self.create_publisher(Float32, '/debug/apf_rep_fx', QOS_PROFILE_DEFAULT)
        self.pub_apf_rep_fy     = self.create_publisher(Float32, '/debug/apf_rep_fy', QOS_PROFILE_DEFAULT)
        self.pub_apf_repulsion  = self.create_publisher(Float32, '/debug/apf_repulsion', QOS_PROFILE_DEFAULT)
        self.pub_apf_correction = self.create_publisher(Float32, '/debug/apf_correction', QOS_PROFILE_DEFAULT)
        # Live zone-fix countdown, for validating an approach without re-reading
        # the log: metres still to run before the sign board comes abeam.
        self.pub_zone_to_go = self.create_publisher(Float32, '/debug/zone_to_go', QOS_PROFILE_DEFAULT)
        self.pub_zone_range = self.create_publisher(Float32, '/debug/zone_range', QOS_PROFILE_DEFAULT)

        # ---- Controller objects ----
        self.traj_follower = TrajectoryFollower(
            alpha_ema=self.get_parameter('ema_alpha').value)

        self.stanley = StanleyController(
            max_steer_angle=self.get_parameter('max_steer_angle').value,
            k_heading      =self.get_parameter('stanley_heading_gain').value,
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
            curve_speed_k   =self.get_parameter('curve_speed_k_breakpoints').value,
            curve_speed_v   =self.get_parameter('curve_speed_v_fractions').value,
            max_accel       =self.get_parameter('max_accel').value,
            max_decel       =self.get_parameter('max_decel').value)
        self.front_distance_filter = FrontDistanceFilter()

        self.apf = APFController(
            k_rep           =self.get_parameter('apf_k_rep').value,
            d_max           =self.get_parameter('apf_d_max').value,
            d_max_intersect =self.get_parameter('apf_d_max_intersect').value,
            angle_min_deg   =self.get_parameter('apf_angle_min_deg').value,
            angle_max_deg   =self.get_parameter('apf_angle_max_deg').value,
            min_dist        =self.get_parameter('apf_min_dist').value)

        self.mission_manager = MissionManager(self)
        # Bonus-only state machine.  It declares its own parameters and stays
        # inert (update() returns False) until the mission reaches PARK.
        self.parking = ParkingPlanner(self)

        # ---- State ----
        self.target_speed    = 0.0
        self.target_turn     = 0.0
        self.lane_confidence = 1.0
        self.omega_meas      = 0.0
        self.at_intersection = False
        self.was_in_intersection = False
        self.pending_turn_reset = False
        self.intersection_exit_time = self.get_clock().now()
        
        now = self.get_clock().now()
        self.last_traj_time  = now
        self.last_scan_time  = now
        self.last_conf_time  = now
        self.last_odom_time  = now
        self.last_intersection_time = now

        self.latest_scan        = None
        self.apf_rep_fx         = 0.0
        self.apf_rep_fy         = 0.0
        self.apf_rep_magnitude  = 0.0
        self.apf_raw_correction = 0.0
        self._drive_log_counter = 0

        self.current_x          = 0.0
        self.current_y          = 0.0
        self.current_yaw        = 0.0

        # ---- Zone-stop state ----
        self.zone_state    = 'IDLE'    # IDLE -> APPROACH -> HOLD -> IDLE
        self.zone_target   = None      # building name currently being approached
        self.zone_side     = None      # 'L' or 'R' — which side the QR was seen on
        self.zone_t0       = None      # when the approach started
        self.zone_hold_t0  = None
        self.zone_visited  = {}        # building -> time of last stop (cooldown)
        self.qr_was_clipping = False   # symbol reached the top of frame before it vanished
        # Odom-frame fixes of the sign board for the current target.  Each entry
        # is (x, y); the working estimate is their component-wise median, so a
        # single mis-sized pixel box cannot drag the stop point.
        self.zone_fixes    = []
        self.zone_odom_at_last_qr = None   # (x, y) when the target QR was last decoded
        self.lane_left_m   = None      # road geometry from edge_vectors
        self.lane_right_m  = None
        self.lane_width_m  = None      # measured road width - the lidar stop reference

        # ---- Stuck-recovery state ----
        # Triggered when the rover stops unintentionally (commanded speed ~0
        # in SEEKING/EXIT with no hold) for more than STUCK_TIMEOUT_SEC:
        # reverse briefly, then turn-and-drive forward toward the last sign
        # intent.  A changed viewpoint lets the corridor tracker re-acquire,
        # breaking the confidence-zero freeze that otherwise lasts forever.
        self.STUCK_TIMEOUT_SEC  = 5.0   # seconds stopped before recovery kicks in
        self.REVERSE_DURATION   = 1.0   # seconds to reverse
        self.TURN_DURATION      = 1.0   # seconds to turn-and-drive forward
        self.REVERSE_SPEED      = 0.5   # m/s while backing up
        self.RECOVERY_FWD_SPEED = 0.7   # m/s during the turn-forward phase
        self._stuck_since       = None  # when the rover first stopped
        self._recovery_phase    = 0     # 0=normal, 1=reversing, 2=path-following forward
        self._recovery_start    = None
        self._recovery_count    = 0
        self.last_turn_intent   = 'straight'

        # Send the latest trajectory command at 20 Hz. The camera callback
        # updates the target independently whenever a fresh frame arrives.
        self.control_timer = self.create_timer(0.05, self.publish_drive_commands)
        self.get_logger().info(
            f"LineFollower ready – wheelbase={self.get_parameter('wheelbase').value:.4f} m")

    # ------------------------------------------------------------------
    # Road geometry from edge_vectors
    # ------------------------------------------------------------------

    def lane_edges_callback(self, message):
        """Road geometry (m) measured by edge_vectors: 'left|right|width|n'."""
        p = message.data.split('|')
        if len(p) < 3:
            return
        try:
            self.lane_left_m = float(p[0])
            self.lane_right_m = float(p[1])
            self.lane_width_m = float(p[2])
        except ValueError:
            pass

    # ------------------------------------------------------------------
    # Zone stop
    # ------------------------------------------------------------------

    def qr_geometry_callback(self, message):
        """Arm an approach when a building QR is seen, and fix the board in odom.

        Payload is 'text|bearing_deg|top_px|clipping[|w_px|h_px]'.  The bearing
        says which side of the road the building is on; `clipping` says the symbol
        has climbed to the top of frame, i.e. we are as close as the camera can
        read.  When the pixel box is present it also yields a range, which is what
        turns a bearing into an actual point to stop beside.
        """
        if not self.get_parameter('zone_stop_enable').value:
            return
        parts = message.data.split('|')
        if len(parts) < 4:
            return
        payload, bearing_s, _top_s, clip_s = parts[0], parts[1], parts[2], parts[3]

        # A decoy must never trigger a stop, and 'HOSPITAL_1' is a substring of
        # 'FAKE_HOSPITAL_1', so reject on the whole payload before matching.
        up = payload.upper()
        if 'FAKE' in up:
            return
        name = None
        for pref in self.BUILDING_PREFIXES:
            i = up.find(pref)
            if i >= 0:
                name = up[i:].rstrip('}').strip()
                break
        if name is None:
            return

        now = self.get_clock().now()
        try:
            bearing = float(bearing_s)
            clipping = bool(int(clip_s))
        except ValueError:
            return

        if self.zone_state == 'IDLE':
            last = self.zone_visited.get(name)
            if last is not None and (now - last).nanoseconds / 1e9 < \
                    float(self.get_parameter('zone_cooldown_sec').value):
                return                              # already stopped here recently
            # Only arm for the building we are actually hunting.  Passing any
            # other one costs nothing and time is scored, so we drive straight by.
            if not self.mission_manager.wants_building(name):
                return
            self.zone_state = 'APPROACH'
            self.zone_target = name
            self.zone_side = 'R' if bearing >= 0.0 else 'L'
            self.zone_t0 = now
            self.qr_was_clipping = False
            self.zone_fixes = []
            self.zone_odom_at_last_qr = None
            self.get_logger().info(
                f'[ZONE] {name} sighted on the {self.zone_side} — slowing to creep')

        if self.zone_state == 'APPROACH' and name == self.zone_target:
            self.zone_odom_at_last_qr = (self.current_x, self.current_y)
            if clipping:
                self.qr_was_clipping = True
            h_px = None
            if len(parts) >= 6:
                try:
                    h_px = float(parts[5])
                except ValueError:
                    h_px = None
            try:
                top_px = float(_top_s)
            except ValueError:
                top_px = None
            self._add_zone_fix(bearing, h_px, top_px, clipping)

    def _range_cross_check(self, h_px, top_px, rng):
        """Second, independent range estimate — a self-test of the calibration.

        The primary range comes from the symbol's SIZE in frame.  This one comes
        from its POSITION: the symbol centre sits at a known height, the camera
        looks level, so the row it lands on fixes the range through the same
        pinhole.  The two share no constant except the intrinsics, so agreement
        means `zone_qr_symbol_m` and the mounting heights are all right — and a
        persistent disagreement in a new map is the one thing that would
        silently bias every stop, so it is worth being told about.
        """
        cy = float(self.get_parameter('zone_qr_cy').value)
        dz = (float(self.get_parameter('zone_qr_centre_z_m').value)
              - float(self.get_parameter('zone_qr_cam_z_m').value))
        v_centre = top_px + h_px / 2.0
        if cy - v_centre < 1.0:          # symbol at/above the optical axis: ill-conditioned
            return
        d_row = float(self.get_parameter('zone_qr_fy').value) * dz / (cy - v_centre)
        err = abs(d_row - rng) / max(rng, 1e-6)
        if err > 0.20:
            self.get_logger().warn(
                f'[ZONE] QR range self-check disagrees by {err*100:.0f}% '
                f'(size={rng:.2f} m vs row={d_row:.2f} m). Check '
                f'zone_qr_symbol_m / zone_qr_cam_z_m against this board.',
                throttle_duration_sec=5.0)

    def _add_zone_fix(self, bearing_deg, h_px, top_px, clipping):
        """Turn one QR sighting into an odom-frame fix of the sign board.

        A clipped symbol has lost its top rows, so its pixel height understates
        the range — those frames still keep the approach alive but must never
        feed the fix.
        """
        if not bool(self.get_parameter('zone_qr_fix_enable').value):
            return
        if h_px is None or clipping:
            return
        if h_px < float(self.get_parameter('zone_qr_min_px').value):
            return
        if abs(bearing_deg) > float(self.get_parameter('zone_qr_max_bearing_deg').value):
            return
        # Stale odometry would place the fix at a pose the rover was never in.
        if (self.get_clock().now() - self.last_odom_time).nanoseconds / 1e9 > \
                self.get_parameter('timeout_ms').value / 1000.0:
            return

        fy = float(self.get_parameter('zone_qr_fy').value)
        rng = fy * float(self.get_parameter('zone_qr_symbol_m').value) / h_px
        if not (float(self.get_parameter('zone_qr_min_range_m').value) <= rng <=
                float(self.get_parameter('zone_qr_max_range_m').value)):
            return
        if top_px is not None:
            self._range_cross_check(h_px, top_px, rng)

        # Camera frame -> base_link.  Bearing is +ve to the RIGHT of centre,
        # which is -y in the rover's frame.
        th = math.radians(bearing_deg)
        bx = float(self.get_parameter('zone_qr_cam_x_m').value) + rng * math.cos(th)
        by = -rng * math.sin(th)

        c, s = math.cos(self.current_yaw), math.sin(self.current_yaw)
        px = self.current_x + bx * c - by * s
        py = self.current_y + bx * s + by * c

        self.zone_fixes.append((px, py))
        if len(self.zone_fixes) > 15:
            self.zone_fixes.pop(0)

    def _zone_fix_point(self):
        """Median of the accumulated fixes, or None until there are enough."""
        if len(self.zone_fixes) < int(self.get_parameter('zone_qr_min_fixes').value):
            return None
        xs = sorted(f[0] for f in self.zone_fixes)
        ys = sorted(f[1] for f in self.zone_fixes)
        m = len(xs) // 2
        return xs[m], ys[m]

    def _zone_fix_progress(self):
        """(distance still to run before abeam, straight-line range) or None.

        Both are measured from the rover's CURRENT pose and heading, so a rover
        still coming out of a bend gets the same answer as one on a straight —
        which is the whole point of fixing the board in odom rather than hunting
        for it in a body-fixed lidar sector.
        """
        p = self._zone_fix_point()
        if p is None:
            return None
        # Without live odometry the fix cannot be counted down, and a frozen pose
        # would hold to_go constant forever.  Fall through to the lidar instead.
        if (self.get_clock().now() - self.last_odom_time).nanoseconds / 1e9 > \
                self.get_parameter('timeout_ms').value / 1000.0:
            return None
        dx = p[0] - self.current_x
        dy = p[1] - self.current_y
        ahead = dx * math.cos(self.current_yaw) + dy * math.sin(self.current_yaw)
        return ahead, math.hypot(dx, dy)

    def _side_obstacle_distance(self, side):
        """Nearest solid return abeam on `side`, or None.

        Requires several neighbouring rays to agree: a single ray dipping from
        1.1 m to 0.3 m is a sign post clipping the beam, not a building face.
        """
        scan = self.latest_scan
        if scan is None or not scan.ranges:
            return None
        half = math.radians(float(self.get_parameter('zone_side_halfwidth').value))
        centre = PI / 2.0 if side == 'L' else -PI / 2.0
        hits = []
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r <= scan.range_min or r >= scan.range_max:
                continue
            a = scan.angle_min + i * scan.angle_increment
            a = math.atan2(math.sin(a - centre), math.cos(a - centre))
            if abs(a) <= half:
                hits.append(r * math.cos(a))
        n = int(self.get_parameter('zone_min_rays').value)
        if len(hits) < n:
            return None
        hits.sort()
        return hits[n - 1]          # n-th nearest: robust to isolated spikes

    def _side_wall_centre_offset(self, side, max_lateral):
        """Angular midpoint of the wall abeam on `side`, in degrees.

        Positive = the visible face lies mostly AHEAD of perpendicular,
        negative = mostly behind; zero = the rover is abeam of its centre.
        Uses the perpendicular component r*cos(a) to accept oblique rays, so a
        flat wall is kept whole rather than trimmed to the rays near abeam.
        None until zone_min_rays rays hit a surface within max_lateral.
        """
        scan = self.latest_scan
        if scan is None or not scan.ranges:
            return None
        half = math.radians(float(self.get_parameter('zone_side_halfwidth').value))
        centre = PI / 2.0 if side == 'L' else -PI / 2.0
        sign = -1.0 if side == 'L' else 1.0   # maps "toward the nose" to +ve
        offs = []
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r <= scan.range_min or r >= scan.range_max:
                continue
            a = scan.angle_min + i * scan.angle_increment
            a = math.atan2(math.sin(a - centre), math.cos(a - centre))
            if abs(a) > half or r * math.cos(a) > max_lateral:
                continue
            offs.append(sign * math.degrees(a))
        if len(offs) < int(self.get_parameter('zone_min_rays').value):
            return None
        offs.sort()
        return offs[len(offs) // 2]

    def _side_ray_count(self, side):
        """How many rays actually return anything abeam — diagnostic only."""
        scan = self.latest_scan
        if scan is None or not scan.ranges:
            return -1
        half = math.radians(float(self.get_parameter('zone_side_halfwidth').value))
        centre = PI / 2.0 if side == 'L' else -PI / 2.0
        n = 0
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r <= scan.range_min or r >= scan.range_max:
                continue
            a = scan.angle_min + i * scan.angle_increment
            if abs(math.atan2(math.sin(a - centre), math.cos(a - centre))) <= half:
                n += 1
        return n

    def _fmt_centre_off(self, lateral, width):
        """Centre offset for the approach trace, or 'none' while unavailable."""
        if lateral is None or width is None or self.zone_side is None:
            return 'none'
        off = self._side_wall_centre_offset(
            self.zone_side,
            width + float(self.get_parameter('zone_width_tol').value))
        return 'none' if off is None else f'{off:+.1f}deg'

    def _zone_reset(self):
        """Return the zone machine to IDLE and drop everything leg-specific."""
        self.zone_state = 'IDLE'
        self.zone_target = None
        self.zone_side = None
        self.qr_was_clipping = False
        self.zone_fixes = []
        self.zone_odom_at_last_qr = None

    def _update_zone_stop(self, now):
        """Drive the zone state machine.  Returns True while it owns the throttle."""
        if not self.get_parameter('zone_stop_enable').value:
            return False

        if self.zone_state == 'HOLD':
            # The mission holds us in place while it talks to the server; the
            # rules penalise leaving a zone before the assignment arrives.
            if self.mission_manager.hold_position:
                return True
            if (now - self.zone_hold_t0).nanoseconds / 1e9 >= \
                    float(self.get_parameter('zone_hold_sec').value):
                self.get_logger().info(f'[ZONE] leaving {self.zone_target}')
                self.zone_visited[self.zone_target] = now
                self._zone_reset()
                return False
            return True

        if self.zone_state != 'APPROACH':
            return False

        # Give up if arrival never confirms, so a glimpsed QR cannot strand us.
        if (now - self.zone_t0).nanoseconds / 1e9 > \
                float(self.get_parameter('zone_max_approach_sec').value):
            self.get_logger().warn(f'[ZONE] {self.zone_target} approach timed out')
            self.zone_visited[self.zone_target] = now
            self._zone_reset()
            return False

        # Arrival test 1 — FALLBACK, for an approach with no usable QR range fix.
        # Stop when the perpendicular range on the target side has closed to the
        # width of the road as measured live by edge_vectors.  This is a weak
        # test and is no longer primary: the zone marker is the sign board, which
        # has no collision geometry at all, so what the lidar actually finds is
        # the office or hospital parked behind it — a metre or more past the
        # point we want, at an offset that depends on how that building happens
        # to be placed in this particular map.
        lateral = self._side_obstacle_distance(self.zone_side)
        width = self.lane_width_m if self.lane_width_m is not None else float(
            self.get_parameter('zone_default_road_width').value)
        reason = None


        prog = self._zone_fix_progress()
        self.pub_zone_to_go.publish(Float32(data=float('nan') if prog is None else float(prog[0])))
        self.pub_zone_range.publish(Float32(data=float('nan') if prog is None else float(prog[1])))

        self._zone_dbg = getattr(self, '_zone_dbg', 0) + 1
        if self._zone_dbg % 10 == 0:      # so the approach can be traced
            self.get_logger().info(
                f'[ZONE:{self.zone_target}/{self.zone_side}] '
                f'fix={"none" if prog is None else f"to_go={prog[0]:+.2f} rng={prog[1]:.2f} n={len(self.zone_fixes)}"} '
                f'lidar_abeam={"none" if lateral is None else f"{lateral:.2f}"} '
                f'road_width={"none" if width is None else f"{width:.2f}"} '
                f'rays={self._side_ray_count(self.zone_side)} '
                f'centre_off={self._fmt_centre_off(lateral, width)}')

        # Arrival test 0 — PRIMARY, and the only one that is map-portable by
        # construction.  The sign board has been pinned as a point in the odom
        # frame; stop when it comes abeam of the rover's current heading, or when
        # we are inside the fix radius (covers a fix whose bearing was poor).
        if prog is not None:
            to_go, rng = prog
            lead = (float(self.get_parameter('zone_stop_lead_m').value)
                    + max(0.0, self.target_speed)
                    * float(self.get_parameter('zone_stop_lead_sec').value))
            if to_go <= lead:
                reason = (f'QR-FIX: board abeam (to_go={to_go:+.2f} m, '
                          f'lead={lead:.2f} m, range={rng:.2f} m, '
                          f'n={len(self.zone_fixes)})')
            elif rng <= float(self.get_parameter('zone_fix_radius_m').value):
                reason = f'QR-FIX: inside {rng:.2f} m of the board'

        if reason is None and lateral is not None and width is not None:
            gate = width + float(self.get_parameter('zone_width_tol').value)
            if lateral <= gate:
                if not bool(self.get_parameter('zone_center_stop').value):
                    reason = (f'LIDAR: {lateral:.2f} m abeam reached road width '
                              f'{width:.2f} m')
                else:
                    # The wall is alongside; keep creeping until its angular
                    # midpoint crosses perpendicular, so we halt abeam of the
                    # centre of the face rather than at its leading edge.
                    off = self._side_wall_centre_offset(self.zone_side, gate)
                    if off is not None and off <= float(
                            self.get_parameter('zone_center_offset_deg').value):
                        reason = (f'LIDAR: wall centred abeam ({off:+.1f} deg), '
                                  f'{lateral:.2f} m at road width {width:.2f} m')


        # Arrival test 3 — BACKSTOP ONLY, for an approach that never yielded a
        # usable pixel box.  Losing the QR does NOT mean "stop": it means the
        # board has climbed out of the top of frame, which the pinhole geometry
        # puts at a fixed 2.27 m short of it.  So run that distance off the
        # ODOMETER rather than a stopwatch — a timer stops wherever the creep
        # speed happens to have carried us.
        if reason is None and self.qr_was_clipping and \
                self.zone_odom_at_last_qr is not None:
            gone_m = math.hypot(self.current_x - self.zone_odom_at_last_qr[0],
                                self.current_y - self.zone_odom_at_last_qr[1])
            if gone_m > float(self.get_parameter('zone_backstop_m').value):
                reason = (f'BACKSTOP: no trigger fired; {gone_m:.2f} m run since '
                          f'the QR clipped out of frame')

        if reason:
            self.zone_state = 'HOLD'
            self.zone_hold_t0 = now
            self.get_logger().info(f'[ZONE] STOP at {self.zone_target} — {reason}')
            self.publisher_zone.publish(String(
                data=f'{self.zone_target}|stopped|{reason}'))
            # Hand over to the mission: it verifies this is the right building
            # before anything is transmitted.
            self.mission_manager.on_zone_reached(self.zone_target, now)
        return True

    def _update_stuck_recovery(self, now: rclpy.time.Time) -> bool:
        """Reverse-and-turn escape from unintended stops.

        The confidence gate can freeze the rover with the border line filling
        the camera's near view; a stationary camera never re-acquires, so the
        stop is permanent without intervention.  Phase 1 backs straight up,
        phase 2 drives forward steering toward the last sign-board intent.
        Returns True while recovery owns speed/turn.
        """
        mm = self.mission_manager
        t = now.nanoseconds / 1e9

        # A stop caused by the front emergency brake is an intentional halt in
        # front of an obstacle, NOT "stuck". Letting recovery re-throttle here
        # drives the rover forward into the very cone that stopped it.
        front_d = self.mission_manager.front_distance
        obstacle_present = front_d < float(
            self.get_parameter('front_brake_start_m').value)

        if self._recovery_phase == 1:
            if t - self._recovery_start >= self.REVERSE_DURATION:
                self.get_logger().info(
                    '[RECOVERY] reversing done — handing Phase 2 to Stanley/edge-vector path.')
                self._recovery_phase = 2
                self._recovery_start = t
            else:
                self.target_speed = -self.REVERSE_SPEED
                self.target_turn = 0.0
                return True
        if self._recovery_phase == 2:
            if t - self._recovery_start >= self.TURN_DURATION:
                self.get_logger().info('[RECOVERY] done — resuming normal control.')
                self._recovery_phase = 0
                self._stuck_since = None
                return False
            # Phase 2: defer steering to the Stanley/Bezier path controller.
            # bezier_trajectory_callback has already written self.target_turn
            # from the live edge-vector path, so we only floor the speed here
            # to guarantee the rover actually moves when confidence is low.
            # The brake owns speed when an obstacle is ahead: never floor the
            # recovery speed above what bezier_trajectory_callback allowed.
            if not obstacle_present and self.target_speed < self.RECOVERY_FWD_SPEED:
                self.target_speed = self.RECOVERY_FWD_SPEED
            return True

        # Arm only on UNINTENDED stops: never while holding for the server, at
        # a zone stop, waiting for an assignment, or during the INVALID creep —
        # leaving a zone early is a codified penalty.
        eligible = (
            mm.state in (MissionState.SEEKING, MissionState.EXIT)
            and not mm.hold_position
            and self.zone_state != 'HOLD'
        )
        # obstacle_present is intentionally NOT part of this gate. A front-brake
        # stop pinned by a static obstacle would otherwise reset _stuck_since on
        # every tick forever, since front_distance cannot recover without the
        # rover moving. Phase 1 always reverses (moving away from a frontal
        # obstacle, which is safe); Phase 2 below still independently refuses to
        # floor speed forward while obstacle_present is true.
        if not eligible or abs(self.target_speed) > 0.05:
            self._stuck_since = None
            return False
        if self._stuck_since is None:
            self._stuck_since = t
            return False
        if t - self._stuck_since >= self.STUCK_TIMEOUT_SEC:
            self._recovery_count += 1
            self.get_logger().warn(
                f'[RECOVERY] #{self._recovery_count}: stopped '
                f'{self.STUCK_TIMEOUT_SEC:.0f}s in {mm.state.name} — reversing '
                f'{self.REVERSE_DURATION:.0f}s, then handing steering to Stanley/edge-vector path.')
            self._recovery_phase = 1
            self._recovery_start = t
            self._stuck_since = None
            self.target_speed = -self.REVERSE_SPEED
            self.target_turn = 0.0
            return True
        return False

    def _check_watchdogs(self, now: rclpy.time.Time) -> None:
        """Check for stale inputs and apply safe fallbacks."""
        timeout_sec = self.get_parameter('timeout_ms').value / 1000.0
        
        if (now - self.last_scan_time).nanoseconds / 1e9 > timeout_sec:
            self.apf_rep_fx = 0.0
            self.apf_rep_fy = 0.0
            self.apf_rep_magnitude = 0.0
            self.apf_raw_correction = 0.0
            
        if (now - self.last_conf_time).nanoseconds / 1e9 > timeout_sec:
            self.lane_confidence = 0.0
            
        if (now - self.last_odom_time).nanoseconds / 1e9 > timeout_sec:
            self.omega_meas = 0.0
            
        if (now - self.last_intersection_time).nanoseconds / 1e9 > timeout_sec:
            self.at_intersection = False

    def publish_drive_commands(self) -> None:
        now = self.get_clock().now()
        
        if self.pending_turn_reset:
            now_sec = now.nanoseconds / 1e9
            exit_sec = self.intersection_exit_time.nanoseconds / 1e9
            if (now_sec - exit_sec) >= 3.0:
                self.get_logger().info("Turn completed (3.0s after intersection exit) — clearing turn intent to 'straight' and resetting sign lock.")
                self.publisher_turn_intent.publish(String(data='straight'))
                self.mission_manager.last_sign_arrow = None
                self.last_turn_intent = 'straight'   # consumed — don't let recovery replay it at the next junction
                self.pending_turn_reset = False

        self._check_watchdogs(now)
        self.mission_manager.process_timer(now)

        timeout_sec = self.get_parameter('timeout_ms').value / 1000.0
        dt = (now - self.last_traj_time).nanoseconds / 1e9
        self.pub_trajectory_age.publish(Float32(data=float(dt)))
        if dt > timeout_sec:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Zone stop owns the throttle while approaching or holding at a building.
        zone_active = self._update_zone_stop(now)
        if zone_active:
            if self.zone_state == 'HOLD':
                self.target_speed = 0.0
                self.target_turn  = 0.0
            else:
                self.target_speed = min(
                    self.target_speed,
                    float(self.get_parameter('zone_creep_speed').value))

        # INVALID recovery: force a creep so the rover nudges deeper into the
        # zone before the retry — overrides the zone HOLD zeroing above.
        if self.mission_manager.state == MissionState.INVALID_CREEP:
            self.target_speed = float(self.get_parameter('zone_creep_speed').value)

        # Override speed/turn based on mission state — these take priority over trajectory.
        if self.mission_manager.hold_position:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Parking bonus.  Inert until every patient is delivered and the server
        # has answered OK; from then on the bay is off the road, so there is
        # nothing left for the line follower to contribute and the parking
        # machine owns the throttle outright.
        parking_active = self.parking.update(now)
        if parking_active:
            self.target_speed = self.parking.speed
            self.target_turn  = self.parking.turn

        # Stuck recovery runs last so it judges (and may override) the final
        # commanded motion for this cycle.  Parking does its own reversing and
        # deliberately sits still between shuffles, so recovery stays out of it.
        if not parking_active:
            self._update_stuck_recovery(now)

        # A close obstacle must stop forward motion on the drive tick, even if
        # the next camera trajectory has not arrived yet. Reversing to clear a
        # stuck rover remains possible, and parking retains its own control.
        if (not parking_active and self.target_speed > 0.0
                and self.mission_manager.front_distance <
                float(self.get_parameter('front_full_stop_m').value)):
            self.target_speed = 0.0

        self._drive_log_counter += 1
        if self._drive_log_counter >= 20:
            self._drive_log_counter = 0
            self.get_logger().info(
                f"[DRIVE] state={self.mission_manager.state.name}, "
                f"hold={self.mission_manager.hold_position}, "
                f"speed={self.target_speed:.2f}, turn={self.target_turn:.2f}, "
                f"front_dist={self.mission_manager.front_distance:.2f}, "
                f"traj_age={dt:.3f}s, conf={self.lane_confidence:.2f}")

        # Controllers produce a normalized turn command, while the alignment
        # correction is specified in physical steering degrees.  Convert it
        # using the configured full-scale steering angle and clamp again so a
        # bias cannot push a command past the actuator limits.  Do not hold the
        # wheels left when the rover is stopped.
        steering_bias = 0.0
        if abs(self.target_speed) > 1e-6:
            bias_rad = math.radians(self.get_parameter('steering_bias_deg').value)
            steering_bias = bias_rad / self.stanley.max_steer_angle
        commanded_turn = max(TURN_MIN, min(TURN_MAX, self.target_turn + steering_bias))

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]
        msg.axes    = [0.0, float(self.target_speed), 0.0, float(commanded_turn)]
        self.publisher_joy.publish(msg)
        self.pub_drive_speed.publish(Float32(data=float(self.target_speed)))
        self.speed_controller.sync_command(self.target_speed)

    def bezier_trajectory_callback(self, message: BezierTrajectory) -> None:
        if not message.curves:
            return

        # Do not update speed/turn while the mission manager owns the motion.
        mm = self.mission_manager
        if mm.hold_position:
            # Still update the trajectory so lookahead is fresh when we resume.
            curve = message.curves[0]
            if len(curve.x) >= 3 and len(curve.y) >= 3:
                self.traj_follower.update_trajectory(
                    (curve.x[0], curve.y[0]),
                    (curve.x[1], curve.y[1]),
                    (curve.x[2], curve.y[2]))
            self.last_traj_time = self.get_clock().now()
            return
            
        if len(message.curves) > 1:
            self.get_logger().debug("Received multiple curves; only curve 0 is used for trajectory following.")

        now = self.get_clock().now()
        dt = (now - self.last_traj_time).nanoseconds / 1e9
        # Clamp dt to avoid massive steering jumps
        dt = max(0.01, min(dt, 0.2))
        self.last_traj_time = now

        curve = message.curves[0]
        if len(curve.x) < 3 or len(curve.y) < 3:
            return

        c0 = (curve.x[0], curve.y[0])
        c1 = (curve.x[1], curve.y[1])
        c2 = (curve.x[2], curve.y[2])

        self.traj_follower.update_trajectory(c0, c1, c2)

        if len(curve.x) >= 1 and len(curve.y) >= 1 and len(curve.yaw) >= 1:
            x0 = curve.x[0]
            y0 = curve.y[0]
            yaw0 = curve.yaw[0]
            
            cte = y0 * math.cos(yaw0) - x0 * math.sin(yaw0)
            heading = yaw0
        else:
            cte = 0.0
            heading = 0.0

        lookahead_min  = self.get_parameter('lookahead_min').value
        lookahead_gain = self.get_parameter('lookahead_gain').value

        # Brake on the worst curvature within the braking distance at the
        # current speed (s^2/2a), so a long corner's tightest point ages out of
        # the window once you're past it instead of holding for its whole
        # length. The speed rate limiter below smooths the entry transition
        # that the old fixed 1.4 m window was compensating for. (The rough
        # lookahead point always lies inside this window, so no separate
        # comparison.)
        preview_dist = max(0.6, self.target_speed ** 2
                           / (2.0 * self.speed_controller.max_decel))
        kappa_window = self.traj_follower.max_abs_curvature(preview_dist)
        kappa_for_speed = kappa_window

        self.target_speed = self.speed_controller.compute_speed(
            kappa_for_speed, self.lane_confidence, cte=cte,
            at_intersection=self.at_intersection, dt=dt)

        # Hard cap through the whole turn window: whatever the instantaneous
        # curvature reads mid-turn, the speed cannot surge back to full.
        if self.at_intersection:
            self.target_speed = min(
                self.target_speed,
                float(self.get_parameter('turn_speed_cap').value))

        apf_rep_threshold = self.get_parameter('apf_rep_threshold').value
        if self.apf_rep_magnitude > apf_rep_threshold:
            lookahead_dist = lookahead_min
        else:
            lookahead_dist = lookahead_min + lookahead_gain * self.target_speed
        lookahead_pt, _, kappa, _ = self.traj_follower.get_lookahead(lookahead_dist)

        # Fold the APF correction into the steering law so it is rate-limited
        # with Stanley's output and prev_turn stays in sync with what is
        # actually commanded. Adding it after compute_steering bypassed the
        # limiter and left a stale reference, which compounded frame to frame.
        apf_steer_weight  = self.get_parameter('apf_steer_weight').value
        apf_speed_penalty = self.get_parameter('apf_speed_penalty').value
        apf_active        = self.apf_rep_magnitude > 1e-4

        self.target_turn = self.stanley.compute_steering(
            heading, cte, self.target_speed, dt,
            kappa=kappa, omega_meas=self.omega_meas,
            apf_norm=apf_steer_weight * self.apf_raw_correction if apf_active else 0.0)

        if apf_active:
            rep_frac = min(1.0, self.apf_rep_magnitude / max(apf_rep_threshold, 1e-4))
            speed_scale = max(0.0, 1.0 - apf_speed_penalty * rep_frac)
            self.target_speed = max(0.0, self.target_speed * speed_scale)

        # Emergency braking / speed scaling for close frontal obstacles.
        # Thresholds are parameters so they can be tuned without a code change.
        front_d      = self.mission_manager.front_distance
        brake_start  = float(self.get_parameter('front_brake_start_m').value)
        full_stop    = float(self.get_parameter('front_full_stop_m').value)
        if front_d < full_stop:
            self.target_speed = 0.0
        elif front_d < brake_start:
            brake_factor = (front_d - full_stop) / (brake_start - full_stop)
            self.target_speed *= max(0.0, brake_factor)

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

    def confidence_callback(self, message: Float32) -> None:
        self.lane_confidence = float(message.data)
        self.last_conf_time = self.get_clock().now()

    def odom_callback(self, message: Odometry) -> None:
        self.pub_actual_speed.publish(Float32(data=float(message.twist.twist.linear.x)))
        self.omega_meas = float(message.twist.twist.angular.z)
        self.current_x = float(message.pose.pose.position.x)
        self.current_y = float(message.pose.pose.position.y)
        # Yaw is what turns a camera bearing into an odom-frame point, and what
        # keeps "abeam" meaningful while the rover is still cornering.
        q = message.pose.pose.orientation
        self.current_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.last_odom_time = self.get_clock().now()

    def intersection_callback(self, message: Bool) -> None:
        is_inter = bool(message.data)
        if self.was_in_intersection and not is_inter:
            self.get_logger().info("Intersection exit detected — delaying turn intent reset by 3.0s to complete the turn.")
            self.intersection_exit_time = self.get_clock().now()
            self.pending_turn_reset = True
        self.was_in_intersection = is_inter
        self.at_intersection = is_inter
        self.last_intersection_time = self.get_clock().now()

    def lidar_callback(self, message: LaserScan) -> None:
        self.latest_scan = message
        now = self.get_clock().now()
        self.last_scan_time = now
        self.mission_manager.front_distance = self.front_distance_filter.update(
            message, now.nanoseconds / 1e9,
            float(self.get_parameter('front_brake_start_m').value),
            float(self.get_parameter('front_full_stop_m').value))
        self.pub_front_distance_raw.publish(Float32(data=self.front_distance_filter.raw_distance))
        self.pub_front_distance.publish(Float32(data=self.mission_manager.front_distance))

        rep_fx, rep_fy, rep_magnitude = self.apf.compute_repulsion(
            message, at_intersection=self.at_intersection)

        self.apf_rep_fx         = rep_fx
        self.apf_rep_fy         = rep_fy
        self.apf_rep_magnitude  = rep_magnitude

        if rep_magnitude > 1e-4:
            self.apf_raw_correction = _apf_steer_correction(
                rep_fx, rep_fy, self.stanley.max_steer_angle)
        else:
            self.apf_raw_correction = 0.0

        self.pub_apf_rep_fx.publish(Float32(data=float(rep_fx)))
        self.pub_apf_rep_fy.publish(Float32(data=float(rep_fy)))
        self.pub_apf_repulsion.publish(Float32(data=float(rep_magnitude)))
        self.pub_apf_correction.publish(Float32(data=float(self.apf_raw_correction)))

    def qr_detection_callback(self, message: String) -> None:
        self.mission_manager.on_qr_detected(message.data.strip(), self.get_clock().now())

    def sign_board_callback(self, message: String) -> None:
        self.mission_manager.on_sign_board(message.data)

    def parking_cones_callback(self, message: String) -> None:
        self.parking.on_cones(message)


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
