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

from __future__ import annotations

import rclpy
from rclpy.node import Node
import math
import re
import numpy as np
from enum import Enum
from typing import Tuple, List, Optional, Dict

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
SPEED_MAX = 1.7
TURN_MIN  = -1.0
TURN_MAX  =  1.0

# Bezier sampling resolution
N_PATH_SAMPLES = 50

# The QR payload looks like "{LOC: PATIENT_1}".  The server speaks single
# letters, and the sign boards are labelled with the same letters, so the
# letter is the common currency between QR, signs and server.
LOC_RE = re.compile(r'([A-Z]+_HOSPITAL_\d+|FAKE_HOSPITAL_\d+|HOSPITAL_\d+|PATIENT_\d+)')
LETTER_TO_BUILDING = {'A': 'PATIENT_1', 'B': 'PATIENT_2', 'C': 'PATIENT_3',
                      'X': 'HOSPITAL_1', 'Y': 'HOSPITAL_2', 'Z': 'HOSPITAL_3'}
BUILDING_TO_LETTER = {v: k for k, v in LETTER_TO_BUILDING.items()}
PATIENT_LETTERS  = ('A', 'B', 'C')
HOSPITAL_LETTERS = ('X', 'Y', 'Z')
ARROW_TO_INTENT = {'L': 'left', 'R': 'right', 'U': 'straight'}


class MissionPhase(Enum):
    PATIENT  = 1       # hunting a patient building
    HOSPITAL = 2       # carrying a patient to the assigned hospital
    PARK     = 3       # all three delivered, heading for the parking bonus
    DONE     = 4


class MissionState(Enum):
    SEEKING            = 1   # driving, looking for the current target
    WAITING_ACK        = 2   # arrival sent, waiting for the server's ack=1
    WAITING_ASSIGNMENT = 3   # acked; MUST hold inside the zone until the next target
    INVALID_CREEP      = 4   # server said INVALID: nudge forward, then retry once
    COMPLETE           = 5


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


class MissionManager:
    """
    Mission sequencing and the server handshake.

    Route: spawn -> patient A (always) -> its assigned hospital -> next patient
    the server names -> ... -> after the third delivery, park.

    The zone stop supplies "we are stopped at building N".  This class decides
    whether that building is the one we actually want, and only then transmits.
    It owns nothing about HOW the rover stops - the lidar and shadow triggers are
    untouched; it only selects which of them is armed via zone_split_by_type.
    """

    def __init__(self, node: Node):
        self.node = node
        self.phase = MissionPhase.PATIENT
        self.state = MissionState.SEEKING
        # Hard rule: every run begins by hunting patient A, no matter what.
        self.target_letter = 'A'
        self.delivered = 0
        self.hold_position = False       # keeps the zone stop parked while we talk

        self.uid = 0                     # OUR counter; the server runs its own
        self.attempt = 0                 # which payload format we are trying
        self.sent_text = ''
        self.t_sent = None
        self.t_wait = None
        self.retries = 0
        self.invalid_retry_used = False
        self.t_creep = None

        self.last_qr_raw: Optional[str] = None   # most recent decoded payload, verbatim
        self.last_sign_map: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Target bookkeeping
    # ------------------------------------------------------------------

    def target_building(self) -> Optional[str]:
        return LETTER_TO_BUILDING.get(self.target_letter)

    def wants_building(self, name: Optional[str]) -> bool:
        """True only for the building we are currently hunting."""
        return name is not None and name == self.target_building()

    def payload_for(self, attempt: int, building: Optional[str]) -> str:
        """Two accepted forms, tried in order.

        The guide says to send "the exact text from the QR code", but its own
        handshake diagram shows msg="A".  We cannot satisfy both in one packet,
        so the raw QR goes first and the letter is the retry.
        """
        if attempt <= 0 and self.last_qr_raw:
            return self.last_qr_raw                         # e.g. "{LOC: PATIENT_1}"
        return BUILDING_TO_LETTER.get(building, building)   # e.g. "A"

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    def on_qr(self, payload: str) -> None:
        """Remember the raw payload so the first transmission can quote it."""
        self.last_qr_raw = payload

    def on_sign_board(self, text: str) -> None:
        """Publish the turn for the CURRENT target letter from a sign map.

        The board is read as 'A=L B=R ...' tokens; the entry for the letter we
        are hunting becomes the /turn_intent that edge_vectors consumes.
        """
        m = {}
        for tok in text.split():
            kv = tok.split('=')
            if len(kv) == 2:
                m[kv[0].upper()] = kv[1].upper()
        if not m:
            return
        self.last_sign_map = m
        code = m.get(self.target_letter)
        intent = ARROW_TO_INTENT.get(code) if code else None
        if not intent:
            self.node.get_logger().debug(
                f'[MISSION] board has no entry for {self.target_letter}: {text}')
            return
        self.node.publisher_turn_intent.publish(String(data=intent))
        self.node.last_turn_intent = intent   # steers stuck-recovery toward the branch
        self.node.get_logger().info(
            f'[MISSION] sign says {self.target_letter}={code} -> turn {intent}')

    def verify_here(self, building: Optional[str]) -> Tuple[bool, str]:
        """The internal check that must pass before we ever transmit.

        Three independent conditions: the zone stop identified a building, that
        building is the one we are hunting, and the raw QR we decoded agrees with
        it and is not a decoy.
        """
        if building is None or not self.wants_building(building):
            return False, f'stopped at {building}, want {self.target_building()}'
        raw = (self.last_qr_raw or '').upper()
        if 'FAKE' in raw:
            return False, 'decoy building - refusing to transmit'
        m = LOC_RE.search(raw)
        if not m or m.group(1) != building:
            return False, f'QR text {raw!r} does not confirm {building}'
        return True, 'verified'

    # ------------------------------------------------------------------
    # Zone arrival -> transmit
    # ------------------------------------------------------------------

    def on_zone_reached(self, building: str, now) -> None:
        """Called once the zone stop is holding at `building`."""
        if self.state != MissionState.SEEKING:
            return
        ok, why = self.verify_here(building)
        if not ok:
            self.node.get_logger().warn(f'[MISSION] not transmitting: {why}')
            return
        self.node.get_logger().info(
            f'[MISSION] verified at {building} ({self.target_letter}) - contacting server')
        self.hold_position = True
        self.attempt = 0
        self.retries = 0
        self.invalid_retry_used = False
        self._send_arrival(building, now)

    def _send_arrival(self, building: Optional[str], now) -> None:
        self.uid = (self.uid % 255) + 1
        self.sent_text = self.payload_for(self.attempt, building)
        srv = ServerCommunication()
        srv.src, srv.dest, srv.uid, srv.ack = 1, 2, self.uid, 0
        srv.msg = self.sent_text
        self.node.publisher_server.publish(srv)
        self.state = MissionState.WAITING_ACK
        self.t_sent = now
        self.node.get_logger().info(
            f'[SERVER->] uid={self.uid} msg={self.sent_text!r} (format {self.attempt})')

    def _send_ack(self, uid: int) -> None:
        srv = ServerCommunication()
        srv.src, srv.dest, srv.uid, srv.ack = 1, 2, uid, 1
        srv.msg = ''
        self.node.publisher_server.publish(srv)
        self.node.get_logger().info(f'[SERVER->] ack uid={uid}')

    # ------------------------------------------------------------------
    # Server messages
    # ------------------------------------------------------------------

    def on_server(self, message: ServerCommunication, now) -> None:
        if message.src == 1 or message.dest != 1:
            return                                   # our own echo, or not for us

        # -- quick ACK of our arrival -----------------------------------
        if message.ack == 1:
            if self.state == MissionState.WAITING_ACK and message.uid == self.uid:
                self.node.get_logger().info(f'[SERVER<-] ack uid={message.uid}')
                self.state = MissionState.WAITING_ASSIGNMENT
                self.t_wait = now
                self.hold_position = True            # stay inside the zone
            return

        # -- a payload: either the next target, or a verdict -------------
        text = (message.msg or '').strip().upper()
        if not text:
            return
        # The server's uid is its OWN counter - echo exactly what arrived.
        self._send_ack(message.uid)
        self.node.get_logger().info(f'[SERVER<-] uid={message.uid} msg={text!r}')

        if text == 'INVALID':
            self._on_invalid(now)
            return
        if text == 'OK':
            if self.phase == MissionPhase.PARK:
                self.node.get_logger().info('[MISSION] parking confirmed - run complete')
                self.state = MissionState.COMPLETE
                self.phase = MissionPhase.DONE
                self.hold_position = True
            return
        if text == 'PARK':
            self.node.get_logger().info('[MISSION] all deliveries done - heading to parking')
            self.phase = MissionPhase.PARK
            self.state = MissionState.SEEKING
            self.hold_position = False
            return

        if text in HOSPITAL_LETTERS:
            self.target_letter = text
            self.phase = MissionPhase.HOSPITAL
            self.state = MissionState.SEEKING
            self.hold_position = False
            self.node.get_logger().info(
                f'[MISSION] deliver to {text} ({LETTER_TO_BUILDING[text]})')
        elif text in PATIENT_LETTERS:
            self.delivered += 1
            self.target_letter = text
            self.phase = MissionPhase.PATIENT
            self.state = MissionState.SEEKING
            self.hold_position = False
            self.node.get_logger().info(
                f'[MISSION] delivery {self.delivered} done; next patient {text} '
                f'({LETTER_TO_BUILDING[text]})')
        else:
            self.node.get_logger().warn(f'[MISSION] unknown server payload {text!r}')

    def _on_invalid(self, now) -> None:
        """Server rejected us - wrong text, or we were outside the zone."""
        if self.invalid_retry_used:
            self.node.get_logger().warn(
                '[MISSION] INVALID again - abandoning this attempt, driving on')
            self.state = MissionState.SEEKING
            self.hold_position = False
            return
        self.invalid_retry_used = True
        self.node.get_logger().warn(
            '[MISSION] INVALID - creeping forward and retrying once')
        self.state = MissionState.INVALID_CREEP
        self.t_creep = now
        self.hold_position = False        # let the rover inch ahead

    # ------------------------------------------------------------------
    # Timeouts
    # ------------------------------------------------------------------

    def tick(self, now) -> None:
        p = lambda n: float(self.node.get_parameter(n).value)

        if self.state == MissionState.INVALID_CREEP:
            if (now - self.t_creep).nanoseconds / 1e9 >= p('mission_creep_sec'):
                self.attempt = 1          # retry with the other payload format
                self._send_arrival(self.target_building(), now)
            return

        if self.state == MissionState.WAITING_ACK:
            if (now - self.t_sent).nanoseconds / 1e9 > p('mission_ack_timeout_sec'):
                self.retries += 1
                if self.retries > int(p('mission_max_retries')):
                    self.node.get_logger().error(
                        '[MISSION] server never acked - resuming the route')
                    self.state = MissionState.SEEKING
                    self.hold_position = False
                    return
                # No answer to the raw QR text -> try the letter form.
                self.attempt = min(self.attempt + 1, 1)
                self._send_arrival(self.target_building(), now)
            return

        if self.state == MissionState.WAITING_ASSIGNMENT:
            if (now - self.t_wait).nanoseconds / 1e9 > p('mission_assignment_timeout_sec'):
                self.node.get_logger().warn(
                    '[MISSION] no assignment arrived - resuming to avoid stalling')
                self.state = MissionState.SEEKING
                self.hold_position = False


class LineFollower(Node):
    """
    Core controller node for the B3RB buggy.
    Uses Pure Pursuit with arc-length lookahead and confidence-gated speed control.
    """

    BUILDING_PREFIXES = ('PATIENT_', 'HOSPITAL_')

    def __init__(self):
        super().__init__('line_follower')

        # ---- ROS Parameters ----
        self.declare_parameter('wheelbase',        0.225)
        self.declare_parameter('max_steer_angle',  0.5)
        self.declare_parameter('max_steer_rate',   8.0)
        # stanley_k holds CTE authority constant at the higher speed: the CTE term
        # is atan2(k_e*cte, k_soft + v), so the denominator goes 1.0+1.0 -> 1.0+1.7
        # and k_e must rise from the 1.0 m/s baseline 0.15 by the same 2.7/2.0 ratio.
        self.declare_parameter('stanley_k',        0.20)  # Stanley CTE gain
        self.declare_parameter('stanley_k_soft',   1.0)   # Softening constant (m/s)
        # Feed-forward steers into curves before CTE builds; yaw damping resists
        # yaw rate the path doesn't call for.  Together they kill the left-right
        # ringing on turn exit that pure P-on-CTE produces.
        self.declare_parameter('stanley_k_ff',     0.50)  # Curvature feed-forward gain
        self.declare_parameter('stanley_kd_yaw',   0.15)  # Yaw-rate damping gain (0 = disabled)
        self.declare_parameter('min_speed',        0.7)
        self.declare_parameter('max_speed',        1.70)  # m/s — straights only; see SPEED_MAX note
        # Speed tiers: 1.7 on open straights, capped to 1.5 the moment a turn
        # window / junction is active (missed turns were entered too fast), and
        # 1.3 while approaching a building zone (see zone_creep_speed).
        self.declare_parameter('max_speed_turn',   1.50)  # m/s cap while at_intersection
        # Steering boost applied only while a turn window / junction is active:
        # scales the commanded turn so the wheels use more of their range at
        # junctions without raising the straight-line loop gain (which would
        # bring back the oscillation kd_yaw just removed).
        self.declare_parameter('turn_steer_boost', 1.30)
        self.declare_parameter('a_lat_max',        2.5)   # Cornering lateral-accel budget (m/s^2)
        self.declare_parameter('lookahead_min',    0.15)
        # lookahead = lookahead_min + lookahead_gain * speed.  Gain follows max_speed
        # so preview TIME stays at the original ~0.35 s rather than shrinking as the
        # top speed rises (0.26 at 1.7 m/s).  Capped in practice by the path end at
        # SAMPLE_D[-1].
        self.declare_parameter('lookahead_gain',   0.26)
        self.declare_parameter('ema_alpha',        1.00)  # Trajectory EMA (1.0 = passthrough; edge_vectors already applies EMA)
        self.declare_parameter('timeout_ms',       130)   # 0.221 m of blind travel at 1.7 m/s (150 ms would be 0.26 m)
        # Boundary protection: CTE (m) at which speed reduction starts / reaches zero
        self.declare_parameter('cte_brake_start',  0.12)  # ~10% of half-lane
        self.declare_parameter('cte_brake_full',   0.30)  # 50% of half-lane -> full stop
        # Remove the geometric (curvature-induced) component of the measured CTE.
        # The trajectory starts ~0.6 m ahead of the axle, so a perfectly centred
        # rover on a curve still reports kappa*x0^2/2 of offset — 0.18 m at kappa=1,
        # already past cte_brake_start, which would pin speed at min_speed on every
        # corner.  Set False to restore the raw measurement.
        self.declare_parameter('cte_curvature_compensation', True)

        # ---- Zone-stop Parameters ----
        # Stopping beside a building must survive a map that changes, so nothing
        # here uses a coordinate, and nothing uses the QR's apparent SIZE (a
        # smaller printed QR would silently scale any size-derived distance).
        # The QR supplies identity and side only.  Distance comes from the LIDAR,
        # judged against the road edge that edge_vectors measures live.
        self.declare_parameter('zone_stop_enable',    True)
        self.declare_parameter('zone_creep_speed',    1.30)  # m/s cap while approaching an identified building zone
        self.declare_parameter('zone_width_tol',      0.05)  # m tolerance on "lidar range == road width"
        # The sector must be wide enough to see the WHOLE building face at road
        # width, or the centring test below saturates on long buildings.  With
        # centring on, a wide sector no longer causes early stops — the midpoint
        # condition decides, not first contact.
        self.declare_parameter('zone_side_halfwidth', 40.0)  # deg either side of abeam to search
        self.declare_parameter('zone_min_rays',       5)     # rays that must agree — rejects thin-post spikes
        # Stop when the wall's angular midpoint reaches perpendicular, i.e. the
        # rover is abeam of the CENTRE of the visible face, whatever its length.
        # False restores the old behaviour of stopping at first contact with the
        # leading edge.  The offset trims the resting point: positive = stop
        # while the midpoint is still ahead (further back), negative = let it
        # drift behind perpendicular first (further forward).
        self.declare_parameter('zone_center_stop',       True)
        # At the 1.3 m/s approach speed the rover covers ~0.3 m between "wall
        # centred" and actually standing still, so trigger while the midpoint is
        # still ahead: atan(0.3 m / ~1.2 m road width) ~ 12 deg of lead.
        self.declare_parameter('zone_center_offset_deg', 12.0)
        self.declare_parameter('zone_backstop_sec',   2.5)   # s after the QR vanishes before the camera-only backstop stops us; scaled down with the faster zone approach so it doesn't fire half a building too late
        self.declare_parameter('zone_hold_sec',       3.0)   # s to sit still in the zone
        self.declare_parameter('zone_cooldown_sec',   25.0)  # s before the same building can re-trigger
        self.declare_parameter('zone_max_approach_sec', 12.0)  # give up if arrival never confirms
        # --- Hospital roof-shadow stop ---
        # A hospital's overhanging roof throws a shadow band across the road.
        # edge_vectors reports how far ahead it is on /shadow_distance.
        self.declare_parameter('zone_shadow_enable',  True)
        # /shadow_distance saturates at D_NEAR (0.45 m, the closest ground the
        # camera can see), so 0.50 fires only once the shade fills the bottom of
        # the view — i.e. the rover's nose is already inside the band.  Must
        # stay above 0.45 or the trigger can never fire.
        self.declare_parameter('zone_shadow_stop_m',  -1.0)
        # Patients stop on the lidar trigger, hospitals on the roof-shadow
        # trigger.  Set False to arm both and let whichever fires first win.
        self.declare_parameter('zone_split_by_type', True)
        # If the shadow never fires on a hospital approach, fall back to the
        # lidar trigger rather than driving past.
        self.declare_parameter('zone_hospital_lidar_fallback_sec', 7.0)

        # ---- Mission Parameters ----
        self.declare_parameter('mission_enable', True)
        self.declare_parameter('mission_ack_timeout_sec', 2.0)
        self.declare_parameter('mission_assignment_timeout_sec', 20.0)
        self.declare_parameter('mission_max_retries', 5)
        self.declare_parameter('mission_creep_sec', 1.5)  # forward nudge after an INVALID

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
        self.subscription_qr_geom = self.create_subscription(
            String, '/qr_geometry',
            self.qr_geometry_callback, QOS_PROFILE_DEFAULT)
        self.subscription_signs = self.create_subscription(
            String, '/sign_board_detection',
            self.sign_board_callback, QOS_PROFILE_DEFAULT)
        self.subscription_lane_edges = self.create_subscription(
            String, '/lane_edges',
            self.lane_edges_callback, QOS_PROFILE_DEFAULT)
        self.subscription_shadow = self.create_subscription(
            Float32, '/shadow_distance',
            self.shadow_callback, QOS_PROFILE_DEFAULT)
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
        self.publisher_zone = self.create_publisher(
            String, '/zone_status', QOS_PROFILE_DEFAULT)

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

        # ---- Zone-stop state ----
        self.zone_state    = 'IDLE'    # IDLE -> APPROACH -> HOLD -> IDLE
        self.zone_target   = None      # building name currently being approached
        self.zone_side     = None      # 'L' or 'R' — which side the QR was seen on
        self.zone_t0       = None      # when the approach started
        self.zone_hold_t0  = None
        self.zone_visited  = {}        # building -> time of last stop (cooldown)
        self.qr_last_time  = None      # last /qr_geometry for the current target
        self.qr_was_clipping = False   # symbol reached the top of frame before it vanished
        self.lane_left_m   = None      # road geometry from edge_vectors
        self.lane_right_m  = None
        self.lane_width_m  = None      # measured road width - the lidar stop reference
        self.shadow_distance = None    # m to a shadow band across the road, None if none

        # ---- Mission ----
        self.mission = MissionManager(self)

        # ---- Stuck-recovery state ----
        # Triggered when the rover stops unintentionally (speed <= 0) for more
        # than STUCK_TIMEOUT_SEC seconds: reverse, then turn-and-drive forward.
        self.STUCK_TIMEOUT_SEC  = 5.5   # seconds before recovery kicks in
        self.REVERSE_DURATION   = 1.0   # seconds to reverse
        self.TURN_DURATION      = 1.0   # seconds to turn-and-drive forward
        self._stuck_since       = None  # when the rover first stopped
        self._recovery_phase    = 0     # 0=normal, 1=reversing, 2=turning-forward
        self._recovery_start    = None
        # +1 = left, -1 = right (Joy axes[3] positive is left steer).  Follows
        # the last sign-board turn intent when one is known, else alternates.
        self._recovery_turn_dir = 1.0
        self.last_turn_intent   = None  # 'left' / 'right' / 'straight' from the sign board

        # 50 Hz drive timer — at 1.5 m/s a 20 Hz loop only updates steering every
        # 7.5 cm of travel; 50 Hz brings that down to ~3 cm.
        self.control_timer = self.create_timer(0.02, self.publish_drive_commands)
        self.get_logger().info(
            f"LineFollower ready – wheelbase={self.get_parameter('wheelbase').value:.4f} m")

    # ------------------------------------------------------------------
    # Road geometry from edge_vectors
    # ------------------------------------------------------------------

    def shadow_callback(self, message):
        """Distance (m) to a shadow band across the road; -1 means none seen."""
        d = float(message.data)
        self.shadow_distance = d if d >= 0.0 else None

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
        """Arm an approach when a building QR is seen.  Identity only — no range.

        Payload is 'text|bearing_deg|top_px|clipping' from the QR detector.  The
        bearing says which side of the road the building is on; `clipping` says the
        symbol has climbed to the top of frame, i.e. we are as close as the camera
        can read.  Neither is a distance, and neither depends on how big the QR is
        printed — the distance judgement is the lidar's job.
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
            if self.get_parameter('mission_enable').value and \
                    not self.mission.wants_building(name):
                return
            self.zone_state = 'APPROACH'
            self.zone_target = name
            self.zone_side = 'R' if bearing >= 0.0 else 'L'
            self.zone_t0 = now
            self.qr_was_clipping = False
            self.get_logger().info(
                f'[ZONE] {name} sighted on the {self.zone_side} — slowing to creep')

        if self.zone_state == 'APPROACH' and name == self.zone_target:
            self.qr_last_time = now
            if clipping:
                self.qr_was_clipping = True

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
                hits.append(r)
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

    def _update_zone_stop(self, now):
        """Drive the zone state machine.  Returns True while it owns the throttle."""
        if not self.get_parameter('zone_stop_enable').value:
            return False

        if self.zone_state == 'HOLD':
            # The mission holds us in place while it talks to the server; the
            # rules penalise leaving a zone before the assignment arrives.
            if self.get_parameter('mission_enable').value and self.mission.hold_position:
                return True
            if (now - self.zone_hold_t0).nanoseconds / 1e9 >= \
                    float(self.get_parameter('zone_hold_sec').value):
                self.get_logger().info(f'[ZONE] leaving {self.zone_target}')
                self.zone_visited[self.zone_target] = now
                self.zone_state = 'IDLE'
                self.zone_target = None
                self.zone_side = None
                self.qr_was_clipping = False
                return False
            return True

        if self.zone_state != 'APPROACH':
            return False

        # Give up if arrival never confirms, so a glimpsed QR cannot strand us.
        if (now - self.zone_t0).nanoseconds / 1e9 > \
                float(self.get_parameter('zone_max_approach_sec').value):
            self.get_logger().warn(f'[ZONE] {self.zone_target} approach timed out')
            self.zone_visited[self.zone_target] = now
            self.zone_state = 'IDLE'
            self.zone_target = None
            return False

        # Arrival test 1 — PRIMARY.  The QR only says which building and which
        # side; the LIDAR measures the distance.  We stop when the perpendicular
        # range on that side has closed to the width of the road, as measured
        # live by edge_vectors.  Both quantities are measured every frame, so
        # nothing here depends on the map, on a coordinate, or on how big the QR
        # is printed.
        lateral = self._side_obstacle_distance(self.zone_side)
        width = self.lane_width_m
        reason = None

        is_hospital = bool(self.zone_target and self.zone_target.startswith('HOSPITAL'))
        # --- CAMERA (SHADOW) STOP DISABLED — LIDAR-ONLY TEST -----------------
        # Hospitals normally stop shadow-first, with the lidar armed only as a
        # 7 s fallback.  For this test the lidar is armed immediately on every
        # building and the shadow trigger below is commented out.  Restore the
        # commented lines to bring the camera stop back.
        use_lidar  = True
        use_shadow = False
        # split = bool(self.get_parameter('zone_split_by_type').value)
        # use_lidar  = (not split) or (not is_hospital)
        # use_shadow = (not split) or is_hospital
        # # Hospital approaches are shadow-first.  If the roof shade never appears,
        # # arm the lidar rather than sail past the building.
        # if is_hospital and not use_lidar:
        #     elapsed = (now - self.zone_t0).nanoseconds / 1e9
        #     if elapsed > float(self.get_parameter('zone_hospital_lidar_fallback_sec').value):
        #         use_lidar = True

        self._zone_dbg = getattr(self, '_zone_dbg', 0) + 1
        if self._zone_dbg % 10 == 0:      # so the approach can be traced
            self.get_logger().info(
                f'[ZONE:{self.zone_target}/{self.zone_side}] '
                f'lidar_abeam={"none" if lateral is None else f"{lateral:.2f}"} '
                f'road_width={"none" if width is None else f"{width:.2f}"} '
                f'rays={self._side_ray_count(self.zone_side)} '
                f'centre_off={self._fmt_centre_off(lateral, width)} '
                f'shadow={"none" if self.shadow_distance is None else f"{self.shadow_distance:.2f}"}')

        if use_lidar and lateral is not None and width is not None:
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

        # Hospital roof shadow — the brute-force trigger.  The roof overhang
        # throws a band of shade across the road right at the building, so a
        # band appearing within zone_shadow_stop_m is a hard stop.
        # COMMENTED OUT for the lidar-only test (see use_shadow above).
        # if (reason is None and use_shadow
        #         and bool(self.get_parameter('zone_shadow_enable').value)
        #         and is_hospital
        #         and self.shadow_distance is not None
        #         and self.shadow_distance <= float(
        #             self.get_parameter('zone_shadow_stop_m').value)):
        #     reason = f'SHADOW: hospital roof shade {self.shadow_distance:.2f} m ahead'

        # Arrival test 2 — BACKSTOP ONLY, and deliberately late.
        # When the QR is still readable the building is still AHEAD of us, so the
        # abeam sector is empty ground and test 1 cannot fire yet.  Losing the
        # QR must NOT stop us - it means "keep creeping, the building is about to
        # come alongside".  Only if the lidar has still said nothing after
        # zone_backstop_sec do we stop on the camera cue alone, which covers
        # buildings that give no lateral return at all.
        if reason is None and self.qr_was_clipping and self.qr_last_time is not None:
            gone = (now - self.qr_last_time).nanoseconds / 1e9
            if gone > float(self.get_parameter('zone_backstop_sec').value):
                reason = (f'BACKSTOP: no trigger fired; QR vanished '
                          f'{gone:.1f} s ago')

        if reason:
            self.zone_state = 'HOLD'
            self.zone_hold_t0 = now
            self.get_logger().info(f'[ZONE] STOP at {self.zone_target} — {reason}')
            self.publisher_zone.publish(String(
                data=f'{self.zone_target}|stopped|{reason}'))
            # Hand over to the mission: it verifies this is the right building
            # before anything is transmitted.
            if self.get_parameter('mission_enable').value:
                self.mission.on_zone_reached(self.zone_target, now)
        return True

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
                        # Turn toward the last sign-board intent — if the rover
                        # stalled at a junction, recovering into the commanded
                        # branch is the move that unsticks AND keeps the route.
                        # No known intent (or 'straight'): alternate as before.
                        if self.last_turn_intent == 'left':
                            self._recovery_turn_dir = 1.0
                        elif self.last_turn_intent == 'right':
                            self._recovery_turn_dir = -1.0
                        else:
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
                    f"{'left' if self._recovery_turn_dir > 0 else 'right'} and moving forward.")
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

        # Mission timeouts (server ack / assignment / INVALID creep).
        if self.get_parameter('mission_enable').value:
            self.mission.tick(now)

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

        # The mission can also hold us outside a zone HOLD (e.g. run complete).
        if self.get_parameter('mission_enable').value and self.mission.hold_position:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Run stuck-recovery — if active it overrides target_speed/target_turn.
        # Never while the zone stop is holding on purpose, or it would drive off.
        if not zone_active and not self.mission.hold_position:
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

        # Do not update speed/turn while the mission manager owns the motion.
        if self.mission.hold_position:
            # Still update the trajectory so lookahead is fresh when we resume.
            curve = message.curves[0]
            if len(curve.x) >= 3 and len(curve.y) >= 3:
                self.traj_follower.update_trajectory(
                    (curve.x[0], curve.y[0]),
                    (curve.x[1], curve.y[1]),
                    (curve.x[2], curve.y[2]))
            self.last_traj_time = self.get_clock().now()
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
        # Also sample a preview point 0.20 m further ahead to catch curvature
        # that is approaching but hasn't reached the nominal lookahead yet.
        # Using max(kappa_rough, kappa_preview) triggers speed reduction early —
        # at 1.7 m/s each camera frame covers more ground, so the preview must
        # reach further for braking to still start before the rover is in the turn.
        rough_lookahead = lookahead_min + lookahead_gain * self.target_speed
        _, _, kappa_rough,   _ = self.traj_follower.get_lookahead(rough_lookahead)
        _, _, kappa_preview, _ = self.traj_follower.get_lookahead(rough_lookahead + 0.20)
        kappa_for_speed = kappa_rough if abs(kappa_rough) >= abs(kappa_preview) else kappa_preview

        # 4. Curvature-based + confidence-gated + CTE-boundary-protected speed
        # CTE brake is bypassed at intersections (large CTE expected while turning in)
        self.target_speed = self.speed_controller.compute_speed(
            kappa_for_speed, self.lane_confidence, cte=cte,
            at_intersection=self.at_intersection)

        # Speed tier 2: a turn window / junction is active — full straight-line
        # speed enters the branch too fast to make the turn, so cap it here.
        # min_speed still applies underneath (the cap is above it).
        if self.at_intersection:
            self.target_speed = min(
                self.target_speed,
                float(self.get_parameter('max_speed_turn').value))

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

        # Sharper steering inside a turn window only — straights keep the
        # damped nominal gain.
        if self.at_intersection:
            boost = float(self.get_parameter('turn_steer_boost').value)
            self.target_turn = max(TURN_MIN, min(TURN_MAX, self.target_turn * boost))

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
        if self.get_parameter('mission_enable').value:
            self.mission.on_server(message, self.get_clock().now())

    def send_server_update(self, text_msg: str):
        srv = ServerCommunication()
        srv.src  = 1
        srv.dest = 2
        srv.uid  = 100
        srv.ack  = 0
        srv.msg  = text_msg
        self.publisher_server.publish(srv)

    def qr_detection_callback(self, message):
        self.mission.on_qr(message.data.strip())

    def sign_board_callback(self, message):
        # A sign map like 'A=L B=R' — the mission picks the entry for the
        # current target letter and publishes /turn_intent for edge_vectors.
        # Plain 'left'/'right'/'straight' text keeps the old direct wiring.
        if '=' in message.data:
            self.mission.on_sign_board(message.data)
            return
        sign_text = message.data.lower()
        for word in ('left', 'right', 'straight'):
            if word in sign_text:
                self.publisher_turn_intent.publish(String(data=word))
                self.last_turn_intent = word
                break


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
