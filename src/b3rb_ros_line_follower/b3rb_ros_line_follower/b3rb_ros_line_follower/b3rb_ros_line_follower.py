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

# Annotations stay unevaluated so the module can be imported against the minimal
# ROS stubs the unit tests install (rclpy.time is not among them).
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
SPEED_MIN = 0.0
SPEED_MAX = 1.0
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


class StanleyController:
    """
    Stanley path tracking controller.
    """

    def __init__(self, max_steer_angle: float, k_e: float = 0.5,
                 max_steer_rate: float = 0.8, k_soft: float = 1.0,
                 k_ff: float = 0.0, kd_yaw: float = 0.0,
                 wheelbase: float = 0.225):
        self.max_steer_angle = max_steer_angle
        self.k_e             = k_e
        self.max_steer_rate  = max_steer_rate
        self.k_soft          = k_soft
        self.k_ff            = k_ff
        self.kd_yaw          = kd_yaw
        self.wheelbase       = wheelbase
        self.prev_turn       = 0.0

    def compute_steering(self, heading: float, cte: float, speed: float, dt: float,
                         kappa: float = 0.0, omega_meas: float = 0.0,
                         steer_rate_mult: float = 1.0) -> float:
        v = self.k_soft + speed

        steer = heading + math.atan2(self.k_e * cte, v)

        if abs(self.k_ff) > 1e-6:
            steer += self.k_ff * math.atan(kappa * self.wheelbase)

        if abs(self.kd_yaw) > 1e-6:
            omega_traj = kappa * speed
            steer -= self.kd_yaw * (omega_meas - omega_traj)

        raw_turn = max(TURN_MIN, min(TURN_MAX, steer / self.max_steer_angle))

        # steer_rate_mult > 1 lets target_turn catch up faster than the normal smoothing
        # rate allows -- used while a ramped turn_bias is actively pulling the trajectory,
        # so the commanded steer isn't lagging behind a bias that's still growing frame to frame.
        max_delta = self.max_steer_rate * steer_rate_mult * dt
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
                 conf_full_thresh: float = 0.90,
                 conf_zero_thresh: float = 0.25,
                 conf_floor_frac:  float = 0.40):
        self.min_speed       = min_speed
        self.max_speed       = max_speed
        self.cte_brake_start = cte_brake_start
        self.cte_brake_full  = cte_brake_full
        # Confidence gating thresholds: full speed at/above conf_full_thresh,
        # zero speed at/below conf_zero_thresh, floored at conf_floor_frac in between.
        self.conf_full_thresh = conf_full_thresh
        self.conf_zero_thresh = conf_zero_thresh
        self.conf_floor_frac  = conf_floor_frac

        if curve_speed_k is None or curve_speed_v is None:
            self.curve_speed_map = [
                (0.00, 1.00), (0.30, 0.50), (1.00, 0.325), (2.00, 0.225), (4.00, 0.10)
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
        full, zero, floor = self.conf_full_thresh, self.conf_zero_thresh, self.conf_floor_frac
        if confidence >= full:
            return 1.00
        if confidence < zero:
            return 0.00
        return (confidence - zero) / (full - zero) * (1.00 - floor) + floor

    def _cte_fraction(self, cte: float) -> float:
        c = abs(cte)
        if c <= self.cte_brake_start:
            return 1.0
        if c >= self.cte_brake_full:
            return 0.0
        return 1.0 - (c - self.cte_brake_start) / (self.cte_brake_full - self.cte_brake_start)

    def compute_speed(self, curvature: float, confidence: float = 1.0,
                      cte: float = 0.0, at_intersection: bool = False,
                      turn_bias: float = 0.0) -> float:
        spd_frac  = self._curvature_fraction(curvature)
        conf_frac = self._confidence_fraction(confidence)
        cte_frac  = self._cte_fraction(cte)

        if conf_frac <= 0.0:
            return 0.0

        # turn_bias grows before the intersection flag confirms (it starts on the first open
        # rows, the flag needs several confirmed frames) -- bypass the cte brake on that signal
        # too, or the rover gets braked for the exact off-centre position it was just told to take.
        effective_cte_frac = 1.0 if (at_intersection or turn_bias > 0.02) else cte_frac
        speed = self.max_speed * spd_frac * conf_frac * effective_cte_frac
        return float(max(self.min_speed, min(self.max_speed, speed)))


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

        A board reading is the ONLY thing that ever writes the turn intent.  It is
        deliberately NOT cleared when a turn finishes, nor at the end of a leg:
        until another board says otherwise the rover keeps assuming the same
        branch, which is what a leg with more than one junction needs.  The
        detector publishes once per board approach, so every message arriving here
        is a fresh board and is allowed to overwrite the previous one.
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
        # Latch left/right for execution when the board leaves view.
        # 'straight' clears the latch on purpose - no bias, just keep driving.
        self.node.turn_pending = intent if intent in ('left', 'right') else None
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

    def on_zone_reached(self, building: str, now: rclpy.time.Time) -> None:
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

    def _send_arrival(self, building: Optional[str], now: rclpy.time.Time) -> None:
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

    def on_server(self, message: ServerCommunication, now: rclpy.time.Time) -> None:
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

        # A new target letter means the branch that the last board named may no
        # longer apply - but per the turn contract nothing is cleared here.  The
        # next board read re-resolves the intent for the new letter.

    def _on_invalid(self, now: rclpy.time.Time) -> None:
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

    def tick(self, now: rclpy.time.Time) -> None:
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

    Three concerns, deliberately kept apart:
      * lane following  - Stanley on the Bezier from edge_vectors
      * junction turns  - the board says WHICH way, the board leaving view says WHEN
      * zone stops      - the QR says WHICH building and WHICH side, the lidar
                          (against the live road width) says WHEN to stop
    """

    BUILDING_PREFIXES = ('PATIENT_', 'HOSPITAL_')

    def __init__(self):
        super().__init__('line_follower')

        # ---- ROS Parameters ----
        self.declare_parameter('wheelbase',        0.225)
        self.declare_parameter('max_steer_angle',  0.5)
        self.declare_parameter('max_steer_rate',   7.0)   # pulled back from 9.0 — was causing straight-line oscillation
        self.declare_parameter('turn_bias_steer_rate_boost', 2.0)  # extra steer-rate headroom at full turn_bias (1.0 = no boost)
        self.declare_parameter('stanley_k',        0.15)
        self.declare_parameter('stanley_k_soft',   1.0)
        self.declare_parameter('stanley_k_ff',     0.0)
        self.declare_parameter('stanley_kd_yaw',   0.0)
        self.declare_parameter('min_speed',        0.40)   # was 0.35 — raised floor (tight curves/low-conf frames run faster)
        self.declare_parameter('max_speed',        1.00)   # already the hard ceiling (maps 1:1 to joy axis) — cannot raise further
        self.declare_parameter('lookahead_min',    0.15)
        self.declare_parameter('lookahead_gain',   0.25)   # was 0.20 — look further ahead at speed, smoother anticipation
        self.declare_parameter('ema_alpha',        0.65)  # smooths c0/c1/c2 used for lookahead+curvature
        self.declare_parameter('cte_heading_alpha', 0.30)  # new-frame weight for direct cte/heading low-pass (1.0 = unfiltered)
        self.declare_parameter('timeout_ms',       200)
        self.declare_parameter('cte_brake_start',  0.15)   # was 0.12 — tolerate a bit more centerline wobble before braking
        self.declare_parameter('cte_brake_full',   0.32)   # was 0.30

        # Curvature -> speed-fraction lookup. Anything below min_speed gets floored anyway,
        # so only the first couple of breakpoints (k <= ~1.0) actually change behavior.
        self.declare_parameter('curve_speed_k_breakpoints', [0.0, 0.3, 1.0, 2.0, 4.0])
        self.declare_parameter('curve_speed_v_fractions', [1.0, 0.75, 0.55, 0.40, 0.20])  # was [1.0, 0.6, 0.4, 0.3, 0.15]

        # Lane-confidence gating (previously hardcoded in SpeedController._confidence_fraction).
        # Real lane-detector confidence rarely sits at 1.0 even when tracking is fine, so the old
        # 0.90 full-speed threshold was quietly capping speed on clean straightaways. Widened here.
        self.declare_parameter('conf_full_thresh', 0.75)   # was hardcoded 0.90
        self.declare_parameter('conf_zero_thresh', 0.20)   # was hardcoded 0.25
        self.declare_parameter('conf_floor_frac',  0.50)   # was hardcoded 0.40

        # ---- Zone-stop Parameters ----
        # Stopping beside a building must survive a map that changes, so nothing
        # here uses a coordinate, and nothing uses the QR's apparent SIZE (a
        # smaller printed QR would silently scale any size-derived distance).
        # The QR supplies identity and side only.  Distance comes from the LIDAR,
        # judged against the road edge that edge_vectors measures live.
        self.declare_parameter('zone_stop_enable',    True)
        self.declare_parameter('zone_creep_speed',    0.55)  # m/s once a building is identified
        self.declare_parameter('zone_width_tol',      0.05)  # m tolerance on "lidar range == road width"
        self.declare_parameter('zone_side_halfwidth', 15.0)  # deg either side of abeam to search
        self.declare_parameter('zone_min_rays',       5)     # rays that must agree — rejects thin-post spikes
        self.declare_parameter('zone_backstop_sec',   5.0)   # s after the QR vanishes before the camera-only backstop stops us
        self.declare_parameter('zone_hold_sec',       3.0)   # s to sit still in the zone
        self.declare_parameter('zone_cooldown_sec',   25.0)  # s before the same building can re-trigger
        self.declare_parameter('zone_max_approach_sec', 12.0)  # give up if arrival never confirms
        # --- Hospital roof-shadow stop ---
        # A hospital's overhanging roof throws a shadow band across the road.
        # edge_vectors reports how far ahead it is on /shadow_distance.
        self.declare_parameter('zone_shadow_enable',  True)
        self.declare_parameter('zone_shadow_stop_m',  1.50)  # stop while the band is still this far ahead; larger = stops earlier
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

        # ---- Junction turns ----
        # A junction only exists where a sign board is: the board is what makes
        # the branch a decision at all, so no board means no turn, on any track.
        # The board says WHICH way; the moment it drops out of the camera's view
        # says WHEN, because that is when we have drawn level with it.
        self.declare_parameter('turn_enable', True)
        self.declare_parameter('turn_hold_sec', 2.5)   # how long to hold the branch bias

        # ---- APF Parameters ----
        self.declare_parameter('apf_k_rep',           0.50)
        self.declare_parameter('apf_d_max',           1.20)
        self.declare_parameter('apf_d_max_intersect', 0.40)
        self.declare_parameter('apf_angle_min_deg',  -120.0)
        self.declare_parameter('apf_angle_max_deg',   120.0)
        self.declare_parameter('apf_steer_weight',    0.0)
        self.declare_parameter('apf_speed_penalty',   0.10)
        self.declare_parameter('apf_rep_threshold',   0.50)
        self.declare_parameter('apf_min_dist',        0.05)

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
        self.subscription_sign_visible = self.create_subscription(
            Bool, '/sign_board_visible',
            self.sign_visible_callback, QOS_PROFILE_DEFAULT)
        self.subscription_intersection = self.create_subscription(
            Bool, '/intersection_detected',
            self.intersection_callback, QOS_PROFILE_DEFAULT)
        self.subscription_turn_bias = self.create_subscription(
            Float32, '/debug/turn_bias',
            self.turn_bias_callback, QOS_PROFILE_DEFAULT)
        self.subscription_lane_edges = self.create_subscription(
            String, '/lane_edges',
            self.lane_edges_callback, QOS_PROFILE_DEFAULT)
        self.subscription_shadow = self.create_subscription(
            Float32, '/shadow_distance',
            self.shadow_callback, QOS_PROFILE_DEFAULT)

        # ---- Publishers ----
        self.publisher_joy    = self.create_publisher(
            Joy, '/cerebri/in/joy', QOS_PROFILE_DEFAULT)
        self.publisher_server = self.create_publisher(
            ServerCommunication, '/ServerCommunication', QOS_PROFILE_DEFAULT)
        self.publisher_turn_intent = self.create_publisher(
            String, '/turn_intent', QOS_PROFILE_DEFAULT)
        self.publisher_turn_active = self.create_publisher(
            Bool, '/turn_active', QOS_PROFILE_DEFAULT)
        self.publisher_zone = self.create_publisher(
            String, '/zone_status', QOS_PROFILE_DEFAULT)

        # Debug publishers
        self.pub_lookahead  = self.create_publisher(PointStamped, '/debug/lookahead_point',  QOS_PROFILE_DEFAULT)
        self.pub_curvature  = self.create_publisher(Float32, '/debug/curvature', QOS_PROFILE_DEFAULT)
        self.pub_speed      = self.create_publisher(Float32, '/debug/speed', QOS_PROFILE_DEFAULT)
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

        # Low-pass filter state for the immediate Stanley cte/heading signal.
        # (Separate from traj_follower's EMA, which only smooths the lookahead/curvature
        # path -- the direct steering correction below was still using raw per-frame values.)
        self.filt_cte         = 0.0
        self.filt_heading_sin = 0.0
        self.filt_heading_cos = 1.0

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
            curve_speed_k   =self.get_parameter('curve_speed_k_breakpoints').value,
            curve_speed_v   =self.get_parameter('curve_speed_v_fractions').value,
            conf_full_thresh=self.get_parameter('conf_full_thresh').value,
            conf_zero_thresh=self.get_parameter('conf_zero_thresh').value,
            conf_floor_frac =self.get_parameter('conf_floor_frac').value)

        self.apf = APFController(
            k_rep           =self.get_parameter('apf_k_rep').value,
            d_max           =self.get_parameter('apf_d_max').value,
            d_max_intersect =self.get_parameter('apf_d_max_intersect').value,
            angle_min_deg   =self.get_parameter('apf_angle_min_deg').value,
            angle_max_deg   =self.get_parameter('apf_angle_max_deg').value,
            min_dist        =self.get_parameter('apf_min_dist').value)

        # ---- State ----
        self.target_speed    = 0.0
        self.target_turn     = 0.0
        self.lane_confidence = 1.0
        self.omega_meas      = 0.0
        self.at_intersection = False
        self.turn_bias       = 0.0

        now = self.get_clock().now()
        self.last_traj_time  = now
        self.last_scan_time  = now
        self.last_conf_time  = now
        self.last_odom_time  = now
        self.last_intersection_time = now
        self.last_turn_bias_time = now

        self.latest_scan        = None
        self.apf_rep_fx         = 0.0
        self.apf_rep_fy         = 0.0
        self.apf_rep_magnitude  = 0.0
        self.apf_raw_correction = 0.0
        self._drive_log_counter = 0

        self.current_x          = 0.0
        self.current_y          = 0.0
        self.front_distance     = float('inf')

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

        # ---- Junction turn state ----
        # turn_pending is written ONLY by a sign-board read (MissionManager.on_sign_board)
        # and is never cleared by the turn completing.  Until the next board is read the
        # rover keeps assuming the same branch for the whole leg.
        self.turn_pending  = None      # 'left'/'right' latched from the last board
        self.board_visible = False     # per-frame flag from /sign_board_visible
        self.turn_until    = None      # execute the branch bias until this time
        self._turn_published = False

        # ---- Mission ----
        self.mission = MissionManager(self)

        # ---- Stuck-recovery state ----
        # Triggered when the rover stops unintentionally (speed <= 0) for more
        # than STUCK_TIMEOUT_SEC seconds: reverse, then turn-and-drive forward.
        self.STUCK_TIMEOUT_SEC  = 5.0
        self.REVERSE_DURATION   = 1.0
        self.TURN_DURATION      = 1.0
        self._stuck_since       = None
        self._recovery_phase    = 0     # 0=normal, 1=reversing, 2=turning-forward
        self._recovery_start    = None
        self._recovery_turn_dir = 1.0   # +1 = right, -1 = left (alternates each recovery)

        # 20 Hz drive timer
        self.control_timer = self.create_timer(0.05, self.publish_drive_commands)
        self.get_logger().info(
            f"LineFollower ready – wheelbase={self.get_parameter('wheelbase').value:.4f} m")

    # ------------------------------------------------------------------
    # Watchdogs
    # ------------------------------------------------------------------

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

        if (now - self.last_turn_bias_time).nanoseconds / 1e9 > timeout_sec:
            self.turn_bias = 0.0

    # ------------------------------------------------------------------
    # Junction turns
    # ------------------------------------------------------------------

    def sign_visible_callback(self, message: Bool) -> None:
        """The board dropping out of view is the moment we reach the junction.

        Nothing clever: the detector reports per frame whether a board is in
        shot, and the true->false edge is the trigger.  Only a latched left or
        right acts on it; 'straight' deliberately does nothing and lets the lane
        follower carry on, with stuck-recovery as the safety net.
        """
        vis = bool(message.data)
        if self.board_visible and not vis and self.turn_pending \
                and self.get_parameter('turn_enable').value:
            hold = float(self.get_parameter('turn_hold_sec').value)
            # Attribute access, not a top-level import: the unit tests stub rclpy
            # as a bare module, and rclpy.node has already pulled in rclpy.duration.
            self.turn_until = self.get_clock().now() + rclpy.duration.Duration(seconds=hold)
            self.get_logger().info(
                f'[TURN] board left view -> executing {self.turn_pending} for {hold:.1f}s')
        self.board_visible = vis

    def _update_turn(self, now: rclpy.time.Time) -> None:
        """Hold the branch bias for turn_hold_sec, then close the execution window.

        Only the WINDOW closes.  The intent itself (/turn_intent and turn_pending)
        is left exactly as the last sign board set it, so a leg with a second
        junction and no new board still turns the same way.

        FIXME: holding left/right latched after the turn has completed is causing
        oscillations in the path -- the bias keeps re-engaging on open rows well
        past the junction and the rover weaves instead of settling on the lane
        centre.  Needs a fix: the intent must stay put per the mission contract,
        but something has to stop it from re-arming the bias once we are through.
        """
        active = self.turn_until is not None and now < self.turn_until
        if not active and self.turn_until is not None:
            self.turn_until = None
            self.get_logger().info(
                f'[TURN] window closed; intent stays {self.turn_pending!r} '
                'until the next board is read')
        if active != self._turn_published:
            self.publisher_turn_active.publish(Bool(data=active))
            self._turn_published = active

    # ------------------------------------------------------------------
    # Road geometry from edge_vectors
    # ------------------------------------------------------------------

    def shadow_callback(self, message: Float32) -> None:
        """Distance (m) to a shadow band across the road; -1 means none seen."""
        d = float(message.data)
        self.shadow_distance = d if d >= 0.0 else None

    def lane_edges_callback(self, message: String) -> None:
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

    def qr_geometry_callback(self, message: String) -> None:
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

    def _side_obstacle_distance(self, side: Optional[str]) -> Optional[float]:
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

    def _side_ray_count(self, side: Optional[str]) -> int:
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

    def _update_zone_stop(self, now: rclpy.time.Time) -> bool:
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
        split = bool(self.get_parameter('zone_split_by_type').value)
        use_lidar  = (not split) or (not is_hospital)
        use_shadow = (not split) or is_hospital
        # Hospital approaches are shadow-first.  If the roof shade never appears,
        # arm the lidar rather than sail past the building.
        if is_hospital and not use_lidar:
            elapsed = (now - self.zone_t0).nanoseconds / 1e9
            if elapsed > float(self.get_parameter('zone_hospital_lidar_fallback_sec').value):
                use_lidar = True

        self._zone_dbg = getattr(self, '_zone_dbg', 0) + 1
        if self._zone_dbg % 10 == 0:      # so the approach can be traced
            self.get_logger().info(
                f'[ZONE:{self.zone_target}/{self.zone_side}] '
                f'lidar_abeam={"none" if lateral is None else f"{lateral:.2f}"} '
                f'road_width={"none" if width is None else f"{width:.2f}"} '
                f'rays={self._side_ray_count(self.zone_side)} '
                f'shadow={"none" if self.shadow_distance is None else f"{self.shadow_distance:.2f}"}')

        if use_lidar and lateral is not None and width is not None:
            if lateral <= width + float(self.get_parameter('zone_width_tol').value):
                reason = (f'LIDAR: {lateral:.2f} m abeam reached road width '
                          f'{width:.2f} m')

        # Hospital roof shadow — the brute-force trigger.  The roof overhang
        # throws a band of shade across the road right at the building, so a
        # band appearing within zone_shadow_stop_m is a hard stop.
        if (reason is None and use_shadow
                and bool(self.get_parameter('zone_shadow_enable').value)
                and is_hospital
                and self.shadow_distance is not None
                and self.shadow_distance <= float(
                    self.get_parameter('zone_shadow_stop_m').value)):
            reason = f'SHADOW: hospital roof shade {self.shadow_distance:.2f} m ahead'

        # Arrival test 2 — BACKSTOP ONLY, and deliberately late.
        # When the QR is still readable the building is still AHEAD of us, so the
        # abeam sector is empty ground and test 1 cannot fire yet.  Measured: the
        # abeam minimum arrives 1.4-4.1 s AFTER the last decode.  So losing the
        # QR must NOT stop us - it means "keep creeping, the building is about to
        # come alongside".  Only if the lidar has still said nothing after
        # zone_backstop_sec do we stop on the camera cue alone, which covers
        # buildings that give no lateral return at all (PATIENT_3 gave none).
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
    # Stuck recovery
    # ------------------------------------------------------------------

    def _run_stuck_recovery(self, now: rclpy.time.Time) -> bool:
        """
        Stuck-recovery state machine.

        Phases:
          0 – normal operation (not stuck).
          1 – reversing for REVERSE_DURATION seconds.
          2 – turning + driving forward for TURN_DURATION seconds.

        Returns True if a recovery override is active (caller should skip
        normal speed/turn computation and publish the recovery commands instead).
        """
        if self._recovery_phase == 0:
            if self.target_speed <= 0.0:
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
                        self._recovery_turn_dir *= -1.0
            else:
                self._stuck_since = None
            return False

        if self._recovery_phase == 1:
            elapsed = (now - self._recovery_start).nanoseconds / 1e9
            if elapsed < self.REVERSE_DURATION:
                self.target_speed = -0.3
                self.target_turn  =  0.0
                return True
            self.get_logger().info(
                f"[RECOVERY] Reverse done — turning "
                f"{'right' if self._recovery_turn_dir > 0 else 'left'} and moving forward.")
            self._recovery_phase = 2
            self._recovery_start = now

        if self._recovery_phase == 2:
            elapsed = (now - self._recovery_start).nanoseconds / 1e9
            if elapsed < self.TURN_DURATION:
                self.target_speed =  0.4
                self.target_turn  =  self._recovery_turn_dir
                return True
            self.get_logger().info("[RECOVERY] Recovery complete — resuming normal driving.")
            self._recovery_phase = 0
            self._recovery_start = None
            # Reset Stanley's prev_turn so it doesn't snap from the recovery angle.
            self.stanley.prev_turn = self.target_turn

        return False

    # ------------------------------------------------------------------
    # Drive loop
    # ------------------------------------------------------------------

    def publish_drive_commands(self) -> None:
        now = self.get_clock().now()

        self._check_watchdogs(now)

        timeout_sec = self.get_parameter('timeout_ms').value / 1000.0
        if (now - self.last_traj_time).nanoseconds / 1e9 > timeout_sec:
            self.target_speed = 0.0
            self.target_turn  = 0.0

        # Mission timeouts (server ack / assignment / INVALID creep).
        if self.get_parameter('mission_enable').value:
            self.mission.tick(now)

        # Junction turn window (armed when a sign board drops out of view).
        self._update_turn(now)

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

        self._drive_log_counter += 1
        if self._drive_log_counter >= 20:
            self._drive_log_counter = 0
            self.get_logger().info(
                f"[DRIVE] mission={self.mission.state.name}/{self.mission.phase.name} "
                f"target={self.mission.target_letter} zone={self.zone_state} "
                f"hold={self.mission.hold_position} "
                f"intent={self.turn_pending!r} turn_active={self._turn_published} "
                f"speed={self.target_speed:.2f} turn={self.target_turn:.2f} "
                f"front={self.front_distance:.2f}")

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]
        msg.axes    = [0.0, float(self.target_speed), 0.0, float(self.target_turn)]
        self.publisher_joy.publish(msg)

    # ------------------------------------------------------------------
    # Trajectory callback
    # ------------------------------------------------------------------

    def bezier_trajectory_callback(self, message: BezierTrajectory) -> None:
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

            raw_cte     = y0 * math.cos(yaw0) - x0 * math.sin(yaw0)
            raw_heading = yaw0

            # Low-pass the values that directly drive the steering correction each frame.
            # traj_follower's ema_alpha only smooths the lookahead/curvature path -- without
            # this, single-frame vision noise was passed straight through to Stanley every
            # callback, which is what was causing the straight-line oscillation.
            a = self.get_parameter('cte_heading_alpha').value
            self.filt_cte = a * raw_cte + (1 - a) * self.filt_cte
            self.filt_heading_sin = a * math.sin(raw_heading) + (1 - a) * self.filt_heading_sin
            self.filt_heading_cos = a * math.cos(raw_heading) + (1 - a) * self.filt_heading_cos

            cte     = self.filt_cte
            heading = math.atan2(self.filt_heading_sin, self.filt_heading_cos)
        else:
            cte = 0.0
            heading = 0.0

        lookahead_min  = self.get_parameter('lookahead_min').value
        lookahead_gain = self.get_parameter('lookahead_gain').value

        rough_lookahead = lookahead_min + lookahead_gain * self.target_speed
        _, _, kappa_rough,   _ = self.traj_follower.get_lookahead(rough_lookahead)
        _, _, kappa_preview, _ = self.traj_follower.get_lookahead(rough_lookahead + 0.10)

        # Note: Taking the max of abs(curvature) over two lookaheads is intentionally conservative.
        # It guarantees we brake early for tighter upcoming curves, even if the near point is straight.
        kappa_for_speed = kappa_rough if abs(kappa_rough) >= abs(kappa_preview) else kappa_preview

        self.target_speed = self.speed_controller.compute_speed(
            kappa_for_speed, self.lane_confidence, cte=cte,
            at_intersection=self.at_intersection, turn_bias=self.turn_bias)

        apf_rep_threshold = self.get_parameter('apf_rep_threshold').value
        if self.apf_rep_magnitude > apf_rep_threshold:
            lookahead_dist = lookahead_min
        else:
            lookahead_dist = lookahead_min + lookahead_gain * self.target_speed
        lookahead_pt, _, kappa, _ = self.traj_follower.get_lookahead(lookahead_dist)

        # While turn_bias is actively ramping, let target_turn catch up faster than the
        # normal smoothing rate allows -- otherwise the rate limiter lags a full step or
        # more behind a bias that's still growing frame to frame.
        boost = self.get_parameter('turn_bias_steer_rate_boost').value
        steer_rate_mult = 1.0 + boost * self.turn_bias
        self.target_turn = self.stanley.compute_steering(
            heading, cte, self.target_speed, dt,
            kappa=kappa, omega_meas=self.omega_meas,
            steer_rate_mult=steer_rate_mult)

        apf_steer_weight  = self.get_parameter('apf_steer_weight').value
        apf_speed_penalty = self.get_parameter('apf_speed_penalty').value
        if self.apf_rep_magnitude > 1e-4:
            self.target_turn = max(TURN_MIN, min(TURN_MAX,
                self.target_turn + apf_steer_weight * self.apf_raw_correction))
            rep_frac = min(1.0, self.apf_rep_magnitude / max(apf_rep_threshold, 1e-4))
            speed_scale = max(0.0, 1.0 - apf_speed_penalty * rep_frac)
            self.target_speed = max(
                self.speed_controller.min_speed,
                self.target_speed * speed_scale)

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
    # Plain sensor callbacks
    # ------------------------------------------------------------------

    def confidence_callback(self, message: Float32) -> None:
        self.lane_confidence = float(message.data)
        self.last_conf_time = self.get_clock().now()

    def odom_callback(self, message: Odometry) -> None:
        self.omega_meas = float(message.twist.twist.angular.z)
        self.current_x = float(message.pose.pose.position.x)
        self.current_y = float(message.pose.pose.position.y)
        self.last_odom_time = self.get_clock().now()

    def intersection_callback(self, message: Bool) -> None:
        self.at_intersection = bool(message.data)
        self.last_intersection_time = self.get_clock().now()

    def turn_bias_callback(self, message: Float32) -> None:
        self.turn_bias = float(message.data)
        self.last_turn_bias_time = self.get_clock().now()

    def lidar_callback(self, message: LaserScan) -> None:
        self.latest_scan = message
        self.last_scan_time = self.get_clock().now()

        ranges = np.array(message.ranges)
        angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment
        front_mask = (np.abs(angles) <= 0.087) & np.isfinite(ranges) & (ranges > 0.05)
        if np.any(front_mask):
            self.front_distance = float(np.min(ranges[front_mask]))
        else:
            self.front_distance = float('inf')

        rep_fx, rep_fy, rep_magnitude = self.apf.compute_repulsion(
            message, at_intersection=self.at_intersection)

        self.apf_rep_fx         = rep_fx
        self.apf_rep_fy         = rep_fy
        self.apf_rep_magnitude  = rep_magnitude

        if rep_magnitude > 1e-4:
            rep_angle = math.atan2(rep_fy, rep_fx)
            rep_angle = max(-PI / 2.0, min(PI / 2.0, rep_angle))
            self.apf_raw_correction = max(
                TURN_MIN, min(TURN_MAX,
                              rep_angle / self.stanley.max_steer_angle))
        else:
            self.apf_raw_correction = 0.0

        self.pub_apf_rep_fx.publish(Float32(data=float(rep_fx)))
        self.pub_apf_rep_fy.publish(Float32(data=float(rep_fy)))
        self.pub_apf_repulsion.publish(Float32(data=float(rep_magnitude)))
        self.pub_apf_correction.publish(Float32(data=float(self.apf_raw_correction)))

    def server_communication_callback(self, message: ServerCommunication) -> None:
        if self.get_parameter('mission_enable').value:
            self.mission.on_server(message, self.get_clock().now())

    def qr_detection_callback(self, message: String) -> None:
        self.mission.on_qr(message.data.strip())

    def sign_board_callback(self, message: String) -> None:
        self.mission.on_sign_board(message.data)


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
