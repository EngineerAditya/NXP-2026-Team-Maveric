# Copyright 2024-2026 NXP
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
# Parking bonus.
#
# Two pieces live here and NOTHING in this file runs until the mission is over:
#
#   find_cones()
#       Locates the parking-bay marker cones in a camera frame and places them
#       on the ground plane in base_link.  A plain function rather than a node
#       of its own: the competition harness launches only `vectors`, `detect`,
#       `qr_detect` and `runner`, so anything that must run during a scored
#       attempt has to live inside one of those four.  It is called from
#       `vectors`, which already holds the decoded frame, and it publishes to
#       /parking_cones and nothing else — so it cannot disturb the delivery
#       mission, and the planner still learns about bays the rover drove past
#       before the final "OK" arrived.
#
#   ParkingPlanner
#       The parking state machine.  The controller calls update() once per
#       drive tick and it returns False — hands the rover straight back —
#       unless the mission has reached the PARK phase.
#
# WHY CONES, AND WHY THE CAMERA
#   The bay markers are Construction_Cone_mini: 0.261 m tall, 0.060 m across
#   the base, the same model in every raceway.  They are far too thin to be
#   found by a 1-degree lidar (about 15 mm of cross-section at the 0.195 m
#   scan plane, i.e. less than one ray at a metre), but they are the only
#   saturated-orange objects in a world of grey road, white markings and blue
#   buildings, so the camera separates them from everything else trivially.
#
#   A cone paints as a black base ring, an orange band, a white band and an
#   orange tip, so one cone yields several orange blobs.  The LOWEST blob per
#   column is the one standing on the ground, and its own pixel height carries
#   the range check: for a fixed object on the ground plane, both the band
#   height and the rows below the horizon scale as 1/range, so their RATIO is
#   a constant of the model (about 0.31) that no longer depends on distance.
#   That single scale-free test is what rejects the sign-board posts, which
#   are the other brown-orange things in frame and are ~10x too tall for the
#   row they stand on.
#
# BAY GEOMETRY (Parking_Lot, identical in every raceway)
#   1.86 m of frontage, 0.78 m deep, split into three 0.60 m bays.  Cones mark
#   each divider at the mouth, the middle and the back, plus one in the middle
#   of each bay's back edge.  The rover is ~0.35 m long and ~0.24 m wide, so a
#   bay swallows it whole with ~0.15 m of clearance a side, and the back cone
#   stops it at a depth where it is comfortably inside — which is why "drive in
#   until something blocks you" is a legitimate arrival test here.
# ---------------------------------------------------------------------------

import math

import cv2
import numpy as np

# Effective camera height over the ground for a cone foot (m).  Cross-checked
# three ways on live frames: the model geometry puts the lens 0.1595 m up;
# bearing-only triangulation of a tracked cone over a 27-degree sweep returns
# 0.160; and at that value the two outermost cones of a lot reconstruct 1.87 m
# apart, against 1.86 m of real frontage.
CONE_CAM_H = 0.160
# Camera ahead of base_link (m).
CONE_CAM_X = 0.189

# Cone model constants (Construction_Cone_mini, scale 1.2/1.2/2.4).
CONE_HEIGHT_M = 0.2613
# Pixel height of the lowest orange band divided by rows below the horizon.
# Scale-free, so one window covers every range.  Measured 0.29-0.33 on cones;
# a sign-board post reads 1.9-4.1 and is thrown out by the upper bound.
CONE_BAND_RATIO_MIN = 0.17
CONE_BAND_RATIO_MAX = 0.62


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def find_cones(image, fx, fy, cx, cy,
               sat_min=90, val_min=60, hue_lo=22, hue_hi=170,
               min_area=5, cam_h=CONE_CAM_H, cam_x=CONE_CAM_X,
               d_min=0.30, d_max=5.0):
    """Parking-bay cones in one camera frame.

    Returns (mask, [(fwd, lat, (x, y, w, h))]) with fwd/lat in base_link
    metres.  A plain function, not a node: the competition harness launches
    only `vectors`, `detect`, `qr_detect` and `runner`, so anything that has to
    run during a scored attempt has to live inside one of those four.  This is
    called from `vectors`, which already has the decoded frame in hand.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (cv2.inRange(hsv, (0, sat_min, val_min), (hue_lo, 255, 255)) |
            cv2.inRange(hsv, (hue_hi, sat_min, val_min), (179, 255, 255)))
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)

    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area and h >= 3 and w >= 1:
            boxes.append((int(x), int(y), int(w), int(h)))

    out = []
    for i, (x, y, w, h) in enumerate(boxes):
        vb = y + h - 1
        # Keep only the lowest orange band of each cone: an overlapping blob
        # standing below this one means this is the tip, not the foot.
        higher_up = False
        for j, (x2, y2, w2, h2) in enumerate(boxes):
            if i == j or x2 >= x + w or x >= x2 + w2:
                continue
            vb2 = y2 + h2 - 1
            if vb < vb2 <= vb + 4 * max(h, h2) + 6:
                higher_up = True
                break
        if higher_up:
            continue

        rows = vb - cy
        if rows < 4.0:                          # at or above the horizon
            continue
        # Scale-free shape test — this is what rejects the sign-board posts.
        if not (CONE_BAND_RATIO_MIN * rows <= h <= CONE_BAND_RATIO_MAX * rows):
            continue
        if w > 0.75 * rows or w > 2.2 * h:      # too wide to be a cone band
            continue

        d = fy * cam_h / rows
        if not (d_min <= d <= d_max):
            continue
        out.append((cam_x + d, -(x + w / 2.0 - cx) * d / fx, (x, y, w, h)))
    return mask, out


def cones_to_msg(cones):
    """Pack cone positions for /parking_cones."""
    return ';'.join(f'{f:.3f},{l:.3f}' for f, l, _ in cones)


# =====================================================================
# Planning
# =====================================================================

class ParkingPlanner:
    """Bay-entry state machine, owned by the controller node.

    update() returns False in every state but the parking ones, so for the
    whole delivery mission this class is a no-op that only listens.

    FORWARD ONLY.  Nothing here ever selects a negative speed.  The rover
    finishes its last delivery, carries on down the road, and takes the first
    bay it finds on either side; a bay that goes past is gone, and the answer
    is the next one, never a reverse.  That single rule removes every failure
    this thing used to have — backing up to a bay behind it, backing out of a
    bad approach and burning the minute on retries, shuffling on the spot
    three metres from the lot.

        SEEK    the line follower keeps driving down the road; this class
                only watches for cones
        RUNUP   a bay is coming up: take the wheel, close on it along a line
                parallel to the frontage, easing out to turning distance
        TURNIN  the bay is one turn away: swing onto its centre line
        PUSH    inside the mouth: drive in until the back of the bay stops us
        DONE    parked; the arrival message has gone to the mission
        MISSED  it did not go in — hand back to the line follower, forget this
                bay, and look for the next one further on

    WHERE THE BAY AXIS COMES FROM
      Not from fitting the cone cloud.  A partial view — three cones down one
      divider — has a principal axis pointing INTO the bay instead of across
      it, which is exactly backwards, and a two-cone gate is too noisy at
      range to steer by: with three bays side by side the best-scoring gap
      hops between them frame to frame and the steering just chatters.

      The bays face the road and the rover is ON the road, driving along it,
      so the direction to drive in is the rover's own road heading turned 90
      degrees toward whichever side the cones were seen.  That is a fixed odom
      direction taken from the vehicle's own state, not from any range
      measurement, and it does not move.  The cones then only supply where the
      line SITS, which is what they are good at.

    WHY THE RUN-UP EXISTS
      Measured on the track: the rover passes about 0.35 m off the bay
      frontage and its tightest circle is 0.75 m in radius.  No controller can
      turn into a bay from there — the room is not present.  The swing has to
      be bought beforehand, by easing away from the frontage while still
      closing on the bay, which is ordinary forward driving.
    """

    # Full-lock path curvature (1/m), measured off the recorded runs: the
    # rover turns at kappa ~ 1.3 per unit of joy command, i.e. a 0.75 m
    # minimum radius.  Everything below commands a curvature and divides.
    KAPPA_FULL = 1.30
    WHEELBASE = 0.2255

    def __init__(self, node):
        self.node = node
        p = node.declare_parameter
        p('park_enable',            True)
        p('park_runup_speed',       0.55)   # m/s closing on the bay
        p('park_turnin_speed',      0.45)   # m/s through the swing
        p('park_push_speed',        0.40)   # m/s from the mouth inwards
        p('park_stanley_k',         1.10)   # cross-track gain onto a line
        p('park_turnin_m',          0.85)   # swing when the axis is this close
        p('park_standoff_m',        0.95)   # how far off the frontage to run up
        p('park_standoff_min_m',    0.30)   # ...and the least worth having
        p('park_engage_m',          4.00)   # take the wheel when the bay is this near
        p('park_runup_min_m',       0.45)   # ...but only with this much road to spare
        p('park_bay_min_m',         0.44)   # narrowest gap counted as a bay
        p('park_bay_max_m',         0.85)   # widest  gap counted as a bay
        p('park_lot_depth_m',       0.39)   # cone-group centroid to the mouth
        p('park_depth_target_m',    0.42)   # cap: normally the back of the bay stops us
        p('park_depth_accept_m',    0.20)   # deep enough IF something blocks us
        p('park_align_tol_m',       0.16)   # 0.6 m bay, 0.24 m rover: 0.15 m of slack
        p('park_timeout_sec',       50.0)   # of the 60 s allowed after the last drop
        p('park_cone_max_range_m',  4.5)    # cones further out do not locate a lot
        p('park_lot_span_max_m',    3.2)    # a real lot is ~2 m corner to corner
        p('park_cone_stale_sec',    0.6)    # older cone reports are not "seen now"
        p('park_gate_pull',         0.15)   # per-sighting pull of the mouth depth
        p('park_gate_pull_lat',     0.30)   # per-sighting pull of the line sideways
        # Must stay under half a bay pitch (0.6 m).  At 0.60 the NEIGHBOURING
        # bay's gate was admissible, and mid-swing the axis hopped a whole bay
        # sideways in one frame — the rover then entered the lot at 60 degrees
        # across a divider.  Below half a pitch a gate can only nudge the line,
        # never move it to a different bay.
        p('park_gate_snap_m',       0.25)   # gate this far off the line is ignored
        p('park_refine_min_m',      1.10)   # stop refining DEPTH this close to a cone

        self.state = 'IDLE'
        self.speed = 0.0
        self.turn = 0.0

        self.cones = []                     # latest (fwd, lat) in base_link
        self.cones_t = None
        self.lot = None                     # remembered cone group, odom

        self.axis_pt = None                 # bay mouth centre, odom
        self.axis_dir = None                # unit vector INTO the bay, odom

        self.t0 = None
        self.phase_t0 = None
        self.phase_p0 = (0.0, 0.0)
        self._standoff = 0.95
        self._gave_up_at = -9.0
        self._skip = []                     # bays already missed, odom
        self._mv_pos = None
        self._mv_t = None
        self._log_tick = 0
        self._near_buf = []

    # -- plumbing ---------------------------------------------------
    def on_cones(self, message):
        cones = []
        for tok in message.data.split(';'):
            if not tok:
                continue
            try:
                f, l = tok.split(',')
                cones.append((float(f), float(l)))
            except ValueError:
                continue
        self.cones = cones
        self.cones_t = self.node.get_clock().now()
        # Only while the line follower still owns the rover: the heading
        # captured with the sighting has to be the ROAD's heading.
        if self.state in ('IDLE', 'SEEK'):
            self._observe_lot(cones)

    def _pose(self):
        return self.node.current_x, self.node.current_y, self.node.current_yaw

    def _to_odom(self, pt):
        x, y, yaw = self._pose()
        c, s = math.cos(yaw), math.sin(yaw)
        return (x + pt[0] * c - pt[1] * s, y + pt[0] * s + pt[1] * c)

    def _cones_fresh(self):
        stale = float(self.node.get_parameter('park_cone_stale_sec').value)
        return (self.cones_t is not None and
                (self.node.get_clock().now() - self.cones_t).nanoseconds / 1e9 <= stale)

    # -- lot memory -------------------------------------------------
    def _observe_lot(self, cones):
        """Note a compact group of cones, and which way we were driving.

        The heading is the valuable half; the centroid only has to be good
        enough to aim at, which is all a range estimate honestly supports.
        """
        rng = float(self.node.get_parameter('park_cone_max_range_m').value)
        pts = np.array([[f, l] for f, l in cones if math.hypot(f, l) <= rng])
        if len(pts) < 3:
            return
        span = max(float(np.max(np.hypot(*(pts - pts[i]).T))) for i in range(len(pts)))
        if span > float(self.node.get_parameter('park_lot_span_max_m').value):
            return                                  # scattered: not one lot
        if span < 0.35:
            return                                  # one cone counted twice

        c = pts.mean(axis=0)
        centre = self._to_odom(tuple(c))
        for sx, sy in self._skip:                   # a bay already missed
            if math.hypot(centre[0] - sx, centre[1] - sy) < 2.2:
                return
        side = 1.0 if c[1] >= 0.0 else -1.0         # +1: bays are to our left
        _, _, yaw = self._pose()
        self.lot = {
            'c': centre,
            'entry_yaw': wrap(yaw + side * math.pi / 2.0),
            'k': len(pts),
            't': self.node.get_clock().now(),
        }

    # -- the bay axis -----------------------------------------------
    def _lock_axis(self):
        """Fix the line to drive in on, from the road heading and the group."""
        self._near_buf = []
        yaw = self.lot['entry_yaw']
        self.axis_dir = (math.cos(yaw), math.sin(yaw))
        depth = float(self.node.get_parameter('park_lot_depth_m').value)
        self.axis_pt = (self.lot['c'][0] - self.axis_dir[0] * depth,
                        self.lot['c'][1] - self.axis_dir[1] * depth)

    def _errors(self):
        """(cross-track, heading error, depth past the mouth)."""
        px, py = self.axis_pt
        dx, dy = self.axis_dir
        x, y, yaw = self._pose()
        return (dx * (y - py) - dy * (x - px),
                wrap(math.atan2(dy, dx) - yaw),
                (x - px) * dx + (y - py) * dy)

    def _closing(self):
        """+ve when driving forward reduces the distance to the bay axis."""
        _, _, yaw = self._pose()
        cte, _, _ = self._errors()
        return cte * (self.axis_dir[0] * math.sin(yaw) -
                      self.axis_dir[1] * math.cos(yaw)) < 0.0

    def _refine_axis(self, depth, locked):
        """Correct where the line sits — never which way it points.

        ACROSS comes from the midpoint of a "gate": two cones a bay-width
        apart, at the same depth, lying across the axis with nothing between
        them.  That is what picks which bay is driven into, and at 0.15 m of
        slack a side it is the measurement that decides between parking and
        clipping a cone, so it runs right up to the mouth.

        ALONG comes from the nearest row of cones, and stops early.  A lot has
        rows at the mouth, at mid-depth and at the back, and a gate in the
        middle row passes every test a mouth gate does — keying depth off gate
        midpoints put the "mouth" 0.6 m inside the lot.  Even using the
        nearest row, once the frontage no longer fits in the camera's
        60-degree field the mouth cones are the FIRST to leave it, so "nearest
        visible row" starts reporting the middle row and the estimate walks
        inwards as fast as the rover drives.  The cue to stop has to be the
        view, not the depth; judging the estimate by itself is circular.
        """
        if not self._cones_fresh() or self.axis_pt is None:
            return
        lo = float(self.node.get_parameter('park_bay_min_m').value)
        hi = float(self.node.get_parameter('park_bay_max_m').value)
        snap = float(self.node.get_parameter('park_gate_snap_m').value)
        pull = float(self.node.get_parameter('park_gate_pull').value)
        pull_lat = float(self.node.get_parameter('park_gate_pull_lat').value)
        dx, dy = self.axis_dir
        pts = [np.array(c) for c in self.cones if 0.10 < c[0] < 3.0]
        if not pts:
            return

        def offsets(p):
            o = self._to_odom(tuple(p))
            return (dx * (o[1] - self.axis_pt[1]) - dy * (o[0] - self.axis_pt[0]),
                    (o[0] - self.axis_pt[0]) * dx + (o[1] - self.axis_pt[1]) * dy)

        if min(float(np.linalg.norm(p)) for p in pts) >= \
                float(self.node.get_parameter('park_refine_min_m').value):
            alongs = sorted(s for lat, s in map(offsets, pts) if abs(lat) < 1.10)
            if alongs:
                self._near_buf.append(alongs[1] if len(alongs) >= 3 else alongs[0])
                del self._near_buf[:-5]
                if len(self._near_buf) >= 3:
                    cand = float(np.median(self._near_buf))
                    if abs(cand) < 1.50:
                        self.axis_pt = (self.axis_pt[0] + pull * cand * dx,
                                        self.axis_pt[1] + pull * cand * dy)

        # A gap counts when BOTH its cones stand in the mouth row and they are
        # a bay-width apart with nothing between.  The earlier test asked
        # instead that the pair lie across the rover's path, which no pair does
        # while the rover is still driving PARALLEL to the frontage — so no bay
        # was ever chosen during the run-up, and the swing began aimed at the
        # centroid of whatever cones happened to be in frame.
        rows = [(offsets(p), p) for p in pts]
        mouth = [(lat, p) for (lat, along), p in rows if abs(along) < 0.30]
        best_off = None
        for i in range(len(mouth)):
            for j in range(i + 1, len(mouth)):
                (lat_a, a), (lat_b, b) = mouth[i], mouth[j]
                sep = abs(lat_a - lat_b)
                if not (lo <= sep <= hi):
                    continue
                mid = 0.5 * (lat_a + lat_b)
                if any(abs(l - mid) < 0.5 * sep - 0.08 for l, _ in mouth
                       if l not in (lat_a, lat_b)):
                    continue                        # a divider stands in the gap
                if best_off is None or abs(mid) < abs(best_off):
                    best_off = mid
        if best_off is None:
            return
        # Free choice while running up — the initial guess is only the centroid
        # of the cones that happened to be visible and can be most of a bay out.
        # Locked once the swing starts: from then on a correction bigger than
        # half a bay pitch would be a different bay, and taking it mid-turn put
        # the rover across a divider at 60 degrees.
        if locked:
            if abs(best_off) > snap:
                return
            gain = pull_lat
        else:
            gain = 0.5
        self.axis_pt = (self.axis_pt[0] - gain * best_off * dy,
                        self.axis_pt[1] + gain * best_off * dx)

    # -- control ----------------------------------------------------
    def _stanley(self, cross_track, heading_err, speed):
        """Stanley steering onto a line, as a joy command.

        cross_track is +ve when the rover sits to the LEFT of the line.
        """
        k = float(self.node.get_parameter('park_stanley_k').value)
        delta = heading_err - math.atan2(k * cross_track, max(0.55, abs(speed)))
        kappa = math.tan(max(-1.2, min(1.2, delta))) / self.WHEELBASE
        return max(-1.0, min(1.0, kappa / self.KAPPA_FULL))

    # -- bookkeeping ------------------------------------------------
    def _set_phase(self, state, now):
        if state != self.state:
            self.node.get_logger().info(f'[PARK] {self.state} -> {state}')
        self.state = state
        self.phase_t0 = now
        self.phase_p0 = (self.node.current_x, self.node.current_y)

    def _phase_travel(self):
        return math.hypot(self.node.current_x - self.phase_p0[0],
                          self.node.current_y - self.phase_p0[1])

    def _phase_age(self, now):
        return (now - self.phase_t0).nanoseconds / 1e9

    def _blocked(self, now):
        """True once the rover has been told to move but has not moved."""
        t = now.nanoseconds / 1e9
        pos = (self.node.current_x, self.node.current_y)
        if (self._mv_pos is None or abs(self.speed) < 0.15 or
                math.hypot(pos[0] - self._mv_pos[0], pos[1] - self._mv_pos[1]) > 0.035):
            self._mv_pos, self._mv_t = pos, t
            return False
        return (t - self._mv_t) > 0.7

    def _finish(self, now, reason):
        self.speed, self.turn = 0.0, 0.0
        self._set_phase('DONE', now)
        self.node.get_logger().info(f'[PARK] parked — {reason}. Reporting PARKED.')
        self.node.mission_manager.send_parked(now)

    def _miss(self, now, reason):
        """Give this bay up, hand back, and look for the next one ahead."""
        if self.lot is not None:
            self._skip.append(self.lot['c'])
        self.node.get_logger().warn(
            f'[PARK] {reason} — driving on to find the next bay.')
        self.lot = None
        self.axis_pt = None
        self._standoff = float(self.node.get_parameter('park_standoff_m').value)
        self.speed, self.turn = 0.0, 0.0
        self._set_phase('SEEK', now)

    # -- state machine ----------------------------------------------
    def update(self, now):
        """Drive the parking machine.  True while it owns speed and turn."""
        if not bool(self.node.get_parameter('park_enable').value):
            return False
        if not self.node.mission_manager.parking_phase():
            return False

        if self.state == 'IDLE':
            self.t0 = now
            self._standoff = float(self.node.get_parameter('park_standoff_m').value)
            self._set_phase('SEEK', now)

        if self.state == 'DONE':
            self.speed, self.turn = 0.0, 0.0
            return True

        if (now - self.t0).nanoseconds / 1e9 > \
                float(self.node.get_parameter('park_timeout_sec').value):
            depth = self._errors()[2] if self.axis_pt else -1.0
            if depth >= float(self.node.get_parameter('park_depth_accept_m').value):
                self._finish(now, f'out of time, {depth:.2f} m in')
                return True
            self.node.get_logger().warn('[PARK] out of time — releasing the rover.')
            self.speed, self.turn = 0.0, 0.0
            self.state = 'GIVEUP'
            return False
        if self.state == 'GIVEUP':
            return False

        if self.axis_pt is not None:
            self._log_tick += 1
            if self._log_tick % 25 == 0:
                cte, head, depth = self._errors()
                self.node.get_logger().info(
                    f'[PARK:{self.state}] cones={len(self.cones)} cte={cte:+.2f} '
                    f'head={math.degrees(head):+.0f}deg depth={depth:+.2f} '
                    f'stand={self._standoff:.2f} v={self.speed:+.2f} turn={self.turn:+.2f}')

        return getattr(self, '_do_' + self.state.lower())(now)

    def _do_seek(self, now):
        """Let the line follower carry the rover on until a bay is close."""
        if self.lot is None or self.axis_pt is not None:
            return False
        self._lock_axis()
        cte, _, _ = self._errors()
        room = (float(self.node.get_parameter('park_turnin_m').value) +
                float(self.node.get_parameter('park_runup_min_m').value))
        if not self._closing() or abs(cte) > float(
                self.node.get_parameter('park_engage_m').value):
            self.axis_pt = None                     # not ours yet (or already past)
            return False
        if abs(cte) < room:
            # Too close to make anything of it.  Without room to ease away from
            # the frontage first, the swing cannot come round in time and the
            # rover ends up wedged half in with its tail out — which it then
            # reported as parked.  Forward-only means the answer is simply the
            # next bay, so let this one go.
            self.node.get_logger().info(
                f'[PARK] bay only {abs(cte):.2f} m up the road — no room to line '
                f'it up, leaving it for the next one.')
            self._skip.append(self.lot['c'])
            self.lot = None
            self.axis_pt = None
            return False
        self.node.get_logger().info(
            f'[PARK] bay of {self.lot["k"]} cones {abs(cte):.2f} m up the road, '
            f'{-self._errors()[2]:.2f} m off it; entering on '
            f'{math.degrees(self.lot["entry_yaw"]):.0f} deg.')
        self._gave_up_at = -9.0
        self._set_phase('RUNUP', now)
        return self._do_runup(now)

    def _do_runup(self, now):
        """Close on the bay along a line parallel to it, at turning distance.

        Same Stanley, different line: this one runs along the frontage
        `park_standoff_m` out from it, heading the way the bay lies.  It
        carries the rover up the road AND eases it away from the frontage to
        where a single 90-degree turn fits.

        Easing out means steering away from the bay, and at a hospital that is
        where the building is.  So the standoff is a wish, not a requirement —
        anything in the way costs a quarter of it and the rover presses on.
        Arriving with less swing costs accuracy; not arriving costs the bonus.
        """
        cte, _, depth = self._errors()
        self._refine_axis(depth, locked=False)
        cte, _, depth = self._errors()

        if not self._closing():
            self._miss(now, 'the bay went past during the run-up')
            return False
        if abs(cte) <= float(self.node.get_parameter('park_turnin_m').value):
            self.node.get_logger().info(
                f'[PARK] run-up done: {cte:+.2f} m abeam, {depth:+.2f} m out, '
                f'{self._standoff:.2f} m of swing.')
            self._set_phase('TURNIN', now)
            return self._do_turnin(now)
        if self._phase_age(now) > 16.0:
            self._miss(now, 'run-up took too long')
            return False

        # Give up swing only when the rover has actually stopped, and only once
        # per attempt to move.  Keying this off the front-distance reading
        # alone surrendered the whole standoff in three ticks — there is always
        # something within half a metre of a hospital — so the rover turned in
        # from 0.26 m with no swing at all and went into the bay at 63 degrees.
        if self._blocked(now) and self._phase_age(now) - self._gave_up_at > 1.0:
            floor = float(self.node.get_parameter('park_standoff_min_m').value)
            self._standoff = max(floor, self._standoff - 0.25)
            self._gave_up_at = self._phase_age(now)
            self.node.get_logger().info(
                f'[PARK] run-up crowded — settling for {self._standoff:.2f} m of swing.')

        dx, dy = self.axis_dir
        sgn = -1.0 if cte > 0.0 else 1.0            # along the road, toward the bay
        rx, ry = sgn * -dy, sgn * dx
        qx = self.axis_pt[0] - dx * self._standoff
        qy = self.axis_pt[1] - dy * self._standoff
        x, y, yaw = self._pose()
        self.speed = float(self.node.get_parameter('park_runup_speed').value)
        self.turn = self._stanley(rx * (y - qy) - ry * (x - qx),
                                  wrap(math.atan2(ry, rx) - yaw), self.speed)
        return True

    def _do_turnin(self, now):
        """Swing onto the bay's centre line and follow it to the mouth."""
        cte, head, depth = self._errors()
        self._refine_axis(depth, locked=True)
        cte, head, depth = self._errors()

        if depth > -0.05:
            self._set_phase('PUSH', now)
            return self._do_push(now)
        if self._phase_age(now) > 10.0:
            self._miss(now, 'the swing did not come round in time')
            return False

        self.speed = float(self.node.get_parameter('park_turnin_speed').value)
        self.turn = self._stanley(cte, head, self.speed)
        if self._blocked(now):
            self._miss(now, 'something stopped the swing')
            return False
        return True

    def _do_push(self, now):
        """Inside the mouth: straight in until the back of the bay stops us."""
        cte, head, depth = self._errors()
        self._refine_axis(depth, locked=True)
        cte, head, depth = self._errors()
        tol = float(self.node.get_parameter('park_align_tol_m').value)

        self.speed = float(self.node.get_parameter('park_push_speed').value)
        self.turn = self._stanley(cte, head, self.speed)

        if depth >= float(self.node.get_parameter('park_depth_target_m').value):
            # Depth alone is not arrival.  A run reported parked at 0.44 m deep
            # but 0.29 m off centre, which in a 0.6 m bay puts a wheel over the
            # divider — deep enough and centred enough are both required.
            if abs(cte) <= tol:
                self._finish(now, f'{depth:.2f} m past the mouth, {cte:+.2f} m off centre')
            else:
                self._miss(now, f'{depth:.2f} m in but {cte:+.2f} m off centre')
                return False
            return True
        if self._blocked(now):
            # What can stop a rover that is centred in a bay and square to it?
            # Not the dividers — it is 0.24 m wide in a 0.6 m bay with its nose
            # straight down the middle.  Only the back of the bay is in front
            # of it, so a block in that pose IS the arrival, and believing it
            # beats believing a depth dead-reckoned over the last metre.
            # 0.22 m, not 0.10: base_link sits 0.17 m ahead of the rover's
            # tail, so anything shallower leaves the back corner outside the
            # bay — which is precisely how a "parked" report was being filed
            # with the rover still sticking out of the mouth.
            square = abs(cte) <= tol and abs(head) <= math.radians(18.0)
            if square and depth >= 0.22:
                self._finish(now, f'blocked square and centred at {depth:+.2f} m '
                                  f'— that is the back of the bay')
            else:
                self._miss(now, f'stopped at {depth:+.2f} m, {cte:+.2f} m off centre')
                return False
            return True
        if self._phase_travel() > 1.30:
            self._miss(now, 'drove through without finding the back')
            return False
        return True
