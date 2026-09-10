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
# Sign-board reader for the B3RB buggy.
#
# The board always shows the same six letters "A B C X Y Z" left-to-right; only
# the arrows change.  So this is six ternary classifications, not OCR.
#
# What matters is the DECISION per board approach, not per frame.  Measured on a
# 500 s Raceway_1 drive: per-frame reads are ~50% wrong, yet a per-panel majority
# over an approach is right 11 times in 12.  So this node reads every frame it
# can, and only publishes once a whole approach has agreed.
#
# Three independent readers run per frame, tried in this order and NEVER pooled:
#   yolo - a trained glyph detector (sign_yolo.py).  Uses no colour, no board
#          size gate and no ROI crop, so it is the only reader that survives a
#          different world build.  Preferred whenever it is available.
#   quad - segment green, take the board's quadrilateral, slice it into 6 columns
#          by interpolating the corners, rectify each arrow cell.  Correct under
#          tilt/perspective, where an axis-aligned box fails.  Never produced a
#          wrong decision in testing, but is silent on ~half of approaches.
#   bbox - axis-aligned box + row-profile band split.  Noisier per frame but far
#          higher recall.  Used only when the two above stay silent.
#
# WORLD INDEPENDENCE.  The organizers re-randomize the boards between builds:
# the shipped Raceway_1..3 boards are exactly KNOWN_PATTERNS[0..9], but the
# training dataset captured a month earlier holds 18 patterns and NOT ONE of
# them is in that list.  So nothing here may assume the current build.  Only
# what the rules fix is assumed: the letters A/B/C (patients) and X/Y/Z
# (hospitals), three directions, and the letter sitting above its arrow.
# Board colour, size, mount height, texture resolution, lighting and the
# patterns themselves are all treated as unknown.  Where a constant was needed
# it is derived from the image (Otsu inside the crop) instead of fixed.
#
# A panel the classifiers cannot call becomes a '?' vote rather than voiding the
# frame, and the per-panel majority in decide simply ignores it.  Abstention is
# per PANEL all the way to the output: a panel whose majority holds < vote_conf
# of its legible votes is published as '?', not suppressed along with the rest
# of the board.  Only the panel for the letter currently being hunted is ever
# consumed, so withholding all six because one was shaky was pure loss - and it
# forced vote_conf low enough that a confidently-wrong panel could get through.
# A wrong arrow sends the rover to the wrong hospital and, since the misread is
# deterministic, can loop it; '?' merely means no lock at that junction.
#
# Output on /sign_board_detection (std_msgs/String, latched):
#   "A=L B=U C=L X=R Y=? Z=U"
# The controller ignores any code that is not L/U/R, so '?' is safe to publish.
# ---------------------------------------------------------------------------

import os
from collections import Counter
from typing import List, Optional, Tuple

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from b3rb_ros_line_follower.sign_yolo import MIN_ARROW_PX, SignYolo

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'models', 'sign_yolo.onnx')

QOS = 10
# Latched: the controller starts ~8 s after this node, so the first board
# reading must survive until its subscriber exists.
QOS_LATCHED = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
LETTERS = 'ABCXYZ'

# The boards shipped in src/dream_world, decoded from their textures: boards
# 1..10 in order.  OFF BY DEFAULT as a vote filter (use_known_patterns), and
# that default is deliberate.
#
# Filtering on this list is unsafe under a re-randomized world, and unsafe in a
# way that produces wrong turns rather than silence.  A read may carry up to
# three '?' and '?' matches any character, so SPARSE NOISY READS MATCH MORE
# PATTERNS THAN CLEAN FULL READS DO.  Against boards this list does not
# describe, the filter therefore keeps the corrupted reads and discards the
# correct ones.  The dataset proves the boards do change between builds.
#
# Kept only to log "this board is not one I know about", which is a useful
# signal that the world changed under us.
KNOWN_PATTERNS = [
    'LULRLU', 'URUULR', 'RURLUR', 'RLUURL', 'LRRLLR',
    'RLLLRL', 'RRLRRL', 'RRLRRR', 'LLRLLL', 'RLRRRL']


def matches_known(pattern, known=KNOWN_PATTERNS, max_unknown=1):
    """True if `pattern` is compatible with a board in `known` ('?' wildcards).

    `max_unknown` caps the wildcards allowed, because a read full of '?' is
    compatible with almost everything and so carries no evidence at all.
    """
    if not known or pattern is None or pattern.count('?') > max_unknown:
        return False
    return any(all(c == '?' or c == k for c, k in zip(pattern, pat))
               for pat in known)


# ---------------------------------------------------------------------------
# Pure image / voting logic.  Module-level so tests can exercise it without
# rclpy; the node below is a thin wrapper feeding in its ROS parameters.
# ---------------------------------------------------------------------------

def find_board(roi, green_lo, green_hi, min_board_w=120, center_tol_frac=0.18):
    """Return (ordered quad, bounding box) of the board; either may be None."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(green_lo, np.uint8), np.array(green_hi, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    big = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(big)
    if w < min_board_w or h < 18:
        return None, None                      # too far to read
    if w < 2.0 * h:                            # a board is wide and short
        return None, None
    # Centre gate: only read the gantry we are driving TOWARD, which spans the
    # road ahead and sits near the image centre.  Boards off to the side belong
    # to other junctions and are seen edge-on -> garbage.
    tol = center_tol_frac * roi.shape[1]
    if abs((x + w / 2.0) - roi.shape[1] / 2.0) > tol:
        return None, None

    peri = cv2.arcLength(big, True)
    ap = cv2.approxPolyDP(big, 0.02 * peri, True)
    pts = (ap.reshape(4, 2).astype('float32') if len(ap) == 4
           else cv2.boxPoints(cv2.minAreaRect(big)).astype('float32'))
    return order_points(pts), (x, y, w, h)


def order_points(pts):
    r = np.zeros((4, 2), 'float32')
    s = pts.sum(axis=1); r[0] = pts[np.argmin(s)]; r[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1); r[1] = pts[np.argmin(d)]; r[3] = pts[np.argmax(d)]
    return r


_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def binarize_glyphs(gray, fallback_thresh=140, min_contrast=8.0,
                    lo_frac=0.02, hi_frac=0.60):
    """Separate the glyphs from their panel without assuming a brightness.

    A fixed grey cut encodes this build's lighting: the shipped boards carry
    their own 5.0-diffuse lights plus an emissive_map, so their glyphs land far
    above any threshold.  A build that dims them, or recolours the panel, moves
    the right cut somewhere else.  CLAHE then Otsu finds it per crop instead.

    Returns a 0/255 mask, or None when the crop holds no glyph to find.  The
    contrast floor is what makes a blank back face return None: it is uniform,
    so Otsu would otherwise split its noise into a convincing-looking pattern.
    The foreground-fraction band is the same guard from the other side - glyphs
    cover a few percent of a panel, never half of it.
    """
    if gray is None or gray.size == 0 or float(gray.std()) < min_contrast:
        return None
    _, th = cv2.threshold(_CLAHE.apply(gray), 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if lo_frac <= float((th > 0).mean()) <= hi_frac:
        return th
    # Otsu split something that is not glyph-against-panel.  Fall back to the
    # fixed cut, which is correct for the stock boards, so this path is never
    # worse than the original behaviour.
    _, th = cv2.threshold(gray, fallback_thresh, 255, cv2.THRESH_BINARY)
    return th if lo_frac <= float((th > 0).mean()) <= hi_frac else None


def _lr_from_centroid(xs, bw, min_off=0.04, px_margin=0.6):
    """LEFT/RIGHT from the glyph's mass centroid; None when it is too close to
    call.  The arrowhead carries more mass than the shaft, pulling the centroid
    toward the pointing side.

    The abstain band has to scale with the glyph, and this is the single most
    dangerous number in the file.  A flat +/-0.04 of `bw` is 0.6 px at a 15 px
    glyph but 0.2 px at a 5 px one - below the noise floor, so every small glyph
    committed to L or R on what amounts to a coin flip.  That matters because
    L-vs-R has no other guard: U is separated by an aspect-ratio test, but
    nothing else distinguishes left from right, and a wrong arrow sends the
    rover to the wrong hospital.  `px_margin` holds the band at a fixed number
    of pixels once `bw` gets small, so distant glyphs abstain instead.
    """
    off = (xs.mean() - (xs.min() + xs.max()) / 2.0) / max(bw, 1)
    tol = max(min_off, px_margin / max(float(bw), 1.0))
    if off < -tol:
        return 'L'
    if off > tol:
        return 'R'
    return None


def classify_cell(cell, white_thresh=140, up_ratio=0.90, lr_ratio=0.60,
                  lr_px_margin=0.6):
    """Classify one rectified arrow cell into 'L'/'U'/'R'; None if unclear.

    The white panel dividers run the full height of the cell and would dominate
    the glyph's bounding box, so components touching the top or bottom edge are
    dropped first.  Left/right touching components are KEPT: a wide L/R arrow
    legitimately reaches the cell edge, and dropping those was measured to
    delete the arrow itself on the narrower Raceway_1 boards.
    """
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    th = binarize_glyphs(gray, white_thresh)
    if th is None:
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    h, w = th.shape
    clean = np.zeros_like(th)
    for i in range(1, n):
        y = stats[i, cv2.CC_STAT_TOP]; bh = stats[i, cv2.CC_STAT_HEIGHT]
        if stats[i, cv2.CC_STAT_AREA] < 15:
            continue
        if y == 0 or y + bh >= h:
            continue
        clean[lab == i] = 255
    cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    g = max(cnts, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(g)
    if bw == 0 or bh == 0:
        return None
    ratio = float(bh) / float(bw)
    if ratio > up_ratio:
        return 'U'
    if ratio > lr_ratio:
        return None                            # ambiguous band -> abstain
    gm = np.zeros_like(clean)
    cv2.drawContours(gm, [g], -1, 255, -1)
    ys, xs = np.nonzero(gm)
    return _lr_from_centroid(xs, bw, px_margin=lr_px_margin)


def classify_band(band, up_ratio_hi=0.80, lr_ratio=0.55, lr_px_margin=0.6):
    """Classify one panel's boolean arrow row-band into 'L'/'U'/'R'; None if
    unclear.  Glyphs are 4-15 px wide in the read window, so a hard 0.65 ratio
    cut flips on single-pixel differences; instead U and L/R get their own
    margins and the gap between them abstains (the vote layer absorbs it)."""
    ph, pw = band.shape
    ix = int(0.17 * pw)                        # inset past the divider lines
    ys, xs = np.nonzero(band[:, ix:pw - ix])
    if len(xs) < 8:
        return None
    bw = xs.max() - xs.min(); bh = ys.max() - ys.min()
    ratio = float(bh) / max(float(bw), 1.0)
    if ratio > up_ratio_hi:
        return 'U'
    if ratio > lr_ratio:
        return None
    return _lr_from_centroid(xs, bw, px_margin=lr_px_margin)


def read_quad(roi, quad, white_thresh=140, split_ratio=0.55, up_ratio=0.90,
              lr_px_margin=0.6):
    """Slice the board quad into 6 arrow cells and classify each.
    Unreadable panels become '?'; a read with < 3 legible panels is dropped."""
    tl, tr, br, bl = quad
    out = ''
    for i in range(6):
        a0, a1 = i / 6.0, (i + 1) / 6.0
        ctl = tl + (tr - tl) * a0; ctr = tl + (tr - tl) * a1
        cbl = bl + (br - bl) * a0; cbr = bl + (br - bl) * a1
        ml = ctl + (cbl - ctl) * split_ratio; mr = ctr + (cbr - ctr) * split_ratio
        src = np.array([ml, mr, cbr, cbl], 'float32')
        dst = np.array([[0, 0], [63, 0], [63, 47], [0, 47]], 'float32')
        cell = cv2.warpPerspective(roi, cv2.getPerspectiveTransform(src, dst), (64, 48))
        d = classify_cell(cell, white_thresh, up_ratio, lr_px_margin=lr_px_margin)
        out += d if d else '?'
    return out if out.count('?') < 4 else None


def read_bbox(roi, box, white_thresh=140, split_ratio=0.55, lr_px_margin=0.6):
    """Axis-aligned fallback: row-profile band split inside the board box.
    Unreadable panels become '?'; a read with < 3 legible panels is dropped."""
    x, y, w, h = box
    gray = cv2.cvtColor(roi[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    th = binarize_glyphs(gray, white_thresh)
    if th is None:
        return None                            # blank back face, or unreadable
    white = (th > 0).astype(np.uint8)
    prof = white.sum(1).astype(int)
    thr = max(int(1.8 * np.percentile(prof, 25)), 15)
    bands = row_bands(prof, thr)
    tops = [b for b in bands if (b[0] + b[1]) / 2 < 0.5 * h]
    if not tops:
        return None
    letters = max(tops, key=lambda b: prof[b[0]:b[1]].sum())
    below = [b for b in bands if b[0] >= letters[1]]
    if not below:
        # An all-UP board's arrow band is just six thin shafts: the dividers'
        # constant floor inflates the percentile threshold above it and the
        # band vanishes.  Retry gentler, then fall back to fixed geometry.
        thr2 = max(int(1.2 * np.percentile(prof, 25)), 8)
        below = [b for b in row_bands(prof, thr2) if b[0] >= letters[1]]
    if below:
        a0, a1 = below[0]
    else:
        a0, a1 = int(split_ratio * h), int(0.95 * h)
        if a1 - a0 < 3:
            return None
    out = ''
    for i in range(6):
        d = classify_band(white[a0:a1, i * w // 6:(i + 1) * w // 6],
                          lr_px_margin=lr_px_margin)
        out += d if d else '?'
    return out if out.count('?') < 4 else None


def row_bands(prof, thr):
    """Contiguous runs (start, end) where the row profile exceeds `thr`."""
    bands, start = [], None
    for i, v in enumerate(prof):
        if v > thr and start is None:
            start = i
        elif v <= thr and start is not None:
            bands.append((start, i)); start = None
    if start is not None:
        bands.append((start, len(prof)))
    return [b for b in bands if b[1] - b[0] >= 2]


def decide(reads: List[str], need=3, conf=0.75, known=None,
           min_panels=4) -> Optional[str]:
    """Per-panel majority over the approach, gated on agreement.

    '?' entries abstain: each panel is voted over its legible reads only, and
    each panel independently needs `need` legible votes with the winner holding
    >= `conf` of them.

    A panel that fails either gate is published as '?' rather than voiding the
    whole board: only the panel for the letter we are hunting is ever consumed,
    so one shaky panel must not cost us the other five.  That is what lets
    `conf` sit high enough to turn a confidently-wrong panel into an admitted
    unknown.  The board as a whole is still withheld until `min_panels` have
    resolved, so a near-blank read cannot shadow a better one downstream.

    `known` defaults to None, meaning NO pattern filtering - see KNOWN_PATTERNS
    for why filtering is off by default.  Pass a list only when you know the
    world's boards, and note that even then it is a preference, not a filter:
    votes are narrowed only if enough of them match.
    """
    if known:
        matching = [p for p in reads if matches_known(p, known)]
        if len(matching) >= need:
            reads = matching
    if len(reads) < need:
        return None
    out = ''
    for i in range(6):
        votes = [p[i] for p in reads if p[i] != '?']
        if len(votes) < need:
            out += '?'                         # too few legible reads here
            continue
        v, n = Counter(votes).most_common(1)[0]
        if n / float(len(votes)) < conf:
            out += '?'                         # panel disagrees with itself
            continue
        out += v
    return out if (6 - out.count('?')) >= min_panels else None


# ---------------------------------------------------------------------------

class ObjectRecognizer(Node):
    """Reads the sign board and publishes the letter->arrow map."""

    def __init__(self):
        super().__init__('object_recognizer')

        # --- learned reader (world-independent; preferred) ---
        self.declare_parameter('enable_yolo', True)
        self.declare_parameter('yolo_model_path', DEFAULT_MODEL_PATH)
        self.declare_parameter('yolo_conf', 0.25)
        # Arrow boxes smaller than this abstain instead of guessing a direction.
        # Raising it trades recall for safety; see sign_yolo.decode_board.
        self.declare_parameter('yolo_min_arrow_px', MIN_ARROW_PX*1.5)
        # Subsample: run the detector on every Nth frame only.
        #
        # This node shares a machine with Gazebo, and RTF is set by whether the
        # physics loop gets its timeslices.  What competes for those is not the
        # detector's latency but its CPU footprint - see `cv_threads` below.
        # Measured cost of one forward() at 512x512 on this class of machine:
        # ~52 ms wall, ~206 ms of CPU at the 4-thread cap.  The camera is 30 Hz,
        # so every_n is a direct divider on that: 6 gives ~5 Hz and ~1.0
        # core-second per wall second.  At the previous value of 2 (~15 Hz) it
        # was ~7.7 - most of a 12-thread box, spent whether or not a board was
        # anywhere in view.
        #
        # The floor on every_n is the vote layer, not the frame rate: an
        # approach must yield `vote_min_reads` LEGIBLE yolo reads, and legible
        # frames are only the near part of the approach because
        # `yolo_min_arrow_px` abstains on the far ones.  ~5 Hz leaves comfortable
        # margin over the 3 needed; drop to 4 if the reads ever come up thin.
        self.declare_parameter('yolo_every_n', 4)
        # Cap OpenCV's thread pool for this process.  Left at the default,
        # cv2.dnn fans one forward() across every hardware thread and burns
        # ~513 ms of CPU to produce the SAME result in the SAME 52 ms of wall
        # time that 4 threads produce for ~206 ms.  The extra ~300 ms is pure
        # oversubscription, and it is taken directly out of Gazebo's physics
        # loop.  Detections are bit-identical either way, so this costs nothing
        # but the cores it stops stealing.  Below 4 the wall time does start to
        # climb (2 threads: ~90 ms; 1: ~170 ms), so 4 is the knee.
        #
        # Process-global, but the classical readers cost ~0.2 ms/frame and are
        # unaffected.
        self.declare_parameter('cv_threads', 4)
        # --- segmentation (classical readers only) ---
        self.declare_parameter('green_lo', [35, 40, 40])
        self.declare_parameter('green_hi', [95, 255, 255])
        # Only a FALLBACK now: binarize_glyphs derives the cut per crop.
        self.declare_parameter('white_thresh', 140)
        # --- board gates (classical readers only) ---
        self.declare_parameter('min_board_w', 120)     # px; narrower => too far
        self.declare_parameter('center_tol_frac', 0.18)
        # --- geometry ---
        self.declare_parameter('split_ratio', 0.55)    # letters above, arrows below
        self.declare_parameter('up_ratio', 0.90)       # bh/bw above this => UP
        # Pixels of centroid offset needed to call L vs R at small glyph sizes.
        self.declare_parameter('lr_px_margin', 0.6)
        # --- decision layer ---
        self.declare_parameter('vote_conf', 0.75)          # yolo/quad: per-panel majority share
        # Was 0.50 - a bare majority, so two agreeing reads out of three
        # published a direction from the noisiest stream we have.
        self.declare_parameter('vote_conf_fallback', 0.67)
        self.declare_parameter('vote_min_reads', 3)
        # Panels that must resolve before the board is published at all; the
        # rest go out as '?' and are ignored by the controller.
        self.declare_parameter('vote_min_panels', 4)
        # Consecutive evaluations that must agree before publishing.  Without
        # this the first decision to clear the gates wins, and that decision is
        # built from the farthest, smallest, least legible frames of the
        # approach - exactly the ones most likely to be wrong.
        self.declare_parameter('publish_hold', 3)
        self.declare_parameter('approach_gap_sec', 3.0)
        # OFF by default: filtering on a stale board list produces wrong turns,
        # not silence.  See KNOWN_PATTERNS.
        self.declare_parameter('use_known_patterns', False)
        self.declare_parameter('known_patterns', KNOWN_PATTERNS)

        cv_threads = int(self.get_parameter('cv_threads').value)
        if cv_threads > 0:
            cv2.setNumThreads(cv_threads)

        self.bridge = CvBridge()
        self.create_subscription(Image, '/camera/image_raw',
                                 self.camera_image_callback, QOS)
        self.publisher_sign = self.create_publisher(
            String, '/sign_board_detection', QOS_LATCHED)

        self.yolo_reads: List[str] = []
        self.quad_reads: List[str] = []
        self.bbox_reads: List[str] = []
        self.last_seen = None
        self.published = None
        self.pending = None                    # decision awaiting publish_hold
        self.pending_count = 0
        self.frame_i = 0

        self.yolo = None
        if bool(self.get_parameter('enable_yolo').value):
            path = str(self.get_parameter('yolo_model_path').value)
            self.yolo = SignYolo(
                path, float(self.get_parameter('yolo_conf').value),
                min_arrow_px=float(self.get_parameter('yolo_min_arrow_px').value))
            if self.yolo.available:
                self.get_logger().info(f'Sign detector loaded: {path}')
            else:
                self.get_logger().warn(
                    f'Sign detector unavailable ({self.yolo.error}); '
                    'falling back to the classical readers, which assume a '
                    'green board of the stock size.')
                self.yolo = None

        self.get_logger().info(
            'Object Recognizer ready (%s -> quad -> bbox, approach vote); '
            'yolo every %d frames (~%.1f Hz off a 30 Hz camera), '
            'cv2 threads=%d.'
            % ('yolo' if self.yolo else 'no yolo',
               max(int(self.get_parameter('yolo_every_n').value), 1),
               30.0 / max(int(self.get_parameter('yolo_every_n').value), 1),
               cv2.getNumThreads()))

    # ------------------------------------------------------------------
    def camera_image_callback(self, message):
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Failed to convert raw camera image: {e}', throttle_duration_sec=2.0)
            return

        p = lambda n: self.get_parameter(n).value
        now = self.get_clock().now().nanoseconds / 1e9
        if self.last_seen is not None and now - self.last_seen > float(p('approach_gap_sec')):
            self._reset()                      # board left view -> new approach

        self.frame_i += 1
        saw_board = False

        # --- yolo: full frame, no colour, no gates.  Survives a new world. ---
        if self.yolo is not None and self.frame_i % max(int(p('yolo_every_n')), 1) == 0:
            r = self.yolo.read(image)
            if r:
                self.yolo_reads.append(r)
                saw_board = True

        # --- classical: green mask, size gate, centre gate, top-half crop. ---
        roi = image[:image.shape[0] // 2]      # the board is above the horizon
        quad, box = find_board(roi, p('green_lo'), p('green_hi'),
                               int(p('min_board_w')), float(p('center_tol_frac')))
        if quad is not None or box is not None:
            saw_board = True
            wt = int(p('white_thresh')); sr = float(p('split_ratio'))
            lrm = float(p('lr_px_margin'))
            if quad is not None:
                r = read_quad(roi, quad, wt, sr, float(p('up_ratio')), lrm)
                if r:
                    self.quad_reads.append(r)
            if box is not None:
                r = read_bbox(roi, box, wt, sr, lrm)
                if r:
                    self.bbox_reads.append(r)

        if not saw_board:
            return
        self.last_seen = now

        need = int(p('vote_min_reads'))
        known = list(p('known_patterns') or []) if bool(p('use_known_patterns')) else None
        mp = int(p('vote_min_panels'))
        # Streams are tried in order and NEVER pooled: a combined vote mixes the
        # clean stream into the noisy one at the lower threshold, which is a
        # bare majority over a mixed-quality pool and was the least trustworthy
        # path to a decision.  With per-panel '?' a stream that abstains on one
        # panel still delivers the other five, so pooling buys nothing.
        #
        # yolo leads because it is the only reader that does not encode this
        # world build.  quad is the most accurate of the two classical readers
        # but silent on ~half of approaches; bbox is the noisy last resort.
        conf = float(p('vote_conf'))
        for stream, reads, c in (('yolo', self.yolo_reads, conf),
                                 ('quad', self.quad_reads, conf),
                                 ('bbox', self.bbox_reads, float(p('vote_conf_fallback')))):
            decision = decide(reads, need, c, known, mp)
            if decision is not None:
                break
        else:
            return

        # Hysteresis: a decision must survive `publish_hold` consecutive
        # evaluations before it goes out, so the early long-range frames cannot
        # win by arriving first.
        if decision == self.pending:
            self.pending_count += 1
        else:
            self.pending, self.pending_count = decision, 1
        if self.pending_count < int(p('publish_hold')) or decision == self.published:
            return

        prev = self.published
        self.published = decision
        text = ' '.join(f'{k}={v}' for k, v in zip(LETTERS, decision))
        self.publisher_sign.publish(String(data=text))
        self.get_logger().info(
            f'Sign board [{stream}]: {text}' + (f'  (was {prev})' if prev else ''))
        # Diagnostic only, never a filter: a board outside the list we shipped
        # with means the world changed, which is worth seeing in the log.
        if not matches_known(decision):
            self.get_logger().warn(
                f'Board {decision} matches no known pattern - world may differ '
                'from src/dream_world. This is expected to be handled, not fatal.')

    def _reset(self):
        self.yolo_reads.clear()
        self.quad_reads.clear()
        self.bbox_reads.clear()
        self.published = None
        self.pending = None
        self.pending_count = 0


def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
