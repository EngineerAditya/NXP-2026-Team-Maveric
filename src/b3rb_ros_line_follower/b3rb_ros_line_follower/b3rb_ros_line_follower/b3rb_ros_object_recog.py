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
# Two independent readers run per frame:
#   quad - segment green, take the board's quadrilateral, slice it into 6 columns
#          by interpolating the corners, rectify each arrow cell.  Correct under
#          tilt/perspective, where an axis-aligned box fails.  Never produced a
#          wrong decision in testing, but is silent on ~half of approaches.
#   bbox - the original axis-aligned box + row-profile band split.  Noisier per
#          frame but far higher recall.  Used only when quad stays silent.
#
# A decision is emitted only when every panel's majority holds >= vote_conf of
# the votes.  Below that the node stays silent: no reading at a junction is
# recoverable, a wrong one sends the rover to the wrong hospital.
#
# Output on /sign_board_detection (std_msgs/String):
#   "A=L B=U C=L X=R Y=L Z=U"
# ---------------------------------------------------------------------------

from collections import Counter, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String

QOS = 10
LETTERS = 'ABCXYZ'


class ObjectRecognizer(Node):
    """Reads the sign board and publishes the letter->arrow map."""

    def __init__(self):
        super().__init__('object_recognizer')

        # --- segmentation ---
        self.declare_parameter('green_lo', [35, 40, 40])
        self.declare_parameter('green_hi', [95, 255, 255])
        self.declare_parameter('white_thresh', 140)
        # --- board gates ---
        self.declare_parameter('min_board_w', 120)     # px; narrower => too far
        self.declare_parameter('center_tol_frac', 0.18)
        # --- geometry ---
        self.declare_parameter('split_ratio', 0.55)    # letters above, arrows below
        self.declare_parameter('up_ratio', 0.90)       # bh/bw above this => UP
        # --- decision layer ---
        self.declare_parameter('vote_conf', 0.60)          # quad stream: per-panel majority share
        self.declare_parameter('vote_conf_fallback', 0.50)  # bbox stream is noisier per frame
        self.declare_parameter('vote_min_reads', 3)
        self.declare_parameter('approach_gap_sec', 3.0)
        # Known board patterns, in LETTERS order.  Only 10 of the 3^6 = 729
        # possible maps are real boards, so a read matching none of them is
        # provably wrong.  Used as a PREFERENCE, not a filter: if at least
        # vote_min_reads of the votes match a known board those votes are used,
        # otherwise every vote counts.  A world with different boards therefore
        # degrades to plain voting instead of going silent.  Clear the list to
        # disable.
        self.declare_parameter('known_patterns', [
            'LULRLU', 'URUULR', 'RURLUR', 'RLUURL', 'LRRLLR',
            'RLLLRL', 'RRLRRL', 'RRLRRR', 'LLRLLL', 'RLRRRL'])

        self.create_subscription(CompressedImage, '/camera/image_raw/compressed',
                                 self.camera_image_callback, QOS)
        self.publisher_sign = self.create_publisher(String, '/sign_board_detection', QOS)
        # Per-frame "is a board in view".  The map above is published once per
        # approach, so it cannot tell the controller WHEN the board leaves the
        # frame - and that moment is what marks arrival at the junction.
        self.publisher_visible = self.create_publisher(Bool, '/sign_board_visible', QOS)

        self.quad_reads: List[str] = []
        self.bbox_reads: List[str] = []
        self.last_seen = None
        self.published = None

        self.get_logger().info('Object Recognizer ready (quad slicing + approach vote).')

    # ------------------------------------------------------------------
    def camera_image_callback(self, message):
        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return

        now = self.get_clock().now().nanoseconds / 1e9
        gap = self.get_parameter('approach_gap_sec').value
        if self.last_seen is not None and now - self.last_seen > gap:
            self._reset()                      # board left view -> new approach

        roi = image[:image.shape[0] // 2]      # the board is above the horizon
        quad, box = self._find_board(roi)
        seen = (quad is not None) or (box is not None)
        self.publisher_visible.publish(Bool(data=seen))
        if not seen:
            return
        self.last_seen = now

        if quad is not None:
            r = self._read_quad(roi, quad)
            if r:
                self.quad_reads.append(r)
        if box is not None:
            r = self._read_bbox(roi, box)
            if r:
                self.bbox_reads.append(r)

        decision = (self._decide(self.quad_reads) or
                    self._decide(self.bbox_reads,
                                 float(self.get_parameter('vote_conf_fallback').value)))
        if decision and decision != self.published:
            self.published = decision
            text = ' '.join(f'{k}={v}' for k, v in zip(LETTERS, decision))
            self.publisher_sign.publish(String(data=text))
            self.get_logger().info(f'Sign board: {text}')

    def _reset(self):
        self.quad_reads.clear()
        self.bbox_reads.clear()
        self.published = None

    # ------------------------------------------------------------------
    def _find_board(self, roi) -> Tuple[Optional[np.ndarray], Optional[tuple]]:
        """Return (ordered quad, bounding box) of the board, either may be None."""
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lo = np.array(self.get_parameter('green_lo').value, np.uint8)
        hi = np.array(self.get_parameter('green_hi').value, np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, None
        big = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(big)
        if w < int(self.get_parameter('min_board_w').value) or h < 18:
            return None, None
        if w < 2.0 * h:                        # a board is wide and short
            return None, None
        tol = float(self.get_parameter('center_tol_frac').value) * roi.shape[1]
        if abs((x + w / 2.0) - roi.shape[1] / 2.0) > tol:
            return None, None                  # not the board we are driving at

        peri = cv2.arcLength(big, True)
        ap = cv2.approxPolyDP(big, 0.02 * peri, True)
        pts = (ap.reshape(4, 2).astype('float32') if len(ap) == 4
               else cv2.boxPoints(cv2.minAreaRect(big)).astype('float32'))
        return self._order_points(pts), (x, y, w, h)

    @staticmethod
    def _order_points(pts):
        r = np.zeros((4, 2), 'float32')
        s = pts.sum(axis=1); r[0] = pts[np.argmin(s)]; r[2] = pts[np.argmax(s)]
        d = np.diff(pts, axis=1); r[1] = pts[np.argmin(d)]; r[3] = pts[np.argmax(d)]
        return r

    # ------------------------------------------------------------------
    def _read_quad(self, roi, quad) -> Optional[str]:
        """Slice the board quad into 6 arrow cells and classify each."""
        tl, tr, br, bl = quad
        s = float(self.get_parameter('split_ratio').value)
        out = ''
        for i in range(6):
            a0, a1 = i / 6.0, (i + 1) / 6.0
            ctl = tl + (tr - tl) * a0; ctr = tl + (tr - tl) * a1
            cbl = bl + (br - bl) * a0; cbr = bl + (br - bl) * a1
            ml = ctl + (cbl - ctl) * s; mr = ctr + (cbr - ctr) * s
            src = np.array([ml, mr, cbr, cbl], 'float32')
            dst = np.array([[0, 0], [63, 0], [63, 47], [0, 47]], 'float32')
            cell = cv2.warpPerspective(roi, cv2.getPerspectiveTransform(src, dst), (64, 48))
            d = self._classify_cell(cell)
            if d is None:
                return None
            out += d
        return out

    def _classify_cell(self, cell) -> Optional[str]:
        """Classify one rectified arrow cell.

        The white panel dividers run the full height of the cell and would
        dominate the glyph's bounding box, so components touching the top or
        bottom edge are dropped first.  Left/right touching components are KEPT:
        a wide L/R arrow legitimately reaches the cell edge, and dropping those
        was measured to delete the arrow itself on the narrower Raceway_1 boards.
        """
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        thr = int(self.get_parameter('white_thresh').value)
        _, th = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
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
        if float(bh) / float(bw) > float(self.get_parameter('up_ratio').value):
            return 'U'
        # Horizontal arrow: the head carries more mass than the shaft.  Split at
        # the GLYPH's own midpoint - splitting at the cell centre swaps L and R
        # whenever the arrow sits off-centre in its cell.
        gm = np.zeros_like(clean)
        cv2.drawContours(gm, [g], -1, 255, -1)
        mid = x + bw // 2
        left = int(np.sum(gm[:, :mid])); right = int(np.sum(gm[:, mid:]))
        if left == right:
            return None
        return 'L' if left > right else 'R'

    # ------------------------------------------------------------------
    def _read_bbox(self, roi, box) -> Optional[str]:
        """Axis-aligned fallback: row-profile band split inside the board box."""
        x, y, w, h = box
        gray = cv2.cvtColor(roi[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        white = (gray > int(self.get_parameter('white_thresh').value)).astype(np.uint8)
        if white.sum() < 100:
            return None                        # blank back face
        prof = white.sum(1).astype(int)
        thr = max(int(1.8 * np.percentile(prof, 25)), 15)
        bands = self._row_bands(prof, thr)
        tops = [b for b in bands if (b[0] + b[1]) / 2 < 0.5 * h]
        if not tops:
            return None
        letters = max(tops, key=lambda b: prof[b[0]:b[1]].sum())
        below = [b for b in bands if b[0] >= letters[1]]
        if not below:
            return None
        a0, a1 = below[0]
        out = ''
        for i in range(6):
            d = self._classify_band(white[a0:a1, i * w // 6:(i + 1) * w // 6])
            if d is None:
                return None
            out += d
        return out

    @staticmethod
    def _row_bands(prof, thr):
        bands, start = [], None
        for i, v in enumerate(prof):
            if v > thr and start is None:
                start = i
            elif v <= thr and start is not None:
                bands.append((start, i)); start = None
        if start is not None:
            bands.append((start, len(prof)))
        return [b for b in bands if b[1] - b[0] >= 2]

    @staticmethod
    def _classify_band(band):
        ph, pw = band.shape
        ix = int(0.17 * pw)
        ys, xs = np.nonzero(band[:, ix:pw - ix])
        if len(xs) < 8:
            return None
        bw = xs.max() - xs.min(); bh = ys.max() - ys.min()
        if bh > 0.65 * bw:
            return 'U'
        mid = (xs.min() + xs.max()) // 2
        l = np.count_nonzero(xs < mid); r = np.count_nonzero(xs >= mid)
        if l == r:
            return None
        return 'L' if l > r else 'R'

    # ------------------------------------------------------------------
    def _decide(self, reads: List[str], conf: Optional[float] = None) -> Optional[str]:
        """Per-panel majority over the approach, gated on agreement."""
        need = int(self.get_parameter('vote_min_reads').value)
        if conf is None:
            conf = float(self.get_parameter('vote_conf').value)
        known = list(self.get_parameter('known_patterns').value or [])
        if known:
            matching = [p for p in reads if p in known]
            if len(matching) >= need:
                reads = matching        # prefer votes that are a real board
        if len(reads) < need:
            return None
        out = ''
        for i in range(6):
            c = Counter(p[i] for p in reads)
            v, n = c.most_common(1)[0]
            if n / float(len(reads)) < conf:
                return None
            out += v
        return out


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
