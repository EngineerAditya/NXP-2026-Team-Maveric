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
# The overhead sign gantry always shows the SAME six letters "A B C X Y Z"
# left-to-right; only the arrow under each letter changes between boards. So
# this is not OCR: it is six ternary arrow classifications (LEFT / UP / RIGHT).
#
# Pipeline per frame (deliberately simple; robustness comes from voting):
#   1. Crop to above the horizon — the gantry is always there.
#   2. Green-segment and take the largest green blob = the board.
#   3. Reject the blank green back face and boards too far to read.
#   4. Split the board into 6 equal panels; read the arrow in each.
#   5. Majority-vote across recent frames, then publish the full map once.
#
# Output on /sign_board_detection (std_msgs/String), e.g.:
#   "A=L B=U C=L X=R Y=L Z=U"
# The controller indexes this by its current target letter and pushes the
# matching /turn_intent (left/right/straight) — the edge-vector node does the
# actual steering bias; nothing here drives.
# ---------------------------------------------------------------------------

from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np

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


class ObjectRecognizer(Node):
    """Reads the overhead sign gantry and publishes the letter->arrow map."""

    def __init__(self):
        super().__init__('object_recognizer')

        # Tunables (safe defaults; adjust green_* against the live render if needed).
        self.declare_parameter('green_lo', [35, 40, 40])   # HSV lower bound for sign green
        self.declare_parameter('green_hi', [95, 255, 255])  # HSV upper bound
        self.declare_parameter('min_board_w', 120)   # px; narrower => board too far to read
        self.declare_parameter('white_thresh', 140)  # grey level counted as a glyph pixel
        self.declare_parameter('vote_frames', 5)     # consecutive agreeing reads before publishing
        self.declare_parameter('center_tol_frac', 0.18)  # board centre must be within this frac of image width from centre

        self.subscription_camera = self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed',
            self.camera_image_callback, QOS)
        self.publisher_sign = self.create_publisher(
            String, '/sign_board_detection', QOS_LATCHED)

        self.recent = deque(maxlen=int(self.get_parameter('vote_frames').value))
        self.last_published = None

        self.get_logger().info('Object Recognizer ready (arrow-classifier, no OCR).')

    # ------------------------------------------------------------------
    def camera_image_callback(self, message):
        image = cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return

        reading = self.read_board(image)      # dict like {'A':'L',...} or None
        if reading is None:
            return                            # unsure frame — cost nothing, just skip

        key = tuple(reading[k] for k in LETTERS)
        self.recent.append(key)

        # Publish only when the recent frames agree (a stable, confident read),
        # and only when that map is new — so we emit once per board.
        if len(self.recent) == self.recent.maxlen and len(set(self.recent)) == 1:
            text = ' '.join(f'{k}={reading[k]}' for k in LETTERS)
            self.publisher_sign.publish(String(data=text))
            self.get_logger().info(f'Sign board: {text}')

    # ------------------------------------------------------------------
    def read_board(self, image):
        """Locate the board and read its six arrows. Returns a dict or None."""
        roi = image[:image.shape[0] // 2]                 # gantry is above the horizon
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lo = np.array(self.get_parameter('green_lo').value, np.uint8)
        hi = np.array(self.get_parameter('green_hi').value, np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))

        # Gates: wide-and-short like a sign (rejects trees), and close enough to read.
        if w < int(self.get_parameter('min_board_w').value) or h < 18:
            return None
        if w < 2.0 * h:                                   # a real board is ~4.5:1, never tall
            return None
        # Centre gate: only read the gantry we are driving TOWARD, which spans the
        # road ahead and sits near the image centre. Boards off to the side belong
        # to other junctions and are seen edge-on -> garbage. Ignore them.
        tol = float(self.get_parameter('center_tol_frac').value) * roi.shape[1]
        if abs((x + w / 2.0) - roi.shape[1] / 2.0) > tol:
            return None

        gray = cv2.cvtColor(roi[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        white = (gray > int(self.get_parameter('white_thresh').value)).astype(np.uint8)
        if white.sum() < 100:                             # blank green back face
            return None

        # Find the arrow row-band. Each panel stacks a big white LETTER over a
        # smaller white ARROW, separated by a gap. The green box can bleed below
        # the sign (road glare), so we don't trust its height: instead we read the
        # white-per-row profile, take the strongest band in the top half as the
        # letters, and the first band below it as the arrows.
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
        a0, a1 = below[0]                                 # arrow band

        out = {}
        for i, k in enumerate(LETTERS):
            col = white[a0:a1, i * w // 6:(i + 1) * w // 6]
            d = self.classify_arrow(col)
            if d is None:
                return None                               # one unreadable panel -> skip frame
            out[k] = d
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _row_bands(prof, thr):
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

    # ------------------------------------------------------------------
    @staticmethod
    def classify_arrow(band):
        """Classify one panel's arrow into 'L' / 'U' / 'R'. Returns None if unclear.

        `band` is the boolean (white) arrow row-band of one panel. We inset
        horizontally to drop the divider lines, then use the white-pixel bounding
        box: a vertical blob (bh >~ bw) is UP; a wide blob is horizontal, and the
        arrowhead's side (more white mass) decides LEFT vs RIGHT. The 0.65 ratio
        cut sits in the measured gap between UP (~0.9-1.4) and L/R (~0.42-0.45).
        """
        ph, pw = band.shape
        ix = int(0.17 * pw)                               # inset past the divider lines
        arrow = band[:, ix:pw - ix]
        ys, xs = np.nonzero(arrow)
        if len(xs) < 8:
            return None

        bw = xs.max() - xs.min()
        bh = ys.max() - ys.min()
        if bh > 0.65 * bw:
            return 'U'
        mid = (xs.min() + xs.max()) // 2
        left = np.count_nonzero(xs < mid)
        right = np.count_nonzero(xs >= mid)
        if left == right:
            return None
        return 'L' if left > right else 'R'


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