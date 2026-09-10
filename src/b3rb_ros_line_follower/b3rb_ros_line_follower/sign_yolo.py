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
# Learned sign-board reader.  Detects the twelve glyphs on a board - six letters
# and six arrows - and assembles them into the same six-character 'L'/'U'/'R'
# code the classical readers in b3rb_ros_object_recog.py produce, so it drops
# straight into the existing per-approach vote.
#
# This is the only reader that survives a different world build.  It uses no
# green mask, no board-size gate, no centre gate and no top-half crop; it was
# trained with a full hue sweep so board colour carries no information, and it
# pairs each letter to its arrow using ratios measured from the detections
# rather than a fixed panel geometry.  What it does assume is only what the
# competition rules fix: the letters A/B/C and X/Y/Z, three directions, and the
# letter sitting above its arrow.
#
# Inference runs through cv2.dnn, so the node needs no torch, no ultralytics and
# no onnxruntime at runtime - OpenCV is already a dependency of every node here.
# Weights come from tools/train_sign_yolo.py.
# ---------------------------------------------------------------------------

from typing import List, Optional, Tuple

import cv2
import numpy as np

# Class order is fixed by the dataset's data.yaml and must not be reordered:
#   ['A', 'B', 'C', 'Left', 'Right', 'Straight', 'X', 'Y', 'Z']
CLASS_NAMES = ['A', 'B', 'C', 'Left', 'Right', 'Straight', 'X', 'Y', 'Z']
LETTER_OF = {0: 'A', 1: 'B', 2: 'C', 6: 'X', 7: 'Y', 8: 'Z'}
ARROW_OF = {3: 'L', 4: 'R', 5: 'U'}
CANON = 'ABCXYZ'                      # rules-fixed: patients A/B/C, hospitals X/Y/Z

IMG_SIZE = 512                        # the size the model was trained at


def letterbox(frame, size=IMG_SIZE):
    """Fit `frame` into a size x size black canvas, preserving aspect ratio.

    This reproduces the dataset's preprocessing exactly ("Resize to 512x512,
    Fit (black edges)"), which matters more than it looks: the 320x240 camera
    lands as 512x384 with 64 black rows top and bottom, and that 1.6x upscale is
    what turns a ~10 px glyph into the ~16 px the model was trained on.  Feeding
    the raw frame instead would be off-distribution at exactly the small scales
    that decide a turn.

    Returns (canvas, scale, pad_x, pad_y) so boxes can be mapped back.
    """
    h, w = frame.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size, 3), np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def _nms_per_class(boxes, confs, classes, conf_thres, iou_thres):
    """Per-class NMS.  Class-agnostic NMS could suppress a letter in favour of
    the arrow beneath it when a distant board's boxes touch, and losing one half
    of a pair costs the whole panel."""
    keep = []
    for c in set(classes):
        idx = [i for i, k in enumerate(classes) if k == c]
        sub = cv2.dnn.NMSBoxes([boxes[i] for i in idx], [confs[i] for i in idx],
                               conf_thres, iou_thres)
        if len(sub) == 0:
            continue
        keep.extend(idx[int(j)] for j in np.array(sub).flatten())
    return keep


def parse_output(raw, conf_thres=0.25, iou_thres=0.45):
    """Decode a raw YOLOv8 ONNX head into [(cls, conf, x, y, w, h), ...].

    Boxes stay in letterboxed pixel space; the caller never needs original-frame
    coordinates because every downstream test is a ratio.
    """
    pred = raw[0] if raw.ndim == 3 else raw
    # The head is (4 + nc, N); some exporters transpose it.  Pick the axis that
    # matches the class count rather than trusting the shape.
    if pred.shape[0] != 4 + len(CLASS_NAMES):
        pred = pred.T
    pred = pred.T                                   # -> (N, 4 + nc)
    scores = pred[:, 4:]
    classes = scores.argmax(1)
    confs = scores.max(1)
    sel = confs >= conf_thres
    if not sel.any():
        return []
    xywh, classes, confs = pred[sel, :4], classes[sel], confs[sel]
    # cx,cy,w,h -> x,y,w,h for NMSBoxes
    boxes = [[float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)]
             for cx, cy, bw, bh in xywh]
    confs = [float(c) for c in confs]
    classes = [int(c) for c in classes]
    keep = _nms_per_class(boxes, confs, classes, conf_thres, iou_thres)
    return [(classes[i], confs[i], *boxes[i]) for i in keep]


MIN_ARROW_PX = 13.0     # see decode_board; 13 is where the world-variant test passes


def decode_board(dets, dx_max=0.8, dy_max=3.0, min_legible=3,
                 min_arrow_px=MIN_ARROW_PX):
    """Assemble detections into a six-character 'L'/'U'/'R' code over ABCXYZ.

    Panels that cannot be resolved become '?', which the vote layer and the
    controller both already treat as "no information" rather than an error.

    Three gates, all cheap and all worth their false negatives:
      - a letter seen twice keeps only its most confident box;
      - the letters must run left-to-right in ABCXYZ order.  A frame whose
        letters are out of order is a misdetection, not a board, and dropping it
        is far cheaper than voting on it;
      - `min_arrow_px` drops arrow boxes too small to carry a direction.

    Sizes are in letterboxed pixels (1.6x the camera at 320x240).

    On the size gate, which is the one number here bought with measurements.
    On synthetic boards (tools/world_variant_check.py) every misread sat at the
    single farthest board size and was an UP arrow called L or R: at ~7 camera
    pixels the shaft and head merge into a blob with no reliable aspect.  Not
    one was L called as R, at any size or on any variant.  Sweeping the gate:

        gate   real test split          synthetic variants
         0     95.3% ok / 0.58% wrong   74 misreads
        11     93.3% ok / 0.58% wrong    4 misreads
        13     87.3% ok / 0.35% wrong    0 misreads

    13 costs six points of per-frame recall and buys the zero.  That trade is
    right here: the vote layer needs three reads out of an approach that lasts
    seconds at 30 Hz, so abstaining on the farthest frames only locks the board
    slightly later, while a wrong arrow sends the rover to the wrong hospital
    and, being deterministic, can loop it.

    Returns the code, or None if the frame yielded too little to be worth a vote.
    """
    letters, arrows = {}, []
    for cls, conf, x, y, w, h in dets:
        if cls in LETTER_OF:
            name = LETTER_OF[cls]
            if name not in letters or conf > letters[name][0]:
                letters[name] = (conf, x + w / 2.0, y + h / 2.0, w, h)
        elif cls in ARROW_OF:
            if max(w, h) < min_arrow_px:
                continue                       # too far to call a direction
            arrows.append((ARROW_OF[cls], x + w / 2.0, y + h / 2.0))
    if not letters:
        return None

    seen = sorted(letters.items(), key=lambda kv: kv[1][1])   # by centre x
    order = [name for name, _ in seen]
    it = iter(CANON)
    if not all(c in it for c in order):
        return None                                # not a left-to-right board

    code = ''
    for want in CANON:
        info = letters.get(want)
        if info is None:
            code += '?'
            continue
        _, lx, ly, lw, lh = info
        cands = [(abs(ax - lx), a) for a, ax, ay in arrows
                 if abs(ax - lx) < dx_max * lw and 0 < (ay - ly) < dy_max * lh]
        code += min(cands)[1] if cands else '?'
    return code if (6 - code.count('?')) >= min_legible else None


class SignYolo:
    """Thin cv2.dnn wrapper.  Never raises on a missing or broken model file:
    `available` goes False and the node falls back to the classical readers."""

    def __init__(self, model_path, conf_thres=0.25, iou_thres=0.45,
                 size=IMG_SIZE, min_arrow_px=MIN_ARROW_PX):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.size = size
        self.min_arrow_px = min_arrow_px
        self.error: Optional[str] = None
        self.net = None
        try:
            self.net = cv2.dnn.readNetFromONNX(model_path)
        except Exception as exc:                   # noqa: BLE001 - degrade, never crash
            self.error = f'{type(exc).__name__}: {exc}'

    @property
    def available(self) -> bool:
        return self.net is not None

    def detect(self, frame) -> List[Tuple]:
        if self.net is None:
            return []
        canvas, _, _, _ = letterbox(frame, self.size)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.size, self.size),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        return parse_output(self.net.forward(), self.conf_thres, self.iou_thres)

    def read(self, frame) -> Optional[str]:
        """Full frame -> six-character code, or None."""
        if self.net is None:
            return None
        return decode_board(self.detect(frame), min_arrow_px=self.min_arrow_px)
