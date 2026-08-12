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

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import math

import cv2
import numpy as np

# Attempt to import pyzbar and specifically ZBarSymbol to restrict search space
try:
    from pyzbar import pyzbar
    from pyzbar.pyzbar import ZBarSymbol
except ImportError:
    pyzbar = None


# Camera intrinsics (from /camera/camera_info; the model is a perfect pinhole).
FX = 277.19135284
CX = 160.0

# The raw pixel box is published as-is.  Turning it into a range is the
# controller's job (it owns the board-geometry parameters), but the reasoning
# behind publishing the box at all is worth recording here:
#
# Every sign board in every map is the SAME model — a 0.6 x 0.6 m panel whose
# printed symbol measures 0.548 m, centred at z = 0.9 m, with no collision shape
# at all.  So the symbol's size in frame is a genuine range measurement, not an
# assumption about "how big someone printed it": there is exactly one board model
# in dream_world and it does not vary between maps.  Height is preferred over
# width because a vertical extent on a vertical panel is not foreshortened when
# the board is viewed obliquely, which is the normal case on approach.
#
#   bearing_deg - from the symbol's POSITION in frame (an angle, not a size)
#   top_px      - the top edge row.  The boards are mounted above the camera, so
#                 closing in slides the symbol UP and finally clips it out of
#                 frame.  Measured over 14 live approaches: every closest read has
#                 the QR touching row 0 — which the pinhole model puts at
#                 d = 2.27 m, the same distance in every map.
#   w_px, h_px  - the symbol's pixel box, for the range fix.
QR_TOP_CLIP_PX = 3          # top row at or below this counts as clipping the frame


class QRDetector(Node):
    """
    ROS 2 Node that processes raw camera images to scan for QR codes.

    Publishes:
      /qr_detection  std_msgs/String  - the raw payload (unchanged contract)
      /qr_geometry   std_msgs/String  - "payload|bearing_deg|top_px|clipping|w_px|h_px"
                                        The last two fields were appended, so any
                                        older subscriber that splits and reads the
                                        first four still works unchanged.
    """
    def __init__(self):
        super().__init__('qr_detector')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        # Publisher for QR code detection results.
        self.publisher_qr = self.create_publisher(
            String,
            '/qr_detection',
            10)

        # Geometry of the decoded symbol, for proximity judgement by the controller.
        self.publisher_geom = self.create_publisher(
            String,
            '/qr_geometry',
            10)

        # Pre-initialize CLAHE for contrast enhancement in low/varying lighting
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

        # Initialize OpenCV QR detector once to save compute overhead
        # Use QRCodeDetectorAruco if available (OpenCV 4.7+), which has vastly superior robustness to motion blur and distortion
        if hasattr(cv2, 'QRCodeDetectorAruco'):
            self.cv2_detector = cv2.QRCodeDetectorAruco()
            self.get_logger().info("Using OpenCV QRCodeDetectorAruco for enhanced QR detection.")
        else:
            self.cv2_detector = cv2.QRCodeDetector()

        self.get_logger().info("QR Detector Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to detect QR codes."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        # Guard to prevent crash if frame decoding fails
        if image is None:
            return

        qr_data, rect = self.detect_qr_code(image)

        if qr_data is not None:
            # Publish the decoded QR payload
            msg = String()
            msg.data = qr_data
            self.publisher_qr.publish(msg)

            if rect is not None:
                left, top, width, height = rect
                bearing = math.degrees(math.atan2(left + width / 2.0 - CX, FX))
                clipping = 1 if top <= QR_TOP_CLIP_PX else 0
                # payload | bearing(deg, +ve = right of centre) | top row | clipping
                #         | symbol width px | symbol height px
                self.publisher_geom.publish(String(
                    data=f"{qr_data}|{bearing:.1f}|{top:.0f}|{clipping}"
                         f"|{width:.1f}|{height:.1f}"))
                self.get_logger().info(
                    f"QR {qr_data} bearing={bearing:+.1f}d top={top:.0f}px "
                    f"box={width:.0f}x{height:.0f}px "
                    f"{'CLIPPING' if clipping else ''}")
            else:
                self.get_logger().info(f"Published QR Data: {qr_data}")

    def detect_qr_code(self, image):
        """
        Detect and decode QR code in the image.
        Uses Pyzbar on a grayscale image and enhanced deblurring/contrast variations as the primary method.
        Falls back to OpenCV's built-in / ArUco detector across all variations if Pyzbar is unavailable or fails.
        """
        # Pre-process: Convert to grayscale to reduce pixel data footprint
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Build variations to improve robustness against motion blur, low contrast, and scale
        variations = [(gray, 1.0)]

        # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization) - crucial for uneven lighting and low contrast
        try:
            clahe_img = self.clahe.apply(gray)
            variations.append((clahe_img, 1.0))
        except Exception:
            pass

        # 2. Unsharp masking to deblur high-speed motion blur
        try:
            blurred = cv2.GaussianBlur(gray, (0, 0), 3)
            unsharp = cv2.addWeighted(gray, 2.5, blurred, -1.5, 0)
            variations.append((unsharp, 1.0))
        except Exception:
            pass

        # 3. Strong 3x3 sharpening kernel
        try:
            kernel_strong = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            sharpened = cv2.filter2D(gray, -1, kernel_strong)
            variations.append((sharpened, 1.0))
        except Exception:
            pass

        # 4. Otsu's automatic binary thresholding for motion-blurred edge separation
        try:
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variations.append((otsu, 1.0))
        except Exception:
            pass

        # 5. Adaptive threshold with larger block size (31, 5) to preserve QR finder patterns without hollowing
        try:
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
            variations.append((thresh, 1.0))
        except Exception:
            pass

        # 6. Upscaled 1.5x with bicubic interpolation for small/distant QR codes
        try:
            height, width = gray.shape
            scaled_up = cv2.resize(gray, (int(width * 1.5), int(height * 1.5)), interpolation=cv2.INTER_CUBIC)
            variations.append((scaled_up, 1.5))
        except Exception:
            pass

        # 7. Downscaled 0.8x for very close QR codes with long motion-blur streaks
        try:
            height, width = gray.shape
            scaled_down = cv2.resize(gray, (int(width * 0.8), int(height * 0.8)), interpolation=cv2.INTER_AREA)
            variations.append((scaled_down, 0.8))
        except Exception:
            pass

        # --- Method 1: Pyzbar (Primary) ---
        # Variations 6 and 7 are resized, so any box they report is in THEIR pixel
        # scale.  Divide by that scale to bring the box back to camera pixels,
        # otherwise the frame-clipping test would be judged against a stretched
        # image and fire at the wrong distance.
        if pyzbar is not None:
            for var_img, scale in variations:
                try:
                    # Restrict search strictly to QR codes for performance
                    decoded_objects = pyzbar.decode(var_img, symbols=[ZBarSymbol.QRCODE])
                    for obj in decoded_objects:
                        payload = obj.data.decode('utf-8').strip()
                        if payload:
                            r = obj.rect
                            return payload, (r.left / scale, r.top / scale,
                                             r.width / scale, r.height / scale)
                except Exception as e:
                    self.get_logger().debug(f"Pyzbar detection failed on variation: {e}")

        # --- Method 2: OpenCV Built-in / ArUco QR Detector (Fallback) ---
        for var_img, scale in variations:
            try:
                data, bbox, straight_qrcode = self.cv2_detector.detectAndDecode(var_img)
                if bbox is not None and data:
                    payload = data.strip()
                    if payload:
                        pts = np.array(bbox).reshape(-1, 2) / scale
                        x0, y0 = pts[:, 0].min(), pts[:, 1].min()
                        x1, y1 = pts[:, 0].max(), pts[:, 1].max()
                        return payload, (x0, y0, x1 - x0, y1 - y0)
            except Exception as e:
                self.get_logger().debug(f"OpenCV QR Detection failed on variation: {e}")

        return None, None


def main(args=None):
    rclpy.init(args=args)
    node = QRDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
