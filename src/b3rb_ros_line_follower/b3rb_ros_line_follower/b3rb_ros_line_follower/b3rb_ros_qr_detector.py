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
import cv2
import numpy as np

# Attempt to import pyzbar and specifically ZBarSymbol to restrict search space
try:
    from pyzbar import pyzbar
    from pyzbar.pyzbar import ZBarSymbol
except ImportError:
    pyzbar = None


class QRDetector(Node):
    """
    ROS 2 Node that processes raw camera images to scan for QR codes.
    It publishes the detected QR code payload on the `/qr_detection` topic.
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

        qr_data = self.detect_qr_code(image)

        if qr_data is not None:
            # Publish the decoded QR payload
            msg = String()
            msg.data = qr_data
            self.publisher_qr.publish(msg)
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
        variations = [gray]

        # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization) - crucial for uneven lighting and low contrast
        try:
            clahe_img = self.clahe.apply(gray)
            variations.append(clahe_img)
        except Exception:
            pass

        # 2. Unsharp masking to deblur high-speed motion blur
        try:
            blurred = cv2.GaussianBlur(gray, (0, 0), 3)
            unsharp = cv2.addWeighted(gray, 2.5, blurred, -1.5, 0)
            variations.append(unsharp)
        except Exception:
            pass

        # 3. Strong 3x3 sharpening kernel
        try:
            kernel_strong = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            sharpened = cv2.filter2D(gray, -1, kernel_strong)
            variations.append(sharpened)
        except Exception:
            pass

        # 4. Otsu's automatic binary thresholding for motion-blurred edge separation
        try:
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variations.append(otsu)
        except Exception:
            pass

        # 5. Adaptive threshold with larger block size (31, 5) to preserve QR finder patterns without hollowing
        try:
            thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
            variations.append(thresh)
        except Exception:
            pass

        # 6. Upscaled 1.5x with bicubic interpolation for small/distant QR codes
        try:
            height, width = gray.shape
            scaled_up = cv2.resize(gray, (int(width * 1.5), int(height * 1.5)), interpolation=cv2.INTER_CUBIC)
            variations.append(scaled_up)
        except Exception:
            pass

        # 7. Downscaled 0.8x for very close QR codes with long motion-blur streaks
        try:
            height, width = gray.shape
            scaled_down = cv2.resize(gray, (int(width * 0.8), int(height * 0.8)), interpolation=cv2.INTER_AREA)
            variations.append(scaled_down)
        except Exception:
            pass

        # --- Method 1: Pyzbar (Primary) ---
        if pyzbar is not None:
            for var_img in variations:
                try:
                    # Restrict search strictly to QR codes for performance
                    decoded_objects = pyzbar.decode(var_img, symbols=[ZBarSymbol.QRCODE])
                    for obj in decoded_objects:
                        payload = obj.data.decode('utf-8').strip()
                        if payload:
                            return payload
                except Exception as e:
                    self.get_logger().debug(f"Pyzbar detection failed on variation: {e}")

        # --- Method 2: OpenCV Built-in / ArUco QR Detector (Fallback) ---
        for var_img in variations:
            try:
                data, bbox, straight_qrcode = self.cv2_detector.detectAndDecode(var_img)
                if bbox is not None and data:
                    payload = data.strip()
                    if payload:
                        return payload
            except Exception as e:
                self.get_logger().debug(f"OpenCV QR Detection failed on variation: {e}")

        return None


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