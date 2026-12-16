# B3RB ROS 2 Hackathon Package (`b3rb_ros_line_follower`)

Welcome to the B3RB Autonomous Buggy Hackathon! This ROS 2 package serves as your starter template for programming a simulated ambulance buggy.

Your goal is to safely navigate a track, avoid static obstacles, identify traffic sign boards, detect patients and hospitals by scanning QR codes, interact with a coordinate server, and park at the final destination.

---

## 1. ROS Node Architecture

Below is the ROS 2 node architecture of the buggy. You are responsible for completing the implementation of these nodes.

![ROS Graph Diagram](ros_graph_diagram.jpg)

### Node Summary Table

| Node Name | Executable Name | Python File | Description |
| :--- | :--- | :--- | :--- |
| `/edge_vectors_publisher` | `vectors` | `b3rb_ros_edge_vectors.py` | Extracts track lane edge vectors from the camera feed. |
| `/line_follower` | `runner` | `b3rb_ros_line_follower.py` | Steers from edge vectors and stops for missing edges, a stop sign, or a nearby obstacle. |
| `/object_recognizer` | `detect` | `b3rb_ros_object_recog.py` | Classifies traffic sign boards using a pre-trained Keras model or OpenCV. |
| `/qr_detector` | `qr_detect` | `b3rb_ros_qr_detector.py` | Scans and decodes QR codes representing patients or hospitals. |

---

## 2. Topic & Message Reference

Below are the ROS 2 topics available in the workspace. Use these to communicate between your nodes and interface with the simulation.

| Topic Name | Message Type | Direction (for `runner`) | Purpose |
| :--- | :--- | :--- | :--- |
| `/camera/image_raw/compressed` | `sensor_msgs/msg/CompressedImage` | Subscribed (by `vectors`, `detect`, `qr_detect`) | Raw compressed video feed from the buggy's front-facing camera. |
| `/scan` | `sensor_msgs/msg/LaserScan` | Subscribed (by `runner`) | 360-degree range measurements from the LIDAR scanner. |
| `/edge_vectors` | `synapse_msgs/msg/EdgeVectors` | Published (by `vectors`), subscribed (by `runner`) | Up to two image-space vectors for the nearest black lane edges. |
| `/sign_board_detection` | `std_msgs/msg/String` | Subscribed (by `runner`) | `STOP` or `STOP_SIGN` stops the rover; other labels clear the stop state. |
| `/cerebri/in/joy` | `sensor_msgs/msg/Joy` | Published (by `runner`) | Manual control inputs (speed and steering) sent to the autopilot. |

### Visual Debugging Topics
*   `/debug_images/thresh_image/compressed` (`sensor_msgs/msg/CompressedImage`): View the detected tape mask.
*   `/debug_images/vector_image/compressed` (`sensor_msgs/msg/CompressedImage`): View the full camera frame with detected edge vectors and the two cyan detection borders.

---

## 3. Detailed Message Formats

### A. Steering & Driving: `sensor_msgs/msg/Joy`
To steer and drive the buggy, publish to `/cerebri/in/joy` with the following configuration:
*   `msg.axes[1]`: Forward/Reverse speed. Range is `[-1.0, 1.0]` (positive is forward, negative is reverse).
*   `msg.axes[3]`: Steering turn angle. Range is `[-1.0, 1.0]` (positive is left steer, negative is right steer).
*   `msg.buttons`: Must be set to `[1, 0, 0, 0, 0, 0, 0, 1]` to enable manual joystick overrides.

### B. Lane edges: `synapse_msgs/msg/EdgeVectors`
*   `vector_count` is 0, 1, or 2. A count of 0 commands a stop.
*   `vector_1` and `vector_2` each contain two pixel coordinates in the full camera image. With two vectors, the controller steers toward their midpoint. With one, it steers from that vector's horizontal slope.

---

## 4. Compilation & Running

Follow these steps to compile and launch the nodes:

1.  **Source ROS 2 and build the workspace**:
    ```bash
    source /opt/ros/jazzy/setup.bash
    colcon build --symlink-install
    source install/setup.bash
    ```
    *Note: Using `--symlink-install` allows you to modify Python scripts in the `src/` directory and see changes take effect immediately without recompiling.*

2.  **Run individual nodes**:
    *   **Lane Vector Extractor**:
        ```bash
        ros2 run b3rb_ros_line_follower vectors
        ```
    *   **Main Runner/Controller**:
        ```bash
        ros2 run b3rb_ros_line_follower runner
        ```
    *   **Sign Board Classifier**:
        ```bash
        ros2 run b3rb_ros_line_follower detect
        ```
    *   **QR Scanner Node**:
        ```bash
        ros2 run b3rb_ros_line_follower qr_detect
        ```

---

## 5. Development Hints & Tasks

1.  **Lane extraction:** The detector thresholds black pixels below grayscale value 25 only between 64% and 82% of the frame height, measured from the top. These limits match the cyan borders in the debug image and can be adjusted with `VECTOR_ROI_TOP_FRACTION` and `VECTOR_ROI_BOTTOM_FRACTION` in `b3rb_ros_edge_vectors.py`. It picks the nearest contour from each image half and publishes its edge vector. Edges entirely outside the band cannot affect steering. Lighting and track appearance may require changing the threshold.
2.  **Lane following:** The runner uses the two-edge midpoint or the single-edge slope to steer. It stops when no edge is visible. It also stops when a valid LIDAR return is within 1.0 m ahead and 0.25 m to either side.
3.  **Mission features:** The supplied controller does not process QR codes, route instructions, server messages, intersections, or parking. The separate `detect` and `qr_detect` executables remain in the package, but mission behavior needs to be added to the runner if required.
