# Team Maveric | NXP 2026 Autonomous Rover

**Bengaluru regional winner · 5th place nationally · AI Arjuna Award**

Team Maveric competed in NXP Cup India 2026, which drew **4,800+ teams** and **10,000+ participants**, according to the team's figures.

Team Maveric developed a ROS 2 autonomy stack for NXP's MR-B3RB. The competition course modeled an ambulance mission. The rover followed taped lanes, read directional signs at junctions, used QR markers to identify patient and hospital zones, and had a bonus parking routine.

## Results and announcements

| Stage | Team Maveric's result | NXP announcement | Code |
| --- | --- | --- | --- |
| Bengaluru Regional Finale | **Regional Winner Award** · IIIT Bangalore · August 24, 2026 | [Regional winners](https://www.linkedin.com/posts/nxp-cup-india-2026-ugcPost-7500927056592097280-h_2F/) | [Pre-regional workspace and history](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/tree/46e42730d2391737cd296e54984e787a9d37a68c) |
| National Grand Finale | **5th place All India** and **AI Arjuna Award** | [Finals winners](https://www.linkedin.com/posts/nxpcupindia-autonomoussystems-engineeringexcellence-share-7528711504070606848-mNHU/) | [Final physical-rover package](src/b3rb_ros_line_follower/) |

![Team Maveric accepting the Regional Winner Award at IIIT Bangalore](media/regional-winner.jpg)

*Team Maveric at the Bengaluru Regional Finale, August 24, 2026.*

## Watch the physical rover

[![Team Maveric's physical MR-B3RB on the course. Click to watch the run.](media/rover-run-preview.jpg)](media/rover-run.webm?raw=true)

[Watch the rover run](media/rover-run.webm?raw=true) · 1 min 42 sec

## Aditya Sinha's contributions

Aditya's pre-regional commits cover the [mission state machine and junction turns](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/commit/fd65fef), the [signboard reader and approach voting](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/commit/92fd14d), and the [LiDAR zone-stop logic](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/commit/7be0ed1). The results above are Team Maveric's competition results.

## The MR-B3RB platform

![NXP MR-B3RB reference rover](https://www.nxp.com/assets/images/en/dev-board-image/MR-BUGGY3-ROVER1.jpg)

*Platform reference image from NXP. [Hardware guide and more photos](https://nxp.gitbook.io/mr-b3rb) · [NXP product page](https://www.nxp.com/design/design-center/development-boards-and-designs/MR-BUGGY3)*

The rover combines camera images, a 2D LiDAR scan, and vehicle odometry. The autonomy nodes run in ROS 2. The line follower sends steering and throttle commands to Cerebri, the vehicle-control layer, and receives odometry back from it.

## How it works

```mermaid
flowchart LR
    Camera["Camera and calibration"] --> Lane["Lane and cone perception"]
    Camera --> Signs["Signboard recognition"]
    Camera --> QR["QR decoding and geometry"]
    Lane -->|Bézier path and lane confidence| Runner["Line follower and mission logic"]
    Lane -->|Parking cones| Runner
    Signs -->|Destination-to-arrow map| Runner
    QR -->|Location and marker geometry| Runner
    Lidar["2D LiDAR"] --> Runner
    Runner -->|Turn intent| Lane
    Runner -->|Steering and throttle| Cerebri["Cerebri vehicle control"]
    Cerebri -->|Odometry| Runner
```

### 1. Turn camera frames into a local path

The lane node decodes the compressed camera stream and uses camera calibration and ground projection to estimate where tape edges sit relative to the rover. It builds a tape mask, tracks the visible corridor from near to far, and fits a short centerline. It publishes a Bézier trajectory, confidence based on the visible lane span, and an intersection flag. The short horizon keeps a distant bend from pulling the rover off its current line. At an open junction, a turn intent biases the corridor toward the selected branch. [Lane perception](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_edge_vectors.py)

### 2. Read signs and choose the branch

The sign node reads the full frame with a bundled YOLO ONNX model through OpenCV DNN. Two classical-vision readers also look for a green board and classify its glyphs from a perspective-corrected crop or a bounding box. Each reader votes across frames independently. A decision needs to persist before publication, which limits how much a brief or distant misread can affect steering. The mission manager looks up its current destination in the resulting letter-to-arrow map and publishes left, right, or straight to the lane node. [Sign recognition](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_object_recog.py) · [ONNX reader](src/b3rb_ros_line_follower/b3rb_ros_line_follower/sign_yolo.py)

### 3. Convert the path into steering and throttle

The controller smooths and samples the Bézier path, then estimates heading, curvature and lateral error at a lookahead point. A Stanley-style controller combines heading and cross-track error to command steering. Speed adapts to curvature, lane confidence and tracking error. LiDAR provides both an obstacle repulsion term and a separate front-distance brake and stop check. The command timer runs at 20 Hz and stops commanding normal forward motion if the path goes stale. Cerebri receives the final commands on the joystick topic. [Controller](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py)

### 4. Identify destinations and stop in the right zone

The QR node publishes the decoded location and image geometry separately. The mission logic checks the observed marker against the active target and requires repeated readings before accepting it. The zone logic uses the marker's position and size, odometry, and nearby LiDAR geometry to estimate where to slow and hold. This separates identifying the right building from stopping at the right point. The archived controller has patient, hospital, and parking states and contains the intended acknowledgment and retry logic. Its server I/O methods are stubs, so the archive does not independently reproduce the competition-server exchange. [QR detector](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_qr_detector.py) · [Mission manager](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L1820)

### 5. Hand off to parking

The camera pipeline also detects bay marker cones. The parking planner uses cone positions and odometry to estimate the bay axis and approach geometry. When the mission enters its parking phase, the planner takes over steering and throttle for the approach, turn-in and final positioning. [Parking planner](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_parking.py)

## ROS 2 interfaces and entry points

| Executable | Input and output |
| --- | --- |
| `vectors` | Reads compressed camera images, camera calibration, and `/turn_intent`. Publishes `/bezier_trajectory`, `/lane_confidence`, `/intersection_detected`, `/lane_edges`, and `/parking_cones`. |
| `detect` | Reads camera images and publishes a latched destination-to-arrow map on `/sign_board_detection`. |
| `qr_detect` | Reads camera images and publishes `/qr_detection` and `/qr_geometry`. |
| `runner` | Combines perception with `/scan` and `/cerebri/out/odometry`. Publishes `/cerebri/in/joy`, `/turn_intent`, and controller telemetry, including speed, curvature and front distance. |

The [launch file](src/b3rb_ros_line_follower/launch/run_b3rb.launch.py) starts sign and QR recognition first, lane perception next, and the runner last. The [workspace](src/) contains the ROS message definitions and supporting B3RB simulation packages from the earlier stage. The physical package includes the [sign model](src/b3rb_ros_line_follower/b3rb_ros_line_follower/models/sign_yolo.onnx) and [tests](src/b3rb_ros_line_follower/test/).

## Archive and reproduction

The import preserves the final package's source, model, launch files, and tests. Generated build output, logs, and caches were excluded. The package-level README was included with the archive and still describes an older starter workflow.

The archived controller has a [syntax error where two source versions were joined](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L1357). The supplied controller is preserved as evidence of what was in the export. The control flow above describes the implementation visible in the source, including the zone and parking code after the splice. The controller requires a clean source copy before it can be run. The supplied tests require the workspace's generated `synapse_msgs` Python interfaces.
