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

## The solution at a glance

Team Maveric built an autonomous ambulance rover. It looked for the taped road, chose the right branch at each junction, and slowed to stop at the building it was looking for. Think of it as two questions running in parallel. **Where am I going?** The current mission, road signs, and QR codes answer that. **How do I get there from here?** The lane camera, LiDAR, and wheel odometry help decide how much to steer, how fast to go, and when to stop.

```mermaid
flowchart TD
    Target["Mission picks the next building"] --> Turn["Read the sign and pick its arrow"]
    Camera["Camera sees the lane tape"] --> Path["Trace a short path through the lane"]
    Turn --> Path
    Path --> Drive["Choose steering and speed"]
    Sensors["LiDAR measures clearance and odometry tracks movement"] --> Drive
    Drive --> Rover["Drive the rover and read the sensors again"]
    Rover --> Camera
    Rover --> QR["Check the building QR as the rover approaches"]
    QR -->|Target confirmed and zone reached| Stop["Slow down and hold at the building"]
    Stop -->|More deliveries| Target
    Stop -->|Mission complete| Park["Locate the bay and park"]
```

## Watch the physical rover

[![Still from Team Maveric's full rover run](media/rover-run-preview.jpg)](media/rover-run.webm?raw=true)

[Open the full rover run (1:42, 30 fps)](media/rover-run.webm?raw=true). The preview above is a still from the recording. The full clip preserves the original frame cadence and is seekable in a video player.

## Regionals in Gazebo

NXP built a virtual city with bordered roads, junctions, obstacles, patient buildings, real hospitals, and decoy hospitals. The rover had to collect a patient, ask the competition's Municipality Server which hospital to go to, and report delivery from the correct zone. It then repeated the process for the remaining patients. The camera and LiDAR ran in Gazebo, and the navigation and mission logic ran as ROS 2 nodes. [NXP's challenge and scoring](https://github.com/NXP-Robotics/NXP_CUP_INDIA_2026#autonomous-medical-response-challenge-description)

- **Follow the road.** We projected the camera view onto a top-down view of the ground, found the dark road borders, and turned the corridor between them into a curved path for the steering controller. LiDAR helped the rover react to objects the lane camera could see only as interruptions in the road.
- **Route one junction at a time.** Each overhead board maps several building letters to arrows. We detected the sign, straightened its panels in the image, and combined readings across frames. The mission manager picked the arrow for the active destination and sent that turn intent to lane tracking. After the turn, the next board could guide the next junction.
- **Treat pickup and delivery as a sequence.** A QR scan identifies a building. The rover checks it against the target and waits until it reaches the stop zone to report arrival. The regional controller acknowledges server messages, retries a report when an acknowledgment is missing, and can inch forward once if the server rejects its position. An assigned hospital changes the active destination, so the same camera and steering loop can take the rover through the next leg.

[Explore the pre-regional ROS 2 workspace](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/tree/46e42730d2391737cd296e54984e787a9d37a68c)

## Finals on the physical MR-B3RB

![NXP MR-B3RB rover from the official hardware guide](https://396338415-files.gitbook.io/~/files/v0/b/gitbook-x-prod.appspot.com/o/spaces%2FU93yDWZcgjXGgsC1Duqv%2Fuploads%2Fo3TN2fdZQOo3du7bMbD4%2Fimage.png?alt=media&token=2c8e59a8-06fc-4e62-ad61-470cf0ec0a1d)

*The MR-B3RB platform from [NXP's GitBook](https://nxp.gitbook.io/mr-b3rb). The run above shows Team Maveric's rover on the course.*

The same responsibilities carried over to hardware, but the inputs now came from a moving camera, real tape and lighting, a physical LiDAR, and wheel-derived odometry. ROS 2 carried the sensor readings between nodes. The controller published a steering and throttle command to Cerebri, the rover's vehicle-control layer, then used the next sensor readings to correct the next command. [NXP hardware guide](https://nxp.gitbook.io/mr-b3rb) · [Finals brief](https://docs.google.com/document/d/1hkb_IOLPA6_Rq7vYXgcgpfxfOpnzx1sM/edit#heading=h.l9ebrp5qwpbd)

### 1. Read the lane and draw a path

The lane node captures the newest frame and isolates the tape. The final package supports black and red tape and uses local contrast for the black-tape mask. It traces the corridor near-to-far, uses camera calibration to turn image points into ground coordinates, and fits a short Bézier path. Keeping the path local stops a distant corner from pulling the rover off the straight it's still following. At a junction, the selected turn nudges the corridor search toward the right branch. Lane confidence gives the controller a measure of how much road was visible. [Lane perception](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_edge_vectors.py)

### 2. Convert the path into wheel movement

A Stanley-style steering controller combines the error in the rover's heading with how far it is from the center of the path. The speed controller slows for sharper curves, poor lane confidence, or a larger tracking error. The drive loop sends updates at 20 Hz. LiDAR contributes a steering correction around obstacles and a separate front-distance brake check. If the camera stops providing a fresh path, the normal lane-following command goes to zero. The code also contains a bounded reverse-and-turn recovery for getting unstuck. [Steering, speed, and drive loop](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L2985)

### 3. Read the route without reacting to one bad frame

The final sign reader can run the bundled YOLO model via OpenCV and has two classical vision readers that locate a green sign and interpret its panels. Each reader collects its own evidence over time. A candidate direction must persist before the node publishes it. The mission logic takes the arrow for the current target and passes it back to lane tracking. This turns “hospital X is left” into an actual curve through the left branch. [Signboard reader](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_object_recog.py) · [YOLO model reader](src/b3rb_ros_line_follower/b3rb_ros_line_follower/sign_yolo.py)

### 4. Separate recognizing a building from stopping at it

The QR node publishes both the location code and the observed geometry of the marker. A repeated matching code tells the mission which building is ahead. The marker's bearing and apparent size, combined with odometry and nearby LiDAR geometry, help estimate how far the rover still has to travel. The zone controller can reduce to a crawl, then hold the rover at the target. This keeps an early QR read from being mistaken for an arrival. [QR detector](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_qr_detector.py) · [Zone approach and hold](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L2772)

### 5. Leave the lane and park

The camera also detects the cones at the bay. The parking planner combines cone positions with odometry to estimate where the bay is and which way it points. Once the mission enters parking mode, the parking planner takes over steering and speed. It searches for the bay, lines up, turns in, and advances into the final position. [Cone detection and parking planner](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_parking.py)

## Reading the competition archive

The [final ROS 2 package](src/b3rb_ros_line_follower/) includes the model, nodes, launch file and tests. The [regional snapshot](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/tree/46e42730d2391737cd296e54984e787a9d37a68c) contains the Gazebo workspace and the implemented Municipality Server exchange.

The final upload preserves the supplied export. The [controller file](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L1357) has a syntax error where two versions were joined, and the server methods in that export log calls. Running that snapshot requires a clean controller source. The breakdown above follows the implementation visible in the archive, including the zone and parking logic after the splice.
