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

![Short loop of Team Maveric's MR-B3RB following the taped course](media/rover-run-preview.gif)

[Watch the full rover run (1:42)](media/rover-run.webm?raw=true)

## What I worked on

I'm Aditya Sinha, part of **Team Maveric**. My regional commits show three pieces I worked on:

- **Mission sequencing and junction turns.** I added the logic that tracks which building the rover is looking for, handles the server handshake, and uses the current destination's arrow to choose a turn. [Mission and junction commit](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/commit/fd65fef)
- **Reading signboards.** I updated the reader to separate the panels on a sign and vote across several camera frames before accepting a direction. [Signboard commit](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/commit/92fd14d)
- **Stopping at a building.** I iterated on how the rover uses LiDAR to recognize a stop zone and estimate the road width when the lane reading drops out. [LiDAR zone-stop commit](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/commit/7be0ed1)

## Regionals in Gazebo

NXP set up a virtual city with black-bordered roads, crossroads, obstacles, and buildings with QR codes. Our simulated rover played the role of an ambulance. It had to find a patient, tell the competition's Municipality Server when it reached the pickup zone, and use the server's hospital assignment to choose where to go next. Two decoy hospitals made it important to verify the QR before reporting a delivery. After the deliveries, parking was a bonus. [NXP's regional challenge and scoring](https://github.com/NXP-Robotics/NXP_CUP_INDIA_2026#autonomous-medical-response-challenge-description)

Here's what a leg of the mission looked like in Team Maveric's regional code:

1. **Find the road.** Use the camera to look down at the road, pick out the dark lane borders, and trace a short path between them. The steering controller follows that path and LiDAR checks for obstacles.
2. **Pick a turn.** Each signboard lists arrows for several destinations. The rover reads the board over several frames, looks up the arrow for the building it's currently seeking, and uses it to guide the lane tracker through the junction.
3. **Identify the building and stop.** The camera decodes the QR. The controller checks that the code matches the target and waits until the rover is holding in the zone before reporting arrival.
4. **Get the next destination.** The rover acknowledges server messages, follows the assigned route, and uses the same checks at the hospital. If an acknowledgment goes missing, it can retry the message. If the server rejects the rover's position, the regional code can edge further into the zone and try once more.

[Browse the pre-regional code](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/tree/46e42730d2391737cd296e54984e787a9d37a68c)

## Finals on the physical MR-B3RB

![NXP MR-B3RB rover from the official hardware guide](https://396338415-files.gitbook.io/~/files/v0/b/gitbook-x-prod.appspot.com/o/spaces%2FU93yDWZcgjXGgsC1Duqv%2Fuploads%2Fo3TN2fdZQOo3du7bMbD4%2Fimage.png?alt=media&token=2c8e59a8-06fc-4e62-ad61-470cf0ec0a1d)

*MR-B3RB platform photo from [NXP's hardware guide](https://nxp.gitbook.io/mr-b3rb). The clip above shows Team Maveric's rover on the course.*

The final put the work on a real rover and taped track. A camera looked for the road, signs, and QR markers. LiDAR measured nearby obstacles and walls. Odometry told the controller how the rover had moved since the last reading. Our ROS 2 software turned those inputs into steering and throttle commands for Cerebri, the rover's vehicle-control layer. [NXP platform guide](https://nxp.gitbook.io/mr-b3rb) · [Finals brief](https://docs.google.com/document/d/1hkb_IOLPA6_Rq7vYXgcgpfxfOpnzx1sM/edit#heading=h.l9ebrp5qwpbd)

### How the physical rover worked

**It followed the tape a little at a time.** The camera node uses calibration to estimate where the tape lies on the ground and fits a short, smooth path through the visible lane. Working with the road immediately ahead keeps a distant bend from tugging the rover away from the straight it's on. The steering controller looks ahead on that curve and corrects for how far off-center the rover is and which way it's pointing. It reduces speed when the road bends or the lane estimate becomes uncertain. [Lane tracker](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_edge_vectors.py) · [Steering and speed](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py)

**It read a sign, then picked a lane through the junction.** The sign node can use the included YOLO model through OpenCV. It also has two image-processing approaches that find and read panels on a green board. Each method builds its own vote over several frames. Once the mission logic has a stable arrow for its target, it passes the turn to the lane tracker, which favors the appropriate branch through the junction. [Sign reader](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_object_recog.py) · [YOLO inference](src/b3rb_ros_line_follower/b3rb_ros_line_follower/sign_yolo.py)

**It checked where it was before stopping.** The QR tells the rover which building it sees. The marker's position and apparent size help estimate how close it is, while recent motion and LiDAR readings help decide when to slow and hold in the zone. LiDAR also feeds a separate front-distance brake check. If the camera path gets too old, the drive loop zeros the regular path-following command. [QR detector](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_qr_detector.py) · [Zone-stop logic](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L2772)

**There was a separate plan for parking.** The lane camera also looks for the cones marking a bay. The parking planner combines cone positions with odometry to estimate the bay's direction. When the mission enters parking mode, the planner takes over steering and throttle for the approach, turn-in, and final positioning. [Parking planner](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_parking.py)

### Reading the archived code

The [launch file](src/b3rb_ros_line_follower/launch/run_b3rb.launch.py) starts the sign and QR readers, then lane perception, then the drive controller. The [ROS 2 package](src/b3rb_ros_line_follower/) includes the sign model and tests. The [pre-regional snapshot](https://github.com/EngineerAditya/NXP-2026-Team-Maveric/tree/46e42730d2391737cd296e54984e787a9d37a68c) is the place to read the Gazebo controller and its live Municipality Server exchange.

The finals export is a competition archive and needs a clean controller file before it can run. The [supplied controller](src/b3rb_ros_line_follower/b3rb_ros_line_follower/b3rb_ros_line_follower.py#L1357) contains a syntax error where two versions were joined. The server methods in that export only log messages. The walkthrough above describes the behavior visible in the source, including the zone-stop and parking logic in the latter portion of the file.
