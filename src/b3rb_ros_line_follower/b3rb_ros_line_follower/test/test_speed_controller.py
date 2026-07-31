import importlib.util
import sys
import types
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "b3rb_ros_line_follower" / "b3rb_ros_line_follower.py"


# Minimal ROS stubs so the module can be imported in isolation.
rclpy = types.ModuleType("rclpy")
rclpy.node = types.ModuleType("rclpy.node")


class Node:
    pass


rclpy.node.Node = Node
sys.modules["rclpy"] = rclpy
sys.modules["rclpy.node"] = rclpy.node

sensor_msgs = types.ModuleType("sensor_msgs")
sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")


class Joy:
    pass


class LaserScan:
    pass


sensor_msgs_msg.Joy = Joy
sensor_msgs_msg.LaserScan = LaserScan
sensor_msgs.msg = sensor_msgs_msg
sys.modules["sensor_msgs"] = sensor_msgs
sys.modules["sensor_msgs.msg"] = sensor_msgs_msg

std_msgs = types.ModuleType("std_msgs")
std_msgs_msg = types.ModuleType("std_msgs.msg")


class String:
    pass


class Float32:
    pass


class Bool:
    pass


std_msgs_msg.String = String
std_msgs_msg.Float32 = Float32
std_msgs_msg.Bool = Bool
std_msgs.msg = std_msgs_msg
sys.modules["std_msgs"] = std_msgs
sys.modules["std_msgs.msg"] = std_msgs_msg

geometry_msgs = types.ModuleType("geometry_msgs")
geometry_msgs_msg = types.ModuleType("geometry_msgs.msg")


class PointStamped:
    pass


geometry_msgs_msg.PointStamped = PointStamped
geometry_msgs.msg = geometry_msgs_msg
sys.modules["geometry_msgs"] = geometry_msgs
sys.modules["geometry_msgs.msg"] = geometry_msgs_msg

nav_msgs = types.ModuleType("nav_msgs")
nav_msgs_msg = types.ModuleType("nav_msgs.msg")


class Odometry:
    pass


nav_msgs_msg.Odometry = Odometry
nav_msgs.msg = nav_msgs_msg
sys.modules["nav_msgs"] = nav_msgs
sys.modules["nav_msgs.msg"] = nav_msgs_msg

synapse_msgs = types.ModuleType("synapse_msgs")
synapse_msgs_msg = types.ModuleType("synapse_msgs.msg")


class BezierTrajectory:
    pass


class ServerCommunication:
    pass


synapse_msgs_msg.BezierTrajectory = BezierTrajectory
synapse_msgs_msg.ServerCommunication = ServerCommunication
synapse_msgs.msg = synapse_msgs_msg
sys.modules["synapse_msgs"] = synapse_msgs
sys.modules["synapse_msgs.msg"] = synapse_msgs_msg

spec = importlib.util.spec_from_file_location("line_follower_module", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
SpeedController = module.SpeedController


def test_straight_segments_keep_high_speed():
    controller = SpeedController(min_speed=0.30, max_speed=1.00)

    speed = controller.compute_speed(curvature=0.00, confidence=1.00, cte=0.00, turn=0.00)

    assert speed >= 0.95


def test_turning_reduces_speed_enough_to_stay_on_track():
    controller = SpeedController(min_speed=0.30, max_speed=1.00)

    speed = controller.compute_speed(curvature=0.25, confidence=1.00, cte=0.00, turn=0.60)

    assert speed < 0.70
