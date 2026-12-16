"""Checks for the EdgeVectors controller and its stop conditions."""

import math
from types import SimpleNamespace

import pytest
import rclpy
from std_msgs.msg import String
from synapse_msgs.msg import EdgeVectors

from b3rb_ros_line_follower.b3rb_ros_line_follower import LineFollower


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    rclpy.init()
    controller = LineFollower()
    commands = []
    controller.publisher_joy = SimpleNamespace(publish=commands.append)
    try:
        yield controller, commands
    finally:
        controller.destroy_node()
        rclpy.shutdown()


def lane_message(count=2):
    message = EdgeVectors()
    message.image_width = 320
    message.image_height = 240
    message.vector_count = count
    message.vector_1[0].x = 60.0
    message.vector_1[1].x = 80.0
    message.vector_2[0].x = 220.0
    message.vector_2[1].x = 240.0
    return message


def test_two_edges_center_steering_and_one_edge_slope(node):
    controller, commands = node
    controller.edge_vectors_callback(lane_message(2))
    assert commands[-1].axes[1] == 1.0
    assert commands[-1].axes[3] == pytest.approx((160 - 150) / 160)

    controller.edge_vectors_callback(lane_message(1))
    assert commands[-1].axes[3] == pytest.approx(20 / 320)


def test_no_edges_stop_sign_and_obstacle_stop(node):
    controller, commands = node
    controller.edge_vectors_callback(lane_message(0))
    assert commands[-1].axes[1] == 0.0

    controller.sign_board_callback(String(data='STOP_SIGN'))
    controller.edge_vectors_callback(lane_message())
    assert commands[-1].axes[1] == 0.0

    controller.sign_board_callback(String(data='LURULR'))
    controller.lidar_callback(SimpleNamespace(
        ranges=[math.inf, 0.8, 3.0], angle_min=-math.pi / 2,
        angle_increment=math.pi / 2, range_min=0.05, range_max=8.0))
    controller.edge_vectors_callback(lane_message())
    assert commands[-1].axes[1] == 0.0

    controller.lidar_callback(SimpleNamespace(
        ranges=[math.inf, 3.0, 3.0], angle_min=-math.pi / 2,
        angle_increment=math.pi / 2, range_min=0.05, range_max=8.0))
    controller.edge_vectors_callback(lane_message())
    assert commands[-1].axes[1] == 1.0
