"""Checks for the camera contour to EdgeVectors interface."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import CompressedImage

from b3rb_ros_line_follower.b3rb_ros_edge_vectors import EdgeVectorsPublisher


@pytest.fixture
def node(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path))
    rclpy.init()
    detector = EdgeVectorsPublisher()
    try:
        yield detector
    finally:
        detector.destroy_node()
        rclpy.shutdown()


def lane_image(*, region='inside'):
    image = np.full((240, 320, 3), 220, dtype=np.uint8)
    if region != 'blank':
        y0, y1 = {
            'above': (95, 135),
            'inside': (160, 190),
            'below': (210, 230),
            'crossing': (140, 215),
        }[region]
        cv2.line(image, (75, y0), (105, y1), (0, 0, 0), 4)
        cv2.line(image, (245, y0), (215, y1), (0, 0, 0), 4)
    return image


def test_edges_inside_blue_borders_produce_left_and_right_vectors(node):
    vectors = node.process_image_for_edge_vectors(lane_image())
    assert len(vectors) == 2
    assert vectors[0][0][0] < 160 < vectors[1][0][0]
    assert all(node.roi_top <= point[1] < node.roi_bottom
               for vector in vectors for point in vector)


@pytest.mark.parametrize('region', ['above', 'below', 'blank'])
def test_edges_outside_blue_borders_produce_no_vectors(node, region):
    assert node.process_image_for_edge_vectors(lane_image(region=region)) == []


def test_crossing_edges_are_clipped_to_band(node):
    vectors = node.process_image_for_edge_vectors(lane_image(region='crossing'))
    assert len(vectors) == 2
    assert all(node.roi_top <= point[1] < node.roi_bottom
               for vector in vectors for point in vector)


def test_debug_frame_shows_detection_borders(node, monkeypatch):
    images = []
    monkeypatch.setattr(node, 'publish_debug_image', lambda publisher, image: images.append(image.copy()))
    node.process_image_for_edge_vectors(lane_image(region='blank'))
    assert images[1].shape == (240, 320, 3)
    assert tuple(images[1][node.roi_top, 160]) == (255, 255, 0)
    assert tuple(images[1][node.roi_bottom, 160]) == (255, 255, 0)


def test_callback_publishes_vectors_and_empty_detection(node):
    messages = []
    node.publisher_edge_vectors = SimpleNamespace(publish=messages.append)
    node.publisher_thresh_image = SimpleNamespace(publish=lambda _: None)
    node.publisher_vector_image = SimpleNamespace(publish=lambda _: None)

    for image in (lane_image(), lane_image(region='blank')):
        message = CompressedImage()
        message.data = cv2.imencode('.jpg', image)[1].tobytes()
        node.camera_image_callback(message)

    assert [message.vector_count for message in messages] == [2, 0]
    assert messages[0].image_width == 320
    assert messages[0].image_height == 240
    assert messages[0].vector_1[0].x < messages[0].vector_2[0].x


def test_bad_image_does_not_crash_or_publish(node):
    messages = []
    node.publisher_edge_vectors = SimpleNamespace(publish=messages.append)
    node.camera_image_callback(CompressedImage(data=b'not an image'))
    assert messages == []
