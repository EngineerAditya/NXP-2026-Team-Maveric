from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import TimerAction

def generate_launch_description():
    pkg_name = 'b3rb_ros_line_follower'

    edge_vector_node = Node(
        package=pkg_name,
        executable='vectors',
        name='edge_vectors',
        output='screen'
    )

    object_recog_node = Node(
        package=pkg_name,
        executable='detect',
        name='object_recog',
        output='screen'
    )

    qr_detector_node = Node(
        package=pkg_name,
        executable='qr_detect',
        name='qr_detector',
        output='screen'
    )

    line_follower_node = Node(
        package=pkg_name,
        executable='runner',
        name='line_follower',
        output='screen'
    )

    delayed_edge_vectors = TimerAction(
        period=3.0,
        actions=[edge_vector_node]
    )

    delayed_line_follower = TimerAction(
        period=8.0,
        actions=[line_follower_node]
    )

    return LaunchDescription([
        object_recog_node,
        qr_detector_node,
        delayed_edge_vectors,
        delayed_line_follower
    ])
