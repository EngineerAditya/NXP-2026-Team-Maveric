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

    # De-prioritised: this node runs the sign detector, which is the only
    # heavy CPU consumer in the stack.  RTF is set by whether Gazebo's physics
    # loop gets its timeslices, and at equal priority the detector's threads
    # preempt it.  Raising niceness needs no privileges and changes nothing
    # about what the node computes - only when it is allowed to compute it.
    object_recog_node = Node(
        package=pkg_name,
        executable='detect',
        name='object_recog',
        output='screen',
        prefix='nice -n 10'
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
