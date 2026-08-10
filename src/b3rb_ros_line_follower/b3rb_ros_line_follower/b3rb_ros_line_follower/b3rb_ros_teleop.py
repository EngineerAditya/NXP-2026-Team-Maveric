# Copyright 2026 NXP / CogniPilot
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

import sys
import select
import termios
import tty
import threading
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from geometry_msgs.msg import Twist

msg_info = """
Control The B3RB Rover!
---------------------------
Moving around:
        w / i
   a/j  s/k/,  d/l

w or i : Increase forward speed
s or , : Increase backward (reverse) speed
a or j : Steer left (positive)
d or l : Steer right (negative)
space or k : Stop (zero speed and steering)

q/z : Increase/decrease max speed limit by 10%
e/c : Increase/decrease max steer limit by 10%

Press Ctrl+C to quit
"""

class B3RBTeleop(Node):
    def __init__(self):
        super().__init__('b3rb_teleop')
        
        # Publishers
        self.publisher_joy = self.create_publisher(Joy, '/cerebri/in/joy', 10)
        
        # Subscribers
        self.subscription_cmd_vel = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10)
            
        # Target controls
        self.target_speed = 0.0
        self.target_steer = 0.0
        
        # Limits and steps
        self.speed_limit = 1.0
        self.steer_limit = 1.0
        self.speed_step = 0.1
        self.steer_step = 0.1
        
        # 20 Hz timer to publish Joy messages (prevents command timeout in Cerebri autopilot)
        self.timer = self.create_timer(0.05, self.publish_joy)
        
        self.get_logger().info("B3RB Teleop Node initialized.")
        self.get_logger().info("Subscribed to /cmd_vel and publishing to /cerebri/in/joy")

    def cmd_vel_callback(self, msg: Twist):
        # Directly map cmd_vel to target speed and steer, respecting limits
        self.target_speed = max(-self.speed_limit, min(self.speed_limit, msg.linear.x))
        self.target_steer = max(-self.steer_limit, min(self.steer_limit, msg.angular.z))

    def publish_joy(self):
        msg = Joy()
        # buttons = [manual_mode, auto_mode, cmd_vel_mode, ..., arm]
        # [1, 0, 0, 0, 0, 0, 0, 1] means: manual mode active (buttons[0] = 1), armed (buttons[7] = 1)
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]
        msg.axes = [0.0, float(self.target_speed), 0.0, float(self.target_steer)]
        self.publisher_joy.publish(msg)

def get_key(settings):
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
    if rlist:
        key = sys.stdin.read(1)
    else:
        key = ''
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

def main(args=None):
    # Save terminal settings for raw keyboard read
    settings = termios.tcgetattr(sys.stdin)
    
    rclpy.init(args=args)
    node = B3RBTeleop()
    
    # Run ROS 2 spin in a separate thread so it doesn't block keyboard input
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    
    print(msg_info)
    print(f"Current limits: speed={node.speed_limit:.2f}, steer={node.steer_limit:.2f}")
    
    try:
        while rclpy.ok():
            key = get_key(settings)
            if key == '\x03':  # Ctrl+C
                break
                
            # Keyboard mapping
            if key in ['w', 'i']:
                node.target_speed = min(node.speed_limit, node.target_speed + node.speed_step)
                print(f"Speed: {node.target_speed:.2f} | Steer: {node.target_steer:.2f}")
            elif key in ['s', ',']:
                node.target_speed = max(-node.speed_limit, node.target_speed - node.speed_step)
                print(f"Speed: {node.target_speed:.2f} | Steer: {node.target_steer:.2f}")
            elif key in ['a', 'j']:
                node.target_steer = min(node.steer_limit, node.target_steer + node.steer_step)
                print(f"Speed: {node.target_speed:.2f} | Steer: {node.target_steer:.2f}")
            elif key in ['d', 'l']:
                node.target_steer = max(-node.steer_limit, node.target_steer - node.steer_step)
                print(f"Speed: {node.target_speed:.2f} | Steer: {node.target_steer:.2f}")
            elif key in [' ', 'k']:
                node.target_speed = 0.0
                node.target_steer = 0.0
                print(f"Stop: Speed: {node.target_speed:.2f} | Steer: {node.target_steer:.2f}")
            elif key == 'q':
                node.speed_limit = min(1.0, node.speed_limit + 0.1)
                print(f"New speed limit: {node.speed_limit:.2f}")
            elif key == 'z':
                node.speed_limit = max(0.1, node.speed_limit - 0.1)
                print(f"New speed limit: {node.speed_limit:.2f}")
            elif key == 'e':
                node.steer_limit = min(1.0, node.steer_limit + 0.1)
                print(f"New steer limit: {node.steer_limit:.2f}")
            elif key == 'c':
                node.steer_limit = max(0.1, node.steer_limit - 0.1)
                print(f"New steer limit: {node.steer_limit:.2f}")
                
    except Exception as e:
        print(f"Error in keyboard loop: {e}")
    finally:
        # Restore terminal settings
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        
        # Stop the rover before exiting
        node.target_speed = 0.0
        node.target_steer = 0.0
        node.publish_joy()
        
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
