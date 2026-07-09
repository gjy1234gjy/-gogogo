#!/usr/bin/env python3
import rclpy, time
from rclpy.node import Node
from std_msgs.msg import String, Bool

class GestureBridge(Node):
    def __init__(self):
        super().__init__('gesture_bridge')
        self.sub = self.create_subscription(String, '/gesture/label', self.cb, 10)
        self.pub = self.create_publisher(Bool, '/follow_active', 10)
        self._last = ''
        self._last_time = 0
        self.get_logger().info('Gesture Bridge ready')

    def cb(self, msg):
        g = msg.data
        now = time.time()
        if g == self._last and now - self._last_time < 1.0:
            return
        self._last = g
        self._last_time = now
        if g == 'Thumb_Up':
            self.pub.publish(Bool(data=True))
            self.get_logger().info('>>>> FOLLOW ON <<<<')
        elif g == 'Thumb_Down':
            self.pub.publish(Bool(data=False))
            self.get_logger().info('>>>> FOLLOW OFF <<<<')

def main():
    rclpy.init()
    node = GestureBridge()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
