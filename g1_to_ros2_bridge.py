#!/usr/bin/env python3
"""
RK3588 端 — G1 TCP 桥接节点（ROS2）
==================================
从 G1 机器人 TCP 接收 RGB+Depth → 发布 ROS2 话题
  /camera/image_raw   — sensor_msgs/Image (bgr8)
  /camera/depth       — sensor_msgs/Image (16UC1, mm)
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import socket
import struct
import time
import threading
import numpy as np
import cv2


class G1BridgeNode(Node):
    def __init__(self):
        super().__init__('g1_bridge')

        self.declare_parameter('g1_ip', '192.168.123.10')
        self.declare_parameter('port', 8888)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('timeout', 3.0)
        self.declare_parameter('display', False)
        self.declare_parameter('save', False)
        self.declare_parameter('log_interval', 30)

        g1_ip = self.get_parameter('g1_ip').value
        port = self.get_parameter('port').value
        self.w = self.get_parameter('width').value
        self.h = self.get_parameter('height').value
        self.timeout = self.get_parameter('timeout').value
        self.display = self.get_parameter('display').value
        self.save = self.get_parameter('save').value
        self.log_interval = self.get_parameter('log_interval').value

        self.bridge = CvBridge()
        self.rgb_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth', 10)

        self.sock = None
        self._connect(g1_ip, port)

        self.frame_count = 0
        self.total_bytes = 0
        self.lost_frames = 0
        self.expected_seq = 1
        self.t_start = time.time()
        self.t_last_log = self.t_start
        self.saved = False

        self._running = True
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()
        self.get_logger().info(
            'G1 Bridge started -> ' + str(g1_ip) + ':' + str(port) +
            ' (' + str(self.w) + 'x' + str(self.h) + ')'
        )

    def _connect(self, ip, port):
        self.get_logger().info('Connecting to G1 ' + str(ip) + ':' + str(port) + ' ...')
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect((ip, port))
        except socket.timeout:
            self.get_logger().error('Connection timeout')
            raise
        except ConnectionRefusedError:
            self.get_logger().error('Connection refused - is G1 running?')
            raise
        self.sock = sock
        self.get_logger().info('Connected to G1')

    def _recv_exact(self, n):
        buf = b''
        while len(buf) < n:
            try:
                chunk = self.sock.recv(n - len(buf))
            except socket.timeout:
                self.get_logger().error('Recv timeout (' + str(len(buf)) + '/' + str(n) + ')')
                return None
            if not chunk:
                return None
            buf += chunk
        return buf

    def _decode_depth(self, data):
        """Raw uint16 binary (640x480), direct reshape"""
        expected = self.h * self.w * 2
        if len(data) != expected:
            self.get_logger().warning('Depth size mismatch: ' + str(len(data)) + ' vs ' + str(expected))
            return None
        return np.frombuffer(data, np.uint16).reshape(self.h, self.w)

    def _recv_loop(self):
        while self._running and rclpy.ok():
            try:
                self._recv_one_frame()
            except (socket.error, struct.error) as e:
                self.get_logger().error('Socket error: ' + str(e) + ' - retry in 1s')
                time.sleep(1.0)
                break
            except Exception as e:
                self.get_logger().error('Unknown error: ' + str(e))
                time.sleep(0.1)

        self.get_logger().warn('Recv thread exiting')
        if self.sock:
            self.sock.close()
        cv2.destroyAllWindows()

    def _recv_one_frame(self):
        # 1. Read 12 byte header: [seq][rgb_len][depth_len]
        header = self._recv_exact(12)
        if header is None:
            self.get_logger().error('Header read failed')
            self._running = False
            return

        seq, rgb_len, depth_len = struct.unpack('>III', header)

        # 2. Frame seq check
        if seq != self.expected_seq:
            lost = seq - self.expected_seq
            self.lost_frames += lost
            if lost > 0:
                self.get_logger().warn('Lost frames: expect ' + str(self.expected_seq) + ' got ' + str(seq) + ' lost ' + str(lost))
        self.expected_seq = seq + 1

        # 3. Read RGB (JPEG)
        rgb_data = self._recv_exact(rgb_len)
        if rgb_data is None:
            self.get_logger().error('Read RGB failed')
            self._running = False
            return

        # 4. Read Depth (raw uint16 binary)
        depth_data = self._recv_exact(depth_len)
        if depth_data is None:
            self.get_logger().error('Read Depth failed')
            self._running = False
            return

        # 5. Decode
        bgr = cv2.imdecode(np.frombuffer(rgb_data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            self.get_logger().warning('RGB decode failed')
            return

        depth = self._decode_depth(depth_data)
        if depth is None:
            self.get_logger().warning('Depth decode failed')
            return

        self.frame_count += 1
        self.total_bytes += 12 + rgb_len + depth_len

        # 6. Publish ROS2 topics
        now = self.get_clock().now().to_msg()

        rgb_msg = self.bridge.cv2_to_imgmsg(bgr, encoding='bgr8')
        rgb_msg.header.stamp = now
        rgb_msg.header.frame_id = 'g1_rgb'
        self.rgb_pub.publish(rgb_msg)

        depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding='16UC1')
        depth_msg.header.stamp = now
        depth_msg.header.frame_id = 'g1_depth'
        self.depth_pub.publish(depth_msg)

        # 7. Save first frame
        if self.save and not self.saved:
            cv2.imwrite('rgb_first.jpg', bgr)
            np.save('depth_first.npy', depth)
            self.saved = True
            self.get_logger().info('Saved first frame')

        # 8. Optional display
        if self.display:
            cv2.imshow('G1 RGB', bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self._running = False

        # 9. Periodic log
        if self.frame_count % self.log_interval == 0:
            now_t = time.time()
            real_fps = self.log_interval / (now_t - self.t_last_log)
            avg_fps = self.frame_count / (now_t - self.t_start)
            avg_bps = (self.total_bytes * 8) / (now_t - self.t_start) / 1000
            self.get_logger().info(
                'Frame ' + str(self.frame_count) +
                ' | ' + str(round(real_fps, 1)) + 'fps' +
                ' | depth ' + str(int(depth.min())) + '-' + str(int(depth.max())) + 'mm' +
                ' | lost ' + str(self.lost_frames)
            )
            self.t_last_log = now_t

    def shutdown(self):
        self._running = False
        if self._recv_thread.is_alive():
            self._recv_thread.join(timeout=2.0)
        if self.sock:
            self.sock.close()
        cv2.destroyAllWindows()

    def __del__(self):
        self.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = G1BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Interrupted')
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
