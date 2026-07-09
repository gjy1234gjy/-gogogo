#!/usr/bin/env python3
"""
Follower v9 — proven algorithm from IvLabs + robot-follower-yolov8
Simple P-controller + deadband + depth emergency stop
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import socket, time, numpy as np, threading

class FollowerNode(Node):
    def __init__(self):
        super().__init__('follower_node')
        self.declare_parameter('g1_ip', '192.168.123.164')
        self.declare_parameter('cmd_port', 8889)
        g1_ip = self.get_parameter('g1_ip').value
        cmd_port = self.get_parameter('cmd_port').value

        # === Proven parameters from IvLabs ===
        self.TARGET = 1.5        # desired distance (m)
        self.KP_LIN = 0.3        # linear P gain
        self.KP_ANG = 0.8        # angular P gain
        self.MAX_LIN = 1.0       # max forward speed
        self.MAX_ANG = 1.0       # max turn speed
        self.DIST_DEADBAND = 0.1 # stop adjusting within 10cm
        self.ANGLE_DEADBAND = 0.05
        self.DIST_SMOOTH = 0.3   # exponential smoothing (ref: robot-follower-yolov8)
        self.STOP_DIST = 0.5     # obstacle stop distance (m)

        # === State ===
        self.sock = None
        for i in range(20):
            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.connect((g1_ip, cmd_port))
                self.get_logger().info('Connected to G1')
                break
            except:
                time.sleep(1)

        self.bridge = CvBridge()
        self.depth = None
        self.latest_detections = []
        self.lock = threading.Lock()
        self.smooth_dist = 0.0
        self.smooth_vx = 0.0
        self.smooth_w = 0.0
        self.fc = 0
        self.last_seen = time.time()

        self.create_subscription(Float32MultiArray, '/yolo/detections', self.det_callback, 10)
        self.create_subscription(Image, '/camera/depth', self.depth_callback, 10)
        self.create_timer(0.1, self.control_loop)
        self.get_logger().info('Follower v9 started (IvLabs algorithm)')

    def depth_callback(self, msg):
        try:
            with self.lock:
                self.depth = self.bridge.imgmsg_to_cv2(msg, '16UC1')
        except: pass

    def det_callback(self, msg):
        data = msg.data
        dets = []
        for i in range(0, len(data), 6):
            if i+5 < len(data):
                x1,y1,x2,y2,sc,cl = data[i:i+6]
                if int(cl) == 0 and sc >= 0.50:
                    dets.append((x1,y1,x2,y2,sc))
        with self.lock:
            self.latest_detections = dets

    def send_cmd(self, vx, omega):
        v = round(np.clip(vx, -self.MAX_LIN*0.3, self.MAX_LIN), 2)
        w = round(np.clip(omega, -self.MAX_ANG, self.MAX_ANG), 2)
        try:
            self.sock.sendall(('{:.2f},0.00,{:.2f}\n'.format(v, w)).encode())
        except: pass

    def control_loop(self):
        self.fc += 1
        with self.lock:
            if self.depth is None:
                return
            depth = self.depth.copy()
            dets = list(self.latest_detections)
        now = time.time()
        h, w_img = depth.shape[:2]
        area = h * w_img

        # === 1. Obstacle check (emergency stop) ===
        # Check center-bottom region of depth map
        center_roi = depth[2*h//3:h, w_img//4:3*w_img//4]
        valid = center_roi[center_roi > 100]
        if len(valid) > 50:
            min_d = float(np.percentile(valid, 5)) / 1000.0
            if min_d < self.STOP_DIST:
                self.get_logger().warn('EMERGENCY STOP: min_dist={:.2f}m'.format(min_d))
                self.send_cmd(0, 0)
                return

        # === 2. Find target (nearest person with valid box+confidence) ===
        best_cx, best_dist = w_img/2, 999
        found = False

        for x1,y1,x2,y2,sc in dets:
            x1i,y1i = max(0,int(x1)), max(0,int(y1))
            x2i,y2i = min(w_img,int(x2)), min(h,int(y2))
            if x2i<=x1i or y2i<=y1i: continue
            r = (x2i-x1i)*(y2i-y1i) / area
            if r < 0.02 or r > 0.35: continue   # reject impossible boxes
            roi = depth[y1i:y2i, x1i:x2i].astype(np.float32)
            v = roi[roi > 100]
            if len(v) < 30: continue
            d = float(np.percentile(v, 25)) / 1000.0
            if 0.3 < d < 5.0 and d < best_dist:
                best_dist = d
                best_cx = (x1i+x2i)/2.0
                found = True

        # === 3. P-controller with deadband (IvLabs algorithm) ===
        if found:
            self.last_seen = now

            # Exponential smoothing for distance
            if self.smooth_dist == 0.0:
                self.smooth_dist = best_dist
            else:
                self.smooth_dist = self.DIST_SMOOTH * best_dist + (1-self.DIST_SMOOTH) * self.smooth_dist

            # Distance error
            err = self.smooth_dist - self.TARGET
            if abs(err) < self.DIST_DEADBAND:
                raw_vx = 0
            else:
                raw_vx = np.clip(self.KP_LIN * err, -self.MAX_LIN*0.3, self.MAX_LIN)

            # Angle error
            dx = (best_cx - w_img/2) / (w_img/2)
            if abs(dx) < self.ANGLE_DEADBAND:
                raw_w = 0
            else:
                raw_w = np.clip(-self.KP_ANG * dx, -self.MAX_ANG, self.MAX_ANG)

            # Exponential smoothing for velocity
            self.smooth_vx = 0.4 * raw_vx + 0.6 * self.smooth_vx
            self.smooth_w = 0.4 * raw_w + 0.6 * self.smooth_w

            if self.fc % 5 == 0:
                self.get_logger().info('[OK] d={:.1f}m dx={:.3f} v={:.2f} w={:.2f}'.format(
                    self.smooth_dist, dx, self.smooth_vx, self.smooth_w))
        else:
            elapsed = now - self.last_seen
            if elapsed < 3.0:
                # Lost: slowly decay velocity (no sudden stop)
                self.smooth_vx *= 0.9
                self.smooth_w *= 0.9
            else:
                # Search: slow rotation
                self.smooth_vx = 0
                self.smooth_w = 0.3 if (int(now) % 6 < 3) else -0.3

            if self.fc % 10 == 0 and elapsed > 1.0:
                self.get_logger().info('[LOST] {:.0f}s v={:.2f} w={:.2f}'.format(elapsed, self.smooth_vx, self.smooth_w))

        self.send_cmd(self.smooth_vx, self.smooth_w)

    def destroy_node(self):
        for _ in range(3):
            try: self.sock.sendall(b'0.00,0.00,0.00\n'); time.sleep(0.05)
            except: pass
        super().destroy_node()

def main():
    rclpy.init()
    node = FollowerNode()
    try: rclpy.spin(node)
    except: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
