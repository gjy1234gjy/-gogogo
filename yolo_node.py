#!/usr/bin/env python3
"""YOLO node — 9-output DFL decode + skip frames for speed"""
import sys, cv2, numpy as np, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rknnlite.api import RKNNLite

CONF = 0.30
NMS_THRESH = 0.45
IMG_W, IMG_H = 640, 640
MODEL_PATH = '/home/elf/transfer/yolov8.rknn'
PUB_EVERY_N = 2  # process every 2nd frame (~7.5fps)

def sigmoid(x):
    return 1.0/(1.0+np.exp(-np.clip(x, -20, 20)))

def dfl_decode(box_raw, grid):
    """box_raw: (64, grid, grid) → (4, grid, grid) via DFL"""
    n_reg = box_raw.shape[0] // 4  # 16
    box_raw = box_raw.reshape(4, n_reg, grid, grid)
    box_raw = box_raw - box_raw.max(axis=1, keepdims=True)
    soft = np.exp(box_raw) / np.sum(np.exp(box_raw), axis=1, keepdims=True)
    w = np.arange(n_reg, dtype=np.float32).reshape(1, -1, 1, 1)
    return (soft * w).sum(axis=1)  # (4, grid, grid)

def nms(boxes, scores, thresh):
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)
    areas = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(boxes[i,0], boxes[order[1:],0])
        yy1 = np.maximum(boxes[i,1], boxes[order[1:],1])
        xx2 = np.minimum(boxes[i,2], boxes[order[1:],2])
        yy2 = np.minimum(boxes[i,3], boxes[order[1:],3])
        iou = (np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1)) / (areas[i] + areas[order[1:]] - np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1) + 1e-6)
        order = order[1:][iou <= thresh]
    return np.array(keep, dtype=np.int32)

def postproc(outputs, orig_w, orig_h):
    all_b, all_s = [], []
    idx = 0
    for stride, grid in [(8, 80), (16, 40), (32, 20)]:
        box = outputs[idx][0].astype(np.float32)     # (64,grid,grid)
        cls = outputs[idx+1][0].astype(np.float32)   # (C,grid,grid)
        obj = outputs[idx+2][0].astype(np.float32)   # (1,grid,grid)
        idx += 3

        dfl = dfl_decode(box, grid)
        gx = np.arange(grid, dtype=np.float32).reshape(1,grid).repeat(grid, axis=0)
        gy = np.arange(grid, dtype=np.float32).reshape(grid,1).repeat(grid, axis=1)
        cx = (gx + dfl[0]) * stride
        cy = (gy + dfl[1]) * stride
        bw = dfl[2] * stride
        bh = dfl[3] * stride

        cls_max = sigmoid(cls).max(axis=0) * sigmoid(obj[0])
        mask = cls_max > CONF
        if not mask.any(): continue

        ys, xs = np.where(mask)
        n = len(xs)
        x1 = (cx[ys,xs] - bw[ys,xs]/2) * orig_w / IMG_W
        y1 = (cy[ys,xs] - bh[ys,xs]/2) * orig_h / IMG_H
        x2 = (cx[ys,xs] + bw[ys,xs]/2) * orig_w / IMG_W
        y2 = (cy[ys,xs] + bh[ys,xs]/2) * orig_h / IMG_H
        all_b.append(np.stack([x1,y1,x2,y2], axis=1))
        all_s.append(cls_max[ys,xs])

    if not all_b: return np.empty((0,6), dtype=np.float32)
    boxes = np.concatenate(all_b, axis=0)
    scores = np.concatenate(all_s)
    keep = nms(boxes, scores, NMS_THRESH)
    return np.hstack([boxes[keep], scores[keep,None], np.zeros((len(keep),1))])

class YoloNode(Node):
    def __init__(self):
        super().__init__('yolo_node')
        self.rknn = RKNNLite()
        self.rknn.load_rknn(MODEL_PATH)
        self.rknn.init_runtime()
        self.get_logger().info('YOLO loaded')

        self.bridge = CvBridge()
        self.pub = self.create_publisher(Float32MultiArray, '/yolo/detections', 10)
        self.sub = self.create_subscription(Image, '/camera/image_raw', self.cb, 10)
        self.fc = 0
        self.get_logger().info('YOLO ready (conf=%.2f, every_%d)' % (CONF, PUB_EVERY_N))

    def cb(self, msg):
        self.fc += 1
        if self.fc % PUB_EVERY_N != 0: return

        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        h0, w0 = img.shape[:2]

        # letterbox
        r = min(IMG_W/w0, IMG_H/h0)
        nw, nh = int(w0*r), int(h0*r)
        dw, dh = (IMG_W-nw)//2, (IMG_H-nh)//2
        resized = cv2.resize(img, (nw, nh))
        canvas = np.full((IMG_H, IMG_W, 3), 114, dtype=np.uint8)
        canvas[dh:dh+nh, dw:dw+nw] = resized

        inp = np.expand_dims(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), axis=0)
        t0 = time.time()
        outputs = self.rknn.inference(inputs=[inp])
        dt = time.time() - t0

        if outputs is None:
            self.get_logger().error('Inference None')
            return

        dets = postproc(outputs, w0, h0)

        out = []
        for d in dets:
            out.extend([float(d[0]),float(d[1]),float(d[2]),float(d[3]),float(d[4]),0.0])

        msg_out = Float32MultiArray()
        msg_out.data = out
        self.pub.publish(msg_out)

        if (self.fc // PUB_EVERY_N) % 10 == 0:
            top = sorted(dets[:,4], reverse=True)[:3] if len(dets)>0 else [0.0]
            self.get_logger().info('F{}: {} dets {:.2f}s top {}'.format(
                self.fc//PUB_EVERY_N, len(dets), dt, [round(float(c),3) for c in top]))

def main():
    rclpy.init()
    node = YoloNode()
    try: rclpy.spin(node)
    except: pass
    finally: rclpy.shutdown()

if __name__ == '__main__': main()
