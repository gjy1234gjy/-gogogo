#!/usr/bin/env python3
"""
Gesture Recognition Node
MediaPipe Hands + TFLite classifier
Subscribes: /camera/image_raw
Publishes:  /gesture/label (String)
Classes: Thumb_Up, Thumb_Down, Open_Palm, Closed_Fist
"""
import os, sys, time, numpy as np, cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import mediapipe as mp

GESTURE_LABELS = {0: "Closed_Fist", 1: "Open_Palm", 2: "Thumb_Down", 3: "Thumb_Up"}
ORIG_TO_4 = {1: 0, 2: 1, 4: 2, 5: 3}


class GestureNode(Node):
    def __init__(self):
        super().__init__("gesture_node")

        self.declare_parameter("model_dir", "/home/elf/mediapipe")
        self.declare_parameter("gesture_thresh", 0.2)
        model_dir = self.get_parameter("model_dir").value
        self.gesture_thresh = self.get_parameter("gesture_thresh").value

        # MediaPipe Hands
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3)

        # Load TFLite classifier
        import tflite_runtime.interpreter as tflite
        self.embedder = tflite.Interpreter(
            model_path=os.path.join(model_dir, "gesture_embedder.tflite"))
        self.embedder.allocate_tensors()

        self.classifier = tflite.Interpreter(
            model_path=os.path.join(model_dir, "canned_gesture_classifier.tflite"))
        self.classifier.allocate_tensors()

        # ROS2
        self.bridge = CvBridge()
        self.label_pub = self.create_publisher(String, "/gesture/label", 10)
        self.sub = self.create_subscription(Image, "/camera/image_raw", self.cb, 10)
        self._last_print = 0

        self.get_logger().info("Gesture Node ready (thresh={:.1f})".format(self.gesture_thresh))

    def cb(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if not results.multi_hand_landmarks:
            return

        for hand_lm, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness):

            # Bounding box from landmarks
            x_vals = [lm.x for lm in hand_lm.landmark]
            y_vals = [lm.y for lm in hand_lm.landmark]
            x1 = max(0, int(min(x_vals) * w))
            y1 = max(0, int(min(y_vals) * h))
            x2 = min(w, int(max(x_vals) * w))
            y2 = min(h, int(max(y_vals) * h))

            # Extract hand ROI for embedding
            hand_img = rgb[y1:y2, x1:x2]
            if hand_img.size == 0:
                continue
            hand_img = cv2.resize(hand_img, (128, 128))
            inp = np.expand_dims(hand_img.astype(np.float32) / 255.0, axis=0)

            # Gesture embedding
            self.embedder.set_tensor(
                self.embedder.get_input_details()[0]["index"], inp)
            self.embedder.invoke()
            embedding = self.embedder.get_tensor(
                self.embedder.get_output_details()[0]["index"])

            # Classify
            self.classifier.set_tensor(
                self.classifier.get_input_details()[0]["index"], embedding)
            self.classifier.invoke()
            scores = self.classifier.get_tensor(
                self.classifier.get_output_details()[0]["index"])[0]

            best_idx = int(np.argmax(scores))
            best_conf = float(scores[best_idx])

            # Map to 4-class labels
            our_idx = ORIG_TO_4.get(best_idx, -1)
            if our_idx < 0 or best_conf < self.gesture_thresh:
                label = "None"
                conf = best_conf
            else:
                label = GESTURE_LABELS[our_idx]
                conf = best_conf

            hand_label = handedness.classification[0].label
            side = "Right" if hand_label == "Right" else "Left"

            self.label_pub.publish(String(data=label))

            if time.time() - self._last_print > 0.5:
                self.get_logger().info(
                    "{} {} ({:.2f}) box=[{},{},{},{}]".format(
                        side, label, conf, x1, y1, x2, y2))
                self._last_print = time.time()

    def destroy_node(self):
        self.hands.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GestureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
