# G1 人形机器人智能跟随系统 — 提交文件清单

## G1 机器人端 (1 个文件)
| 文件 | 说明 |
|------|------|
| `g1_bridge_v2.py` | 相机推流 + FSM站起 + 指令接收 |

## RK3588 板子端 (5 个文件)
| 文件 | 说明 |
|------|------|
| `g1_to_ros2_bridge.py` | TCP:8888接收 → ROS2发布 /camera/image_raw + /camera/depth |
| `yolo_node.py` | YOLOv8n FP16 NPU推理 → /yolo/detections |
| `follower_node.py` | 检测+深度→PID控制→TCP:8889发速度指令 |
| `gesture_node.py` | MediaPipe Hands 手势识别 → /gesture/label |
| `gesture_bridge.py` | 手势→/follow_active 跟随开关 |

## 启动脚本 (1 个文件)
| 文件 | 说明 |
|------|------|
| `start_follow.sh` | 一键启动所有节点 |

## 模型文件 (板子上路径)
| 文件 | 路径 |
|------|------|
| yolov8.rknn | /home/elf/transfer/yolov8.rknn |
| MediaPipe 4 模型 | /home/elf/mediapipe/*.tflite |
