#!/usr/bin/env python3
"""
G1 端 — 相机推流 + 指令执行 (v2 — 支持重连)
==============================================
推流: RealSense → TCP :8888 → RK3588
收指令: TCP :8889 ← 循环接受连接, 每连即执行

用法: python3 g1_bridge_v2.py
"""
import pyrealsense2 as rs
import numpy as np
import cv2
import socket
import struct
import time
import threading
import argparse
import subprocess

CLIENT = '/home/unitree/unitree_sdk2/build/bin/g1_loco_client'
IFACE = '--network_interface=eth0'


def run_cmd(*args):
    cmd = [CLIENT, IFACE] + list(args)
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ============================================================
# 启动序列 (只跑一次)
# ============================================================
def startup():
    print("[G1] 阻尼...")
    run_cmd('--damp')
    time.sleep(2)
    print("[G1] 706 蹲起站起...")
    run_cmd('--set_fsm_id=706')
    time.sleep(5)
    print("[G1] 801 走跑运控...")
    run_cmd('--set_fsm_id=801')
    time.sleep(1)


# ============================================================
# 相机推流 (独立线程)
# ============================================================
def camera_stream(port=8888, width=640, height=480, fps=15):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    pipe.start(cfg)
    align = rs.align(rs.stream.color)
    for _ in range(30):
        pipe.wait_for_frames()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', port))
    server.listen(5)

    while True:
        print(f"[G1] 等待 RK3588 连接 (相机 :{port})...")
        conn, addr = server.accept()
        print(f"[G1] 相机: RK3588 已连接 {addr}")
        try:
            while True:
                t0 = time.time()
                frames = pipe.wait_for_frames()
                frames = align.process(frames)
                rgb = np.asanyarray(frames.get_color_frame().get_data())
                depth = np.asanyarray(frames.get_depth_frame().get_data())

                _, jpg = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 70])
                header = struct.pack('>4sII', b'G1FR', len(jpg), depth.nbytes)
                conn.sendall(header + jpg.tobytes() + depth.tobytes())

                elapsed = time.time() - t0
                target = 1.0 / fps
                if elapsed < target:
                    time.sleep(target - elapsed)
        except (BrokenPipeError, ConnectionResetError):
            conn.close()
            print("[G1] 相机: RK3588 断连, 等待重连...")


# ============================================================
# 指令接收 (启动后循环接受连接)
# ============================================================
def cmd_receiver(port=8889):
    startup()  # 先跑启动序列
    print("[G1] 运控就绪, 等待控制连接...")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', port))
    server.listen(5)

    DURATION = 0.3
    prev_vx, prev_vy, prev_omega = 0, 0, 0

    while True:
        conn, addr = server.accept()
        print(f"[G1] 控制: RK3588 已连接 {addr}")
        prev_vx, prev_vy, prev_omega = 0, 0, 0  # 重连重置
        try:
            while True:
                data = conn.recv(1024)
                if not data:
                    break
                for line in data.decode().strip().split('\n'):
                    parts = line.split(',')
                    if len(parts) != 3:
                        continue
                    vx = round(float(parts[0]), 2)
                    vy = round(float(parts[1]), 2)
                    omega = round(float(parts[2]), 2)

                    if (vx, vy, omega) == (prev_vx, prev_vy, prev_omega):
                        continue
                    prev_vx, prev_vy, prev_omega = vx, vy, omega

                    if abs(vx) < 0.01 and abs(vy) < 0.01 and abs(omega) < 0.01:
                        run_cmd('--set_velocity=0 0 0 0.1')
                        print(f"[G1] 停止")
                    else:
                        run_cmd(f'--set_velocity={vx} {vy} {omega} {DURATION}')
                        print(f"[G1] Move vx={vx:.2f} ω={omega:.2f}")
        except (BrokenPipeError, ConnectionResetError):
            conn.close()
            print("[G1] 控制: RK3588 断连, 等待重连...")


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    threading.Thread(target=camera_stream, daemon=True).start()
    cmd_receiver()
