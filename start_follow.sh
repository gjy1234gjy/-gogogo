#!/bin/bash
# One-click start all 3 nodes
G1=192.168.123.164
source /opt/ros/humble/setup.bash
source /home/elf/ros2_ws/install/setup.bash

echo '========================================'
echo '  G1 Follow System - Starting...'
echo '========================================'

# Wait for G1 port 8888
echo -n '[1/4] Waiting for G1'
for i in $(seq 1 60); do
    timeout 1 bash -c "echo >/dev/tcp/$G1/8888" 2>/dev/null && break
    echo -n '.'
    sleep 1
done
echo ' OK'

# Start bridge
echo '[2/4] Starting g1_bridge...'
ros2 run yolo_perception g1_bridge --ros-args -p g1_ip:=$G1 &
PID1=$!
sleep 4

# Start yolo
echo '[3/4] Starting yolo_node...'
ros2 run yolo_perception yolo_node &
PID2=$!
sleep 3

# Start follower
echo '[4/4] Starting follower_node...'
ros2 run yolo_perception follower_node --ros-args -p g1_ip:=$G1 &
PID3=$!

echo '========================================'
echo "  ALL RUNNING (PIDs: $PID1 $PID2 $PID3)"
echo '  Press Ctrl+C to stop all'
echo '========================================'

trap "kill $PID1 $PID2 $PID3 2>/dev/null; echo 'Stopped'" INT TERM
wait
