#!/bin/bash -e
# Copyright (c) 2026 Adam Herold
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
#
# Runs everything needed to compare smac_planner_node parameters interactively:
#   1. smac_planner_node itself, with config/smac_planner_node_taros.yaml
#   2. rqt_reconfigure, to tune its parameters live
#   3. scripts/sim_costmap_gui.py, a synthetic costmap + click-to-plan GUI
#
# NOTE: this uses the *unremapped* topic/action/node names from the taros config
# (/terrain_map, compute_path_to_pose, node name "smac_planner_node"). Don't run this
# alongside another smac_planner_node / terrain_toolkit / bag session on the same
# ROS_DOMAIN_ID -- they'll collide (duplicate node name, and both publish/consume
# /terrain_map). Set ROS_DOMAIN_ID to something else first if you need to run both.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
WS_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)
ROS_DISTRO="${ROS_DISTRO:-kilted}"

. "/opt/ros/${ROS_DISTRO}/setup.sh"
. "${WS_ROOT}/install/setup.bash"

CONFIG_FILE="${WS_ROOT}/install/smac_planner_node/share/smac_planner_node/config/smac_planner_node_taros.yaml"

PIDS=()
cleanup() {
    echo "Shutting down..."
    for pid in "${PIDS[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting smac_planner_node (${CONFIG_FILE})..."
ros2 run smac_planner_node smac_planner_node --ros-args --params-file "${CONFIG_FILE}" &
PIDS+=($!)

echo "Starting rqt_reconfigure..."
ros2 run rqt_reconfigure rqt_reconfigure &
PIDS+=($!)

sleep 1
echo "Starting the costmap sim GUI..."
ros2 run smac_planner_node sim_costmap_gui.py
