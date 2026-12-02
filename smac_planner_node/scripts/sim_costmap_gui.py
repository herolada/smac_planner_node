#!/usr/bin/env python3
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

"""Interactive test/simulation harness for smac_planner_node.

Generates a synthetic traversability costmap (random circular/rectangular
obstacles, sized to match a smac_planner_node config file's costmap
geometry), publishes it as the PointCloud2 smac_planner_node expects (plus a
static TF so it can resolve the robot's pose), and opens a matplotlib GUI:

- Click-drag-release on the map to send a ComputePathToPose goal (like
  RViz's "2D Goal Pose": press sets position, drag sets heading, release
  sends).
- Every returned path is drawn in a new random color and kept on screen, so
  paths planned with different smac_planner_node parameters (change them
  live with rqt_reconfigure) can be visually compared.
- "Reset paths" clears the drawn paths without touching the costmap.
- "New random costmap" regenerates the obstacles, republishes the cloud, and
  clears the drawn paths (they were planned against the obstacles being
  replaced).

Run standalone with smac_planner_node + rqt_reconfigure already up, or use
scripts/run_sim_compare.sh to start all three together.
"""

import colorsys
import math
import os
import random
import threading

import numpy as np
import yaml

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, TransformStamped, Quaternion
from nav2_msgs.action import ComputePathToPose
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import FancyArrow

FREE_TRAVERSABILITY = 0.05
OBSTACLE_TRAVERSABILITY = 0.95


def yaw_to_quaternion(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


def random_vivid_color():
    h = random.random()
    s = 0.65 + 0.35 * random.random()
    v = 0.65 + 0.30 * random.random()
    return colorsys.hsv_to_rgb(h, s, v)


class Obstacle:
    """A circular or axis-aligned rectangular obstacle in the global frame."""

    def __init__(self, shape, cx, cy, size_a, size_b=None):
        self.shape = shape  # "circle" or "rect"
        self.cx = cx
        self.cy = cy
        self.size_a = size_a  # radius (circle) or half-width (rect)
        self.size_b = size_b  # unused (circle) or half-height (rect)

    def patch(self):
        if self.shape == "circle":
            return mpatches.Circle((self.cx, self.cy), self.size_a, fc="none", ec="red", lw=1.2)
        return mpatches.Rectangle(
            (self.cx - self.size_a, self.cy - self.size_b),
            2 * self.size_a, 2 * self.size_b, fc="none", ec="red", lw=1.2)


class CostmapSimGui(Node):
    def __init__(self):
        super().__init__("costmap_sim_gui")

        config_file = self.declare_parameter(
            "config_file", self._default_config_path()).value
        self._action_name = self.declare_parameter("action_name", "").value
        self._global_frame = self.declare_parameter("global_frame", "map").value
        self._num_obstacles_min = int(self.declare_parameter("num_obstacles_min", 2).value)
        self._num_obstacles_max = int(self.declare_parameter("num_obstacles_max", 4).value)
        self._obstacle_size_min = float(self.declare_parameter("obstacle_size_min", 1.0).value)
        self._obstacle_size_max = float(self.declare_parameter("obstacle_size_max", 3.0).value)
        self._robot_clear_radius = float(self.declare_parameter("robot_clear_radius", 2.0).value)
        self._publish_period_s = float(self.declare_parameter("publish_period_s", 1.0).value)

        params = self._load_costmap_params(config_file)
        self._traversability_topic = params["traversability_topic"]
        self._traversability_field = params["traversability_field"]
        self._resolution = params["resolution"]
        self._robot_base_frame = params["robot_base_frame"]
        self._costmap_width = params["costmap_width"]
        self._costmap_height = params["costmap_height"]
        self._costmap_center_x = params["costmap_center_x"]
        self._costmap_center_y = params["costmap_center_y"]
        if not self._action_name:
            self._action_name = params["action_name"]

        self.get_logger().info(
            f"Loaded costmap geometry from '{config_file}': "
            f"resolution={self._resolution} width={self._costmap_width} "
            f"height={self._costmap_height} center=({self._costmap_center_x}, "
            f"{self._costmap_center_y}); topic='{self._traversability_topic}', "
            f"action='{self._action_name}'.")

        # Robot sits statically at the origin of the global frame, facing +x. That's all
        # smac_planner_node needs for its TF lookups (robot pose for the costmap-centering
        # rectangle, and the planning start pose when use_start=False).
        self._tf_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tf()

        self._cloud_pub = self.create_publisher(PointCloud2, self._traversability_topic, 1)
        self._action_client = ActionClient(self, ComputePathToPose, self._action_name)

        # Shared with the GUI thread -- protect with _state_lock.
        self._state_lock = threading.Lock()
        self._obstacles = []
        self._paths = []  # list of (color, Nx2 ndarray)
        self._status = "Waiting for smac_planner_node..."

        self.randomize_costmap()
        self.create_timer(self._publish_period_s, self._publish_cloud)

    # ------------------------------------------------------------------ #
    # Config / geometry
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_config_path():
        # Installed layout: share/smac_planner_node/config/. Fall back to the source-tree
        # layout (scripts/../config) so this also runs straight out of the repo, unbuilt.
        try:
            return os.path.join(
                get_package_share_directory("smac_planner_node"),
                "config", "smac_planner_node_taros.yaml")
        except PackageNotFoundError:
            return os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..", "config",
                "smac_planner_node_taros.yaml")

    @staticmethod
    def _load_costmap_params(config_file):
        with open(config_file, "r") as f:
            doc = yaml.safe_load(f)
        # Accept either the full "<node_name>: {ros__parameters: {...}}" file or a bare
        # {ros__parameters: {...}} / flat dict, so any smac_planner_node_*.yaml works.
        params = None
        if isinstance(doc, dict):
            for _, value in doc.items():
                if isinstance(value, dict) and "ros__parameters" in value:
                    params = value["ros__parameters"]
                    break
            if params is None:
                params = doc.get("ros__parameters", doc)
        if params is None:
            raise RuntimeError(f"Could not find ros__parameters in '{config_file}'")
        return {
            "traversability_topic": params.get("traversability_topic", "traversability"),
            "traversability_field": params.get("traversability_field", "traversability"),
            "resolution": float(params.get("resolution", 0.4)),
            "robot_base_frame": params.get("robot_base_frame", "base_link"),
            "costmap_width": float(params.get("costmap_width", 12.0)),
            "costmap_height": float(params.get("costmap_height", 6.0)),
            "costmap_center_x": float(params.get("costmap_center_x", 0.0)),
            "costmap_center_y": float(params.get("costmap_center_y", 0.0)),
            "action_name": params.get("action_name", "compute_path_to_pose"),
        }

    def _publish_static_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self._global_frame
        t.child_frame_id = self._robot_base_frame
        t.transform.rotation.w = 1.0
        self._tf_broadcaster.sendTransform(t)

    def bounds(self):
        """Costmap rectangle (min_x, max_x, min_y, max_y) in the global frame."""
        min_x = self._costmap_center_x - self._costmap_width / 2.0
        max_x = self._costmap_center_x + self._costmap_width / 2.0
        min_y = self._costmap_center_y - self._costmap_height / 2.0
        max_y = self._costmap_center_y + self._costmap_height / 2.0
        return min_x, max_x, min_y, max_y

    # ------------------------------------------------------------------ #
    # Obstacle generation / cloud publishing
    # ------------------------------------------------------------------ #
    def randomize_costmap(self):
        min_x, max_x, min_y, max_y = self.bounds()
        n = random.randint(self._num_obstacles_min, self._num_obstacles_max)
        obstacles = []
        attempts = 0
        while len(obstacles) < n and attempts < n * 20:
            attempts += 1
            shape = random.choice(["circle", "rect"])
            size = random.uniform(self._obstacle_size_min, self._obstacle_size_max)
            if shape == "circle":
                half_a, half_b = size / 2.0, size / 2.0
            else:
                half_a = size / 2.0
                half_b = random.uniform(self._obstacle_size_min, self._obstacle_size_max) / 2.0
            cx = random.uniform(min_x + half_a, max_x - half_a)
            cy = random.uniform(min_y + half_b, max_y - half_b)
            if math.hypot(cx, cy) < self._robot_clear_radius + max(half_a, half_b):
                continue  # keep the robot's start clear
            obstacles.append(Obstacle(shape, cx, cy, half_a, half_b))

        with self._state_lock:
            self._obstacles = obstacles
            self._paths = []
            self._status = f"New random costmap: {len(obstacles)} obstacles."
        self._publish_cloud()
        self.get_logger().info(self._status)

    def _traversability_grid(self):
        min_x, max_x, min_y, max_y = self.bounds()
        xs = np.arange(min_x, max_x + self._resolution, self._resolution)
        ys = np.arange(min_y, max_y + self._resolution, self._resolution)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        trav = np.full(xx.shape, FREE_TRAVERSABILITY, dtype=np.float32)
        with self._state_lock:
            obstacles = list(self._obstacles)
        for obs in obstacles:
            if obs.shape == "circle":
                mask = (xx - obs.cx) ** 2 + (yy - obs.cy) ** 2 <= obs.size_a ** 2
            else:
                mask = (np.abs(xx - obs.cx) <= obs.size_a) & (np.abs(yy - obs.cy) <= obs.size_b)
            trav[mask] = OBSTACLE_TRAVERSABILITY
        return xx.ravel(), yy.ravel(), trav.ravel()

    def _publish_cloud(self):
        xs, ys, trav = self._traversability_grid()
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self._global_frame
        fields = [
            point_cloud2.PointField(name="x", offset=0, datatype=point_cloud2.PointField.FLOAT32, count=1),
            point_cloud2.PointField(name="y", offset=4, datatype=point_cloud2.PointField.FLOAT32, count=1),
            point_cloud2.PointField(name="z", offset=8, datatype=point_cloud2.PointField.FLOAT32, count=1),
            point_cloud2.PointField(
                name=self._traversability_field, offset=12,
                datatype=point_cloud2.PointField.FLOAT32, count=1),
        ]
        zs = np.zeros_like(xs)
        points = np.column_stack([xs, ys, zs, trav]).astype(np.float32)
        cloud = point_cloud2.create_cloud(header, fields, points)
        self._cloud_pub.publish(cloud)
        self._publish_static_tf()

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #
    def reset_paths(self):
        with self._state_lock:
            self._paths = []
            self._status = "Paths cleared."
        self.get_logger().info(self._status)

    def send_goal(self, x, y, yaw):
        if not self._action_client.server_is_ready():
            with self._state_lock:
                self._status = f"Action server '{self._action_name}' not available."
            self.get_logger().warning(self._status)
            return

        goal_msg = ComputePathToPose.Goal()
        goal_msg.goal = PoseStamped()
        goal_msg.goal.header.frame_id = self._global_frame
        goal_msg.goal.header.stamp = self.get_clock().now().to_msg()
        goal_msg.goal.pose.position.x = x
        goal_msg.goal.pose.position.y = y
        goal_msg.goal.pose.orientation = yaw_to_quaternion(yaw)
        goal_msg.use_start = False

        color = random_vivid_color()
        with self._state_lock:
            self._status = f"Planning to ({x:.2f}, {y:.2f})..."
        self.get_logger().info(self._status)

        send_future = self._action_client.send_goal_async(goal_msg)
        send_future.add_done_callback(lambda f: self._on_goal_response(f, color))

    def _on_goal_response(self, future, color):
        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            with self._state_lock:
                self._status = "Goal rejected by smac_planner_node (no costmap received yet?)."
            self.get_logger().warning(self._status)
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(lambda f: self._on_result(f, color))

    def _on_result(self, future, color):
        wrapper = future.result()
        result = wrapper.result
        if result.error_code != ComputePathToPose.Result.NONE:
            with self._state_lock:
                self._status = f"Planning failed ({result.error_code}): {result.error_msg}"
            self.get_logger().warning(self._status)
            return

        xy = np.array([
            [p.pose.position.x, p.pose.position.y] for p in result.path.poses
        ], dtype=np.float64)
        secs = result.planning_time.sec + result.planning_time.nanosec * 1e-9
        with self._state_lock:
            self._paths.append((color, xy))
            self._status = f"Got path with {len(xy)} poses in {secs:.3f}s."
        self.get_logger().info(self._status)

    def snapshot(self):
        """Thread-safe copy of everything the GUI needs to redraw."""
        with self._state_lock:
            return list(self._obstacles), list(self._paths), self._status


class Gui:
    """matplotlib front-end: draws the costmap/paths and handles mouse input."""

    def __init__(self, node: CostmapSimGui):
        self.node = node
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.fig.canvas.manager.set_window_title("smac_planner_node costmap sim")
        plt.subplots_adjust(bottom=0.15)

        self._path_lines = []
        self._obstacle_patches = []
        self._drag_start = None
        self._preview_arrow = None
        self._status_text = self.ax.text(
            0.01, 1.02, "", transform=self.ax.transAxes, fontsize=9, va="bottom")

        ax_reset = plt.axes([0.15, 0.03, 0.25, 0.06])
        ax_new_map = plt.axes([0.45, 0.03, 0.3, 0.06])
        self.btn_reset = Button(ax_reset, "Reset paths")
        self.btn_new_map = Button(ax_new_map, "New random costmap")
        self.btn_reset.on_clicked(lambda _evt: self.node.reset_paths())
        self.btn_new_map.on_clicked(lambda _evt: self.node.randomize_costmap())

        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)

        self._setup_axes()

    def _setup_axes(self):
        min_x, max_x, min_y, max_y = self.node.bounds()
        margin = 0.1 * max(max_x - min_x, max_y - min_y)
        self.ax.set_xlim(min_x - margin, max_x + margin)
        self.ax.set_ylim(min_y - margin, max_y + margin)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x [m]")
        self.ax.set_ylabel("y [m]")
        self.ax.set_title(
            "Click-drag-release to set goal (drag sets heading) -- "
            "compare paths across live-reconfigured planner params")
        self.costmap_rect = plt.Rectangle(
            (min_x, min_y), max_x - min_x, max_y - min_y,
            fc="#f0f0f0", ec="black", lw=1.0, zorder=0)
        self.ax.add_patch(self.costmap_rect)
        self.robot_marker, = self.ax.plot(
            0, 0, marker=(3, 0, 0), markersize=16, color="green", zorder=5, label="robot")

    # -- mouse interaction: press = position, drag = heading, release = send -- #
    def _on_press(self, event):
        # event.inaxes is the button axes (not self.ax) for clicks on either button, so this
        # also naturally excludes them.
        if event.inaxes != self.ax or event.button != 1:
            return
        self._drag_start = (event.xdata, event.ydata)

    def _on_motion(self, event):
        if self._drag_start is None or event.inaxes != self.ax:
            return
        if self._preview_arrow is not None:
            self._preview_arrow.remove()
            self._preview_arrow = None
        x0, y0 = self._drag_start
        dx, dy = event.xdata - x0, event.ydata - y0
        if math.hypot(dx, dy) > 1e-3:
            self._preview_arrow = FancyArrow(
                x0, y0, dx, dy, width=0.05, head_width=0.3, length_includes_head=True,
                color="orange", zorder=6)
            self.ax.add_patch(self._preview_arrow)
        self.fig.canvas.draw_idle()

    def _on_release(self, event):
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        if self._preview_arrow is not None:
            self._preview_arrow.remove()
            self._preview_arrow = None
        if event.inaxes != self.ax or event.xdata is None:
            return
        dx, dy = event.xdata - x0, event.ydata - y0
        yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-3 else 0.0
        self.node.send_goal(x0, y0, yaw)

    # -- periodic redraw, called from a matplotlib timer on the main thread -- #
    def redraw(self):
        obstacles, paths, status = self.node.snapshot()

        for patch in self._obstacle_patches:
            patch.remove()
        self._obstacle_patches = [self.ax.add_patch(o.patch()) for o in obstacles]

        for line in self._path_lines:
            line.remove()
        self._path_lines = []
        for color, xy in paths:
            if len(xy) == 0:
                continue
            line, = self.ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=2.0, zorder=4)
            self._path_lines.append(line)

        self._status_text.set_text(f"{status}  ({len(paths)} path(s) shown)")
        self.fig.canvas.draw_idle()

    def run(self):
        timer = self.fig.canvas.new_timer(interval=200)
        timer.add_callback(self.redraw)
        timer.start()
        plt.show()


def main():
    rclpy.init()
    node = CostmapSimGui()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        gui = Gui(node)
        gui.run()
    finally:
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
