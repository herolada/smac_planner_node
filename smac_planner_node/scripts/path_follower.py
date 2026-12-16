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

"""Follow a path by emitting ``cmd_vel`` from a simple PID controller.

The controller looks up the robot pose via TF, picks a lookahead point a fixed
distance ahead along the path, and drives toward it. A PID on the heading error
to that lookahead point produces the angular velocity; the linear velocity is a
capped forward command, reduced when the heading error is large and ramped
down near the goal.

Arrival ramp: higher-level nodes typically consider a goal reached some
``goal_reached_distance`` before the actual end of the path (and then send the
next one), so the speed cap is ramped linearly from the full speed at
``goal_reached_distance + ramp_distance`` from the path end down to
``ramp_min_velocity`` at ``goal_reached_distance``, and held there until the
path end (``goal_tolerance``) if no new goal arrives. With
``goal_reached_distance: 0``, ``ramp_min_velocity: 0`` this is a plain ramp to
a stop at the path end.

Two input modes, selected by the ``input_mode`` parameter:

``topic``
    Subscribe to a ``nav_msgs/Path`` on ``plan`` and run a free-running timer at
    ``control_frequency``. Simplest to drive by hand or from RViz.

``action``
    Serve ``nav2_msgs/action/FollowPath``. The control loop runs inside the goal
    execution, publishes ``distance_to_goal``/``speed`` feedback every cycle, and
    honours cancel and preemption by a newer goal. Mirrors how a Nav2 controller
    server behaves, so it can be driven by a Nav2 behaviour tree.

    A goal whose ``controller_id`` is ``reverse`` is driven entirely in
    reverse (negative linear velocity, the robot's rear tracking the path),
    capped at ``max_reverse_velocity``. Meant for retracing a short, recorded
    path backwards, e.g. backing out of a doorway the robot just drove into: the
    client sends the recorded poses in reverse order (current position first).
    Only pose positions are used, so the poses' orientations do not matter.

Upside-down driving (only with ``upside_down_inverse: true``; a warning is
logged at startup if ``map_frame`` differs from ``base_frame``, as that
combination might be counterproductive when upside down): the roll from the
IMU (``imu_topic``) is monitored, and
while ``abs(roll)`` exceeds ``upside_down_roll_threshold`` (degrees) the robot is
considered upside down and every published ``cmd_vel`` has all its components
sign-inverted. The controller itself is unaware of this; the inversion is
applied right before publishing.
"""

import math
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from rcl_interfaces.msg import FloatingPointRange, ParameterDescriptor, SetParametersResult

import tf2_ros
import tf2_geometry_msgs  # noqa: F401 - registers PoseStamped transform support on tf_buffer
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Path
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32


def rpy_from_quaternion(q):
    """Return (roll, pitch, yaw) in radians of a geometry_msgs/Quaternion."""
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    pitch = math.asin(sinp)
    return roll, pitch, yaw_from_quaternion(q)


def yaw_from_quaternion(q):
    """Extract the yaw (Z rotation) from a geometry_msgs/Quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class ControllerTFError(Exception):
    """The robot pose could not be resolved for longer than the TF timeout."""


class InvalidPath(Exception):
    """The requested path is empty or otherwise unusable."""


# Runtime-configurable parameters: name -> (mirroring attribute, default,
# (min, max) the value must stay within).
_DYNAMIC_PARAMS = {
    'lookahead_distance': ('_lookahead', 1.0, (0.0, 5.0)),
    'max_linear_velocity': ('_max_linear', 1.0, (0.0, 5.0)),
    'max_angular_velocity': ('_max_angular', 1.5, (0.0, 5.0)),
    # Arrival ramp (see module docstring / _speed_cap).
    'goal_reached_distance': ('_goal_reached_distance', 0.0, (0.0, 50.0)),
    'ramp_distance': ('_ramp_distance', 1.0, (0.0, 50.0)),
    'ramp_min_velocity': ('_ramp_min_velocity', 0.0, (0.0, 5.0)),
}

# FollowPath.controller_id that makes the whole path be driven in reverse.
REVERSE_CONTROLLER_ID = 'reverse'


class PathFollower(Node):
    def __init__(self):
        super().__init__('path_follower')

        # --- Parameters ---------------------------------------------------
        self._control_hz = self.declare_parameter('control_frequency', 20.0).value
        # _DYNAMIC_PARAMS are runtime-configurable (see _on_parameter_change);
        # the descriptor's range is just for introspection tools (e.g.
        # rqt_reconfigure) - the range is actually enforced by hand in the
        # callback, and at startup here.
        for name, (attr, default, (low, high)) in _DYNAMIC_PARAMS.items():
            descriptor = ParameterDescriptor(
                floating_point_range=[FloatingPointRange(from_value=low, to_value=high)])
            value = float(self.declare_parameter(name, default, descriptor).value)
            if not low <= value <= high:
                raise ValueError(f"'{name}' must be between {low} and {high} (got {value}).")
            setattr(self, attr, value)
        # Speed cap for reverse goals (controller_id == REVERSE_CONTROLLER_ID).
        self._max_reverse = abs(self.declare_parameter('max_reverse_velocity', 0.5).value)
        self._goal_tolerance = self.declare_parameter('goal_tolerance', 0.15).value
        # PID gains acting on the heading error to the lookahead point.
        self._kp = self.declare_parameter('kp', 1.5).value
        self._ki = self.declare_parameter('ki', 0.0).value
        self._kd = self.declare_parameter('kd', 0.1).value
        # Frame the robot's base lives in (TF lookup target).
        self._base_frame = self.declare_parameter('base_frame', 'base_link').value
        # Fixed frame every incoming path is transformed into on arrival, so the
        # robot's progress along it can be tracked as it moves.
        self._map_frame = self.declare_parameter('map_frame', 'FP_ENU0').value
        self._cmd_topic = self.declare_parameter('cmd_vel_topic', 'cmd_vel').value
        self._lookahead_topic = self.declare_parameter('lookahead_topic', 'lookahead_pose').value
        self._path_safety_topic = self.declare_parameter('path_safety_topic', 'path_safety').value
        self._path_safety = None
        # IMU used to detect the robot being upside down (|roll| > threshold),
        # in which case all published cmd_vel components are sign-inverted.
        # Only active with upside_down_inverse.
        self._upside_down_inverse = bool(
            self.declare_parameter('upside_down_inverse', False).value)
        self._imu_topic = self.declare_parameter('imu_topic', '/imu/data').value
        self._upside_down_roll = math.radians(
            self.declare_parameter('upside_down_roll_threshold', 160.0).value)
        self._upside_down = False

        # 'topic' -> subscribe to plan_topic; 'action' -> serve FollowPath.
        self._input_mode = self.declare_parameter('input_mode', 'action').value
        self._plan_topic = self.declare_parameter('plan_topic', 'plan').value
        self._action_name = self.declare_parameter('action_name', 'follow_path').value
        # How long TF may fail continuously before a goal is aborted (action mode).
        self._tf_timeout = self.declare_parameter('tf_failure_timeout', 1.0).value

        if self._input_mode not in ('topic', 'action'):
            raise ValueError(
                f"input_mode must be 'topic' or 'action', got '{self._input_mode}'")

        # --- Controller state ---------------------------------------------
        self._integral = 0.0         # PID integral accumulator
        self._prev_error = None      # PID previous error
        self._prev_time = None       # timestamp of previous tick
        self._current_speed = 0.0    # last commanded linear velocity (feedback)

        # --- TF -----------------------------------------------------------
        self._tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=120.0))
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._cmd_pub = self.create_publisher(TwistStamped, self._cmd_topic, 1)
        self._lookahead_pub = self.create_publisher(PoseStamped, self._lookahead_topic, 1)

        self._path_safety_pub = self.create_subscription(Float32, self._path_safety_topic, self._path_safety_cb, 1)
        if self._upside_down_inverse:
            self._imu_sub = self.create_subscription(
                Imu, self._imu_topic, self._imu_cb, qos_profile_sensor_data)
            if self._map_frame != self._base_frame:
                self.get_logger().warning(
                    f"upside_down_inverse is enabled with map_frame "
                    f"'{self._map_frame}' != base_frame '{self._base_frame}': "
                    f"this combination might be counterproductive when the "
                    f"robot is upside down.")

        self.add_on_set_parameters_callback(self._on_parameter_change)

        if self._input_mode == 'topic':
            self._setup_topic_mode()
        else:
            self._setup_action_mode()

    def _path_safety_cb(self, msg):
        self._path_safety = msg.data

    def _imu_cb(self, msg):
        roll, _, _ = rpy_from_quaternion(msg.orientation)
        upside_down = abs(roll) > self._upside_down_roll
        if upside_down != self._upside_down:
            self.get_logger().warning(
                f'Robot is {"UPSIDE DOWN" if upside_down else "upright again"} '
                f'(roll {math.degrees(roll):.1f} deg); cmd_vel signs '
                f'{"inverted" if upside_down else "restored"}.')
        self._upside_down = upside_down

    # -- mode setup --------------------------------------------------------
    def _setup_topic_mode(self):
        self._path = None
        self._plan_sub = self.create_subscription(
            Path, self._plan_topic, self._on_path, 1)
        self._timer = self.create_timer(1.0 / self._control_hz, self._timer_step)
        self.get_logger().info(
            f"path_follower [topic mode]: '{self._plan_topic}' -> '{self._cmd_topic}' "
            f"at {self._control_hz:.0f} Hz, lookahead={self._lookahead:.2f} m, "
            f"max_linear={self._max_linear:.2f} m/s, {self._ramp_info()}.")

    def _setup_action_mode(self):
        # Serialises goal execution: a preempting goal waits here until the
        # outgoing loop has exited, so only one control loop ever runs.
        self._exec_lock = threading.Lock()
        self._goal_lock = threading.Lock()
        # Newest accepted goal; any other goal is superseded by it. _exec_lock
        # is not FIFO, so waiting goals may get it in any order.
        self._latest_goal = None

        # Reentrant group + MultiThreadedExecutor so a new goal can be accepted
        # while the current goal's blocking control loop is still running.
        self._action_server = ActionServer(
            self,
            FollowPath,
            self._action_name,
            execute_callback=self._execute_callback,
            goal_callback=self._goal_callback,
            handle_accepted_callback=self._handle_accepted_callback,
            cancel_callback=self._cancel_callback,
            callback_group=ReentrantCallbackGroup())

        self.get_logger().info(
            f"path_follower [action mode]: serving '{self._action_name}' -> "
            f"'{self._cmd_topic}' at {self._control_hz:.0f} Hz, "
            f"lookahead={self._lookahead:.2f} m, max_linear={self._max_linear:.2f} m/s, "
            f"{self._ramp_info()}.")

    def _ramp_info(self):
        start = self._goal_reached_distance + self._ramp_distance
        return (f"arrival ramp {start:.2f} -> {self._goal_reached_distance:.2f} m "
                f"to {self._ramp_min_velocity:.2f} m/s")

    # -- dynamic parameters --------------------------------------------------
    def _on_parameter_change(self, params):
        """Validate and apply changes to the runtime-configurable parameters.

        Rejects the whole batch if any of _DYNAMIC_PARAMS falls outside its
        range, and logs an "old -> new" line for each one actually applied.
        """
        for param in params:
            if param.name not in _DYNAMIC_PARAMS:
                continue
            _, _, (low, high) = _DYNAMIC_PARAMS[param.name]
            if not (low <= param.value <= high):
                return SetParametersResult(
                    successful=False,
                    reason=(f"'{param.name}' must stay between {low} and {high} "
                            f"(got {param.value})."))

        for param in params:
            if param.name not in _DYNAMIC_PARAMS:
                continue
            attr = _DYNAMIC_PARAMS[param.name][0]
            old_value = getattr(self, attr)
            self.get_logger().info(f'{param.name}: {old_value} -> {param.value}')
            setattr(self, attr, float(param.value))

        return SetParametersResult(successful=True)

    # -- shared controller core -------------------------------------------
    def _reset_pid(self):
        self._integral = 0.0
        self._prev_error = None
        self._prev_time = None

    def _robot_pose(self, frame):
        """Return (x, y, yaw) of the base frame in ``frame``, or None on failure."""
        try:
            tf = self._tf_buffer.lookup_transform(
                frame, self._base_frame, rclpy.time.Time(),
                timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException as ex:
            self.get_logger().warning(
                f"TF {frame} <- {self._base_frame} unavailable: {ex}",
                throttle_duration_sec=2.0)
            return None
        t = tf.transform.translation
        return (t.x, t.y, yaw_from_quaternion(tf.transform.rotation))

    def _transform_path(self, path):
        """Transform ``path`` into ``self._map_frame`` once, up front.

        A single TF lookup is applied to every pose rather than re-resolving the
        path's frame on every control cycle, since the path is otherwise static
        data: if it arrived in a moving frame (e.g. ``base_link``), comparing a
        live robot pose against it every cycle would never show any progress.
        """
        if not path.poses:
            return path
        source_frame = path.header.frame_id
        if source_frame == self._map_frame:
            return path
        try:
            tf = self._tf_buffer.lookup_transform(
                self._map_frame, source_frame, path.header.stamp,
                timeout=Duration(seconds=0.2))
        except tf2_ros.TransformException as ex:
            raise InvalidPath(
                f"Could not transform path from '{source_frame}' to "
                f"'{self._map_frame}': {ex}")

        new_path = Path()
        new_path.header.stamp = path.header.stamp
        new_path.header.frame_id = self._map_frame
        new_path.poses = [
            tf2_geometry_msgs.do_transform_pose_stamped(ps, tf) for ps in path.poses
        ]
        return new_path

    def _find_lookahead(self, path, rx, ry):
        """Pick a point ~lookahead distance ahead along ``path`` from (rx, ry).

        Finds the path point nearest the robot, then walks forward until the
        lookahead distance is reached (or the end of the path), so the controller
        progresses along the path rather than cutting back toward the start.
        """
        poses = path.poses

        nearest_i = 0
        nearest_d2 = float('inf')
        for i, ps in enumerate(poses):
            dx = ps.pose.position.x - rx
            dy = ps.pose.position.y - ry
            d2 = dx * dx + dy * dy
            if d2 < nearest_d2:
                nearest_d2 = d2
                nearest_i = i

        target = poses[-1]
        for i in range(nearest_i, len(poses)):
            dx = poses[i].pose.position.x - rx
            dy = poses[i].pose.position.y - ry
            if math.hypot(dx, dy) >= self._lookahead:
                target = poses[i]
                break

        goal = poses[-1].pose.position
        dist_to_goal = math.hypot(goal.x - rx, goal.y - ry)
        return target.pose.position.x, target.pose.position.y, dist_to_goal

    def _speed_cap(self, dist_to_goal, max_linear):
        """Arrival-ramp speed cap at ``dist_to_goal`` from the path end.

        ``max_linear`` beyond goal_reached_distance + ramp_distance, linearly
        down to ramp_min_velocity at goal_reached_distance, held at
        ramp_min_velocity closer than that.
        """
        min_linear = min(self._ramp_min_velocity, max_linear)
        into_ramp = dist_to_goal - self._goal_reached_distance
        if into_ramp <= 0.0:
            return min_linear
        if into_ramp >= self._ramp_distance:
            return max_linear
        return min_linear + (max_linear - min_linear) * into_ramp / self._ramp_distance

    def _compute_command(self, path, pose, reverse=False):
        """Run one PID step. Returns (TwistStamped, distance_to_goal, goal_reached).

        With ``reverse`` the robot's rear is steered toward the lookahead point
        and the linear velocity is negated; the angular law is unchanged, since
        rotating the body turns its rear the same way as its front.
        """
        rx, ry, ryaw = pose
        px, py, dist_to_goal = self._find_lookahead(path, rx, ry)
        self._publish_lookahead(path.header.frame_id, px, py)

        if dist_to_goal <= self._goal_tolerance:
            return TwistStamped(), dist_to_goal, True

        # Heading error toward the lookahead point, measured from the robot's
        # direction of travel (its rear when reversing).
        travel_yaw = normalize_angle(ryaw + math.pi) if reverse else ryaw
        desired_yaw = math.atan2(py - ry, px - rx)
        error = normalize_angle(desired_yaw - travel_yaw)

        now = self.get_clock().now()
        dt = 1.0 / self._control_hz
        if self._prev_time is not None:
            dt = max((now - self._prev_time).nanoseconds * 1e-9, 1e-6)

        self._integral += error * dt
        derivative = 0.0
        if self._prev_error is not None:
            derivative = (error - self._prev_error) / dt

        angular = (self._kp * error
                   + self._ki * self._integral
                   + self._kd * derivative)
        angular = max(-self._max_angular, min(self._max_angular, angular))

        self._prev_error = error
        self._prev_time = now

        # Full speed when aligned, reduced for large heading error, capped by
        # the arrival ramp as the goal is approached.
        max_linear = self._max_reverse if reverse else self._max_linear
        linear = max_linear * max(0.0, math.cos(error))
        linear = min(linear, self._speed_cap(dist_to_goal, max_linear))
        linear = max(0.0, min(max_linear, linear))
        if reverse:
            linear = -linear

        cmd = TwistStamped()
        cmd.header.frame_id = self._base_frame  #"base_link"
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.twist.linear.x = linear
        cmd.twist.angular.z = angular
        return cmd, dist_to_goal, False

    def _path_safety_limitations(self):
        if self._path_safety is None:
            self.get_logger().warning("NO PATH SAFETY RECEIVED, RUNNING AT MAX LINEAR VEL", throttle_duration_sec=0.5)
            return self._max_linear
        return min(self._max_linear, self._min_linear_velocity_after_safety_limitations + (self._max_linear - self._min_linear_velocity_after_safety_limitations) * self._path_safety)

    def _publish_cmd(self, cmd):
        # Feedback reports the controller's speed along the path, pre-inversion.
        self._current_speed = cmd.twist.linear.x
        if self._upside_down:
            for vec in (cmd.twist.linear, cmd.twist.angular):
                vec.x, vec.y, vec.z = -vec.x, -vec.y, -vec.z
        self._cmd_pub.publish(cmd)

    def _publish_stop(self):
        self._publish_cmd(TwistStamped())

    def _publish_lookahead(self, frame_id, x, y):
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation.w = 1.0
        self._lookahead_pub.publish(pose)

    # -- topic mode --------------------------------------------------------
    def _on_path(self, msg: Path):
        if not msg.poses:
            self.get_logger().warning('Received empty path; stopping.')
            self._path = None
            self._publish_stop()
            return
        try:
            self._path = self._transform_path(msg)
        except InvalidPath as ex:
            self.get_logger().error(str(ex))
            self._path = None
            return
        self._reset_pid()

    def _timer_step(self):
        if self._path is None:
            return

        pose = self._robot_pose(self._path.header.frame_id)
        if pose is None:
            self._publish_stop()
            return

        cmd, _, reached = self._compute_command(self._path, pose)
        self._publish_cmd(cmd)
        if reached:
            self.get_logger().info('Goal reached; stopping.')
            self._path = None

    # -- action mode -------------------------------------------------------
    def _goal_callback(self, goal_request):
        # Empty paths are accepted so the client gets an INVALID_PATH result
        # rather than a bare rejection.
        return GoalResponse.ACCEPT

    def _handle_accepted_callback(self, goal_handle):
        with self._goal_lock:
            if self._latest_goal is not None and self._latest_goal.is_active:
                self.get_logger().info('New goal preempting current.')
            self._latest_goal = goal_handle
        # Non-blocking: schedules _execute_callback on the executor. It will
        # block on _exec_lock until the preempted loop has exited.
        goal_handle.execute()

    def _cancel_callback(self, goal_handle):
        return CancelResponse.ACCEPT

    def _execute_callback(self, goal_handle):
        with self._exec_lock:
            return self._follow_path(goal_handle)

    def _follow_path(self, goal_handle):
        result = FollowPath.Result()
        path = goal_handle.request.path
        reverse = goal_handle.request.controller_id == REVERSE_CONTROLLER_ID
        self.get_logger().info(
            f'Received a goal with {len(path.poses)} poses'
            f'{" (reverse)" if reverse else ""}, begin computing control.')

        period = 1.0 / self._control_hz
        tf_fail_start = None
        self._reset_pid()

        try:
            if not path.poses:
                raise InvalidPath('Received goal with empty path.')
            path = self._transform_path(path)

            while rclpy.ok():
                cycle_start = time.monotonic()

                if not goal_handle.is_active:
                    self.get_logger().debug('Goal no longer active. Stopping.')
                    self._publish_stop()
                    return result

                if goal_handle.is_cancel_requested:
                    self.get_logger().info('Cancel requested. Stopping the robot.')
                    self._publish_stop()
                    goal_handle.canceled()
                    result.error_msg = 'Goal canceled.'
                    return result

                with self._goal_lock:
                    preempted = self._latest_goal is not goal_handle
                if preempted:
                    # Don't stop: the incoming goal takes over immediately.
                    goal_handle.abort()
                    result.error_msg = 'Preempted by a new goal.'
                    return result

                pose = self._robot_pose(path.header.frame_id)
                if pose is None:
                    self._publish_stop()
                    if tf_fail_start is None:
                        tf_fail_start = cycle_start
                    elif cycle_start - tf_fail_start > self._tf_timeout:
                        raise ControllerTFError(
                            f'Could not resolve {path.header.frame_id} <- '
                            f'{self._base_frame} for {self._tf_timeout:.1f}s.')
                    dist_to_goal = float('nan')
                    reached = False
                else:
                    tf_fail_start = None
                    cmd, dist_to_goal, reached = self._compute_command(path, pose, reverse)
                    self._publish_cmd(cmd)

                feedback = FollowPath.Feedback()
                feedback.distance_to_goal = float(dist_to_goal)
                feedback.speed = float(self._current_speed)
                goal_handle.publish_feedback(feedback)

                if reached:
                    self.get_logger().info('Reached the goal!')
                    self._publish_stop()
                    goal_handle.succeed()
                    return result

                elapsed = time.monotonic() - cycle_start
                if elapsed > period:
                    self.get_logger().warning(
                        f'Control loop missed its desired rate of {self._control_hz:.2f} Hz. '
                        f'Current loop rate is {1.0 / elapsed:.2f} Hz.')
                else:
                    time.sleep(period - elapsed)

            # rclpy shutting down.
            self._publish_stop()
            return result

        except InvalidPath as ex:
            return self._abort(goal_handle, result,
                               FollowPath.Result.INVALID_PATH, str(ex))
        except ControllerTFError as ex:
            return self._abort(goal_handle, result,
                               FollowPath.Result.TF_ERROR, str(ex))
        except Exception as ex:  # noqa: BLE001 - surface anything else as UNKNOWN
            return self._abort(goal_handle, result,
                               FollowPath.Result.UNKNOWN, repr(ex))

    def _abort(self, goal_handle, result, error_code, message):
        self.get_logger().error(message)
        self._publish_stop()
        result.error_code = error_code
        result.error_msg = message
        if goal_handle.is_active:
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = PathFollower()
    # MultiThreadedExecutor is required in action mode so a preempting goal can
    # be handled while the current goal's control loop blocks; harmless in
    # topic mode.
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
