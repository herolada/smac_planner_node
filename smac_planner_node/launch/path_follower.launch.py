"""Launch the path_follower node."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Arrival-ramp parameters exposed as launch arguments. Left empty (the default),
# the value from params_file is used; set, it overrides it.
RAMP_ARGS = {
    'goal_reached_distance':
        'Distance (m) before the path end at which higher-level nodes consider '
        'the goal reached; the ramp ends here at ramp_min_velocity.',
    'ramp_distance':
        'Length (m) of the linear speed ramp before goal_reached_distance.',
    'ramp_min_velocity':
        'Speed (m/s) the ramp ends at, held until the path end.',
}


def _launch_follower(context):
    overrides = {}
    for name in RAMP_ARGS:
        value = LaunchConfiguration(name).perform(context).strip()
        if value:
            overrides[name] = float(value)

    parameters = [LaunchConfiguration('params_file')]
    if overrides:
        parameters.append(overrides)

    return [Node(
        package='smac_planner_node',
        executable='path_follower.py',
        name='path_follower',
        output='screen',
        parameters=parameters,
    )]


def generate_launch_description():
    pkg_share = get_package_share_directory('smac_planner_node')
    default_params = os.path.join(pkg_share, 'config', 'path_follower.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='Full path to the parameter file for path_follower',
        ),
        *[DeclareLaunchArgument(
            name, default_value='',
            description=f'{desc} Empty = take it from params_file.')
          for name, desc in RAMP_ARGS.items()],
        OpaqueFunction(function=_launch_follower),
    ])
