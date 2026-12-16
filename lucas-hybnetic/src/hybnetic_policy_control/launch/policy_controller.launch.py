"""Standalone policy_controller, e.g. for the tip task or an external planner.

Examples:
  ros2 launch hybnetic_policy_control policy_controller.launch.py
  ros2 launch hybnetic_policy_control policy_controller.launch.py task:=tip
  ros2 launch hybnetic_policy_control policy_controller.launch.py \
      policy:=my_pkg.rl:OnnxRollPolicy policy_params:='{"model": "/path/model.onnx"}'

Start bringup with position_control:=false (or controller:=policy) so that
position_controller does not publish the same topics.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('hybnetic_policy_control'), 'config', 'policy_controller.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('task', default_value='rotating', description="'rotating' or 'tip'"),
        DeclareLaunchArgument('policy', default_value='',
                              description="'package.module:Class' ('' = task default)"),
        DeclareLaunchArgument('policy_params', default_value='{}',
                              description='JSON object of policy constructor kwargs'),
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='YAML with watchdog / takeover / calibration params'),
        Node(
            package='hybnetic_policy_control',
            executable='policy_controller',
            name='policy_controller',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'task': ParameterValue(LaunchConfiguration('task'), value_type=str),
                    'policy': ParameterValue(LaunchConfiguration('policy'), value_type=str),
                    'policy_params': ParameterValue(
                        LaunchConfiguration('policy_params'), value_type=str),
                },
            ],
        ),
    ])
