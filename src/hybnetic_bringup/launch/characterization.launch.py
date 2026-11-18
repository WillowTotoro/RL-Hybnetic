"""
Characterization launch — starts ONLY the characterization GUI node.

Run hardware bringup first:
  ros2 launch hybnetic_bringup bringup.launch.py hardware:=true

Then in a second terminal:
  ros2 launch hybnetic_bringup characterization.launch.py
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='hybnetic_characterization',
            executable='characterization',
            name='characterization',
            output='screen',
        ),
    ])
