import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import ExecuteProcess
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

from launch.actions import TimerAction
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    description_pkg_share = get_package_share_directory('hybnetic_description')
    bringup_pkg_share = get_package_share_directory('hybnetic_bringup')
    urdf_path = os.path.join(description_pkg_share, 'urdf', 'REGO_KR210_r2700.gazebo.urdf.xacro')

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': Command(['xacro ', urdf_path, ' use_gazebo:=false'])}],
        output='screen'
    )

    joint_state_publisher_node = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        output='screen'
    )

    joint_state_publisher_gui_node = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        output='screen'
    )    

    controllers_yaml = PathJoinSubstitution([bringup_pkg_share, "config", "ros2_controllers.yaml"])

    # controller_manager node
    controller_manager = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[{"robot_description": urdf_path}, controllers_yaml],
        output="screen"
    )

    # spawn controllers after manager is running
    joint_state_broadcaster_spawner = ExecuteProcess(
        cmd=["ros2", "run", "controller_manager", "spawner", "joint_state_broadcaster", "--controller-manager", "/controller_manager"],
        output="screen"
    )

    arm_controller_spawner = ExecuteProcess(
        cmd=["ros2", "run", "controller_manager", "spawner", "arm_controller", "--controller-manager", "/controller_manager"],
        output="screen"
    )

    rviz_config = os.path.join(bringup_pkg_share, 'rviz', 'display.rviz')
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', rviz_config]
    )

    # Launch RViz after 2 seconds delay to ensure params are ready
    delayed_rviz_node = TimerAction(period=2.0, actions=[rviz_node])

    return LaunchDescription([
        Node(package='hybnetic_bringup', executable='sim_coil', output='screen'),
        robot_state_publisher_node,
        #joint_state_publisher_gui_node,
        controller_manager,
        # joint_state_publisher_node,
        joint_state_broadcaster_spawner,
        arm_controller_spawner,
        delayed_rviz_node
    ])
