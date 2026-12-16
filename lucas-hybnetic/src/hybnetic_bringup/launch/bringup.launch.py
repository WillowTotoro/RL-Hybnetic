import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, Shutdown, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution, AndSubstitution, NotSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    description_pkg = get_package_share_directory('hybnetic_description')
    bringup_pkg     = get_package_share_directory('hybnetic_bringup')

    urdf_xacro      = os.path.join(description_pkg, 'urdf', 'REGO_KR210_r2700.gazebo.urdf.xacro')
    rviz_config     = os.path.join(bringup_pkg, 'rviz', 'gazebo_bringup.rviz')
    controllers_yaml = os.path.join(bringup_pkg, 'config', 'ros2_controllers.yaml')

    hardware = LaunchConfiguration('hardware')
    robot_description_content = Command(['xacro ', urdf_xacro, ' use_gazebo:=false'])

    return LaunchDescription([

        # ── Launch arguments ──────────────────────────────────────────────
        DeclareLaunchArgument(
            'hardware', default_value='false',
            description='true = real hardware + RViz, false = simulation only'),
        DeclareLaunchArgument(
            'control_panel', default_value='true',
            description='false = run without the control panel for external controllers; RViz stays enabled'),
        DeclareLaunchArgument(
            'coil', default_value='false',
            description='true = start coil_canopen_node (requires second CAN adapter on can1)'),
        DeclareLaunchArgument(
            'position_control', default_value='false',
            description='true = start camera_tracker + position_controller'),
        DeclareLaunchArgument(
            'controller', default_value='position',
            description="With position_control:=true: 'position' = built-in P "
                        "position_controller, 'policy' = pluggable policy_controller"),
        DeclareLaunchArgument(
            'policy', default_value='',
            description="controller:=policy only: 'package.module:Class' "
                        "('' = ProportionalRollPolicy, same law as position_controller)"),
        DeclareLaunchArgument(
            'policy_params', default_value='{}',
            description='controller:=policy only: JSON object of policy constructor kwargs'),
        DeclareLaunchArgument(
            'camera_type', default_value='basler',
            description="Camera backend: 'basler' (pypylon/GigE) or 'flir' (aravis/USB3)"),

        DeclareLaunchArgument('joystick', default_value='false',
                              description='Start USB joystick input on /joy'),
        Node(package='joy', executable='joy_node', name='joy_node',
             condition=IfCondition(LaunchConfiguration('joystick')),
             parameters=[{'deadzone': 0.0, 'autorepeat_rate': 30.0}],
             output='screen'),

        # CAN / motor args (only relevant when hardware:=true)
        DeclareLaunchArgument('channel',     default_value='can1'),
        DeclareLaunchArgument('node_ids',    default_value='[2, 3, 4, 5]'),
        DeclareLaunchArgument('joint_names',
            default_value="['joint1','joint2','joint3','joint4']"),
        DeclareLaunchArgument('gear_ratio',  default_value='15.0'),

        # ── Common: robot state publisher ─────────────────────────────────
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{'robot_description': robot_description_content}],
        ),

        # ── Sim-only: ros2_control drives all joints from panel commands ──
        # arm_controller accepts a 14-element Float64MultiArray:
        #   [j1..j6, magnet_1..4, magnet_1_dummy..4_dummy]
        # joint_state_broadcaster re-publishes positions to /joint_states
        # so RViz and the field model both see the current magnet angles.
        Node(
            package='controller_manager',
            executable='ros2_control_node',
            name='controller_manager',
            parameters=[
                {'robot_description': robot_description_content},
                controllers_yaml,
            ],
            output='screen',
            condition=UnlessCondition(hardware),
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'controller_manager', 'spawner',
                 'joint_state_broadcaster', '--controller-manager', '/controller_manager'],
            output='screen',
            condition=UnlessCondition(hardware),
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'controller_manager', 'spawner',
                 'arm_controller', '--controller-manager', '/controller_manager'],
            output='screen',
            condition=UnlessCondition(hardware),
        ),

        # Ideal simulated coil shares the real driver's feedback interface.
        # Keep the existing hybrid option (simulated joints + real coil) exclusive.
        Node(
            package='hybnetic_bringup',
            executable='sim_coil',
            name='sim_coil',
            output='screen',
            condition=IfCondition(AndSubstitution(
                NotSubstitution(hardware),
                NotSubstitution(LaunchConfiguration('coil')))),
        ),

        # ── Hardware-only: real motor driver ─────────────────────────────
        Node(
            package='hardware_control',
            executable='el6_canopen_node',
            name='el6_canopen',
            output='screen',
            condition=IfCondition(hardware),
            parameters=[{
                'channel':             LaunchConfiguration('channel'),
                'node_ids':            LaunchConfiguration('node_ids'),
                'joint_names':         LaunchConfiguration('joint_names'),
                'gear_ratio':          LaunchConfiguration('gear_ratio'),
                # motors 3&4 physically inverted relative to 1&2
                'dir_signs':           [1, 1, -1, -1],
                'dump_pdo_maps':       False,
                'ensure_pdo_mapping':  False,   # mapping is in NVM, skip check
                'safe_on_shutdown':    True,    # goes to safe position (max 10s), then disables drives
                # Drive motion limits live in el6_canopen_node.py declare_parameter defaults
            }],
        ),

        # ── Hardware-only: CAN feedback → /joint_states ───────────────────
        Node(
            package='hardware_control',
            executable='hardware_bridge',
            name='hardware_bridge',
            output='screen',
            condition=IfCondition(hardware),
        ),

        # ── Coil driver on can0 (old adapter), motor drives on can1 (new adapter)
        # Enable with: ros2 launch ... coil:=true
        Node(
            package='hardware_control',
            executable='coil_canopen_node',
            name='coil_canopen',
            output='screen',
            condition=IfCondition(LaunchConfiguration('coil')),
            parameters=[{
                'channel':    'can0',
                'node_id':    6,
                'rated_amps': 60.0,
                'max_amps':   14.0,
            }],
        ),

        # ── Field model: actual field from magnet joint states ────────────
        Node(
            package='field_model',
            executable='forward_field_mapping',
            name='forward_field_mapping',
            output='screen',
        ),

        # ── Control mode node: field / force / rotating control, one mode at a
        # time via the `mode` parameter ('off'|'field'|'force'|'rotating') — the
        # merged node owns exactly one publisher per output topic, so cross-mode
        # command racing is structurally impossible (see control_mode_node.py).
        # Toggle via: ros2 param set /control_mode mode field
        # Trigger a force solve via: ros2 service call /control_mode/force_solve std_srvs/srv/Trigger
        Node(
            package='field_model',
            executable='control_mode',
            name='control_mode',
            output='screen',
            condition=IfCondition(hardware),
            parameters=[{
                'hardware_mode': True,
                'mode':          'off',
                # field
                'field.desired_field': [0.01, 0.0, 0.0],
                # force
                'force.target_source':     'manual',
                'force.target_position':   [0.0, 0.0, 0.0],
                'force.desired_direction': [0.0, 0.0, 1.0],
                'force.I_max':             10.0,
                'force.n_starts':          5,
                'force.w_par':             5.0,
                'force.w_perp':            1.0,
                'force.w_sign':            100.0,
                'force.w_field_dir':       5.0,
                'force.w_field_sign':      100.0,
                'force.w_field_mag':       1.0,
                'force.B_min_field':       0.005,
                'force.solve_continuously': False,
                'force.solve_rate':         5.0,
                # rotating
                'rotating.omega':                0.628,   # rad/s (0.2π)
                'rotating.k_phase':              1.5,
                'rotating.omega_max':            6.597,   # rad/s (2.1π)
                'rotating.max_accel':            2.0,     # rad/s²
                'rotating.align_tol':            0.025,   # rad ≈ 1.5°
                'rotating.B_mag':                10e-3,   # T — startup field magnitude
                'rotating.resolve_axis_thr':     15.0,    # deg — re-solve when axis drifts > this from last solve
                'rotating.M':                    16,
                'rotating.n_starts':             8,
                'rotating.I_max':                10.0,    # A
                'rotating.dir_switch_thr_deg':   10.0,
                'rotating.mag_switch_thr_frac':  0.10,
                'rotating.resolve_dir_thr_deg':  10.0,
                'rotating.resolve_mag_thr_frac': 0.10,
            }],
        ),
        Node(
            package='field_model',
            executable='control_mode',
            name='control_mode',
            output='screen',
            condition=UnlessCondition(hardware),
            parameters=[{
                'hardware_mode': False,
                'mode':          'off',
                'field.desired_field': [0.01, 0.0, 0.0],
                'force.target_source':     'manual',
                'force.target_position':   [0.0, 0.0, 0.0],
                'force.desired_direction': [0.0, 0.0, 1.0],
                'force.I_max':             10.0,
                'force.n_starts':          5,
                'force.w_par':             5.0,
                'force.w_perp':            1.0,
                'force.w_sign':            100.0,
                'force.w_field_dir':       5.0,
                'force.w_field_sign':      100.0,
                'force.w_field_mag':       1.0,
                'force.B_min_field':       0.005,
                'force.solve_continuously': False,
                'force.solve_rate':         5.0,
                'rotating.omega':                0.628,
                'rotating.k_phase':              1.5,
                'rotating.omega_max':            6.597,
                'rotating.max_accel':            2.0,
                'rotating.align_tol':            0.025,
                'rotating.B_mag':                10e-3,
                'rotating.resolve_axis_thr':     15.0,
                'rotating.M':                    16,
                'rotating.n_starts':             8,
                'rotating.I_max':                10.0,
                'rotating.dir_switch_thr_deg':   10.0,
                'rotating.mag_switch_thr_frac':  0.10,
                'rotating.resolve_dir_thr_deg':  10.0,
                'rotating.resolve_mag_thr_frac': 0.10,
            }],
        ),

        # ── Field visualization arrows in RViz ────────────────────────────
        Node(
            package='hybnetic_visualization',
            executable='field_visualizer',
            name='field_visualizer',
            output='screen',
        ),

        # ── Control panel ─────────────────────────────────────────────────
        # hardware_mode controls motor command routing (JointState vs Float64MultiArray).
        # UI is identical in both modes (safety buttons always shown).
        Node(
            package='hybnetic_control_panel',
            executable='control_panel',
            name='control_panel',
            output='screen',
            condition=IfCondition(LaunchConfiguration('control_panel')),
            parameters=[{'hardware_mode': LaunchConfiguration('hardware')}],
            on_exit=[Shutdown()],   # closing the GUI shuts down the entire launch
        ),

        # ── Position control: camera tracker + controller ─────────────────
        Node(
            package='hybnetic_tracking',
            executable='camera_tracker',
            name='camera_tracker',
            output='screen',
            condition=IfCondition(LaunchConfiguration('position_control')),
            parameters=[{
                # camera
                'camera_type': LaunchConfiguration('camera_type'),
                'frame_rate':  30.0,
                'show_window': False,
                # detection
                'threshold':   90,
                'min_area':    30.0,    # px²
                'max_area':    2000.0,  # px²
                # workspace calibration
                'oct_cx':      508.0,   # px
                'oct_cy':      494.0,   # px
                'oct_radius':  510.0,   # px
            }],
        ),
        Node(
            package='hybnetic_position_control',
            executable='position_controller',
            name='position_controller',
            output='screen',
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('position_control'), "' == 'true' and '",
                LaunchConfiguration('controller'), "' == 'position'"])),
            parameters=[{
                # calibration
                'px_per_m':    2611.5,
                'oct_cx':      508.0,   # px — must match camera_tracker
                'oct_cy':      494.0,   # px — must match camera_tracker
                'workspace_y': 0.135,   # m
                # field
                # control loop
                'deadzone_m':  0.006,   # m (≈15.6 px)
                'k_omega':     15.0,    # rad/s per m
                'omega_max':   1.0,     # rad/s
            }],
        ),
        # Pluggable replacement for position_controller (same topics; never run both).
        Node(
            package='hybnetic_policy_control',
            executable='policy_controller',
            name='policy_controller',
            output='screen',
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('position_control'), "' == 'true' and '",
                LaunchConfiguration('controller'), "' == 'policy'"])),
            parameters=[{
                'task':          'rotating',
                # value_type=str: '' and '{...}' must not be YAML-parsed.
                'policy':        ParameterValue(LaunchConfiguration('policy'), value_type=str),
                'policy_params': ParameterValue(
                    LaunchConfiguration('policy_params'), value_type=str),
                # calibration — must match camera_tracker, as for position_controller
                'px_per_m':      2611.5,
                'oct_cx':        508.0,
                'oct_cy':        494.0,
                'workspace_y':   0.135,
                'control_rate':  10.0,
            }],
        ),

        # ── RViz ─────────────────────────────────────────────────────────
        TimerAction(period=2.0, actions=[
            Node(
                package='rviz2',
                executable='rviz2',
                name='rviz2',
                output='screen',
                arguments=['-d', rviz_config],
            ),
        ]),
    ])
