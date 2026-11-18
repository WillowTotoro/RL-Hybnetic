from launch.substitutions import Command

xacro_path = '/home/linsakul/ros2_ws_robot/src/kuka_kr210_rego/urdf/kuka_kr210.urdf.xacro'

try:
    urdf = Command(['xacro ', xacro_path]).perform(None)
    print(urdf)
except Exception as e:
    print(f"Error: {e}")
