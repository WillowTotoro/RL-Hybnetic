from setuptools import find_packages, setup

package_name = 'hybnetic_tracking'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='linsakul',
    maintainer_email='todo@utwente.nl',
    description='Camera-based tracking for the HybNetic magnetic actuation system',
    license='TODO',
    entry_points={
        'console_scripts': [
            # Step 1: standalone camera viewer (no ROS2)
            'viewer = hybnetic_tracking.viewer:main',
            # Step 2: ROS2 node — publishes frames as sensor_msgs/Image
            'camera_node = hybnetic_tracking.camera_node:main',
            # Step 3: tracker — subscribes to image_raw, publishes pose + debug image
            'tracker_node = hybnetic_tracking.tracker_node:main',
            # Combined: camera capture + tracker in one process (no intermediate topic)
            'camera_tracker = hybnetic_tracking.camera_tracker_node:main',
            # FLIR colour tracker: HSV red segmentation on Blackfly S
            'flir_tracker = hybnetic_tracking.flir_tracker_node:main',
            # Bare magnet in an open half of the colon phantom, from a photo or video (no ROS2)
            'open_channel = hybnetic_tracking.open_channel:main',
        ],
    },
)
