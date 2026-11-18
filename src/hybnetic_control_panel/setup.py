from setuptools import find_packages, setup

package_name = 'hybnetic_control_panel'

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
    description='Interactive GUI for manual and inverse field control testing',
    license='TODO',
    entry_points={
        'console_scripts': [
            # Format: "command_name = package_name.module_name:function_name"
            # This means: ros2 run hybnetic_control_panel control_panel
            #             → calls main() in control_panel.py
            'control_panel = hybnetic_control_panel.control_panel:main',
        ],
    },
)
