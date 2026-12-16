from glob import glob

from setuptools import find_packages, setup

package_name = 'hybnetic_policy_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='HybNetic',
    maintainer_email='lukas.masjosthusmann@gmail.com',
    description='Pluggable closed-loop policy controller with watchdog and human takeover',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'policy_controller = hybnetic_policy_control.policy_controller_node:main',
        ],
    },
)
