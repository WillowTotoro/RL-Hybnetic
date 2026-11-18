from setuptools import setup
import os
from glob import glob

package_name = 'hybnetic_description'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/hybnetic_description']),
        ('share/hybnetic_description', ['package.xml']),
        (os.path.join('share', 'hybnetic_description', 'launch'), glob('launch/*.py')),
        (os.path.join('share', 'hybnetic_description', 'urdf'), glob('urdf/*')),
        (os.path.join('share', package_name, 'meshes/visual'), glob('meshes/visual/*')),
        (os.path.join('share', package_name, 'meshes/collision'), glob('meshes/collision/*')),
        (os.path.join('share', package_name, 'meshes/kr210_r2700_2/visual'), glob('meshes/kr210_r2700_2/visual/*')),
        (os.path.join('share', package_name, 'meshes/kr210_r2700_2/collision'), glob('meshes/kr210_r2700_2/collision/*')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='your@email.com',
    description='Minimal description for KUKA KR210 arm using xacro and RViz2',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [],
    },
)
