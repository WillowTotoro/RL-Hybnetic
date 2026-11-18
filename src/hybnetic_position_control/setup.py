from setuptools import find_packages, setup

package_name = 'hybnetic_position_control'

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
    maintainer='HybNetic',
    maintainer_email='lukas.masjosthusmann@gmail.com',
    description='Closed-loop position controller for the HybNetic rolling robot',
    license='TODO',
    entry_points={
        'console_scripts': [
            'position_controller = hybnetic_position_control.position_controller_node:main',
        ],
    },
)
