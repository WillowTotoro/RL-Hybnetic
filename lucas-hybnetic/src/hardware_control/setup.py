from setuptools import find_packages, setup

package_name = 'hardware_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/el6_prefs.json']),
    ],
    install_requires=[
        'setuptools',
        'python-can>=4.0.0',
        ],
    zip_safe=True,
    maintainer='posselli',
    maintainer_email='nick.posselli@utwente.nl',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            "el6_canopen_node = hardware_control.el6_canopen_node:main",
            "hw_test_gui = hardware_control.hw_test_gui:main",
            "hardware_bridge = hardware_control.hardware_bridge:main",
            "coil_canopen_node = hardware_control.coil_canopen_node:main",
        ],
    },
)
