from setuptools import find_packages, setup

package_name = 'hybnetic_characterization'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/field_sequence.yaml']),
    ],
    package_data={
        package_name: ['calibration/*.set'],
    },
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='linsakul',
    maintainer_email='todo@utwente.nl',
    description='Field characterization tool for the HybNetic magnetic actuation system',
    license='TODO',
    entry_points={
        'console_scripts': [
            'characterization = hybnetic_characterization.characterization_node:main',
            'field_sequence = hybnetic_characterization.field_sequence_node:main',
        ],
    },
)
