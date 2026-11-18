from setuptools import find_packages, setup

package_name = 'field_model'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    package_data={package_name: ['hybnetic_magnet_coeffs.npz']},
    include_package_data=True,
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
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
            "forward_field_mapping = field_model.forward_field_mapping:main",
            "control_mode = field_model.control_mode_node:main",
        ],
    },
)
