from setuptools import find_packages, setup

package_name = 'hybnetic_probelocalization'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='linsakul',
    maintainer_email='todo@utwente.nl',
    description='Local magnetic probe position tracking with known orientation',
    license='TODO',
    extras_require={'test': ['pytest']},
    entry_points={'console_scripts': [
        'record_csv = hybnetic_probelocalization.record_csv:main',
        'live_monitor = hybnetic_probelocalization.live_monitor:main',
    ]},
)
