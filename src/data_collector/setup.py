from glob import glob

from setuptools import setup

package_name = 'data_collector'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Stuart Johnson',
    description='Launch files that record Unitree L2 lidar and IMU data to MCAP bags.',
    license='BSD-3-Clause',
)
