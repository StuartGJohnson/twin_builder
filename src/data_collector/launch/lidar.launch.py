"""Run the Unitree L2 driver (unitree_lidar_ros2) with this rig's settings.

Moved here from unilidar_sdk2's launch_custom.py so the upstream submodule stays
unmodified. rviz2 is optional (rviz:=true) and uses the driver's view.rviz.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    rviz_arg = DeclareLaunchArgument(
        'rviz',
        default_value='false',
        description='Launch rviz2 with the unitree_lidar_ros2 view config'
    )

    lidar_node = Node(
        package='unitree_lidar_ros2',
        executable='unitree_lidar_ros2_node',
        name='unitree_lidar_ros2_node',
        output='screen',
        parameters=[
            {'initialize_type': 2},
            {'work_mode': 0},
            {'use_system_timestamp': False},
            {'range_min': 0.0},
            {'range_max': 100.0},
            {'cloud_scan_num': 18},

            {'serial_port': '/dev/ttyACM0'},
            {'baudrate': 4000000},

            {'lidar_port': 6101},
            {'lidar_ip': '192.168.1.62'},
            {'local_port': 6201},
            {'local_ip': '192.168.1.16'},

            {'cloud_frame': 'unilidar_lidar'},
            {'cloud_topic': 'unilidar/cloud'},
            {'imu_frame': 'unilidar_imu'},
            {'imu_topic': 'unilidar/imu'},
        ]
    )

    rviz_config_file = os.path.join(
        get_package_share_directory('unitree_lidar_ros2'), 'view.rviz')
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config_file],
        output='log',
        condition=IfCondition(LaunchConfiguration('rviz'))
    )

    return LaunchDescription([rviz_arg, lidar_node, rviz_node])
