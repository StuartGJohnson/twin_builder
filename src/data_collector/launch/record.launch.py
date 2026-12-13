"""Record a Unitree L2 session to an MCAP bag.

Starts the lidar driver (this package's lidar.launch.py) and
`ros2 bag record -s mcap` on the cloud and IMU topics.

The bag is written to <output_dir>/<YYYYmmdd_HHMMSS>_<scene>. Stop with Ctrl-C;
the recorder receives SIGINT and closes the bag cleanly.

Example:
  ros2 launch data_collector record.launch.py scene:=kitchen output_dir:=/data/bags

The driver publishes no raw-packet topic (only the assembled cloud, IMU and TF),
so raw packets cannot be recorded. Add /tf to `topics` to keep the IMU-to-lidar
transform the driver broadcasts.
"""

import os
import re
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

DEFAULT_TOPICS = 'unilidar/cloud unilidar/imu'


def _record(context):
    scene = LaunchConfiguration('scene').perform(context).strip() or 'test'
    output_dir = LaunchConfiguration('output_dir').perform(context).strip()
    topics_arg = LaunchConfiguration('topics').perform(context)

    # Keep the scene usable as part of a file name.
    scene = re.sub(r'[^A-Za-z0-9_.-]+', '_', scene)
    output_dir = os.path.abspath(os.path.expanduser(output_dir or os.getcwd()))
    os.makedirs(output_dir, exist_ok=True)
    bag_path = os.path.join(
        output_dir, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{scene}")

    # Space- or comma-separated; make names absolute so they match exactly.
    topics = ['/' + t.lstrip('/') for t in re.split(r'[\s,]+', topics_arg) if t]
    if not topics:
        raise RuntimeError('data_collector: no topics given to record')

    return [
        LogInfo(msg=f'Recording {" ".join(topics)} to {bag_path}'),
        ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-s', 'mcap', '-o', bag_path] + topics,
            output='screen',
        ),
    ]


def generate_launch_description():
    lidar_launch = os.path.join(
        get_package_share_directory('data_collector'), 'launch', 'lidar.launch.py')

    return LaunchDescription([
        DeclareLaunchArgument(
            'scene', default_value='test',
            description='Scene name, appended to the date-time in the bag name'),
        DeclareLaunchArgument(
            'output_dir', default_value='',
            description='Directory for the bag (empty: current working directory)'),
        DeclareLaunchArgument(
            'topics', default_value=DEFAULT_TOPICS,
            description='Space- or comma-separated topics to record'),
        DeclareLaunchArgument(
            'rviz', default_value='false',
            description='Also start rviz2 (passed to lidar.launch.py)'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(lidar_launch),
            launch_arguments={'rviz': LaunchConfiguration('rviz')}.items(),
        ),
        OpaqueFunction(function=_record),
    ])
