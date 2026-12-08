"""This robot's docking: xlerobot_navigation's docking.launch.py with its tag-to-dock calibration and dock pose.

    ros2 launch butler_bringup docking.launch.py
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    share = Path(get_package_share_directory("butler_bringup"))
    navigation = Path(get_package_share_directory("xlerobot_navigation"))
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(navigation / "launch" / "docking.launch.py")),
                                 launch_arguments={"docking_params": str(share / "config" / "docking.yaml")}.items()),
    ])
