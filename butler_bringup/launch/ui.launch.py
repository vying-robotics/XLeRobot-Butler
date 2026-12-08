"""This robot's UI: xlerobot_ui's ui.launch.py (Foxglove bridge, navigation skills) with its places and dock.

    ros2 launch butler_bringup ui.launch.py
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    share = Path(get_package_share_directory("butler_bringup"))
    ui = Path(get_package_share_directory("xlerobot_ui"))
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(ui / "launch" / "ui.launch.py")),
                                 launch_arguments={"places_file": str(share / "config" / "places.yaml")}.items()),
    ])
