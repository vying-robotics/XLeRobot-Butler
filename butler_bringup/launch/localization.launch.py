"""This robot's localization: xlerobot_navigation's localization.launch.py with its map and docked AMCL start.

    ros2 launch butler_bringup localization.launch.py                          # maps/home.yaml, AMCL starts docked
    ros2 launch butler_bringup localization.launch.py hardware:=ros2_control   # other arguments pass through
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = Path(get_package_share_directory("butler_bringup"))
    navigation = Path(get_package_share_directory("xlerobot_navigation"))
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=str(share / "maps" / "home.yaml")),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(navigation / "launch" / "localization.launch.py")),
                                 launch_arguments={"map": LaunchConfiguration("map"),
                                                   "amcl_params": str(share / "config" / "amcl_start.yaml")}.items()),
    ])
