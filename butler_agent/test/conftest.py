"""Skip ROS tests where rclpy isn't installed (planner evaluation env on workstation)."""
import importlib.util

collect_ignore = [] if importlib.util.find_spec("rclpy") else ["test_ros_executor.py"]
