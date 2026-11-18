"""LeRobot teleoperator plugin: two SO-101 leader arms + keyboard base for the XLeRobot 2-wheel robot.

LeRobot imports installed packages named `lerobot_teleoperator_*` automatically, which registers
`--teleop.type=xlerobot_leader` for `lerobot-teleoperate` and `lerobot-record`.
"""

from .config_xlerobot_leader import XLerobotLeaderConfig
from .xlerobot_leader import XLerobotLeader

__all__ = ["XLerobotLeader", "XLerobotLeaderConfig"]
