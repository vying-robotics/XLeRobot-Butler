from dataclasses import dataclass, field

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("xlerobot_leader")
@dataclass
class XLerobotLeaderConfig(TeleoperatorConfig):
    """Two SO-101 leader arms for the XLeRobot arms, plus keyboard keys for the 2-wheel base."""

    # Serial ports of the two leader arms (stable udev names, see docs/hardware.md).
    left_arm_port: str = "/dev/leader_left"
    right_arm_port: str = "/dev/leader_right"

    # Must match the follower's `--robot.use_degrees`. This project uses degrees everywhere (LeRobot, ROS 2 driver,
    # datasets), so run the follower with `--robot.use_degrees=true` (XLeRobot's own default is False: -100..100)
    use_degrees: bool = True

    num_read_retries: int = 2

    # Drive base from the keyboard (needs a desktop session for key listener).
    use_keyboard_base: bool = True

    # Same keys as XLeRobot's 2-wheel keyboard teleop.
    teleop_keys: dict[str, str] = field(
        default_factory=lambda: {
            "forward": "i",
            "backward": "k",
            "rotate_left": "u",
            "rotate_right": "o",
            "speed_up": "n",
            "speed_down": "m",
        }
    )

    # Base speed levels: linear in m/s, angular in deg/s (XLeRobot's values). Start from slowest
    speed_levels: list[dict[str, float]] = field(
        default_factory=lambda: [
            {"linear": 0.1, "angular": 30.0},
            {"linear": 0.2, "angular": 60.0},
            {"linear": 0.3, "angular": 90.0},
        ]
    )
