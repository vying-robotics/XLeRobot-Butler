import logging
from functools import cached_property
from typing import Any

from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
from lerobot.teleoperators.teleoperator import Teleoperator

from .config_xlerobot_leader import XLerobotLeaderConfig

logger = logging.getLogger(__name__)


class XLerobotLeader(Teleoperator):
    """Two SO-101 leader arms + keyboard base, producing actions named like the `xlerobot_2wheels` robot

    Leader joint `shoulder_pan.pos` on the left arm becomes `left_arm_shoulder_pan.pos`,
    Leader joint `shoulder_pan.pos` on the right arm becomes `right_arm_shoulder_pan.pos`,
    Keyboard adds `x.vel` (m/s)  and `theta.vel` (deg/s) for the differential-drive base
    (always present, 0 without keyboard: datasets need the same action keys either way)
    Actuated for LeRobot's DAgger handover (feedback_features, send_feedback, enable/disable_torque):
        on pause leaders are driven to the followers' last target, then go limp for the correction
    """

    config_class = XLerobotLeaderConfig
    name = "xlerobot_leader"

    def __init__(self, config: XLerobotLeaderConfig):
        super().__init__(config)
        self.config = config

        def arm_config(side: str, port: str) -> SOLeaderTeleopConfig:
            return SOLeaderTeleopConfig(
                id=f"{config.id}_{side}" if config.id else f"xlerobot_leader_{side}",
                calibration_dir=config.calibration_dir,
                port=port,
                use_degrees=config.use_degrees,
                num_read_retries=config.num_read_retries,
            )

        self.left_arm = SOLeader(arm_config("left", config.left_arm_port))
        self.right_arm = SOLeader(arm_config("right", config.right_arm_port))
        self.keyboard = KeyboardTeleop(KeyboardTeleopConfig()) if config.use_keyboard_base else None

        self.speed_index = 0
        self._prev_keys: set = set()

    @cached_property
    def action_features(self) -> dict[str, type]:
        features = {f"left_arm_{k}": v for k, v in self.left_arm.action_features.items()}
        features.update({f"right_arm_{k}": v for k, v in self.right_arm.action_features.items()})
        features.update({"x.vel": float, "theta.vel": float})
        return features

    @cached_property
    def feedback_features(self) -> dict[str, type]:
        return {k: v for k, v in self.action_features.items() if k.endswith(".pos")}

    @property
    def is_connected(self) -> bool:
        # Keyboard is optional: arm teleop keeps working if no key listener can start
        return self.left_arm.is_connected and self.right_arm.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def connect(self, calibrate: bool = True) -> None:
        self.left_arm.connect(calibrate)
        self.right_arm.connect(calibrate)
        if self.keyboard is not None:
            self.keyboard.connect()
            if not self.keyboard.is_connected:
                logger.warning("Keyboard listener unavailable: the base will not move (arms still work).")
        logger.info(f"{self} connected.")

    def calibrate(self) -> None:
        self.left_arm.calibrate()
        self.right_arm.calibrate()

    def configure(self) -> None:
        self.left_arm.configure()
        self.right_arm.configure()

    def _base_action(self) -> dict[str, float]:
        keys = set()
        if self.keyboard is not None and self.keyboard.is_connected:
            keys = set(self.keyboard.get_action())
        k = self.config.teleop_keys
        pressed_now = keys - self._prev_keys  # change speed once per key press, not every loop
        self._prev_keys = keys
        if k["speed_up"] in pressed_now:
            self.speed_index = min(self.speed_index + 1, len(self.config.speed_levels) - 1)
        if k["speed_down"] in pressed_now:
            self.speed_index = max(self.speed_index - 1, 0)
        level = self.config.speed_levels[self.speed_index]

        x_vel = 0.0
        theta_vel = 0.0
        if k["forward"] in keys:
            x_vel += level["linear"]
        if k["backward"] in keys:
            x_vel -= level["linear"]
        if k["rotate_left"] in keys:
            theta_vel += level["angular"]
        if k["rotate_right"] in keys:
            theta_vel -= level["angular"]
        return {"x.vel": x_vel, "theta.vel": theta_vel}

    def get_action(self) -> dict[str, Any]:
        action = {f"left_arm_{k}": v for k, v in self.left_arm.get_action().items()}
        action.update({f"right_arm_{k}": v for k, v in self.right_arm.get_action().items()})
        action.update(self._base_action())  # zeros when the keyboard base is off
        return action

    def _arms(self, values: dict[str, Any]) -> list[tuple[SOLeader, dict[str, Any]]]:
        """Split robot-style keys per leader arm (`left_arm_elbow_flex.pos` -> left arm `elbow_flex.pos`), base keys dropped."""
        return [(arm, {k.removeprefix(prefix): v for k, v in values.items() if k.startswith(prefix)})
                for arm, prefix in ((self.left_arm, "left_arm_"), (self.right_arm, "right_arm_"))]

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        """Drive leader joints to target positions (same units as actions), needs enable_torque() first."""
        for arm, goals in self._arms(feedback):
            if goals:
                arm.send_feedback(goals)

    def enable_torque(self) -> None:
        """Hold leaders where they are: goal = present position before torque on (a stale goal would jerk arm)."""
        for arm in (self.left_arm, self.right_arm):
            arm.bus.sync_write("Goal_Position", arm.bus.sync_read("Present_Position"))
            arm.enable_torque()

    def disable_torque(self) -> None:
        """Leaders go limp for hand guiding (they sag if let go: hold them or return them to rest first)."""
        for arm in (self.left_arm, self.right_arm):
            arm.disable_torque()

    def disconnect(self) -> None:
        self.left_arm.disconnect()
        self.right_arm.disconnect()
        if self.keyboard is not None and self.keyboard.is_connected:
            self.keyboard.disconnect()
        logger.info(f"{self} disconnected.")
