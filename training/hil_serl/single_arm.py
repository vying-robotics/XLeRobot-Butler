"""One arm of the XLeRobot as a LeRobot robot for HIL-SERL (rl/gym_manipulator.py): robot type xlerobot_single_arm.

Wraps xlerobot_2wheels (both Feetech buses, as record_real.sh and dagger_real.sh open them) and shows LeRobot's
    HIL-SERL env one SO-101-style arm (config `arm: left | right`):
    joints       shoulder_pan ... wrist_roll in URDF degrees, gripper as closure percent (arms.py conventions),
                 so LeRobot's placo kinematics works on training/hil_serl/urdf/xlerobot_<arm>_arm.urdf directly;
    bus          `bus.motors` (the env takes joint names from it), `bus.sync_read("Present_Position")` and
                 `bus.sync_write("Goal_Position", ...)` (the env's reset_follower_position) in the same units,
                 writes going through send_action's step limits;
    other arm    held where it was at connect (start with both arms at rest), its goal re-sent with every command;
    base         x.vel = theta.vel = 0 in every command (wheels stopped);
    cameras      the ones configured (head + this arm's wrist for the first tasks).
Step limits, both kept: max_command_step_deg (8): each command moves arm from its measured position toward
    the env's target by one common fraction, so no joint moves more than 8 deg (arms.scale_step; gripper exempt),
    then xlerobot_2wheels' own max_relative_target (15, DAgger's MAX_STEP) against measured position,
    which this keeps from triggering.
    Not a per-joint clip from last command:
        that bent the arm's path and let commands run ahead of a slow arm into the 15 deg clamp;
        with the leader tracking the sent command it drove target past the leader to the reach limit,
        where IK flips (jog crash; sim_jog.py).
Disconnect: this arm glides back to its pose at connect (rest) through the same step limits before the buses close
    (xlerobot_2wheels turns torque off on disconnect: the arm would drop where the env left it), as LeRobot's DAgger
    returns to its initial position.
The leader adapter (leader_ee.py) finds this view through ACTIVE[arm] (follower pose for its guard and tracking).
"""
from dataclasses import dataclass, field
import time
from typing import Any

from arms import ARMS, from_urdf, MOTORS, scale_step, to_urdf
from lerobot.cameras import CameraConfig
from lerobot.robots import Robot, RobotConfig
from lerobot_robot_xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig

ACTIVE: dict[str, "XLeRobotSingleArm"] = {}   # arm -> connected view (for leader_ee.py)


@RobotConfig.register_subclass("xlerobot_single_arm")
@dataclass
class XLeRobotSingleArmConfig(RobotConfig):
    arm: str = "right"
    port1: str = "/dev/xlerobot_left"            # bus 1: left arm (head servos not opened)
    port2: str = "/dev/xlerobot_right"           # bus 2: right arm + wheels
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    max_command_step_deg: float = 8.0
    command_reference_timeout_s: float = 0.5
    max_relative_target: float = 15.0
    hold_other_arm: bool = True
    return_home_s: float = 3.0                   # glide back to the pose at connect on disconnect; 0 = don't
    wheel_radius: float = 0.062
    wheelbase: float = 0.518

    def __post_init__(self):
        super().__post_init__()
        if self.arm not in ARMS:
            raise ValueError(f"arm must be left or right, not {self.arm!r}")


class _ArmBus:
    """What the HIL-SERL env uses of a motors bus, in the view's units, for one arm."""

    def __init__(self, view: "XLeRobotSingleArm"):
        self.view = view
        self.motors = {m: None for m in MOTORS}   # names only: the env reads the keys

    def sync_read(self, data_name: str, motors=None) -> dict[str, float]:
        if data_name != "Present_Position":
            raise NotImplementedError(f"single-arm view reads Present_Position only, not {data_name}")
        return {m: v for m, v in ((k[:-len(".pos")], v) for k, v in self.view.arm_view_positions().items())}

    def sync_write(self, data_name: str, values: dict[str, float], **_) -> None:
        if data_name != "Goal_Position":
            raise NotImplementedError(f"single-arm view writes Goal_Position only, not {data_name}")
        self.view.send_action({f"{m}.pos": v for m, v in values.items()})


class XLeRobotSingleArm(Robot):
    config_class = XLeRobotSingleArmConfig
    name = "xlerobot_single_arm"

    def __init__(self, config: XLeRobotSingleArmConfig, inner: Any = None):
        super().__init__(config)
        self.config, self.arm = config, ARMS[config.arm]
        self.inner = inner if inner is not None else XLerobot2Wheels(XLerobot2WheelsConfig(
            id=config.id or "xlerobot", port1=config.port1, port2=config.port2, use_degrees=True, use_head=False,
            max_relative_target=config.max_relative_target, cameras=config.cameras,
            wheel_radius=config.wheel_radius, wheelbase=config.wheelbase))
        self.bus = _ArmBus(self)
        self._other_hold: dict[str, float] = {}
        self._home: dict[str, float] = {}
        self._last_command: dict[str, float] = {}
        self._last_command_time = 0.0
        self._last_target: dict[str, float] = {}   # env's last requested joints (its IK solution), robot keys

    @property
    def cameras(self) -> dict:
        return self.inner.cameras

    @property
    def observation_features(self) -> dict:
        cams = {k: (c.height, c.width, 3) for k, c in self.config.cameras.items()}
        return {**{f"{m}.pos": float for m in MOTORS}, **cams}

    @property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def is_connected(self) -> bool:
        return self.inner.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.inner.is_calibrated

    def connect(self, calibrate: bool = True) -> None:
        self.inner.connect(calibrate)
        other = ARMS[self.arm.other]
        self._other_hold = {k: v for k, v in self.robot_positions(other).items() if not k.endswith("gripper.pos")}
        self._home = self.arm_view_positions()
        ACTIVE[self.arm.side] = self

    def calibrate(self) -> None:
        self.inner.calibrate()

    def configure(self) -> None:
        self.inner.configure()

    def robot_positions(self, arm=None) -> dict[str, float]:
        """Measured joints of an arm (default this one) in robot keys and LeRobot units, from its bus only."""
        arm = arm or self.arm
        bus = getattr(self.inner, arm.bus)
        names = [f"{arm.prefix}{m}" for m in MOTORS]
        return {f"{k}.pos": float(v) for k, v in bus.sync_read("Present_Position", names).items()}

    def arm_view_positions(self) -> dict[str, float]:
        return to_urdf(self.arm, self.robot_positions())

    def command_reference(self) -> dict[str, float]:
        """The env's last requested joints for this arm (robot keys, LeRobot units) while fresh, else measured.

        The env adds each action to its last IK solution, which is what it last requested here, before any step limit:
            leader takeover tracks against this (leader_ee.py),
            so its delta reaches zero at the leader however far arm lags or sags.
            Against the sent (limited) command it never did, and target ran past the leader (jog crash).
            The guard keeps measured pose.
        """
        measured = self.robot_positions()
        fresh = time.monotonic() - self._last_command_time <= self.config.command_reference_timeout_s
        return {**measured, **self._last_target} if fresh and self._last_target else measured

    def get_observation(self) -> dict[str, Any]:
        obs = self.inner.get_observation()
        out = to_urdf(self.arm, obs)
        out.update({k: obs[k] for k in self.config.cameras})
        return out

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        target = from_urdf(self.arm, {k: float(v) for k, v in action.items() if k in self.action_features})
        now = time.monotonic()
        reference = self.robot_positions()
        limited = scale_step(target, reference, self.config.max_command_step_deg,
                             exempt=frozenset({f"{self.arm.prefix}gripper.pos"}))
        self._last_target = {**self._last_target, **target}
        command = {**(self._other_hold if self.config.hold_other_arm else {}), **limited, "x.vel": 0.0,
                   "theta.vel": 0.0}
        sent = self.inner.send_action(command)
        self._last_command = {**self._last_command, **{k: float(sent.get(k, v)) for k, v in limited.items()}}
        self._last_command_time = now
        mine = {k: float(sent.get(k, limited.get(k, reference.get(k, 0.0)))) for k in
                (f"{self.arm.prefix}{m}.pos" for m in MOTORS)}
        view = to_urdf(self.arm, mine)
        return {k: view[k] for k in action if k in view}

    def glide_home(self, seconds: float, rate_hz: float = 30.0) -> None:
        """Linear glide from the measured pose to the pose at connect (each command step-limited)."""
        start = self.arm_view_positions()
        n = max(int(seconds * rate_hz), 1)
        for i in range(1, n + 1):
            self.send_action({k: start[k] + (self._home[k] - start[k]) * i / n for k in self._home})
            time.sleep(1.0 / rate_hz)

    def disconnect(self) -> None:
        if ACTIVE.get(self.arm.side) is self:
            ACTIVE.pop(self.arm.side)
        if self.is_connected and self._home and self.config.return_home_s > 0:
            self.glide_home(self.config.return_home_s)
        self.inner.disconnect()

