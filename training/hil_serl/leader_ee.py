"""Leader-arm teleoperator for HIL-SERL (rl/gym_manipulator.py): teleop type xlerobot_leader_ee, one arm.

LeRobot's HIL-SERL takes a human takeover only from a teleoperator with get_teleop_events() (processor/hil_processor.py
    AddTeleopEventsAsInfoStep), in its end-effector action format; only its gamepad and keyboard do (no gamepad here,
    user Dec 25: the leader arms are the takeover device). This wraps our
    two-leader teleoperator (xlerobot_leader, as dagger_real.sh uses it) for one arm (config `arm: left | right`).
Keys, as in our DAgger sessions (dagger_real.sh / dagger_rollout.py), read in the terminal (no desktop needed):
    space  policy -> PAUSED: the robot holds, the leader is driven to the follower's pose (2 s) and holds
           PAUSED -> policy: the leader goes limp
    tab    PAUSED -> TAKEOVER: guard first (dagger_rollout.leader_gap, LEADER_GAP_DEG = 15): a leader joint
           further than that from the follower gets the leader move once more, then the takeover is refused
           (a stalled leader, as in runs/dagger_white_eraser's old #17, would make the robot snap); else the
           leader goes limp and the robot follows it
           TAKEOVER -> PAUSED: the leader holds where it is, the robot holds
    s / f / r  end the episode: success / failure / rerecord (back to policy, leader limp)
    An episode that ends without a key (env's time limit, detector's success) also ends a pause or takeover:
    no env poll for episode_gap_s (the env resets the arm in between, >= reset_time_s) -> back to policy, leader
    limp, as after s / f / r (else the next episode would start in TAKEOVER, the arm at rest, the leader elsewhere).
    While PAUSED or in TAKEOVER the env sees is_intervention (its action is ours, not the policy's).
Action (the env's teleop format: delta_x, delta_y, delta_z in [-1, 1], gripper 0 close / 1 stay / 2 open):
    TAKEOVER: tool point of the leader
        (its joints through follower's mapping and URDF: arms.py, same FK as env)
        minus tool point of the env's last IK solution
        (single_arm.command_reference: what env adds the action to, before any step limit),
        in metres in arm's base frame (x forward, y left, z up), divided by the env's end_effector_step_sizes and clipped to [-1, 1]:
            target closes on the leader at most one step per axis per control cycle and stops there
            (absolute tracking: no drift, no sag bias, no runaway when arm lags; sent command lags the target,
            and tracking it ran target past the leader: jog crash).
        Gripper from leader's percent: below gripper_close_below -> close, above gripper_open_above -> open, else stay.
    PAUSED: zero delta, stay (the env holds its last command). Policy: zeros (not used: no intervention).
Transitions run in the env's loop (get_action / get_teleop_events), not in the key thread: the leader's bus is only
    touched from one thread, as in LeRobot's DAgger.
"""
from dataclasses import dataclass, field
import enum
import importlib.util
from pathlib import Path
import sys
import threading
import time
from typing import Any

from arms import ARMS, MOTORS, TARGET_FRAME, to_urdf
from lerobot.teleoperators import Teleoperator, TeleoperatorConfig
from lerobot.teleoperators.utils import TeleopEvents
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # training/: our DAgger tooling
from dagger_rollout import leader_gap, LEADER_GAP_DEG


class Phase(enum.Enum):
    POLICY = "policy"
    PAUSED = "paused"
    TAKEOVER = "takeover"


@TeleoperatorConfig.register_subclass("xlerobot_leader_ee")
@dataclass
class XLeRobotLeaderEEConfig(TeleoperatorConfig):
    arm: str = "right"
    left_arm_port: str = "/dev/leader_left"
    right_arm_port: str = "/dev/leader_right"
    end_effector_step_sizes: dict[str, float] = field(default_factory=lambda: {"x": 0.01, "y": 0.01, "z": 0.01})
    gripper_close_below: float = 10.0     # leader gripper percent
    gripper_open_above: float = 18.0
    guard_deg: float = LEADER_GAP_DEG
    move_s: float = 2.0                   # leader move to the follower's pose (LeRobot's teleop_smooth_move_to)
    episode_gap_s: float = 2.0            # no env poll this long: the env reset the arm (or stalled) -> policy
    torque_tries: int = 3                 # leader torque on/off writes: tries in all (lost reply times out)
    keys: dict[str, str] = field(default_factory=lambda: {
        "pause_resume": "space", "takeover": "tab", "success": "s", "failure": "f", "rerecord": "r"})

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError(f"arm must be left or right, not {self.arm!r}")


def with_retries(fn, tries: int, out=print, pause_s: float = 0.02):
    """fn, retried on ConnectionError up to tries calls in all (then raised).

    LeRobot writes Torque_Enable once (num_retry 0): one lost status reply on a leader bus ends run
        ("Failed to enable torque ... 'shoulder_lift' (motor ID 2): Operation timed out" at first pause,
        reads on both leader buses clean before and after).
        Torque on/off is safe to repeat.
    """
    def call(*args, **kwargs):
        for k in range(1, tries + 1):
            try:
                return fn(*args, **kwargs)
            except ConnectionError as e:
                if k == tries:
                    raise
                out(f"\n[HIL] leader torque write failed ({str(e)[:90]}); try {k + 1} of {tries}\n")
                time.sleep(pause_s)
    return call


def ee_action(arm, kin, leader: dict[str, float], follower: dict[str, float], step_sizes: dict[str, float],
              close_below: float = 10.0, open_above: float = 18.0) -> dict[str, float]:
    """Env action moving the follower's tool point toward the leader's, robot keys in LeRobot units (module docstring).

    Also the offline buffer's conversion of recorded commands (build_offline_buffer.py), so both agree.
    """
    def tool(keys: dict[str, float]) -> np.ndarray:
        v = to_urdf(arm, keys)
        return kin.forward_kinematics(np.array([v[f"{m}.pos"] for m in MOTORS]))[:3, 3]

    d = tool(leader) - tool(follower)
    dx, dy, dz = (float(np.clip(d[i] / step_sizes[a], -1.0, 1.0)) for i, a in enumerate("xyz"))
    g = float(leader[f"{arm.prefix}gripper.pos"])
    gripper = 0.0 if g < close_below else 2.0 if g > open_above else 1.0
    return {"delta_x": dx, "delta_y": dy, "delta_z": dz, "gripper": gripper}


def default_kinematics(urdf_path: str):
    """LeRobot's placo kinematics if importable (same as the env), else the numpy one (offline)."""
    if importlib.util.find_spec("placo") is not None:
        from lerobot.model.kinematics import RobotKinematics
        return RobotKinematics(urdf_path, TARGET_FRAME, list(MOTORS))
    from kinematics_np import NumpyKinematics
    return NumpyKinematics(urdf_path, TARGET_FRAME, list(MOTORS))


class OneLeader:
    """One leader arm of the two-leader teleoperator, in robot keys (<side>_arm_<joint>.pos):
        the other leader's bus is never opened.

    Takeover drives one arm:
        through XLerobotLeader both leader buses were opened and both arms powered at every pause,
        twice the torque writes for nothings.
        Same per-arm SO leader as XLerobotLeader builds (id xlerobot_leader_<side>, its calibration file),
            same torque-on rule (goal = present first: a stale goal would jerk arm).
    """

    def __init__(self, arm: Any, prefix: str):
        self.arm, self.prefix = arm, prefix

    @property
    def is_connected(self) -> bool:
        return self.arm.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.arm.is_calibrated

    def connect(self, calibrate: bool = True) -> None:
        self.arm.connect(calibrate)

    def calibrate(self) -> None:
        self.arm.calibrate()

    def configure(self) -> None:
        self.arm.configure()

    def get_action(self) -> dict[str, float]:
        return {f"{self.prefix}{k}": v for k, v in self.arm.get_action().items()}

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        goals = {k.removeprefix(self.prefix): v for k, v in feedback.items() if k.startswith(self.prefix)}
        if goals:
            self.arm.send_feedback(goals)

    def enable_torque(self) -> None:
        self.arm.bus.sync_write("Goal_Position", self.arm.bus.sync_read("Present_Position"))
        self.arm.enable_torque()

    def disable_torque(self) -> None:
        self.arm.disable_torque()

    def disconnect(self) -> None:
        self.arm.disconnect()


class XLeRobotLeaderEE(Teleoperator):
    config_class = XLeRobotLeaderEEConfig
    name = "xlerobot_leader_ee"

    def __init__(self, config: XLeRobotLeaderEEConfig, leader: Any = None, follower: Any = None,
                 kinematics: Any = None, listen: bool = True, move=None, out=print, clock=time.monotonic):
        """leader / follower / kinematics / move / clock: injected in tests (fakes); defaults are the real devices."""
        super().__init__(config)
        self.config, self.arm = config, ARMS[config.arm]
        if leader is None:
            from lerobot_teleoperator_xlerobot_leader import XLerobotLeader, XLerobotLeaderConfig
            both = XLerobotLeader(XLerobotLeaderConfig(   # builds both arms' SO leaders, opens no port
                id=config.id or "xlerobot_leader", left_arm_port=config.left_arm_port,
                right_arm_port=config.right_arm_port, use_degrees=True, use_keyboard_base=False))
            leader = OneLeader(getattr(both, f"{config.arm}_arm"), self.arm.prefix)   # only this arm's leader
        self.leader, self._follower, self.listen, self.out = leader, follower, listen, out
        for name in ("enable_torque", "disable_torque"):   # also what teleop_smooth_move_to calls on leader
            setattr(self.leader, name, with_retries(getattr(self.leader, name), config.torque_tries, out))
        self.kin = kinematics if kinematics is not None else default_kinematics(str(self.arm.urdf_path))
        if move is None:
            from lerobot.common.control_utils import teleop_smooth_move_to
            move = teleop_smooth_move_to
        self._move = move
        self.phase = Phase.POLICY
        self._pending: list[str] = []
        self._lock = threading.Lock()
        self._events = {TeleopEvents.TERMINATE_EPISODE: False, TeleopEvents.SUCCESS: False,
                        TeleopEvents.RERECORD_EPISODE: False}
        self._listener = None
        self._clock, self._last_poll = clock, None

    @property
    def action_features(self) -> dict:
        return {"dtype": "float32", "shape": (4,), "names": {"delta_x": 0, "delta_y": 1, "delta_z": 2, "gripper": 3}}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.leader.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.leader.is_calibrated

    def connect(self, calibrate: bool = True) -> None:
        self.leader.connect(calibrate)
        self.leader.disable_torque()   # policy first: leader limp, as at the start of a DAgger session
        if self.listen:
            from lerobot.utils.keyboard_input import create_key_listener
            k = self.config.keys
            self._listener = create_key_listener(self.on_key, controls_help=(
                f"{k['pause_resume']} = pause / resume, {k['takeover']} = take over / hold, {k['success']} success, "
                f"{k['failure']} failure, {k['rerecord']} rerecord"))
        self.say("POLICY", f"{self.config.keys['pause_resume']} = pause")

    def calibrate(self) -> None:
        self.leader.calibrate()

    def configure(self) -> None:
        self.leader.configure()

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        if self._listener is not None:
            self._listener.stop()
        self.leader.disconnect()

    def say(self, head: str, *lines: str) -> None:
        self.out(f"\n[HIL {self.arm.side} arm] {head}" + "".join(f"\n   {line}" for line in lines) + "\n")

    def on_key(self, name: str) -> None:
        """Key thread: queue only (the loop applies it)."""
        with self._lock:
            self._pending.append(name)

    # follower, leader and FK --------------------------------------------------------------------------------------
    def follower(self) -> Any:
        if self._follower is not None:
            return self._follower
        from single_arm import ACTIVE
        if self.arm.side not in ACTIVE:
            raise RuntimeError(f"no connected xlerobot_single_arm for the {self.arm.side} arm")
        return ACTIVE[self.arm.side]

    def follower_target(self) -> dict[str, float]:
        """Follower's measured joints in robot keys / LeRobot units (the leader's key space)."""
        return self.follower().robot_positions()

    def tool_point(self, robot_keys: dict[str, float]) -> np.ndarray:
        v = to_urdf(self.arm, robot_keys)
        return self.kin.forward_kinematics(np.array([v[f"{m}.pos"] for m in MOTORS]))[:3, 3]

    # transitions -------------------------------------------------------------------------------------------------
    def _apply_keys(self) -> None:
        self._end_on_gap()
        with self._lock:
            pending, self._pending = self._pending, []
        k = self.config.keys
        for name in pending:
            if name == k["pause_resume"]:
                if self.phase == Phase.POLICY:
                    self._pause()
                elif self.phase == Phase.PAUSED:
                    self.leader.disable_torque()
                    self.phase = Phase.POLICY
                    self.say("POLICY", f"{k['pause_resume']} = pause")
                else:
                    self.say("TAKEOVER: hold first", f"{k['takeover']} = hold, then {k['pause_resume']} = policy")
            elif name == k["takeover"]:
                if self.phase == Phase.PAUSED:
                    self._takeover()
                elif self.phase == Phase.TAKEOVER:
                    self.leader.enable_torque()   # holds where it is
                    self.phase = Phase.PAUSED
                    self.say("PAUSED (leader holds)", f"{k['takeover']} = take over again   "
                                                      f"{k['pause_resume']} = policy")
                else:
                    self.say("POLICY: pause first", f"{k['pause_resume']} = pause")
            elif name in (k["success"], k["failure"], k["rerecord"]):
                self._events[TeleopEvents.TERMINATE_EPISODE] = True
                self._events[TeleopEvents.SUCCESS] = name == k["success"]
                self._events[TeleopEvents.RERECORD_EPISODE] = name == k["rerecord"]
                if self.phase != Phase.POLICY:
                    self.leader.disable_torque()
                self.phase = Phase.POLICY
                verdict = {k["success"]: "SUCCESS", k["failure"]: "FAILURE", k["rerecord"]: "RERECORD"}[name]
                self.say(f"EPISODE END: {verdict}", "the env resets the arm; then the policy drives")
        self._last_poll = self._clock()   # after the transitions: a pause's leader move is not a gap

    def _end_on_gap(self) -> None:
        """Episode ended without a key (env reset or stall: no poll for episode_gap_s): back to policy, leader limp."""
        if self._last_poll is None or self.phase == Phase.POLICY:
            return
        gap = self._clock() - self._last_poll
        if gap > self.config.episode_gap_s:
            self.leader.disable_torque()
            self.phase = Phase.POLICY
            self.say(f"EPISODE END (no env step for {gap:.0f} s: reset or stall)",
                     f"leader limp, the policy drives   {self.config.keys['pause_resume']} = pause")

    def _pause(self) -> None:
        self.phase = Phase.PAUSED
        self._move(self.leader, self.follower_target(), duration_s=self.config.move_s)   # enables torque, holds
        self.say("PAUSED (robot holds, leader at its pose)",
                 f"{self.config.keys['takeover']} = take over (hold the leader first)   "
                 f"{self.config.keys['pause_resume']} = policy")

    def _gap(self) -> tuple[str, float]:
        return leader_gap(self.leader, self.follower_target())

    def _takeover(self) -> None:
        joint, gap = self._gap()
        if gap > self.config.guard_deg:
            self.say(f"leader {joint} is {gap:.0f} deg from the robot arm: moving it again (hands off)")
            self._move(self.leader, self.follower_target(), duration_s=self.config.move_s)
            joint, gap = self._gap()
        if gap > self.config.guard_deg:
            self.say(f"TAKEOVER NOT STARTED: leader {joint} still {gap:.0f} deg from the robot arm "
                     "(the robot would snap to it)",
                     f"still PAUSED: {self.config.keys['takeover']} = try again   "
                     f"{self.config.keys['pause_resume']} = policy")
            return
        self.leader.disable_torque()
        self.phase = Phase.TAKEOVER
        self.say("TAKEOVER: the robot follows the leader", f"{self.config.keys['takeover']} = hold")

    # env interface -----------------------------------------------------------------------------------------------
    def get_action(self) -> dict[str, float]:
        self._apply_keys()
        if self.phase != Phase.TAKEOVER:
            return {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": 1.0}
        leader = self.leader.get_action()
        follower = self.follower()
        reference = follower.command_reference() if hasattr(follower, "command_reference") else self.follower_target()
        return self.action_toward(leader, reference)

    def action_toward(self, leader: dict[str, float], follower: dict[str, float]) -> dict[str, float]:
        """Env action moving the follower's tool point toward the leader's (see module docstring)."""
        return ee_action(self.arm, self.kin, leader, follower, self.config.end_effector_step_sizes,
                         self.config.gripper_close_below, self.config.gripper_open_above)

    def get_teleop_events(self) -> dict[TeleopEvents, bool]:
        self._apply_keys()
        events = {TeleopEvents.IS_INTERVENTION: self.phase != Phase.POLICY, **self._events}
        self._events = dict.fromkeys(self._events, False)   # one-shot
        return events
