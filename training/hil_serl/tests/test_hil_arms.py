"""Offline checks for single-arm HIL-SERL (no robot, no placo needed), both arms.

    ~/anaconda3/envs/lerobot/bin/python -m pytest training/hil_serl/tests -q

FK / IK round trip (numpy kinematics on generated URDFs), unit conversions against twin bridge,
    leader adapter's action (sign and units, also through LeRobot's own delta / bounds / IK steps),
    its keys and guard with fake leader and follower, robot view's step limits and units with fake buses,
    bounds clamping with the env configs' boxes.
    placo cross-checks run only where placo is installed (separate HIL env).
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from arms import ARMS, from_urdf, GRIPPER_OPEN, MOTORS, TARGET_FRAME, to_urdf
from kinematics_np import NumpyKinematics

SIDES = ("left", "right")
CONFIGS = {"right": HERE / "configs" / "env_right_pink_eraser.json", "left": HERE / "configs" / "env_left_glue_stick.json"}
TWIN_BRIDGE = HERE.parents[3] / "xlerobot-ros2" / "xlerobot_hardware" / "config" / "twin_bridge.yaml"
REST_LEROBOT = {   # measured at rest (no-bucket demos' first frames), LeRobot degrees / gripper percent
    "left": [-1.0, -102.1, 94.7, 69.8, 4.3, 3.8], "right": [-2.5, -102.7, 96.3, 73.5, 1.1, 2.1]}


def kin(side: str) -> NumpyKinematics:
    return NumpyKinematics(str(ARMS[side].urdf_path), TARGET_FRAME, list(MOTORS))


def robot_keys(side: str, values) -> dict[str, float]:
    return {f"{ARMS[side].prefix}{m}.pos": float(v) for m, v in zip(MOTORS, values)}


def view_vector(side: str, robot: dict[str, float]) -> np.ndarray:
    v = to_urdf(ARMS[side], robot)
    return np.array([v[f"{m}.pos"] for m in MOTORS])


def env_config(side: str) -> dict:
    return json.loads(CONFIGS[side].read_text())["env"]


def task_poses(side: str, n: int, seed: int = 0) -> list[dict[str, float]]:
    """LeRobot-degree joint sets around the demos' task space (rest, reaching into the zone)."""
    rng = np.random.default_rng(seed)
    lo = np.array([-40.0, -100.0, 20.0, 20.0, -60.0, 2.0])
    hi = np.array([40.0, -20.0, 95.0, 100.0, 60.0, 28.0])
    return [robot_keys(side, rng.uniform(lo, hi)) for _ in range(n)]


# conversions ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", SIDES)
def test_unit_round_trip_and_gripper_closure(side):
    arm = ARMS[side]
    for robot in task_poses(side, 20):
        back = from_urdf(arm, to_urdf(arm, robot))
        assert all(abs(back[k] - robot[k]) < 1e-9 for k in robot)
    closed, opened = robot_keys(side, [0] * 5 + [2.0]), robot_keys(side, [0] * 5 + [GRIPPER_OPEN])
    assert to_urdf(arm, closed)["gripper.pos"] == pytest.approx(GRIPPER_OPEN - 2.0)   # closure rises on closing
    assert to_urdf(arm, opened)["gripper.pos"] == 0.0
    assert from_urdf(arm, {"gripper.pos": GRIPPER_OPEN})[f"{arm.prefix}gripper.pos"] == 0.0   # "close" command
    assert from_urdf(arm, {"gripper.pos": 0.0})[f"{arm.prefix}gripper.pos"] == GRIPPER_OPEN


def test_signs_offsets_match_twin_bridge():
    if not TWIN_BRIDGE.exists():
        pytest.skip(f"{TWIN_BRIDGE} not here (xlerobot-ros2 checkout)")
    text = TWIN_BRIDGE.read_text()
    signs = [float(v) for v in text.split("signs: [")[1].split("]")[0].split(",")]
    offsets = [float(v) for v in text.split("offsets: [")[1].split("]")[0].split(",")]
    for side, start in (("left", 0), ("right", 6)):
        assert list(ARMS[side].signs) == signs[start:start + 5]
        assert list(ARMS[side].offsets_rad) == offsets[start:start + 5]


# kinematics ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", SIDES)
def test_fk_frame_conventions_at_rest(side):
    """Rest tool point (demos): ~18 cm forward of the mount, centred, ~4-5 cm up; inside the env box."""
    p = kin(side).forward_kinematics(view_vector(side, robot_keys(side, REST_LEROBOT[side])))[:3, 3]
    assert 0.16 < p[0] < 0.20 and abs(p[1]) < 0.02 and 0.03 < p[2] < 0.06, p
    box = env_config(side)["processor"]["inverse_kinematics"]["end_effector_bounds"]
    assert np.all(p >= np.array(box["min"])) and np.all(p <= np.array(box["max"]))
    reset = np.array(env_config(side)["processor"]["reset"]["fixed_reset_joint_positions"])
    assert np.allclose(reset[:5], view_vector(side, robot_keys(side, REST_LEROBOT[side]))[:5], atol=4.0)


def tip(side: str, values) -> np.ndarray:
    return kin(side).forward_kinematics(view_vector(side, robot_keys(side, values)))[:3, 3]


@pytest.mark.parametrize("side", SIDES)
def test_shoulder_pan_moves_tool_sideways_with_the_right_sign(side):
    """+10 deg shoulder_pan (LeRobot) swings the tool sideways (y, not z), the same way on both arms."""
    reach = REST_LEROBOT[side][:]
    reach[1], reach[2] = -60.0, 60.0
    turned = reach[:]
    turned[0] += 10.0
    d = tip(side, turned) - tip(side, reach)
    assert abs(d[1]) > 0.02 and abs(d[2]) < 0.005, d
    other = "left" if side == "right" else "right"
    d_other = tip(other, turned) - tip(other, reach)
    assert math.copysign(1, d_other[1]) == math.copysign(1, d[1])


@pytest.mark.parametrize("side", SIDES)
def test_fk_ik_round_trip(side):
    k = kin(side)
    rng = np.random.default_rng(1)
    worst_p, worst_r = 0.0, 0.0
    for robot in task_poses(side, 40, seed=2):
        q = view_vector(side, robot)
        t = k.forward_kinematics(q)
        start = q.copy()
        start[:5] += rng.uniform(-8, 8, 5)
        q_ik = k.inverse_kinematics(start, t, position_weight=1.0, orientation_weight=1.0)
        t_ik = k.forward_kinematics(q_ik)
        worst_p = max(worst_p, np.linalg.norm(t_ik[:3, 3] - t[:3, 3]))
        cos = np.clip((np.trace(t_ik[:3, :3].T @ t[:3, :3]) - 1) / 2, -1, 1)
        worst_r = max(worst_r, math.degrees(math.acos(cos)))
        assert q_ik[5] == q[5]   # gripper passed through
    assert worst_p < 1e-3 and worst_r < 0.5, (worst_p, worst_r)


@pytest.mark.parametrize("side", SIDES)
def test_numpy_fk_matches_placo(side):
    placo = pytest.importorskip("placo", reason="placo not installed (separate HIL env: setup_hil_env.sh)")
    assert placo
    from lerobot.model.kinematics import RobotKinematics
    ref = RobotKinematics(str(ARMS[side].urdf_path), TARGET_FRAME, list(MOTORS))
    for robot in task_poses(side, 20):
        q = view_vector(side, robot)
        assert np.allclose(ref.forward_kinematics(q), kin(side).forward_kinematics(q), atol=1e-6)


# leader adapter ------------------------------------------------------------------------------------------------------
class FakeLeader:
    def __init__(self, joints: dict[str, float]):
        self.joints, self.torque, self.is_connected, self.is_calibrated = dict(joints), False, True, True

    def get_action(self):
        return {**self.joints, "x.vel": 0.0, "theta.vel": 0.0}

    fail_enable = 0   # enable_torque raises this many times first (a lost status reply on the bus)

    def enable_torque(self):
        if self.fail_enable:
            self.fail_enable -= 1
            raise ConnectionError("Failed to enable torque after 1 tries on 'shoulder_lift' (motor ID 2): timed out")
        self.torque = True

    def disable_torque(self):
        self.torque = False


class FakeFollower:
    def __init__(self, joints: dict[str, float]):
        self.joints = dict(joints)

    def robot_positions(self):
        return dict(self.joints)


def both_arms(side: str, values) -> dict[str, float]:
    other = "left" if side == "right" else "right"
    return {**robot_keys(side, values), **robot_keys(other, REST_LEROBOT[other])}


def adapter(side: str, leader_values, follower_values, stall: dict | None = None):
    from leader_ee import XLeRobotLeaderEE, XLeRobotLeaderEEConfig
    leader = FakeLeader(both_arms(side, leader_values))
    follower = FakeFollower(robot_keys(side, follower_values))
    moves, said = [], []

    def move(teleop, target, duration_s=2.0):
        moves.append(dict(target))
        teleop.enable_torque()
        teleop.joints.update({k: v for k, v in target.items() if k in teleop.joints})
        for k, off in (stall or {}).items():
            teleop.joints[k] += off   # a stalled leader joint stays off

    cfg = XLeRobotLeaderEEConfig(arm=side)
    a = XLeRobotLeaderEE(cfg, leader=leader, follower=follower, kinematics=kin(side), listen=False, move=move,
                         out=said.append)
    return a, leader, follower, moves, said


REACH = [0.0, -60.0, 60.0, 70.0, 0.0, 5.0]   # LeRobot degrees: arm reaching forward over the table


@pytest.mark.parametrize("side", SIDES)
def test_action_sign_and_units(side):
    a, *_ = adapter(side, REACH, REACH)
    k, arm = kin(side), ARMS[side]
    q = view_vector(side, robot_keys(side, REACH))
    t = k.forward_kinematics(q)
    zero = a.action_toward(robot_keys(side, REACH), robot_keys(side, REACH))
    assert [zero[c] for c in ("delta_x", "delta_y", "delta_z")] == pytest.approx([0, 0, 0], abs=1e-9)
    for offset, expect in (((0.005, 0, 0), (0.5, 0, 0)), ((0, -0.004, 0), (0, -0.4, 0)), ((0, 0, 0.03), (0, 0, 1.0)),
                           ((-0.02, 0.0, -0.002), (-1.0, 0, -0.2))):
        target = t.copy()
        target[:3, 3] += offset
        q_leader = k.inverse_kinematics(q, target, orientation_weight=0.0)
        leader = from_urdf(arm, {f"{m}.pos": v for m, v in zip(MOTORS, q_leader)})
        act = a.action_toward(leader, robot_keys(side, REACH))
        assert [act["delta_x"], act["delta_y"], act["delta_z"]] == pytest.approx(expect, abs=0.02), (offset, act)
    for pct, cmd in ((2.0, 0.0), (14.0, 1.0), (27.0, 2.0)):   # leader gripper percent -> close / stay / open
        leader = robot_keys(side, REACH[:5] + [pct])
        assert a.action_toward(leader, robot_keys(side, REACH))["gripper"] == cmd


@pytest.mark.parametrize("side", SIDES)
def test_action_through_lerobot_steps(side):
    """Adapter action -> LeRobot's MapDelta / EEReferenceAndDelta / EEBoundsAndSafety / GripperVelocityToJoint /
        InverseKinematicsRLStep (numpy kinematics standing in for placo): the follower lands on the leader's point."""
    from lerobot.processor import TransitionKey
    from lerobot.processor.converters import create_transition
    from lerobot.processor.delta_action_processor import MapDeltaActionToRobotActionStep
    from lerobot.robots.so_follower.robot_kinematic_processor import (
        EEBoundsAndSafety,
        EEReferenceAndDelta,
        GripperVelocityToJoint,
        InverseKinematicsRLStep,
    )
    env = env_config(side)["processor"]
    steps_cfg = env["inverse_kinematics"]["end_effector_step_sizes"]
    k, arm = kin(side), ARMS[side]
    a, *_ = adapter(side, REACH, REACH)
    q = view_vector(side, robot_keys(side, REACH))
    t = k.forward_kinematics(q)
    target = t.copy()
    target[:3, 3] += (0.006, -0.003, 0.004)
    q_leader = k.inverse_kinematics(q, target, orientation_weight=0.0)
    leader = from_urdf(arm, {f"{m}.pos": v for m, v in zip(MOTORS, q_leader)})
    leader[f"{arm.prefix}gripper.pos"] = 2.0   # closed leader -> close
    act = a.action_toward(leader, robot_keys(side, REACH))
    obs = {f"{m}.pos": float(v) for m, v in zip(MOTORS, q)}
    tr = create_transition(observation=obs, action=dict(act), complementary_data={})
    for step in (MapDeltaActionToRobotActionStep(),
                 EEReferenceAndDelta(kinematics=k, end_effector_step_sizes=steps_cfg, motor_names=list(MOTORS),
                                     use_latched_reference=False),
                 EEBoundsAndSafety(end_effector_bounds=env["inverse_kinematics"]["end_effector_bounds"]),
                 GripperVelocityToJoint(clip_max=env["max_gripper_pos"], speed_factor=1.0, discrete_gripper=True),
                 InverseKinematicsRLStep(kinematics=k, motor_names=list(MOTORS))):
        tr = step(tr)
    out = tr[TransitionKey.ACTION]
    q_new = np.array([out[f"{m}.pos"] for m in MOTORS])
    assert np.linalg.norm(k.forward_kinematics(q_new)[:3, 3] - target[:3, 3]) < 1.5e-3
    assert out["gripper.pos"] == env["max_gripper_pos"]   # close: closure to max -> LeRobot percent 0
    assert from_urdf(arm, {"gripper.pos": out["gripper.pos"]})[f"{arm.prefix}gripper.pos"] == 0.0


@pytest.mark.parametrize("side", SIDES)
def test_keys_events_and_guard(side):
    from leader_ee import Phase
    from lerobot.teleoperators.utils import TeleopEvents
    a, leader, follower, moves, _said = adapter(side, REST_LEROBOT[side], REACH)
    ev = a.get_teleop_events()
    assert ev[TeleopEvents.IS_INTERVENTION] is False and a.phase == Phase.POLICY
    a.on_key("tab")                       # takeover from policy: refused (pause first)
    a.get_action()
    assert a.phase == Phase.POLICY and not moves
    a.on_key("space")                     # pause: leader driven to the follower, holds
    act = a.get_action()
    assert a.phase == Phase.PAUSED and leader.torque and moves[-1] == follower.robot_positions()
    assert act == {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": 1.0}
    assert a.get_teleop_events()[TeleopEvents.IS_INTERVENTION] is True
    a.on_key("tab")                       # takeover: guard passes, leader limp
    a.get_action()
    assert a.phase == Phase.TAKEOVER and not leader.torque
    leader.joints[f"{ARMS[side].prefix}shoulder_lift.pos"] += 3.0
    act = a.get_action()
    assert max(abs(act[c]) for c in ("delta_x", "delta_y", "delta_z")) > 0.1   # robot follows the leader
    a.on_key("tab")                       # hold
    a.get_action()
    assert a.phase == Phase.PAUSED and leader.torque
    a.on_key("space")                     # back to policy, leader limp
    a.get_action()
    assert a.phase == Phase.POLICY and not leader.torque
    for key, success, rerecord in (("s", True, False), ("f", False, False), ("r", False, True)):
        a.on_key(key)
        ev = a.get_teleop_events()
        assert ev[TeleopEvents.TERMINATE_EPISODE] and ev[TeleopEvents.SUCCESS] == success
        assert ev[TeleopEvents.RERECORD_EPISODE] == rerecord
        assert not a.get_teleop_events()[TeleopEvents.TERMINATE_EPISODE]   # one-shot


@pytest.mark.parametrize("side", SIDES)
def test_episode_end_without_a_key_drops_the_takeover(side):
    from leader_ee import Phase
    a, leader, _follower, _moves, said = adapter(side, REST_LEROBOT[side], REACH)
    now = [0.0]
    a._clock = lambda: now[0]
    inner_move = a._move

    def slow_move(teleop, target, duration_s=2.0):   # real leader move takes its 2 s inside the poll
        now[0] += duration_s
        inner_move(teleop, target, duration_s)

    a._move = slow_move
    a.get_action()
    a.on_key("space")
    a.get_action()
    now[0] += 0.1
    a.on_key("tab")
    a.get_action()
    assert a.phase == Phase.TAKEOVER                 # pause's leader move did not count as a gap
    now[0] += 0.1
    leader.joints[f"{ARMS[side].prefix}shoulder_lift.pos"] += 3.0
    assert max(abs(v) for k, v in a.get_action().items() if k != "gripper") > 0.1
    now[0] += 13.0                                   # env's reset: no poll for reset_time_s
    act = a.get_action()
    assert a.phase == Phase.POLICY and not leader.torque
    assert act == {"delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0, "gripper": 1.0}
    assert any("EPISODE END (no env step" in s for s in said)
    now[0] += 13.0                                   # in policy a gap changes nothing
    a.get_action()
    assert a.phase == Phase.POLICY and sum("EPISODE END (no env step" in s for s in said) == 1


@pytest.mark.parametrize("side", SIDES)
def test_leader_torque_write_retried(side):
    from leader_ee import Phase
    a, leader, _follower, moves, said = adapter(side, REST_LEROBOT[side], REACH)
    leader.fail_enable = 2                # two lost replies, the third try holds
    a.on_key("space")
    a.get_action()
    assert a.phase == Phase.PAUSED and leader.torque and moves
    assert sum("leader torque write failed" in s for s in said) == 2

    a.on_key("space")                     # back to policy
    a.get_action()
    leader.fail_enable = 3                # every try lost: error ends the run (run_hil then releases arm)
    a.on_key("space")
    with pytest.raises(ConnectionError):
        a.get_action()


@pytest.mark.parametrize("side", SIDES)
def test_one_leader_opens_and_drives_only_its_arm(side):
    from dagger_rollout import leader_gap
    from leader_ee import OneLeader
    from lerobot.common.control_utils import teleop_smooth_move_to

    class Bus:
        def __init__(self):
            self.present, self.goal = {m: float(10 * i) for i, m in enumerate(MOTORS)}, None

        def sync_read(self, data):
            return dict(self.present)

        def sync_write(self, data, values):
            self.goal = dict(values)

    class SOArm:   # LeRobot's SOLeader surface used here
        def __init__(self):
            self.bus, self.torque, self.is_connected, self.is_calibrated, self.fed = Bus(), False, False, True, []

        def connect(self, calibrate=True):
            self.is_connected = True

        def get_action(self):
            return {f"{m}.pos": v for m, v in self.bus.present.items()}

        def send_feedback(self, goals):
            self.fed.append(dict(goals))

        def enable_torque(self):
            self.torque = True

        def disable_torque(self):
            self.torque = False

    arm, prefix = SOArm(), ARMS[side].prefix
    one = OneLeader(arm, prefix)
    one.connect(False)
    assert arm.is_connected and set(one.get_action()) == {f"{prefix}{m}.pos" for m in MOTORS}
    one.enable_torque()
    assert arm.torque and arm.bus.goal == arm.bus.present          # goal = present before torque on: no jerk
    one.send_feedback({f"{prefix}elbow_flex.pos": 5.0, "other_arm_elbow_flex.pos": 9.0, "x.vel": 0.0})
    assert arm.fed[-1] == {"elbow_flex.pos": 5.0}                  # only this arm's joints reach the leader

    target = {f"{prefix}{m}.pos": 1.0 for m in MOTORS}             # the follower's joints (robot_positions)
    teleop_smooth_move_to(one, target, duration_s=0.05, fps=100)   # LeRobot's move, as the pause runs it
    assert arm.fed[-1] == {f"{m}.pos": 1.0 for m in MOTORS}
    assert leader_gap(one, target)[0].startswith(prefix)           # DAgger guard sees this arm's joints


@pytest.mark.parametrize("side", SIDES)
def test_guard_refuses_a_stalled_leader(side):
    from leader_ee import Phase
    stalled = {f"{ARMS[side].prefix}shoulder_lift.pos": 30.0}
    a, leader, _follower, moves, said = adapter(side, REST_LEROBOT[side], REACH, stall=stalled)
    a.on_key("space")
    a.get_action()
    a.on_key("tab")
    a.get_action()
    assert a.phase == Phase.PAUSED and len(moves) == 2          # moved once more, then refused
    assert leader.torque and any("TAKEOVER NOT STARTED" in s for s in said)


# robot view ----------------------------------------------------------------------------------------------------------
class FakeBus:
    def __init__(self, positions: dict[str, float]):
        self.positions, self.writes = dict(positions), []

    def sync_read(self, data, names):
        return {n: self.positions[n] for n in names}


class FakeInner:
    def __init__(self, side_values: dict[str, list]):
        pos = {}
        for side, values in side_values.items():
            pos.update({k[:-len(".pos")]: v for k, v in robot_keys(side, values).items()})
        self.bus1 = FakeBus({k: v for k, v in pos.items() if k.startswith("left")})
        self.bus2 = FakeBus({k: v for k, v in pos.items() if k.startswith("right")})
        self.sent, self.is_connected, self.is_calibrated, self.cameras = [], True, True, {}

    def connect(self, calibrate=True):
        pass

    def get_observation(self):
        return {f"{k}.pos": v for bus in (self.bus1, self.bus2) for k, v in bus.positions.items()}

    def disconnect(self):
        self.is_connected = False

    def send_action(self, action):
        self.sent.append(dict(action))
        return {k: v for k, v in action.items() if k.endswith(".pos")}


@pytest.mark.parametrize("side", SIDES)
def test_robot_view_units_limits_hold_and_base(side, tmp_path):
    from single_arm import ACTIVE, XLeRobotSingleArm, XLeRobotSingleArmConfig
    other = "left" if side == "right" else "right"
    inner = FakeInner({side: REACH, other: REST_LEROBOT[other]})
    view = XLeRobotSingleArm(XLeRobotSingleArmConfig(arm=side, calibration_dir=tmp_path), inner=inner)
    view.connect()
    assert ACTIVE[side] is view and list(view.bus.motors) == list(MOTORS)
    obs = view.get_observation()
    assert np.allclose([obs[f"{m}.pos"] for m in MOTORS], view_vector(side, robot_keys(side, REACH)))

    goal = dict(obs)
    goal["shoulder_lift.pos"] += 20.0      # 20 deg asked: 8 deg per command
    goal["gripper.pos"] = GRIPPER_OPEN     # close at once (gripper exempt)
    view.send_action(goal)
    sent = inner.sent[-1]
    p = ARMS[side].prefix
    assert sent[f"{p}shoulder_lift.pos"] == pytest.approx(REACH[1] - 8.0)   # sign -1: URDF +20 -> LeRobot -8 (limited)
    assert sent[f"{p}gripper.pos"] == 0.0
    assert sent["x.vel"] == 0.0 and sent["theta.vel"] == 0.0
    held = robot_keys(other, REST_LEROBOT[other])
    assert all(sent[k] == held[k] for k in held if not k.endswith("gripper.pos"))   # other arm held at rest
    view.bus.sync_write("Goal_Position", {m: obs[f"{m}.pos"] for m in MOTORS})    # env reset path: same limits
    assert inner.sent[-1][f"{p}shoulder_lift.pos"] == pytest.approx(REACH[1])
    assert view.bus.sync_read("Present_Position")["shoulder_lift"] == pytest.approx(obs["shoulder_lift.pos"])

    inner.bus1.positions.update({k[:-len(".pos")]: v for k, v in sent.items() if k.startswith("left") and "pos" in k})
    inner.bus2.positions.update({k[:-len(".pos")]: v for k, v in sent.items() if k.startswith("right") and "pos" in k})
    view.config.return_home_s = 0.2
    n = len(inner.sent)
    view.disconnect()                      # glides back to pose at connect before the buses close
    assert side not in ACTIVE and not inner.is_connected and len(inner.sent) > n
    assert inner.sent[-1][f"{p}shoulder_lift.pos"] == pytest.approx(REACH[1])


# bounds --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", SIDES)
def test_bounds_clamping(side):
    from lerobot.processor import TransitionKey
    from lerobot.processor.converters import create_transition
    from lerobot.robots.so_follower.robot_kinematic_processor import EEBoundsAndSafety
    box = env_config(side)["processor"]["inverse_kinematics"]["end_effector_bounds"]
    step = EEBoundsAndSafety(end_effector_bounds=box, max_ee_step_m=1.0)
    lo, hi = np.array(box["min"]), np.array(box["max"])

    for point, expect in (((lo + hi) / 2, (lo + hi) / 2), (hi + 0.05, hi), (lo - 0.05, lo),
                          ((hi[0] + 0.1, (lo[1] + hi[1]) / 2, lo[2] - 0.02), (hi[0], (lo[1] + hi[1]) / 2, lo[2]))):
        action = {"ee.x": point[0], "ee.y": point[1], "ee.z": point[2], "ee.wx": 0.0, "ee.wy": 0.0, "ee.wz": 0.0,
                  "ee.gripper_vel": 0.0}
        out = step(create_transition(observation={}, action=action))[TransitionKey.ACTION]
        assert [out["ee.x"], out["ee.y"], out["ee.z"]] == pytest.approx(list(expect))

    other = env_config("left" if side == "right" else "right")["processor"]["inverse_kinematics"]["end_effector_bounds"]
    mount_y = {"left": 0.1435, "right": -0.1435}        # arm mounts in base_link (URDF fixed_Base / fixed_Base_2)
    mine = (box["min"][1] + mount_y[side], box["max"][1] + mount_y[side])
    theirs = (other["min"][1] + mount_y["left" if side == "right" else "right"],
              other["max"][1] + mount_y["left" if side == "right" else "right"])
    assert mine[1] < theirs[0] or theirs[1] < mine[0]   # two arms' boxes don't overlap across the center


# env configs ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("side", SIDES)
def test_env_config_parses_with_lerobot(side):
    """LeRobot's own GymManipulatorConfig parser takes config (our types registered); no hardware opened."""
    import draccus
    import leader_ee  # noqa: F401
    from lerobot.rl.gym_manipulator import GymManipulatorConfig
    import single_arm  # noqa: F401
    cfg = draccus.parse(GymManipulatorConfig, config_path=str(CONFIGS[side]), args=[])
    assert cfg.env.robot.arm == side and cfg.env.teleop.arm == side
    assert set(cfg.env.robot.cameras) == {"head", f"{side}_wrist"}
    assert cfg.env.teleop.end_effector_step_sizes == cfg.env.processor.inverse_kinematics.end_effector_step_sizes
    assert Path(cfg.env.processor.inverse_kinematics.urdf_path).name == ARMS[side].urdf_path.name
