"""Offline leader-takeover jog through LeRobot's real HIL-SERL env pipeline, with a simulated follower (no hardware).

gym_manipulator's own make_processors / reset_and_build_transition / step_env_and_process_transition on the env config,
    our single_arm view and leader_ee adapter, LeRobot's placo kinematics where installed (else kinematics_np). The
    simulated arm: xlerobot_2wheels' send_action rule (lerobot.robots.utils.ensure_safe_goal_position: each joint at
    most max_relative_target from its present position, with LeRobot's warning) and a servo that moves at most
    joint_speed deg/s toward its goal (lag). The leader: taken over at rest (space, tab), then its tool point moves on
    a straight line toward the grasp point at right 5 B at --speed m/s (the joints by IK), as a person would.
Per step: phase, leader tool, the env's reference (FK of the last IK solution), target after bounds, IK error, sent
    command vs the IK solution, measured joints; stops at the first exception (e.g. EEBoundsAndSafety's jump check).

    P=~/anaconda3/envs/lerobot-hil/bin/python
    $P training/hil_serl/sim_jog.py --speed 0.15         # (from the repository root, as run_hil.py)
"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arms import ARMS, from_urdf, MOTORS, to_urdf

REST = {"left": [-1.0, -102.1, 94.7, 69.8, 4.3, 3.8], "right": [-2.5, -102.7, 96.3, 73.5, 1.1, 2.1]}   # LeRobot units
GRASP_5B = np.array([0.34, -0.065, 0.0])   # right 5 B, tool point in the right arm's base frame (demos' grasps)


class SimBus:
    def __init__(self, inner, side):
        self.inner, self.side = inner, side

    def sync_read(self, data, names):
        return {n: self.inner.present[f"{n}.pos"] for n in names}


class SimInner:
    """xlerobot_2wheels stand-in: both arms in LeRobot units, its max_relative_target rule, servo speed limit."""

    def __init__(self, fps: float, max_relative_target: float = 15.0, joint_speed: float = 90.0,
                 camera_names: tuple = ()):
        self.present = {f"{side}_arm_{m}.pos": v for side, vals in REST.items() for m, v in zip(MOTORS, vals)}
        self.goal = dict(self.present)
        self.max_rel, self.per_step = max_relative_target, joint_speed / fps
        self.bus1, self.bus2 = SimBus(self, "left"), SimBus(self, "right")
        self.is_connected, self.is_calibrated, self.cameras = False, True, {}
        self.clamps = {}                    # key -> how often xlerobot_2wheels' max_relative_target clamped it
        self.camera_names = camera_names    # the view reads these from observation: black frames

    def connect(self, calibrate=True):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        return {**self.present, **{c: np.zeros((48, 64, 3), np.uint8) for c in self.camera_names}}

    def send_action(self, action):
        from lerobot.robots.utils import ensure_safe_goal_position
        arm = {k: float(v) for k, v in action.items() if k.endswith(".pos") and k in self.present}
        safe = ensure_safe_goal_position({k: (v, self.present[k]) for k, v in arm.items()}, self.max_rel)
        for k, asked in arm.items():
            if abs(safe[k] - asked) > 1e-9:
                self.clamps[k] = self.clamps.get(k, 0) + 1
        self.goal.update(safe)
        return dict(safe)

    def advance(self):
        """One control period of servo motion toward the goals."""
        for k, g in self.goal.items():
            p = self.present[k]
            self.present[k] = p + float(np.clip(g - p, -self.per_step, self.per_step))


class SimLeader:
    """xlerobot_leader stand-in: robot keys in LeRobot units; torque only recorded."""

    def __init__(self):
        self.joints = {f"{side}_arm_{m}.pos": v for side, vals in REST.items() for m, v in zip(MOTORS, vals)}
        self.torque, self.is_connected, self.is_calibrated = False, True, True

    def connect(self, calibrate=True):
        pass

    def disconnect(self):
        pass

    def get_action(self):
        return {**self.joints, "x.vel": 0.0, "theta.vel": 0.0}

    def enable_torque(self):
        self.torque = True

    def disable_torque(self):
        self.torque = False


@dataclass
class Jog:
    """Result: per-step rows, the exception that stopped the run (if any), max_relative_target clamps
        (arm joints; gripper's apart: it jumps on open / close commands, by design), largest target step (m)."""
    rows: list = field(default_factory=list)
    error: str = ""
    step: int = -1
    clamps: int = 0
    gripper_clamps: int = 0
    max_target_step: float = 0.0


def kinematics(side: str):
    from leader_ee import default_kinematics
    return default_kinematics(str(ARMS[side].urdf_path))


def leader_path(kin, start: dict, side: str, goal: np.ndarray, speed: float, fps: float, steps: int) -> list[dict]:
    """Leader joints per step: tool point on a straight line from start toward goal at speed (m/s), then held.

    A physical leader can't leave its reach: its own IK (unguarded, iterated to convergence) has to land within 5 mm
        of the line without any joint jumping more than 60 deg in a control step,
        else the leader stops there (an unreachable goal ends at reachable edge).
    """
    import ik_guard
    arm, ik = ARMS[side], ik_guard.unguarded(kin)
    q = np.array([to_urdf(arm, start)[f"{m}.pos"] for m in MOTORS])
    p0 = kin.forward_kinematics(q)[:3, 3]
    dist = max(np.linalg.norm(goal - p0), 1e-9)
    out, stopped = [], False
    for k in range(steps):
        if not stopped:
            s = min(1.0, speed * (k + 1) / fps / dist)
            t = kin.forward_kinematics(q)
            t[:3, 3] = p0 + s * (goal - p0)
            q_new = q
            for _ in range(10):
                q_new = np.asarray(ik(q_new, t, orientation_weight=0.0), float)
            if (np.linalg.norm(kin.forward_kinematics(q_new)[:3, 3] - t[:3, 3]) > 0.005
                    or np.abs(q_new[:5] - q[:5]).max() > 60.0):
                stopped = True
            else:
                q = q_new
        out.append({**start, **from_urdf(arm, {f"{m}.pos": v for m, v in zip(MOTORS[:5], q[:5])})})
    return out


class Sim:
    """LeRobot's env pipeline on the config, with simulated arm and leader; step(action) records each step."""

    def __init__(self, config: str, joint_speed: float, env_overrides: list[str] | None = None):
        import draccus
        import leader_ee
        from lerobot.rl import gym_manipulator as gm
        from lerobot.robots.so_follower.robot_kinematic_processor import EEBoundsAndSafety
        import single_arm

        self.gm = gm
        cfg = draccus.parse(gm.GymManipulatorConfig, config_path=config, args=list(env_overrides or []))
        env_cfg = cfg.env
        self.side, self.fps = env_cfg.robot.arm, float(env_cfg.fps)
        self.arm = ARMS[self.side]
        gm.log_say = lambda *a, **k: None                   # no speech in a simulation
        self.inner = SimInner(self.fps, env_cfg.robot.max_relative_target, joint_speed, tuple(env_cfg.robot.cameras))
        self.robot = single_arm.XLeRobotSingleArm(env_cfg.robot, inner=self.inner)
        self.leader = SimLeader()

        def move(teleop, target, duration_s=2.0):          # LeRobot's leader move, done at once
            teleop.enable_torque()
            teleop.joints.update({k: v for k, v in target.items() if k in teleop.joints})

        self.kin = kinematics(self.side)
        self.teleop = leader_ee.XLeRobotLeaderEE(env_cfg.teleop, leader=self.leader, follower=self.robot,
                                                 kinematics=self.kin, listen=False, move=move, out=lambda s: None)
        reset = env_cfg.processor.reset
        self.env = gm.RobotEnv(robot=self.robot, use_gripper=True, display_cameras=False,
                               reset_pose=reset.fixed_reset_joint_positions, reset_time_s=0.0)
        self.env_proc, self.act_proc = gm.make_processors(self.env, self.teleop, env_cfg, "cpu")
        self.bounds = env_cfg.processor.inverse_kinematics.end_effector_bounds
        self.targets = []
        bounds_step = next(s for s in self.act_proc.steps if isinstance(s, EEBoundsAndSafety))
        bounds_action = bounds_step.action

        def record(action):                                 # the target after bounds, as IK gets it
            out = bounds_action(action)
            self.targets.append(np.array([out["ee.x"], out["ee.y"], out["ee.z"]]))
            return out

        bounds_step.action = record
        original_send = self.robot.send_action

        def send_and_move(action):
            sent = original_send(action)
            self.inner.advance()
            return sent

        self.robot.send_action = send_and_move
        self.transition = gm.reset_and_build_transition(self.env, self.env_proc, self.act_proc)
        self.jog = Jog()

    def step(self, k: int, action) -> bool:
        """One env step with this action; a row per step; False once an exception stopped the run."""
        from lerobot.processor import TransitionKey
        arm, kin = self.arm, self.kin
        ik_prev = (self.transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}).get("IK_solution")
        ref = kin.forward_kinematics(np.asarray(ik_prev, float))[:3, 3] if ik_prev is not None else None
        try:
            self.transition = self.gm.step_env_and_process_transition(self.env, self.transition, action,
                                                                      self.env_proc, self.act_proc)
        except Exception as e:  # noqa: BLE001 - run reports where and why it stopped
            self.jog.error, self.jog.step = f"{type(e).__name__}: {e}", k
            return False
        comp = self.transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
        ik = np.asarray(comp.get("IK_solution"), float) if comp.get("IK_solution") is not None else None
        measured = to_urdf(arm, self.inner.present)
        leader_tool = kin.forward_kinematics(np.array([to_urdf(arm, self.leader.joints)[f"{m}.pos"] for m in MOTORS]))
        self.jog.rows.append({
            "step": k, "phase": self.teleop.phase.value, "leader": leader_tool[:3, 3], "ref": ref,
            "target": self.targets[-1] if self.targets else None,
            "ik_tool": kin.forward_kinematics(ik)[:3, 3] if ik is not None else None,
            "measured_tool": kin.forward_kinematics(np.array([measured[f"{m}.pos"] for m in MOTORS]))[:3, 3],
            "ik": ik, "measured": np.array([measured[f"{m}.pos"] for m in MOTORS]),
            "sent_gap": max(abs(self.robot._last_command.get(f"{arm.prefix}{m}.pos", 0.0)
                                - from_urdf(arm, {f"{m}.pos": ik[i]}).get(f"{arm.prefix}{m}.pos", 0.0))
                            for i, m in enumerate(MOTORS[:5])) if ik is not None else 0.0,
        })
        return True

    def done(self) -> Jog:
        self.jog.clamps = sum(n for k, n in self.inner.clamps.items() if "gripper" not in k)
        self.jog.gripper_clamps = sum(n for k, n in self.inner.clamps.items() if "gripper" in k)
        steps = [np.linalg.norm(b - a) for a, b in zip(self.targets, self.targets[1:])]
        self.jog.max_target_step = max(steps) if steps else 0.0
        return self.jog


def run(config: str = "training/hil_serl/configs/env_right_pink_eraser.json", speed: float = 0.15,
        joint_speed: float = 90.0, steps: int = 40, takeover_at: int = 3, goal: np.ndarray = GRASP_5B,
        env_overrides: list[str] | None = None, guard: bool = True) -> Jog:
    """Leader takeover at rest (space, tab), then leader's tool point toward goal at speed (m/s)."""
    import ik_guard
    import torch

    with ik_guard.installed(guard):
        sim = Sim(config, joint_speed, env_overrides)
        neutral, path = torch.tensor([0.0, 0.0, 0.0, 1.0]), None
        for k in range(steps):
            if k == takeover_at:
                sim.teleop.on_key("space")
            if k == takeover_at + 1:
                sim.teleop.on_key("tab")
            if k == takeover_at + 2:
                path = leader_path(sim.kin, {**sim.leader.joints}, sim.side, goal, speed, sim.fps, steps)
            if path is not None:
                sim.leader.joints.update(path[k - takeover_at - 2])
            if not sim.step(k, neutral):
                break
        return sim.done()


def run_policy(actions, config: str = "training/hil_serl/configs/env_right_pink_eraser.json",
               joint_speed: float = 90.0, guard: bool = True) -> Jog:
    """Policy-style actions (delta_x, delta_y, delta_z in [-1, 1], gripper 0 / 1 / 2) from rest, nobody taking over."""
    import ik_guard
    import torch

    with ik_guard.installed(guard):
        sim = Sim(config, joint_speed)
        for k, a in enumerate(actions):
            if not sim.step(k, torch.tensor(a, dtype=torch.float32)):
                break
        return sim.done()


def random_actions(steps: int, seed: int) -> list:
    """Uniform deltas in [-1, 1]^3 and a random gripper command, as an untrained policy explores."""
    rng = np.random.default_rng(seed)
    return [list(rng.uniform(-1, 1, 3)) + [float(rng.integers(0, 3))] for _ in range(steps)]


def push_actions(direction, steps: int) -> list:
    """Full deltas toward a face or corner of the box (signs of direction), gripper stay."""
    return [[float(np.sign(d)) for d in direction] + [1.0] for _ in range(steps)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="training/hil_serl/configs/env_right_pink_eraser.json")
    parser.add_argument("--speed", type=float, default=0.15, help="leader tool speed, m/s")
    parser.add_argument("--joint-speed", type=float, default=90.0, help="simulated servo speed, deg/s")
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    jog = run(args.config, args.speed, args.joint_speed, args.steps)
    cm = lambda v: "-" if v is None else " ".join(f"{x * 100:5.1f}" for x in v)
    print(" k phase     leader tool (cm)     ref = FK(IK prev)     IK tool             measured tool       "
          "sent-IK gap (deg)")
    for r in jog.rows:
        print(f"{r['step']:2d} {r['phase']:9s} {cm(r['leader'])} | {cm(r['ref'])} | {cm(r['ik_tool'])} | "
              f"{cm(r['measured_tool'])} | {r['sent_gap']:5.1f}")
    print(f"max_relative_target clamps: {jog.clamps}; " + (f"stopped at step {jog.step}: {jog.error}" if jog.error
                                                          else "no exception"))


if __name__ == "__main__":
    main()
