"""IK continuity guard for the HIL-SERL env: no IK branch flips, target stops at the reachable edge instead.

LeRobot's InverseKinematicsRLStep starts each solve from its previous solution,
    and the env's next reference is FK of the solution.
    Near full reach (and with a fast-moving target) placo's 8 iterations can land on another branch:
        elbow swings 30-60 deg for a few steps, then flips by 120-141 deg, FK(solution) leaves its own target by 5-22 cm,
        and EEBoundsAndSafety raises on next target ("EE jump", sim_jog.py and jog crash).
Rule, per solve (arm joints; the gripper passes through):
    1. Step from the previous solution is scaled by one common fraction so no joint moves more than MAX_JOINT_STEP_DEG
        (25: clean simulated jogs need up to 21.2 deg per step, shoulder_lift out of the fold at 0.3 m/s;
        demos at 10 Hz up to 13; the steps before each crash, flips 120-141);
    2. Result is kept only if FK of it is no farther from target than the previous solution was (TOLERANCE_M slack);
        else previous solution stays. The env's reference then stays put, next target is at most one delta from it,
        and target stops at the reachable edge.
install() wraps the IK of LeRobot's RobotKinematics and kinematics_np.NumpyKinematics in place (run_hil.py; sim_jog.py
    with guard=True); uninstall() restores them. Interventions are counted (STATS) and logged at a low rate.
"""
import contextlib
import logging

import numpy as np

MAX_JOINT_STEP_DEG = 25.0
TOLERANCE_M = 0.001
LOG_EVERY = 50
STATS = {"solves": 0, "scaled": 0, "kept_previous": 0}
log = logging.getLogger("hil.ik_guard")


def guard_solution(kin, current: np.ndarray, desired: np.ndarray, solution: np.ndarray,
                   max_step: float = MAX_JOINT_STEP_DEG, tolerance: float = TOLERANCE_M) -> tuple[np.ndarray, str]:
    """Return solution to use and what happened: "ok", "scaled" or "kept" (previous one)."""
    current, solution = np.asarray(current, float), np.asarray(solution, float)
    n = len(getattr(kin, "joint_names", [])) or len(solution)
    arm = [i for i, name in enumerate(getattr(kin, "joint_names", [])[:n]) if name != "gripper"] or list(range(n))
    step = solution[arm] - current[arm]
    biggest = float(np.abs(step).max()) if len(step) else 0.0
    out, status = solution.copy(), "ok"

    if biggest > max_step:
        out[arm] = current[arm] + step * (max_step / biggest)
        status = "scaled"

    target = np.asarray(desired, float)[:3, 3]
    before = np.linalg.norm(kin.forward_kinematics(current)[:3, 3] - target)
    after = np.linalg.norm(kin.forward_kinematics(out)[:3, 3] - target)

    if after > before + tolerance:
        out = solution.copy()                  # gripper and any other values: as solved
        out[arm] = current[arm]
        status = "kept"
    return out, status


def _wrap(original):
    def inverse_kinematics(self, current_joint_pos, desired_ee_pose, *args, **kwargs):
        solution = original(self, current_joint_pos, desired_ee_pose, *args, **kwargs)
        out, status = guard_solution(self, current_joint_pos, desired_ee_pose, solution)
        STATS["solves"] += 1
        if status != "ok":
            STATS["scaled" if status == "scaled" else "kept_previous"] += 1
            events = STATS["scaled"] + STATS["kept_previous"]
            if events == 1 or events % LOG_EVERY == 0:
                log.warning("IK guard: %s (%d scaled, %d kept previous in %d solves)", status, STATS["scaled"],
                            STATS["kept_previous"], STATS["solves"])
        return out

    inverse_kinematics._unguarded = original
    return inverse_kinematics


def _classes():
    from kinematics_np import NumpyKinematics
    out = [NumpyKinematics]
    with contextlib.suppress(ImportError):
        from lerobot.model.kinematics import RobotKinematics
        out.append(RobotKinematics)
    return out


def install() -> None:
    for cls in _classes():
        if not hasattr(cls.inverse_kinematics, "_unguarded"):
            cls.inverse_kinematics = _wrap(cls.inverse_kinematics)


def uninstall() -> None:
    for cls in _classes():
        original = getattr(cls.inverse_kinematics, "_unguarded", None)
        if original is not None:
            cls.inverse_kinematics = original


def unguarded(kin):
    """Kinematics' raw IK (for simulating a physical leader arm, which has no such guard)."""
    method = type(kin).inverse_kinematics
    return lambda *a, **k: getattr(method, "_unguarded", method)(kin, *a, **k)


@contextlib.contextmanager
def installed(active: bool = True):
    """Guard on (or off) for a block, restoring previous state after."""
    was = any(hasattr(cls.inverse_kinematics, "_unguarded") for cls in _classes())
    (install if active else uninstall)()
    try:
        yield
    finally:
        (install if was else uninstall)()
