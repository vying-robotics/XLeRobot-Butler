"""Per-arm constants and unit conversions for single-arm HIL-SERL on the XLeRobot (arm: left | right).

Conventions (one place, used by single_arm.py, leader_ee.py, make_arm_urdf.py, and tests):
    Joint names  LeRobot's SO-101 names, the ones its HIL-SERL kinematics passes to placo as URDF joint names:
                 shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
                 On robot they are <side>_arm_<name> (xlerobot_2wheels: left arm on bus 1, right arm on bus 2).
    Joint units  single-arm view reports URDF joint angles in degrees:
                    urdf_deg = sign * lerobot_deg + degrees(offset), with sign / offset per joint from twin bridge
                    (xlerobot-ros2 xlerobot_hardware/config/twin_bridge.yaml: measured at twin's zero pose,
                    arms straight forward, horizontal; fingertip-fitted).
                 LeRobot degrees are calibrated `use_degrees=true` values that every demo, model and DAgger session uses.
    Gripper      reported as closure in percent: closure = GRIPPER_OPEN - lerobot_percent, clamped to
                 0..GRIPPER_OPEN, so it rises when closing as LeRobot's discrete gripper step assumes
                 ("SO100 sign: joint position increases on close"; ours rises on opening: ~2 closed, ~27 open in demos).
                 env max_gripper_pos = GRIPPER_OPEN: command 0 (close) -> closure 30 -> 0 %; 2 (open) -> 30 %.
    EE frame     <side>_arm_base: origin at the arm's mount (URDF Base / Base_2),
                 axes parallel to robot's base_link: x forward, y left, z up; metres.
                 Tool point gripper_frame_link: between fingertips, 2 cm back from tips
                 (twin's gripper site, xlerobot-sim build_mjcf.py GRIPPER_SITE_POS in Fixed_Jaw frame).
"""
from dataclasses import dataclass
import math
from pathlib import Path

HERE = Path(__file__).parent
MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_MOTORS = MOTORS[:5]
GRIPPER_OPEN = 30.0                       # percent: demos open to ~25-29 %, rest ~2 %, holding an item ~5 %
GRIPPER_SITE_POS = (-0.007, -0.087, 0.0)  # tool point in Fixed_Jaw frame (m)
TARGET_FRAME = "gripper_frame_link"


@dataclass(frozen=True)
class Arm:
    side: str                 # left | right
    urdf_joints: tuple        # our URDF's names for MOTORS, in order
    base_link: str            # URDF link the arm is mounted on (child of base_link)
    jaw_link: str             # fixed jaw (tool point parent)
    signs: tuple              # urdf = sign * lerobot + offset, per arm joint (gripper not mapped)
    offsets_rad: tuple
    bus: str                  # xlerobot_2wheels bus holding this arm

    @property
    def prefix(self) -> str:
        return f"{self.side}_arm_"

    @property
    def other(self) -> str:
        return "left" if self.side == "right" else "right"

    @property
    def urdf_path(self) -> Path:
        return HERE / "urdf" / f"xlerobot_{self.side}_arm.urdf"

    @property
    def root_link(self) -> str:
        return f"{self.side}_arm_base"


# twin_bridge.yaml: signs / offsets list Rotation_L ... Jaw_L, then Rotation_R ... Jaw_R (Jaw entries unused)
ARMS = {
    "left": Arm("left", ("Rotation_L", "Pitch_L", "Elbow_L", "Wrist_Pitch_L", "Wrist_Roll_L", "Jaw_L"),
                "Base", "Fixed_Jaw", (1.0, -1.0, 1.0, 1.0, -1.0), (0.0907, 1.5935, 1.4399, -0.014, -0.0855), "bus1"),
    "right": Arm("right", ("Rotation_R", "Pitch_R", "Elbow_R", "Wrist_Pitch_R", "Wrist_Roll_R", "Jaw_R"),
                 "Base_2", "Fixed_Jaw_2", (1.0, -1.0, 1.0, 1.0, -1.0), (0.0436, 1.5952, 1.4434, -0.0628, -0.0017),
                 "bus2"),
}


def to_urdf(arm: Arm, lerobot: dict[str, float]) -> dict[str, float]:
    """Robot keys (<side>_arm_<motor>.pos, LeRobot degrees / gripper percent) -> view keys (<motor>.pos, URDF)."""
    out = {}
    for i, m in enumerate(ARM_MOTORS):
        out[f"{m}.pos"] = arm.signs[i] * float(lerobot[f"{arm.prefix}{m}.pos"]) + math.degrees(arm.offsets_rad[i])
    out["gripper.pos"] = min(max(GRIPPER_OPEN - float(lerobot[f"{arm.prefix}gripper.pos"]), 0.0), GRIPPER_OPEN)
    return out


def from_urdf(arm: Arm, view: dict[str, float]) -> dict[str, float]:
    """Inverse of to_urdf for keys given (a gripper closure outside 0..GRIPPER_OPEN is clamped)."""
    out = {}
    for i, m in enumerate(ARM_MOTORS):
        if f"{m}.pos" in view:
            out[f"{arm.prefix}{m}.pos"] = (float(view[f"{m}.pos"]) - math.degrees(arm.offsets_rad[i])) / arm.signs[i]
    if "gripper.pos" in view:
        closure = min(max(float(view["gripper.pos"]), 0.0), GRIPPER_OPEN)
        out[f"{arm.prefix}gripper.pos"] = GRIPPER_OPEN - closure
    return out


def scale_step(target: dict[str, float], reference: dict[str, float], max_step: float,
               exempt: frozenset[str] = frozenset()) -> dict[str, float]:
    """Move all joints toward target by one common fraction, so that no joint moves more than max_step.

    Keeps joint-space direction of the step (limit_steps clips each joint on its own, which bends the arm's path:
        near folded rest the IK moves joints far more than 8 deg for a 1 cm tool step,
        and per-joint clip sent tool 10-25 cm up or 3 cm under the table in sim_jog.py).
        Joints in exempt (gripper) or without a reference pass unchanged and don't set the fraction.
    """
    if max_step <= 0:
        raise ValueError(f"max_step must be positive, not {max_step}")
    moves = [abs(v - reference[k]) for k, v in target.items() if k not in exempt and reference.get(k) is not None]
    s = min(1.0, max_step / max(moves)) if moves and max(moves) > 0 else 1.0
    return {k: v if k in exempt or reference.get(k) is None else reference[k] + s * (v - reference[k])
            for k, v in target.items()}


def limit_steps(target: dict[str, float], reference: dict[str, float], max_step: float,
                exempt: frozenset[str] = frozenset()) -> dict[str, float]:
    """Each joint moved at most max_step from reference (xlerobot-ros2 xlerobot_policy/step_limit.py, same rule).

    Joints in exempt (grippers: a grasp should close at once) or without a reference pass unchanged.
    """
    if max_step <= 0:
        raise ValueError(f"max_step must be positive, not {max_step}")
    return {k: v if k in exempt or reference.get(k) is None
            else min(max(v, reference[k] - max_step), reference[k] + max_step) for k, v in target.items()}
