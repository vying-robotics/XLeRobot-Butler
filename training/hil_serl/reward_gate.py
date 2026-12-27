"""Release gate for the HIL-SERL reward: the item can't be in the tray while the gripper still holds it.

The success detector alone fired early in 4 of 8 held-out successes at threshold 0.5 (the eraser still in the gripper
    over the tray: eval_reward_classifier.py, Dec 24). The gate lets a success count only after the active arm's
    gripper has opened, closed on the item for hold_s, and opened again (the release), the same phases and thresholds
    as build_reward_dataset.py's labels. It stays open for the rest of the episode (the arm may close again at rest)
    and closes on reset(). Gripper in LeRobot percent (rises when opening): rest ~2 %, holding an item ~5 %, open
    ~25-29 % (arms.py).
Where the tool is: the hold counts only at the table, the tool point (arm base frame) away from rest (x > AWAY_X:
    rest x ~0.18 m, every demo grasp and release x >= 0.26 m, both arms) and low (z < GRASP_Z: demo pink eraser grasps
    z -0.8 to +2.0 cm); the release only away from rest. Round 7's DAgger runs start open, close on nothing while
    lifting off the rest pose (tool z 4-11 cm) and reopen at ~2.5 s: without this the gate opened there in every
    trial (Dec 25), and the dataset labels called that a grasp and a release. GRASP_Z suits the pink eraser; a taller
    item needs its own (one right-arm glue stick demo grasped at z 3.1 cm).
GatedRewardClassifierStep: LeRobot's RewardClassifierProcessorStep with the gate; it reads the gripper from the
    transition's raw joint positions (single_arm.py reports closure = GRIPPER_OPEN - percent as gripper.pos), with
    urdf_path the tool point too (FK on the same raw joints), and undoes the classifier's reward and termination
    while the gate is shut. run_hil.py swaps it into gym_manipulator.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np

OPEN, HOLD, RELEASE = 15.0, 9.0, 10.0   # gripper percent, as build_reward_dataset.py
GRIPPER_OPEN = 30.0                     # arms.py: view gripper.pos = GRIPPER_OPEN - LeRobot percent
AWAY_X = 0.23                           # m, tool point x in the arm's base frame: beyond it the arm is away from rest
LOG_P = 0.3                             # periodic detector lines also before gate moves, above this p
GRASP_Z = 0.025                         # m, tool point z: below it the gripper is down at the table (pink eraser)


def tool_ok(point) -> tuple[bool, bool]:
    """Tool point (arm base frame, m) -> (hold may count: away and at the table, release may count: away)."""
    away = point[0] > AWAY_X
    return bool(away and point[2] < GRASP_Z), bool(away)


def tool_masks(states: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Per frame of a recorded 14-value state (LeRobot units): tool_ok for that arm, as two masks (hold, release)."""
    from arms import ARMS, MOTORS, TARGET_FRAME, to_urdf
    from kinematics_np import NumpyKinematics

    arm = ARMS[side]
    kin = NumpyKinematics(str(arm.urdf_path), TARGET_FRAME, list(MOTORS))
    start = 0 if side == "left" else 6
    hold, release = np.zeros(len(states), bool), np.zeros(len(states), bool)
    for i, row in enumerate(states):
        view = to_urdf(arm, {f"{arm.prefix}{m}.pos": float(row[start + j]) for j, m in enumerate(MOTORS)})
        hold[i], release[i] = tool_ok(kin.forward_kinematics(np.array([view[f"{m}.pos"] for m in MOTORS]))[:3, 3])
    return hold, release


class ReleaseGate:
    """Online open -> closed for hold_s -> open again; open (True) from the release to reset()."""

    def __init__(self, fps: float, hold_s: float = 0.3):
        self.hold_frames = max(1, round(hold_s * fps))
        self.reset()

    def reset(self) -> None:
        self.stage, self.closed_for = "wait_open", 0

    @property
    def open(self) -> bool:
        return self.stage == "released"

    def update(self, percent: float, hold_ok: bool = True, release_ok: bool = True) -> bool:
        if self.stage == "wait_open" and percent > OPEN:
            self.stage = "open"
        elif self.stage == "open":
            self.closed_for = self.closed_for + 1 if percent < HOLD and hold_ok else 0
            if self.closed_for >= self.hold_frames:
                self.stage = "holding"
        elif self.stage == "holding" and percent > RELEASE and release_ok:
            self.stage = "released"
        return self.open


def release_frame(gripper: np.ndarray, fps: float, hold_s: float = 0.3,
                  masks: tuple[np.ndarray, np.ndarray] | None = None) -> int | None:
    """First frame at which the gate is open for a whole-episode gripper trace (percent), None if never.

    masks: (hold, release) per frame from tool_masks; None lets every frame count.
    """
    gate = ReleaseGate(fps, hold_s)
    ok = (lambda i: (True, True)) if masks is None else (lambda i: (bool(masks[0][i]), bool(masks[1][i])))
    return next((i for i, g in enumerate(gripper) if gate.update(float(g), *ok(i))), None)


def gated_step_class():
    """GatedRewardClassifierStep, built on first use so this module imports without LeRobot."""
    from lerobot.lerobot_types import TransitionKey
    from lerobot.processor.hil_processor import RewardClassifierProcessorStep

    @dataclass
    class GatedRewardClassifierStep(RewardClassifierProcessorStep):
        fps: float = 10.0
        hold_s: float = 0.3
        urdf_path: str | None = None   # with it, the hold counts only at the table, the release away from rest
        log_every_s: float = 1.0       # live probability line period (past wait_open, or p > LOG_P); 0 = off
        out: Any = print               # where [HIL detector] lines go

        def __post_init__(self):
            super().__post_init__()
            self.gate = ReleaseGate(self.fps, self.hold_s)
            self._kin = None
            self._last_p, self._steps, self._stage, self._ended = None, 0, self.gate.stage, False
            if self.urdf_path:
                from arms import MOTORS, TARGET_FRAME
                from kinematics_np import NumpyKinematics
                self._kin, self._motors = NumpyKinematics(self.urdf_path, TARGET_FRAME, list(MOTORS)), MOTORS

        def _tool(self, raw: dict):
            """Tool point (arm base frame, m) from raw view joints, None without the URDF or the joints."""
            if self._kin is None or any(f"{m}.pos" not in raw for m in self._motors):
                return None
            return self._kin.forward_kinematics(np.array([float(raw[f"{m}.pos"]) for m in self._motors]))[:3, 3]

        def _tool_ok(self, raw: dict) -> tuple[bool, bool]:
            point = self._tool(raw)
            return (True, True) if point is None else tool_ok(point)

        def _capture_probability(self) -> None:
            """Keep classifier's last probability (LeRobot's step only sees the thresholded reward)."""
            clf = self.reward_classifier
            if clf is None or not hasattr(clf, "predict") or getattr(clf.predict, "_captures", False):
                return
            inner = clf.predict

            def predict(images):
                result = inner(images)
                self._last_p = float(result.probabilities.reshape(-1)[0])
                return result

            predict._captures = True
            clf.predict = predict   # predict_reward calls self.predict: instance attribute wins

        def _log(self, percent, point) -> None:
            where = "" if point is None else f", tool x {point[0]:.3f} z {point[2]:.3f} m"
            grip = "" if percent is None else f", gripper {percent:.0f} %"
            stage = self.gate.stage
            if stage != self._stage:
                self.out(f"[HIL detector] gate {self._stage} -> {stage}{grip}{where}")
                self._stage = stage

            every = max(1, round(self.log_every_s * self.fps)) if self.log_every_s > 0 else 0
            p = self._last_p
            if every and self._steps % every == 0 and p is not None and (stage != "wait_open" or p > LOG_P):
                self.out(f"[HIL detector] p {p:.2f} (threshold {self.success_threshold}), gate {stage}{grip}{where}")

        def reset(self) -> None:
            self.gate.reset()
            self._stage, self._steps, self._ended = self.gate.stage, 0, False

        def __call__(self, transition):
            comp = transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}
            raw = comp.get("raw_joint_positions") or {}
            closure = raw.get("gripper.pos")
            percent, point = None, self._tool(raw)
            if closure is not None:
                percent = GRIPPER_OPEN - float(closure)
                self.gate.update(percent, *((True, True) if point is None else tool_ok(point)))

            self._capture_probability()
            out = super().__call__(transition)
            self._steps += 1
            self._log(percent, point)

            if not self._ended and (out.get(TransitionKey.DONE) or transition.get(TransitionKey.TRUNCATED)):
                self._ended = True   # say why episode ends (LeRobot logs it at INFO only)
                p = "" if self._last_p is None else f" (p {self._last_p:.2f})"
                came_done = bool(transition.get(TransitionKey.DONE, False))   # s / f / r keys arrive done already
                if out.get(TransitionKey.DONE) and not came_done and self.gate.open:
                    self.out(f"[HIL detector] SUCCESS{p}: eraser in the tray after the release, episode ends")
                elif transition.get(TransitionKey.TRUNCATED):
                    self.out(f"[HIL detector] time limit, episode ends; gate {self.gate.stage}{p}")
                else:
                    self.out(f"[HIL detector] episode ends (key or env); gate {self.gate.stage}{p}")

            if not self.gate.open:   # a "success" before release: keep the incoming reward and done
                out[TransitionKey.REWARD] = transition.get(TransitionKey.REWARD, 0.0)
                out[TransitionKey.DONE] = transition.get(TransitionKey.DONE, False)

            info = out.get(TransitionKey.INFO) or {}
            info["release_gate_open"] = self.gate.open
            out[TransitionKey.INFO] = info
            return out

    return GatedRewardClassifierStep
