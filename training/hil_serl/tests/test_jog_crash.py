"""Jog crash (leader takeover from rest toward right 5 B; EE jump 0.073 m > 0.05 m), offline in sim_jog.py.

LeRobot's real env pipeline with a slow simulated arm (20 deg/s, clamped by xlerobot_2wheels' max_relative_target),
    leader at 15 cm/s.
    The old behavior (leader delta against the sent command; per-joint 8 deg clip from the last command)
        is patched back in to show the test catches it: target runs past the leader to reach limit and the IK flips.
    The fix (delta against env's IK target; one common step fraction from measured position)
        tracks the leader without a clamp or a jump.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arms import from_urdf, limit_steps, MOTORS, scale_step, to_urdf

pytest.importorskip("placo", reason="placo not installed (separate HIL env: setup_hil_env.sh)")
REPO = Path(__file__).resolve().parents[3]


def legacy(monkeypatch):
    """Behavior before the fix, patched into single_arm.XLeRobotSingleArm."""
    import single_arm

    def command_reference(self):
        measured = self.robot_positions()
        fresh = time.monotonic() - self._last_command_time <= self.config.command_reference_timeout_s
        return {**measured, **self._last_command} if fresh and self._last_command else measured

    def send_action(self, action):
        target = from_urdf(self.arm, {k: float(v) for k, v in action.items() if k in self.action_features})
        now = time.monotonic()
        fresh = now - self._last_command_time <= self.config.command_reference_timeout_s
        reference = dict(self._last_command) if fresh and self._last_command else self.robot_positions()
        limited = limit_steps(target, reference, self.config.max_command_step_deg,
                              exempt=frozenset({f"{self.arm.prefix}gripper.pos"}))

        sent = self.inner.send_action({**self._other_hold, **limited, "x.vel": 0.0, "theta.vel": 0.0})
        self._last_command = {**self._last_command, **{k: float(sent.get(k, v)) for k, v in limited.items()}}
        self._last_command_time = now
        mine = {k: float(sent.get(k, limited.get(k, 0.0))) for k in (f"{self.arm.prefix}{m}.pos" for m in MOTORS)}
        view = to_urdf(self.arm, mine)
        return {k: view[k] for k in action if k in view}

    monkeypatch.setattr(single_arm.XLeRobotSingleArm, "command_reference", command_reference)
    monkeypatch.setattr(single_arm.XLeRobotSingleArm, "send_action", send_action)


def jog(monkeypatch, guard: bool):
    import sim_jog
    monkeypatch.chdir(REPO)   # config's URDF path is relative to repository root
    return sim_jog.run(config=str(REPO / "training/hil_serl/configs/env_right_pink_eraser.json"), speed=0.15,
                       joint_speed=20.0, steps=60, guard=guard)


def test_old_behavior_reproduces_the_crash(monkeypatch):
    legacy(monkeypatch)
    j = jog(monkeypatch, guard=False)                                   # as robot ran it (no IK guard either)
    assert "EE jump" in j.error                                         # the crash
    assert j.clamps > 0                                                 # the clamp warnings before it
    assert max(r["ik_tool"][0] - r["leader"][0] for r in j.rows if r["ik_tool"] is not None) > 0.05   # runaway


@pytest.mark.parametrize("guard", [False, True])
def test_fixed_jog_tracks_the_leader(monkeypatch, guard):
    j = jog(monkeypatch, guard)                                 # tracking fix holds on its own and with IK guard
    rows = [r for r in j.rows if r["ik_tool"] is not None]
    assert j.error == "" and j.clamps == 0
    assert max(r["ik_tool"][0] - r["leader"][0] for r in rows) < 0.005  # never ahead of the leader
    assert np.linalg.norm(rows[-1]["ik_tool"] - rows[-1]["leader"]) < 0.005   # ends on it


def test_scale_step_keeps_the_direction():
    ref = {"a.pos": 0.0, "b.pos": 10.0, "gripper.pos": 5.0}
    out = scale_step({"a.pos": 40.0, "b.pos": 0.0, "gripper.pos": 25.0}, ref, 8.0, exempt=frozenset({"gripper.pos"}))
    assert out["a.pos"] == pytest.approx(8.0) and out["b.pos"] == pytest.approx(8.0)    # 1/5 of each move
    assert out["gripper.pos"] == 25.0                                                   # exempt: at once
    small = scale_step({"a.pos": 3.0, "b.pos": 9.0}, ref, 8.0)
    assert small == {"a.pos": 3.0, "b.pos": 9.0}                                        # within limit: unchanged
