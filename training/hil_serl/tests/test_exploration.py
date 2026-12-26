"""Exploration in simulated env (sim_jog.py): what an untrained policy or a pushed takeover does to the target.

Policy-style actions from rest (uniform deltas in [-1, 1]^3, random gripper),
    full pushes into every face and corner of the right arm's box, and leader's goals in the far corners,
    through LeRobot's real env pipeline.
    With IK guard (ik_guard.py): no exception, no max_relative_target clamp on an arm joint
        (the gripper's open / close jumps are clamped by design),
        every target step within the delta bound (sqrt(3) x 1 cm) plus 0.7 mm, the target in the box.
    Without it, the far corners flip IK and raise "EE jump" (test that keeps the guard honest).
"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("placo", reason="placo not installed (separate HIL env: setup_hil_env.sh)")
REPO = Path(__file__).resolve().parents[3]
STEP_BOUND = np.sqrt(3) * 0.01 + 0.0007
CORNERS = [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]
FACES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


@pytest.fixture(autouse=True)
def _at_repo(monkeypatch):
    monkeypatch.chdir(REPO)   # config's URDF path is relative to repository root


def safe(j, box=None):
    assert j.error == "", j.error
    assert j.clamps == 0
    assert j.max_target_step <= STEP_BOUND
    if box is not None:
        end = j.rows[-1]["target"]
        assert np.all(end >= np.array(box["min"]) - 1e-6) and np.all(end <= np.array(box["max"]) + 1e-6)


def box():
    import json
    env = json.loads((REPO / "training/hil_serl/configs/env_right_pink_eraser.json").read_text())["env"]
    return env["processor"]["inverse_kinematics"]["end_effector_bounds"]


@pytest.mark.parametrize("direction", [(1, 1, 1), (1, -1, -1)])
def test_corner_push_without_the_guard_flips_the_ik(direction):
    import sim_jog
    j = sim_jog.run_policy(sim_jog.push_actions(direction, 80), guard=False)
    assert "EE jump" in j.error


@pytest.mark.parametrize("direction", FACES + CORNERS)
def test_push_into_every_face_and_corner(direction):
    import sim_jog
    safe(sim_jog.run_policy(sim_jog.push_actions(direction, 80)), box())


@pytest.mark.parametrize("seed", range(4))
def test_random_policy_from_rest(seed):
    import sim_jog
    safe(sim_jog.run_policy(sim_jog.random_actions(300, seed)), box())
