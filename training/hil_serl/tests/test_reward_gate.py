"""Release gate (reward_gate.py): no success while gripper holds the item; same phases as the dataset labels."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward_gate import GRIPPER_OPEN, release_frame, ReleaseGate


def trace(*parts):
    """(percent, frames) pieces -> gripper trace."""
    return np.concatenate([np.full(n, v, float) for v, n in parts])


def test_open_hold_release_then_stays_open_until_reset():
    gate = ReleaseGate(fps=10)                      # hold 0.3 s = 3 frames
    seq = trace((2, 5), (28, 5), (5, 3), (25, 2), (2, 5))
    opened = [gate.update(g) for g in seq]
    assert not any(opened[:13])                     # rest, open, holding: shut
    assert opened[13] and all(opened[13:])          # first reopen frame, and back at rest after it
    gate.reset()
    assert not gate.open


def test_short_close_is_not_a_hold():
    gate = ReleaseGate(fps=10)
    for g in trace((28, 3), (5, 2), (28, 3)):       # 2 frames closed < 3
        gate.update(g)
    assert not gate.open


def test_must_open_before_the_grasp():
    gate = ReleaseGate(fps=10)
    for g in trace((2, 10), (12, 3)):               # closed at rest, then only slightly open (< OPEN)
        gate.update(g)
    assert not gate.open


def test_release_frame_matches_dataset_phases():
    pytest.importorskip("pandas")
    import build_reward_dataset as b
    g = trace((2, 30), (27, 40), (4, 60), (26, 20), (2, 30))
    state = np.zeros((len(g), 12))
    state[:, 6 + 5] = g                             # right gripper
    state[:, 6:11] = np.linspace(0, 50, len(g))[:, None]   # right arm moves: the active arm
    arm, _, release = b.phases(state, masks=(np.ones(len(g), bool), np.ones(len(g), bool)))
    assert arm == 1 and release_frame(g, fps=30) == release


def test_close_off_the_table_is_not_a_grasp():
    """Round 7's pattern: open, close on nothing while lifting off rest, reopen, then real grasp at the table."""
    from reward_gate import tool_ok
    g = trace((25, 10), (2, 60), (25, 300), (4, 120), (14, 30), (2, 30))
    hold, release = np.zeros(len(g), bool), np.zeros(len(g), bool)
    hold[380:480] = True                                    # tool down at the table (grasp)
    release[20:520] = True                                  # away from rest from early on (the early close too)
    assert release_frame(g, fps=30) == 70                   # without check: the early reopen
    assert release_frame(g, fps=30, masks=(hold, release)) == 490
    assert tool_ok((0.18, 0.0, 0.043)) == (False, False)   # rest
    assert tool_ok((0.30, -0.05, 0.08)) == (False, True)   # lifting off rest (round 7's early close)
    assert tool_ok((0.34, -0.04, -0.005)) == (True, True)  # down at item


def test_gated_step_holds_back_an_early_success():
    pytest.importorskip("lerobot")
    from lerobot.lerobot_types import TransitionKey
    from reward_gate import gated_step_class

    class AlwaysYes:
        def predict_reward(self, images, threshold):
            return 1.0

    step = gated_step_class()(pretrained_path=None, fps=10)
    step.reward_classifier = AlwaysYes()
    results = []
    for g in trace((28, 3), (5, 4), (25, 1)):
        t = {TransitionKey.OBSERVATION: {"observation.images.head": np.zeros((1, 3, 8, 8))},
             TransitionKey.COMPLEMENTARY_DATA: {"raw_joint_positions": {"gripper.pos": GRIPPER_OPEN - g}},
             TransitionKey.REWARD: 0.0, TransitionKey.DONE: False, TransitionKey.INFO: {}}
        out = step(t)
        results.append((out[TransitionKey.REWARD], out[TransitionKey.DONE], out[TransitionKey.INFO]["release_gate_open"]))
        
    assert all(r == (0.0, False, False) for r in results[:-1])  # open, then holding: classifier's yes undone
    assert results[-1] == (1.0, True, True)                     # released: success counts and ends episode
    step.reset()
    assert not step.gate.open


def test_gated_step_logs_stages_and_probability():
    pytest.importorskip("lerobot")
    from lerobot.lerobot_types import TransitionKey
    from reward_gate import gated_step_class
    import torch

    class Result:
        def __init__(self, p):
            self.probabilities = torch.tensor([p])

    class Classifier:   # predict_reward goes through predict, as LeRobot's Classifier
        p = 0.1

        def predict(self, images):
            return Result(self.p)

        def predict_reward(self, images, threshold):
            return float(self.predict(images).probabilities[0] > threshold)

    lines = []
    step = gated_step_class()(pretrained_path=None, fps=10, log_every_s=0.5, out=lines.append)
    step.reward_classifier = Classifier()
    for g in trace((28, 3), (5, 4), (25, 6)):
        step.reward_classifier.p = 0.9 if g > 20 and step.gate.stage == "released" else 0.1
        step({TransitionKey.OBSERVATION: {"observation.images.head": np.zeros((1, 3, 8, 8))},
              TransitionKey.COMPLEMENTARY_DATA: {"raw_joint_positions": {"gripper.pos": GRIPPER_OPEN - g}},
              TransitionKey.REWARD: 0.0, TransitionKey.DONE: False, TransitionKey.INFO: {}})

    stages = [line for line in lines if "gate " in line and "->" in line]
    assert [line.split("gate ")[1].split(",")[0] for line in stages] == [
        "wait_open -> open", "open -> holding", "holding -> released"]
    assert any(line.startswith("[HIL detector] p 0.90") for line in lines)   # the live probability after the release
    assert not any(line.startswith("[HIL detector] p") and "wait_open" in line for line in lines)   # quiet before
    assert sum("SUCCESS" in line for line in lines) == 1   # why the episode ends, said once


def test_episode_ended_by_a_key_is_not_called_a_detector_success():
    pytest.importorskip("lerobot")
    from lerobot.lerobot_types import TransitionKey
    from reward_gate import gated_step_class

    class Never:
        def predict_reward(self, images, threshold):
            return 0.0

    lines = []
    step = gated_step_class()(pretrained_path=None, fps=10, out=lines.append)
    step.reward_classifier = Never()
    gripper = list(trace((28, 3), (5, 4), (25, 2)))
    for i, g in enumerate(gripper):   # gate released, then f key ends the episode (done on the way in)
        step({TransitionKey.OBSERVATION: {"observation.images.head": np.zeros((1, 3, 8, 8))},
              TransitionKey.COMPLEMENTARY_DATA: {"raw_joint_positions": {"gripper.pos": GRIPPER_OPEN - g}},
              TransitionKey.REWARD: 0.0, TransitionKey.DONE: i == len(gripper) - 1, TransitionKey.INFO: {}})

    assert step.gate.open
    assert not any("SUCCESS" in line for line in lines) and any("key or env" in line for line in lines)
