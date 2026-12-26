"""IK guard (ik_guard.py): steps scaled to MAX_JOINT_STEP_DEG, a solution farther from the target not taken."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arms import ARMS, MOTORS, TARGET_FRAME
import ik_guard
from kinematics_np import NumpyKinematics

REST = np.array([0.0, 194.0, 179.0, 69.9, -1.6, 28.2])      # right arm rest, view units
OUT = np.array([0.0, 120.0, 100.0, 60.0, 0.0, 28.2])        # reaching forward


def kin():
    return NumpyKinematics(str(ARMS["right"].urdf_path), TARGET_FRAME, list(MOTORS))


def target_of(k, q):
    return k.forward_kinematics(q)


def test_small_step_passes_unchanged():
    k = kin()
    q1 = OUT + np.array([2.0, -3.0, 1.0, 0.0, 0.0, 0.0])
    out, status = ik_guard.guard_solution(k, OUT, target_of(k, q1), q1)
    assert status == "ok" and np.allclose(out, q1)


def test_large_step_toward_the_target_is_scaled():
    k = kin()
    out, status = ik_guard.guard_solution(k, REST, target_of(k, OUT), OUT)    # 79 deg on the elbow in one step
    assert status == "scaled"
    assert np.abs(out[:5] - REST[:5]).max() == pytest.approx(ik_guard.MAX_JOINT_STEP_DEG)
    assert out[5] == OUT[5]                                                  # gripper as solved


def test_solution_farther_from_the_target_is_not_taken():
    k = kin()
    flipped = OUT + np.array([0.0, 0.0, -60.0, 0.0, 0.0, 3.0])             # a branch away from the target
    out, status = ik_guard.guard_solution(k, OUT, target_of(k, OUT + 0.5), flipped)
    assert status == "kept" and np.allclose(out[:5], OUT[:5]) and out[5] == flipped[5]


def test_install_wraps_and_uninstall_restores():
    from kinematics_np import NumpyKinematics as Nk
    raw = Nk.inverse_kinematics
    with ik_guard.installed(True):
        assert hasattr(Nk.inverse_kinematics, "_unguarded")
        assert ik_guard.unguarded(kin()) is not None
    assert Nk.inverse_kinematics is raw
