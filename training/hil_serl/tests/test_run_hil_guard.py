"""Crash safety (run_hil.run_guarded): an exception in env loop still glides arm home and drops torque."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_exception_releases_the_arm_home_then_torque_off(tmp_path, monkeypatch):
    import run_hil
    import sim_jog
    from single_arm import ACTIVE, XLeRobotSingleArm, XLeRobotSingleArmConfig

    inner = sim_jog.SimInner(fps=10, joint_speed=600.0)
    sent = inner.send_action

    def send_and_move(action):   # arm follows each command at once (servo fast enough for test)
        out = sent(action)
        inner.advance()
        return out

    inner.send_action = send_and_move
    view = XLeRobotSingleArm(XLeRobotSingleArmConfig(arm="right", calibration_dir=tmp_path, return_home_s=0.3),
                             inner=inner)
    view.connect()                                      # home = rest pose at connect
    home = dict(inner.present)
    inner.present["right_arm_elbow_flex.pos"] -= 60.0   # arm out over table, as during crash
    said = []

    def env_loop():
        raise ValueError("EE jump 0.073m > 0.05m")

    with pytest.raises(ValueError, match="EE jump"):
        run_hil.run_guarded(env_loop, log=said.append)
    assert "right" not in ACTIVE and not inner.is_connected             # released, buses closed (torque off)
    assert inner.present["right_arm_elbow_flex.pos"] == pytest.approx(home["right_arm_elbow_flex.pos"], abs=0.5)
    assert any("released right" in s for s in said)


def test_one_arm_failing_does_not_stop_the_other(monkeypatch):
    import run_hil
    import single_arm

    calls = []

    class Fake:
        def __init__(self, side, fail):
            self.side, self.fail = side, fail

        def disconnect(self):
            calls.append(self.side)
            single_arm.ACTIVE.pop(self.side, None)
            if self.fail:
                raise RuntimeError("bus gone")

    monkeypatch.setattr(single_arm, "ACTIVE", {"left": Fake("left", True), "right": Fake("right", False)})
    said = []
    run_hil.run_guarded(lambda: None, log=said.append)
    assert calls == ["left", "right"] and any("left arm: disconnect failed" in s for s in said)


def test_ctrl_c_is_ignored_while_the_arm_glides_home(monkeypatch):
    import signal

    import run_hil
    import single_arm

    seen = []

    class Fake:
        def disconnect(self):
            seen.append(signal.getsignal(signal.SIGINT))   # handler while the glide runs
            single_arm.ACTIVE.pop("right", None)

    monkeypatch.setattr(single_arm, "ACTIVE", {"right": Fake()})
    before = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        run_hil.run_guarded(lambda: (_ for _ in ()).throw(KeyboardInterrupt), log=lambda s: None)
    assert seen == [signal.SIG_IGN] and signal.getsignal(signal.SIGINT) is before   # ignored, then restored
