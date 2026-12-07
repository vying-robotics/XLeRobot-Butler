"""XLerobotLeader as an actuated teleop for LeRobot's DAgger handover, with fake leader arms (no hardware).

    cd training/lerobot_teleoperator_xlerobot_leader && PYTHONPATH=. python -m unittest discover tests
"""
import unittest
from typing import ClassVar

from lerobot.common.control_utils import teleop_smooth_move_to, teleop_supports_feedback

from lerobot_teleoperator_xlerobot_leader import XLerobotLeader, XLerobotLeaderConfig

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class FakeBus:
    def __init__(self, log, pos):
        self.log, self.pos = log, pos

    def sync_read(self, name):
        self.log.append(("read", name))
        return dict(self.pos)

    def sync_write(self, name, values):
        self.log.append(("write", name, dict(values)))


class FakeArm:
    """Stands in for one SO leader arm: records feedback and torque calls."""

    action_features: ClassVar[dict[str, type]] = {f"{m}.pos": float for m in MOTORS}

    def __init__(self, log, start):
        self.pos = {m: start for m in MOTORS}
        self.bus = FakeBus(log, self.pos)
        self.log = log
        self.sent = []

    def get_action(self):
        return {f"{m}.pos": v for m, v in self.pos.items()}

    def send_feedback(self, feedback):
        self.sent.append(dict(feedback))

    def enable_torque(self):
        self.log.append(("torque", True))

    def disable_torque(self):
        self.log.append(("torque", False))


class XLerobotLeaderFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.leader = XLerobotLeader(XLerobotLeaderConfig(use_keyboard_base=False))
        self.log_l, self.log_r = [], []
        self.leader.left_arm, self.leader.right_arm = FakeArm(self.log_l, 10.0), FakeArm(self.log_r, -10.0)

    def test_feedback_features_are_the_arm_joints(self):
        fb = self.leader.feedback_features
        self.assertEqual(len(fb), 12)
        self.assertNotIn("x.vel", fb)
        self.assertIn("left_arm_gripper.pos", fb)
        self.assertTrue(teleop_supports_feedback(self.leader))   # LeRobot's DAgger then drives the leaders

    def test_send_feedback_routes_each_arm_and_drops_base(self):
        self.leader.send_feedback({"left_arm_elbow_flex.pos": 5.0, "right_arm_gripper.pos": 40.0, "x.vel": 0.3})
        self.assertEqual(self.leader.left_arm.sent, [{"elbow_flex.pos": 5.0}])
        self.assertEqual(self.leader.right_arm.sent, [{"gripper.pos": 40.0}])

    def test_enable_torque_sets_goal_to_present_first(self):
        self.leader.enable_torque()
        for log in (self.log_l, self.log_r):
            self.assertEqual([e[0] for e in log], ["read", "write", "torque"])
            self.assertEqual(log[1][1], "Goal_Position")
            self.assertTrue(log[2][1])

    def test_dagger_handover_moves_leaders_to_follower_target(self):
        """teleop_smooth_move_to (DAgger's AUTONOMOUS -> PAUSED) with a follower action that also has base keys."""
        target = {**{f"left_arm_{m}.pos": 30.0 for m in MOTORS}, **{f"right_arm_{m}.pos": -30.0 for m in MOTORS},
                  "x.vel": 0.0, "theta.vel": 0.0}
        teleop_smooth_move_to(self.leader, target, duration_s=0.1, fps=30)
        self.assertEqual(self.log_l[-1], ("torque", True))
        self.assertEqual(self.leader.left_arm.sent[0], {f"{m}.pos": 10.0 for m in MOTORS})    # starts where it is
        self.assertEqual(self.leader.left_arm.sent[-1], {f"{m}.pos": 30.0 for m in MOTORS})   # ends on target
        self.assertEqual(self.leader.right_arm.sent[-1], {f"{m}.pos": -30.0 for m in MOTORS})
        self.leader.disable_torque()   # PAUSED -> CORRECTING: limp for hand guiding
        self.assertEqual(self.log_l[-1], ("torque", False))


if __name__ == "__main__":
    unittest.main()
