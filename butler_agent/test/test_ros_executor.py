"""ROS executor against fake nav_skills, skill runner, and head camera (one process, own ROS domain)."""
from pathlib import Path
import random
import re
import threading
import time
from types import SimpleNamespace

from butler_agent.catalog import Catalog
from butler_agent.dry_run import DryRunExecutor
from butler_agent.motion import MotionExecutor
from butler_agent.ros_executor import RosExecutor
from butler_agent.scene import Looks
from geometry_msgs.msg import TransformStamped
import pytest
import rclpy
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from xlerobot_interfaces.action import RunSkill

CONFIG = Path(__file__).resolve().parents[2] / "butler_bringup" / "config"
DOCK_XY = (0.0, 0.0)                                         # places.yaml dock_xy


class FakeRobot(Node):
    """nav_skills' Trigger services + latched status, skill runner's action, head camera frames, map pose."""

    def __init__(self):
        super().__init__("fake_robot")
        self.nav = {}                                        # label -> outcome text (default succeeded)
        self.skill_outcome = "succeeded"
        self.skill_detail = None                             # RunSkill detail (None: as below)
        self.goals = []
        self.returned = 0                                    # skills/return_to_rest calls
        self.status = self.create_publisher(String, "skills/status",
                                            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        labels = {"undock": "undock", "dock": "dock at workbench", "go_to_bedroom": "go_to bedroom",
                  "go_to_living_room": "go_to living_room"}
        for service, label in labels.items():
            self.create_service(Trigger, f"skills/{service}", lambda req, res, label=label: self.start(res, label))

        self.create_service(Trigger, "skills/stop", lambda req, res: self.reply(res, "stop"))
        self.create_service(Trigger, "skills/stop_skill", lambda req, res: self.reply(res, "stop_skill"))
        self.create_service(Trigger, "skills/return_to_rest", self.return_to_rest)
        ActionServer(self, RunSkill, "skills/run_skill", self.execute)
        self.image = self.create_publisher(CompressedImage, "cams/head/image/compressed", qos_profile_sensor_data)
        self.create_timer(0.1, lambda: self.image.publish(CompressedImage(format="jpeg", data=b"\xff\xd8fake")))
        self.tf = TransformBroadcaster(self)
        self.xy = DOCK_XY                                         # None: no localization (no map pose published)
        self.create_timer(0.05, self.publish_pose)                # map pose, as AMCL + odometry give it

    def place(self, x: float, y: float) -> None:
        self.xy = (x, y)

    def publish_pose(self) -> None:
        if self.xy is None:
            return
        x, y = self.xy
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "map", "base_footprint"
        t.header.stamp = self.get_clock().now().to_msg()
        t.transform.translation.x, t.transform.translation.y, t.transform.rotation.w = x, y, 1.0
        self.tf.sendTransform(t)

    def reply(self, res, text: str):
        res.success, res.message = True, text
        return res

    def start(self, res, label: str):
        outcome = self.nav.get(label, "succeeded")
        if outcome.startswith("refused"):
            res.success, res.message = False, f"{label} {outcome}"
            return res
        threading.Timer(0.2, lambda: self.status.publish(String(data=f"{label}: {outcome}"))).start()
        return self.reply(res, f"started: {label}")

    def return_to_rest(self, _req, res):
        self.returned += 1
        return self.reply(res, "arms back at rest")

    def execute(self, goal_handle):
        self.goals.append(goal_handle.request.skill)
        goal_handle.succeed()
        detail = "not docked: 40 cm from the dock" if self.skill_outcome == "refused" else ""
        detail = detail if self.skill_detail is None else self.skill_detail
        return RunSkill.Result(outcome=self.skill_outcome, detail=detail, duration_s=3.0, episode=-1)


def cup_looks() -> Looks:
    """Return looks of the cup scene: these tests' fake camera shows cup scene items (live looks.yaml: tray scene)."""
    looks = Looks.load()
    looks.scene = "cup"
    return looks


class FakeVlm:
    """chat.completions.create() answering scene.py's questions from a scripted scene.

    Where is it, can you see one, tray or table, inside its container, the bucket in the tray.
    """

    def __init__(self):
        self.scene = {"items": {"spoon": "table"}, "bucket": "table"}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        image, question = kw["messages"][0]["content"]
        assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
        text = question["text"]

        if "Is the bucket standing inside the tray" in text:
            answer = {"tray": "inside", "table": "outside"}.get(self.scene["bucket"], "none")
        elif "held or table" in text:                                          # after lift_tray (tray_missed)
            answer = self.scene.get("tray", "held")
        elif "Can you see one" in text:                                        # is it there at all? (confirm_present)
            item = re.search(r"Look carefully for an? (.+?)(?: \(|\. )", text).group(1)
            answer = "yes" if item in self.scene["items"] else "no"
        elif "Answer tray or table" in text:                                   # tray or beside it? (confirm_tray)
            item = re.search(r"Look closely at the (.+?)(?: \(|\. )", text).group(1)
            answer = self.scene["items"].get(item, "table")
        elif "Answer yes or no" in text:                                       # is the item inside its container?
            answer = "yes" if self.scene.get("inside") else "no"
        else:
            item = re.search(r"Where is the (.+?)\?", text).group(1)
            answer = self.scene["items"].get(item, "none")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer.capitalize() + "."))])


@pytest.fixture(scope="module")
def robot():
    rclpy.init(domain_id=random.randint(100, 200))
    fake = FakeRobot()
    spinner = MultiThreadedExecutor()
    spinner.add_node(fake)
    threading.Thread(target=spinner.spin, daemon=True).start()
    vlm = FakeVlm()
    catalog = Catalog.from_files(CONFIG / "places.yaml", CONFIG / "skills.yaml")
    ex = RosExecutor(catalog, CONFIG / "places.yaml", vlm=vlm, vlm_model="fake", ask=lambda q: "the spoon",
                     looks=cup_looks())
    yield SimpleNamespace(fake=fake, vlm=vlm, ex=ex)
    ex.close()
    spinner.shutdown()
    fake.destroy_node()
    rclpy.shutdown()


def tf_subscriptions(ex) -> list[str]:
    return [sub.topic_name for sub in ex.node.subscriptions if sub.topic_name in ("/tf", "/tf_static")]


def test_describe_docked_and_dock_noop(robot) -> None:
    assert robot.ex.describe() == "docked at the workbench"               # first lookup waits for map pose
    assert robot.ex.call("dock", {}) == "succeeded: already docked at the workbench"
    assert tf_subscriptions(robot.ex) == []                               # TF only listened to during a lookup


def test_position_unknown_without_map_pose(robot) -> None:
    robot.fake.xy = None
    wait, robot.ex.tf_wait_s = robot.ex.tf_wait_s, 0.3
    try:
        time.sleep(0.2)                                                   # pose already in flight is delivered
        assert robot.ex.position() is None
        assert robot.ex.describe() == "position unknown (no map pose: is localization running?)"
        assert tf_subscriptions(robot.ex) == []
    finally:
        robot.ex.tf_wait_s = wait
        robot.fake.place(*DOCK_XY)
    assert robot.ex.describe() == "docked at the workbench"


def test_navigation_results(robot) -> None:
    assert robot.ex.call("undock", {}) == "succeeded: undocked"
    assert robot.ex.call("navigate_to", {"place": "bedroom"}) == "succeeded: at bedroom"
    robot.fake.nav["go_to living_room"] = "aborted (error 104)"
    assert robot.ex.call("navigate_to", {"place": "living_room"}) == \
        "aborted (error 104): go_to living_room didn't finish"
    robot.fake.nav["go_to bedroom"] = "refused: 0.10 m from the dock, undock first"
    assert robot.ex.call("navigate_to", {"place": "bedroom"}).startswith("refused: go_to bedroom refused")
    robot.fake.nav.pop("go_to bedroom")
    assert robot.ex.call("navigate_to", {"place": "garage"}).startswith("refused: unknown place 'garage'")
    assert robot.ex.call("navigate_to", {"place": "workbench_front"}) == (                # docking staging pose
        "refused: workbench_front is where docking starts, not a place to go to: call dock to go to the workbench")


def test_skill_checked_by_camera(robot) -> None:
    robot.vlm.scene = {"items": {"spoon": "table"}, "bucket": "table"}               # runner says succeeded ...
    result = robot.ex.call("put_away", {"item": "spoon"})
    assert result.startswith("failed: tidy_spoon ran 3 s and the arms are back at rest, but the camera still sees")
    robot.vlm.scene = {"items": {"spoon": "cup", "marker": "table"}, "bucket": "tray"}  # unknown item dropped
    result = robot.ex.call("put_away", {"item": "spoon"})
    assert result == ("succeeded: tidy_spoon in 3 s, arms back at rest. Camera after the run: on the table: none of "
                      "the known items; in the cup: spoon; the bucket is in the blue tray")
    robot.vlm.scene = {"items": {"spoon": "table"}, "bucket": "tray", "inside": True}  # look-alike on table,
    result = robot.ex.call("put_away", {"item": "spoon"})                        # but spoon is in the cup

    assert result.startswith("succeeded: tidy_spoon") and "in the cup: spoon" in result
    assert robot.fake.goals[-3:] == ["tidy_spoon", "tidy_spoon", "tidy_spoon"]
    robot.fake.skill_outcome = "refused"
    assert robot.ex.call("place_bucket", {}) == "refused: place_bucket: not docked: 40 cm from the dock"
    robot.fake.skill_outcome = "succeeded"
    assert robot.ex.call("put_away", {"item": "marker"}) == "refused: no skill for 'marker'"


def test_look_ask_and_errors(robot) -> None:
    robot.vlm.scene = {"items": {"fork": "table", "orange pen": "cup"}, "bucket": "unseen"}
    assert robot.ex.call("look", {}) == ("on the table: fork; in the cup: orange pen; the bucket isn't in view")
    assert robot.ex.call("ask_user", {"question": "Which item?"}) == "the spoon"
    assert robot.ex.call("fly", {}).startswith("error: no tool")
    assert robot.ex.call("put_away", {}).startswith("error: bad arguments")
    robot.fake.place(-0.96, 0.03)                                                  # living_room, off the dock
    assert robot.ex.describe() == "at living_room, not docked"                     # each lookup reads TF afresh
    assert robot.ex.call("look", {}) == "the workbench isn't in view: dock first"


def test_dry_run_simulates_navigation_and_checks_hands(robot) -> None:
    robot.fake.place(*DOCK_XY)
    did = []
    ex = DryRunExecutor(robot.ex.catalog, CONFIG / "places.yaml", hands=lambda tool, a, skill: did.pop(0),
                        vlm=robot.vlm, vlm_model="fake", looks=cup_looks())
    goals = len(robot.fake.goals)
    try:
        assert ex.call("navigate_to", {"place": "bedroom"}) == \
            "refused: go_to bedroom: 0.00 m from the dock, undock first"
        assert ex.call("undock", {}) == "succeeded: undocked, at workbench_front"
        assert ex.call("look", {}) == "the workbench isn't in view: dock first"
        assert ex.call("put_away", {"item": "spoon"}) == "refused: tidy_spoon: not docked (dock at the workbench first)"
        assert ex.call("navigate_to", {"place": "bedroom"}) == "succeeded: at bedroom"
        assert ex.describe() == "at bedroom, not docked"
        assert ex.call("dock", {}) == "succeeded: docked at the workbench"

        robot.vlm.scene = {"items": {"spoon": "table"}, "bucket": "table"}          # person left it: caught
        did[:] = [("succeeded", False)]
        assert ex.call("put_away", {"item": "spoon"}).startswith("failed: tidy_spoon ran 0 s")

        robot.vlm.scene = {"items": {"spoon": "cup"}, "bucket": "table"}            # person did it
        did[:] = [("succeeded", True)]
        assert ex.call("put_away", {"item": "spoon"}).startswith("succeeded: tidy_spoon in 0 s")

        robot.vlm.scene = {"items": {}, "bucket": "table"}                           # runner timed out
        did[:] = [("timeout", False)]
        assert ex.call("place_bucket", {}).startswith("timeout: place_bucket after 0 s, arms back at rest.")

        assert [(a.checked, a.verdict_ok) for a in ex.acts] == [(True, True), (True, True), (False, True)]
        assert all(a.jpeg.startswith(b"\xff\xd8") for a in ex.acts)                    # frame kept per verdict
        assert len(robot.fake.goals) == goals                                        # skill runner never called

        ex.reset(at="living_room", outcomes={"dock": ["aborted"]})
        assert ex.acts == [] and ex.call("dock", {}) == "aborted: docking didn't finish"
    finally:
        ex.close()


def test_motion_logs_runner_outcome_and_truth(robot) -> None:
    """--motion: real tools; after an arm skill operator labelling is logged next to camera verdict."""
    robot.fake.place(*DOCK_XY)
    told = []
    ex = MotionExecutor(robot.ex.catalog, CONFIG / "places.yaml", truth=lambda tool, a, skill, result: told.pop(0),
                        vlm=robot.vlm, vlm_model="fake")
    try:
        deadline = time.monotonic() + 5.0
        while ex.place() != "dock" and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ex.place() == "dock"

        robot.vlm.scene = {"items": {"spoon": "cup"}, "bucket": "table"}    # camera: done ...
        told[:] = [False]                                                   # ... person: it wasn't
        result = ex.call("put_away", {"item": "spoon"})
        assert result.startswith("succeeded: tidy_spoon")
        act = ex.acts[-1]
        assert (act.outcome, act.did, act.checked, act.verdict_ok) == ("succeeded", False, True, False)
        assert act.hands_s > 0 and not told

        robot.fake.skill_outcome = "refused"                                # runner refused: no truth prompt
        assert ex.call("place_bucket", {}).startswith("refused: place_bucket")
        assert ex.acts[-1].outcome == "refused" and not ex.acts[-1].did
        robot.fake.skill_outcome = "succeeded"

        assert ex.call("undock", {}) == "succeeded: undocked"
        assert ex.nav_s > 0
        ex.reset()
        assert ex.acts == [] and ex.nav_s == 0.0
    finally:
        robot.fake.skill_outcome = "succeeded"
        ex.close()


def test_tray_lift_holds_and_release_waits_for_the_person(robot) -> None:
    robot.fake.place(*DOCK_XY)
    ex, answers = robot.ex, []
    ask, returned = ex.ask, robot.fake.returned
    ex.ask = lambda q: answers.pop(0)
    try:
        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", "holding"
        assert ex.call("lift_tray", {}).startswith("succeeded: lift_tray in 3 s: the arms are holding the tray up.")
        assert robot.fake.goals[-1] == "lift_tray" and ex.holding
        goals = len(robot.fake.goals)
        assert ex.call("put_away", {"item": "spoon"}).startswith("refused: tidy_spoon: the arms are holding")
        assert ex.call("lift_tray", {}).startswith("refused: lift_tray: the arms are holding")
        assert len(robot.fake.goals) == goals                                  # runner not asked
        answers[:] = ["Not yet, wait."]
        assert ex.call("release_tray", {}).startswith("refused: the person didn't say they have the tray")
        assert robot.fake.returned == returned and ex.holding                  # no drop without a yes
        answers[:] = ["Got it."]
        assert ex.call("release_tray", {}) == "succeeded: the person has the tray, arms back at rest"
        assert robot.fake.returned == returned + 1 and not ex.holding
        assert ex.call("release_tray", {}).startswith("refused: the arms aren't holding the tray")

        # runner still holds from a lift this executor didn't see (agent restarted): its refusal says so
        robot.fake.skill_outcome = "refused"
        robot.fake.skill_detail = "arms holding after lift_tray: take the item, then skills/return_to_rest"
        assert ex.call("place_bucket", {}).startswith("refused: place_bucket: the arms are holding after lift_tray")
        assert ex.holding
        answers[:] = ["Yes."]
        assert ex.call("release_tray", {}).startswith("succeeded") and robot.fake.returned == returned + 2
    finally:
        ex.ask = ask
        ex.holding = False
        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", None


def test_missed_tray_is_seen_and_arms_lower_only_on_a_yes(robot) -> None:
    robot.fake.place(*DOCK_XY)
    ex, answers, asked = robot.ex, [], []
    ask, returned = ex.ask, robot.fake.returned
    ex.ask = lambda q: asked.append(q) or answers.pop(0)
    scene, robot.vlm.scene = robot.vlm.scene, {"items": {}, "bucket": "none", "tray": "table"}
    try:
        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", "holding"   # arms still, grippers empty
        answers[:] = ["No, wait."]
        result = ex.call("lift_tray", {})
        assert result.startswith("failed: lift_tray: the camera still sees the tray on the workbench, but the person")
        assert "missed the tray" in asked[0] and ex.holding and robot.fake.returned == returned
        answers[:] = ["Yes."]
        assert "the person didn't get it" in ex.call("release_tray", {}) and robot.fake.returned == returned + 1
        assert "missed the tray" in asked[1]
        answers[:] = ["Yes, they're empty."]
        result = ex.call("lift_tray", {})
        assert result.startswith("failed: lift_tray") and "Don't undock or drive to deliver it" in result
        assert not ex.holding and robot.fake.returned == returned + 2
    finally:
        ex.ask, ex.holding, ex.missed, robot.vlm.scene = ask, False, False, scene
        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", None


def test_dry_run_tray_release_moves_nothing(robot) -> None:
    robot.fake.place(*DOCK_XY)
    ex = DryRunExecutor(robot.ex.catalog, CONFIG / "places.yaml", hands=lambda tool, a, skill: ("succeeded", True),
                        vlm=robot.vlm, vlm_model="fake", ask=lambda q: "Got it.")
    goals, returned = len(robot.fake.goals), robot.fake.returned
    lower, ex.catalog.lower_skill = ex.catalog.lower_skill, "lower_tray"
    try:
        assert ex.call("lift_tray", {}).startswith("succeeded: lift_tray") and ex.holding
        assert ex.call("release_tray", {}) == \
            "succeeded: the person has the tray, arms back at rest (dry run: nothing moved)"
        assert ex.call("lift_tray", {}).startswith("succeeded: lift_tray") and ex.holding
        assert ex.call("lower_tray", {}).startswith("succeeded: lower_tray in 0 s: the tray is set down")
        assert not ex.holding
        assert len(robot.fake.goals) == goals and robot.fake.returned == returned   # runner never called
    finally:
        ex.catalog.lower_skill = lower
        ex.close()


def wait_docked(ex, docked: bool) -> None:
    """Wait for the fake map pose to put the robot on (or off) the dock."""
    deadline = time.monotonic() + 3.0
    while (ex.where() == "docked at the workbench") != docked and time.monotonic() < deadline:
        time.sleep(0.1)
    assert (ex.where() == "docked at the workbench") == docked


def test_tray_lower_only_while_holding_and_docked_and_keeps_holding_unless_done(robot) -> None:
    ex, answers = robot.ex, []
    ask, returned, scene = ex.ask, robot.fake.returned, robot.vlm.scene
    ex.ask = lambda q: answers.pop(0)
    lower, ex.catalog.lower_skill = ex.catalog.lower_skill, "lower_tray"    # profile may not have it yet
    robot.fake.place(*DOCK_XY)
    wait_docked(ex, True)
    try:
        goals = len(robot.fake.goals)
        assert ex.call("lower_tray", {}) == \
            "refused: lower_tray: arms aren't holding the tray, so there's nothing to put down"
        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", "holding"
        assert ex.call("lift_tray", {}).startswith("succeeded: lift_tray") and ex.holding
        assert "lower_tray sets it down on the workbench, only when they ask" in ex.describe()

        robot.fake.place(-0.96, 0.03)                                           # carried to living room
        wait_docked(ex, False)
        assert ex.call("lower_tray", {}) == "refused: lower_tray: not docked (dock at the workbench first)"
        assert len(robot.fake.goals) == goals + 1 and ex.holding                # runner not asked
        robot.fake.place(*DOCK_XY)
        wait_docked(ex, True)

        robot.fake.skill_outcome, robot.fake.skill_detail = "stalled", "arm stopped away from rest"
        result = ex.call("lower_tray", {})
        assert result.startswith("stalled: lower_tray after 3 s (arm stopped away from rest): the arms stopped where "
                                 "they are and still hold the tray.")
        assert robot.fake.goals[-1] == "lower_tray" and ex.holding
        assert ex.call("put_away", {"item": "spoon"}).startswith("refused: tidy_spoon: the arms are holding")
        answers[:] = ["Got it."]
        assert ex.call("release_tray", {}) == "succeeded: the person has the tray, arms back at rest"
        assert robot.fake.returned == returned + 1 and not ex.holding

        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", "holding"
        assert ex.call("lift_tray", {}).startswith("succeeded: lift_tray") and ex.holding
        robot.fake.skill_detail = ""
        assert ex.call("lower_tray", {}) == \
            "succeeded: lower_tray in 3 s: the tray is set down on the workbench, arms back at rest."
        assert not ex.holding and robot.fake.returned == returned + 1           # runner's skill let go, no rest call
        robot.vlm.scene = {"items": {"spoon": "table"}, "bucket": "table"}
        assert "on the table: spoon" in ex.call("look", {})
        robot.vlm.scene = {"items": {"spoon": "cup"}, "bucket": "table"}
        assert ex.call("put_away", {"item": "spoon"}).startswith("succeeded: tidy_spoon")   # arm skills work again
    finally:
        ex.ask, ex.holding, ex.catalog.lower_skill, robot.vlm.scene = ask, False, lower, scene
        robot.fake.skill_outcome, robot.fake.skill_detail = "succeeded", None
