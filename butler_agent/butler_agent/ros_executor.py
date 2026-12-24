"""ROS executor: planner's tools on robot (or twin), same results as mock world.

    navigate_to, undock, dock   nav_skills Trigger services (/skills/go_to_<place>, /skills/undock, /skills/dock),
                                result from latched /skills/status ("<label>: succeeded | aborted (error N) | canceled")
    put_away, place_bucket      skill runner's /skills/run_skill (xlerobot_interfaces/RunSkill), then look:
                                a success the camera contradicts comes back as failed (scene.py)
    lift_tray                   RunSkill with the hold ending (no camera check: the tray is in front of it);
                                arms hold afterwards, also after a timeout away from rest (runner stops them there)
    release_tray                asks the person to take the tray (ask callable); only on their yes,
                                /skills/return_to_rest (Trigger: arms glide back, grippers open)
    lower_tray                  RunSkill lower_tray (from lift_tray's hold, no camera check): only while holding and
                                docked; success sets the tray down on the workbench (arms at rest), any other ending
                                keeps holding (runner stops arms where they are), so release_tray still hands it over
    look                        newest /cams/head/image/compressed frame (skill runner republishes its cameras;
                                usb_cams.py when runner doesn't hold them) -> VLM, one question per item
                                (scene.py, config/looks.yaml)
    ask_user                    ask callable (console now, speech later)
    describe                    map -> base_footprint: docked, at a place, or position;
                                led by HOLDING THE TRAY while arms hold it (scene.holding_status).
                                TF listened to only for each lookup (as skill runner's map_xy), not all of /tf

One rclpy node, spun in a background thread; tool calls block planner's thread until robot is done.
stop() cancels running skill and every navigation goal (Ctrl-C in planner CLI).
"""
import math
from pathlib import Path
import threading
import time

from butler_agent.catalog import Catalog, has_taken, MISSED_QUESTION, RELEASE_QUESTION
from butler_agent.scene import (after_failed_lift, checked_scene, HOLDING, holding_status, holds_after, Looks,
                                NOT_HOLDING, NOT_HOLDING_LOWER, Scene, skill_result, tray_missed, unseen, vlm_scene)
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from xlerobot_interfaces.action import RunSkill
import yaml

HEAD_TOPIC = "cams/head/image/compressed"


class RosExecutor:
    def __init__(self, catalog: Catalog, places_file: str | Path, vlm=None, vlm_model: str = "", ask=None,
                 nav_timeout_s: float = 240.0, skill_timeout_s: float = 300.0, assume_docked: bool = False,
                 looks: Looks | None = None, node_name: str = "butler_agent"):
        params = yaml.safe_load(Path(places_file).read_text())["nav_skills"]["ros__parameters"]
        self.catalog, self.vlm, self.vlm_model, self.ask = catalog, vlm, vlm_model, ask
        self.looks = looks or Looks.load()
        self.dock_id, self.dock_xy = params.get("dock_id", "workbench"), list(params.get("dock_xy", [0.0, 0.0]))
        self.place_xy = {n: params[f"place_{n}"][:2] for n in params.get("place_names", []) if f"place_{n}" in params}
        self.nav_timeout_s, self.skill_timeout_s = nav_timeout_s, skill_timeout_s
        # AMCL can be ~7 cm off dock pose (tag uncertainty within 2 cm). Same as skill runner's
        self.docked_tolerance, self.place_radius = 0.10, 0.4
        self.assume_docked = assume_docked             # bench sessions without localization (runner check_docked off)
        self.tf_wait_s = 1.5                           # map pose lookup: wait this long for TF, else no localization

        self.node = Node(node_name)
        cb = ReentrantCallbackGroup()
        self.cond = threading.Condition()
        self.status: list[str] = []                    # every /skills/status text since start, in order
        self.frame: tuple[float, bytes] | None = None  # (receive time, JPEG) of newest head image
        self.last_scene: Scene | None = None           # latest camera view (look, or check after a skill)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(String, "skills/status", self.on_status, latched, callback_group=cb)
        self.node.create_subscription(CompressedImage, HEAD_TOPIC, self.on_image, qos_profile_sensor_data,
                                      callback_group=cb)
        self.triggers = {name: self.node.create_client(Trigger, f"skills/{name}", callback_group=cb)
                         for name in ["dock", "undock", "stop", "stop_skill", "return_to_rest",
                                      *[f"go_to_{p}" for p in catalog.places]]}
        self.run_skill = ActionClient(self.node, RunSkill, "skills/run_skill", callback_group=cb)
        self.goal_handle = None
        self.last_run = None                           # last RunSkill result (None: refused before runner started)
        self.holding = False                           # arms holding after lift_tray, until release_tray or lower_tray
        self.missed = False                            # camera saw last lift miss the tray

        self.spinner = MultiThreadedExecutor()
        self.spinner.add_node(self.node)
        self.thread = threading.Thread(target=self.spinner.spin, daemon=True)
        self.thread.start()

    # Callbacks (spinner thread)
    def on_status(self, msg: String) -> None:
        with self.cond:
            self.status.append(msg.data)
            self.cond.notify_all()

    def on_image(self, msg: CompressedImage) -> None:
        with self.cond:
            self.frame = (time.monotonic(), bytes(msg.data))
            self.cond.notify_all()

    # Planner interface
    def call(self, name: str, args: dict) -> str:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            return f"error: no tool named {name}"
        try:
            return handler(**args)
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}"

    def describe(self) -> str:
        where = self.where()
        # Holding first: planner otherwise believes its own earlier replies (tray released or put down)
        return holding_status(where, bool(self.catalog.lower_skill)) if self.holding else where

    def where(self) -> str:
        xy = self.position()
        if xy is None:
            return "docked at the workbench" if self.assume_docked else \
                "position unknown (no map pose: is localization running?)"
        if math.dist(xy, self.dock_xy) <= self.docked_tolerance:
            return "docked at the workbench"
        near = min(self.place_xy, key=lambda p: math.dist(xy, self.place_xy[p]), default=None)
        if near is not None and math.dist(xy, self.place_xy[near]) <= self.place_radius:
            return f"at {near}, not docked"
        return f"in the room at x {xy[0]:.1f} m, y {xy[1]:.1f} m, not docked"

    def stop(self) -> None:
        """Cancel the running skill (arms back to rest) and every navigation goal."""
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        for name in ("stop_skill", "stop"):
            if self.triggers[name].service_is_ready():
                self.triggers[name].call_async(Trigger.Request())

    def close(self) -> None:
        self.spinner.shutdown()
        self.node.destroy_node()

    # Helpers
    def position(self) -> tuple[float, float] | None:
        """Robot's position in map (map -> base_footprint); None without localization. TF only for this lookup."""
        buf = Buffer()
        listener = TransformListener(buf, self.node)
        try:
            if not buf.can_transform("map", "base_footprint", rclpy.time.Time(),
                                     timeout=Duration(seconds=self.tf_wait_s)):
                return None
            t = buf.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except Exception:  # noqa: BLE001 - no localization yet
            return None
        finally:
            listener.unregister()
        return t.transform.translation.x, t.transform.translation.y

    @staticmethod
    def wait(future, timeout: float):
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        return future.result() if done.wait(timeout) else None

    def trigger(self, service: str, label: str, timeout: float) -> str:
        """Call a nav_skills Trigger, then wait on /skills/status for that label's result."""
        client = self.triggers[service]
        if not client.wait_for_service(timeout_sec=2.0):
            return f"refused: /skills/{service} isn't available (is nav_skills running?)"
        with self.cond:
            seen = len(self.status)
        res = self.wait(client.call_async(Trigger.Request()), 5.0)

        if res is None:
            return f"error: /skills/{service} didn't answer"
        if not res.success:
            return f"refused: {res.message}"
        prefix = f"{label}: "

        with self.cond:
            ok = self.cond.wait_for(lambda: any(s.startswith(prefix) for s in self.status[seen:]), timeout)
            text = next((s for s in self.status[seen:] if s.startswith(prefix)), "") if ok else ""
        if not text:
            self.triggers["stop"].call_async(Trigger.Request())
            return f"timeout: {label} didn't finish in {timeout:.0f} s, stopped"
        return text[len(prefix):]

    def noop(self, name: str, args: dict) -> bool:
        """Motion call that won't move robot (dock while docked): planner. Confirming runs it without asking."""
        return name == "dock" and self.where() == "docked at the workbench"

    def refusal(self, name: str, args: dict) -> str | None:
        """Refusal a motion call gets before it starts, else None: checks that need no person.

        planner.Confirming asks for it before the person's yes.
        """
        if name == "navigate_to":
            return self.catalog.place_refusal(args.get("place"))
        if name in ("put_away", "place_bucket", "lift_tray") and self.holding:
            item = self.catalog.items.get(args.get("item", ""))
            skill = {"put_away": item.skill if item else "put_away", "place_bucket": self.catalog.bucket_skill,
                     "lift_tray": self.catalog.tray_skill}[name]
            return HOLDING.format(skill=skill)
        if name == "put_away":
            item = args.get("item", "")
            if item not in self.catalog.items:
                return f"refused: no skill for '{item}'"
            return unseen(item, self.last_scene)
        if name == "place_bucket" and not self.catalog.bucket_skill:
            return "refused: no bucket skill"
        if name == "lift_tray" and not self.catalog.tray_skill:
            return "refused: no tray skill"
        if name == "lower_tray":
            skill = self.catalog.lower_skill
            if not skill:
                return "refused: no tray lowering skill"
            if not self.holding:
                return NOT_HOLDING_LOWER.format(skill=skill)
            if self.where() != "docked at the workbench":
                return f"refused: {skill}: not docked (dock at the workbench first)"
        return None

    # Navigation
    def _navigate_to(self, place: str) -> str:
        refused = self.refusal("navigate_to", {"place": place})
        if refused:
            return refused
        outcome = self.trigger(f"go_to_{place}", f"go_to {place}", self.nav_timeout_s)
        return f"succeeded: at {place}" if outcome == "succeeded" else self.nav_failure(outcome, f"go_to {place}")

    def _undock(self) -> str:
        outcome = self.trigger("undock", "undock", 60.0)
        return "succeeded: undocked" if outcome == "succeeded" else self.nav_failure(outcome, "undock")

    def _dock(self) -> str:
        if self.where() == "docked at the workbench":
            return "succeeded: already docked at the workbench"
        outcome = self.trigger("dock", f"dock at {self.dock_id}", self.nav_timeout_s)
        return "succeeded: docked at the workbench" if outcome == "succeeded" else self.nav_failure(outcome, "dock")

    @staticmethod
    def nav_failure(outcome: str, label: str) -> str:
        return outcome if outcome.startswith(("refused", "error", "timeout")) else f"{outcome}: {label} didn't finish"

    # Arm skills
    def _put_away(self, item: str) -> str:
        return (self.refusal("put_away", {"item": item})
                or self.skill("put_away", {"item": item}, self.catalog.items[item].skill))

    def _place_bucket(self) -> str:
        return self.refusal("place_bucket", {}) or self.skill("place_bucket", {}, self.catalog.bucket_skill)

    def _lift_tray(self) -> str:
        refused = self.refusal("lift_tray", {})
        if refused:
            return refused
        self.missed = False
        result = self.skill("lift_tray", {}, self.catalog.tray_skill)
        self.holding = self.holding or holds_after("lift_tray", result)
        if result.startswith("succeeded") and self.sees_missed_tray():
            return self._missed_tray()
        return result if self.holding else after_failed_lift(result)

    def sees_missed_tray(self) -> bool:
        """Camera check after a lift: a held tray fills the head view, a missed one is still flat on the table."""
        frame = self.fresh_frame(time.monotonic())
        return frame is not None and self.vlm is not None and tray_missed(self.vlm, self.vlm_model, frame, self.looks)

    def _missed_tray(self) -> str:
        """Arms are up without the tray: lower them only on person's yes (camera could be wrong and they'd drop it)."""
        self.missed = True
        problem = f"failed: {self.catalog.tray_skill}: the camera still sees the tray on the workbench"
        answer = self.ask(MISSED_QUESTION) if self.ask else None
        if not has_taken(answer):
            return (f"{problem}, but the person didn't say the grippers are empty (heard: {answer or '(no answer)'}): "
                    f"the arms stay up. Don't undock or drive. release_tray lowers them once the person says yes.")
        ok, message = self.return_to_rest()
        if not ok:
            return f"{problem}, and the arms didn't go back to rest: {message}. Don't undock or drive."
        self.holding = False
        return after_failed_lift(f"{problem}, arms back at rest")

    def _release_tray(self) -> str:
        if not self.holding:
            return NOT_HOLDING
        answer = self.ask(MISSED_QUESTION if self.missed else RELEASE_QUESTION) if self.ask else None
        if not has_taken(answer):
            heard = answer or "(no answer)"
            return f"refused: the person didn't say they have the tray (heard: {heard}): still holding it"
        ok, message = self.return_to_rest()
        if not ok:
            return f"failed: {message}"
        self.holding = False
        if self.missed:
            return f"succeeded: the arms are down, {message}. The lift had missed the tray: the person didn't get it"
        return f"succeeded: the person has the tray, {message}"

    def _lower_tray(self) -> str:
        """Set held tray down on the workbench (runner's from_hold skill); not a handover: release_tray is."""
        refused = self.refusal("lower_tray", {})
        if refused:
            return refused

        result = self.skill("lower_tray", {}, self.catalog.lower_skill)
        self.holding = holds_after("lower_tray", result)
        self.missed = self.missed and self.holding
        return result

    def return_to_rest(self) -> tuple[bool, str]:
        """Runner's return_to_rest: arms glide back from the hold, then its session resets (grippers open)."""
        client = self.triggers["return_to_rest"]
        if not client.wait_for_service(timeout_sec=2.0):
            return False, "skill runner isn't running (/skills/return_to_rest)"
        res = self.wait(client.call_async(Trigger.Request()), 90.0)
        if res is None:
            return False, "/skills/return_to_rest didn't answer in 90 s"
        return res.success, res.message

    def skill(self, tool: str, args: dict, skill: str) -> str:
        self.last_run = None
        if not self.run_skill.wait_for_server(timeout_sec=2.0):
            return f"refused: {skill}: skill runner isn't running (/skills/run_skill)"
        handle = self.wait(self.run_skill.send_goal_async(RunSkill.Goal(skill=skill, record=True)), 10.0)
        if handle is None or not handle.accepted:
            return f"refused: {skill}: goal not accepted"
        self.goal_handle = handle
        wrapped = self.wait(handle.get_result_async(), self.skill_timeout_s)
        self.goal_handle = None

        if wrapped is None:
            handle.cancel_goal_async()
            return f"timeout: {skill} gave no result in {self.skill_timeout_s:.0f} s, canceled"
        r = wrapped.result
        self.last_run = r
        if r.outcome == "refused" and "arms holding after" in (r.detail or ""):
            self.holding = True                        # runner holds from a lift this executor didn't see
            return HOLDING.format(skill=skill)

        scene = None
        if r.outcome != "refused" and tool not in ("lift_tray", "lower_tray"):
            scene = self.scene(fresh_after=time.monotonic(), check=(tool, args))
            scene = scene if isinstance(scene, Scene) else None
            self.last_scene = scene or self.last_scene
        return skill_result(tool, args, skill, r.outcome, r.duration_s, r.detail, self.catalog, scene)

    # Perception
    def _look(self) -> str:
        if self.where() != "docked at the workbench":
            return "the workbench isn't in view: dock first"
        scene = self.scene()
        if isinstance(scene, Scene):
            self.last_scene = scene
            return scene.text()
        return scene

    def fresh_frame(self, fresh_after: float | None = None, wait_s: float = 3.0) -> bytes | None:
        """Newest head JPEG received after fresh_after; None when there's none newer than 5 s."""
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None and (fresh_after is None or self.frame[0] > fresh_after),
                               wait_s)
            frame = self.frame
        return None if frame is None or time.monotonic() - frame[0] > 5.0 else frame[1]

    def scene(self, fresh_after: float | None = None, wait_s: float = 3.0, check=None) -> Scene | str:
        """Ask VLM what newest head frame shows; error text when there's no frame or no VLM.

        check: (tool, args) of the skill just run: its target gets a confirming question (checked_scene).
        """
        jpeg = self.fresh_frame(fresh_after, wait_s)
        if jpeg is None:
            return f"error: no head camera image on /{HEAD_TOPIC} (skill runner or usb_cams running?)"
        if self.vlm is None:
            return "error: no vision model configured"
        if check is not None:
            return checked_scene(self.vlm, self.vlm_model, jpeg, self.catalog, self.looks, *check)
        return vlm_scene(self.vlm, self.vlm_model, jpeg, self.catalog, self.looks)

    # Dialogue
    def _ask_user(self, question: str) -> str:
        answer = self.ask(question) if self.ask else None
        return answer or "(no answer)"
