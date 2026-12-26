"""Pure-numpy forward / inverse kinematics on a URDF chain, with the interface of LeRobot's RobotKinematics.

Same calls and units as lerobot.model.kinematics.RobotKinematics (placo):
    forward_kinematics(joint_pos_deg) -> 4 x 4 pose of target_frame_name in URDF root frame;
    inverse_kinematics(current_joint_pos_deg, desired_pose, position_weight, orientation_weight) -> joint degrees,
    extra trailing values (gripper) passed through.
    For offline tests and as a stand-in where placo isn't installed; HIL-SERL env itself uses placo.
IK: damped least squares on a numeric Jacobian, position plus weighted orientation error, within joint limits.
"""
from collections.abc import Sequence
import xml.etree.ElementTree as ET

import numpy as np


def _rot(rpy: Sequence[float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _rotvec(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle)."""
    angle = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:   # 180 deg: axis from diagonal
        axis = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0))
        return axis * angle
    return angle / (2 * np.sin(angle)) * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


class NumpyKinematics:
    def __init__(self, urdf_path: str, target_frame_name: str = "gripper_frame_link",
                 joint_names: list[str] | None = None):
        root = ET.parse(urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}

        chain, link = [], target_frame_name
        while link in by_child:   # walk up to root
            chain.append(by_child[link])
            link = by_child[link].find("parent").get("link")

        self.chain = []
        for j in reversed(chain):
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()]) if o is not None else np.zeros(3)
            rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()] if o is not None else [0.0] * 3
            a = j.find("axis")
            axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else np.array([1.0, 0, 0])
            lim = j.find("limit")
            limits = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (-np.inf, np.inf)
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = _rot(rpy), xyz
            self.chain.append((j.get("name"), j.get("type"), t, axis, limits))

        movable = [c[0] for c in self.chain if c[1] in ("revolute", "continuous")]
        self.joint_names = list(joint_names) if joint_names is not None else movable
        self.target_frame_name = target_frame_name
        self.limits = {c[0]: c[4] for c in self.chain}

    def forward_kinematics(self, joint_pos_deg: np.ndarray) -> np.ndarray:
        q = dict(zip(self.joint_names, np.deg2rad(np.asarray(joint_pos_deg, dtype=float)[:len(self.joint_names)])))
        t = np.eye(4)
        for name, kind, origin, axis, _ in self.chain:
            t = t @ origin
            if kind in ("revolute", "continuous"):
                m = np.eye(4)
                m[:3, :3] = _axis_angle(axis, q.get(name, 0.0))
                t = t @ m
        return t

    def _error(self, q_deg: np.ndarray, desired: np.ndarray, w_pos: float, w_rot: float) -> np.ndarray:
        t = self.forward_kinematics(q_deg)
        e_pos = desired[:3, 3] - t[:3, 3]
        e_rot = _rotvec(desired[:3, :3] @ t[:3, :3].T)
        return np.concatenate([w_pos * e_pos, w_rot * e_rot])

    def inverse_kinematics(self, current_joint_pos: np.ndarray, desired_ee_pose: np.ndarray,
                           position_weight: float = 1.0, orientation_weight: float = 0.01,
                           max_iters: int = 200) -> np.ndarray:
        current = np.asarray(current_joint_pos, dtype=float)

        n = len(self.joint_names)
        active = [i for i, name in enumerate(self.joint_names) if name in self.limits]
        q = current[:n].copy()
        lo = np.array([np.rad2deg(self.limits.get(nm, (-np.inf, np.inf))[0]) for nm in self.joint_names])
        hi = np.array([np.rad2deg(self.limits.get(nm, (-np.inf, np.inf))[1]) for nm in self.joint_names])

        for _ in range(max_iters):
            e = self._error(q, desired_ee_pose, position_weight, orientation_weight)
            if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-5:
                break
            jac = np.zeros((6, n))
            for i in active:
                dq = q.copy()
                dq[i] += 1e-3
                jac[:, i] = (e - self._error(dq, desired_ee_pose, position_weight, orientation_weight)) / 1e-3
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), e)
            q = np.clip(q + step, lo, hi)

        out = current.copy()
        out[:n] = q
        return out
