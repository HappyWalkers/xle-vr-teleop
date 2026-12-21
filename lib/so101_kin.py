"""SO-101 kinematics in the ARM's own frame (numpy only, no placo / scipy), so the vision-language agent can plan in Cartesian space.

Frame ("base frame", the origin the user asked for): the URDF `base_link` of the SO-101 (`so101_new_calib.urdf` from TheRobotStudio/SO-ARM100):
    origin on the mounting plane of the arm base, +z up, +x forward (the direction the arm points when pan = 0), +y to the arm's left.
    The shoulder-pan axis is at (x, y) = (0.0388, 0) m and 0.0624 m above that origin (from the URDF).
Units: metres and radians inside, centimetres and degrees at the public API. Joint angles are LeRobot degrees (calibration midpoint = 0, the same
numbers `armctl state` prints); the new-calibration URDF zero is the same midpoint, so degrees map to radians directly (checked in test_so101_kin.py).

Tool point: `gripper_frame_link` (between the jaw tips). "Pitch" = elevation of the approach axis (wrist -> tool point): 0 = horizontal, -90 = straight down.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE / "so101_new_calib.urdf"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]  # the 5 joints that place the tool; the gripper only opens/closes

# Safe joint ranges in LeRobot degrees: the same soft limits armd.py enforces (calibration range ∩ ranges seen in teleop, padded).
SAFE_LIMITS_DEG = {
    "shoulder_pan": (-72.0, 47.0),
    "shoulder_lift": (-96.0, 77.0),
    "elbow_flex": (-74.0, 80.0),
    "wrist_flex": (-5.0, 100.0),
    "wrist_roll": (-45.0, 8.0),
}


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class SO101Kinematics:
    def __init__(self, urdf: str | Path = URDF, limits_deg: dict | None = None, table_z_m: float = 0.0, clearance_m: float = 0.004):
        root = ET.parse(str(urdf)).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.chain = []  # (name, R_origin, p_origin, movable)
        for name in ARM_JOINTS + ["gripper_frame_joint"]:
            j = joints[name]
            o = j.find("origin")
            xyz = np.array([float(v) for v in o.get("xyz").split()])
            rpy = [float(v) for v in o.get("rpy").split()]
            self.chain.append((name, _rpy(*rpy), xyz, name in ARM_JOINTS))
        self.limits = {**SAFE_LIMITS_DEG, **(limits_deg or {})}
        self.lo = np.array([math.radians(self.limits[n][0]) for n in ARM_JOINTS])
        self.hi = np.array([math.radians(self.limits[n][1]) for n in ARM_JOINTS])
        self.table_z = table_z_m          # table height in the base frame (0 if the base sits on the table)
        self.clearance = clearance_m      # the tool point and wrist must stay this far above the table

    # ------------------------------------------------------------ forward kinematics
    def _frames(self, q):
        """Positions of every joint frame origin and the final tool frame, base frame. q: 5 radians."""
        R, p = np.eye(3), np.zeros(3)
        origins, k = [], 0
        for name, Ro, po, movable in self.chain:
            p = p + R @ po
            R = R @ Ro
            if movable:
                R = R @ _rz(q[k])
                k += 1
            origins.append(p.copy())
        return R, p, origins

    def fk_rad(self, q):
        R, p, origins = self._frames(np.asarray(q, float))
        # approach axis: from the wrist_roll joint frame origin (origins[4]) to the tool point
        a = p - origins[4]
        a = a / np.linalg.norm(a)
        return p, R, a, origins

    def fk(self, q_deg) -> dict:
        """q_deg: dict joint -> degrees (or a sequence of the 5). Returns tool position in cm (base frame), pitch and the approach axis."""
        q = self._to_rad(q_deg)
        p, R, a, origins = self.fk_rad(q)
        return {"xyz_cm": (p * 100).round(2).tolist(), "pitch_deg": round(math.degrees(math.asin(max(-1, min(1, a[2])))), 1),
                "yaw_deg": round(math.degrees(math.atan2(a[1], a[0])), 1), "approach": a.round(3).tolist(), "R": R,
                "joint_xyz_cm": [(o * 100).round(1).tolist() for o in origins]}

    def _to_rad(self, q_deg):
        if isinstance(q_deg, dict):
            return np.array([math.radians(q_deg[n]) for n in ARM_JOINTS])
        return np.radians(np.asarray(q_deg, float)[:5])

    # ------------------------------------------------------------ inverse kinematics
    def _task(self, q, use_pitch):
        p, R, a, _ = self.fk_rad(q)
        return np.r_[p, math.asin(max(-1.0, min(1.0, a[2])))] if use_pitch else p

    def _jac(self, q, use_pitch, eps=1e-6):
        f0 = self._task(q, use_pitch)
        J = np.zeros((len(f0), 5))
        for i in range(5):
            dq = q.copy()
            dq[i] += eps
            J[:, i] = (self._task(dq, use_pitch) - f0) / eps
        return J

    def _clear(self, q):
        """Reject poses whose tool point, wrist or jaws would go through the table plane."""
        p, R, a, origins = self.fk_rad(q)
        zmin = self.table_z + self.clearance
        return p[2] >= zmin and origins[3][2] >= zmin and origins[4][2] >= zmin + 0.02

    def _newton(self, target, pitch, q0, iters=60):
        """Bounded least squares (scipy trf) on position (metres) + pitch (radians, weighted down), with a tiny pull towards the start so the nearest of
        several solutions wins. The roll joint does not affect position or pitch and stays where it is."""
        from scipy.optimize import least_squares

        use_pitch = pitch is not None
        goal = np.r_[target, pitch] if use_pitch else np.asarray(target, float)
        q0 = np.clip(q0, self.lo, self.hi)
        free = [0, 1, 2, 3]

        def full(x):
            q = q0.copy()
            q[free] = x
            return q

        def resid(x):
            q = full(x)
            t = self._task(q, use_pitch)
            e = goal - t
            if use_pitch:
                e = e.copy()
                e[3] = (((e[3] + math.pi) % (2 * math.pi)) - math.pi) * 0.3  # position wins over pitch
            return np.r_[e, 1e-3 * (x - q0[free])]

        r = least_squares(resid, q0[free], bounds=(self.lo[free], self.hi[free]), method="trf", xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=iters)
        return full(r.x)

    def solve(self, xyz_cm, pitch_deg: float | None = None, yaw_deg: float | None = None, q_seed_deg=None) -> dict:
        """Joint angles (LeRobot degrees) that put the tool point at xyz_cm (base frame) with the approach axis at pitch_deg (None = any pitch, the
        solver then prefers the pose closest to the seed). yaw_deg (optional): set wrist_roll so the jaw opening axis points along this horizontal
        direction (degrees from +x, towards +y) when the gripper points down; ignored when it cannot be met inside the roll limits.
        Returns dict(ok, q_deg, pos_err_mm, pitch_err_deg, reason)."""
        target = np.asarray(xyz_cm, float) / 100.0
        pitch = None if pitch_deg is None else math.radians(pitch_deg)
        seed = self._to_rad(q_seed_deg) if q_seed_deg is not None else np.radians([0, 0, 0, 40, -10])
        seeds = [seed]
        for lift, elbow, wf in [(20, -10, 40), (-20, 40, 30), (40, -40, 60), (0, 20, 20), (60, -20, 80), (-40, 50, 50)]:
            s = seed.copy()
            s[1:4] = np.radians([lift, elbow, wf])
            seeds.append(s)
        s = seed.copy(); s[0] = -math.atan2(target[1], target[0] - 0.0388) if target[0] != 0.0388 or target[1] != 0 else 0.0  # aim the pan at the target (positive pan turns towards -y)
        seeds.insert(1, s)
        best, reasons = None, set()
        for s0 in seeds:
            q = self._newton(target, pitch, s0)
            p, R, a, _ = self.fk_rad(q)
            perr = np.linalg.norm(p - target)
            pit_err = 0.0 if pitch is None else abs(math.degrees(math.asin(max(-1, min(1, a[2]))) - pitch))
            if perr > 0.002 or pit_err > 1.0:
                reasons.add("unreachable within the joint limits" if perr > 0.002 else "pitch not reachable here")
                continue
            if not self._clear(q):
                reasons.add("pose would put the tool or wrist into the table")
                continue
            cost = float(np.sum(np.abs(q - seed)))
            if best is None or cost < best[0]:
                best = (cost, q, perr, pit_err)
        if best is None:
            return {"ok": False, "reason": "; ".join(sorted(reasons)) or "no solution", "q_deg": None}
        _, q, perr, pit_err = best
        if yaw_deg is not None:
            q = q.copy()
            q[4] = self._roll_for_yaw(q, math.radians(yaw_deg))
        return {"ok": True, "q_deg": {n: round(math.degrees(v), 1) for n, v in zip(ARM_JOINTS, q)}, "pos_err_mm": round(perr * 1000, 2),
                "pitch_err_deg": round(pit_err, 2), "reason": ""}

    def _roll_for_yaw(self, q, yaw, probes=121):
        """Pick wrist_roll (inside its limits) so the gripper's jaw-opening axis (its local y) points along the horizontal direction `yaw`."""
        best, bestv = q[4], 1e9
        for r in np.linspace(self.lo[4], self.hi[4], probes):
            qq = q.copy(); qq[4] = r
            R = self.fk_rad(qq)[1]
            jaw = R[:, 1]
            ang = math.atan2(jaw[1], jaw[0])
            d = abs(((ang - yaw + math.pi / 2) % math.pi) - math.pi / 2)  # the axis has no direction: modulo 180 degrees
            if d < bestv:
                best, bestv = r, d
        return best
