#!/usr/bin/env python3
"""Joint angles (xle_armd degrees) that put the XLeRobot jaw tips at a point of the arm's base frame, with the 12-19 hand-eye files
(fitted joint offsets, measured jaw-tip offset). Read-only: prints a `move` command, moves nothing.

    xle_tip_ik.py ARM X,Y,Z [--pitch DEG] [--jaw-yaw DEG] [--seed pan,lift,elbow,wflex,wroll] [--check-from pan,lift,elbow,wflex,wroll] [--roll-range LO,HI]
X,Y,Z: cm in the arm's base frame (calibration/xle_handeye_ARM.json). --pitch: approach pitch, -90 = straight down (default -90, soft).
--jaw-yaw: direction (deg, base frame, atan2(y, x)) the jaws CLOSE along; the jaws close along the tool x axis (URDF: gripper joint
axis = tool y). Omit to leave the roll free. --check-from: also report the lowest joint/tip height (base z) along the straight joint
path from that pose.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from so101_kin import SO101Kinematics      # noqa: E402

from xle_paths import CAL, CAL_DIR      # noqa: E402
J5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class Arm:
    def __init__(self, arm):
        self.he = json.load(open(CAL / f"xle_handeye_{arm}.json"))
        self.cal = json.load(open(CAL_DIR / f"xle_{arm}_arm.json"))
        self.mid = {j: (self.cal[j]["range_min"] + self.cal[j]["range_max"]) / 2 for j in J5}
        self.off = self.he["joint_offsets_deg"]; self.tip_t = np.array(self.he["jaw_tip_in_tool_m"]); self.kin = SO101Kinematics()
        self.lo = [(self.cal[j]["range_min"] + 40 - 2048) * 360 / 4096 for j in J5]
        self.hi = [(self.cal[j]["range_max"] - 40 - 2048) * 360 / 4096 for j in J5]
        if self.cal["wrist_roll"]["range_max"] - self.cal["wrist_roll"]["range_min"] >= 4000:      # full-turn joint: xle_armd clamps +-114
            self.lo[4], self.hi[4] = -110, 110

    def fk(self, u):
        q = [((u[k] * 4096 / 360 + 2048) - self.mid[j]) * 360 / 4095 + self.off.get(j, 0) for k, j in enumerate(J5)]
        p, R, a, o = self.kin.fk_rad(np.radians(q))
        return p + R @ self.tip_t, R, a, o + [p]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("xyz")
    ap.add_argument("--pitch", type=float, default=-90); ap.add_argument("--jaw-yaw", type=float)
    ap.add_argument("--seed", default=None); ap.add_argument("--check-from", default=None)
    ap.add_argument("--roll-range", default=None, help="lo,hi xle_armd degrees for wrist roll (default the joint range, +-110 for a full-turn joint)")
    a = ap.parse_args()
    A = Arm(a.arm)
    if a.roll_range:
        A.lo[4], A.hi[4] = [float(v) for v in a.roll_range.split(",")]
    tgt = np.array([float(v) for v in a.xyz.split(",")]) / 100
    seed = [float(v) for v in a.seed.split(",")] if a.seed else ([-40, -10, 30, 70, -90] if a.arm == "right" else [40, -10, 30, 70, -90])
    jy = None if a.jaw_yaw is None else np.array([np.cos(np.radians(a.jaw_yaw)), np.sin(np.radians(a.jaw_yaw))])

    def res(u):
        tip, R, ap_, _ = A.fk(u)
        r = [(tip - tgt) * 1000, [(np.degrees(np.arcsin(np.clip(ap_[2], -1, 1))) - a.pitch) * 0.3]]
        if jy is not None:
            jx = R[:2, 0]; r.append([np.degrees(np.arcsin(np.clip(jx[0] * jy[1] - jx[1] * jy[0], -1, 1))) * 0.5])   # jaw axis // jy (either sign)
        return np.concatenate(r)
    best = None
    for dr in (0, 90, -90, 180):
        s0 = list(seed); s0[4] = float(np.clip(s0[4] + dr, A.lo[4], A.hi[4]))
        r = least_squares(res, s0, bounds=(A.lo, A.hi))
        if best is None or r.cost < best.cost:
            best = r
    u = best.x; tip, R, ap_, pts = A.fk(u)
    pitch = np.degrees(np.arcsin(np.clip(ap_[2], -1, 1))); jaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    print(f"{a.arm}: tip {np.round(tip * 100, 1).tolist()} cm (miss {np.linalg.norm(tip - tgt) * 1000:.1f} mm), pitch {pitch:.1f}, jaws close along "
          f"{jaw:.0f} deg; lowest joint z {min(p[2] for p in pts) * 100:.1f} cm")
    lim = [k for k in range(5) if min(u[k] - A.lo[k], A.hi[k] - u[k]) < 2]
    if lim:
        print("  at a joint limit:", [J5[k] for k in lim])
    print(f"  move {a.arm} pan={u[0]:.1f} lift={u[1]:.1f} elbow={u[2]:.1f} wflex={u[3]:.1f} wroll={u[4]:.1f}")
    if a.check_from:
        u0 = np.array([float(v) for v in a.check_from.split(",")])
        low = min(min(p[2] for p in [A.fk(u0 + (u - u0) * t)[0]] + A.fk(u0 + (u - u0) * t)[3]) for t in np.linspace(0, 1, 41))
        print(f"  straight joint path from the given pose: lowest point (joints or tip) {low * 100:.1f} cm base z")


if __name__ == "__main__":
    main()
