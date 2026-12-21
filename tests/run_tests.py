#!/usr/bin/env python3
"""Simulation tests (no servos, no cameras): python tests/run_tests.py [name ...]
They use the calibration copies in this repo and write session records to a temporary folder."""
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.environ["XLE_CAL_DIR"] = str(REPO / "calibration")
os.environ["XLE_LEROBOT_CAL_DIR"] = str(REPO / "calibration" / "lerobot")
os.environ["XLE_VR_SESSIONS"] = tempfile.mkdtemp(prefix="xle_vr_test_")
sys.path.insert(0, str(REPO))
import xle_vr_teleop as T  # noqa: E402


def qa(axis, deg):
    h = math.radians(deg) / 2
    v = np.array(axis, float) / np.linalg.norm(axis) * math.sin(h)
    return [v[0], v[1], v[2], math.cos(h)]


def ctrl(p, q, grip=1.0):
    return {"p": list(p), "q": list(q), "rq": list(q), "grip": grip, "trigger": 0, "buttons": [False] * 6}


def floor_of(a):
    far = min(1, max(0, a.u[1] / 35))
    return (T.TABLE_Z[a.side] + 1 - T.FLOOR_FAR * far) / 100


def test_startup_imports():
    """every module the live start imports inside functions (the board connection, the port check) must be present"""
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus  # noqa: F401
    from xle_head import other_users  # noqa: F401
    from xle_ports import port_for  # noqa: F401
    assert callable(port_for) and callable(other_users)


def test_twist_reads_own_axis():
    """a twist about the controller's own pointing axis reads in full also when it points down (the old world roll read 30 as 5)"""
    for start in (0, -80):
        q0 = qa((1, 0, 0), start)
        tw, pi = T.controller_twist_pitch(q0, T.q_mul(np.array(q0), np.array(qa((0, 0, 1), 30))))
        assert abs(tw - 30) < 0.5 and abs(pi) < 0.5, (start, tw, pi)
        tw, pi = T.controller_twist_pitch(q0, T.q_mul(np.array(q0), np.array(qa((1, 0, 0), 20))))
        assert abs(tw) < 0.5 and abs(pi - 20) < 0.5, (start, tw, pi)


def test_twist_unwrap():
    """twisting past 180 deg must not flip the gripper the other way"""
    a = T.ArmTeleop("right", 1.0); a.set_from([0, -40, 40, 60, 0], 4)
    base = qa((1, 0, 0), -70); rolls = []
    for k in range(120):
        q = list(T.q_mul(np.array(base), np.array(qa((0, 0, 1), 220 * k / 119))))
        a.update(ctrl([0.2, 1.0, -0.3], q), k / 30); rolls.append(a.u[4])
    d = np.diff(rolls)
    assert (d >= -0.01).all() and np.abs(d).max() <= T.ARM_STEP + 1e-6, (rolls[0], rolls[-1])
    assert abs(rolls[-1] - T.ROLL_RANGE[1]) < 0.5


def test_reach_edge_floor_and_return():
    """pushing past the reach: the arm moves to the nearest point (never freezes), the jaws stay above the floor, and it comes back"""
    P0 = np.array([0.2, 1.0, -0.3]); q = qa((1, 0, 0), -60)
    for side in ("right", "left"):
        for d in ((0, 0, -0.40), (0, -0.30, -0.40), (0, -0.40, 0)):
            a = T.ArmTeleop(side, 1.0); a.set_from([0, -40, 40, 60, -90], 4); a.start_u = np.array([0, -40, 40, 60, -90.0])
            d = np.array(d); path = [P0 + d * min(1, k / 60) for k in range(150)] + [P0 + d * max(0, 1 - k / 60) for k in range(150)]
            tips, low, states = [], 9.0, set()
            for k, p in enumerate(path):
                a.update(ctrl(p, q), k / 30)
                tip = a.kin.fk(list(a.u))[0]; tips.append(tip); low = min(low, (tip[2] - floor_of(a)) * 100); states.add(a.reach)
            assert low > -0.5, (side, d, low)
            assert np.linalg.norm(tips[-1] - tips[0]) < 0.005, (side, d, tips[0], tips[-1])
            assert states <= {"ok", "at reach limit"}, (side, d, states)


def test_grip_with_hand_still_moves_nothing():
    """gripping (even with the elbow past straight, or the gripper tilted up) and holding still must not move the arm"""
    for side, u in (("right", [0, 30, -104.9, 60, -90]), ("right", [0, 10, -90, 60, -90]), ("left", [0, 30, -99, 60, -90])):
        a = T.ArmTeleop(side, 1.0); a.set_from(u, 4); q = qa((1, 0, 0), -40)
        for k in range(60):
            a.update(ctrl([0.2, 1.0, -0.3], q), k / 30)
        assert np.abs(np.array(a.u) - np.array(u)).max() < 0.5, (side, u, a.u)


def test_head_home_mapping():
    """looking 10 deg down shows the table view (HEAD_HOME) even if the head started elsewhere; the picture is drawn where you look"""
    tele = T.Teleop(True, 1.0, False); tele.head_start = (2500, 3635); tele.head_goal = [2500.0, 3635.0]

    def go(yaw, pitch, secs=1.5, **kw):
        q = list(T.q_mul(np.array(qa((0, 1, 0), yaw)), np.array(qa((1, 0, 0), pitch))))
        t_end = time.time() + secs
        while time.time() < t_end:
            tele.set_pose({"head": {"q": q}, **kw}); time.sleep(1 / 60)
        return tele.head_dir_at(time.time())
    try:
        d = go(20, -60)
        assert tele.head_goal[1] >= 4059 and abs(d["pitch"] - (-10 - (4060 - T.HEAD_HOME[1]) / T.TPD)) < 0.5
        d = go(20, -10)
        assert abs(tele.head_goal[1] - T.HEAD_HOME[1]) < 1 and abs(tele.head_goal[0] - T.HEAD_HOME[0]) < 1 and abs(d["pitch"] + 10) < 0.5
        go(-15, -10, recenter=True)
        assert abs(tele.head_goal[0] - T.HEAD_HOME[0]) < 1
    finally:
        tele.shutdown()


def _fake_cams(down):
    t0 = time.time(); opens = []

    class FakeCap:
        def __init__(self, path, api):
            self.alive = not down(time.time() - t0); opens.append(round(time.time() - t0, 1))

        def set(self, *a):
            return True

        def isOpened(self):
            return self.alive

        def read(self):
            time.sleep(1 / 30)
            if down(time.time() - t0):
                self.alive = False
            return (self.alive, np.zeros((480, 640, 3), np.uint8)) if self.alive else (False, None)

        def release(self):
            pass
    return FakeCap, opens


def test_wrist_camera_reopens_and_backs_off():
    """a camera that drops comes back by itself; one that keeps failing is retried only every 30 s"""
    real_cap, real_find = T.cv2.VideoCapture, T.find_wrist_cams
    T.find_wrist_cams = lambda: {"left": "/fake/left", "right": "/fake/right"}
    try:
        T.cv2.VideoCapture, _ = _fake_cams(lambda e: 2.0 < e < 5.0)               # one 3 s outage
        w = T.WristCams(sides=("left",)); time.sleep(7.0)
        assert time.time() - w.stamp["left"] < 0.5; w.stop = True; time.sleep(0.3)
        T.cv2.VideoCapture, opens = _fake_cams(lambda e: e > 1.0 and e % 2.0 > 1.0)   # flapping: 1 s up, 1 s down
        w = T.WristCams(sides=("left",)); time.sleep(12.0); w.stop = True; time.sleep(0.3)
        assert len(opens) <= 4, opens
    finally:
        T.cv2.VideoCapture, T.find_wrist_cams = real_cap, real_find


def test_recorder_survives_a_bad_record():
    class V:
        latest = None
    v, w = V(), V()
    r = T.Recorder(v, w); r.frames_on = True              # (pictures are off below 20 GB free disk; force them on for the test)
    for k in range(20):
        v.latest = (k, time.time(), [b"jpegL", b"jpegR"]); w.latest = (k, [b"wl", None]); r.live = True
        r.put({"t": time.time(), "k": k}); time.sleep(1 / 30)
    r.put({"bad": np.float32(1)}); r.put({"after_bad": 1}); time.sleep(0.3); r.close()
    lines = open(r.dir / "ticks.jsonl").read().splitlines()
    assert len(lines) == 21 and lines[-1] == '{"after_bad": 1}', lines[-3:]
    assert any(p.name.startswith("head_") for p in (r.dir / "frames").iterdir())


def test_demo_recorder():
    """full-rate demo recording: every new head and wrist frame is appended with its timestamp; start/stop are idempotent"""
    class V:
        latest = None
    v, w = V(), V()
    d = T.DemoRecorder(v, w); out = Path(os.environ["XLE_VR_SESSIONS"]) / "demo_test"
    assert "recording" in d.start(out) and "already" in d.start(out)
    for k in range(30):
        v.latest = (k, 1000.0 + k / 30, [b"\xff\xd8L%d\xff\xd9" % k, b"\xff\xd8R\xff\xd9"])
        if k % 2:
            w.latest = (k, [b"\xff\xd8wl\xff\xd9", None])
        time.sleep(1 / 30)
    assert "stopped" in d.stop() and d.stop() == "not recording"
    assert d.counts["head_left"] == 30 and d.counts["head_right"] == 30 and d.counts["wrist_right"] == 0, d.counts
    assert 14 <= d.counts["wrist_left"] <= 16, d.counts
    rows = open(out / "head_left.csv").read().splitlines()
    assert rows[0] == "frame,t" and rows[1] == "0,1000.0000" and len(rows) == 31
    assert (out / "head_left.mjpeg").read_bytes().count(b"\xff\xd8") == 30


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith("test_")]
    failed = 0
    for n in names:
        t0 = time.time()
        try:
            globals()[n](); print(f"PASS {n} ({time.time() - t0:.1f} s)", flush=True)
        except Exception:
            failed += 1; print(f"FAIL {n}", flush=True); traceback.print_exc()
    print(f"{len(names) - failed}/{len(names)} passed"); sys.exit(1 if failed else 0)
