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


def test_tilt_and_roll_read_the_hand():
    """a roll about the pointing axis reads as roll only, a tilt as tilt only, also with the controller pointing well down"""
    for start in (0, -40, -70):
        q0 = qa((1, 0, 0), start)
        t0, r0, _ = T.controller_tilt_roll(q0)
        t1, r1, _ = T.controller_tilt_roll(T.q_mul(np.array(q0), np.array(qa((0, 0, 1), 30))))
        assert abs(t1 - t0) < 0.5 and abs(r1 - r0 - 30) < 0.5, (start, t1 - t0, r1 - r0)
        t1, r1, _ = T.controller_tilt_roll(T.q_mul(np.array(q0), np.array(qa((1, 0, 0), 20))))
        assert abs(t1 - t0 - 20) < 0.5 and abs(r1 - r0) < 0.5, (start, t1 - t0, r1 - r0)


def test_turning_left_right_changes_neither():
    """12-20 bug: a rolled, tilted controller turned 90 deg to the side read as tilting down; now a turn changes nothing, and a turn
    plus a 30 deg tilt UP raises the gripper"""
    for roll in (-40, 0, 40):
        q0 = T.q_mul(np.array(qa((1, 0, 0), -27)), np.array(qa((0, 0, 1), roll)))
        for yaw in (-90, 45, 90):
            q1 = T.q_mul(np.array(qa((0, 1, 0), yaw)), q0)
            a0, b0, _ = T.controller_tilt_roll(q0); a1, b1, _ = T.controller_tilt_roll(q1)
            assert abs(a1 - a0) < 0.5 and abs(b1 - b0) < 0.5, (roll, yaw, a1 - a0, b1 - b0)
    a = T.ArmTeleop("right", 1.0); a.set_from([-30, 20, 0, 80, -90], 4)
    q0 = T.q_mul(np.array(qa((1, 0, 0), -27)), np.array(qa((0, 0, 1), -30)))
    a.update(ctrl([0.2, 1.0, -0.3], list(q0)), 0.0); p0 = a.pitch_of(a.u)
    for k in range(1, 121):
        f = min(1.0, k / 60)
        q = T.q_mul(np.array(qa((0, 1, 0), 80 * f)), T.q_mul(np.array(qa((1, 0, 0), -27 + 30 * f)), np.array(qa((0, 0, 1), -30))))
        a.update(ctrl([0.2, 1.0, -0.3], list(q)), k / 30)
    assert a.pitch_of(a.u) > p0 + 20, (p0, a.pitch_of(a.u))
    assert abs(a.u[4] - (-90)) < 3, a.u[4]


def test_roll_near_vertical():
    """pointing (nearly) straight down, a roll about the controller's own axis still turns the gripper (review: the band froze it)"""
    for start in (-80, -88):
        a = T.ArmTeleop("left", 1.0); a.set_from([0, -40, 40, 60, -90], 4); base = qa((1, 0, 0), start)
        for k in range(61):
            a.update(ctrl([0.2, 1.0, -0.3], list(T.q_mul(np.array(base), np.array(qa((0, 0, 1), 40 * k / 60))))), k / 30)
        for k in range(61, 121):
            a.update(ctrl([0.2, 1.0, -0.3], list(T.q_mul(np.array(base), np.array(qa((0, 0, 1), 40))))), k / 30)
        assert abs(a.u[4] - (-90 + T.ROLL_GAIN * 40)) < 2, (start, a.u[4])


def test_camera_settings_never_raise():
    """the camera-settings helper never raises: missing device, a file without the controls, bad XLE_MAINS_HZ values"""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib")); import xle_v4l2 as V
    assert V.prepare_camera("/nonexistent/video9", 60).startswith("not set")
    assert V.prepare_camera("/dev/null", 60) == "anti-flicker not set, frame rate unchanged"
    assert V.prepare_camera("/dev/null", 0) == "anti-flicker unchanged, frame rate unchanged" and V.prepare_camera(None) == "no camera"
    assert [V.mains_hz(x) for x in ("60", "60Hz", " 50 ", "", "0", "55", "sixty")] == [60, 60, 50, 0, 0, 0, 0]
    assert V.VIDIOC_S_CTRL == 0xC008561C and V.CID_POWER_LINE_FREQUENCY == 9963800 and V.CID_EXPOSURE_AUTO_PRIORITY == 0x9A0903


def test_roll_unwrap():
    """rolling past 180 deg must not flip the gripper the other way"""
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


def test_gripper_open_setting():
    """the trigger released opens the gripper to XLE_GRIP_OPEN (default 40: both jaws in the wrist view); bad values fall back"""
    old = os.environ.get("XLE_GRIP_OPEN")
    try:
        for v, want in (("", 40.0), (" 35 ", 35.0), ("abc", 40.0), ("nan", 40.0), ("inf", 40.0), ("500", 100.0), ("0", 10.0)):
            os.environ["XLE_GRIP_OPEN"] = v
            assert T.grip_open_pct() == want, (v, T.grip_open_pct())
        os.environ.pop("XLE_GRIP_OPEN")
        assert T.grip_open_pct() == 40.0
    finally:
        if old is not None:
            os.environ["XLE_GRIP_OPEN"] = old
    a = T.ArmTeleop("right", 1.0); a.set_from([0, 30, -90, 60, -90], 4)
    c = ctrl([0.2, 1.0, -0.3], qa((1, 0, 0), -40), grip=0.0)
    c["trigger"] = 1.0; a.update(c, 0.0)                              # first pull arms the trigger: closed
    assert a.grip_target == 0.0, a.grip_target
    c["trigger"] = 0.0; a.update(c, 0.1)                              # released: open to GRIP_OPEN
    assert a.grip_target == T.GRIP_OPEN, (a.grip_target, T.GRIP_OPEN)


def test_split_session():
    """episode splitting: the arms overlap in time, the right arm is held through two episodes, a tap after a release"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import split_session as SP
    rows = []
    for k in range(int(16 * 30)):
        t = k / 30
        def arm(engaged, closed, pan):
            return {"u": [pan, 30, -90, 60, -90], "grip": 0.0 if closed else 40.0, "engaged": engaged}
        r_pan = 0 if t < 3 else min(40, (t - 3) * 15) if t < 11 else 40 - min(40, (t - 12.5) * 30) if t > 12.5 else 40
        right = arm(1 <= t < 15, 3 <= t < 6 or 6.5 <= t < 6.8 or 11 <= t < 12 or 12.5 <= t < 14, r_pan)
        left = arm(4 <= t < 10, 5 <= t < 9, 0 if t < 5 else -min(40, (t - 5) * 15))
        rows.append({"t": 1000 + t, "arms": {"right": right, "left": left}})
    eps, gaps, warnings, thr = SP.split(rows)
    got = [(e["side"], round(e["start"] - 1000, 1), round(e["end"] - 1000, 1), [g["kind"] for g in e["grasps"]]) for e in eps]
    assert not warnings and not gaps, (warnings, gaps)
    assert got == [("right", 0.5, 7.8, ["carry", "tap"]), ("left", 3.5, 10.0, ["carry"]), ("right", 10.0, 15.0, ["regrasp", "carry"])], got
    rows = [{"t": 2000 + k / 30, "arms": {"right": {"u": [(0 if k / 30 < 1 else min(40, (k / 30 - 1) * 30)), 30, -90, 60, -90],
             "grip": 0.0 if 1 <= k / 30 < 3 or 3.5 <= k / 30 < 5.5 else 40.0, "engaged": True}}} for k in range(7 * 30)]
    eps = SP.split(rows)[0]                                  # held arm closes again 0.5 s after a release: split at that close
    got = [(round(e["start"] - 2000, 1), round(e["end"] - 2000, 1), [g["kind"] for g in e["grasps"]]) for e in eps]
    assert got == [(0.0, 3.5, ["carry"]), (3.5, 6.5, ["regrasp"])], got


def test_freeze_holds_until_grip_pressed_again():
    """after a high-load freeze the arm must not re-engage while the grip is still held; release + press re-engages"""
    a = T.ArmTeleop("right", 1.0); a.set_from([0, 30, -90, 60, -90], 4); q = qa((1, 0, 0), -40)
    a.update(ctrl([0.2, 1.0, -0.3], q), 0.0)
    assert a.engaged
    a.freeze([1.0, 31.0, -89.0, 60.0, -90.0])
    for k in range(1, 31):                                   # grip still held, hand still pushing: stays frozen
        a.update(ctrl([0.2 + 0.01 * k, 1.0, -0.3], q), k / 30)
        assert a.frozen and not a.engaged, k
    assert np.abs(np.array(a.u) - np.array([1.0, 31.0, -89.0, 60.0, -90.0])).max() < 1e-9
    a.update(ctrl([0.5, 1.0, -0.3], q, grip=0.0), 1.1)      # release
    assert a.frozen and not a.engaged
    a.update(ctrl([0.5, 1.0, -0.3], q), 1.2)                 # press again
    assert a.engaged and not a.frozen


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
