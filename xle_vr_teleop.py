#!/usr/bin/env python3
"""Meta Quest 3 teleop for XLeRobot. The Quest browser opens a WebXR page served here.

View: the two head cameras are a stereo view (left eye -> left camera, right eye -> right camera, each straightened and cropped to its own
clean rectangle), drawn "world-pinned" at the direction the robot head looked when the frame was taken (no swimming when you turn). Both
wrist cameras are screens fixed in front of you (left thumbstick: move them up/down and resize; Y / B: hide or show each).

Head: the headset's turn and nod drive the head pan/tilt servos. At VR entry (and on a right-thumbstick press) the direction you face
becomes the robot's forward, and looking 10 deg below straight ahead shows the table view (HEAD_HOME, the head-calibration pose).

Arms (each controller drives its arm while its GRIP is held, a clutch): the hand's motion moves the robot's wrist point (vr-teleop-kit's
decoupling: pan/lift/elbow place the wrist, wrist flex/roll turn the gripper about it); the controller's own tilt sets the gripper pitch
and its twist turns the gripper (x1.5). TRIGGER closes the gripper (it follows after the first pull). A / X held = that arm goes home
(slides back toward the body, then folds). The controller buzzes while the arm lags the hand (e.g. at the reach limit). Background
colour: grey idle, green moving, orange at the reach limit / held, red an arm frozen by load.

    python xle_vr_teleop.py [--dry] [--head-only] [--no-wrist] [--wrist-off left|right] [--no-record] [--port 8443] [--scale 1.0]
then, with the Quest on USB:  adb reverse tcp:8443 tcp:8443  and open http://localhost:8443 in the Quest browser, press "Enter VR".
--dry: no servos are opened. --head-only: only the head is driven. Refuses to start if another process holds a board's port.

Safety (on top of the servos' own limits):
- startup as xle_armd.py: position mode, Goal_Position := present before torque (also the head);
- every joint target is clamped to its calibrated range (wrist roll -160..110 deg) and rate-limited (arm joints move together at up to
  50 deg/s, head 120 deg/s, gripper 120 %/s, homing 15 deg/s); the wrist point stays within 34 cm of the arm base; past the reach the arm
  goes to the nearest reachable point; the IK keeps the elbow on its normal bending side and refuses a jump to another IK branch;
- the jaw tips never go below the table floor (1 cm above it near the robot, down to 2 cm below far out, where the arm model reads low),
  checked on every solve and on what is actually sent;
- a body joint with |load| > 650 for 3 ticks (0.1 s) freezes that arm (goals := present) until its grip is pressed again;
- no pose for 0.5 s (headset off, page closed, cable out) = everything holds;
- Ctrl-C / SIGTERM: each arm slides back and folds home, torque off only once home; the head returns to HEAD_HOME and keeps torque.

Recording: while someone is in VR, every control tick (headset/controller input, arm state, loads, measured joints "pos") goes to
<sessions>/<stamp>/ticks.jsonl and 5 fps head/wrist pictures to frames/ (see lib/xle_paths.py; --no-record turns it off).
"""
import argparse
import asyncio
import collections
import json
import math
import os
import queue
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web, WSMsgType
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import xle_stereo_collect as C          # noqa: E402
from xle_tip_ik import Arm as KinArm    # noqa: E402

from xle_paths import CAL, CAL_DIR, REC_ROOT  # noqa: E402  (calibration and recording folders, see lib/xle_paths.py)
from xle_v4l2 import prepare_camera       # noqa: E402  (anti-flicker setting XLE_MAINS_HZ, fixed frame rate)
BOARDS = {"left": "5B79018185", "right": "5B79018044"}        # the left board also carries the head (IDs 7 tilt, 8 pan)
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TPD = 4096 / 360.0
HZ = 30
ARM_STEP = 50 / HZ          # deg per tick (50 deg/s per joint; at 25 the folded start pose took ~6 s to reach the mats, 05/577)
TIP_STEP = 0.01             # m per tick: the jaw-tip target moves at most 30 cm/s
MAX_REACH = 0.40            # m: horizontal distance of the jaw-tip target from the arm's base frame origin (homing retract only)
ANCHOR_REACH = 0.34         # m: horizontal distance of the wrist point (wrist-flex axis) from the base origin; the jaw tips reach
                            # ~10 cm further (about 44 cm); the real shoulder stalls far out (05/561)
ROLL_GAIN = 1.5             # gripper twist per controller twist (XLVR/XLeVR amplify the wrist 3-4x; a human wrist twists less)
ROLL_RANGE = (-160.0, 110.0)  # teleop wrist-roll window, xle_armd deg. A full-turn servo (raw 0..4095 = -180..180); the old +-110 was
                            # armd's "plenty" margin (xle_armd.py:102) and left only 20 deg below the parked -90 (05/583). The load
                            # watch still freezes the arm if a cable pulls.
TIP_LEAD = 0.04             # m: the target never leads the arm's own tip by more than this
FLOOR_FAR = 3.0             # cm: far out (shoulder lift >= +35 deg) the arm model reads 2.4-3 cm low (05/561), so the jaw-tip floor
                            # drops from table + 1 cm (lift <= 0) to table - 2 cm (lift >= 35); the load watch still stops a press
IK_MAX_ERR = 0.01           # m: an IK answer further than this from the target is not used (hold instead)
JUMP_DEG = 45               # deg: an IK answer more than this from the previous accepted answer (another branch) is not used
                            # (normal fast moves change it by up to ~26 deg per tick near the folded and stretched poses)
PITCH_STEP = 60 / HZ        # deg per tick: the gripper-pitch command follows the hand's pitch at most this fast
PITCH_LEAD = 10.0           # deg: the pitch command never leads the arm's own (rate-limited) pitch by more than this
HOME_STEP = 15 / HZ         # deg per tick for A/X returns and the shutdown homing
REST = [0.0, -93.0, 85.0, 44.0]   # folded rest (pan, lift, elbow, wflex), right arm at rest in the 12-20 harness log; an arm that
                            # started folded uses its own start pose instead
RETRACT_R, RETRACT_Z = 0.22, 6.0  # going home first slides the jaw tip back to 22 cm out and >= 6 cm above the table (unloads the
                            # shoulder: lifting a stretched arm tripped the load stop, 05/578), then folds in joint space
SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow", "wrist_flex": "wflex", "wrist_roll": "wroll"}
HEAD_NEUTRAL = -10.0        # deg: the headset pitch at which the head is at its start tilt (the table view); fixed, so entering VR
                            # while looking down no longer ties the table view to that downward look (05/588: refs -26, -59, -74)
HEAD_HOME = (2222, 3966)    # raw pan, tilt: the table view (the head pose of the head-arm calibration, 05/547-555). The VR neutral
                            # maps here and shutdown returns here - not to the pose read at start, which is wrong whenever a
                            # failed shutdown left the head elsewhere (12-20 16:13: the start tilt was ~29 deg too high, 05/600)
HEAD_STEP = 120 / HZ        # deg per tick for the head goal
CAM_LAT = 0.08              # s: a camera frame shows the scene about this long before it reaches us (UVC MJPEG 1080p30, estimate)
GRIP_STEP = 120 / HZ        # % per tick
LOAD_STOP = 650
LOAD_HITS = 3               # consecutive ticks (0.1 s) above LOAD_STOP freeze the arm
TABLE_Z = {"right": -7.9, "left": -8.6}                        # cm, arm frames (head stereo, 05/561)
POSE_TIMEOUT = 0.5


def q_rot(q, v):
    """rotate vector v by quaternion q = (x, y, z, w)"""
    x, y, z, w = q; u = np.array([x, y, z]); v = np.asarray(v, float)
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


def q_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def controller_tilt_roll(q):
    """Where the controller points, read against the vertical: tilt = height angle of its pointing axis (-z; + = up) and roll = its
    turn about that axis from the upright position (+ = counter-clockwise seen from behind), degrees, plus whether it points within
    about 14 deg of straight up or down (the roll is undefined there). Turning the hand left or right changes neither.
    (The earlier swing-twist split in the controller's own frame read a turn to the side as tilt and twist: on 12-20 a 50-100 deg
    turn to the left while tilting up 20-40 deg read as 20-70 deg DOWN, so the gripper bent straight down and the reach shrank.)"""
    f = q_rot(q, (0, 0, -1)); r = q_rot(q, (1, 0, 0)); u = q_rot(q, (0, 1, 0))
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, f[1]))))
    roll = math.degrees(math.atan2(r[1], u[1]))          # exact for any tilt short of vertical: r.y = sin(roll)cos(tilt), u.y = cos(roll)cos(tilt)
    return tilt, roll, abs(f[1]) > 0.97


def own_axis_turn(q0, q1):
    """the turn (degrees, + = counter-clockwise seen from behind) about the controller's own pointing axis between two nearby
    orientations: the roll increment used within ~14 deg of straight up/down, where the roll against the vertical is undefined"""
    d = q_mul(np.array([-q0[0], -q0[1], -q0[2], q0[3]]), np.asarray(q1, float))    # q0^-1 q1, in the controller's own frame
    return math.degrees(2 * math.atan2(d[2], d[3])) if d[3] >= 0 else math.degrees(2 * math.atan2(-d[2], -d[3]))


def yaw_pitch_roll(q):
    """WebXR frame (x right, y up, -z forward): yaw (+ = turned left), pitch (+ = up), roll (+ = rolled left/ccw), degrees"""
    f = q_rot(q, (0, 0, -1)); r = q_rot(q, (1, 0, 0))
    yaw = math.degrees(math.atan2(-f[0], -f[2])); pitch = math.degrees(math.asin(max(-1, min(1, f[1]))))
    roll = math.degrees(math.asin(max(-1, min(1, r[1]))))
    return yaw, pitch, roll


def grip_open_pct():
    """XLE_GRIP_OPEN: % the gripper opens to with the trigger released (default 40, clamped to 10-100; a bad value falls back to 40).
    Up to about 40 % both jaws stay in the wrist camera's view; at 50 % and more the moving jaw leaves it (12-20 test, both arms).
    The block in the 12-20 data was grasped from 30 %."""
    v = os.environ.get("XLE_GRIP_OPEN", "")
    try:
        f = float(v) if v.strip() else 40.0
        if not math.isfinite(f):
            raise ValueError
        return min(100.0, max(10.0, f))
    except ValueError:
        print(f"XLE_GRIP_OPEN={v!r} is not a number; using 40", flush=True)
        return 40.0


GRIP_OPEN = grip_open_pct()


class Bus:
    """one control board: the arm's 6 servos (+ the head's 2 on the left board), raw ticks"""

    def __init__(self, side, with_head):
        from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
        from xle_ports import port_for
        self.side = side
        self.cal = json.loads((CAL_DIR / f"xle_{side}_arm.json").read_text())
        motors = {n: Motor(self.cal[n]["id"], "sts3215", MotorNormMode.RANGE_M100_100) for n in NAMES}
        if with_head:
            motors["head_tilt"] = Motor(7, "sts3215", MotorNormMode.RANGE_M100_100)
            motors["head_pan"] = Motor(8, "sts3215", MotorNormMode.RANGE_M100_100)
        self.names = list(motors)
        from xle_head import other_users
        port = port_for(BOARDS[side])
        if other_users(port):
            raise SystemExit(f"{side}: another process holds {port} (pids {other_users(port)}); stop it first")
        self.bus = SerialMotorsBus(port=port, motors=motors)
        self.bus.connect(handshake=True)
        self.lo = {n: self.cal[n]["range_min"] + 25 for n in NAMES}; self.hi = {n: self.cal[n]["range_max"] - 25 for n in NAMES}
        if self.cal["wrist_roll"]["range_max"] - self.cal["wrist_roll"]["range_min"] >= 4000:
            self.lo["wrist_roll"], self.hi["wrist_roll"] = int(2048 + (ROLL_RANGE[0] - 2) * TPD), int(2048 + (ROLL_RANGE[1] + 2) * TPD)
        if with_head:
            for n in ("head_tilt", "head_pan"):
                mn = self.bus.read("Min_Position_Limit", n, normalize=False, num_retry=2); mx = self.bus.read("Max_Position_Limit", n, normalize=False, num_retry=2)
                self.lo[n], self.hi[n] = mn + 25, mx - 25
        self.torque_on_arm = False

    def rd(self, reg, names=None):
        return {n: self.bus.read(reg, n, normalize=False, num_retry=2) for n in (names or self.names)}

    def prepare(self):
        """xle_armd's checks, then Goal := present for every servo of the board (no torque change)"""
        if any(v != 0 for v in self.rd("Operating_Mode").values()):
            raise SystemExit(f"{self.side}: a servo is not in position mode")
        ho, mn, mx = self.rd("Homing_Offset", NAMES), self.rd("Min_Position_Limit", NAMES), self.rd("Max_Position_Limit", NAMES)
        bad = [n for n in NAMES if (ho[n], mn[n], mx[n]) != (self.cal[n]["homing_offset"], self.cal[n]["range_min"], self.cal[n]["range_max"])]
        if bad:
            raise SystemExit(f"{self.side}: servo calibration differs from the JSON for {bad}; refusing")
        if self.bus.read("Max_Torque_Limit", "gripper", normalize=False, num_retry=2) > 500:
            raise SystemExit(f"{self.side}: gripper Max_Torque_Limit above 500; refusing")
        p = self.rd("Present_Position")
        for n in self.names:
            self.bus.write("Goal_Position", n, p[n], normalize=False, num_retry=2)
            self.bus.write("Acceleration", n, 30, normalize=False, num_retry=2)
            self.bus.write("Goal_Velocity", n, 600 if n in NAMES else 1000, normalize=False, num_retry=2)   # ~50 deg/s arms, head fast
        g = self.rd("Goal_Position")
        if any(abs(g[n] - p[n]) > 2 for n in self.names):
            raise SystemExit(f"{self.side}: goals did not read back as the present positions")
        self.start = dict(p); self.goal = dict(p)

    def enable_arm(self):
        p = self.rd("Present_Position", NAMES)
        self.goal.update(p); self.bus.sync_write("Goal_Position", {n: p[n] for n in NAMES}, normalize=False)
        self.torque_on_arm = True
        for n in NAMES:
            self.bus.write("Torque_Enable", n, 1, normalize=False, num_retry=3)

    def write_goals(self, goals):
        g = {n: int(round(min(max(v, self.lo[n]), self.hi[n]))) for n, v in goals.items()}
        self.bus.sync_write("Goal_Position", g, normalize=False); self.goal.update(g)

    def disable_arm(self):
        for n in NAMES:
            self.bus.write("Torque_Enable", n, 0, normalize=False, num_retry=3)
        self.torque_on_arm = False


class Video:
    """head stereo pair -> straightened (rectified) left/right JPEGs, cropped to the rectangle that is valid in both eyes (no curved
    black fisheye borders). The rotation to upright, the rectification, the crop and the scaling are folded into one remap per eye,
    done straight from the raw camera frame at the output size. Each output frame carries the time its camera frames arrived."""

    def __init__(self, fps=30, out_h=1280, quality=80, fov_scale=1.4, start=True):
        st = json.load(open(CAL / "xle_head_stereo.json"))
        K1, D1 = np.array(st["left"]["K"]), np.array(st["left"]["D"]).reshape(4, 1); K2, D2 = np.array(st["right"]["K"]), np.array(st["right"]["D"]).reshape(4, 1)
        size = tuple(st["image_size_wh"])                     # upright (1080, 1920)
        # fov_scale 1.4: each eye keeps a clean 50 x 98 deg rectangle (1.0 gives 42 x 82; a crop common to both eyes only 32 wide)
        R1, R2, P1, P2, _ = cv2.fisheye.stereoRectify(K1, D1, K2, D2, size, np.array(st["stereo"]["R"]), np.array(st["stereo"]["T_mm"]).reshape(3, 1) / 1000,
                                                      flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=size, balance=0.0, fov_scale=fov_scale)
        eyes = ((K1, D1, R1, P1), (K2, D2, R2, P2))
        f, cx, cy = P1[0, 0], P1[0, 2], P1[1, 2]               # shared by both rectified eyes (zero-disparity rectification)
        raw_w, raw_h = size[1], size[0]                        # raw landscape frames are 1920 x 1080
        self.crop, self.tan, self.wh, self.maps = [], [], [], []
        for (K, D, R, P), (_, _, rot) in zip(eyes, C.EYES):
            # each eye: its valid area at full size, then the largest rectangle inside it (shrink the edge with the most holes)
            mx, my = cv2.fisheye.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_32FC1)
            valid = (mx >= 1) & (mx <= size[0] - 2) & (my >= 1) & (my <= size[1] - 2)
            ys, xs = np.nonzero(valid); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            while not valid[y0:y1 + 1, x0:x1 + 1].all():
                bad = [(~valid[y0, x0:x1 + 1]).mean(), (~valid[y1, x0:x1 + 1]).mean(), (~valid[y0:y1 + 1, x0]).mean(), (~valid[y0:y1 + 1, x1]).mean()]
                k = int(np.argmax(bad))
                if k == 0: y0 += 2
                elif k == 1: y1 -= 2
                elif k == 2: x0 += 2
                else: x1 -= 2
            self.crop.append((int(x0), int(y0), int(x1), int(y1)))
            # angular extent of this eye's crop (tangents, y up): the page draws this eye's quad with exactly this field of view
            self.tan.append({"l": float((x0 - cx) / f), "r": float((x1 + 1 - cx) / f), "t": float((cy - y0) / f), "b": float((cy - y1 - 1) / f)})
            sc = min(1.0, out_h / (y1 + 1 - y0)); wh = (int(round((x1 + 1 - x0) * sc)) // 2 * 2, int(round((y1 + 1 - y0) * sc)) // 2 * 2)
            Po = P.copy(); Po[0, 0] *= sc; Po[1, 1] *= sc; Po[0, 2] = (P[0, 2] - x0) * sc; Po[1, 2] = (P[1, 2] - y0) * sc
            mx, my = cv2.fisheye.initUndistortRectifyMap(K, D, R, Po, wh, cv2.CV_32FC1)        # coords in the upright image
            if rot == cv2.ROTATE_90_CLOCKWISE:                 # upright (x, y) = raw (col y, row raw_h-1-x)
                rx, ry = my, (raw_h - 1) - mx
            else:                                              # counter-clockwise: upright (x, y) = raw (col raw_w-1-y, row x)
                rx, ry = (raw_w - 1) - my, mx
            self.maps.append(cv2.convertMaps(rx.astype(np.float32), ry.astype(np.float32), cv2.CV_16SC2)); self.wh.append(wh)
        self.fps, self.quality = fps, quality
        self.latest = None         # (seq, t, [jpg_left, jpg_right]), replaced as one tuple so a reader never mixes frames
        self.seq = 0; self.stop = False; self.fps_seen = 0.0
        if start:
            self.cams = [C.Cam(p) for _, p, _ in C.EYES]
            for c in self.cams:
                c.start()
            threading.Thread(target=self.loop, daemon=True).start()

    def eye_jpg(self, k, raw):
        """raw landscape frame of eye k -> upright, rectified, cropped, scaled JPEG"""
        img = cv2.remap(raw, self.maps[k][0], self.maps[k][1], cv2.INTER_LINEAR)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()

    def loop(self):
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(2); last_t = [0.0, 0.0]; n = 0; t_count = time.time()
        while not self.stop:
            t0 = time.time()
            fr = [(c.frame, c.t) for c in self.cams]
            if all(f is not None for f, _ in fr) and any(t != lt for (_, t), lt in zip(fr, last_t)):
                last_t = [t for _, t in fr]
                out = list(pool.map(lambda k: self.eye_jpg(k, fr[k][0]), (0, 1)))          # cv2 releases the GIL: both eyes at once
                self.seq += 1; self.latest = (self.seq, min(last_t), out); n += 1
                if time.time() - t_count > 30:
                    self.fps_seen = n / (time.time() - t_count); n = 0; t_count = time.time()
                    print(f"video {self.fps_seen:.1f} fps, {len(out[0]) // 1024}+{len(out[1]) // 1024} KB per frame", flush=True)
            time.sleep(max(0.002, 1.0 / self.fps - (time.time() - t0)))

    def close(self):
        self.stop = True
        for c in getattr(self, "cams", []):
            c.stop = True
        for c in getattr(self, "cams", []):
            c.join(3)


WRIST_CAMS = {"left": "/dev/v4l/by-path/pci-0000:68:00.4-usb-0:1.1:1.0-video-index0",     # as xle_armd.py ARMS (the default when
              "right": "/dev/v4l/by-path/pci-0000:68:00.4-usb-0:1.2:1.0-video-index0"}     # the boards' hub is not found)


def find_wrist_cams():
    """The wrist cameras sit on ports 1 (left) and 2 (right) of the hub that also holds the arm boards. Find that hub from the left
    board's serial number wherever it is plugged in (12-20 15:56 the user moved it from 68:00.4 port 1 to 66:00.3 port 2)."""
    import glob, os, re
    for tty in glob.glob("/sys/class/tty/ttyACM*"):
        usbdev = os.path.dirname(os.path.realpath(tty + "/device"))          # .../usb1/1-2/1-2.4
        try:
            serial = open(usbdev + "/serial").read().strip()
        except OSError:
            continue
        m = re.search(r"/(0000:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])/usb\d+/", usbdev)
        hub = os.path.basename(os.path.dirname(usbdev))                       # "1-2"
        if serial == BOARDS["left"] and m and "-" in hub:
            port = hub.split("-", 1)[1]
            return {s: f"/dev/v4l/by-path/pci-{m.group(1)}-usb-0:{port}.{k}:1.0-video-index0" for s, k in (("left", 1), ("right", 2))}
    return {"left": None, "right": None}            # boards' hub not found (unplugged / mid-replug): open nothing, keep looking
                                                    # (WRIST_CAMS is only the old layout, it may be other cameras now)


class WristCams:
    """both wrist cameras (640x480 MJPG, as xle_armd) -> JPEGs at up to `fps`; a camera that does not open is left out (None)"""

    def __init__(self, fps=30, quality=75, sides=("left", "right")):
        self.fps, self.quality = fps, quality
        self.frames = {s: None for s in WRIST_CAMS}; self.stamp = {s: 0.0 for s in WRIST_CAMS}
        self.ok = {}; self.latest = None; self.seq = 0; self.stop = False; self.threads = []
        paths = find_wrist_cams(); print(f"wrist cameras: {paths}", flush=True)
        for s, path in paths.items():
            if s not in sides:
                self.ok[s] = False; print(f"wrist camera {s} off (--wrist-off)", flush=True)
                continue
            cap = self.open(path)
            self.ok[s] = True                                        # the panel is shown; a missing camera is retried (grab)
            if cap is None:
                print(f"wrist camera {s} did not open ({path}); retrying every second", flush=True)
            t = threading.Thread(target=self.grab, args=(s, path, cap), daemon=True); t.start(); self.threads.append(t)
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def open(path):
        if path is None:
            return None
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); cap.set(3, 640); cap.set(4, 480); cap.set(cv2.CAP_PROP_FPS, 30)
        if cap.isOpened():
            threading.Thread(target=prepare_camera, args=(path,), daemon=True).start()   # anti-flicker + fixed frame rate (a replug
            return cap                    # resets them, so on every (re)open; in a thread: a flaky camera's control calls can wait)
        cap.release()
        return None

    def grab(self, s, path, cap):
        """read one camera; after a USB drop (no frame for 1.5 s) release and reopen it by its by-path name, at most once a second, so
        it comes back by itself when the USB link does (12-20: a flaky left wrist cable dropped it ~1/s and the old code never reopened)"""
        last_ok = time.time(); reopen_t = 0.0; reopens = 0; said_t = 0.0; opened_t = time.time(); fails = 0
        while not self.stop:
            if cap is None or time.time() - last_ok > 1.5:
                if cap is not None:                                  # it just dropped: a short life counts as a failure
                    fails = fails + 1 if time.time() - opened_t < 10 else 0
                wait = 1.0 if fails < 3 else 30.0                    # a link that keeps failing: retry every 30 s only (it shares
                if time.time() - reopen_t < wait:                    # the hub with the arm boards, review 05/591)
                    time.sleep(0.1)
                    continue
                reopen_t = time.time()
                if cap is not None:
                    cap.release()
                path = find_wrist_cams()[s]                          # the hub may have moved to another port
                cap = self.open(path); reopens += 1
                if cap is not None:                                  # (a failed open while the device is absent is an outage,
                    last_ok = opened_t = time.time()                 # not flapping: only short lives count) grace for 1st frame
                if time.time() - said_t > 10:                        # at most one line per 10 s
                    said_t = time.time()
                    print(f"wrist camera {s}: {'reopened' if cap is not None else 'not there'} ({reopens} tries so far)", flush=True)
                continue
            ok, f = cap.read()
            if ok:
                self.frames[s], self.stamp[s] = f, time.time(); last_ok = time.time()
            else:
                time.sleep(0.02)                                     # a dropped camera must not spin this thread
        if cap is not None:
            cap.release()

    def loop(self):
        last = dict(self.stamp)
        while not self.stop:
            t0 = time.time()
            now = time.time()
            stale = {s: self.frames[s] is not None and now - self.stamp[s] > 1.0 for s in self.stamp}
            if any(self.stamp[s] != last[s] for s in self.stamp) or (any(stale.values()) and now - getattr(self, "_stale_t", 0) > 1.0):
                last = dict(self.stamp); self._stale_t = now
                out = []
                for s in ("left", "right"):                          # no new frames for 1 s: send it dimmed, with a warning
                    f = self.frames[s]                               # (a local copy: the grab thread keeps writing frames[s])
                    if f is not None and stale[s]:
                        f = (f * 0.35).astype(np.uint8)
                        cv2.putText(f, "WRIST CAMERA LOST", (90, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
                    out.append(None if f is None else cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes())
                self.seq += 1; self.latest = (self.seq, out)
            time.sleep(max(0.002, 1.0 / self.fps - (time.time() - t0)))

    def close(self):
        self.stop = True
        for t in self.threads:
            t.join(3)


REC_CAP = 2 * 1024 ** 3      # bytes per server run


class Recorder:
    """A session record for replay and review: each control tick's headset / controller input and arm commands (ticks.jsonl), and
    5 fps JPEGs of the left head eye and both wrist cameras (frames/, the capture time in the name). Only while a headset pose is
    live; stops writing at REC_CAP. Writing happens on its own thread so the control loop never waits for the disk."""

    def __init__(self, video, wrist):
        self.dir = REC_ROOT / time.strftime("%Y%m%d_%H%M%S"); (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.video, self.wrist = video, wrist; self.q = queue.Queue(maxsize=3000); self.bytes = 0; self.live = False; self.stop = False
        self.f = open(self.dir / "ticks.jsonl", "a")
        free = shutil.disk_usage(self.dir).free
        self.frames_on = free > 20 * 1024 ** 3                  # pictures only with > 20 GB free (ticks are small)
        if not self.frames_on:
            print(f"recorder: only {free / 1024 ** 3:.0f} GB free, no pictures", flush=True)
        self.thread = threading.Thread(target=self.loop, daemon=True); self.thread.start()
        print(f"recording sessions to {self.dir}", flush=True)

    def put(self, rec):                                       # control thread: never blocks
        try:
            self.q.put_nowait(rec)
        except queue.Full:
            pass

    def save(self, name, data):
        if self.bytes < REC_CAP:
            try:
                (self.dir / "frames" / name).write_bytes(data); self.bytes += len(data)
            except OSError as e:                              # disk full etc.: stop the pictures, keep the control loop and ticks
                self.frames_on = False; print(f"recorder: frames off ({e})", flush=True)

    def loop(self):
        last_v = last_w = -1; next_f = 0.0
        while not self.stop:
            try:
                while True:
                    line = json.dumps(self.q.get_nowait()) + "\n"
                    if self.bytes < REC_CAP:
                        self.f.write(line); self.bytes += len(line)
            except queue.Empty:
                pass
            except Exception as e:                            # a bad record must not stop the recorder (printed at most every 10 s)
                if time.time() - getattr(self, "_err_t", 0) > 10:
                    self._err_t = time.time(); print(f"recorder: {type(e).__name__}: {e}", flush=True)
            try:
                self.f.flush()
            except OSError:
                pass
            now = time.time()
            if self.live and now >= next_f and self.frames_on:
                next_f = now + 0.2
                v = self.video.latest
                if v is not None and v[0] != last_v:
                    last_v = v[0]; self.save(f"head_{v[1]:.3f}.jpg", v[2][0])
                w = self.wrist.latest if self.wrist else None
                if w is not None and w[0] != last_w:
                    last_w = w[0]
                    for tag, j in zip("lr", w[1]):
                        if j is not None:
                            self.save(f"wrist{tag}_{now:.3f}.jpg", j)
            time.sleep(0.05)

    def close(self):
        self.stop = True; self.thread.join(timeout=3); self.f.close()


class DemoRecorder:
    """Full-rate recording of the robot's cameras for a demo video, switched on and off over HTTP (POST /record/start?dir=...,
    POST /record/stop; see tools/record_demo.sh). Every new frame the server already has is appended, as received (no re-encoding),
    to one MJPEG file per stream - head_left, head_right (the straightened per-eye views shown in VR) and wrist_left, wrist_right -
    with a CSV of the wall-clock time per frame (capture time for the head, arrival time for the wrists) for syncing. Stops by itself
    when the disk has under 10 GB free."""
    STREAMS = ("head_left", "head_right", "wrist_left", "wrist_right")

    def __init__(self, video, wrist):
        self.video, self.wrist = video, wrist; self.thread = None; self.stop_flag = False; self.dir = None; self.counts = {}

    def start(self, out_dir):
        if self.thread is not None and self.thread.is_alive():
            return f"already recording to {self.dir}" if not self.stop_flag else "still stopping the last recording, try again"
        try:                                                  # open here, so a failure is reported instead of "recording"
            d = Path(out_dir).expanduser(); d.mkdir(parents=True, exist_ok=True)
            files = {s: open(d / f"{s}.mjpeg", "wb") for s in self.STREAMS}    # "w": a reused folder starts fresh (frame
            stamps = {s: open(d / f"{s}.csv", "w") for s in self.STREAMS}      # indices stay in sync with the CSV)
        except OSError as e:
            return f"cannot record to {out_dir}: {e}"
        self.dir = d; self.stop_flag = False; self.counts = {s: 0 for s in self.STREAMS}
        self.thread = threading.Thread(target=self.loop, args=(files, stamps), daemon=True); self.thread.start()
        print(f"demo recording -> {self.dir}", flush=True)
        return f"recording to {self.dir}"

    def stop(self):
        if self.thread is None or (not self.thread.is_alive() and self.stop_flag):
            return "not recording"
        self.stop_flag = True; self.thread.join(timeout=5)
        if self.thread.is_alive():                            # a stalled write: keep the reference, so no second writer starts
            return "stopping (a write is stalled); try again"
        print(f"demo recording stopped: {self.counts}", flush=True)
        return f"stopped; frames {self.counts}"

    def loop(self, files, stamps):
        for f in stamps.values():
            f.write("frame,t\n")
        last_v = last_w = -1; check_t = 0.0
        try:
            while not self.stop_flag:
                v = self.video.latest
                if v is not None and v[0] != last_v:                  # (seq, capture time, [left jpeg, right jpeg])
                    last_v = v[0]
                    for s, j in zip(("head_left", "head_right"), v[2]):
                        files[s].write(j); stamps[s].write(f"{self.counts[s]},{v[1]:.4f}\n"); self.counts[s] += 1
                w = self.wrist.latest if self.wrist else None
                if w is not None and w[0] != last_w:                  # (seq, [left jpeg or None, right jpeg or None])
                    last_w = w[0]; now = time.time()
                    for s, j in zip(("wrist_left", "wrist_right"), w[1]):
                        if j is not None:
                            files[s].write(j); stamps[s].write(f"{self.counts[s]},{now:.4f}\n"); self.counts[s] += 1
                if time.time() - check_t > 5:
                    check_t = time.time()
                    if shutil.disk_usage(self.dir).free < 10 * 1024 ** 3:
                        print("demo recording: under 10 GB free, stopping", flush=True); break
                time.sleep(0.005)
        except Exception as e:
            print(f"demo recording error: {type(e).__name__}: {e}", flush=True)
        finally:
            for f in list(files.values()) + list(stamps.values()):
                f.close()


class ArmTeleop:
    def __init__(self, side, scale):
        self.side, self.scale = side, scale
        self.kin = KinArm(side)
        self.engaged = False; self.frozen = False; self.wait_release = False; self.grip_armed = False; self.hot = {n: 0 for n in NAMES[:5]}
        self.homing = None; self.reach = "ok"; self.tip_cmd = None; self.pitch_cmd = None; self.x4 = None
        self.lag_cm = 0.0                           # lag: how far (cm) the commanded jaw tip is behind the hand's goal
        self.floor_hit = False; self.roll_prev = 0.0; self.roll_acc = 0.0; self.roll_q = None; self.dbg_t = 0.0
        sh = lambda e: np.linalg.norm(self.kin.fk([0, 0, e, 0, -90])[3][3] - self.kin.fk([0, 0, e, 0, -90])[3][1])
        straight = max(np.arange(self.kin.lo[2], self.kin.hi[2], 0.5), key=sh)   # elbow angle of the straight arm (right -80, left -72.5)
        self.elbow_lo = float(straight) + 6.0      # teleop IK stays on the normal bending side: past straight the reach-edge solve
                                                   # slid into the backward branch, pinned the elbow at its stop and never came back
        self.u = None            # target joints, xle_armd degrees (pan, lift, elbow, wflex, wroll)
        self.grip = None         # target gripper %

    def set_from(self, u5, grip):
        self.u = np.array(u5, float); self.grip = grip

    def rest_target(self):
        s = self.start_u
        if s[1] < -80 and s[2] > 70:                                       # started folded: that is its rest
            return s.copy()
        return np.array(REST + [self.u[4]])

    def home_step(self):
        """one tick of going home: first slide the jaw tip back toward the body (RETRACT_R out, RETRACT_Z above the table) through
        the IK at 9 cm/s, which unloads the shoulder, then fold to the rest pose in joint space. Returns True once home."""
        if self.homing is None or self.homing.get("stage") == "done":
            tip, _, ax, _ = self.kin.fk(list(self.u))
            r, zmin = math.hypot(tip[0], tip[1]), (TABLE_Z[self.side] + RETRACT_Z) / 100
            self.tip_cmd = tip.copy(); self.pitch_cmd = math.degrees(math.asin(max(-1, min(1, ax[2])))); self.x4 = self.u[:4].copy()
            if np.max(np.abs(self.u - self.rest_target())) < 5.0:              # already (nearly) at rest: just settle there
                self.homing = {"stage": "fold", "target": self.rest_target()}
            elif r > RETRACT_R + 0.01 or tip[2] < zmin:
                goal = tip.copy()
                if r > RETRACT_R:
                    goal[:2] *= RETRACT_R / r
                goal[2] = max(goal[2], zmin)
                self.homing = {"stage": "retract", "goal": goal, "pitch": self.pitch_cmd, "still": 0}
            else:
                self.homing = {"stage": "fold", "target": self.rest_target()}
        h = self.homing
        if h["stage"] == "retract":
            before = self.u.copy()
            self.follow(h["goal"], h["pitch"], self.u[4], tip_step=0.003, joint_step=HOME_STEP)
            h["still"] = h["still"] + 1 if np.max(np.abs(self.u - before)) < 0.01 else 0
            if np.linalg.norm(self.kin.fk(list(self.u))[0] - h["goal"]) < 0.005 or h["still"] > HZ:   # there, or the IK held 1 s
                self.homing = {"stage": "fold", "target": self.rest_target()}
            return False
        tgt = h["target"]; step = np.array([HOME_STEP] * 4 + [3 * HOME_STEP])   # the wrist roll carries no weight: 45 deg/s
        self.u = self.u + np.clip(tgt - self.u, -step, step)
        if np.max(np.abs(tgt - self.u)) < 0.2:
            self.homing = {"stage": "done"}
            return True
        return False

    def freeze(self, u_now):
        """high load: hold where the joints are, and stay stopped until the grip is released and pressed again (12-20 fix:
        before, a grip still held re-engaged on the very next tick, so the arm kept pushing and the record showed no freeze)"""
        self.u = np.array(u_now, float); self.frozen = True; self.engaged = False; self.homing = None; self.wait_release = True
        self.hot = {n: 0 for n in NAMES[:5]}
        print(f"{self.side}: FROZEN by high load", flush=True)

    def homing_active(self):
        return bool(self.homing) and self.homing.get("stage") != "done"

    def point(self, u, mode):
        """the controlled point of joint vector u: 'tip' = the jaw tips, 'anchor' = the wrist-flex axis point (vr-teleop-kit's
        decoupling: pan/lift/elbow place the wrist, wrist flex/roll turn the gripper about it)"""
        t, R, a, pts = self.kin.fk(list(u))
        return t if mode == "tip" else pts[3]

    def pitch_of(self, u):
        a = self.kin.fk(list(u))[2]
        return math.degrees(math.asin(max(-1, min(1, a[2]))))

    def solve(self, target, pitch, roll, mode="tip"):
        lo, hi = np.array(self.kin.lo[:4]), np.array(self.kin.hi[:4])
        if mode == "anchor":                     # vr-teleop-kit's decoupling: pan/lift/elbow place the wrist point (wflex does not move
            lo[2] = max(lo[2], getattr(self, "grip_elbow_lo", self.elbow_lo))
            x0 = np.clip(self.x4, lo + 1e-6, hi - 1e-6)                     # it), then wflex alone sets the pitch. The position never
            r1 = least_squares(lambda x3: (self.kin.fk(list(x3) + [x0[3], roll])[3][3] - target) * 1000, x0[:3],   # gives way to the
                               bounds=(lo[:3], hi[:3]), max_nfev=40)          # pitch; an unreachable point gives the nearest one
            r2 = least_squares(lambda w: [self.pitch_of(list(r1.x) + [w[0], roll]) - pitch], x0[3:4],
                               bounds=(lo[3:4], hi[3:4]), max_nfev=20)        # wflex clamped at its limits: the pitch stops short
            x4 = np.concatenate([r1.x, r2.x])
            return x4, float(np.linalg.norm(self.point(list(x4) + [roll], mode) - target))

        def res(x):
            t, R, a, pts = self.kin.fk(list(x) + [roll])
            pnt = t if mode == "tip" else pts[3]
            return np.concatenate([(pnt - target) * 1000, [(math.degrees(math.asin(max(-1, min(1, a[2])))) - pitch) * 0.4]])
        r = least_squares(res, np.clip(self.x4, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=40)   # warm start: last answer
        return r.x, float(np.linalg.norm(self.point(list(r.x) + [roll], mode) - target))

    def update(self, c, now):
        """c: controller dict from the page (p, q, grip, trigger, buttons) or None (not tracked: let go of the arm)"""
        if self.u is None:
            return
        if c is None:
            self.engaged = False; self.homing = None
            return
        if len(c["buttons"]) > 4 and c["buttons"][4]:                      # A / X held: raise in place, then back to the start pose
            self.engaged = False
            if self.frozen:
                return
            if not (self.homing and self.homing.get("stage") == "done"):
                self.home_step()
            return
        self.homing = None
        g = c["grip"] > 0.5
        if not g:
            self.wait_release = False                                       # a frozen arm re-engages only on a NEW grip press
        if g and not self.engaged and not self.wait_release:
            anchor = self.point(self.u, "anchor")
            src = "rq" if c.get("rq") is not None else "q"                              # the orientation source is fixed for the whole grip
            self.last_rot = np.array(c[src], float)
            tilt0, self.roll_prev, _ = controller_tilt_roll(self.last_rot)
            self.ref = dict(p=self.hand_point(c), src=src, anchor=anchor, pitch=self.pitch_of(self.u), roll=self.u[4], tilt=tilt0)
            self.roll_acc = 0.0; self.roll_q = self.last_rot.copy(); self.dbg_t = 0.0
            self.grip_elbow_lo = min(self.elbow_lo, float(self.u[2]))       # an arm already past it keeps its side (no jump, no
                                                                             # reconfiguring by itself); the bound tightens as it bends
            self.tip_cmd = anchor.copy(); self.pitch_cmd = self.ref["pitch"]; self.x4 = self.u[:4].copy()
            self.engaged = True; self.frozen = False; self.reach = "ok"
        elif not g:
            self.engaged = False                                            # release = stop (the controller buzzes while the arm lags)
        if c["trigger"] > 0.6:
            self.grip_armed = True
        if self.grip_armed:
            self.grip_target = GRIP_OPEN * (1.0 - min(1.0, c["trigger"]))
        if not self.engaged or self.frozen:
            self.lag_cm = 0.0
            return
        d = (self.hand_point(c) - self.ref["p"]) * self.scale                 # WebXR local frame: x right, y up, -z forward
        anchor = self.ref["anchor"] + np.array([-d[2], -d[0], d[1]])          # arm frame: x forward, y left, z up
        rxy = math.hypot(anchor[0], anchor[1])                               # the real shoulder stalls far out (05/561)
        if rxy > ANCHOR_REACH:
            anchor[:2] *= ANCHOR_REACH / rxy
        rq = self.rot_quat(c)
        tilt, hand_roll, vertical = controller_tilt_roll(rq)                 # read against the vertical: turning left/right adds nothing
        if vertical:                                                         # near straight up/down that roll is undefined: add the
            self.roll_acc += own_axis_turn(self.roll_q, rq)                  # tick's turn about the controller's own axis instead
        else:
            self.roll_acc += (hand_roll - self.roll_prev + 180.0) % 360.0 - 180.0   # unwrapped tick to tick: no flip at +-180 deg
        self.roll_prev = hand_roll; self.roll_q = rq.copy(); twist = self.roll_acc; swing_pitch = tilt - self.ref["tilt"]
        hi_p, lo_p = max(20.0, self.ref["pitch"]), min(-90.0, self.ref["pitch"])   # the gripper points at most straight down / 20 up,
        pitch = min(hi_p, max(lo_p, self.ref["pitch"] + swing_pitch))        # or as far as it already did at the grip (no move at grip)
        roll = min(ROLL_RANGE[1], max(ROLL_RANGE[0], self.ref["roll"] + ROLL_GAIN * twist))   # + : same turn as the hand (FK check)
        self.follow(anchor, pitch, roll, mode="anchor")
        gap = anchor - self.point(self.u, "anchor")
        if self.floor_hit:                                                  # held up by the table floor: only sideways lag counts
            gap[2] = 0.0
        self.lag_cm = float(np.linalg.norm(gap) * 100)                       # hand goal vs the commanded arm (haptics)
        if now - self.dbg_t > 1.0:                                           # to check the hand reading on the headset (review 05/581)
            self.dbg_t = now
            print(f"{self.side}: hand roll {twist:+.0f} tilt {swing_pitch:+.0f} -> roll {roll:+.0f} gripper pitch {pitch:+.0f} "
                  f"lag {self.lag_cm:.1f} cm {self.reach}{' floor' if self.floor_hit else ''}", flush=True)

    @staticmethod
    def hand_point(c):
        """the grip pose origin is in the palm; 5 cm along the grip's +Z is nearer the wrist, so turning the hand about the wrist does
        not move the robot's wrist point (vr-teleop-kit does the same)"""
        return np.array(c["p"], float) + q_rot(c["q"], (0.0, 0.0, 0.05))

    def rot_quat(self, c):
        """tilt and roll are read from the target ray (where the controller points, close to the forearm axis); the grip's -Z runs
        along the angled handle. The source chosen at the grip (ray, or the grip orientation if the page sent no ray) is used for the
        whole grip; a tick without it reuses the last reading (mixing the two would read their fixed angle as a pitch)."""
        v = c.get(self.ref["src"])
        if v is not None:
            self.last_rot = np.array(v, float)
        return self.last_rot

    def follow(self, tip, pitch, roll, tip_step=TIP_STEP, joint_step=ARM_STEP, mode="tip"):
        """one tick toward a point / pitch / roll goal (point = the jaw tips, or the wrist point in mode 'anchor'): rate-limited
        targets, IK, the jaw-tip floor, the reach and jump checks, rate-limited joints"""
        prev, prev_pitch = self.tip_cmd, self.pitch_cmd
        cur = self.point(self.u, mode); cur_pitch = self.pitch_of(self.u)    # where the commanded (rate-limited) arm is
        nxt = self.tip_cmd + np.clip(tip - self.tip_cmd, -tip_step, tip_step)
        if np.linalg.norm(nxt - cur) <= TIP_LEAD or np.linalg.norm(nxt - cur) < np.linalg.norm(self.tip_cmd - cur):
            self.tip_cmd = nxt                                                # the target waits while it is > 2 cm ahead of the arm
        nxp = self.pitch_cmd + float(np.clip(pitch - self.pitch_cmd, -PITCH_STEP, PITCH_STEP))
        if abs(nxp - cur_pitch) <= PITCH_LEAD or abs(nxp - cur_pitch) < abs(self.pitch_cmd - cur_pitch):
            self.pitch_cmd = nxp                                              # same for the gripper pitch (10 deg)
        x4, err = self.solve(self.tip_cmd, self.pitch_cmd, roll, mode)
        far = min(1.0, max(0.0, self.u[1] / 35.0))                         # jaw-tip floor: table + 1 cm near, table - 2 cm far out
        floor = (TABLE_Z[self.side] + 1.0 - FLOOR_FAR * far) / 100           # (the arm model reads low far out, 05/561)
        tip_z = self.kin.fk(list(x4) + [roll])[0][2]
        self.floor_hit = bool(tip_z < floor)
        if self.floor_hit:                                                  # the jaws would go below the floor: raise the target
            self.tip_cmd = self.tip_cmd + np.array([0, 0, floor - tip_z])
            x4, err = self.solve(self.tip_cmd, self.pitch_cmd, roll, mode)
            if self.kin.fk(list(x4) + [roll])[0][2] < floor - 0.005:         # still below (e.g. at the reach edge): hold this tick
                self.reach = "table floor"; self.tip_cmd, self.pitch_cmd = prev, prev_pitch
                return
        edge = False
        if err > IK_MAX_ERR and mode == "anchor":                           # beyond reach: go to the nearest reachable point and keep
            self.tip_cmd = self.point(list(x4) + [roll], mode)               # the target there (no ratchet), as vr-teleop-kit leaves the
            edge = True                                                      # residual for the operator to see (the controller buzzes)
        elif err > IK_MAX_ERR:                                               # homing (tip mode): hold at the last reachable target
            self.reach = f"out of reach ({err * 100:.1f} cm)"; self.tip_cmd, self.pitch_cmd = prev, prev_pitch   # (no ratchet)
            return
        if np.max(np.abs(x4 - self.x4)) > JUMP_DEG:                       # another IK branch: hold
            self.reach = "IK jump refused"; self.tip_cmd, self.pitch_cmd = prev, prev_pitch
            return
        d4 = x4 - self.u[:4]; m = float(np.max(np.abs(d4)))               # the four joints move in step (all slow down together),
        u_next = self.u.copy(); u_next[:4] += d4 * (1.0 if m <= joint_step else joint_step / m)   # so the tip keeps to its path
        u_next[4] += float(np.clip(roll - self.u[4], -joint_step, joint_step))
        z_now, z_next = self.kin.fk(list(self.u))[0][2], self.kin.fk(list(u_next))[0][2]
        if z_next < floor - 0.005 and z_next < z_now:                      # what is actually sent must not take the jaws further down
            self.reach = "table floor"; self.tip_cmd, self.pitch_cmd = prev, prev_pitch     # below the floor
            return
        self.x4 = x4; self.reach = "at reach limit" if edge else "ok"
        self.u = u_next
        if mode == "anchor" and hasattr(self, "grip_elbow_lo"):
            self.grip_elbow_lo = min(self.elbow_lo, max(self.grip_elbow_lo, float(x4[2])))


class Teleop:
    def __init__(self, dry, scale, head_only=False):
        self.dry = dry; self.arms_on = not head_only; self.lock = threading.Lock(); self.pose = None; self.pose_t = 0.0
        self.arms = {s: ArmTeleop(s, scale) for s in ("left", "right")}
        self.head_ref = None; self.status = "starting"; self.level = "idle"; self.rereference = True
        self.buses = {}
        if not dry:
            self.buses = {"left": Bus("left", True)}
            if self.arms_on:
                self.buses["right"] = Bus("right", False)
            for b in self.buses.values():
                b.prepare()
            try:
                for b in (self.buses.values() if self.arms_on else []):      # head-only: arm torque is left as it was
                    b.enable_arm()
            except Exception:
                for b in self.buses.values():                           # never leave one arm on torque with no controller
                    try:
                        b.disable_arm()
                    except Exception:
                        pass
                raise
            for s, b in self.buses.items():
                u = [(b.start[n] - 2048) / TPD for n in NAMES[:5]]
                grip = 100.0 * (b.start["gripper"] - b.cal["gripper"]["range_min"]) / (b.cal["gripper"]["range_max"] - b.cal["gripper"]["range_min"])
                self.arms[s].set_from(u, grip); self.arms[s].start_u = np.array(u); self.arms[s].grip_target = grip
            hb = self.buses["left"]; self.head_start = (hb.start["head_pan"], hb.start["head_tilt"]); self.head_goal = list(self.head_start)
        else:
            for s in self.arms:
                self.arms[s].set_from([0, -90, 85, 40, -90], 4.0); self.arms[s].start_u = np.array([0, -90, 85, 40, -90]); self.arms[s].grip_target = 4.0
            self.head_start = (2222, 3966); self.head_goal = list(self.head_start)
        self.peak = {s: {n: 0 for n in NAMES[:5]} for s in ("left", "right")}; self.peak_printed = None
        self.stop = False; self.tick_n = 0; self.head_hist = collections.deque(maxlen=120)     # (t, pan, tilt) measured, 4 s
        self.rec = None; self.last_loads = {}; self.last_pos = {}; self.pos_said = set(); self.tick_ms = collections.deque(maxlen=HZ * 30)
        self.thread = threading.Thread(target=self.loop, daemon=True); self.thread.start()

    def read_head(self, b):
        """where the head really is (it lags its goal); kept for tagging each video frame with the camera direction.
        A failed read only leaves a gap in the history (the frame tag then uses the nearest earlier reading)."""
        try:
            p = b.bus.sync_read("Present_Position", ["head_pan", "head_tilt"], normalize=False, num_retry=1)
        except Exception:
            return
        with self.lock:
            self.head_hist.append((time.time(), p["head_pan"], p["head_tilt"]))

    def head_dir_at(self, t):
        """the camera's direction at time t in the headset's frame (yaw, pitch deg), or None before a head reference exists"""
        with self.lock:
            hist, ref = list(self.head_hist), self.head_ref
        if ref is None or not hist:
            return None
        tt, pan, tilt = min(hist, key=lambda h: abs(h[0] - t))
        (y0, p0, _), (pan0, tilt0) = ref
        return {"yaw": y0 + (pan0 - pan) / TPD, "pitch": p0 + (tilt0 - tilt) / TPD}

    def set_pose(self, pose):
        with self.lock:
            if time.time() - self.pose_t > POSE_TIMEOUT or pose.get("reset"):   # a new session or a Quest recenter: new local frame
                self.rereference = True
            self.pose = pose; self.pose_t = time.time()

    def new_client(self):
        with self.lock:
            self.rereference = True

    def loop(self):
        while not self.stop:
            t0 = time.time()
            try:
                self.tick()
            except Exception as e:                                   # keep holding; report
                self.status = f"tick error: {type(e).__name__}: {e}"
            dt = time.time() - t0; self.tick_ms.append(dt * 1000)
            if self.tick_n == HZ * 30 or (self.tick_n % (HZ * 30) == 0 and max(self.tick_ms) > 1000 / HZ):
                print(f"tick time over the last 30 s: median {sorted(self.tick_ms)[len(self.tick_ms) // 2]:.1f} ms, "
                      f"max {max(self.tick_ms):.1f} ms (budget {1000 / HZ:.0f})", flush=True)   # once at 30 s, then only on overruns
            time.sleep(max(0.0, 1.0 / HZ - dt))

    def tick(self):
        with self.lock:
            pose, age = self.pose, time.time() - self.pose_t
            reref, self.rereference = self.rereference, False
        self.tick_n += 1
        live = pose is not None and age < POSE_TIMEOUT
        if live and reref:
            self.head_ref = None
            for a in self.arms.values():
                a.engaged = False; a.homing = None
        if live:
            if pose.get("recenter") or self.head_ref is None:
                y_now, _, r_now = yaw_pitch_roll(pose["head"]["q"])           # where the user faces now = the robot's forward (home pan);
                self.head_ref = ((y_now, HEAD_NEUTRAL, r_now), tuple(HEAD_HOME))   # pitch -10 = the table view (home tilt)
            for s in (("left", "right") if self.arms_on else ()):
                self.arms[s].update(pose.get(s), time.time())
            (y0, p0, _), (pan0, tilt0) = self.head_ref
            y, p, _ = yaw_pitch_roll(pose["head"]["q"])
            dy = (y - y0 + 180) % 360 - 180
            want = [pan0 - dy * TPD, tilt0 - (p - p0) * TPD]                 # turn right -> pan raw up; look up -> tilt raw down
            want[0] = min(max(want[0], HEAD_HOME[0] - 70 * TPD), HEAD_HOME[0] + 70 * TPD)
            want[1] = min(max(want[1], HEAD_HOME[1] - 70 * TPD), 4060)
            for i in range(2):
                self.head_goal[i] += float(np.clip(want[i] - self.head_goal[i], -HEAD_STEP * TPD, HEAD_STEP * TPD))
        else:
            for a in self.arms.values():                              # no headset pose: everything holds
                a.engaged = False
        for s, a in self.arms.items():
            if a.u is not None:                                              # head-only: the right arm has no board open
                a.grip = a.grip + float(np.clip(a.grip_target - a.grip, -GRIP_STEP, GRIP_STEP))
        self.level = ("bad" if any(a.frozen for a in self.arms.values()) else "warn" if any(a.reach != "ok" for a in self.arms.values())
                      else "move" if any(a.engaged or a.homing_active() for a in self.arms.values()) else "idle")
        head = "live" if live else "no headset pose: holding"
        if not self.arms_on:
            self.status = head + " | HEAD ONLY (arms not driven)"
        else:
            self.status = head + "".join(
                f" | {s}: {'MOVING' if a.engaged else ('FROZEN (load, press grip again)' if a.frozen else ('HOMING' if a.homing_active() else 'hold'))}"
                f"{'' if a.reach == 'ok' else ' ' + a.reach} grip {a.grip:.0f}%" for s, a in self.arms.items())
        if self.rec is not None:
            self.rec.live = live
            if live:                                          # loads are from the previous tick
                with self.lock:
                    hm = self.head_hist[-1] if (self.head_hist and not self.dry) else None
                self.rec.put({"t": round(time.time(), 3), "pose": pose, "head_goal": [round(float(v), 1) for v in self.head_goal],
                              "head_pos": None if hm is None else [round(float(hm[0]), 3), float(hm[1]), float(hm[2])],   # measured (t, pan, tilt)
                              "loads": dict(self.last_loads), "pos": dict(self.last_pos), "arms": {s: {
                                  "u": None if a.u is None else [round(float(v), 2) for v in a.u], "grip": None if a.grip is None else round(float(a.grip), 1),
                                  "engaged": a.engaged, "frozen": a.frozen, "reach": a.reach, "lag": round(a.lag_cm, 2),
                                  "floor": a.floor_hit, "homing": a.homing_active(),
                                  "cmd": None if a.tip_cmd is None else [round(float(v), 4) for v in a.tip_cmd],
                                  "pitch_cmd": None if a.pitch_cmd is None else round(float(a.pitch_cmd), 2)}
                                  for s, a in self.arms.items()}})
        if self.dry:
            with self.lock:
                self.head_hist.append((time.time(), self.head_goal[0], self.head_goal[1]))
            if self.tick_n % (HZ * 2) == 0:
                print(self.status, "| head", [round(v) for v in self.head_goal], "| right u", np.round(self.arms["right"].u, 1).tolist(), flush=True)
            return
        if not self.arms_on:
            self.buses["left"].write_goals({"head_pan": self.head_goal[0], "head_tilt": self.head_goal[1]})
            self.read_head(self.buses["left"])
            return
        for s, b in self.buses.items():
            a = self.arms[s]; cal = b.cal["gripper"]
            self.last_loads.pop(s, None); self.last_pos.pop(s, None)        # a tick that fails below leaves a gap, not old values
            goals = {n: 2048 + a.u[i] * TPD for i, n in enumerate(NAMES[:5])}
            goals["gripper"] = cal["range_min"] + a.grip / 100.0 * (cal["range_max"] - cal["range_min"])
            if s == "left":
                goals["head_pan"], goals["head_tilt"] = self.head_goal
            b.write_goals(goals)
            loads = b.bus.sync_read("Present_Load", normalize=False, num_retry=1)          # load watch, every tick
            try:                                                             # measured joints (deg) + gripper (%), for the record
                p = b.bus.sync_read("Present_Position", NAMES, normalize=False, num_retry=0)   # arm only
                self.last_pos[s] = [round((p[n] - 2048) / TPD, 2) for n in NAMES[:5]] + [
                    round(100.0 * (p["gripper"] - cal["range_min"]) / (cal["range_max"] - cal["range_min"]), 1)]
                if self.tick_n < HZ * 5 and s not in self.pos_said:
                    print(f"{s}: measured joints {self.last_pos[s]}", flush=True); self.pos_said.add(s)   # once at start
            except Exception as e:                                           # a missed read only leaves a gap in the record
                self.last_pos.pop(s, None)
                if s not in self.pos_said:
                    print(f"{s}: measured-joint read failed ({type(e).__name__}: {e}); the record has gaps", flush=True)
                    self.pos_said.add(s)
            self.last_loads[s] = {SHORT[n]: int(loads[n]) for n in NAMES[:5]}
            for n in NAMES[:5]:
                self.peak[s][n] = max(self.peak[s][n], abs(loads[n]))
                a.hot[n] = a.hot[n] + 1 if abs(loads[n]) > LOAD_STOP else 0
            if any(v >= LOAD_HITS for v in a.hot.values()):                    # freeze: goals := where the joints are
                p = b.bus.sync_read("Present_Position", normalize=False, num_retry=2)
                a.freeze([(p[n] - 2048) / TPD for n in NAMES[:5]])
                b.write_goals({n: p[n] for n in NAMES[:5]})                     # hold now, not one tick later
        self.read_head(self.buses["left"])                            # last, so a failed read never skips arm work
        if self.tick_n % (HZ * 30) == 0 and self.peak != self.peak_printed:     # peak |load| per joint, every 30 s if it changed
            print("peak |load| " + " | ".join(f"{s}: " + " ".join(f"{SHORT[n]}={v}" for n, v in pk.items()) for s, pk in self.peak.items()),
                  flush=True)
            self.peak_printed = {s: dict(pk) for s, pk in self.peak.items()}

    def shutdown(self):
        """raise arms that reach forward, then back to the start pose (load watched), torque off only for an arm that got home; head
        back to its start (torque kept). Each board is handled on its own, so an error on one does not skip the other."""
        self.stop = True; self.thread.join()                              # no timeout: never two threads on one bus
        if self.dry:
            return
        for s, b in (self.buses.items() if self.arms_on else []):
            a = self.arms[s]; home = False
            try:
                if a.frozen:
                    print(f"{s}: frozen by load - left holding with torque on; move it by hand-free means later", flush=True)
                    continue
                a.homing = None; blocked = False; hot = 0; t_end = time.time() + 30
                while True:                                                  # retract, then fold (ArmTeleop.home_step)
                    done = a.home_step()
                    b.write_goals({n: 2048 + a.u[i] * TPD for i, n in enumerate(NAMES[:5])})
                    loads = b.bus.sync_read("Present_Load", normalize=False, num_retry=1)
                    hot = hot + 1 if any(abs(loads[n]) > LOAD_STOP for n in NAMES[:5]) else 0
                    if hot >= LOAD_HITS:
                        p = b.bus.sync_read("Present_Position", normalize=False, num_retry=2)
                        b.write_goals({n: p[n] for n in NAMES[:5]}); blocked = True
                        print(f"{s}: blocked on the way home ({a.homing.get('stage')}) - left holding with torque on", flush=True); break
                    if done:
                        break
                    if time.time() > t_end:
                        blocked = True; print(f"{s}: not home after 30 s - left holding with torque on", flush=True); break
                    time.sleep(1.0 / HZ)
                time.sleep(1.0)
                home = not blocked
            except Exception as e:
                print(f"{s}: error while homing ({type(e).__name__}: {e}) - torque left as is", flush=True)
            if home:
                try:
                    b.disable_arm()
                except Exception as e:
                    print(f"{s}: torque off failed: {e}", flush=True)
        try:
            hb = self.buses["left"]
            while max(abs(self.head_goal[0] - HEAD_HOME[0]), abs(self.head_goal[1] - HEAD_HOME[1])) > 1:
                for i in range(2):
                    self.head_goal[i] += float(np.clip(HEAD_HOME[i] - self.head_goal[i], -15, 15))
                hb.write_goals({"head_pan": self.head_goal[0], "head_tilt": self.head_goal[1]}); time.sleep(1.0 / HZ)
        except Exception as e:
            print(f"head: error on the way back ({e})", flush=True)
        time.sleep(1.0)
        for b in self.buses.values():
            try:
                b.bus.disconnect(disable_torque=False)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--head-only", action="store_true", help="drive the head only; the arms are not touched (first live test)")
    ap.add_argument("--no-wrist", action="store_true", help="do not open or stream the wrist cameras")
    ap.add_argument("--wrist-off", choices=["left", "right"], action="append", default=[], help="leave out one wrist camera")
    ap.add_argument("--no-record", action="store_true", help="do not record sessions (see lib/xle_paths.py)")
    a = ap.parse_args()
    video = Video()
    wrist = None if a.no_wrist else WristCams(sides=tuple(s for s in ("left", "right") if s not in a.wrist_off))
    tele = Teleop(a.dry, a.scale, a.head_only)
    rec = None if a.no_record else Recorder(video, wrist)
    demo = DemoRecorder(video, wrist)
    tele.rec = rec
    print(f"teleop up ({'DRY: no servos' if a.dry else 'LIVE'}); open http://localhost:{a.port} in the Quest browser (adb reverse tcp:{a.port} tcp:{a.port})", flush=True)

    async def index(req):
        return web.FileResponse(HERE / "index.html")

    allowed_origins = {f"http://localhost:{a.port}", f"http://127.0.0.1:{a.port}"}

    def origin_ok(req):
        """only our own page (or a tool without a browser Origin, e.g. curl) may drive the robot or record: a web page in the
        laptop's browser could otherwise open ws://localhost and send poses that move the arms"""
        o = req.headers.get("Origin")
        return o is None or o in allowed_origins

    async def ws_handler(req):
        if not origin_ok(req):
            return web.Response(status=403, text="forbidden origin\n")
        ws = web.WebSocketResponse(max_msg_size=1 << 20); await ws.prepare(req)
        sockets.add(ws)
        await ws.send_str(json.dumps({"type": "config", "tan": video.tan, "wh": video.wh, "dry": a.dry,
                                      "wrist": [bool(wrist and wrist.ok.get(s)) for s in ("left", "right")]}))
        sent_pose = False                                     # a client re-references the head only once it sends poses

        async def sender():
            last, last_status, last_w = -1, 0.0, -1
            while not ws.closed:
                fr = video.latest
                if fr is not None and fr[0] != last:
                    last, t_cap, (jl, jr) = fr; tag = last.to_bytes(4, "little")
                    meta = tele.head_dir_at(t_cap - CAM_LAT) or {}
                    await ws.send_str(json.dumps({"type": "frame", "seq": last, **meta}))
                    await ws.send_bytes(b"L" + tag + jl); await ws.send_bytes(b"R" + tag + jr)
                wf = wrist.latest if wrist else None
                if wf is not None and wf[0] != last_w:                # wrist cameras: tags l / r, their own sequence
                    last_w, jw = wf; wtag = last_w.to_bytes(4, "little")
                    for t, j in zip((b"l", b"r"), jw):
                        if j is not None:
                            await ws.send_bytes(t + wtag + j)
                if time.time() - last_status > 0.2:                  # status 5 times a second, independent of the video
                    last_status = time.time()
                    await ws.send_str(json.dumps({"type": "status", "text": tele.status, "level": tele.level,
                                                "lag": {s: round(a.lag_cm, 1) for s, a in tele.arms.items()}}))
                await asyncio.sleep(0.01)
        task = asyncio.create_task(sender())
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        m = json.loads(msg.data)
                    except ValueError:
                        continue
                    if m.get("type") == "pose":
                        if not sent_pose:
                            tele.new_client(); sent_pose = True
                        tele.set_pose(m)
        finally:
            task.cancel(); sockets.discard(ws)
        return ws

    sockets = set()                                           # open WebSockets, closed by us at shutdown (else cleanup waits for them)

    async def close_sockets():
        for w in list(sockets):
            await w.close(code=1001, message=b"server shutting down")

    async def record_start(req):                              # localhost only (the server binds 127.0.0.1)
        if not origin_ok(req):
            return web.Response(status=403, text="forbidden origin\n")
        d = req.query.get("dir") or str(REC_ROOT / ("demo_" + time.strftime("%Y%m%d_%H%M%S")))
        return web.Response(text=demo.start(d) + "\n")

    async def record_stop(req):
        if not origin_ok(req):
            return web.Response(status=403, text="forbidden origin\n")
        return web.Response(text=await asyncio.get_running_loop().run_in_executor(None, demo.stop) + "\n")

    app = web.Application(); app.router.add_get("/", index); app.router.add_get("/ws", ws_handler)
    app.router.add_post("/record/start", record_start); app.router.add_post("/record/stop", record_stop)
    loop = asyncio.new_event_loop(); asyncio.set_event_loop(loop)
    runner = web.AppRunner(app, shutdown_timeout=2.0); loop.run_until_complete(runner.setup())
    loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", a.port).start())
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, stop.set)
    try:
        loop.run_until_complete(stop.wait())
    finally:
        print("shutting down: arms home, head back", flush=True)
        tele.shutdown(); print("robot parked", flush=True); video.close()
        if rec:
            rec.close()
        demo.stop()
        if wrist:
            wrist.close()
        for step, limit in ((close_sockets, 3), (runner.cleanup, 5)):
            try:
                loop.run_until_complete(asyncio.wait_for(step(), limit))
            except Exception as e:
                print(f"web shutdown step {step.__name__}: {type(e).__name__}", flush=True)
        print("done", flush=True)


if __name__ == "__main__":
    main()
