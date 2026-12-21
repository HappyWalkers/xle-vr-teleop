#!/usr/bin/env python3
"""Collect chessboard photos from the XLeRobot head pair for a fisheye stereo calibration, hands-free.

usage: xle_stereo_collect.py OUT_DIR [--fps 6] [--still 0.8] [--novel 0.08]

The board is the 9x6-inner-corner chessboard shown full screen on the 14-inch ThinkPad (19.33 mm squares, 05/310-311).
Whenever the board is seen and has been held still for --still seconds in a pose that differs from every earlier
capture (by --novel, in units of the image width), both eyes are photographed: a shutter sound plays and the counter
goes up. Pairs where both eyes see the board feed the stereo solve; one-eye views still help that eye's lens fit (the
fisheye edges need views near the corners of each image).

Saves OUT_DIR/cap_NNN_left.jpg, cap_NNN_right.jpg (full resolution 1080x1920, upright, JPEG 95) and cap_NNN.json
(per eye: corners in full-resolution pixels, numbered by the board's colours so 0 is the same physical corner in both
eyes, or null; frame times). Restarting with the same OUT_DIR continues the numbering and the novelty check.
Live window (ffplay on a raw-frame pipe): both eyes, current corners in green, earlier captures as blue outlines, a 3x3
grid per eye whose empty cells are tinted red (no capture centred there yet), and the counts.
Ports (05/518): left eye = 66:00.3-usb-0:1.2 turned 90 deg clockwise, right = 1.1 turned 90 deg anticlockwise.
Stop with SIGTERM / Ctrl-C (or close the window). Exit 1 if an eye never gave a frame.
"""
import argparse
import collections
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

V = "/dev/v4l/by-path/pci-0000:66:00.3-usb-0:"
EYES = (("left", V + "1.2:1.0-video-index0", cv2.ROTATE_90_CLOCKWISE),
        ("right", V + "1.1:1.0-video-index0", cv2.ROTATE_90_COUNTERCLOCKWISE))
PATTERN = (9, 6)
FW, FH = 1080, 1920                     # upright full frame
PANE_W, PANE_H, HEAD = 540, 960, 110
SHUTTER = "/usr/share/sounds/freedesktop/stereo/camera-shutter.oga"
FAST = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)


class Cam(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.frame, self.t, self.stop, self.err = path, None, 0.0, False, None

    def run(self):
        cap = cv2.VideoCapture(os.path.realpath(self.path), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened():
            self.err = "cannot open"
            return
        try:                                      # anti-flicker (XLE_MAINS_HZ) + fixed frame rate; lost on replug, so at every open
            from xle_v4l2 import prepare_camera
            prepare_camera(self.path)
        except Exception as e:                    # never let a camera setting stop the stream
            print(f"camera settings for {self.path}: {e}", flush=True)
        while not self.stop:
            ok, f = cap.read()
            if ok:
                self.frame, self.t = f, time.time()
            else:
                time.sleep(0.02)
        cap.release()


def canonical(gray, c):
    """Number the corners by the board's colours: the square inside corners 0, 1, NX, NX+1 must be darker than its row
    neighbour (10x7 squares, so the detector's other numbering, rotated 180 deg, swaps the two). Same rule as
    scripts/stereo_calib.py. Returns (corners, contrast); contrast < 30 grey levels = colours not readable."""
    nx = PATTERN[0]
    c = np.asarray(c, float).reshape(-1, 2)

    def mean_at(q):
        x, y = int(round(q[0])), int(round(q[1]))
        h, w = gray.shape
        return float(gray[y - 2:y + 3, x - 2:x + 3].mean()) if 2 <= x < w - 2 and 2 <= y < h - 2 else float("nan")
    a = mean_at((c[0] + c[1] + c[nx] + c[nx + 1]) / 4)
    b = mean_at((c[1] + c[2] + c[nx + 1] + c[nx + 2]) / 4)
    return (c if a < b else c[::-1].copy()), abs(a - b)


def outer(c):
    nx, ny = PATTERN
    return c[[0, nx - 1, nx * ny - 1, (ny - 1) * nx]]


def desc(c):
    """Pose summary of a detection in full-resolution pixels: centre, size and the two perspective ratios."""
    tl, tr, br, bl = outer(c)
    d = lambda p, q: float(np.linalg.norm(p - q))
    area = cv2.contourArea(outer(c).astype(np.float32))
    return np.array([c[:, 0].mean() / FW, c[:, 1].mean() / FW, np.sqrt(area) / FW,
                     np.log(d(tl, bl) / d(tr, br)), np.log(d(tl, tr) / d(bl, br))])


def full_corners(gray, small):
    """Full-resolution corners: the sector detector first, else the half-resolution corners refined."""
    ok, c = cv2.findChessboardCornersSB(gray, PATTERN, flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        c = cv2.cornerSubPix(gray, (small * 2).astype(np.float32).reshape(-1, 1, 2), (11, 11), (-1, -1), CRIT)
    c, contrast = canonical(gray, c)
    return c if contrast >= 30 else None


def write_jpg(path, img):
    tmp = path + ".tmp.jpg"
    if not cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"cannot write {tmp}")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=6)
    ap.add_argument("--still", type=float, default=0.8)
    ap.add_argument("--novel", type=float, default=0.08)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    caps = []                                            # (n, {eye: desc or None})
    outlines = {e: [] for e, _, _ in EYES}               # outer corners of earlier captures, full resolution
    for p in sorted(glob.glob(os.path.join(a.out, "cap_*.json"))):
        d = json.load(open(p))
        caps.append((d["n"], {e: (desc(np.array(d["corners"][e])) if d["corners"][e] else None) for e, _, _ in EYES}))
        for e, _, _ in EYES:
            if d["corners"][e]:
                outlines[e].append(outer(np.array(d["corners"][e])))
    n_next = max([n for n, _ in caps], default=0) + 1
    cams = [Cam(p) for _, p, _ in EYES]
    for c in cams:
        c.start()
    W, H = 2 * PANE_W, PANE_H + HEAD
    stop, ff, got = threading.Event(), None, [False, False]

    def on_signal(*_):
        stop.set()
        if ff is not None:
            ff.kill()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_signal)
    hist = {e: collections.deque() for e, _, _ in EYES}  # (time, half-res corners or None)
    flash_until, msg = 0.0, "show the chessboard"
    try:
        ff = subprocess.Popen(["ffplay", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "bgr24",
                               "-video_size", f"{W}x{H}", "-framerate", str(a.fps), "-window_title",
                               "XLe head stereo calibration (LEFT | RIGHT)", "-alwaysontop", "-left", "0", "-top", "40", "-i", "-"],
                              stdin=subprocess.PIPE)
        if stop.is_set():
            ff.kill()
        while not stop.is_set() and ff.poll() is None:
            t0 = time.time()
            ups, grays, cur, still = {}, {}, {}, {}
            for i, ((e, _, rot), c) in enumerate(zip(EYES, cams)):
                if c.frame is None or t0 - c.t > 2.0:
                    ups[e] = None
                    continue
                got[i] = True
                ups[e] = cv2.rotate(c.frame, rot)
                g = cv2.cvtColor(cv2.resize(ups[e], (PANE_W, PANE_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                ok, cs = cv2.findChessboardCorners(g, PATTERN, FAST)
                cur[e] = canonical(g, cs)[0] if ok else None     # same numbering as the stored captures
                hist[e].append((t0, cur[e]))
                while hist[e] and t0 - hist[e][0][0] > a.still + 0.5:
                    hist[e].popleft()
                win = [h for tt, h in hist[e] if t0 - tt <= a.still]
                still[e] = (cur[e] is not None and t0 - hist[e][0][0] >= a.still and all(h is not None for h in win)
                            and max(float(np.abs(h - cur[e]).max()) for h in win) < 1.0)   # < 2 px at full resolution
            seen = [e for e in cur if cur[e] is not None]
            if seen and all(still[e] for e in seen) and all(ups.get(e) is not None for e, _, _ in EYES) and t0 > flash_until:
                d_now = {e: desc(cur[e] * 2) for e in seen}
                dist = min([max((np.linalg.norm(d_now[e] - p[e]) if p.get(e) is not None else np.inf) for e in seen)
                            for _, p in caps] or [np.inf])
                if dist > a.novel:
                    full = {}
                    for e, _, _ in EYES:
                        full[e] = None
                        if e in seen:
                            full[e] = full_corners(cv2.cvtColor(ups[e], cv2.COLOR_BGR2GRAY), cur[e])
                    if any(v is not None for v in full.values()):
                        n = n_next
                        for e, _, _ in EYES:
                            write_jpg(os.path.join(a.out, f"cap_{n:03d}_{e}.jpg"), ups[e])
                        rec = {"n": n, "time": t0, "frame_times": {e: c.t for (e, _, _), c in zip(EYES, cams)},
                               "corners": {e: (v.tolist() if v is not None else None) for e, v in full.items()},
                               "pattern": list(PATTERN), "square_mm": 19.33, "image_size": [FW, FH]}
                        tmp = os.path.join(a.out, f"cap_{n:03d}.json.tmp")
                        json.dump(rec, open(tmp, "w"))
                        os.replace(tmp, os.path.join(a.out, f"cap_{n:03d}.json"))
                        caps.append((n, {e: (desc(v) if v is not None else None) for e, v in full.items()}))
                        for e, v in full.items():
                            if v is not None:
                                outlines[e].append(outer(v))
                        n_next += 1
                        subprocess.Popen(["pw-play", SHUTTER], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        flash_until = t0 + 1.5
                        kind = "both eyes" if all(v is not None for v in full.values()) else [e for e, v in full.items() if v is not None][0] + " eye only"
                        msg = f"captured #{n} ({kind}) - now move to a new place"
                    else:
                        msg = "board colours not readable - tilt the screen less"
                else:
                    msg = "already have this pose - move or tilt the laptop"
            elif seen and t0 > flash_until:
                msg = "hold still..."
            elif t0 > flash_until:
                msg = "show the chessboard to the head"
            # --- drawing
            canvas = np.zeros((H, W, 3), np.uint8)
            n_both = sum(1 for _, p in caps if all(p[e] is not None for e, _, _ in EYES))
            n_eye = {e: sum(1 for _, p in caps if p[e] is not None) for e, _, _ in EYES}
            for i, (e, _, _) in enumerate(EYES):
                x = i * PANE_W
                if ups.get(e) is None:
                    cv2.putText(canvas, f"{e.upper()}: no frames", (x + 10, HEAD + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    continue
                pane = cv2.resize(ups[e], (PANE_W, PANE_H), interpolation=cv2.INTER_AREA)
                filled = np.zeros((3, 3), bool)
                for _, p in caps:
                    if p[e] is not None:
                        filled[min(2, int(p[e][1] * FW / FH * 3)), min(2, int(p[e][0] * 3))] = True
                tint = pane.copy()
                for r in range(3):
                    for q in range(3):
                        if not filled[r, q]:
                            cv2.rectangle(tint, (q * PANE_W // 3, r * PANE_H // 3), ((q + 1) * PANE_W // 3, (r + 1) * PANE_H // 3), (0, 0, 255), -1)
                pane = cv2.addWeighted(pane, 0.8, tint, 0.2, 0)
                for r in range(1, 3):
                    cv2.line(pane, (0, r * PANE_H // 3), (PANE_W, r * PANE_H // 3), (90, 90, 90), 1)
                    cv2.line(pane, (r * PANE_W // 3, 0), (r * PANE_W // 3, PANE_H), (90, 90, 90), 1)
                for o in outlines[e]:
                    cv2.polylines(pane, [(o / 2).astype(np.int32).reshape(-1, 1, 2)], True, (255, 160, 0), 1)
                if cur.get(e) is not None:
                    cv2.drawChessboardCorners(pane, PATTERN, cur[e].reshape(-1, 1, 2).astype(np.float32), True)
                canvas[HEAD:, x:x + PANE_W] = pane
                cv2.putText(canvas, f"{e.upper()} eye: {n_eye[e]} views", (x + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            col = (0, 255, 0) if t0 <= flash_until else (0, 255, 255)
            cv2.putText(canvas, msg, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            cv2.putText(canvas, f"pairs (both eyes): {n_both} / 20", (10, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            try:
                ff.stdin.write(canvas.tobytes())
                ff.stdin.flush()
            except (BrokenPipeError, OSError):
                break
            time.sleep(max(0.0, 1.0 / a.fps - (time.time() - t0)))
    finally:
        for c in cams:
            c.stop = True
        if ff is not None:
            if ff.poll() is None:
                ff.kill()
            try:
                ff.stdin.close()
            except OSError:
                pass
            ff.wait(timeout=3)
        for c in cams:
            c.join(timeout=2)
    if not all(got):
        print("an eye never gave a frame", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
