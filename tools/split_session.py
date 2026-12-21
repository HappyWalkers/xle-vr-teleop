#!/usr/bin/env python3
"""Split one long teleop recording into episodes, from the server's tick record.

    split_session.py TICKS.jsonl ROBOT_DIR OUT.json [--places PLACES.json] [--sheets DIR]

TICKS.jsonl  the session record the server writes (sessions/<stamp>/ticks.jsonl)
ROBOT_DIR    the robot streams of a demo recording (record_demo.sh ... DIR -> DIR/robot: <stream>.mjpeg + <stream>.csv)
PLACES.json  optional named places per arm, in that arm's frame (cm), e.g. {"right": {"mat A": [14, 25]}, "left": {...}}: each
             grasp and release is then named after the nearest place within --near cm (else "elsewhere")
--sheets DIR one contact sheet per episode (head view + both wrists at start, every close, every release, end) to check it by eye

How episodes are found (no task knowledge, only the gripper and arm commands):
- a grasp = the gripper command going closed and open again (thresholds from the record's widest opening: closed below 30 % of
  it, at most 12; open above 60 %, at most 25). The jaw tips come from forward kinematics of the measured joints when the record
  has them ("pos", servers from 12-20 on), else of the commanded ones. "move" = the tips' net displacement from close to release,
  "peak" = the farthest they got from the close point. A move of at least --carry cm is a carry; a peak that far with a smaller
  move is a lift (lifted and put back); otherwise a regrasp (closed and opened in place). With measured joints each grasp also
  gets the measured gripper opening while closed: an object in the jaws stops it partly open, an empty close shuts it.
- each arm is split on its own (the arms may overlap in time): an episode is one arm's grasps up to and including its carry. It
  starts when that arm is taken (grip button) after its previous episode and after the other arm's last release, never across a
  stop in the record (> --gap s, headset off); an arm that was never let go starts there. It ends --tail s after the carry's
  release (earlier if the arm is taken again). A short tap right after the release stays with that episode.
- an episode without a carry ends at a stop in the record or when the other arm grasps after this arm's last release.
Everything outside episodes is listed as "between" (idle, resets by hand, headset off).
The result is a proposal: "auto" says what the gripper and arm did, not whether the task succeeded. Check it on the sheets and
fill in "outcome", "task" and "notes" by hand before training on it.
"""
import argparse
import bisect
import datetime as dt
import json
import sys
from pathlib import Path


def hms(t):
    return None if t is None else dt.datetime.fromtimestamp(t).strftime("%H:%M:%S.%f")[:-4]


def load(ticks):
    rows = []
    with open(ticks) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue                                                 # a torn last line after a crash
    return rows


def thresholds(rows):
    mx = max([(a.get("grip") or 0.0) for r in rows for a in r["arms"].values()] + [0.0])
    return min(12.0, 0.3 * mx), min(25.0, 0.6 * mx), mx


class Tips:
    """jaw-tip position (m, arm frame) of one tick and where it came from: FK of the measured joints, FK of the commanded ones,
    or - only when the arm model cannot be loaded at all - the wrist target the server logged ("cmd", not the jaw tips)"""

    def __init__(self):
        self.models, self.load_error, self.failed_rows = {}, None, 0

    def model(self, side):
        if side not in self.models:
            try:
                root = Path(__file__).resolve().parents[1]
                sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "lib"))
                import xle_vr_teleop as T
                self.models[side] = T.ArmTeleop(side, 1.0)
            except Exception as e:
                self.models[side] = None; self.load_error = f"{type(e).__name__}: {e}"
        return self.models[side]

    def __call__(self, side, a, r):
        mod = self.model(side)
        if mod is None:
            return a.get("cmd"), "wrist target"
        m = (r.get("pos") or {}).get(side)
        u, src = (m[:5], "measured") if m else (a.get("u"), "commanded")
        if u is None:
            return None, None
        try:
            return [float(v) for v in mod.point(u, "tip")], src
        except Exception:
            self.failed_rows += 1
            return None, None


def dist(a, b):
    return None if not a or not b else 100.0 * sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def grasps_of(rows, side, tips, closed, opened):
    """close/open pairs of one arm: times, jaw tips at close and release, farthest excursion, measured gripper while closed. A
    grasp still closed when the record ends gets open None."""
    out, state, cur = [], None, None
    for r in rows:
        a = r["arms"].get(side) or {}
        g = a.get("grip")
        if g is None:
            continue
        if state is None:
            state = "closed" if g < closed else "open"                   # a session can start with the gripper closed
            continue
        if state == "open" and g < closed:
            state = "closed"; p, src = tips(side, a, r)
            cur = {"side": side, "close": r["t"], "at": p, "src": src, "meas": [], "peak": 0.0}
            continue
        if state == "closed" and g > opened:
            state = "open"
            if cur is not None:
                cur["open"] = r["t"]; cur["to"] = tips(side, a, r)[0]; out.append(cur); cur = None
            continue
        if cur is not None:
            d = dist(cur["at"], tips(side, a, r)[0])
            if d is not None:
                cur["peak"] = max(cur["peak"], d)
            m = (r.get("pos") or {}).get(side)
            if m is not None and r["t"] - cur["close"] > 0.5:           # the jaws have had time to close
                cur["meas"].append(m[5])
    if cur is not None:
        cur["open"] = None; cur["to"] = None; out.append(cur)
    return out


def engages(rows, side):
    """times of the rising edges of one arm being driven (grip button held)"""
    out, prev = [], False
    for r in rows:
        e = bool((r["arms"].get(side) or {}).get("engaged"))
        if e and not prev:
            out.append(r["t"])
        prev = e
    return out


def split(rows, carry_cm=5.0, tail=1.0, gap=3.0, tap=1.0):
    ts = [r["t"] for r in rows]
    gaps = [(ts[i - 1], ts[i]) for i in range(1, len(ts)) if ts[i] - ts[i - 1] > gap]
    closed, opened, mx = thresholds(rows)
    warnings = []
    if mx < 15:
        warnings.append(f"the widest gripper opening in the record is {mx:.0f} %: closes and releases may be missed")
    tips = Tips(); sides = sorted({s for r in rows for s in r["arms"]})
    allg = {}
    for side in sides:
        gs = grasps_of(rows, side, tips, closed, opened)
        for g in gs:
            net = dist(g["at"], g["to"])
            g["move_cm"] = None if net is None else round(net, 1); g["peak_cm"] = round(g["peak"], 1)
            g["spans_gap"] = any(g["close"] < a < (g["open"] or ts[-1]) for a, _ in gaps)
            g["kind"] = ("unfinished" if g["open"] is None else "unknown" if net is None else "carry" if net >= carry_cm
                         else "lift" if g["peak"] >= carry_cm else "regrasp")
            if g["meas"]:
                g["meas_closed_pct"] = round(sorted(g["meas"])[len(g["meas"]) // 2], 1)
            del g["meas"], g["peak"]
            if g["spans_gap"]:
                warnings.append(f"{side} grasp closed {hms(g['close'])} stays closed across a stop in the record")
            if g["kind"] == "unfinished":
                warnings.append(f"{side} grasp closed {hms(g['close'])} is still closed when the record ends")
        allg[side] = gs
    if tips.load_error:
        warnings.append(f"arm model not loaded ({tips.load_error}): positions are the logged wrist targets, not the jaw tips")
    if tips.failed_rows:
        warnings.append(f"forward kinematics failed on {tips.failed_rows} ticks")
    eps = []
    for side in sides:
        other = [g for s in sides if s != side for g in allg[s]]
        other_close = sorted(g["close"] for g in other)
        other_free = sorted(g["open"] + tail for g in other if g["open"] is not None)
        eng = engages(rows, side); last_end = ts[0]; cur = None; mine = []

        def finish(end):
            nonlocal cur, last_end
            cur["end"] = max(end, cur["grasps"][-1]["open"] or end); mine.append(cur); last_end = cur["end"]; cur = None

        def start_of(t):
            lo = max([last_end] + [b for _, b in gaps if b <= t] + [f for f in other_free if f <= t])
            k = [e for e in eng if lo <= e <= t]
            return max(lo, k[0] - 0.5) if k else lo                      # no new grip press: the arm was held since lo

        def next_engage(t):                                              # the arm taken again, or closing again
            k = [e for e in eng if e > t + 0.3] + [g["close"] for g in allg[side] if g["close"] > t]
            return min(k) if k else float("inf")

        for g in allg[side]:
            if cur is None and mine and mine[-1]["carry"] and g["open"] is not None and \
                    g["close"] - mine[-1]["carry"]["open"] < 2.0 and g["open"] - g["close"] < tap:
                mine[-1]["grasps"].append(dict(g, kind="tap"))           # a tap right after the release
                mine[-1]["end"] = max(mine[-1]["end"], min(g["open"] + tail, next_engage(g["open"]))); last_end = mine[-1]["end"]
                continue
            if cur is not None:
                lo = cur["grasps"][-1]["open"]
                stop = [a for a, _ in gaps if lo <= a < g["close"]] + [c for c in other_close if lo < c < g["close"]]
                if stop:                                                 # headset off / the other arm took over: no carry
                    finish(min(lo + tail, min(stop)))
            if cur is None:
                cur = {"side": side, "start": start_of(g["close"]), "grasps": [], "carry": None}
            cur["grasps"].append(g)
            if g["kind"] == "carry":
                cur["carry"] = g
                finish(min(g["open"] + tail, next_engage(g["open"])))
            elif g["kind"] == "unfinished":
                finish(ts[-1])
        if cur is not None:
            lo = cur["grasps"][-1]["open"]
            stop = [a for a, _ in gaps if a >= lo] + [c for c in other_close if c > lo]
            finish(min([lo + tail, ts[-1]] + stop))
        eps += mine
    eps.sort(key=lambda e: e["start"])
    for e in eps:
        opens = [g["open"] for g in e["grasps"] if g["open"] is not None and g["kind"] != "tap"]
        if e["start"] > e["grasps"][0]["close"] or (opens and max(opens) > e["end"]):
            warnings.append(f"{e['side']} episode {hms(e['start'])}-{hms(e['end'])} does not contain all its grasps: check it")
    return eps, gaps, warnings, {"closed_below": round(closed, 1), "open_above": round(opened, 1)}


def place(places, side, p, near):
    if not places or not p or side not in places:
        return None
    best = min(places[side].items(), key=lambda kv: dist([v / 100 for v in kv[1]], p[:2]))
    return best[0] if dist([v / 100 for v in best[1]], p[:2]) <= near else "elsewhere"


def frame_range(csv_t, a, b):
    i, j = bisect.bisect_left(csv_t, a), bisect.bisect_right(csv_t, b) - 1
    return [i, j] if j >= i else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ticks"); ap.add_argument("robot_dir"); ap.add_argument("out")
    ap.add_argument("--places"); ap.add_argument("--near", type=float, default=8.0)
    ap.add_argument("--carry", type=float, default=5.0); ap.add_argument("--tail", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=3.0); ap.add_argument("--sheets")
    o = ap.parse_args()
    rows = load(o.ticks)
    if not rows:
        sys.exit("no ticks")
    places = json.loads(Path(o.places).read_text()) if o.places else None
    eps, gaps, warnings, thr = split(rows, o.carry, o.tail, o.gap)
    streams = {}
    for c in sorted(Path(o.robot_dir).glob("*.csv")):
        streams[c.stem] = [float(x.split(",")[1]) for x in c.read_text().splitlines()[1:] if "," in x]
    t_lo = max([rows[0]["t"]] + [v[0] for v in streams.values() if v]); t_hi = min([rows[-1]["t"]] + [v[-1] for v in streams.values() if v])
    out_eps = []
    for k, e in enumerate(eps, 1):
        gl = []
        for g in e["grasps"]:
            gl.append({"kind": g["kind"], "close": hms(g["close"]), "open": hms(g["open"]), "t_close": round(g["close"], 3),
                       "t_open": None if g["open"] is None else round(g["open"], 3), "move_cm": g["move_cm"], "peak_cm": g["peak_cm"],
                       "from": place(places, g["side"], g["at"], o.near), "to": place(places, g["side"], g["to"], o.near),
                       "tips_from": g["src"], **({"spans_gap": True} if g["spans_gap"] else {}),
                       **({"meas_closed_pct": g["meas_closed_pct"]} if "meas_closed_pct" in g else {})})
        c = e["carry"]
        out_eps.append({"id": k, "arm": e["side"], "start": hms(e["start"]), "end": hms(e["end"]),
                        "t0": round(e["start"], 3), "t1": round(e["end"], 3), "secs": round(e["end"] - e["start"], 1),
                        "frames": {s: frame_range(v, e["start"], e["end"]) for s, v in streams.items()},
                        "carry": None if c is None else {"from": place(places, c["side"], c["at"], o.near), "to": place(places, c["side"], c["to"], o.near)},
                        "regrasps": sum(g["kind"] in ("regrasp", "lift") for g in e["grasps"]), "grasps": gl,
                        "auto": "carry" if c else "no carry", "outcome": None, "task": None, "notes": None})
    between, t = [], t_lo
    for e in out_eps:
        if e["t0"] - t > 1.0:
            between.append({"start": hms(t), "end": hms(e["t0"]), "secs": round(e["t0"] - t, 1)})
        t = max(t, e["t1"])
    if t_hi - t > 1.0:
        between.append({"start": hms(t), "end": hms(t_hi), "secs": round(t_hi - t, 1)})
    res = {"ticks": str(Path(o.ticks).resolve()), "robot_dir": str(Path(o.robot_dir).resolve()),
           "settings": {"carry_cm": o.carry, "tail_s": o.tail, "gap_s": o.gap, "near_cm": o.near, **thr},
           "warnings": warnings, "record_gaps": [{"from": hms(a), "secs": round(b - a, 1)} for a, b in gaps],
           "episodes": out_eps, "between": between}
    Path(o.out).write_text(json.dumps(res, indent=1))
    for e in out_eps:
        print(f"{e['id']:2d} {e['arm']:5s} {e['start']}-{e['end']} {e['secs']:5.1f}s {e['auto']:8s} "
              f"{'' if not e['carry'] else str(e['carry']['from']) + ' -> ' + str(e['carry']['to'])}  regrasps {e['regrasps']}")
    print(f"{len(out_eps)} episodes, {sum(e['secs'] for e in out_eps):.0f} s; between {sum(b['secs'] for b in between):.0f} s -> {o.out}")
    for w in warnings:
        print("warning:", w)
    if o.sheets:
        sheets(res, rows, Path(o.sheets))


def sheets(res, rows, out):
    import cv2
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mjpeg_index import Stream
    d = Path(res["robot_dir"]); out.mkdir(parents=True, exist_ok=True)
    st = {n: Stream(d, n) for n in ("head_left", "wrist_left", "wrist_right") if (d / f"{n}.mjpeg").exists()}
    tt = [r["t"] for r in rows]
    for e in res["episodes"]:
        marks = [("start", e["t0"])] + [(f"{g['kind']} close", g["t_close"] + 0.3) for g in e["grasps"]] + \
                [(f"{g['kind']} open", g["t_open"] + 0.3) for g in e["grasps"] if g["t_open"] is not None] + [("end", e["t1"])]
        marks.sort(key=lambda m: m[1]); tiles = []
        for name, T in marks[:16]:
            c = np.zeros((360, 520, 3), np.uint8)
            if "head_left" in st:
                c[0:330, 0:140] = cv2.resize(st["head_left"].grab(T), (140, 330), interpolation=cv2.INTER_AREA)
            for k, s in enumerate(("wrist_left", "wrist_right")):
                if s in st:
                    c[5 + k * 165:5 + k * 165 + 150, 145:345] = cv2.resize(st[s].grab(T), (200, 150), interpolation=cv2.INTER_AREA)
            i = min(bisect.bisect_left(tt, T), len(rows) - 1); a = rows[i]["arms"].get(e["arm"], {})
            for y, txt in ((25, hms(T)), (55, name), (85, f"{e['arm']} grip {a.get('grip')}"), (115, "L wrist / R wrist")):
                cv2.putText(c, txt, (350, y), 0, 0.5, (255, 255, 255), 1)
            tiles.append(c)
        tiles += [np.zeros_like(tiles[0])] * ((-len(tiles)) % 3)
        img = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.putText(img, f"episode {e['id']} {e['arm']} {e['auto']}", (5, img.shape[0] - 8), 0, 0.6, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"episode_{e['id']:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"sheets -> {out}")


if __name__ == "__main__":
    main()
