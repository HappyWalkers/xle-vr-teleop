#!/usr/bin/env python3
"""Read or aim the XLeRobot head (tilt = ID 7, pan = ID 8 on board 5B79018185, which also carries the left arm 1-6).

usage: xle_head.py read                          read-only: position, goal, torque, load, temperature, limits
       xle_head.py go [--pan RAW] [--tilt RAW]   move to raw ticks (4096 per turn) and HOLD there (torque stays on)
       xle_head.py off                           torque off on both (the head may sag under its own weight)

Directions on the re-mounted head (measured from the 12-19 sweeps, 05/534): tilt (ID 7) raw DOWN = the camera looks UP
(the picture content moves down); pan (ID 8) raw UP = the camera turns to the robot's right (content moves left). At
12-19 tilt sat near 3950 of 4095, so it can look only ~8 deg further down. Safety, as in jog_identify.py (reviewed):
- refuses if another process of this user has the board's port open (xle_armd.py holds the same board); processes
  whose /proc fds cannot be read (other users) and programs started after the check are not seen;
- only IDs 7 and 8 on board 5B79018185 are ever written; 10 clean reads of ID + Present_Position each before any
  write (two servos sharing an ID garble each other); position mode only;
- right before each joint moves, its present position is read again; Goal_Position := that position plus a low
  Acceleration / Goal_Velocity, read back, position re-checked, and only then Torque_Enable (the boards power up with
  Goal_Position 0, so enabling torque first would swing the head to 0);
- one call moves a joint at most MAX_STEP ticks (~26 deg) and never outside its servo Min/Max_Position_Limit;
- a reached target keeps its goal; any other ending (load above MAX_LOAD, timeout, a bus error, Ctrl-C / SIGTERM /
  SIGHUP) sets Goal_Position := where the joint actually is, so the servo never keeps pushing at a goal it could not
  reach; the second joint does not move if the first did not reach its target. Signals only set a flag that the
  move loop checks, so they can never cut the clean-up itself.
Exit 0 = done; 1 = refused, blocked, not reached, bus error or torque-off not confirmed (the read-back is printed
when the bus still answers); 2 = usage error. Run with ~/lerobot/.venv.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79018185-if00"
HEAD_BOARD = "5B79018185"
IDS = {"pan": 8, "tilt": 7}     # re-mounted head (05/534): ID 7 moves the view up/down, ID 8 left/right (12-17 was the reverse)
ACCEL, SPEED = 10, 150          # raw: slower than jog_identify (20, 250); the head carries two cameras on a mast
MAX_STEP = 300                  # ticks per call (~26 deg)
MAX_LOAD = 500                  # |Present_Load| above this while moving = blocked
TOL = 15                        # ticks: reached / goal-matches-present tolerance
REGS = ("Present_Position", "Goal_Position", "Torque_Enable", "Present_Load", "Present_Temperature",
        "Present_Voltage", "Min_Position_Limit", "Max_Position_Limit", "Operating_Mode")


class Refused(Exception):
    pass


def board_serial(port):
    dev = os.path.realpath(port)
    out = subprocess.run(["udevadm", "info", "-q", "property", "-n", dev], capture_output=True, text=True).stdout
    return next((l.split("=", 1)[1] for l in out.splitlines() if l.startswith("ID_SERIAL_SHORT=")), None)


def other_users(port):
    """PIDs (other than this one) with the port's device open, from /proc/*/fd."""
    dev, me, pids = os.path.realpath(port), os.getpid(), []
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            for fd in os.listdir(f"/proc/{p}/fd"):
                if os.path.realpath(f"/proc/{p}/fd/{fd}") == dev:
                    pids.append(int(p))
                    break
        except OSError:                                 # gone or not ours to read
            continue
    return pids


def read_all(bus):
    return {j: {r: bus.read(r, j, normalize=False, num_retry=2) for r in REGS} for j in IDS}


def show(bus, tag):
    try:
        state = read_all(bus)
    except Exception as e:                              # report, do not hide the original problem
        say(f"{tag}: read-back failed ({e})")
        return None
    for j, s in state.items():
        say(f"{tag} {j:4s} id{IDS[j]}: pos {s['Present_Position']} goal {s['Goal_Position']} torque {s['Torque_Enable']} "
              f"load {s['Present_Load']} {s['Present_Temperature']} C {s['Present_Voltage'] / 10:.1f} V "
              f"limits {s['Min_Position_Limit']}-{s['Max_Position_Limit']} mode {s['Operating_Mode']}")
    return state


def ids_clean(bus):
    for j, mid in IDS.items():
        for _ in range(10):
            try:
                if bus.read("ID", j, normalize=False) != mid:
                    return f"{j}: the ID register does not read back as {mid}"
                bus.read("Present_Position", j, normalize=False)        # no retry: a collision must show
            except (ConnectionError, RuntimeError) as e:
                return f"{j}: garbled or refused reply at ID {mid} ({e})"
    return None


STOP = {"sig": None}            # set by a signal handler; checked by the move loop and between steps


def on_stop(signum, _frame):
    STOP["sig"] = signal.Signals(signum).name


def say(msg):
    try:
        print(msg, flush=True)
    except OSError:                                      # terminal gone (SIGHUP): keep going with the clean-up
        pass


def hold_here(bus, j):
    """Best effort: Goal_Position := present position, so the servo stops pushing. Returns the position or None."""
    for _ in range(3):
        try:
            pos = bus.read("Present_Position", j, normalize=False, num_retry=2)
            bus.write("Goal_Position", j, pos, normalize=False, num_retry=2)
            return pos
        except Exception:
            time.sleep(0.05)
    return None


def move(bus, j, t):
    """Move joint j to t from a freshly read position. Returns (ok, message). A reached target keeps its goal (a
    loaded joint holds with a small error; goal := present would let it sag further each call); any other ending
    (timeout, load stop, bus error, Ctrl-C/SIGTERM/SIGHUP) sets the goal to where the joint is."""
    s = {r: bus.read(r, j, normalize=False, num_retry=2) for r in ("Present_Position", "Operating_Mode",
                                                                   "Min_Position_Limit", "Max_Position_Limit")}
    p0 = s["Present_Position"]
    if s["Operating_Mode"] != 0:
        raise Refused(f"{j} is not in position mode")
    if abs(t - p0) > MAX_STEP:
        raise Refused(f"{j} {p0} -> {t} is more than {MAX_STEP} ticks in one call")
    if not s["Min_Position_Limit"] <= t <= s["Max_Position_Limit"]:
        raise Refused(f"{j} target {t} outside its limits {s['Min_Position_Limit']}-{s['Max_Position_Limit']}")
    bus.write("Goal_Position", j, p0, normalize=False, num_retry=2)
    bus.write("Acceleration", j, ACCEL, normalize=False, num_retry=2)
    bus.write("Goal_Velocity", j, SPEED, normalize=False, num_retry=2)
    if bus.read("Goal_Position", j, normalize=False, num_retry=2) != p0:
        raise Refused(f"{j} goal did not read back as the present position {p0}")
    now = bus.read("Present_Position", j, normalize=False, num_retry=2)
    if abs(now - p0) > TOL:
        raise Refused(f"{j} moved from {p0} to {now} while its goal was being set (pushed or sagging?)")
    if STOP["sig"]:
        raise Refused(f"stopped by {STOP['sig']} before {j} moved")
    why, pos, peak = "interrupted", p0, 0
    try:                                                 # from here on the servo may hold torque
        bus.write("Torque_Enable", j, 1, normalize=False, num_retry=2)
        bus.write("Goal_Position", j, t, normalize=False, num_retry=2)
        t0, why = time.time(), "timeout"
        while time.time() - t0 < 8.0:
            pos = bus.read("Present_Position", j, normalize=False, num_retry=2)
            load = bus.read("Present_Load", j, normalize=False, num_retry=2)
            peak = max(peak, abs(load))
            if abs(pos - t) <= TOL:
                why = "reached"
                break
            if abs(load) > MAX_LOAD:
                why = f"load {load} above {MAX_LOAD}"
                break
            if STOP["sig"]:
                why = f"stopped by {STOP['sig']}"
                break
            time.sleep(0.05)
    finally:
        held = t
        if why != "reached":
            held = hold_here(bus, j)
            if held is None:
                say(f"HOLD FAILED: {j} goal may still be {t}; torque state unknown - check with 'read'")
    try:
        torque = bus.read("Torque_Enable", j, normalize=False, num_retry=2)
    except (ConnectionError, RuntimeError):
        torque = None
    ok = why == "reached" and torque == 1
    if why == "reached" and torque != 1:
        why = f"reached, but Torque_Enable reads {torque} (overload protection?)"
    return ok, f"move {j}: {p0} -> {t}: {why}, at {pos}, goal {held}, torque {torque}, peak load {peak}"


def torque_off(bus):
    bad = []
    for j in IDS:
        try:
            bus.write("Torque_Enable", j, 0, normalize=False, num_retry=3)
        except Exception as e:
            bad.append(f"{j} write failed ({e})")
    time.sleep(0.3)
    for j in IDS:
        try:
            if bus.read("Torque_Enable", j, normalize=False, num_retry=3) != 0:
                bad.append(f"{j} still reads torque on")
        except Exception as e:
            bad.append(f"{j} read-back failed ({e})")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["read", "go", "off"])
    ap.add_argument("--pan", type=int)
    ap.add_argument("--tilt", type=int)
    a = ap.parse_args()                                  # usage errors exit 2
    if a.cmd != "go" and (a.pan is not None or a.tilt is not None):
        ap.error("--pan / --tilt go with 'go' only")
    if a.cmd == "go" and a.pan is None and a.tilt is None:
        ap.error("go needs --pan and/or --tilt")
    sn = board_serial(PORT)
    if sn != HEAD_BOARD:
        print(f"REFUSED: {PORT} is board {sn}, not the head board {HEAD_BOARD}")
        return 1
    busy = other_users(PORT)
    if busy:
        print(f"REFUSED: the port is open in process(es) {busy} (xle_armd.py?); two programs on one bus garble it")
        return 1
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # flag only (also re-enables an inherited SIG_IGN)
        signal.signal(sig, on_stop)
    bus = SerialMotorsBus(port=PORT, motors={j: Motor(m, "sts3215", MotorNormMode.RANGE_M100_100) for j, m in IDS.items()})
    bus.connect(handshake=False)
    try:
        if a.cmd == "read":
            return 0 if show(bus, "now") is not None else 1
        if a.cmd != "off":                              # 'off' only writes Torque_Enable 0 to IDs 7, 8: always allowed
            bad = ids_clean(bus)
            if bad:
                print(f"REFUSED: {bad}")
                return 1
        show(bus, "before")
        if a.cmd == "off":                              # runs to the end even if a signal arrives
            bad = torque_off(bus)
            show(bus, "after")
            if bad:
                print("TORQUE-OFF NOT CONFIRMED: " + "; ".join(bad))
                return 1
            return 0
        rc = 0
        for j, t in (("pan", a.pan), ("tilt", a.tilt)):
            if t is None:
                continue
            try:
                ok, msg = move(bus, j, t)
            except Refused as e:
                say(f"REFUSED: {e}")
                rc = 1
                break
            say(msg)
            if not ok:
                rc = 1
                break                                    # do not move the other joint from an unexpected state
        show(bus, "after")
        return rc
    except (ConnectionError, RuntimeError) as e:
        say(f"BUS ERROR: {e}")
        return 1
    finally:
        bus.disconnect(disable_torque=False)            # 'go' keeps holding; 'off' already switched torque off


if __name__ == "__main__":
    sys.exit(main())
