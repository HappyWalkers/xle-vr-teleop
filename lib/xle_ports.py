"""Find an arm board's serial port by the board's USB serial number (from xle_armd.py)."""
import os
import subprocess


def serial_of(path):
    dev = os.path.realpath(path)
    out = subprocess.run(["udevadm", "info", "-q", "property", "-n", dev], capture_output=True, text=True).stdout
    return next((l.split("=", 1)[1] for l in out.splitlines() if l.startswith("ID_SERIAL_SHORT=")), None)


def port_for(serial):
    p = f"/dev/serial/by-id/usb-1a86_USB_Single_Serial_{serial}-if00"
    if serial_of(p) != serial:
        raise SystemExit(f"board {serial} not found at {p}")
    return p
