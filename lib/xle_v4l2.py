"""Camera settings applied each time a USB camera opens (they live in the camera and are lost on replug or reboot):

- Anti-flicker (Power Line Frequency) set to the local mains frequency. Under mains-powered LED or fluorescent light a rolling-shutter
  camera on the wrong setting shows dark bands moving through the picture (120 Hz flicker in a 60 Hz country). Many UVC cameras
  ship at 50 Hz. XLE_MAINS_HZ selects it: 60 (the Americas, Taiwan, South Korea, parts of Japan...), 50 (most of Europe, China,
  India, Africa, Australia...), or 0 / unset = leave the camera's own setting.
- A constant frame rate ("Exposure, Dynamic Framerate" off): with it on, a camera in a dim room lowers its frame rate to expose
  longer (the XLeRobot wrist cameras fell to about 21 fps). Always applied.

Standard library only, so tools can run it with any python3:   python3 lib/xle_v4l2.py /dev/video0 [HZ]
"""
import fcntl
import os
import struct
import sys

CID_POWER_LINE_FREQUENCY = 0x00980918                      # V4L2_CID_POWER_LINE_FREQUENCY: 0 off, 1 = 50 Hz, 2 = 60 Hz
CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903                    # V4L2_CID_EXPOSURE_AUTO_PRIORITY ("Exposure, Dynamic Framerate")
VIDIOC_S_CTRL = (3 << 30) | (8 << 16) | (ord("V") << 8) | 28   # _IOWR('V', 28, struct v4l2_control {u32 id; s32 value})
VIDIOC_G_CTRL = (3 << 30) | (8 << 16) | (ord("V") << 8) | 27


def mains_hz(text=None):
    """XLE_MAINS_HZ as 50, 60 or 0 (leave alone); anything else -> 0 with a warning (never raises)"""
    text = os.environ.get("XLE_MAINS_HZ", "0") if text is None else text
    try:
        hz = int(str(text).strip().lower().removesuffix("hz") or 0)
    except ValueError:
        hz = -1
    if hz not in (0, 50, 60):
        print(f"XLE_MAINS_HZ={text!r} is not 50, 60 or 0: camera anti-flicker left unchanged", file=sys.stderr)
        return 0
    return hz


def _set(fd, cid, value):
    """set and read back one control; None if the camera does not have it or it failed"""
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, struct.pack("Ii", cid, value))
        buf = bytearray(struct.pack("Ii", cid, 0))
        fcntl.ioctl(fd, VIDIOC_G_CTRL, buf)
        return struct.unpack("Ii", bytes(buf))[1]
    except OSError:
        return None


def prepare_camera(dev, hz=None):
    """apply the settings above to the camera at `dev` (a /dev/video node or a by-path/by-id link). Returns a short text of what
    was set, e.g. 'anti-flicker 60 Hz, fixed frame rate'. Never raises; a camera without a control still streams.
    (A flaky camera can make each control transfer wait up to a few seconds: call it off the main thread where that matters.)"""
    hz = mains_hz() if hz is None else mains_hz(hz)
    if dev is None:
        return "no camera"
    try:
        fd = os.open(os.path.realpath(dev), os.O_RDWR | os.O_NONBLOCK)
    except OSError as e:
        return f"not set ({e.strerror})"
    try:
        done = []
        if hz:
            got = _set(fd, CID_POWER_LINE_FREQUENCY, {50: 1, 60: 2}[hz])
            done.append(f"anti-flicker {hz} Hz" if got == {50: 1, 60: 2}[hz] else "anti-flicker not set")
        else:
            done.append("anti-flicker unchanged")
        done.append("fixed frame rate" if _set(fd, CID_EXPOSURE_AUTO_PRIORITY, 0) == 0 else "frame rate unchanged")
        return ", ".join(done)
    finally:
        os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(f"{sys.argv[1]}: {prepare_camera(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)}")
