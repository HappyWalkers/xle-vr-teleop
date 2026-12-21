"""Random access to one stream of a demo recording (<name>.mjpeg + <name>.csv with frame,t): Stream(dir, name).grab(t) returns the
decoded frame nearest wall-clock time t. The JPEG offsets are found once and cached next to the file (<name>.idx.json)."""
import bisect
import json
from pathlib import Path

import cv2
import numpy as np


class Stream:
    def __init__(self, d, name):
        d = Path(d)
        self.t = [float(x.split(",")[1]) for x in (d / f"{name}.csv").read_text().splitlines()[1:] if "," in x]
        mj, idx = d / f"{name}.mjpeg", d / f"{name}.idx.json"
        if idx.exists() and idx.stat().st_mtime >= mj.stat().st_mtime:
            self.off = json.loads(idx.read_text())
        else:
            data = mj.read_bytes(); self.off = []; p = 0
            while True:
                a = data.find(b"\xff\xd8", p)
                if a < 0:
                    break
                b = data.find(b"\xff\xd9", a)
                if b < 0:
                    break
                self.off.append((a, b + 2)); p = b + 2
            try:
                idx.write_text(json.dumps(self.off))
            except OSError:
                pass
        self.f = open(mj, "rb")

    def grab(self, t):
        n = min(len(self.off), len(self.t))
        if n == 0:
            return np.zeros((480, 640, 3), np.uint8)                     # an empty stream
        i = min(max(bisect.bisect_left(self.t, t), 0), n - 1)
        if i > 0 and abs(self.t[i - 1] - t) < abs(self.t[i] - t):
            i -= 1
        a, b = self.off[i]; self.f.seek(a)
        im = cv2.imdecode(np.frombuffer(self.f.read(b - a), np.uint8), cv2.IMREAD_COLOR)
        return im if im is not None else np.zeros((480, 640, 3), np.uint8)
