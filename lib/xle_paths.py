"""Where the teleop finds its calibration and writes its session records. Each can be overridden with an environment variable."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# head stereo (xle_head_stereo.json) and arm hand-eye (xle_handeye_left/right.json)
CAL = Path(os.environ.get("XLE_CAL_DIR", REPO / "calibration"))
# LeRobot's own per-arm calibration (xle_left_arm.json / xle_right_arm.json), written by `lerobot-calibrate`
CAL_DIR = Path(os.environ.get("XLE_LEROBOT_CAL_DIR", Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"))
# session recordings (ticks.jsonl + 5 fps frames), one folder per server run
REC_ROOT = Path(os.environ.get("XLE_VR_SESSIONS", REPO / "sessions"))
