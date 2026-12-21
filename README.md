# xle-vr-teleop

Meta Quest 3 teleoperation for an [XLeRobot](https://github.com/Vector-Wangel/XLeRobot) 0.4.0 (two SO-101 arms, a pan/tilt head with a stereo camera pair, a camera on each wrist), from a laptop over USB.

- **Head:** the headset drives the head's pan and tilt. The two head cameras are shown as a stereo view, one camera per eye. Each picture is drawn where the head was looking when it was taken, so the view doesn't swim when you turn.
- **Wrist cameras:** two screens fixed in front of you.
- **Arms:** each controller drives its arm while the grip button is held, as a clutch. Moving your hand moves the robot's wrist. Tilting and twisting the controller turns the gripper. The trigger closes the gripper.
- **Recording:** each session is saved (controller input, commanded and measured joint positions, loads, plus 5 fps camera pictures), so problems can be replayed afterwards.

Everything runs on the laptop. The Quest only opens a web page: a WebXR page served at `http://localhost:8443` and reached through `adb reverse` over the USB cable.

## Files

| Path | What it is |
|---|---|
| `xle_vr_teleop.py` | The server: video, head, arm control, safety, recording. Its docstring lists the behaviour and safety rules. |
| `index.html` | The WebXR page that runs in the Quest browser. |
| `lib/` | Helpers: SO-101 kinematics and robot description, the arm model with hand-eye offsets, head-camera definitions, the serial-port check, and the paths module. |
| `calibration/` | This robot's calibration: head stereo, arm hand-eye, and copies of LeRobot's per-arm calibration. |
| `deploy/` | The udev rule for the Quest, and a systemd user unit. |
| `tests/run_tests.py` | Simulation tests; no servos or cameras needed. |

## Setup

1. **Python.** Use a Python environment with LeRobot (tested: Python 3.12, LeRobot 0.6.2), then run `pip install -r requirements.txt`.
2. **Quest 3.** Enable developer mode and connect it by USB. Install `adb` (`sudo apt install adb`). On Ubuntu, copy `deploy/51-meta-quest.rules` to `/etc/udev/rules.d/`, then run `sudo udevadm control --reload` and replug the headset. Accept the USB debugging prompt in the headset.
3. **Robot.** Set up the robot to match this code, or edit it to match yours:
   - **Arm boards:** identified by their USB serial numbers (`BOARDS` in `xle_vr_teleop.py`). The left board also carries the head servos (IDs 7 tilt, 8 pan).
   - **Head cameras:** given by their `/dev/v4l/by-path` names (`EYES` in `lib/xle_stereo_collect.py`).
   - **Wrist cameras:** found automatically. They must be on ports 1 (left) and 2 (right) of the USB hub that also holds the arm boards. Keep that hub on its own USB controller: on a controller shared with the 1080p head cameras, there isn't enough bandwidth for both wrist cameras.
4. **Mains frequency.** Set `XLE_MAINS_HZ` to your mains frequency: `60` in the Americas, `50` in most of Europe, China, India and Australia. Each camera's anti-flicker setting is then set to it whenever the camera opens. Without it, LED lights can cause dark bands that move through the picture. If it is unset, the cameras' own setting is left as it is (many ship set to 50 Hz). Cameras are also held at a fixed frame rate.
5. **Calibration.** Calibration is read from `calibration/` and from LeRobot's folder (`~/.cache/huggingface/lerobot/calibration/robots/so_follower`). Override with `XLE_CAL_DIR` and `XLE_LEROBOT_CAL_DIR`. Session records go to `sessions/` (`XLE_VR_SESSIONS`). See `lib/xle_paths.py`.

## Run

```bash
python xle_vr_teleop.py            # add --dry (no servos), --head-only, --no-wrist, --wrist-off left|right, --no-record
adb reverse tcp:8443 tcp:8443
adb shell am start -a android.intent.action.VIEW -d http://localhost:8443 com.oculus.browser   # or open the URL in the Quest browser
```

In the headset, press **Enter VR**. To run it as a service, use `deploy/xle-vr.service`. Stop it with `systemctl --user stop xle-vr` or Ctrl-C: the arms slide back toward the body and fold home before torque goes off, and the head returns to its table view.

## Controls

| Control | What it does |
|---|---|
| Your head | Turns and nods the robot head. At entry, the direction you face becomes the robot's forward, and looking about 10° below straight ahead shows the table. |
| Grip (hold) | That arm follows your hand. Release to stop. The controller buzzes while the arm lags behind (for example at the reach limit). |
| Controller tilt / twist | Gripper pitch / gripper roll (roll ×1.5, range −160° to 110°). |
| Trigger | Closes that arm's gripper (it follows after the first pull). Released, the gripper opens to 40 % (`XLE_GRIP_OPEN`): wider, the moving jaw leaves the wrist camera's view. |
| A / X (hold) | That arm goes home. |
| Right thumbstick press | Re-centres the view: where you face becomes forward. |
| Left thumbstick | Moves the wrist screens up or down, and resizes them. |
| Y / B | Hide or show the left / right wrist screen. |

Background colour: grey = idle, green = moving, orange = at the reach limit or held, red = an arm frozen by high load (press its grip again).

**Reach:** the arm reaches farthest at table height with the gripper tilted about 30–40° down (about 46 cm from the arm's base). Pointing straight down, it reaches about 31 cm.

## Recording a demo

```bash
tools/record_demo.sh start     # robot head + wrist cameras (30 fps, via the running server) plus extra USB cameras
tools/record_demo.sh stop
```

The robot streams are saved as `robot/<stream>.mjpeg`, with a `.csv` of per-frame times. They are the straightened per-eye head views and both wrist cameras.

Extra cameras are given by USB id in `DEMO_CAMS`, for example `DEMO_CAMS="operator=04f2:b7dd@1280x720 tabletop=32e6:9221@1920x1080"`. Each is recorded without re-encoding to `<name>.mkv`, with wall-clock timestamps, so all streams can be synced.

The output goes to `~/xle_vr_demos/<date_time>/` by default. Expect about 1 GB per minute.

A 1080p camera on the same USB controller as the two head cameras will not get bandwidth, so plug it in elsewhere. The script warns when a camera stops right away.

The server accepts control and recording requests only from its own page (or from tools that send no browser Origin, such as curl).

### Splitting a long recording into episodes

To record many tries in one go, keep one recording running and split it afterwards:

```bash
tools/split_session.py sessions/<stamp>/ticks.jsonl <demo dir>/robot episodes.json --sheets episode_sheets
```

The split uses the gripper and arm record only. An episode is one arm's grasps up to the grasp that carries something (the jaw tips move at least 5 cm while closed). Closes that open again in place are kept as regrasps. Each arm is split on its own, and the time between episodes (idle, resets by hand, headset off) is listed separately. With `--places`, the grasp and release spots get names (for example mats), given per arm in that arm's frame. The result is a proposal and says nothing about success: check it on the sheets, then fill in `outcome`, `task` and `notes`.

## Tests

```bash
python tests/run_tests.py
```

These test the tilt and roll reading (turning left or right changes neither, roll near vertical), roll unwrapping, pushing past the reach (the jaws stay above the table, and the arm returns), gripping with a still hand, the head's home mapping, wrist-camera reconnects and back-off, and the recorder.

## Credits

The arm-control approach follows these projects. The ideas were ported, not their code:
- [vr-teleop-kit](https://github.com/oscardvs/vr-teleop-kit): wrist-centred decoupled IK, the controller's full relative rotation, and keeping unreachable targets as residual instead of stopping.
- [XLVR](https://github.com/xiaozh26/XLVR) and the XLeRobot project's [XLeVR](https://github.com/Vector-Wangel/XLeRobot): clutch control, and wrist angle gain.

`lib/so101_new_calib.urdf` comes from TheRobotStudio's [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0); only its joint frames are used.
