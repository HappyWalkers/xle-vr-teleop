#!/bin/bash
# Record a demo: the robot's head and wrist cameras (through the running teleop server), plus extra USB cameras such as a webcam
# filming the operator and a third-person view of the table. Every stream keeps wall-clock timestamps, so they can be synced later.
#   tools/record_demo.sh start [DIR]     (default DIR: ~/xle_vr_demos/<date_time>)
#   tools/record_demo.sh stop
#   tools/record_demo.sh status
# Extra cameras: DEMO_CAMS="name=VENDOR:PRODUCT[@WxH] ..." (USB ids, see lsusb). Default: the laptop webcam and an icSpring camera.
set -u
SERVER=${XLE_VR_SERVER:-http://127.0.0.1:8443}
CAMS=${DEMO_CAMS:-"operator=04f2:b7dd@1280x720 tabletop=32e6:9221@1920x1080"}
STATE=${XDG_RUNTIME_DIR:-/tmp}/xle_vr_demo_dir
FFMPEG=${FFMPEG:-ffmpeg}
LIB=$(cd "$(dirname "$0")/../lib" && pwd)   # xle_v4l2.py: anti-flicker (XLE_MAINS_HZ) + fixed frame rate

video_dev() {   # first capture node (index0) of the USB camera VENDOR:PRODUCT
  for v in /sys/class/video4linux/video*; do
    [ "$(cat $v/index 2>/dev/null)" = "0" ] || continue
    u=$(readlink -f $v/device/..)
    [ "$(cat $u/idVendor 2>/dev/null):$(cat $u/idProduct 2>/dev/null)" = "$1" ] && { echo /dev/$(basename $v); return; }
  done
}

case "${1:-}" in
start)
  DIR=${2:-$HOME/xle_vr_demos/$(date +%Y%m%d_%H%M%S)}; mkdir -p "$DIR"; echo "$DIR" > "$STATE"
  for c in $CAMS; do
    name=${c%%=*}; rest=${c#*=}; id=${rest%%@*}; size=1280x720; [ "$rest" != "$id" ] && size=${rest#*@}
    dev=$(video_dev "$id")
    if [ -z "$dev" ]; then echo "$name: camera $id not found, skipped"; continue; fi
    if systemctl --user is-active --quiet "xle-demo-$name"; then echo "$name: ALREADY RECORDING (run '$0 stop' first)"; continue; fi
    plf=$(python3 "$LIB/xle_v4l2.py" "$dev" 2>/dev/null | sed 's/^[^:]*: //')    # without the right anti-flicker: moving dark bands
    if systemd-run --user --quiet --unit="xle-demo-$name" -p KillSignal=SIGINT --collect \
      "$FFMPEG" -hide_banner -loglevel warning -nostdin -y -f v4l2 -input_format mjpeg -video_size "$size" -framerate 30 \
      -use_wallclock_as_timestamps 1 -copyts -i "$dev" -c copy "$DIR/$name.mkv"; then
      echo "$name: $dev $size (${plf:-camera settings not set}) -> $DIR/$name.mkv"
    else
      echo "$name: FAILED to start the recorder unit"
    fi
  done
  echo "robot: $(curl -s -G -X POST --data-urlencode "dir=$DIR/robot" "$SERVER/record/start" || echo 'teleop server not reachable')"
  date +%s.%N > "$DIR/started_at"
  sleep 3                                   # a camera that cannot stream (e.g. no USB bandwidth) stops within a second or two
  for c in $CAMS; do
    n=${c%%=*}; rest=${c#*=}; id=${rest%%@*}
    [ -n "$(video_dev "$id")" ] && ! systemctl --user is-active --quiet "xle-demo-$n" && \
      echo "WARNING: $n stopped right away: $(journalctl --user -u "xle-demo-$n" -n 3 --no-pager -o cat | tr '\n' ' ')"
  done
  ;;
stop)
  DIR=$(cat "$STATE" 2>/dev/null)
  echo "robot: $(curl -s -X POST "$SERVER/record/stop" || echo 'teleop server not reachable')"
  for c in $CAMS; do systemctl --user stop "xle-demo-${c%%=*}" 2>/dev/null; done
  [ -n "$DIR" ] && { date +%s.%N > "$DIR/stopped_at"; echo "saved in $DIR"; ls -la "$DIR" "$DIR/robot" 2>/dev/null | grep -v '^total'; }
  ;;
status)
  for c in $CAMS; do n=${c%%=*}; echo "$n: $(systemctl --user is-active xle-demo-$n 2>/dev/null)"; done
  DIR=$(cat "$STATE" 2>/dev/null); [ -n "$DIR" ] && du -sh "$DIR" 2>/dev/null
  ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac
