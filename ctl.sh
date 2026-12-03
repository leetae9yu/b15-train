#!/bin/sh
# Start, stop or inspect the main run on the Mac. Usage: ctl.sh start|stop|status
# stop asks the trainer to save a checkpoint first (ckpt/STOP); never kill run_main.py directly,
# the trainer dies with it before it can save.
cd "$(dirname "$0")" || exit 1
PY=../grow-exp/.venv/bin/python
running() { pgrep -f "run_main.py --big-prec" >/dev/null; }
status() {
  running && echo "run_main: running" || echo "run_main: stopped"
  pgrep -f "train.py --cfg" >/dev/null && echo "trainer: running" || echo "trainer: not running"
  pgrep -f "prep_data.py rotate" >/dev/null && echo "rotator: running" || echo "rotator: not running"
  [ -e ckpt/STOP ] && echo "stop file: present"
  for s in p15w m700 b300 s100; do
    m=ckpt/$s/state/manifest.json
    [ -f "$m" ] && { echo "checkpoint: $s $(stat -f '%Sm' "$m") $(cut -c1-80 "$m")"; break; }
  done
  df -k . | tail -1 | awk '{printf "disk free: %.1fGB\n", $4/1048576}'
}
case "$1" in
  start)
    running && { echo "already running"; exit 1; }
    rm -f ckpt/STOP
    nohup "$PY" run_main.py --big-prec kahan >> logs/main.out 2>&1 &
    sleep 5
    status
    ;;
  stop)
    running || { echo "not running"; status; exit 0; }
    touch ckpt/STOP
    i=0
    while running && [ $i -lt 600 ]; do sleep 2; i=$((i+2)); done
    running && { echo "still running after 600s; stop file left in place"; status; exit 1; }
    status
    ;;
  status) status ;;
  *) echo "usage: ctl.sh start|stop|status"; exit 2 ;;
esac
