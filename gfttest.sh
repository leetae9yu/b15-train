#!/bin/sh
cd "$(dirname "$0")"
PY=../grow-exp/.venv/bin/python
until grep -q FINISH_DONE logs/finish.log; do sleep 10; done
rm -rf ckpt/gfttest results/gfttest.jsonl ~/.gft-busy
ARGS="train.py --cfg pilot_s --tag gfttest --start-tok 300000000 --tokens 100000000 --lr 1e-3 --warmup 10 --opt adafactor --prec kahan --eval-every 1000000000 --eval-tokens 65536"
GUARD_WALL_SECONDS=600 $PY guard.py logs/gfttest_a -- $PY $ARGS > logs/gfttest_a.out 2>&1 &
sleep 40
T0=$(date +%s); touch ~/.gft-busy
wait
T1=$(date +%s)
echo "GFTTEST exit_after_touch_s=$((T1 - T0)) $(grep GUARD_RESULT logs/gfttest_a.out) manifest=$(ls ckpt/gfttest/state/manifest.json 2>/dev/null)"
grep -h busy_exit results/gfttest.jsonl | cut -c1-160
rm -f ~/.gft-busy
GUARD_WALL_SECONDS=30 $PY guard.py logs/gfttest_b -- $PY $ARGS > logs/gfttest_b.out 2>&1
echo "GFTTEST resume: $(grep -h resumed logs/gfttest_b.out)"
rm -rf ckpt/gfttest
echo GFTTEST_DONE
