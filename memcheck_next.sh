#!/bin/sh
cd "$(dirname "$0")"
PY=../grow-exp/.venv/bin/python
export GUARD_WALL_SECONDS=3600
rm -rf ckpt/mc_p15w results/mc_p15w.jsonl
df -k . | tail -1 | awk '{print "MC_FREE_BEFORE_GB", $4/1048576}'
$PY guard.py logs/mc_p15w -- $PY train.py --cfg p15w --tag mc_p15w \
  --start-tok 300000000 --tokens 245760 --lr 2e-4 --warmup 20 --opt adafactor --prec kahan --batch 4 --micro 4 \
  --grad-ckpt --loss-chunk 256 --eval-batch 2 --eval-every 100000000 --final-eval-tokens 524288
grep -E '"eval"|"train"|"done"' results/mc_p15w.jsonl | cut -c1-260
df -k . | tail -1 | awk '{print "MC_FREE_PEAKSAVE_GB", $4/1048576}'
rm -rf ckpt/mc_p15w
echo MEMCHECK_NEXT_DONE
