#!/bin/sh
cd "$(dirname "$0")"
PY=../grow-exp/.venv/bin/python
until grep -q PRE_AB_DONE logs/pre_ab.log; do sleep 30; done
df -k . | tail -1 | awk '{print "PRED_FREE_BEFORE_GB", $4/1048576}'
$PY prep_data.py migrate
df -k . | tail -1 | awk '{print "PRED_FREE_AFTER_MIGRATE_GB", $4/1048576}'
$PY -c "
from common import ShardedTokens
import numpy as np
t = ShardedTokens()
b = 250_000_000
x = t[b - 5:b + 5]
print('PRED_READER len', len(t), 'boundary_slice', len(x), x.dtype)
"
echo '{"pos": 250000000}' > data/position.json
$PY prep_data.py once
export GUARD_WALL_SECONDS=1800
$PY guard.py logs/pred_base -- $PY train.py --cfg s100 --tag pred_base --start-tok 250000000 --tokens 7372800 --lr 6e-4 --warmup 50 --eval-every 100000000
B15_AHEAD=10000000000 nohup $PY prep_data.py once > logs/pred_rotate.log 2>&1 &
ROT=$!
$PY guard.py logs/pred_rot -- $PY train.py --cfg s100 --tag pred_rot --start-tok 250000000 --tokens 7372800 --lr 6e-4 --warmup 50 --eval-every 100000000
wait $ROT
echo PRED_ROTATOR_EXIT $?
df -k . | tail -1 | awk '{print "PRED_FREE_END_GB", $4/1048576}'
echo PRE_D_DONE
GUARD_WALL_SECONDS=36000 $PY guard.py logs/prec -- .venv-eval/bin/python eval_lm.py --hf EleutherAI/pythia-1.4b --revision step1000 --out results/prec.jsonl --meta '{"model":"pythia-1.4b","step":1000}'
echo PRE_C_DONE
