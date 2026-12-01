#!/bin/sh
cd "$(dirname "$0")"
PY=../grow-exp/.venv/bin/python
export GUARD_WALL_SECONDS=14400
$PY guard.py logs/prea_small -- $PY train.py --cfg ffn_s --tag prea_small --tokens 40960000 --lr 1e-3 --warmup 200 --opt adamw --prec fp32 --eval-every 10000000
for m in interp clone; do
  $PY guard.py logs/prea_$m -- $PY grow_run.py --small-cfg ffn_s --big-cfg ffn_b --method $m --tag prea_$m --small-weights ckpt/prea_small/final.safetensors --calib-start 40960000
done
for pr in fp32 bf16 sr kahan; do
  $PY guard.py logs/preb_$pr -- $PY train.py --cfg s100 --tag preb_$pr --tokens 24576000 --lr 1e-3 --warmup 200 --opt adafactor --prec $pr --measure-every 100 --eval-every 4096000
done
echo PRE_AB_DONE
