#!/bin/sh
cd "$(dirname "$0")"
PY=../grow-exp/.venv/bin/python
until grep -q LRCHECK_DONE logs/lrcheck.log; do sleep 10; done
pkill -f lrcheck.sh; pkill -f "guard.py logs/ref_"; pkill -f eval_lm.py; sleep 3
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B-Base ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B
rm -rf ckpt/memcheck_4b results/memcheck_4b.jsonl
GUARD_WALL_SECONDS=3600 $PY guard.py logs/memcheck_4b -- $PY train.py --cfg p15w --tag memcheck_4b --init ckpt/p15w/final.safetensors \
  --start-tok 300000000 --tokens 245760 --lr 2e-4 --warmup 20 --opt adafactor --prec kahan --batch 4 --micro 4 \
  --grad-ckpt --loss-chunk 256 --eval-batch 2 --eval-every 100000000 --final-eval-tokens 524288
rm -rf ckpt/memcheck_4b
echo FINISH_DONE
