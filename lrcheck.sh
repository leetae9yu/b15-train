#!/bin/sh
cd "$(dirname "$0")"
PY=../grow-exp/.venv/bin/python
export GUARD_WALL_SECONDS=7200
$PY chunkcheck.py
for mb in 4 2; do
  rm -rf ckpt/memcheck_$mb results/memcheck_$mb.jsonl
  $PY guard.py logs/memcheck_$mb -- $PY train.py --cfg p15w --tag memcheck_$mb --init ckpt/p15w/final.safetensors \
    --start-tok 300000000 --tokens $((60 * mb * 1024)) --lr 2e-4 --warmup 20 --opt adafactor --prec kahan --batch $mb --micro $mb \
    --grad-ckpt --loss-chunk 256 --eval-batch 2 --eval-every 100000000 --final-eval-tokens 524288
  rm -rf ckpt/memcheck_$mb
done
echo MEMCHECK_DONE
for lr in 3e-4 6e-4; do
  rm -rf ckpt/lrcheck_$lr results/lrcheck_$lr.jsonl
  $PY guard.py logs/lrcheck_$lr -- $PY train.py --cfg m700 --tag lrcheck_$lr --init ckpt/lrcheck_init.safetensors \
    --start-tok 300000000 --tokens 2457600 --lr $lr --warmup 100 --opt adafactor --prec kahan --batch 8 --micro 4 \
    --grad-ckpt --eval-every 819200 --final-eval-tokens 524288
  rm -rf ckpt/lrcheck_$lr
done
echo LRCHECK_DONE
for m in Qwen/Qwen3-1.7B-Base Qwen/Qwen2.5-1.5B; do
  n=$(echo $m | tr / _)
  GUARD_WALL_SECONDS=10800 $PY guard.py logs/ref_$n -- .venv-eval/bin/python eval_lm.py --hf $m --out results/refs.jsonl --meta "{\"model\":\"$m\"}"
  rm -rf ~/.cache/huggingface/hub/models--$(echo $m | sed 's#/#--#')
  df -k . | tail -1 | awk '{print "REF_FREE_GB", $4/1048576}'
done
echo REFS_DONE
