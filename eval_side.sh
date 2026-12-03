#!/bin/sh
# Evaluate the newest checkpoint of a stage on the 5 tasks while training keeps running.
# Usage: eval_side.sh <stage> [dtype:batch ...]   (default bfloat16:2; e.g. bfloat16:2 float32:1)
# Every dtype is measured on the same snapshot, so bf16 and fp32 scores are directly comparable.
# Only for stages small enough to fit beside training (s100, b300): the eval runs with batch 2
# under its own guard with a 4GB floor, so it is killed before the training guard (3GB) can trip.
cd "$(dirname "$0")" || exit 1
tag=$1
shift
[ $# -gt 0 ] || set -- bfloat16:2
src=ckpt/$tag/state
snap=ckpt/eval_snap
PY=../grow-exp/.venv/bin/python

# Copy the weights only when no checkpoint save overlapped the copy.
while :; do
  rm -rf "$snap" && mkdir -p "$snap"
  before=$(stat -f '%m %z %N' "$src"/*)
  cp "$src"/p*.safetensors "$src/manifest.json" "$snap"/
  after=$(stat -f '%m %z %N' "$src"/*)
  newest=$(stat -f '%m' "$src"/* | sort -n | tail -1)
  [ "$before" = "$after" ] && [ "$newest" = "$(stat -f '%m' "$src/manifest.json")" ] && break
  sleep 10
done

meta=$($PY - "$tag" "$snap" <<'EOF'
import json, os, sys
tag, snap = sys.argv[1], sys.argv[2]
order = ["s100", "b300", "m700", "p15w"]
def recs(t):
    p = f"results/{t}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
step = json.load(open(f"{snap}/manifest.json"))["step"]
last = [r for r in recs(tag) if r["kind"] == "train"][-1]
before = sum(max((r.get("tokens", 0) for r in recs(t)), default=0) for t in order[:order.index(tag)])
print(json.dumps(dict(stage=tag, step=step, cum_tokens=before + step * (last["tokens"] // last["step"]), daily=True, side=True)))
EOF
)
for spec in "$@"; do
  dtype=${spec%%:*}
  GUARD_MIN_AVAIL_GB=4 GUARD_WALL_SECONDS=7200 $PY guard.py "logs/eval_side_$dtype" -- .venv-eval/bin/python eval_lm.py \
    --cfg "$tag" --weights "$snap" --mlx-dtype "$dtype" --mlx-batch "${spec##*:}" --out results/evals.jsonl \
    --meta "$(printf '%s' "$meta" | sed "s/}\$/, \"mlx_dtype\": \"$dtype\"}/")"
done
rm -rf "$snap"
