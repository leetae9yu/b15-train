#!/bin/sh
# 100M-class baselines for the s100 stage, measured on the Mac CPU in fp32 with the same evaluator.
# Pythia-160M step512/step1000 bracket our token count (2,097,152 tokens per Pythia step);
# SmolLM2-135M and GPT-2 124M are fully trained reference lines.
# Runs beside training, one model at a time, each under its own guard with a 4GB floor so the
# eval is killed before the training guard (3GB) can trip. Delete .hf-eval afterwards.
cd "$(dirname "$0")" || exit 1
export HF_HUB_CACHE=$PWD/.hf-eval OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
PY=../grow-exp/.venv/bin/python
run() {
  GUARD_MIN_AVAIL_GB=4 GUARD_WALL_SECONDS=7200 $PY guard.py "logs/base_$3" -- nice -n 10 .venv-eval/bin/python eval_lm.py \
    --hf "$1" --revision "$2" --out results/baselines_s100.jsonl --meta "{\"model\": \"$3\"}"
}
run EleutherAI/pythia-160m step512 pythia-160m-step512
run EleutherAI/pythia-160m step1000 pythia-160m-step1000
run HuggingFaceTB/SmolLM2-135M main smollm2-135m
run openai-community/gpt2 main gpt2-124m
echo BASELINES_DONE
