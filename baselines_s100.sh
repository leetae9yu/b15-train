#!/bin/sh
# 100M-class baselines for the s100 stage, measured on the server with the same evaluator (CPU fp32).
# Pythia-160M step512/step1000 bracket our token count (2,097,152 tokens per Pythia step);
# SmolLM2-135M and GPT-2 124M are fully trained reference lines.
cd "$(dirname "$0")" || exit 1
export HF_HOME=$PWD/.hf-eval OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
if [ ! -x .venv-eval/bin/python ]; then
  uv venv -p python3.9 .venv-eval || exit 1
  uv pip install -p .venv-eval/bin/python --torch-backend cpu torch==2.8.0 lm_eval==0.4.9 transformers==4.57.6 datasets==4.5.0 || exit 1
fi
mkdir -p results
run() {
  nice -n 10 .venv-eval/bin/python eval_lm.py --hf "$1" --revision "$2" --out results/baselines_s100.jsonl --meta "{\"model\": \"$3\"}"
}
run EleutherAI/pythia-160m step512 pythia-160m-step512
run EleutherAI/pythia-160m step1000 pythia-160m-step1000
run HuggingFaceTB/SmolLM2-135M main smollm2-135m
run openai-community/gpt2 main gpt2-124m
echo BASELINES_DONE
