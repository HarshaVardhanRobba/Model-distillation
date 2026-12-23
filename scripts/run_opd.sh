#!/usr/bin/env bash
# Train one on-policy distillation run, then generate val outputs from it (greedy, one output per item).
# usage: scripts/run_opd.sh <tag> <student> <lr> <beta> <max_steps> [epochs]
set -e
export PYTHONUTF8=1
tag=$1; student=$2; lr=$3; beta=$4; steps=$5; epochs=${6:-1}
hf jobs uv run --flavor a100-large --timeout 3h -s HF_TOKEN jobs/distill.py -- \
  --student "$student" --out "harsha-2025/qwen3-1.7b-writer-$tag" --lr "$lr" --beta "$beta" \
  --max_steps "$steps" --epochs "$epochs"
hf jobs uv run --flavor a100-large --timeout 1h -s HF_TOKEN jobs/generate.py -- \
  --model "harsha-2025/qwen3-1.7b-writer-$tag" --model_id "$tag" --split val
