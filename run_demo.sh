#!/usr/bin/env bash
set -euo pipefail

BUNDLED_PYTHON="/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
if [ -x "$BUNDLED_PYTHON" ]; then
  PYTHON="$BUNDLED_PYTHON"
else
  PYTHON="python3"
fi

# Merge all training corpora before training
cat data/train_data/*.txt > data/train_data/all_train.txt

"$PYTHON" code/src/mini_transformer_lm.py train \
  --data data/train_data/all_train.txt \
  --out checkpoints/mini_transformer.npz \
  --steps 3000 \
  --batch-size 16 \
  --block-size 64 \
  --embed-dim 128 \
  --hidden-dim 256 \
  --log-every 300 \
  --sample-prompt "問：史進是谁？"

"$PYTHON" code/src/mini_transformer_lm.py generate \
  --model checkpoints/mini_transformer.npz \
  --prompt "問：史進是谁？答：" \
  --max-new-tokens 120 \
  --temperature 0.75 \
  --top-k 18
