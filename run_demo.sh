#!/usr/bin/env bash
set -euo pipefail

BUNDLED_PYTHON="/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
if [ -x "$BUNDLED_PYTHON" ]; then
  PYTHON="$BUNDLED_PYTHON"
else
  PYTHON="python3"
fi

"$PYTHON" code/src/mini_transformer_lm.py train \
  --data data/train_data/all_train.txt \
  --out checkpoints/mini_transformer.npz \
  --steps 1000 \
  --batch-size 16 \
  --block-size 32 \
  --embed-dim 96 \
  --hidden-dim 96 \
  --log-every 40 \
  --sample-prompt "史進"

"$PYTHON" code/src/mini_transformer_lm.py generate \
  --model checkpoints/mini_transformer.npz \
  --prompt "史進" \
  --max-new-tokens 120 \
  --temperature 0.75 \
  --top-k 18
