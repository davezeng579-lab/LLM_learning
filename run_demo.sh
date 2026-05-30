#!/usr/bin/env bash
set -euo pipefail

BUNDLED_PYTHON="/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
if [ -x "$BUNDLED_PYTHON" ]; then
  PYTHON="$BUNDLED_PYTHON"
else
  PYTHON="python3"
fi

mkdir -p logs
RUN_TS="$(date +%Y%m%d_%H%M)"
LOG_FILE="logs/train_${RUN_TS}.log"
echo "training log: ${LOG_FILE}"

now_human() {
  date "+%Y-%m-%d %H:%M:%S"
}

now_epoch() {
  date "+%s"
}

log_time_start() {
  local label="$1"
  local epoch="$2"
  echo "[time] ${label} started_at=$(now_human) epoch=${epoch}"
}

log_time_end() {
  local label="$1"
  local start_epoch="$2"
  local end_epoch
  end_epoch="$(now_epoch)"
  echo "[time] ${label} ended_at=$(now_human) epoch=${end_epoch} duration_sec=$((end_epoch - start_epoch))"
}

EOS_MARKER="<|EOS|>"
STAGE1_DATA="data/train_data/all_train_stage1.txt"
STAGE2_DATA="data/train_data/all_train_stage2.txt"
ALL_DATA="data/train_data/all_train.txt"
LOCAL_FILES=(
  data/train_data/ecommerce_profiles.txt
  data/train_data/ecommerce_intent_qa.txt
  data/train_data/ecommerce_user_intent_bindings.txt
  data/train_data/ecommerce_product_profiles.txt
  data/train_data/ecommerce_product_attribute_qa.txt
)

append_with_eos() {
  local out_file="$1"
  shift
  for src_file in "$@"; do
    cat "$src_file" >> "$out_file"
    printf '\n%s\n' "$EOS_MARKER" >> "$out_file"
  done
}

rm -f "$STAGE1_DATA" "$STAGE2_DATA" "$ALL_DATA"

# Stage 1 uses every tracked source corpus, separated by an explicit EOS marker.
SOURCE_FILES=()
while IFS= read -r src_file; do
  SOURCE_FILES+=("$src_file")
done < <(find data/train_data -maxdepth 1 -name '*.txt' ! -name 'all_train*.txt' -print | sort)
append_with_eos "$STAGE1_DATA" "${SOURCE_FILES[@]}"

# Stage 2 repeats local user-intent bindings so fine-tuning pulls IDs back into place.
for _ in 1 2 3 4 5 6 7 8 9 10; do
  append_with_eos "$STAGE2_DATA" "${LOCAL_FILES[@]}"
done

cat "$STAGE1_DATA" "$STAGE2_DATA" > "$ALL_DATA"

{
  RUN_START="$(now_epoch)"
  log_time_start "full_run" "$RUN_START"

  echo "=== stage 1: product catalog pretraining ==="
  STAGE1_START="$(now_epoch)"
  log_time_start "stage1_pretraining" "$STAGE1_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_lm.py train \
    --data "$STAGE1_DATA" \
    --out checkpoints/mini_transformer_stage1.npz \
    --steps 2200 \
    --batch-size 16 \
    --block-size 64 \
    --embed-dim 128 \
    --hidden-dim 256 \
    --log-every 220 \
    --sample-prompt "用户画像：U1001" \
    --temperature 0.2 \
    --top-k 1
  log_time_end "stage1_pretraining" "$STAGE1_START"

  echo
  echo "=== stage 2: local user-intent fine-tuning ==="
  STAGE2_START="$(now_epoch)"
  log_time_start "stage2_finetuning" "$STAGE2_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_lm.py train \
    --data "$STAGE2_DATA" \
    --out checkpoints/mini_transformer.npz \
    --init-from checkpoints/mini_transformer_stage1.npz \
    --steps 1600 \
    --batch-size 16 \
    --block-size 64 \
    --embed-dim 128 \
    --hidden-dim 256 \
    --log-every 160 \
    --sample-prompt "用户画像：U1001" \
    --sample-tokens 80 \
    --temperature 0.2 \
    --top-k 1
  log_time_end "stage2_finetuning" "$STAGE2_START"

  echo
  echo "=== final generation ==="
  GENERATE_START="$(now_epoch)"
  log_time_start "final_generation" "$GENERATE_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_lm.py generate \
    --model checkpoints/mini_transformer.npz \
    --prompt "问：用户U1001的唯一近期意图是什么？答：" \
    --max-new-tokens 48 \
    --temperature 0.2 \
    --top-k 1 \
    --stop-token "$EOS_MARKER"
  log_time_end "final_generation" "$GENERATE_START"

  echo
  echo "=== batch evaluation ==="
  EVAL_START="$(now_epoch)"
  log_time_start "batch_evaluation" "$EVAL_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/test/eval_generation_cases.py \
    --python "$PYTHON" \
    --model checkpoints/mini_transformer.npz || true
  log_time_end "batch_evaluation" "$EVAL_START"

  log_time_end "full_run" "$RUN_START"
} 2>&1 | tee "$LOG_FILE"
