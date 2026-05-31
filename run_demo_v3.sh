#!/usr/bin/env bash
set -euo pipefail

# run_demo_v3.sh — v2 架构 + warmup/cosine + 更长微调 + 实体绑定补强

BUNDLED_PYTHON="/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
if [ -x "$BUNDLED_PYTHON" ]; then
  PYTHON="$BUNDLED_PYTHON"
else
  PYTHON="python3"
fi

RUN_DATE="$(date +%Y-%m-%d)"
RUN_TS="$(date +%Y%m%d_%H%M)"
LOG_DIR="logs/${RUN_DATE}"
LOG_FILE="${LOG_DIR}/train_v3_${RUN_TS}.log"
mkdir -p "$LOG_DIR" checkpoints
echo "training log: ${LOG_FILE}"

now_human() { date "+%Y-%m-%d %H:%M:%S"; }
now_epoch() { date "+%s"; }

log_time_start() {
  local label="$1"; local epoch="$2"
  echo "[time] ${label} started_at=$(now_human) epoch=${epoch}"
}
log_time_end() {
  local label="$1"; local start_epoch="$2"; local end_epoch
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
  data/train_data/ecommerce_real_session_targeted_qa.txt
  data/train_data/ecommerce_paraphrase_targeted_qa.txt
  data/train_data/ecommerce_product_profiles.txt
  data/train_data/ecommerce_product_attribute_qa.txt
)

append_with_eos() {
  local out_file="$1"; shift
  for src_file in "$@"; do
    cat "$src_file" >> "$out_file"
    printf '\n%s\n' "$EOS_MARKER" >> "$out_file"
  done
}

rm -f "$STAGE1_DATA" "$STAGE2_DATA" "$ALL_DATA"

SOURCE_FILES=()
while IFS= read -r src_file; do
  SOURCE_FILES+=("$src_file")
done < <(find data/train_data -maxdepth 1 -name '*.txt' ! -name 'all_train*.txt' -print | sort)
append_with_eos "$STAGE1_DATA" "${SOURCE_FILES[@]}"

# v3: 本地用户-意图-商品绑定从 v2 的 10x 提高到 12x。
for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
  append_with_eos "$STAGE2_DATA" "${LOCAL_FILES[@]}"
done

cat "$STAGE1_DATA" "$STAGE2_DATA" > "$ALL_DATA"

V3_FLAGS="--embed-dim 128 --hidden-dim 512 --num-heads 4 --d-head 32 --num-layers 3"
SCHEDULE_FLAGS="--lr 0.003 --lr-schedule warmup_cosine --min-lr 0.0003"

{
  RUN_START="$(now_epoch)"
  echo "=== log metadata ==="
  echo "agent: ${AGENT_NAME:-Codex}"
  echo "task_summary: NumPy v3 warmup+cosine 两阶段训练与基础生成评估"
  echo "started_at: $(now_human) $(date '+%z')"
  echo "script: run_demo_v3.sh"
  echo "run_log: ${LOG_FILE}"
  echo

  log_time_start "full_run_v3" "$RUN_START"

  echo "=== stage 1: product catalog pretraining (v3) ==="
  STAGE1_START="$(now_epoch)"
  log_time_start "stage1_pretraining" "$STAGE1_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_v2.py train \
    --data "$STAGE1_DATA" \
    --out checkpoints/mini_transformer_v3_stage1.npz \
    --steps 2600 \
    --batch-size 16 \
    --block-size 64 \
    $V3_FLAGS \
    $SCHEDULE_FLAGS \
    --warmup-steps 260 \
    --log-every 260 \
    --sample-prompt "用户画像：U1001" \
    --temperature 0.2 \
    --top-k 1
  log_time_end "stage1_pretraining" "$STAGE1_START"

  echo
  echo "=== stage 2: local user-intent fine-tuning (v3) ==="
  STAGE2_START="$(now_epoch)"
  log_time_start "stage2_finetuning" "$STAGE2_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_v2.py train \
    --data "$STAGE2_DATA" \
    --out checkpoints/mini_transformer_v3.npz \
    --init-from checkpoints/mini_transformer_v3_stage1.npz \
    --steps 2400 \
    --batch-size 16 \
    --block-size 64 \
    $V3_FLAGS \
    $SCHEDULE_FLAGS \
    --warmup-steps 240 \
    --log-every 240 \
    --sample-prompt "用户画像：U1001" \
    --sample-tokens 80 \
    --temperature 0.2 \
    --top-k 1
  log_time_end "stage2_finetuning" "$STAGE2_START"

  echo
  echo "=== final generation (v3) ==="
  GENERATE_START="$(now_epoch)"
  log_time_start "final_generation" "$GENERATE_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_v2.py generate \
    --model checkpoints/mini_transformer_v3.npz \
    --prompt "问：用户U1001的唯一近期意图是什么？答：" \
    --max-new-tokens 48 \
    --temperature 0.2 \
    --top-k 1 \
    --stop-token "$EOS_MARKER"
  log_time_end "final_generation" "$GENERATE_START"

  echo
  echo "=== batch evaluation (v3) ==="
  EVAL_START="$(now_epoch)"
  log_time_start "batch_evaluation" "$EVAL_START"
  PYTHONUNBUFFERED=1 "$PYTHON" code/test/eval_generation_cases.py \
    --python "$PYTHON" \
    --model checkpoints/mini_transformer_v3.npz \
    --source code/src/mini_transformer_v2.py || true
  log_time_end "batch_evaluation" "$EVAL_START"

  log_time_end "full_run_v3" "$RUN_START"
} 2>&1 | tee "$LOG_FILE"
