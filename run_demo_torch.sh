#!/usr/bin/env bash
set -euo pipefail

# run_demo_torch.sh — PyTorch 版 v4 (两阶段 + warmup/cosine + CharTokenizer)

PYTHON="python3"

RUN_DATE="$(date +%Y-%m-%d)"
RUN_TS="$(date +%Y%m%d_%H%M)"
LOG_DIR="logs/${RUN_DATE}"
LOG_FILE="${LOG_DIR}/train_torch_${RUN_TS}.log"
mkdir -p "$LOG_DIR" checkpoints
echo "training log: ${LOG_FILE}"

STAGE1_DATA="data/train_data/all_train_stage1.txt"
STAGE2_DATA="data/train_data/all_train_stage2.txt"
TEST_DATA="data/test_data/test_curated_18.txt"

V4_FLAGS="--embed-dim 128 --hidden-dim 512 --num-heads 4 --num-layers 3"
SCHEDULE_FLAGS="--lr 0.003 --lr-schedule warmup_cosine --min-lr 0.0003"

{
  echo "=== log metadata ==="
  echo "agent: ${AGENT_NAME:-Codex}"
  echo "task_summary: PyTorch v4 CharTokenizer 两阶段训练与基础生成评估"
  echo "started_at: $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "script: run_demo_torch.sh"
  echo "run_log: ${LOG_FILE}"
  echo

  echo "[time] full_run_torch_v4 started_at=$(date '+%Y-%m-%d %H:%M:%S')"

  echo "=== stage 1: product catalog pretraining (torch, char) ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py train \
    --data "$STAGE1_DATA" \
    --out checkpoints/mini_transformer_torch_stage1.pt \
    --tokenizer char \
    --steps 2600 \
    --batch-size 32 \
    --block-size 64 \
    $V4_FLAGS \
    $SCHEDULE_FLAGS \
    --warmup-steps 260 \
    --log-every 260 \
    --sample-prompt "用户画像：U1001" \
    --sample-tokens 80 \
    --temperature 0.2 \
    --top-k 1 \
    --seed 42 \
    --device cpu \
    --eval-batches 3

  echo
  echo "=== stage 2: local user-intent fine-tuning (torch, char) ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py train \
    --data "$STAGE2_DATA" \
    --out checkpoints/mini_transformer_torch.pt \
    --init-from checkpoints/mini_transformer_torch_stage1.pt \
    --steps 2400 \
    --batch-size 32 \
    --block-size 64 \
    $V4_FLAGS \
    $SCHEDULE_FLAGS \
    --warmup-steps 240 \
    --log-every 240 \
    --sample-prompt "用户画像：U1001" \
    --sample-tokens 80 \
    --temperature 0.2 \
    --top-k 1 \
    --seed 42 \
    --device cpu \
    --eval-batches 3

  echo
  echo "=== batch evaluation ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/test/eval_generation_cases.py \
    --python "$PYTHON" \
    --model checkpoints/mini_transformer_torch.pt \
    --source code/src/mini_transformer_torch.py || true

  echo
  echo "=== final generation ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py generate \
    --model checkpoints/mini_transformer_torch.pt \
    --prompt "问：用户U1001的唯一近期意图是什么？答：" \
    --max-new-tokens 48 \
    --temperature 0.2 \
    --top-k 1 \
    --stop-token "<|EOS|>"

  echo "[time] full_run_torch_v4 ended_at=$(date '+%Y-%m-%d %H:%M:%S')"
} 2>&1 | tee "$LOG_FILE"
