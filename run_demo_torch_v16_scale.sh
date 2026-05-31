#!/usr/bin/env bash
set -euo pipefail

# run_demo_torch_v16_scale.sh
# Torch CharTokenizer scaled run:
# - 使用已扩充的公开电商 API 语料
# - 适度放大模型规模，和 v15 形成对照
# - 将训练、生成评估、loss 评估整合到同一个日志

PYTHON="python3"

RUN_DATE="$(date +%Y-%m-%d)"
RUN_TS="$(date +%Y%m%d_%H%M)"
LOG_DIR="logs/${RUN_DATE}"
LOG_FILE="${LOG_DIR}/train_eval_torch_v16_scale_${RUN_TS}.log"
mkdir -p "$LOG_DIR" checkpoints
echo "training + eval log: ${LOG_FILE}"

STAGE1_DATA="data/train_data/all_train_stage1.txt"
STAGE2_DATA="data/train_data/all_train_stage2.txt"
BASE_TEST="data/test_data/test_curated_18.txt"
EXT_TEST="data/test_data/all_test_extended_qa.txt"
R500X_TEST="data/test_data/real_session_r500x_curated_qa.txt"
PUBLIC_TEST="data/test_data/public_ecommerce_api_curated_qa.txt"

# v15: embed=128 hidden=512 heads=4 layers=3 block=64 params≈0.91M
# v16 scale: embed=160 hidden=640 heads=4 layers=4 block=96 params≈1.9M
V16_FLAGS="--embed-dim 160 --hidden-dim 640 --num-heads 4 --num-layers 4"
SCHEDULE_FLAGS="--lr 0.0025 --lr-schedule warmup_cosine --min-lr 0.00025"

{
  echo "=== log metadata ==="
  echo "agent: ${AGENT_NAME:-Codex}"
  echo "task_summary: v16 scaled Torch CharTokenizer training on expanded ecommerce corpus, then core/extended/public eval"
  echo "started_at: $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "script: run_demo_torch_v16_scale.sh"
  echo "run_log: ${LOG_FILE}"
  echo "stage1_data: ${STAGE1_DATA}"
  echo "stage2_data: ${STAGE2_DATA}"
  echo "model_scale: embed=160 hidden=640 heads=4 layers=4 block=96"
  echo

  echo "[time] full_run_torch_v16_scale started_at=$(date '+%Y-%m-%d %H:%M:%S')"

  echo "=== stage 1: expanded ecommerce pretraining (torch, char, scaled) ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py train \
    --data "$STAGE1_DATA" \
    --test-data "$EXT_TEST" \
    --out checkpoints/mini_transformer_torch_v16_scale_stage1.pt \
    --tokenizer char \
    --steps 3000 \
    --batch-size 32 \
    --block-size 96 \
    $V16_FLAGS \
    $SCHEDULE_FLAGS \
    --warmup-steps 300 \
    --log-every 300 \
    --sample-prompt "公开商品DP1001来自 DummyJSON，它属于什么类目？答：" \
    --sample-tokens 96 \
    --temperature 0.2 \
    --top-k 1 \
    --seed 42 \
    --device cpu \
    --eval-batches 3

  echo
  echo "=== stage 2: local user-intent fine-tuning (torch, char, scaled) ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py train \
    --data "$STAGE2_DATA" \
    --test-data "$EXT_TEST" \
    --out checkpoints/mini_transformer_torch_v16_scale.pt \
    --init-from checkpoints/mini_transformer_torch_v16_scale_stage1.pt \
    --steps 2800 \
    --batch-size 32 \
    --block-size 96 \
    $V16_FLAGS \
    $SCHEDULE_FLAGS \
    --warmup-steps 280 \
    --log-every 280 \
    --sample-prompt "问：用户U1001的唯一近期意图是什么？答：" \
    --sample-tokens 96 \
    --temperature 0.2 \
    --top-k 1 \
    --seed 42 \
    --device cpu \
    --eval-batches 3

  echo
  echo "=== core generation evaluation ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/test/eval_generation_cases.py \
    --python "$PYTHON" \
    --model checkpoints/mini_transformer_torch_v16_scale.pt \
    --source code/src/mini_transformer_torch.py \
    --core-only || true

  echo
  echo "=== extended generation evaluation (40 fixed cases) ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/test/eval_generation_extended.py \
    --model checkpoints/mini_transformer_torch_v16_scale.pt \
    --source code/src/mini_transformer_torch.py \
    --device cpu \
    --agent "${AGENT_NAME:-Codex}" \
    --task-summary "v16 scaled model extended generation eval after public ecommerce corpus retraining" || true

  echo
  echo "=== curated qa file evaluation ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/test/eval_generation_cases.py \
    --python "$PYTHON" \
    --model checkpoints/mini_transformer_torch_v16_scale.pt \
    --source code/src/mini_transformer_torch.py \
    --test-file "$BASE_TEST" \
    --test-file "$R500X_TEST" \
    --test-file "$PUBLIC_TEST" \
    --max-tokens 96 || true

  echo
  echo "=== all extended test loss ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py eval \
    --model checkpoints/mini_transformer_torch_v16_scale.pt \
    --test-data "$EXT_TEST" \
    --batch-size 16 \
    --eval-batches 30 \
    --device cpu

  echo
  echo "=== final generation ==="
  PYTHONUNBUFFERED=1 "$PYTHON" code/src/mini_transformer_torch.py generate \
    --model checkpoints/mini_transformer_torch_v16_scale.pt \
    --prompt "问：公开商品DP2008来自 DummyJSON，它属于什么类目？答：" \
    --max-new-tokens 64 \
    --temperature 0.2 \
    --top-k 1 \
    --stop-token "<|EOS|>"

  echo "[time] full_run_torch_v16_scale ended_at=$(date '+%Y-%m-%d %H:%M:%S')"
} 2>&1 | tee "$LOG_FILE"
