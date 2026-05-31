"""
demo_lr_schedule.py — Warmup + Cosine Decay 学习率调度可视化
  对应代码: mini_transformer_v2.py L418-L431 (learning_rate_at_step)

  ┌─────────┐     ┌────────────────────────────┐
  │ Warmup  │ →   │     Cosine Decay           │
  │ 0→lr_max │     │ lr_max → lr_min (平滑下降)  │
  └─────────┘     └────────────────────────────┘

  直觉：
  - 训练刚开始时参数是随机的，梯度方向混乱。
    如果直接用大学习率，模型会"乱跳"，loss 震荡甚至发散。
    → Warmup: 从小 lr 线性爬升到目标 lr，让模型先找到"方向感"。

  - 训练后期，模型已经接近最优点。
    如果学习率不变，会在最优点附近"来回震荡"，无法精细收敛。
    → Cosine Decay: 学习率沿余弦曲线平滑下降，最后几乎不动。
"""
import math
import numpy as np

# ═══════════════════════════════════════════════
# 1. 手算：理解公式
# ═══════════════════════════════════════════════
print("=" * 60)
print("1. 手算 Warmup + Cosine Decay")
print("=" * 60)

base_lr = 0.003      # 基础学习率（warmup 爬到的目标）
min_lr = 0.0003      # 最小学习率（cosine decay 最终降到这）
warmup_steps = 200   # 前 200 步做 warmup
total_steps = 1000   # 总训练步数

print(f"\n参数: base_lr={base_lr}, min_lr={min_lr}, warmup={warmup_steps}步, total={total_steps}步\n")

# --- 手动算几个关键点的 lr ---

# Step 0 (刚起步):
step = 0
lr = base_lr * step / warmup_steps  # = 0.003 × 0/200 = 0
print(f"  step={step:4d}: lr = {base_lr} × {step}/{warmup_steps} = {lr:.6f}  ← 从 0 开始")

# Step 100 (warmup 中途):
step = 100
lr = base_lr * step / warmup_steps  # = 0.003 × 100/200 = 0.0015
print(f"  step={step:4d}: lr = {base_lr} × {step}/{warmup_steps} = {lr:.6f}  ← 线性爬升中")

# Step 200 (warmup 结束，cosine 开始):
step = 200
lr = base_lr * step / warmup_steps  # = 0.003 × 200/200 = 0.003
print(f"  step={step:4d}: lr = {base_lr} × {step}/{warmup_steps} = {lr:.6f}  ← warmup 结束，达到峰值")

# Step 600 (cosine 中途):
step = 600
decay_steps = total_steps - warmup_steps  # = 800
progress = (step - warmup_steps) / decay_steps  # = 400/800 = 0.5
cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # = 0.5×(1+cos(π×0.5)) = 0.5×(1+0) = 0.5
lr = min_lr + (base_lr - min_lr) * cosine
print(f"  step={step:4d}: progress={progress:.2f}, cos={cosine:.4f}, lr={lr:.6f}  ← cosine 衰减中")

# Step 1000 (训练结束):
step = 1000
decay_steps = total_steps - warmup_steps
progress = min((step - warmup_steps) / decay_steps, 1.0)  # = 800/800 = 1.0
cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # = 0.5×(1-1) = 0
lr = min_lr + (base_lr - min_lr) * cosine  # = min_lr + 0 = min_lr
print(f"  step={step:4d}: progress={progress:.2f}, cos={cosine:.4f}, lr={lr:.6f}  ← 降到 min_lr")

# ═══════════════════════════════════════════════
# 2. 三种调度策略对比曲线
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print("2. 三种策略对比: Constant vs Warmup-Only vs Warmup+Cosine")
print("=" * 60)

steps = np.arange(0, total_steps + 1)

def constant_lr(step, base_lr):
    return np.full_like(step, base_lr, dtype=float)

def warmup_only(step, base_lr, warmup_steps):
    lr = np.where(step <= warmup_steps, base_lr * step / warmup_steps, base_lr)
    return lr

def warmup_cosine(step, base_lr, min_lr, warmup_steps, total_steps):
    lr = np.zeros_like(step, dtype=float)
    for i, s in enumerate(step):
        if s <= warmup_steps:
            lr[i] = base_lr * s / warmup_steps
        else:
            progress = (s - warmup_steps) / (total_steps - warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr[i] = min_lr + (base_lr - min_lr) * cosine
    return lr

lr_constant = constant_lr(steps, base_lr)
lr_warmup = warmup_only(steps, base_lr, warmup_steps)
lr_warmup_cosine = warmup_cosine(steps, base_lr, min_lr, warmup_steps, total_steps)

# 文本曲线（用字符画）
print(f"\n{'步数':<6} {'Constant':>10} {'WarmupOnly':>12} {'Warmup+Cos':>12}")
print("-" * 45)
for i in [0, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000]:
    s = steps[i]
    bar_c = "█" * int(lr_constant[i] / base_lr * 20)
    bar_w = "█" * int(lr_warmup[i] / base_lr * 20)
    bar_wc = "█" * int(lr_warmup_cosine[i] / base_lr * 20)
    print(f"{s:<6} {lr_constant[i]:.4f} {bar_c:<20} {lr_warmup[i]:.4f} {bar_w:<20} {lr_warmup_cosine[i]:.4f} {bar_wc:<15}")

# ═══════════════════════════════════════════════
# 3. 为什么 Warmup+Cosine 更好？
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print("3. 三种策略的直觉对比")
print("=" * 60)

print("""
  ┌─ Constant ──────────────────────────────────┐
  │  全程用同一个 lr。                              │
  │  ❌ 开头: lr 太大 → loss 震荡/发散              │
  │  ❌ 结尾: lr 太大 → 在最优点附近来回跳，收敛不精细  │
  └──────────────────────────────────────────────┘

  ┌─ Warmup-Only ────────────────────────────────┐
  │  前 N 步从小 lr 爬升，之后保持。                  │
  │  ✅ 开头: 平稳起步，loss 稳定下降                │
  │  ❌ 结尾: lr 不变，仍然震荡                      │
  └──────────────────────────────────────────────┘

  ┌─ Warmup + Cosine Decay ──────────────────────┐
  │  前 N 步从小爬升，之后沿余弦曲线平滑降到 min_lr。    │
  │  ✅ 开头: 平稳起步                              │
  │  ✅ 中间: 大步探索参数空间                       │
  │  ✅ 结尾: 小步精细收敛，loss 能再降一点            │
  └──────────────────────────────────────────────┘
""")

# ═══════════════════════════════════════════════
# 4. 关键参数怎么选
# ═══════════════════════════════════════════════
print("=" * 60)
print("4. 参数选择经验法则")
print("=" * 60)
print(f"""
  warmup_steps: 通常取 total_steps 的 5%~15%
    例: 3000 步 → warmup 150~450 步
    当前 v3: warmup=260 (≈12% of 2200 for stage1)

  base_lr: 训练的主体学习率
    太大 → 震荡/发散
    太小 → 收敛太慢
    当前 v3: base_lr=0.003

  min_lr: cosine 最终衰减到的底线
    通常 = base_lr / 10 左右
    太小 → 最后几乎不学习
    当前 v3: min_lr=0.0003 (= base_lr/10)

  Cosine 衰减特点:
    - 两头变化慢（cos 曲线在 0 和 π 处斜率 ≈0）
    - 中间下降快（cos 在 π/2 处斜率最大）
    - 这种 "慢-快-慢" 的节奏很适合训练：
      早期保持大 lr 充分探索，中期快速降温，晚期精细调整
""")

print("=" * 60)
print("✅ 对应代码: mini_transformer_v2.py L418-L431 (learning_rate_at_step)")
print("✅ 使用示例: run_demo_v3.sh (--lr-schedule warmup_cosine)")
print("=" * 60)
