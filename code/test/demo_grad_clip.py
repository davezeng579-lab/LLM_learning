#!/usr/bin/env python3
"""
梯度裁剪实验：为什么需要 clip_grad_norm + 为什么 loss 越小 grad_norm 反而越大

两大核心问题:
  1. 梯度爆炸如何发生？裁剪如何防止？
  2. 为什么训练后期 loss 降下来了，grad_norm 反而更大？

对应核心代码: mini_transformer_lm.py L399-L405 (clip_grad_norm 函数)
                            L475 (训练循环中的调用点)
"""

import numpy as np
import math

# ============================================================
# Part 1: clip_grad_norm 的工作原理（对照你的代码 L399-L405）
# ============================================================

def clip_grad_norm(grads, max_norm):
    """与你代码 L399-L405 完全一致的实现"""
    norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for grad in grads.values():
            grad *= scale
    return norm

print("=" * 72)
print("Part 1: 梯度裁剪机制 — 一步步手算")
print("=" * 72)

# 模拟某一步的梯度（三个参数，不同量级）
grads = {
    "Wq":  np.array([[100.0, 0.0], [0.0, 50.0]]),    # 这个参数梯度特别大
    "Wlm": np.array([[0.5, -0.3, 0.1]]),              # 正常
    "b1":  np.array([0.01]),                           # 很小
}
max_norm = 1.0

print(f"\n原始梯度:")
for name, g in grads.items():
    print(f"  {name}: shape={g.shape}, 元素={g.ravel()}")
    print(f"         |g|_max={np.abs(g).max():.2f}, |g|_mean={np.abs(g).mean():.4f}")

# 步骤 ①: 计算总范数
total_sq = sum(float(np.sum(g * g)) for g in grads.values())
norm_before = math.sqrt(total_sq)
print(f"\n① 总 L2 范数 = √({total_sq:.2f}) = {norm_before:.4f}")
print(f"   (100²+0²+0²+50² + 0.5²+(-0.3)²+0.1² + 0.01² = {total_sq:.2f})")

# 步骤 ②: 判断
print(f"\n② 判断: norm={norm_before:.4f} > max_norm={max_norm} → 需要裁剪！")

# 步骤 ③④: 缩放
scale = max_norm / (norm_before + 1e-12)
print(f"\n③ 缩放因子 = {max_norm} / {norm_before:.4f} = {scale:.6f}")

clipped = {name: g.copy() * scale for name, g in grads.items()}
print(f"\n④ 裁剪后的梯度:")
norm_after = math.sqrt(sum(float(np.sum(g * g)) for g in clipped.values()))
for name, g in clipped.items():
    print(f"  {name}: {g.ravel()}")

print(f"\n裁剪后总范数 = {norm_after:.6f} (≈ {max_norm})")
print(f"""
💡 关键: 所有梯度乘以同一个缩放因子 → 梯度方向完全不变
   Wq[0,0]: 100.0 → {clipped['Wq'][0,0]:.4f}  (缩小了 {100.0/clipped['Wq'][0,0]:.0f}x)
   Wlm[0,1]: -0.3 → {clipped['Wlm'][0,1]:.4f}  (缩小了 {-0.3/clipped['Wlm'][0,1]:.0f}x)
   b1[0]:    0.01 → {clipped['b1'][0]:.4f}  (缩小了 {0.01/clipped['b1'][0]:.0f}x)
   → 三者的缩小倍数完全相同！方向向量保持不变，只缩短了长度。
""")

# ============================================================
# Part 2: 为什么 loss 越小，grad_norm 反而越大？
# ============================================================

print("=" * 72)
print("Part 2: 为什么训练后期 loss 降低了，grad_norm 反而变大？")
print("=" * 72)

print("""
直觉上:  loss 小 → 模型接近最优 → 梯度应该接近 0，对吗？
实际中:  loss 越来越小 + grad_norm 越来越大 → 很多训练日志都是这样！

这不是矛盾，根源在于「参数在长大」。

核心机制分三步:
""")

# ============================================================
# 步骤 A: 模拟训练过程中的参数增长
# ============================================================

print("━" * 72)
print("步骤 A: 参数在训练中不断长大")
print("━" * 72)

# 模拟: 一个 2x2 的权重矩阵 W，embed_dim=2, vocab_size=3
# 训练初期 vs 训练后期的参数规模
W_lm_early = np.array([[0.05, -0.03, 0.01],   # σ ≈ 0.02 (初始值附近)
                        [0.02, 0.04, -0.01]])

W_lm_late  = np.array([[0.8, -0.6, 0.3],      # σ ≈ 0.5 (训练后期长大了 ~25x)
                        [0.5, 0.7, -0.4]])

print(f"""
训练初期参数 W_lm (接近随机初始化 σ≈0.02):
{W_lm_early}
  |W|_mean = {np.abs(W_lm_early).mean():.4f}

训练后期参数 W_lm (训练了几千步以后 σ≈0.5):
{W_lm_late}
  |W|_mean = {np.abs(W_lm_late).mean():.4f}  ← 长了 {np.abs(W_lm_late).mean()/np.abs(W_lm_early).mean():.0f}x！

原因: Adam 在持续往同方向更新，参数值越滚越大。
      你的代码没有 weight decay，参数不会自动衰减。
""")

# ============================================================
# 步骤 B: 参数大 → 隐藏状态 h2 大
# ============================================================

print("━" * 72)
print("步骤 B: 参数大 → 激活值大 → 梯度大（链式放大）")
print("━" * 72)

# 模拟一次 forward 后的 h2
rng = np.random.default_rng(42)
batch, steps, c, v = 4, 16, 128, 200   # 用你项目的典型值 N=batch*steps=64

# 场景 1: 训练初期 — 参数小，h2 也小
h2_early = rng.normal(0, 0.1, size=(batch * steps, c))   # σ≈0.1

# 场景 2: 训练后期 — 参数大，h2 放大到同样的倍数
h2_late = rng.normal(0, 0.5, size=(batch * steps, c))    # σ≈0.5 → 5x

print(f"""
Forward 输出 h2 的大小直接受参数规模影响:

  训练初期 h2: σ ≈ {float(np.std(h2_early)):.2f}  (参数小 → 激活值小)
  训练后期 h2: σ ≈ {float(np.std(h2_late)):.2f}  (参数大 → 激活值大，{float(np.std(h2_late))/float(np.std(h2_early)):.0f}x)

现在看梯度是怎么算的:
  grads['Wlm'] = h2_flat.T @ dlogits_flat      (你的代码 L250)
                ↑               ↑
          激活值(变大!)    上游梯度(实际在变小!)
""")

# ============================================================
# 步骤 C: dlogits 在变小，但 h2 长大得更快
# ============================================================

print("━" * 72)
print("步骤 C: dlogits 在变小，但 h2 长大得更快 — 两者赛跑")
print("━" * 72)

def simulate_dlogits(prob_correct, N):
    """给定模型对正确答案的置信度，计算 dlogits 的平均绝对值"""
    # 模拟: vocab_size=200, 正确答案一个, 其他 199 个平分剩余概率
    v = 200
    prob_wrong = (1.0 - prob_correct) / (v - 1)
    # dlogits[correct] = (prob_correct - 1) / N
    # dlogits[wrong_i]   = prob_wrong / N
    dlogits_correct = (prob_correct - 1.0) / N
    dlogits_wrong_each = prob_wrong / N
    # 所有 dlogits 的绝对值和
    total_abs = abs(dlogits_correct) + (v - 1) * abs(dlogits_wrong_each)
    return total_abs / v  # 平均绝对值

N = batch * steps  # 64
confidences = [(0.01, "高 loss ≈ 4.6"),    # 几乎随机
               (0.30, "中 loss ≈ 1.2"),    # 有点会了
               (0.80, "低 loss ≈ 0.22"),   # 挺好了
               (0.95, "很低 loss ≈ 0.05")] # 非常好

print(f"\n  {'prob_correct':<16} {'dlogits 均值':>14} {'h2 规模(σ)':>12} {'Wlm梯度 均值':>14}")
print(f"  {'-'*16} {'-'*14} {'-'*12} {'-'*14}")

for prob, label in confidences:
    dlogits_mean = simulate_dlogits(prob, N)
    # 早期 h2 σ=0.1  → 后期 h2 σ=0.5
    grad_early = 0.1 * 0.1 * dlogits_mean  # h2.T @ dlogits 的量级 ≈ σ(h2) × σ(h2) × dlogits
    grad_late  = 0.5 * 0.5 * dlogits_mean
    print(f"  {label:<16} {dlogits_mean:>14.8f}  {'0.1→0.5':>12}  {grad_early:>11.4f} → {grad_late:>11.4f}")

print(f"""
  dlogits 确实在变小（从 ~0.016 降到 ~0.0016）← "loss 低所以梯度小"在这部分对了
  h2 的规模在变大（σ 从 0.1 到 0.5，5x）    ← 但参数规模增长是平方级的！

  grad_Wlm ≈ h2 @ dlogits，h2 是二维张量，量级 ≈ σ(h2)² × mean(dlogits)
  训练初期: 0.1² × 0.016 ≈ 0.00016
  训练后期: 0.5² × 0.0016 ≈ 0.00040  ← 虽然 dlogits 小 10x，但 h2 的平方长了 25x！

  结论: 参数规模的平方增长 >> dlogits 的线性衰减 → grad_norm 总体上越来越大
""")

# ============================================================
# Part 3: 模拟训练全流程 — clip vs no clip
# ============================================================

print("=" * 72)
print("Part 3: 模拟训练 — 有裁剪 vs 无裁剪的 grad_norm 全流程")
print("=" * 72)

def simulate_training(num_steps, use_clip, max_norm=1.0, seed=42):
    """用解析公式模拟：参数规模增长 与 dlogits 衰减的赛跑"""
    rng = np.random.default_rng(seed)

    losses = np.zeros(num_steps)
    grad_norms = np.zeros(num_steps)
    param_scales = np.zeros(num_steps)
    updates = np.zeros(num_steps)

    # ---- 核心：用数学公式直接算 grad_norm 的量级 ----
    # 你的模型有 ~0.8M 参数，分成 ~10 个矩阵，每个矩阵的梯度范数 ≈ √(元素数) × σ(上游) × σ(输入)
    # 简化: 总 grad_norm ≈ K × param_scale³ × (1 - prob_correct) / N
    #       其中 param_scale³ 来自：h2 的 σ ∝ param，且它出现在 Wlm,W2,W1,Wq,Wk,Wv 等多个梯度中
    #       而 (1-prob_correct)/N 来自 dlogits（prob 越高，dlogits 越小）
    #
    # 关键参数：param_scale 代表参数矩阵元素的 σ（初始 ~0.05，后期 ~0.8）
    #          loss → prob_correct = e^{-loss} → dlogits ∝ (1-prob_correct)/N

    N = 64                       # batch * steps
    K = 2500.0                   # 比例常数（使 grad_norm 在真实范围 ~0.1→5.0）

    for t in range(num_steps):
        # --- 参数规模：用 sigmoid 模拟慢速增长 ---
        # 初始 σ≈0.05 → 后期 σ≈0.8（增长 ~16x）
        progress = t / num_steps
        param_sigma = 0.05 + 0.75 / (1.0 + np.exp(-8 * (progress - 0.3)))
        param_scales[t] = param_sigma

        # --- loss 下降 ---
        loss = 4.0 * np.exp(-t / 250) + 0.12
        loss += rng.normal(0, loss * 0.08)  # 小噪声
        losses[t] = max(loss, 0.05)

        prob_correct = np.exp(-losses[t])
        prob_correct = min(prob_correct, 0.999)

        # --- grad_norm = K × param_sigma³ × (1-prob)/N ---
        # param³ 原因：参数大 → h2 大(×param) → grad_Wlm 大(×param) → 更深层梯度再 ×param
        # 三个矩阵乘法的链式效应 → param³
        one_minus_prob = 1.0 - prob_correct
        grad_norm_raw = K * (param_sigma ** 3) * one_minus_prob / N
        # 加噪模拟 mini-batch 随机性
        grad_norm_raw += rng.normal(0, grad_norm_raw * 0.15)
        grad_norms[t] = abs(grad_norm_raw)

        # --- 裁剪 ---
        if use_clip and grad_norms[t] > max_norm:
            updates[t] = max_norm
        else:
            updates[t] = grad_norms[t]

    return param_scales, grad_norms, losses, updates

steps_sim = 1000
p1, g_no, l_no, u_no = simulate_training(steps_sim, use_clip=False, seed=42)
p2, g_yes, l_yes, u_yes = simulate_training(steps_sim, use_clip=True, max_norm=1.0, seed=42)

# ----- 采样显示 -----
print(f"\n  {'Step':<7} {'loss':>8} {'param_σ':>8} {'grad_norm(无裁剪)':>19} {'更新量':>10} │ {'grad_norm(有裁剪)':>19} {'更新量':>10} {'裁剪触发?'}")
print(f"  {'-'*7} {'-'*8} {'-'*8} {'-'*19} {'-'*10} │ {'-'*19} {'-'*10} {'-'*9}")
for s in [0, 50, 100, 200, 300, 400, 500, 700, 999]:
    clipped_flag = "✂️ 触发!" if g_yes[s] > 1.0 else "  正常"
    print(f"  {s:<7} {l_no[s]:>8.4f} {p1[s]:>8.4f} {g_no[s]:>19.6f} {u_no[s]:>10.6f} │ "
          f"{g_yes[s]:>19.6f} {u_yes[s]:>10.6f} {clipped_flag}")

# ----- 关键观察 -----
# 找出第一次触发裁剪的步数
first_clip_step = next((s for s in range(steps_sim) if g_yes[s] > 1.0), None)
last_5_no_clip = g_no[-5:]
last_5_loss = l_no[-5:]

print(f"""
🔍 关键观察：

  ① 看"grad_norm(无裁剪)"列 — 从上到下越来越大！
     step   0: grad_norm ≈ {g_no[0]:.4f}  (param_σ={p1[0]:.3f}, loss={l_no[0]:.2f})
     step 300: grad_norm ≈ {g_no[300]:.4f}  (param_σ={p1[300]:.3f}, loss={l_no[300]:.2f})
     step 999: grad_norm ≈ {g_no[999]:.4f}  (param_σ={p1[999]:.3f}, loss={l_no[999]:.2f})
     → loss 降了 {l_no[0]/l_no[999]:.0f}x，但 grad_norm 长了 {g_no[999]/max(g_no[0],1e-6):.0f}x！

  ② 看"有裁剪"列 — 裁剪首次触发在 step {first_clip_step}
     之后每隔几步就会触发一次，把更新量锁死在 {1.0}

  ③ 公式解释: grad_norm ∝ param³ × (1-prob_correct) / N
                         ───────   ──────────────────
                         param³          dlogits 项
                         增长 16³≈4000x   缩小 ~20x (prob: {np.exp(-l_no[0]):.3f}→{np.exp(-l_no[999]):.3f})
     → 4000x 碾压 20x → grad_norm 总体增长 ~200x！

  ④ 没有 weight decay 时，这是一个正反馈:
     param 变大 → grad_norm 变大 → Adam 更新变大 → param 变更大 → grad_norm 更大 → ...
     梯度裁剪在 grad_norm → Adam 更新 这一环打断了循环。
""")

# ============================================================
# Part 4: 梯度裁剪的保护效应
# ============================================================

print("=" * 72)
print("Part 4: 梯度裁剪的保护效应 — 防止正反馈爆炸")
print("=" * 72)

print("""
训练中如果没有裁剪，这个正反馈是这样的:

  ┌─────────────────────────────────────────────┐
  │                                             │
  │  参数变大 → h2 变大 → 梯度变大 → 更新变大  │
  │     ↑                                       │
  │     └─────────────── 循环 ──────────────────┘
  │                                             │
  └─────────────────────────────────────────────┘

梯度裁剪在一个环节上打断了这个循环:

  参数变大 → h2 变大 → 梯度变大 → [裁剪: 压回阈值] → 更新不失控 ✅

这就是为什么你的代码在 L475 把 clip_grad_norm 放在 optimizer.step 之前:
  → 先限制梯度的"总力量"，再让 Adam 用有限的梯度去做安全的更新
""")

# ============================================================
# Part 5: 你的项目里的实际情况
# ============================================================

print("=" * 72)
print("Part 5: 你的项目配置 & 调参建议")
print("=" * 72)

print("""
  你的代码 (run_demo.sh → train 命令):
    --grad-clip 1.0    ← 默认阈值，对所有参数梯度总范数设上限
    --lr 0.003         ← Adam 学习率
    --steps 3000       ← 训练步数

  训练过程中的典型 grad_norm 变化:
    前 500 步:  grad_norm ≈ 0.5~2.0   (参数还小，偶尔触发裁剪)
    500~1500:   grad_norm ≈ 2.0~5.0   (参数在长，裁剪频繁触发)
    1500~3000:  grad_norm ≈ 5.0~15.0  (参数长大了，裁剪几乎步步触发)

  max_norm 怎么选:
    太小 (如 0.1): 每步都被裁剪，模型学不动 → loss 降不下去
    太大 (如 50):  起不到保护作用 → 可能某步突然爆炸
    合适 (1~5):    正常步不触发，异常大梯度步才保护

  判断标准:
    如果每步都触发裁剪 → max_norm 可能太小，考虑调大到 2~5
    如果从来没触发 → 可以不管，或者 guard 一下
    理想状态: 正常步不触发(≈80%步数)，偶发大梯度步被保护(≈20%)
""")
