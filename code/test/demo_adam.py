#!/usr/bin/env python3
"""
Adam 优化器实验：对比 SGD / Momentum / RMSprop / Adam

在「各向异性 + 随机梯度噪声」的损失曲面上（模拟真实深度学习），
四种优化器从同一点出发，观察收敛路径和速度差异。

两大核心困难:
  1. 各向异性: w₂ 方向的梯度是 w₁ 的 100 倍 → 同一个 lr 无法兼顾
  2. 梯度噪声: mini-batch 带来的随机扰动 → 纯自适应不够，需要惯性

对应核心代码: mini_transformer_lm.py L378-L396 (Adam 类)
"""

import numpy as np

# ============================================================
# 1. 损失曲面 + 噪声梯度（模拟 mini-batch 训练）
# ============================================================
# f(w₁, w₂) = w₁² + 100·w₂²   最优解: (0, 0)
# 真实梯度: [2w₁, 200w₂]
# 噪声梯度: 真实梯度 + N(0, σ²)  ← 模拟 mini-batch 的随机性

def loss_fn(w):
    return w[0]**2 + 100 * w[1]**2

def noisy_grad_fn(w, noise_std, rng):
    true_grad = np.array([2 * w[0], 200 * w[1]], dtype=np.float64)
    noise = rng.normal(0, noise_std, size=2)
    return true_grad + noise

start = np.array([3.0, 3.0], dtype=np.float64)
noise_std = 8.0   # 梯度噪声标准差（真实梯度 ≈6~600，噪声适中）

print("=" * 72)
print("Adam 优化器实验：各向异性 + 梯度噪声下的四种优化器对比")
print("=" * 72)
print(f"""
损失函数: f(w₁, w₂) = w₁² + 100·w₂²
起点: w = (3.0, 3.0), f = {loss_fn(start):.1f}
梯度噪声: N(0, {noise_std}²) — 模拟 mini-batch 随机梯度

两大困难叠加:
  困难① 各向异性: ∂f/∂w₁≈6, ∂f/∂w₂≈600 → w₂ 比 w₁ 陡 100 倍
  困难② 随机噪声: 每次梯度加 N(0,8²)  → 方向不稳定，走"之"字形

这对 SGD 是双重打击:
  - 大 lr → w₂ 震荡炸穿 + 噪声让震荡更剧烈
  - 小 lr → w₁ 走不动 + 噪声让方向摇摆不定
""")

# ============================================================
# 2. 优化器实现（与核心代码 L378-L396 一致）
# ============================================================

def run_sgd(grad_fn, lr, steps, start, noise_std, rng):
    w = start.copy(); losses = [loss_fn(w)]
    for _ in range(steps):
        w -= lr * grad_fn(w, noise_std, rng)
        losses.append(loss_fn(w))
    return np.array(losses)

def run_momentum(grad_fn, lr, beta, steps, start, noise_std, rng):
    w = start.copy(); m = np.zeros(2, dtype=np.float64); losses = [loss_fn(w)]
    for _ in range(steps):
        m = beta * m + grad_fn(w, noise_std, rng)
        w -= lr * m
        losses.append(loss_fn(w))
    return np.array(losses)

def run_rmsprop(grad_fn, lr, beta, steps, start, noise_std, rng):
    w = start.copy(); v = np.zeros(2, dtype=np.float64); eps = 1e-8
    losses = [loss_fn(w)]
    for _ in range(steps):
        g = grad_fn(w, noise_std, rng)
        v = beta * v + (1 - beta) * (g * g)
        w -= lr * g / (np.sqrt(v) + eps)
        losses.append(loss_fn(w))
    return np.array(losses)

def run_adam(grad_fn, lr, beta1, beta2, steps, start, noise_std, rng):
    w = start.copy()
    m = np.zeros(2, dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    eps = 1e-8
    losses, debug = [loss_fn(w)], []
    for t in range(1, steps + 1):
        g = grad_fn(w, noise_std, rng)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        losses.append(loss_fn(w))
        if t <= 3:
            debug.append({'t': t, 'g': g.copy(), 'm': m.copy(), 'v': v.copy(),
                          'm_hat': m_hat.copy(), 'v_hat': v_hat.copy()})
    return np.array(losses), debug

# ============================================================
# 3. 运行对比（固定随机种子确保公平比较）
# ============================================================

steps = 50
seed = 42
base_rng = np.random.default_rng(seed)

# 每个优化器用自己的 RNG 实例，但种子相同 → 梯度噪声序列相同
loss_sgd_big   = run_sgd(noisy_grad_fn, lr=0.012, steps=steps,
                         start=start, noise_std=noise_std,
                         rng=np.random.default_rng(seed))
loss_sgd_small = run_sgd(noisy_grad_fn, lr=0.0005, steps=steps,
                         start=start, noise_std=noise_std,
                         rng=np.random.default_rng(seed))
loss_mom = run_momentum(noisy_grad_fn, lr=0.008, beta=0.9, steps=steps,
                        start=start, noise_std=noise_std,
                        rng=np.random.default_rng(seed))
loss_rms = run_rmsprop(noisy_grad_fn, lr=0.3, beta=0.999, steps=steps,
                       start=start, noise_std=noise_std,
                       rng=np.random.default_rng(seed))
loss_adm, adm_debug = run_adam(noisy_grad_fn, lr=0.15, beta1=0.9, beta2=0.999,
                               steps=steps, start=start, noise_std=noise_std,
                               rng=np.random.default_rng(seed))

# ============================================================
# 4. 逐步骤追踪 Adam 内部状态（前 3 步）
# ============================================================

print("=" * 72)
print("🔍 Adam 内部状态追踪：前 3 步的 m、v、m̂、v̂ 逐变量解析")
print("=" * 72)
print("lr=0.15  β₁=0.9  β₂=0.999  ε=1e-8  梯度噪声 N(0,8²)\n")

hdr = "{:<6s} │ {:>10s} {:>10s} │ {:>10s} {:>10s} │ {:>10s} {:>10s} │ {:>10s} {:>10s} │ {:>16s} {:>16s}"
print(hdr.format("Step", "g₁", "g₂", "m₁", "m₂", "v₁", "v₂", "m̂₁", "m̂₂", "实际更新₁", "实际更新₂"))
print("-" * 120)

for d in adm_debug:
    t = d['t']
    g, m, v, mh, vh = d['g'], d['m'], d['v'], d['m_hat'], d['v_hat']
    update = 0.15 * mh / (np.sqrt(vh) + 1e-8)
    print(hdr.format(
        f"t={t}",
        f"{g[0]:+.3f}", f"{g[1]:+.1f}",
        f"{m[0]:+.3f}", f"{m[1]:+.2f}",
        f"{v[0]:+.4f}", f"{v[1]:+.2f}",
        f"{mh[0]:+.3f}", f"{mh[1]:+.2f}",
        f"{update[0]:+.4f}", f"{update[1]:+.4f}"))

print()
for d in adm_debug:
    t = d['t']
    vh = d['v_hat']
    bc1, bc2 = 1 - 0.9**t, 1 - 0.999**t
    print(f"  t={t}: 偏差校正 1-β₁ᵗ={bc1:.3f}, 1-β₂ᵗ={bc2:.4f}  "
          f"| v̂=({vh[0]:.2f}, {vh[1]:.2f})  "
          f"| √v̂₂/√v̂₁={np.sqrt(vh[1]/vh[0]):.1f}× → w₂ 自动降速 {np.sqrt(vh[1]/vh[0]):.0f} 倍")

print(f"""
💡 逐变量解析（对照代码 L392-L396）:

  m = β₁·m + (1-β₁)·g         ← 一阶矩（梯度方向的指数移动平均）
  → m 记住"大致往哪走"，噪声在平均中被抹平 ✨

  v = β₂·v + (1-β₂)·g²        ← 二阶矩（梯度大小的指数移动平均）
  → v 记住"每个参数有多陡"，w₂ 的 v 是 w₁ 的上万倍

  m̂ = m / (1-β₁ᵗ)             ← 偏差校正（t 小时修正 m 的低估）
  → t=1 时 m 只有应有值的 10%，除以 0.1 恢复量级

  更新 = lr × m̂ / (√v̂ + ε)    ← 方向信号 ÷ 自适应缩放
  → 分子(m̂): 去哪？  分母(√v̂): 走多大步？

  最终效果: w₁ 和 w₂ 的更新量接近一致，尽管原始梯度相差 100 倍
""")

# ============================================================
# 5. 收敛对比表
# ============================================================

print("=" * 72)
print(f"📊 收敛结果对比（{steps} 步后，含梯度噪声 σ={noise_std}）")
print("=" * 72)

configs = [
    ("SGD (lr=0.012)",     loss_sgd_big,   "🔴 大 lr → w₂ 方向爆炸 + 噪声放大震荡"),
    ("SGD (lr=0.0005)",    loss_sgd_small, "🟠 小 lr → w₁ 走不动，噪声让方向摇摆"),
    ("Momentum β=0.9",     loss_mom,       "🟡 惯性抹平噪声，但不治各向异性"),
    ("RMSprop β=0.999",    loss_rms,       "🟢 自适应治各向异性，但无惯性→噪声抖动"),
    ("Adam β₁=0.9 β₂=0.999", loss_adm,     "🔵 惯性+自适应 → 两项困难都解决"),
]

print(f"  {'优化器':<32} {'初始 f':>8} {'最终 f':>10}  {'问题'}")
print(f"  {'-'*32} {'-'*8} {'-'*10}  {'-'*34}")
for name, losses, note in configs:
    final = losses[-1]
    if final > 1e10:
        final_str = "💥 爆炸"
    else:
        final_str = f"{final:>10.4f}"
    print(f"  {name:<32} {losses[0]:>8.1f} {final_str}  {note}")

# ============================================================
# 6. Loss 下降曲线
# ============================================================

print(f"\n{'=' * 72}")
print("📈 Loss 下降曲线（每 5 步采样）")
print("=" * 72)

names = ["SGD(大)", "SGD(小)", "Momentum", "RMSprop ", "Adam   "]
all_losses = [loss_sgd_big, loss_sgd_small, loss_mom, loss_rms, loss_adm]

header = f"  {'Step':<6}"
for n in names:
    header += f" {n:>9}"
print(header)
print("  " + "-" * 55)

for s in [0, 5, 10, 15, 20, 30, 40, 50]:
    row = f"  {s:<6}"
    for losses in all_losses:
        val = losses[s]
        if val > 1e8:
            row += f" {'💥':>9}"
        else:
            row += f" {val:>9.2f}"
    print(row)

# ============================================================
# 7. 超参数直觉
# ============================================================

print(f"""
{'=' * 72}
🎛️  超参数直觉（对照代码 mini_transformer_lm.py L387-L388）
{'=' * 72}

  β₁ = 0.9   记忆窗口 ≈ 1/(1-0.9) = 10 步
             → m 是"过去 10 步梯度方向的指数加权平均"
             → 噪声梯度中，10 步平均 → 方向稳定

  β₂ = 0.999 记忆窗口 ≈ 1/(1-0.999) = 1000 步
             → v 是"过去 1000 步梯度平方的指数加权平均"
             → 长期记住每个参数的陡峭程度 → 自适应步长稳定

  偏差校正   m̂ = m/(1-β₁ᵗ),  v̂ = v/(1-β₂ᵗ)
             → m₀ = v₀ = 0，早期会被低估，校正后恢复到真实量级
             → t 增大后 βᵗ→0，校正因子→1，自动退场

  lr = 0.003 → 你的项目默认值。Adam 对 lr 不敏感（因为自适应）。
             → 常见范围: 0.01 ~ 0.0001

四句话对比:
  SGD      = w -= lr × g                    （一刀切，对各向异性毫无办法）
  Momentum = w -= lr × EMA(g)               （加惯性，抹平噪声但不管陡峭度）
  RMSprop  = w -= lr × g / √EMA(g²)         （自适应步长，但方向仍受噪声影响）
  Adam     = w -= lr × EMA(g) / √EMA(g²)    （惯性 + 自适应 → 双重保险）
""")
