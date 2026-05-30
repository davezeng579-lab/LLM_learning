"""
理解 Softmax 反向传播公式: dscores = att × (datt - Σ(datt×att))

对照 mini_transformer_lm.py L288:
  dscores = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))

这个公式是 softmax + 上游梯度 的联合反向传播，一步到位。
"""

import numpy as np

def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

# ============================================================
# 1. 设一个小例子：3 个 key 的注意力
# ============================================================
# 场景：位置 2 的 Query 对 3 个 Key 打分
scores = np.array([2.0, 1.0, 0.1])  # 原始分数（对 key0 最感兴趣）
print("=" * 60)
print("场景：一个 Query 对 3 个 Key 的原始分数")
print("=" * 60)
print(f"scores = {scores}")
print(f"  → 模型觉得 key0 最相关 (2.0), key1 次之 (1.0), key2 最不相关 (0.1)")

# ============================================================
# 2. Softmax → attention 权重
# ============================================================
att = softmax(scores)
print(f"\nsoftmax 后: att = {att.round(4)}")
print(f"  sum(att) = {att.sum():.4f}  ← 概率分布, 和为 1")

# ============================================================
# 3. datt: 上游传回来的梯度（loss 对 att 的梯度）
# ============================================================
# 假设 loss 想让 att 分布更均匀（减少对 key0 的关注）
datt = np.array([-0.5, 0.3, 0.2])
print(f"\n上游梯度 datt = {datt}")
print(f"  → loss 希望: 减少对 key0 的关注(-0.5), 增加 key1(0.3) 和 key2(0.2)")

# ============================================================
# 4. 公式推导（两步法 vs 一步法）
# ============================================================
print(f"\n{'=' * 60}")
print("方法A：两步法（先求 softmax 雅可比，再乘 datt）")
print("=" * 60)

# Softmax 的雅可比矩阵: ∂att_i / ∂scores_j = att_i * (δ_ij - att_j)
# 其中 δ_ij = 1 当 i=j, 否则 0
n = len(scores)
jac = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        delta = 1.0 if i == j else 0.0
        jac[i, j] = att[i] * (delta - att[j])

print("雅可比矩阵 (∂att_i/∂scores_j):")
print(f"          j=0(s₀)   j=1(s₁)   j=2(s₂)")
for i in range(n):
    print(f"  i={i}(a{i})  {jac[i, 0]:+.4f}    {jac[i, 1]:+.4f}    {jac[i, 2]:+.4f}")

# dscores = jac @ datt (转置，因为雅可比定义是 ∂att/∂scores)
dscores_two_step = jac.T @ datt
print(f"\ndscores = Jᵀ @ datt = {dscores_two_step.round(4)}")

print(f"\n{'=' * 60}")
print("方法B：一步法（代码中的公式）")
print("=" * 60)

# dscores = att * (datt - Σ(datt * att))
weighted_sum = np.sum(datt * att)  # 标量，datt 按 att 加权的总和
print(f"Σ(datt × att) = {weighted_sum:.4f}")
print(f"  datt * att = {datt * att}")
print(f"  求和 = {weighted_sum:.4f}")

inside = datt - weighted_sum  # 每个 datt[i] 减去加权和
print(f"\ndatt - Σ(datt×att) = {inside.round(4)}")

dscores_one_step = att * inside
print(f"\ndscores = att × (datt - Σ(datt×att))")
for i in range(n):
    print(f"  dscores[{i}] = {att[i]:.4f} × {inside[i]:+.4f} = {dscores_one_step[i]:+.4f}")

print(f"\ndscores = {dscores_one_step.round(4)}")

# ============================================================
# 5. 验证：两步法 vs 一步法
# ============================================================
print(f"\n{'=' * 60}")
print("验证：两步法 vs 一步法")
print("=" * 60)
diff = np.abs(dscores_two_step - dscores_one_step).max()
print(f"最大差异 = {diff:.2e}")
print(f"状态: {'✅ 完全一致!' if diff < 1e-10 else '❌ 不一致!'}")

# ============================================================
# 6. 与代码中的使用对应
# ============================================================
print(f"\n{'=' * 60}")
print("在 mini_transformer_lm.py 中的实际使用")
print("=" * 60)
print("""
# L288: 对 attention weights 的 softmax 做反向
dscores = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))

# L289: 乘上 mask（未来位置的 dscores 清零）
dscores *= cache["mask"][None, :, :]

# 然后 dscores 继续回传给 Q 和 K:
dq = dscores @ k * scale   # Q 的梯度
dk = dscoresᵀ @ q * scale  # K 的梯度
""")

# ============================================================
# 7. 直观理解公式的含义
# ============================================================
print(f"{'=' * 60}")
print("直观理解")
print("=" * 60)
print(f"""
公式: dscores[i] = att[i] × (datt[i] - Σⱼ(datt[j] × att[j]))
                            ──────   ───────────────────────
                            att[i]    datt 的加权平均

理解:
  1. att[i] 因子：softmax 输出值越小，梯度越弱
     → 不相关的 key 被"压得更低"

  2. datt[i] - 加权平均：
     → 如果 datt[i] 高于平均 → dscores[i] > 0 → 增大 scores[i]
     → 如果 datt[i] 低于平均 → dscores[i] < 0 → 减小 scores[i]
     → "相对于平均，我是否应该获得更多关注？"

  3. 所有 dscores 的和总是 0:
     dscores.sum() = {dscores_one_step.sum():.10f}
     → softmax 输出之和恒为 1，所以梯度互相抵消
""")
