"""
dlogits 直观理解：梯度的"第一推动力"

dlogits = ∂loss / ∂logits = (prob - one_hot) / N

它是 loss 回传的第一个梯度，后续所有参数的梯度都由它推导出来。
"""

import numpy as np

def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

# ============================================================
# 1. 场景: 词表 5 个 token (A,B,C,D,E)，正确答案是 B
# ============================================================
vocab_size = 5
logits = np.array([2.0, 0.5, 0.3, 0.1, 0.1])  # 模型预测 B 的分数最高
target = 1  # 正确答案是 B (id=1)

probs = softmax(logits)
loss = -np.log(probs[target] + 1e-12)

print("=" * 65)
print("dlogits = (softmax(logits) - one_hot(target)) / N")
print("=" * 65)
print(f"\nlogits (模型原始输出): {logits}")
print(f"正确答案: token id={target} (B)")
print()

# ============================================================
# 2. 逐步手算
# ============================================================
print("Step 1: softmax → 概率分布")
print("-" * 40)
for i, name in enumerate("ABCDE"):
    marker = " ← 正确答案" if i == target else ""
    print(f"  token {name}: prob = {probs[i]:.4f}{marker}")
print(f"  sum(prob) = {probs.sum():.4f}")

print(f"\nStep 2: 构建 one_hot 向量 (正确答案位置=1, 其余=0)")
one_hot = np.zeros(vocab_size)
one_hot[target] = 1.0
print(f"  one_hot = {one_hot}")

print(f"\nStep 3: probs - one_hot")
diff = probs - one_hot
for i, name in enumerate("ABCDE"):
    print(f"  token {name}: {probs[i]:.4f} - {one_hot[i]} = {diff[i]:+.4f}")

print(f"\nStep 4: dlogits = (probs - one_hot) / N   (这里 N=1)")
dlogits = diff / 1.0
for i, name in enumerate("ABCDE"):
    print(f"  dlogits[{i}] = {dlogits[i]:+.4f}")

# ============================================================
# 3. dlogits 的含义
# ============================================================
print(f"\n{'=' * 65}")
print("dlogits 告诉模型：「每个 logit 应该增大还是减小」")
print("=" * 65)
for i, name in enumerate("ABCDE"):
    direction = "增大 ↑" if dlogits[i] < 0 else "减小 ↓"
    print(f"  token {name}: dlogits={dlogits[i]:+.4f} → {direction} logit[{i}]")
print(f"""
  规则:
    正确答案 (B): dlogits < 0 → 用梯度下降时 logit 会增大 → 概率变高
    错误答案 (A,C,D,E): dlogits > 0 → 用梯度下降时 logit 会减小 → 概率变低

  这就是"反向传播的起点"——所有参数的梯度都由 dlogits 通过链式法则推出:
    dlogits → 经过 Wlm → dh2 → 经过残差 → dh → 经过 Attention/FFN → ... → tok_emb
""")

# ============================================================
# 4. 直观理解: 大小关系
# ============================================================
print(f"{'=' * 65}")
print("直观理解 dlogits 的大小")
print("=" * 65)

# 场景A: 模型很自信且正确
logits_A = np.array([1.0, 10.0, 1.0, 1.0, 1.0])  # B=10 遥遥领先
probs_A = softmax(logits_A)
dlogits_A = probs_A.copy()
dlogits_A[target] -= 1.0
print(f"\n  场景A: 模型自信且正确 (logit_B=10)")
print(f"    probs = {[f'{p:.6f}' for p in probs_A]}")
print(f"    dlogits_B (正确答案) = {dlogits_A[target]:+.6f}  ← 几乎为0!")
print(f"    含义: 已经很好了, 不需要大改")

# 场景B: 模型很自信但错误
logits_B = np.array([10.0, 1.0, 1.0, 1.0, 1.0])  # A=10 非常高
probs_B = softmax(logits_B)
dlogits_B = probs_B.copy()
dlogits_B[target] -= 1.0
print(f"\n  场景B: 模型自信但错误 (logit_A=10, 正确答案是B)")
print(f"    probs = {[f'{p:.6f}' for p in probs_B]}")
print(f"    dlogits_A (错误自信) = {dlogits_B[0]:+.6f}  ← 正数很大! 狠狠惩罚")
print(f"    dlogits_B (正确答案) = {dlogits_B[target]:+.6f}  ← 负数很大! 强烈纠错")
print(f"    含义: 大梯度驱动大更新")

# 场景C: 模型完全不确定
logits_C = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
probs_C = softmax(logits_C)
dlogits_C = probs_C.copy()
dlogits_C[target] -= 1.0
print(f"\n  场景C: 模型完全不确定 (全0)")
print(f"    probs = {[f'{p:.6f}' for p in probs_C]}")
print(f"    dlogits_B = {dlogits_C[target]:+.6f}  ← 中等负值")
print(f"    含义: 中等梯度, 温和引导")
