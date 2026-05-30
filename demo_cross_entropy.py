"""
直观演示 cross_entropy_with_grad 的行为
用一个小例子：batch=1, 序列长度=3, 词表大小=5
"""

import numpy as np

# ============================================================
# 1. 复用 cross_entropy_with_grad（与 mini_transformer_lm.py 完全一致）
# ============================================================
def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

def cross_entropy_with_grad(logits, targets):
    """Return mean cross-entropy loss and d(loss)/d(logits)."""
    batch, steps, vocab_size = logits.shape
    flat_logits = logits.reshape(batch * steps, vocab_size)
    flat_targets = targets.reshape(batch * steps)

    probs = softmax(flat_logits, axis=-1)
    picked = probs[np.arange(flat_targets.size), flat_targets]
    loss = -float(np.mean(np.log(picked + 1e-12)))

    dlogits = probs
    dlogits[np.arange(flat_targets.size), flat_targets] -= 1.0
    dlogits /= flat_targets.size
    return loss, dlogits.reshape(batch, steps, vocab_size)


# ============================================================
# 2. 构造一个小例子
# ============================================================
# 场景：模型要预测 3 个位置的字符，词表共 5 个 token
#   token 0: A    token 1: B    token 2: C    token 3: D    token 4: E
#   正确答案是:  B (位置0)    D (位置1)    A (位置2)

batch_size = 1
seq_len = 3
vocab_size = 5

# 模型的原始输出 logits（未归一化，越大越倾向该 token）
logits = np.array([[
    [0.1,  2.0,  0.5,  0.3,  0.1],   # 位置0: token 1(B) 的 2.0 最高
    [0.2,  0.1,  0.3,  3.0,  0.4],   # 位置1: token 3(D) 的 3.0 最高
    [1.5,  0.5,  0.8,  0.2,  0.1],   # 位置2: token 0(A) 的 1.5 最高
]], dtype=np.float64)

# 正确答案
targets = np.array([[1, 3, 0]], dtype=np.int64)  # B, D, A

print("=" * 65)
print("输入数据")
print("=" * 65)
print(f"logits 形状: {logits.shape}  (batch, seq_len, vocab_size)")
print(f"\nlogits (模型原始输出):")
token_names = ["A", "B", "C", "D", "E"]
for pos in range(seq_len):
    print(f"  位置{pos}: ", end="")
    for v in range(vocab_size):
        print(f"{token_names[v]}={logits[0, pos, v]:.1f}  ", end="")
    print()
print(f"\ntargets (正确答案的 token id): {targets[0].tolist()}")
print(f"  → 即字符: {[token_names[t] for t in targets[0]]}")

# ============================================================
# 3. 计算 loss 和梯度
# ============================================================
loss, grad = cross_entropy_with_grad(logits, targets)

print(f"\n{'=' * 65}")
print(f"计算结果")
print(f"{'=' * 65}")
print(f"交叉熵损失 (loss): {loss:.4f}")

print(f"\n梯度 d(loss)/d(logits) 形状: {grad.shape}")
for pos in range(seq_len):
    print(f"\n  位置{pos} 的梯度:")
    for v in range(vocab_size):
        marker = " ← 正确答案" if v == targets[0, pos] else ""
        print(f"    token {token_names[v]}: {grad[0, pos, v]:+.4f}{marker}")

# ============================================================
# 4. 解读
# ============================================================
print(f"\n{'=' * 65}")
print(f"解读")
print(f"{'=' * 65}")
print(f"""
🔹 损失值 loss = {loss:.4f}
   → 模型预测还不错（logits 最高的基本都对），所以 loss 较小
   → 如果模型完全瞎猜，loss ≈ -ln(1/5) ≈ 1.609

🔹 梯度含义：
   - 正确答案位置的梯度 < 0（负数）→ 梯度下降会增大该 logit
   - 错误答案位置的梯度 > 0（正数）→ 梯度下降会减小这些 logit
   - 梯度绝对值和 = 正确答案位置梯度的绝对值（梯度和为 0）

🔹 以位置0为例（正确答案是 B, token_id=1）:
   - B 的梯度: {grad[0,0,1]:+.4f}  ← 负值, 告诉模型"增大 B 的 logit"
   - 其他 token 梯度为正，告诉模型"减小它们"

🔹 这就是为什么 dlogits = (probs - one_hot(target)) / N
   是 softmax + cross_entropy 联合求导的经典简化！
""")

# ============================================================
# 5. 对比：模型预测很准 vs 预测很差的 loss
# ============================================================
print(f"{'=' * 65}")
print(f"对比：预测准确度对 loss 的影响")
print(f"{'=' * 65}")

# 场景A: 模型非常自信且正确
logits_good = np.array([[[0.0, 5.0, 0.0, 0.0, 0.0]]])  # 位置0, 正确答案是 B(id=1)
target_good = np.array([[1]])
loss_good, _ = cross_entropy_with_grad(logits_good, target_good)

# 场景B: 模型非常自信但错误
logits_bad = np.array([[[10.0, 0.0, 0.0, 0.0, 0.0]]])  # 坚信是 A(id=0)
target_bad = np.array([[1]])  # 但正确答案是 B
loss_bad, _ = cross_entropy_with_grad(logits_bad, target_bad)

# 场景C: 模型完全不确定（均匀分布）
logits_unsure = np.array([[[0.0, 0.0, 0.0, 0.0, 0.0]]])
target_unsure = np.array([[1]])
loss_unsure, _ = cross_entropy_with_grad(logits_unsure, target_unsure)

print(f"""
  模型自信且正确 (logit_B=5):     loss = {loss_good:.4f}  ← 很低
  模型自信但错误 (logit_A=10):    loss = {loss_bad:.4f}  ← 很高！惩罚严重
  模型完全不确定 (全0 logits):     loss = {loss_unsure:.4f}  ← 中等

  → 交叉熵对"自信的错误"惩罚最重，这正是我们需要的！
""")
