"""
tok_emb 和 pos_emb 的来源 & 为什么是加法

代码对照 mini_transformer_lm.py:
  tok_emb = p["tok_emb"][idx]      # 第156行: 查表
  pos_emb = p["pos_emb"][:steps]   # 第157行: 切片
  x = tok_emb + pos_emb            # 第158行: 加法
"""

import numpy as np

# ============================================================
# 1. 参数初始化（与 _init_params 一致，第117-131行）
# ============================================================
vocab_size = 5     # 词表: A=0, B=1, C=2, D=3, E=4
c = 4              # embed_dim
block_size = 6     # 最大序列长度

rng = np.random.default_rng(42)

tok_emb = rng.normal(0, 0.02, (vocab_size, c))   # (V, c) = (5, 4)
pos_emb = rng.normal(0, 0.02, (block_size, c))   # (S, c) = (6, 4)

print("=" * 60)
print("参数表: tok_emb 和 pos_emb")
print("=" * 60)

print(f"\ntok_emb 形状: {tok_emb.shape}")
print("  行索引 = token id, 每行是一个 token 的 c 维向量")
print("  就像一本字典:")
for i, name in enumerate(["A", "B", "C", "D", "E"]):
    vals = ", ".join([f"{v:+.3f}" for v in tok_emb[i]])
    print(f"    id={i} '{name}': [{vals}]")

print(f"\npos_emb 形状: {pos_emb.shape}")
print("  行索引 = 位置, 每行是该位置的位置向量")
for pos in range(4):
    vals = ", ".join([f"{v:+.3f}" for v in pos_emb[pos]])
    print(f"    位置{pos}: [{vals}]")

# ============================================================
# 2. 查表 & 切片
# ============================================================
idx = np.array([[0, 2, 3, 1]])   # "A C D B", steps=4
batch, steps = idx.shape

tok_emb_result = tok_emb[idx]        # (batch, steps, c) = (1, 4, 4)
pos_emb_result = pos_emb[:steps]     #           (steps, c) = (    4, 4)

print(f"\n{'=' * 60}")
print("查表过程")
print("=" * 60)
print(f"输入 idx = {idx[0].tolist()}  →  即 ['A', 'C', 'D', 'B']")
print()
for i, tid in enumerate(idx[0]):
    print(f"  位置{i}: 去 tok_emb 查第 {tid} 行 → {tok_emb[tid].round(3)}")

print(f"\n{'=' * 60}")
print("tok_emb[idx] 的结果")
print("=" * 60)
print(f"形状: {tok_emb_result.shape}  (batch, steps, c)")
for i in range(steps):
    print(f"  tok_emb 位置{i}: {tok_emb_result[0, i].round(3)}")

print(f"\n{'=' * 60}")
print("pos_emb[:steps] 的结果")
print("=" * 60)
print(f"形状: {pos_emb_result.shape}  (steps, c)")
for i in range(steps):
    print(f"  pos_emb 位置{i}: {pos_emb_result[i].round(3)}")

# ============================================================
# 3. 加法
# ============================================================
x = tok_emb_result + pos_emb_result  # (batch, steps, c)

print(f"\n{'=' * 60}")
print("x = tok_emb + pos_emb   ← 为什么是加法?")
print("=" * 60)

for i in range(steps):
    t = tok_emb_result[0, i].round(3)
    p = pos_emb_result[i].round(3)
    s = x[0, i].round(3)
    print(f"  位置{i}:  [{', '.join([f'{_:+.3f}' for _ in t])}]   ← tok_emb")
    print(f"         + [{', '.join([f'{_:+.3f}' for _ in p])}]   ← pos_emb")
    print(f"         = [{', '.join([f'{_:+.3f}' for _ in s])}]   ← x")
    print()

print(f"{'=' * 60}")
print("为什么是加法而非拼接?")
print("=" * 60)
print("""
  拼接 (concat):
    [tok_emb | pos_emb]  → 维度变成 2c (翻倍)
    后续矩阵 Wq 也要变大: (2c, 2c) → 参数×4, 计算×4

  加法 (add):
    tok_emb + pos_emb  → 维度还是 c (不变)
    后续矩阵 Wq 不变: (c, c)

  加法成立的前提:
    两个向量相加 = "我同时拥有这两份信息"

    位置0, token A:
      tok_emb(A) = [0.006, -0.012, 0.021, 0.005]   ← "我是 A" 的语义
    + pos_emb(0) = [0.025, -0.020, 0.008, 0.027]   ← "我在第0位" 的位置
    ───────────────────────────────────────────────
    x            = [0.031, -0.032, 0.029, 0.032]   ← "我是位置0的A"

  模型学到: tok_emb 的某些维度存语义, pos_emb 的某些维度存位置
  两者在 c 维空间中叠加, 模型通过训练学会分开解读它们.

  Transformer 论文原文就是这么设计的:
  "Since our model contains no recurrence and no convolution,
   in order for the model to make use of the order of the sequence,
   we must inject some information about the relative or absolute
   position of the tokens in the sequence."
                          —— Attention Is All You Need, Sec 3.5
""")
