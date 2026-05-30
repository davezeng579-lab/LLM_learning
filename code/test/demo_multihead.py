#!/usr/bin/env python3
"""
Multi-Head Attention 实验：把一个大 Attention 切成 h 个小 Attention

核心直觉: Multi-Head 不是魔法，它是"分头行动"——
  把 embed_dim 切成 num_heads 份，每份独立做 Attention，
  最后拼回来。参数量和计算量与单头完全相同。

对应核心代码: mini_transformer_lm.py L164-L194 (单头 Attention，本 Demo 的对比基线)
"""

import numpy as np
import math

def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

rng = np.random.default_rng(42)

# ============================================================
# 0. 共享配置
# ============================================================
batch, steps = 1, 8        # 1 句话，8 个 token
embed_dim = 128             # 你的代码默认值
num_heads = 4               # 拆成 4 个头
d_head = embed_dim // num_heads  # 128/4 = 32

# 模拟一句话： "用户U1001购买了商品P5003因为性价比"
sentence = ["用户", "U1001", "购买", "了", "商品", "P5003", "因为", "性价比"]

print("=" * 72)
print("Multi-Head Attention: 单头 vs 4头 全流程对比")
print("=" * 72)
print(f"""
配置: batch={batch}, steps={steps}, embed_dim={embed_dim}, num_heads={num_heads}
输入: {" ".join(sentence)}
每个 token 是一个 {embed_dim} 维向量

核心公式: d_model = d_head × num_heads
          {embed_dim} = {d_head} × {num_heads}
""")

# ============================================================
# 1. 构造输入 x
# ============================================================
x = rng.normal(0, 0.1, size=(batch, steps, embed_dim)).astype(np.float64)

print("━" * 72)
print("Part 1: 单头 Attention（你当前的代码 L164-L194）")
print("━" * 72)

# 单头: 每个投影矩阵 (embed_dim × embed_dim) = (128 × 128)
Wq_single = rng.normal(0, 1/math.sqrt(embed_dim), size=(embed_dim, embed_dim))
Wk_single = rng.normal(0, 1/math.sqrt(embed_dim), size=(embed_dim, embed_dim))
Wv_single = rng.normal(0, 1/math.sqrt(embed_dim), size=(embed_dim, embed_dim))
Wo_single = rng.normal(0, 1/math.sqrt(embed_dim), size=(embed_dim, embed_dim))

q_s = x @ Wq_single   # (1, 8, 128)
k_s = x @ Wk_single
v_s = x @ Wv_single

scores_s = q_s @ np.swapaxes(k_s, -1, -2) / math.sqrt(embed_dim)  # (1, 8, 8)
mask = np.tril(np.ones((steps, steps), dtype=bool))
masked_s = np.where(mask[None, :, :], scores_s, -1e9)
att_s = softmax(masked_s, axis=-1)
out_s = att_s @ v_s
proj_s = out_s @ Wo_single

single_params = 4 * embed_dim * embed_dim  # Wq+Wk+Wv+Wo

print(f"""
  投影: x(1,8,128) @ Wq(128,128) → Q(1,8,128)
  注意力: scores = Q @ K^T / √128 → shape (1,8,8)
  输出: att @ V → att_out(1,8,128)
  最终: att_out @ Wo → proj(1,8,128)

  参数量: 4 × {embed_dim}×{embed_dim} = {single_params:,}

  注意力矩阵 (8×8, 每个格子代表一个 token 对另一个 token 的注意力):
""")

# 打印注意力矩阵
print("      ", end="")
for tok in sentence:
    print(f"{tok:^6}", end="")
print("\n" + "      " + "─" * 48)
for i, tok_i in enumerate(sentence):
    print(f"  {tok_i:<4}", end="")
    for j in range(steps):
        if j <= i:
            val = att_s[0, i, j]
            bar = "█" * max(1, int(val * 30))
            print(f" {bar:<5}", end="")
        else:
            print(f" {'  ╳':<5}", end="")
    print()

print(f"""
  单头的问题:
    只有 1 个注意力矩阵 → 所有模式（语法、指代、语义、位置）
    都混在一起，互相竞争这 128 维的注意力空间
""")

# ============================================================
# Part 2: Multi-Head Attention
# ============================================================

print("━" * 72)
print("Part 2: Multi-Head Attention (4 头，d_head=32)")
print("━" * 72)

# 每个头有自己的 Wq_i, Wk_i, Wv_i，形状 (embed_dim × d_head) = (128 × 32)
Wq_mh = rng.normal(0, 1/math.sqrt(d_head), size=(num_heads, embed_dim, d_head))
Wk_mh = rng.normal(0, 1/math.sqrt(d_head), size=(num_heads, embed_dim, d_head))
Wv_mh = rng.normal(0, 1/math.sqrt(d_head), size=(num_heads, embed_dim, d_head))
Wo_mh = rng.normal(0, 1/math.sqrt(embed_dim), size=(embed_dim, embed_dim))

head_outputs = []
head_atts = []

for h in range(num_heads):
    q_h = x @ Wq_mh[h]   # (1, 8, 32)  ← 注意: 只投到 32 维!
    k_h = x @ Wk_mh[h]
    v_h = x @ Wv_mh[h]

    scores_h = q_h @ np.swapaxes(k_h, -1, -2) / math.sqrt(d_head)
    masked_h = np.where(mask[None, :, :], scores_h, -1e9)
    att_h = softmax(masked_h, axis=-1)
    out_h = att_h @ v_h   # (1, 8, 32)

    head_outputs.append(out_h)
    head_atts.append(att_h)

# 拼接 4 个头: (1, 8, 32) × 4 → (1, 8, 128)
multi_head_out = np.concatenate(head_outputs, axis=-1)  # (1, 8, 128)
proj_mh = multi_head_out @ Wo_mh

mh_params = num_heads * 3 * embed_dim * d_head + embed_dim * embed_dim
#         = 4 × 3 × 128 × 32 + 128 × 128
#         = 49,152 + 16,384 = 65,536

# 模拟: 给 4 个头分配不同的"角色"来解释它们的注意力差异
head_roles = [
    "语法结构: 关注主谓宾、修饰关系",
    "实体指代: 关注人名/商品ID/代词消解",
    "语义相似: 关注同义/反义/语义场",
    "局部窗口: 关注前后邻接 token",
]

print(f"""
  每个头独立投影:
    x(1,8,128) @ Wq_h(128,32) → Q_h(1,8,32)    ← 只投到 32 维!
    然后每个头独立做 Attention (在自己的 32 维子空间里)

  最后拼接:
    [out_0(1,8,32) | out_1(1,8,32) | out_2(1,8,32) | out_3(1,8,32)]
    → concat → multi_head_out(1,8,128)  ← 恢复 128 维

  参数量: {num_heads} × 3 × {embed_dim} × {d_head}  +  {embed_dim} × {embed_dim}
        = {num_heads*3*embed_dim*d_head:,}  +  {embed_dim*embed_dim:,}
        = {mh_params:,}
  单头参数量: {single_params:,}
  → 完全相同！✅
""")

# ============================================================
# 3. 并排对比 4 个头的注意力矩阵
# ============================================================

print("━" * 72)
print("Part 3: 4 个头的注意力矩阵（模拟学习后的不同模式）")
print("━" * 72)

# 为了让演示更直观，手动构造 4 种不同的注意力模式
def make_att_pattern(pattern_type):
    """构造 8×8 的模拟注意力矩阵，展示不同头关注的东西"""
    att = np.zeros((steps, steps))

    if pattern_type == "syntax":    # 语法: 关注句法相关的 token
        # "购买"关注"用户"和"商品", "因为"关注"购买"
        rules = {2: [0, 4], 3: [2], 4: [2], 6: [2], 7: [6]}
        for dst, srcs in rules.items():
            total = len(srcs) + 1
            for s in srcs:
                att[dst, s] = 0.4 / len(srcs)
            att[dst, dst] = 0.6

    elif pattern_type == "entity":   # 实体: 关注 ID、代词消解
        # "U1001"关注"用户", "P5003"关注"商品", "它"关注最近的名词
        rules = {1: [0], 5: [4]}
        for dst, srcs in rules.items():
            for s in srcs:
                att[dst, s] = 0.7 / len(srcs)
            att[dst, dst] = 0.3

    elif pattern_type == "semantic": # 语义: 关注意思相近的
        # "购买"和"性价比"语义相关
        rules = {2: [7], 7: [2]}
        for dst, srcs in rules.items():
            for s in srcs:
                att[dst, s] = 0.6
            att[dst, dst] = 0.4

    elif pattern_type == "local":    # 局部: 主要看前一个 token
        for i in range(steps):
            if i > 0:
                att[i, i-1] = 0.5
            att[i, i] = 0.5

    # 对过去的位置做 softmax 归一化
    for i in range(steps):
        row = att[i, :i+1]
        if row.sum() > 0:
            att[i, :i+1] = row / row.sum()
        else:
            att[i, i] = 1.0

    return att

patterns = ["syntax", "entity", "semantic", "local"]
head_names = ["语法结构", "实体指代", "语义相似", "局部窗口"]

# 过滤掉与未来位置的关系（causal mask）
print("  (灰色 ╳ = 未来 token，不能看；▓ 越深 = 注意力越强)\n")

for h_idx, (pname, hname) in enumerate(zip(patterns, head_names)):
    att = make_att_pattern(pname)

    # 找到每行最关注的 token（排除自己）
    highlights = []
    for i in range(steps):
        if i == 0:
            highlights.append("")
            continue
        row = att[i, :i]  # 只看过往
        if row.max() > 0.25:
            top_j = int(np.argmax(row))
            highlights.append(f"→{sentence[top_j]}")
        else:
            highlights.append("")

    print(f"  Head {h_idx}: {hname} ({head_roles[h_idx]})")
    print("     ", end="")
    for tok in sentence:
        print(f" {tok:^5}", end="")
    print()
    for i, tok_i in enumerate(sentence):
        print(f"  {tok_i:<4}", end="")
        for j in range(steps):
            if j > i:
                print(f"  ╳  ", end="")
            else:
                val = att[i, j]
                if val > 0.4:
                    c = "█"
                elif val > 0.2:
                    c = "▓"
                elif val > 0.05:
                    c = "▒"
                else:
                    c = "░"
                print(f" {c*3} ", end="")
        if highlights[i]:
            print(f" {highlights[i]}", end="")
        print()
    print()

# ============================================================
# 4. 维度对照
# ============================================================

print("━" * 72)
print("Part 4: 维度变化对照（单头 vs 4头）")
print("━" * 72)

print(f"""
  每个 token 的 {embed_dim} 维向量 → 分给 {num_heads} 个头, 每头 {d_head} 维:

  单头 Attention:
    Q,K,V 维度: {embed_dim}
    scores 矩阵: ({steps}, {steps}) = ({steps}×{steps})
    每个 token 只能产生 1 种注意力模式（{embed_dim} 维决定了一切）

  4头 Attention:
    Q,K,V 维度: {d_head} (每头)
    scores 矩阵: 4 个 ({steps}, {steps}) = 4×({steps}×{steps})
    每个 token 产生 4 种注意力模式（每头在自己的 {d_head} 维子空间里做决定）

  关键:
    单头的 1 个注意力矩阵 = "一个专家看所有维度"
    4头的 4 个注意力矩阵 = "4 个专家各看 {d_head} 维, 各取所需"

  训练初期: 4 个头的注意力几乎一样 (都还很随机)
  训练后期: 4 个头自然分化 (因为每个头的 Wq/Wk/Wv 不同, 梯度更新推动分化)
""")

# ============================================================
# 5. 总结
# ============================================================

print("━" * 72)
print("Part 5: 总结 — 为什么 Multi-Head 不是魔法")
print("━" * 72)

print(f"""
  ① 结构: 把 embed_dim={embed_dim} 切成 num_heads={num_heads} 份, 每份 d_head={d_head}
     每份独立做 Attention → 拼接 → Wo 融合

  ② 参数: 单头={single_params:,} = 4头={mh_params:,} (完全一样！)
     只是把 Wq(128,128) 拆成 Wq_0..Wq_3(128,32)

  ③ 计算: 复杂度相同 O(steps² × embed_dim)
     但注意力的维度从 (steps, steps, embed_dim) 变为
     (steps, steps, d_head) × num_heads

  ④ 效果: 不同头自然分化（因为初始化不同 + 梯度各自更新）
     → 头0管语法, 头1管实体, 头2管语义, 头3管位置
     → 不是设计出来的, 是训练中涌现的

  ⑤ GPT-3: 96 个头, d_model=12288, d_head=128
     你的模型: 如果改成 4 头, d_model=128, d_head=32
     → 原理完全一样, 只是规模不同

  如果把你的 mini_transformer_lm.py 改成 Multi-Head:
    ① Wq,Wk,Wv 从 (c,c) 变成 (c, d_head) × num_heads
    ② forward 里加一个 for 循环, 每个头独立算 Attention
    ③ 拼起来, 过 Wo, 后面的 FFN 和残差完全不变
    ④ 反向传播自动适配 (每个头的梯度独立回传)
""")
