"""
demo_dpo_ppo.py — DPO vs PPO(RLHF) 对比 Demo

  核心问题: 模型已经会回答问题了(SFT后)，但怎么让它"好好回答"？
  答案: 用偏好数据（哪个回答更好）来对齐模型行为。

  ┌─ RLHF/PPO ────────────────────────────────────┐
  │ ① 训练 Reward Model (打分员)                    │
  │ ② 用 PPO 强化学习更新 LM (需要 4 个模型!)         │
  │ ③ 训练不稳定，Reward Model 可能被"欺骗"           │
  └────────────────────────────────────────────────┘

  ┌─ DPO ─────────────────────────────────────────┐
  │ ① 直接把偏好变成 loss 函数                       │
  │ ② 只需 1 个模型 + 1 条公式                       │
  │ ③ 训练稳定，和普通微调一样简单                     │
  └────────────────────────────────────────────────┘
"""
import math, re, sys
import numpy as np
from pathlib import Path

# ═══════════════════════════════════════════════
# 1. 偏好数据加载
# ═══════════════════════════════════════════════

def load_preference_pairs(filepath):
    """解析偏好数据文件"""
    text = Path(filepath).read_text(encoding="utf-8")
    pairs = []
    for block in text.split("==="):
        block = block.strip()
        if not block:
            continue
        q_match = re.search(r'问：(.+?)\n', block)
        good_match = re.search(r'【好回答】(.*?)(?:\n【|$)', block, re.DOTALL)
        bad_match = re.search(r'【坏回答】(.*?)(?:\n【|$)', block, re.DOTALL)
        reason_match = re.search(r'【偏好原因】(.*?)(?:\n|$)', block, re.DOTALL)
        if q_match and good_match and bad_match:
            pairs.append({
                "question": q_match.group(1).strip(),
                "good": good_match.group(1).strip(),
                "bad": bad_match.group(1).strip(),
                "reason": reason_match.group(1).strip() if reason_match else "",
            })
    return pairs


# ═══════════════════════════════════════════════
# 2. DPO 手算 —— 一条公式
# ═══════════════════════════════════════════════

def dpo_loss_manual(logp_good, logp_bad, beta=1.0):
    """
    DPO Loss 公式（简化版）:

      loss = -log σ( β × (log P_good - log P_bad) )
                 ↑   ↑    ─────────────────────────
               sigmoid 温度   模型认为"好"比"坏"好多少

    直觉解读:
      - log P_good 越大 → 模型越喜欢好回答 → loss 越小 ✅
      - log P_bad  越大 → 模型越喜欢坏回答 → loss 越大 ❌
      - β 控制"惩罚力度"，β 越大 → 模型越不敢喜欢坏回答

    和交叉熵的对比:
      CE:  "这个答案对不对"  → 正确答案概率越大越好
      DPO: "哪个答案更好"    → 好答案和坏答案的概率差距越大越好
    """
    log_ratio = logp_good - logp_bad  # 好回答比坏回答"好多少"
    scaled = beta * log_ratio
    loss = -math.log(1.0 / (1.0 + math.exp(-scaled)))  # -log(sigmoid(scaled))
    return loss, log_ratio, scaled


print("=" * 64)
print("1. DPO 手算：一条公式走通")
print("=" * 64)

# 模拟：模型对同一个问题的两个回答给出的 log 概率
# 场景 A: 模型已经偏好"好回答"（好的初始状态）
print("\n场景 A: 模型已经偏好「好回答」")
logp_good_a, logp_bad_a = -1.5, -4.0  # 好回答概率高，坏回答概率低
loss_a, ratio_a, scaled_a = dpo_loss_manual(logp_good_a, logp_bad_a, beta=1.0)
print(f"  log P(好)={logp_good_a:.1f}, log P(坏)={logp_bad_a:.1f}")
print(f"  差距={ratio_a:.1f}, scaled={scaled_a:.1f}")
print(f"  DPO loss={loss_a:.4f}  ← 很小，模型已经对齐了")

# 场景 B: 模型偏好"坏回答"（需要纠正）
print("\n场景 B: 模型反而偏好「坏回答」（需要纠正！）")
logp_good_b, logp_bad_b = -4.0, -1.5  # 坏回答概率反而更高！
loss_b, ratio_b, scaled_b = dpo_loss_manual(logp_good_b, logp_bad_b, beta=1.0)
print(f"  log P(好)={logp_good_b:.1f}, log P(坏)={logp_bad_b:.1f}")
print(f"  差距={ratio_b:.1f}, scaled={scaled_b:.1f}")
print(f"  DPO loss={loss_b:.4f}  ← 很大！模型需要大幅调整")

# 场景 C: 模型无所谓（需要引导）
print("\n场景 C: 模型觉得两个回答差不多（需要引导）")
logp_good_c, logp_bad_c = -2.0, -2.5
loss_c, ratio_c, scaled_c = dpo_loss_manual(logp_good_c, logp_bad_c, beta=1.0)
print(f"  log P(好)={logp_good_c:.1f}, log P(坏)={logp_bad_c:.1f}")
print(f"  差距={ratio_c:.1f}, scaled={scaled_c:.1f}")
print(f"  DPO loss={loss_c:.4f}  ← 中等，正向引导")

# β 参数的影响
print("\nβ (温度参数) 的影响:")
for beta in [0.1, 0.5, 1.0, 5.0]:
    loss, _, _ = dpo_loss_manual(-4.0, -1.5, beta=beta)
    print(f"  β={beta:.1f}: loss={loss:.4f}  ", end="")
    if beta < 0.5:
        print("(β太小→惩罚不够→模型可能不改)")
    elif beta < 2.0:
        print("(β适中→推荐)")
    else:
        print("(β太大→过度惩罚→训练可能不稳定)")

# ═══════════════════════════════════════════════
# 3. PPO(RLHF) 对比 —— 需要四个模型
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("2. PPO(RLHF) vs DPO：架构对比")
print("=" * 64)

print("""
  ┌─ RLHF/PPO 的四个模型 ────────────────────────────────────┐
  │                                                           │
  │  ① Policy Model (策略模型)        ← 我们要训练的 LM       │
  │  ② Reference Model (参考模型)      ← 冻结的 SFT 模型      │
  │  ③ Reward Model (奖励模型)         ← 额外训练的打分员      │
  │  ④ Value Model (价值模型)          ← PPO 需要的 Critic     │
  │                                                           │
  │  训练流程:                                                 │
  │    a. 先训练 Reward Model (需要人类标注数据)                │
  │    b. Policy 生成回答 → Reward 打分                        │
  │    c. PPO 用 reward 更新 Policy (同时用 KL 惩罚约束)        │
  │    d. 更新 Value Model                                     │
  │                                                           │
  │  问题:                                                     │
  │    ❌ 需要维护 4 个模型，显存爆炸                            │
  │    ❌ PPO 训练超参敏感，容易崩溃                             │
  │    ❌ Reward Model 容易被"欺骗" (reward hacking)            │
  │    ❌ 你的 0.9M 参数模型根本跑不动                           │
  └───────────────────────────────────────────────────────────┘

  ┌─ DPO 的一个模型 ──────────────────────────────────────────┐
  │                                                           │
  │  ① Policy Model              ← 就这一个！                  │
  │                                                           │
  │  DPO loss = -log σ( β × (log P_good - log P_bad) )       │
  │                                                           │
  │  优势:                                                     │
  │    ✅ 只需 1 个模型，和普通微调代码几乎一样                   │
  │    ✅ 不需要 Reward Model，直接优化偏好                      │
  │    ✅ 训练稳定，数学上等价于 RLHF 的最优解                   │
  │    ✅ 你的 0.9M 参数模型完全能跑                             │
  └───────────────────────────────────────────────────────────┘
""")

# ═══════════════════════════════════════════════
# 4. 用真实偏好数据模拟 DPO 梯度
# ═══════════════════════════════════════════════

print("=" * 64)
print("3. 用项目真实偏好数据模拟 DPO 效果")
print("=" * 64)

pref_file = Path(__file__).parent.parent.parent / "data" / "train_data" / "preference_pairs.txt"
pairs = load_preference_pairs(pref_file)
print(f"加载 {len(pairs)} 对偏好数据\n")

# 模拟：假设模型对每个回答的 log 概率（随机初始化）
np.random.seed(42)

# 模拟 10 条数据的 DPO loss
print(f"{'问题':<40} {'logP(好)':>8} {'logP(坏)':>8} {'DPO loss':>10}")
print("-" * 68)

total_loss = 0
for i, pair in enumerate(pairs):
    # 模拟：坏回答的概率可能更高（需要纠正）
    logp_good = -2.0 + np.random.normal(0, 0.5)
    logp_bad = -1.5 + np.random.normal(0, 0.5)
    loss, ratio, _ = dpo_loss_manual(logp_good, logp_bad, beta=1.0)
    total_loss += loss
    q = pair["question"][:35]
    print(f"{q:<40} {logp_good:>8.2f} {logp_bad:>8.2f} {loss:>10.4f}")

print("-" * 68)
print(f"{'平均':<40} {'':>8} {'':>8} {total_loss/len(pairs):>10.4f}")

# ═══════════════════════════════════════════════
# 5. DPO 梯度方向可视化
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("4. DPO 的梯度方向：它到底在做什么？")
print("=" * 64)

print("""
  DPO 梯度 = β × (1 - σ(scaled)) × (∇logP_bad - ∇logP_good)
                    ↑                    ────────────────────
               loss 越大→梯度越大      提高好回答↓降低坏回答

  解读:
    场景 A (模型已经对齐，loss 小):
      1 - σ(scaled) ≈ 0  →  梯度 ≈ 0  →  几乎不更新 ✅

    场景 B (模型偏好坏回答，loss 大):
      1 - σ(scaled) ≈ 1  →  梯度 ≈ β × ∇(坏-好)
      → 大幅提高好回答概率 + 大幅降低坏回答概率 🔥

  和普通交叉熵微调的对比:
    CE:  梯度 ∝ (1 - P_correct) → 只关心正确答案
    DPO: 梯度 ∝ (1 - σ(ratio)) → 关心两个答案的差距
         ↑ 会同时推高好答案 + 压低坏答案！
""")

# ═══════════════════════════════════════════════
# 6. 偏好数据展示
# ═══════════════════════════════════════════════

print("=" * 64)
print("5. 偏好数据示例（好 vs 坏）")
print("=" * 64)

for i, pair in enumerate(pairs[:3]):
    print(f"\n--- Pair {i+1} ---")
    print(f"问: {pair['question']}")
    print(f"✅ 好: {pair['good'][:60]}...")
    print(f"❌ 坏: {pair['bad'][:60]}...")
    print(f"💡 为什么好? {pair['reason'][:60]}...")

# ═══════════════════════════════════════════════
# 7. 总结 + 如何集成到你的项目
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("6. 总结：如何集成 DPO 到你的项目")
print("=" * 64)
print("""
  替换方案（最小改动）:
    把 Stage2 微调的 CE loss 换成 DPO loss:

    # 原来 (CE):
    loss = F.cross_entropy(logits, targets)

    # DPO:
    logp_good = -F.cross_entropy(logits_good, targets_good, reduction='none').mean()
    logp_bad  = -F.cross_entropy(logits_bad,  targets_bad,  reduction='none').mean()
    ratio = beta * (logp_good - logp_bad)
    dpo_loss = -F.logsigmoid(ratio)

  前提条件:
    ① 模型已完成 SFT (你的 Stage2 微调后)
    ② 偏好数据对 (已创建: data/train_data/preference_pairs.txt)
    ③ 训练时同时喂入"好回答"和"坏回答"

  对你的项目的实际意义:
    当前模型的问题是"串用户ID"和"编造商品属性"
    → 用 DPO 教会模型 "U1001≠U1007" 作为偏好约束
    → 好回答: 正确匹配的 → 提高概率
    → 坏回答: 串ID/编造的 → 降低概率
""")
print("=" * 64)
