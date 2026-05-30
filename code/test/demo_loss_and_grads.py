"""
深入理解 loss_and_grads：手动反向传播 demo

loss_and_grads 做两件事：
  1. forward()  → 计算 logits + 缓存中间结果
  2. 手动反向传播 → 从 loss 逐层回传梯度到所有参数

梯度传播路径（从末层到首层）:
  loss → dlogits → LM head → FFN-W2 → ReLU → FFN-W1 → Attention-Wo → softmax → QKV → embedding
"""

import numpy as np
import math

# ============================================================
# 1. 复用 softmax + cross_entropy_with_grad
# ============================================================
def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)

def cross_entropy_with_grad(logits, targets):
    batch, steps, vocab_size = logits.shape
    flat_logits = logits.reshape(batch * steps, vocab_size)
    flat_targets = targets.reshape(batch * steps)
    probs = softmax(flat_logits, axis=-1)
    picked = probs[np.arange(flat_targets.size), flat_targets]
    loss = -float(np.mean(np.log(picked + 1e-12)))
    dlogits = probs.copy()
    dlogits[np.arange(flat_targets.size), flat_targets] -= 1.0
    dlogits /= flat_targets.size
    return loss, dlogits.reshape(batch, steps, vocab_size)


# ============================================================
# 2. 搭建一个极简 Transformer（只有 1 层 attention + FFN）
#    结构与 mini_transformer_lm.py 完全一致，但参数更小更直观
# ============================================================
class TinyTransformer:
    """极简版，只保留核心结构，方便逐层追踪梯度"""

    def __init__(self, vocab_size=5, embed_dim=4, hidden_dim=8, block_size=4):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim     # c
        self.hidden_dim = hidden_dim
        self.block_size = block_size

        rng = np.random.default_rng(42)
        c, h, v = embed_dim, hidden_dim, vocab_size

        self.params = {
            "tok_emb": rng.normal(0, 0.02, (v, c)),   # token embedding
            "pos_emb": rng.normal(0, 0.02, (block_size, c)),  # position embedding
            "Wq": rng.normal(0, 0.02, (c, c)),        # attention Q
            "Wk": rng.normal(0, 0.02, (c, c)),        # attention K
            "Wv": rng.normal(0, 0.02, (c, c)),        # attention V
            "Wo": rng.normal(0, 0.02, (c, c)),        # output projection
            "bo": np.zeros(c),
            "W1": rng.normal(0, 0.02, (c, h)),        # FFN 第一层
            "b1": np.zeros(h),
            "W2": rng.normal(0, 0.02, (h, c)),        # FFN 第二层
            "b2": np.zeros(c),
            "Wlm": rng.normal(0, 0.02, (c, v)),       # LM head
            "blm": np.zeros(v),
        }

    # -------- 前向传播（与 mini_transformer_lm.py 一致）--------
    def forward(self, idx):
        p = self.params
        batch, steps = idx.shape
        c = self.embed_dim

        # ① Embedding
        tok_emb = p["tok_emb"][idx]           # (B, S, c)
        pos_emb = p["pos_emb"][:steps]        # (S, c)
        x = tok_emb + pos_emb                  # (B, S, c)

        # ② Attention: Q, K, V
        q = x @ p["Wq"]; k = x @ p["Wk"]; v = x @ p["Wv"]

        # ③ Scaled dot-product + causal mask
        scale = 1.0 / math.sqrt(c)
        scores = np.matmul(q, k.swapaxes(-1, -2)) * scale
        mask = np.tril(np.ones((steps, steps), dtype=bool))
        masked_scores = np.where(mask[None, :, :], scores, -1e9)
        att = softmax(masked_scores, axis=-1)

        # ④ Weighted values + output projection + residual
        att_out = att @ v
        proj = att_out @ p["Wo"] + p["bo"]
        h = x + proj                          # ← 残差连接 ①

        # ⑤ FFN (ReLU) + residual
        ff_pre = h @ p["W1"] + p["b1"]
        ff = np.maximum(ff_pre, 0.0)          # ReLU
        ff_out = ff @ p["W2"] + p["b2"]
        h2 = h + ff_out                       # ← 残差连接 ②

        # ⑥ LM head → logits
        logits = h2 @ p["Wlm"] + p["blm"]

        cache = {"idx": idx, "x": x, "q": q, "k": k, "v": v,
                 "mask": mask, "att": att, "att_out": att_out,
                 "h": h, "ff_pre": ff_pre, "ff": ff, "h2": h2}
        return logits, cache

    # -------- 反向传播（手动！与 mini_transformer_lm.py 一致）--------
    def loss_and_grads(self, idx, targets):
        # ===== 前向 =====
        logits, cache = self.forward(idx)
        loss, dlogits = cross_entropy_with_grad(logits, targets)

        p = self.params
        c = self.embed_dim
        batch, steps = idx.shape
        grads = {name: np.zeros_like(value) for name, value in p.items()}

        # ===== 反向：逐层回传 =====

        # ⑥ LM head:  h2 @ Wlm + blm → logits
        h2 = cache["h2"]
        dlogits_flat = dlogits.reshape(batch * steps, self.vocab_size)
        h2_flat = h2.reshape(batch * steps, c)
        grads["Wlm"] = h2_flat.T @ dlogits_flat           # dL/dWlm = h2ᵀ · dL/dlogits
        grads["blm"] = dlogits.sum(axis=(0, 1))            # dL/dblm = sum of dlogits
        dh2 = dlogits @ p["Wlm"].T                          # 继续回传给 h2

        # ⑤ FFN output:  h2 = h + ff_out  (残差)
        dh = dh2.copy()             # ← 残差：梯度分叉，一份给 h
        dff_out = dh2               #          一份给 ff_out

        ff = cache["ff"]
        grads["W2"] = ff.reshape(batch * steps, self.hidden_dim).T @ dff_out.reshape(batch * steps, c)
        grads["b2"] = dff_out.sum(axis=(0, 1))
        dff = dff_out @ p["W2"].T

        # ⑤ ReLU 反向:  ff_pre > 0 的位置才回传梯度
        ff_pre = cache["ff_pre"]
        dff_pre = dff * (ff_pre > 0.0)
        h = cache["h"]
        grads["W1"] = h.reshape(batch * steps, c).T @ dff_pre.reshape(batch * steps, self.hidden_dim)
        grads["b1"] = dff_pre.sum(axis=(0, 1))
        dh += dff_pre @ p["W1"].T      # ← 残差梯度汇聚：dh 现在包含了来自 FFN 的梯度

        # ④ Attention output:  h = x + proj  (残差)
        dx = dh.copy()              # ← 残差：梯度分叉，一份给 x
        dproj = dh                  #          一份给 proj

        att_out = cache["att_out"]
        grads["Wo"] = att_out.reshape(batch * steps, c).T @ dproj.reshape(batch * steps, c)
        grads["bo"] = dproj.sum(axis=(0, 1))
        datt_out = dproj @ p["Wo"].T

        # ③ Softmax 反向 (简化公式，仅用于 causal attention)
        att = cache["att"]
        v = cache["v"]
        datt = datt_out @ v.swapaxes(-1, -2)               # dL/d(att) = dL/d(att_out) · vᵀ
        dv = att.swapaxes(-1, -2) @ datt_out               # dL/dv = attᵀ · dL/d(att_out)

        # softmax gradient
        dscores = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))
        dscores *= cache["mask"][None, :, :]               # mask 未来位置为 0

        # ② Q, K, V 梯度
        q = cache["q"]; k = cache["k"]
        scale = 1.0 / math.sqrt(c)
        dq = dscores @ k * scale
        dk = dscores.swapaxes(-1, -2) @ q * scale

        x = cache["x"]
        x_flat = x.reshape(batch * steps, c)
        grads["Wq"] = x_flat.T @ dq.reshape(batch * steps, c)
        grads["Wk"] = x_flat.T @ dk.reshape(batch * steps, c)
        grads["Wv"] = x_flat.T @ dv.reshape(batch * steps, c)

        # ① 梯度汇聚到 x
        dx += dq @ p["Wq"].T       # ← 残差梯度汇聚：dx 现在包含
        dx += dk @ p["Wk"].T       #   来自 FFN + Attention + QKV 的全部梯度
        dx += dv @ p["Wv"].T

        # ① Token embedding 梯度（用 np.add.at 处理重复索引）
        np.add.at(grads["tok_emb"], cache["idx"], dx)

        return loss, grads


# ============================================================
# 3. DEMO: 运行并逐层展示梯度
# ============================================================
if __name__ == "__main__":
    model = TinyTransformer(vocab_size=5, embed_dim=4, hidden_dim=8, block_size=4)

    # 构造一个简单输入
    idx = np.array([[0, 1, 2, 3]])      # 输入: token 0,1,2,3
    targets = np.array([[1, 2, 3, 4]])  # 目标: 预测 1,2,3,4

    loss, grads = model.loss_and_grads(idx, targets)

    print("=" * 65)
    print("loss_and_grads 详解 Demo")
    print("=" * 65)
    print(f"""
    输入: idx     = {idx[0].tolist()}   (4个token)
    目标: targets = {targets[0].tolist()}   (每个位置要预测的下一个token)

    模型参数规模:
      vocab_size={model.vocab_size}, embed_dim={model.embed_dim}
      hidden_dim={model.hidden_dim}, block_size={model.block_size}
    """)

    print("=" * 65)
    print(f"损失值: {loss:.4f}")
    print("=" * 65)

    print(f"\n各参数梯度的统计信息:")
    print(f"{'参数名':<10} {'形状':<18} {'梯度 L2 范数':<14} {'梯度 max':<14}")
    print("-" * 58)
    for name in model.params:
        g = grads[name]
        print(f"  {name:<8} {str(g.shape):<18} {np.sqrt(np.sum(g**2)):<14.6f} {np.max(np.abs(g)):<14.6f}")

    # ============================================================
    # 4. 数值梯度检验：验证手动反向传播的正确性
    # ============================================================
    print(f"\n{'=' * 65}")
    print("数值梯度检验（finite difference check）")
    print("=" * 65)
    print("选取几个参数，用 (f(w+ε) - f(w-ε)) / 2ε 来验证手动梯度\n")

    eps = 1e-5
    check_params = ["Wlm", "W2", "W1", "Wo"]

    for pname in check_params:
        orig = model.params[pname].copy()

        # 随机选一个位置做检验
        i, j = np.random.randint(0, orig.shape[0]), np.random.randint(0, orig.shape[1])

        # f(w + ε)
        model.params[pname][i, j] = orig[i, j] + eps
        loss_plus, _ = model.loss_and_grads(idx, targets)

        # f(w - ε)
        model.params[pname][i, j] = orig[i, j] - eps
        loss_minus, _ = model.loss_and_grads(idx, targets)

        # 恢复
        model.params[pname] = orig

        numerical = (loss_plus - loss_minus) / (2 * eps)
        analytic = grads[pname][i, j]
        rel_err = abs(numerical - analytic) / (abs(numerical) + abs(analytic) + 1e-12)

        status = "✅" if rel_err < 0.01 else "❌"
        print(f"  {pname}[{i},{j}]: 数值梯度={numerical:+.8f}  手动梯度={analytic:+.8f}  相对误差={rel_err:.2e} {status}")

    print(f"\n{'=' * 65}")
    print("梯度传播路径总结")
    print("=" * 65)
    print("""
  loss ──→ dlogits ──→ Wlm, blm ──→ dh2 ──┐
                                            ├──→ dh ──┬──→ W1,b1 ──→ dff_pre ──→ ReLU ──→ W2,b2 ──→ dff_out
                                            │         │
                                            │         └──→ dx ──→ Wo,bo ──→ datt_out ──→ softmax ──→ Wq,Wk,Wv
                                            │                   │
                                            │                   └──→ tok_emb (via add.at)
                                            │
  残差连接的关键:
    h2 = h + ff_out  →  dh = dh2, dff_out = dh2 (两份相同梯度分叉)
    h  = x + proj    →  dx  = dh,  dproj   = dh  (两份相同梯度分叉)
    最后 dx 又接收来自 QKV 的梯度: dx += dq·Wqᵀ + dk·Wkᵀ + dv·Wvᵀ

  这就是为什么残差连接的梯度是"加法汇聚"而非"覆盖"!
""")
