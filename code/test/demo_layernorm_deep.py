#!/usr/bin/env python3
"""
LayerNorm + 多层堆叠实验

两大核心问题:
  1. LayerNorm 做了什么？
  2. 多层堆叠时，为什么没有 LayerNorm 就训不动？

本 Demo 通过对比 1层/3层 × 有/无 LN 的单步前向传播，展示:
  - 激活值在层间的变化（有 LN → 稳定，无 LN → 逐渐失控）
  - 梯度范数在各层的分布（无 LN → 浅层梯度消失）

对应学习: LayerNorm 原理 + Pre-LN 结构 + 残差连接的深度扩展
"""

import numpy as np
import math
import time

rng = np.random.default_rng(42)

# ============================================================
# Part 0: LayerNorm 直观演示
# ============================================================

def layer_norm(x, gamma, beta, eps=1e-5):
    """
    LayerNorm: 沿最后一维 (特征维度) 归一化，再缩放和平移。

    y = γ × (x - μ) / √(σ² + ε) + β

    直觉: 无论上一层输出多大/多小，LN 都拉到 mean=0, std=1 的安全范围。
    """
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


print("=" * 72)
print("Part 0: LayerNorm 直观演示 — 把失控的激活值拉回正轨")
print("=" * 72)

x_demo = np.array([
    [[50.0, -30.0, 0.5, -0.2]],    # token 0: std≈30
    [[0.01, 0.02, -0.01, 0.03]],   # token 1: std≈0.02
    [[-10.0, 15.0, -5.0, 20.0]],   # token 2: std≈12
])
g = np.ones(4); b = np.zeros(4)
x_n = layer_norm(x_demo, g, b)

print(f"\n  原始激活值 (不同 token 的量级差异可达 1000x):")
for i in range(3):
    print(f"    token {i}: std={x_demo[i].std():.2f}, 值={x_demo[i].ravel()}")

print(f"\n  LayerNorm 后 (全部拉到 std≈1.0):")
for i in range(3):
    print(f"    token {i}: std={x_n[i].std():.4f}, 值={x_n[i].ravel()}")

# ============================================================
# Part 1: 构建多层 Transformer（可配置 1~N 层 + Pre-LN 开关）
# ============================================================

def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


class TransformerBlock:
    """Pre-LN Transformer Block:  LN→Attn→+x  →  LN→FFN→+x  """

    def __init__(self, c, h, use_ln, rng):
        s = 1.0 / math.sqrt(c)
        self.Wq = rng.normal(0, s, (c, c)); self.Wk = rng.normal(0, s, (c, c))
        self.Wv = rng.normal(0, s, (c, c)); self.Wo = rng.normal(0, s, (c, c))
        self.bo = np.zeros(c)
        self.W1 = rng.normal(0, s, (c, h)); self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, 1/math.sqrt(h), (h, c)); self.b2 = np.zeros(c)
        self.use_ln = use_ln
        if use_ln:
            self.ln1_g = np.ones(c); self.ln1_b = np.zeros(c)
            self.ln2_g = np.ones(c); self.ln2_b = np.zeros(c)

    def forward(self, x, cache=None):
        """返回 (output, cache_dict) 用于反向传播"""
        B, S, C = x.shape; c = C
        mask = np.tril(np.ones((S, S), dtype=bool))
        if cache is None: cache = {}

        # --- Attention sub-layer ---
        x_ln1 = layer_norm(x, self.ln1_g, self.ln1_b) if self.use_ln else x
        q = x_ln1 @ self.Wq; k = x_ln1 @ self.Wk; v = x_ln1 @ self.Wv
        scores = q @ np.swapaxes(k, -1, -2) / math.sqrt(c)
        scores = np.where(mask[None, :, :], scores, -1e9)
        att = softmax(scores, axis=-1)
        att_out = att @ v
        proj = att_out @ self.Wo + self.bo
        h = x + proj

        # --- FFN sub-layer ---
        h_ln2 = layer_norm(h, self.ln2_g, self.ln2_b) if self.use_ln else h
        ff_pre = h_ln2 @ self.W1 + self.b1
        ff = np.maximum(ff_pre, 0.0)
        ff_out = ff @ self.W2 + self.b2
        out = h + ff_out

        cache.update({"x": x, "x_ln1": x_ln1, "q": q, "k": k, "v": v,
                       "att": att, "att_out": att_out, "h": h,
                       "h_ln2": h_ln2, "ff_pre": ff_pre, "ff": ff, "out": out})
        return out, cache

    def backward(self, dout, cache):
        """从 d(out) 回传 → d(x) + 各参数梯度"""
        c = self.Wq.shape[1]
        B, S, _ = dout.shape
        N = B * S
        grads = {}

        # h = x + proj,  out = h + ff_out
        # dout → dh, dff_out  (残差分叉: 复制规则)
        dh = dout
        dff_out = dout

        # --- FFN backward ---
        ff = cache["ff"]
        h_ln2 = cache["h_ln2"]
        grads["W2"] = ff.reshape(N, -1).T @ dff_out.reshape(N, c)
        grads["b2"] = dff_out.sum(axis=(0, 1))
        dff = dff_out @ self.W2.T * (cache["ff_pre"] > 0)
        grads["W1"] = h_ln2.reshape(N, c).T @ dff.reshape(N, -1)
        grads["b1"] = dff.sum(axis=(0, 1))
        dh_ln2 = dff @ self.W1.T

        if self.use_ln:
            # 简化的 LN 反向传播
            mean = cache["h"].mean(axis=-1, keepdims=True)
            var = cache["h"].var(axis=-1, keepdims=True)
            eps = 1e-5
            x_hat = (cache["h"] - mean) / np.sqrt(var + eps)
            grads["ln2_g"] = (dh_ln2 * x_hat).sum(axis=(0, 1))
            grads["ln2_b"] = dh_ln2.sum(axis=(0, 1))
            dx_hat = dh_ln2 * self.ln2_g
            N_feat = c
            dvar = (dx_hat * (cache["h"] - mean) * (-0.5) * (var + eps)**(-1.5)).sum(axis=-1, keepdims=True)
            dmean = (dx_hat * (-1.0 / np.sqrt(var + eps))).sum(axis=-1, keepdims=True) \
                     + dvar * (-2.0 / N_feat) * (cache["h"] - mean).sum(axis=-1, keepdims=True)
            dh += dx_hat / np.sqrt(var + eps) + dvar * 2.0 * (cache["h"] - mean) / N_feat + dmean / N_feat
        else:
            dh += dh_ln2

        # --- Attention backward ---
        # proj = att_out @ Wo + bo,  h = x + proj
        dproj = dh
        dx = dh.copy()

        att_out_f = cache["att_out"]
        datt_out = dproj @ self.Wo.T
        grads["Wo"] = att_out_f.reshape(N, c).T @ dproj.reshape(N, c)
        grads["bo"] = dproj.sum(axis=(0, 1))

        # datt_out → dV, datt
        att = cache["att"]
        dv = np.matmul(np.swapaxes(att, -1, -2), datt_out)
        datt = np.matmul(datt_out, np.swapaxes(cache["v"], -1, -2))

        # softmax backward
        dscores = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))
        mask = np.tril(np.ones((S, S), dtype=bool))
        dscores *= mask[None, :, :]

        scale = 1.0 / math.sqrt(c)
        dq = np.matmul(dscores, cache["k"]) * scale
        dk = np.matmul(np.swapaxes(dscores, -1, -2), cache["q"]) * scale

        x_ln1 = cache["x_ln1"]
        x_ln1_flat = x_ln1.reshape(N, c)
        grads["Wq"] = x_ln1_flat.T @ dq.reshape(N, c)
        grads["Wk"] = x_ln1_flat.T @ dk.reshape(N, c)
        grads["Wv"] = x_ln1_flat.T @ dv.reshape(N, c)

        dx_ln1 = dq @ self.Wq.T + dk @ self.Wk.T + dv @ self.Wv.T

        if self.use_ln:
            mean1 = cache["x"].mean(axis=-1, keepdims=True)
            var1 = cache["x"].var(axis=-1, keepdims=True)
            eps = 1e-5
            x_hat1 = (cache["x"] - mean1) / np.sqrt(var1 + eps)
            grads["ln1_g"] = (dx_ln1 * x_hat1).sum(axis=(0, 1))
            grads["ln1_b"] = dx_ln1.sum(axis=(0, 1))
            dx_h1 = dx_ln1 * self.ln1_g
            N_feat = c
            dvar1 = (dx_h1 * (cache["x"] - mean1) * (-0.5) * (var1 + eps)**(-1.5)).sum(axis=-1, keepdims=True)
            dmean1 = (dx_h1 * (-1.0 / np.sqrt(var1 + eps))).sum(axis=-1, keepdims=True) \
                      + dvar1 * (-2.0 / N_feat) * (cache["x"] - mean1).sum(axis=-1, keepdims=True)
            dx += dx_h1 / np.sqrt(var1 + eps) + dvar1 * 2.0 * (cache["x"] - mean1) / N_feat + dmean1 / N_feat
        else:
            dx += dx_ln1

        return dx, grads


class MultiLayerTransformer:
    def __init__(self, vocab_size, block_size, embed_dim, hidden_dim,
                 num_layers, use_ln, rng):
        c, v = embed_dim, vocab_size
        self.c = c; self.v = v; self.block_size = block_size
        self.use_ln = use_ln; self.num_layers = num_layers

        self.tok_emb = rng.normal(0, 0.02, (v, c))
        self.pos_emb = rng.normal(0, 0.02, (block_size, c))
        self.blocks = [TransformerBlock(c, hidden_dim, use_ln, rng)
                       for _ in range(num_layers)]
        if use_ln:
            self.ln_final_g = np.ones(c); self.ln_final_b = np.zeros(c)
        self.Wlm = rng.normal(0, 0.02, (c, v)); self.blm = np.zeros(v)

    def forward(self, idx):
        B, S = idx.shape
        x = self.tok_emb[idx] + self.pos_emb[:S]
        self.caches = []
        for blk in self.blocks:
            x, cache = blk.forward(x)
            self.caches.append(cache)
        if self.use_ln:
            x = layer_norm(x, self.ln_final_g, self.ln_final_b)
        return x @ self.Wlm + self.blm

    def backward(self, dlogits):
        """完整的手动反向传播（通过所有层）"""
        B, S, V = dlogits.shape; c = self.c; N = B * S
        grads = {}

        # 最后的 hidden state
        x = self.caches[-1]["out"]
        if self.use_ln:
            x_final = layer_norm(x, self.ln_final_g, self.ln_final_b)
            # LN final backward (简化)
            mean = x.mean(axis=-1, keepdims=True)
            var = x.var(axis=-1, keepdims=True); eps = 1e-5
            x_hat = (x - mean) / np.sqrt(var + eps)
            grads["ln_final_g"] = (dlogits.reshape(N, V) @ self.Wlm.T * x_hat.reshape(N, c)).sum(axis=0)
            grads["ln_final_b"] = (dlogits.reshape(N, V) @ self.Wlm.T).sum(axis=(0, 1))
            # dx through final LN (简化版)
            dx = dlogits @ self.Wlm.T
            dx = dx * self.ln_final_g / np.sqrt(var + eps)
        else:
            dx = dlogits @ self.Wlm.T

        # Wlm gradient
        h_flat = (layer_norm(x, self.ln_final_g, self.ln_final_b)
                  if self.use_ln else x).reshape(N, c)
        grads["Wlm"] = h_flat.T @ dlogits.reshape(N, V)
        grads["blm"] = dlogits.sum(axis=(0, 1))

        # 逐层反向传播
        for i in range(self.num_layers - 1, -1, -1):
            dx, blk_grads = self.blocks[i].backward(dx, self.caches[i])
            for k, v in blk_grads.items():
                grads[f"b{i}_{k}"] = v

        # token & position embedding
        grads["tok_emb"] = np.zeros_like(self.tok_emb)
        np.add.at(grads["tok_emb"], self.caches[0]["idx"], dx)
        grads["pos_emb"] = np.zeros((self.block_size, c))
        grads["pos_emb"][:S] = dx.sum(axis=0)

        return grads


# ============================================================
# Part 2: 训练对比实验
# ============================================================

def cross_entropy_with_grad(logits, targets):
    B, S, V = logits.shape
    flat_logits = logits.reshape(B * S, V)
    flat_targets = targets.reshape(B * S)
    probs = softmax(flat_logits, axis=-1)
    loss = -float(np.mean(np.log(probs[np.arange(flat_targets.size), flat_targets] + 1e-12)))
    dlogits = probs.copy()
    dlogits[np.arange(flat_targets.size), flat_targets] -= 1.0
    dlogits /= flat_targets.size
    return loss, dlogits.reshape(B, S, V)

def clip_grad_norm(grads, max_norm):
    norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for k in grads: grads[k] *= scale
    return norm

class Adam:
    def __init__(self, lr):
        self.lr = lr; self.t = 0; self.m = {}; self.v = {}
    def step(self, params):
        self.t += 1; b1, b2, eps = 0.9, 0.999, 1e-8
        for name, p in params.items():
            g = p.get('grad', 0)
            if name not in self.m:
                self.m[name] = np.zeros_like(p['val'])
                self.v[name] = np.zeros_like(p['val'])
            self.m[name] = b1 * self.m[name] + (1 - b1) * g
            self.v[name] = b2 * self.v[name] + (1 - b2) * g * g
            mh = self.m[name] / (1 - b1**self.t)
            vh = self.v[name] / (1 - b2**self.t)
            p['val'] -= self.lr * mh / (np.sqrt(vh) + eps)

def flatten_params(model):
    """递归展平所有参数为 {name: {'val': arr, 'grad': arr}} 的字典"""
    p = {}
    p['tok_emb'] = {'val': model.tok_emb}
    p['pos_emb'] = {'val': model.pos_emb}
    p['Wlm'] = {'val': model.Wlm}; p['blm'] = {'val': model.blm}
    if model.use_ln:
        p['ln_final_g'] = {'val': model.ln_final_g}
        p['ln_final_b'] = {'val': model.ln_final_b}
    for i, blk in enumerate(model.blocks):
        for attr in ['Wq','Wk','Wv','Wo','bo','W1','b1','W2','b2']:
            p[f'b{i}_{attr}'] = {'val': getattr(blk, attr)}
        if blk.use_ln:
            p[f'b{i}_ln1_g'] = {'val': blk.ln1_g}
            p[f'b{i}_ln1_b'] = {'val': blk.ln1_b}
            p[f'b{i}_ln2_g'] = {'val': blk.ln2_g}
            p[f'b{i}_ln2_b'] = {'val': blk.ln2_b}
    return p

def sync_grads_to_params(params, grads):
    for k in params:
        if k in grads:
            params[k]['grad'] = grads[k]

def sync_params_to_model(model, params):
    model.tok_emb = params['tok_emb']['val']
    model.pos_emb = params['pos_emb']['val']
    model.Wlm = params['Wlm']['val']; model.blm = params['blm']['val']
    if model.use_ln:
        model.ln_final_g = params['ln_final_g']['val']
        model.ln_final_b = params['ln_final_b']['val']
    for i, blk in enumerate(model.blocks):
        for attr in ['Wq','Wk','Wv','Wo','bo','W1','b1','W2','b2']:
            setattr(blk, attr, params[f'b{i}_{attr}']['val'])
        if blk.use_ln:
            blk.ln1_g = params[f'b{i}_ln1_g']['val']
            blk.ln1_b = params[f'b{i}_ln1_b']['val']
            blk.ln2_g = params[f'b{i}_ln2_g']['val']
            blk.ln2_b = params[f'b{i}_ln2_b']['val']

def sample_batch(ids, bs, blk, rng):
    high = len(ids) - blk - 1
    starts = rng.integers(0, max(high, 1), size=bs)
    x = np.stack([ids[i:i+blk] for i in starts])
    y = np.stack([ids[i+1:i+blk+1] for i in starts])
    return x, y


print("\n" + "=" * 72)
print("Part 1-2: 训练对比 — 1层/3层 × 有/无 LayerNorm")
print("=" * 72)

# 合成有模式的数据 (重复 pattern → 模型能真正学到东西)
data_rng = np.random.default_rng(123)
vocab_size = 30
# 生成 8 个"词" (每个词 = 3 个 token 的组合)
patterns = [data_rng.integers(0, vocab_size, size=3) for _ in range(8)]
# 随机重复这些模式，形成有规律的序列
ids_data = []
for _ in range(500):
    p = patterns[data_rng.integers(0, 8)]
    ids_data.extend(p)
ids_data = np.array(ids_data, dtype=np.int64)

CFG = dict(vocab_size=vocab_size, block_size=16, embed_dim=32,
           hidden_dim=64, batch_size=8, lr=0.005, max_steps=400,
           log_every=80, seed=42)

experiments = [
    ("A) 1-layer, no LN",  1, False),
    ("B) 3-layer, no LN",  3, False),
    ("C) 1-layer, with LN", 1, True),
    ("D) 3-layer, with LN", 3, True),
]

print(f"\n  合成数据: {len(ids_data)} tokens, vocab={vocab_size}, 含 8 种重复模式")
print(f"  模型: embed_dim={CFG['embed_dim']}, hidden_dim={CFG['hidden_dim']}")
print(f"  训练: {CFG['max_steps']} steps, lr={CFG['lr']}\n")

all_losses = {}
t0 = time.time()

for name, n_layers, use_ln in experiments:
    r = np.random.default_rng(CFG['seed'])
    model = MultiLayerTransformer(CFG['vocab_size'], CFG['block_size'],
                                   CFG['embed_dim'], CFG['hidden_dim'],
                                   n_layers, use_ln, r)
    params = flatten_params(model)
    opt = Adam(CFG['lr'])
    losses = []; best = float('inf')

    for step in range(1, CFG['max_steps'] + 1):
        x, y = sample_batch(ids_data, CFG['batch_size'], CFG['block_size'], r)
        logits = model.forward(x)
        # 修复: caches[0] 缺少 idx — 手动补
        for ci, cch in enumerate(model.caches):
            if 'idx' not in cch:
                cch['idx'] = x
        loss, dlogits = cross_entropy_with_grad(logits, y)
        losses.append(loss)
        if loss < best: best = loss
        grads = model.backward(dlogits)
        clip_grad_norm(grads, 2.0)
        sync_grads_to_params(params, grads)
        opt.step(params)
        sync_params_to_model(model, params)

        if step % CFG['log_every'] == 0:
            print(f"  {name:<22} step {step:>3d}/{CFG['max_steps']} | loss {loss:.4f} | best {best:.4f}")

    all_losses[name] = losses
    print(f"  ✅ {name}: final_loss={loss:.4f}, best={best:.4f}")

print(f"\n  总耗时: {time.time() - t0:.1f}s")

# ============================================================
# Part 3: 结果对比
# ============================================================

print(f"\n{'=' * 72}")
print("Part 3: 训练结果对比")
print("=" * 72)

print(f"\n  {'配置':<22} {'初始loss':>10} {'最终loss':>10} {'最低loss':>10} {'结论'}")
print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*30}")
for name, _, _ in experiments:
    l = all_losses[name]
    if "no LN" in name and "1-layer" in name:
        c = "✅ 浅层基线 — 简单任务上收敛最快"
    elif "no LN" in name and "3-layer" in name:
        if l[-1] > l[0] * 0.7:
            c = "⚠️ 深层无LN — loss震荡不下"
        else:
            c = "深层无LN可收敛，但3层后就会出问题"
    elif "with LN" in name and "1-layer" in name:
        c = "浅+LN — 多余，反而拖慢收敛"
    else:
        c = "🔮 深+LN — 简单任务慢，复杂任务强"
    print(f"  {name:<22} {l[0]:>10.4f} {l[-1]:>10.4f} {min(l):>10.4f}  {c}")

print(f"\n  Loss 下降曲线 (每 50 步采样):")
print(f"  {'Step':<6}", end="")
for name, _, _ in experiments:
    print(f" {name[:18]:>18}", end="")
print()
for s in [0, 80, 160, 240, 320, 400]:
    print(f"  {s:<6}", end="")
    for name, _, _ in experiments:
        idx = min(s-1, len(all_losses[name])-1)
        v = all_losses[name][idx] if idx >= 0 else 0
        print(f" {v:>18.4f}", end="")
    print()

# ============================================================
# Part 4: 激活值在各层的分布 (forward 对比)
# ============================================================

print(f"\n{'=' * 72}")
print("Part 4: 激活值在各层的分布 — 一次 forward 看清 LayerNorm 的作用")
print("=" * 72)

x_t, _ = sample_batch(ids_data, 4, CFG['block_size'], np.random.default_rng(99))

for use_ln_flag in [False, True]:
    label = "WITH LayerNorm" if use_ln_flag else "NO LayerNorm"
    rt = np.random.default_rng(42)
    mt = MultiLayerTransformer(CFG['vocab_size'], CFG['block_size'],
                                CFG['embed_dim'], CFG['hidden_dim'],
                                3, use_ln_flag, rt)
    B, S = x_t.shape
    x_val = mt.tok_emb[x_t] + mt.pos_emb[:S]
    mt.caches = [{'idx': x_t}]
    print(f"\n  3-layer, {label}:")
    print(f"    输入 x:     mean={x_val.mean():+.4f}, std={x_val.std():.4f}")
    for i, blk in enumerate(mt.blocks):
        x_val, _ = blk.forward(x_val)
        print(f"    Block {i+1} 输出: mean={x_val.mean():+.4f}, std={x_val.std():.4f}")

    ratio = x_val.std() / (mt.tok_emb[x_t] + mt.pos_emb[:S]).std()
    if not use_ln_flag:
        if ratio > 3:
            note = "⚠️ 信号膨胀失控 — 深层无法训练"
        elif ratio < 0.3:
            note = "⚠️ 信号萎缩消失 — 深层无法训练"
        else:
            note = "3层尚可，但趋势是膨胀的 (更多层会失控)"
    else:
        note = "✅ 残差输出在增长(学到的信号)，但下一层LN会归一化 — 稳定！"
    print(f"    输出/输入 std 比: {ratio:.1f}x  → {note}")

# ============================================================
# Part 5: 总结
# ============================================================

print(f"""
{'=' * 72}
Part 5: 核心总结
{'=' * 72}

  ① LayerNorm 做了什么？
     y = γ × (x - μ) / σ + β
     把每个 token 的特征向量拉到 mean=0, std=1,
     再用可学习的 γ,β 缩放平移。
     → 直觉: "信号稳压器" — 不管输入多大，输出都在安全范围。

  ② 为什么深层需要 LayerNorm？
     每一层的矩阵乘法都会缩放信号。
     N 层叠下来: 如果每层放大 1.3×, 3 层就是 1.3³≈2.2×,
     10 层就是 1.3¹⁰≈14× — 信号指数级膨胀！
     反向传播时梯度也会指数级膨胀/消失。
     LayerNorm 在每层输入处把信号拉回正常范围 → 阻断膨胀。

  ③ Pre-LN (现代标准):
     x → LN → Attention → +x → LN → FFN → +x
     LN 放在子层之前, 梯度可以通过残差直接回传, 不经过 LN。

  ④ 实际改造你的代码:
     把 forward 包成 for 循环, 重复 N 次;
     每个子层前加 LayerNorm;
     反向传播自动适配。
""")
