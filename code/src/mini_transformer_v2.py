#!/usr/bin/env python3
"""
mini_transformer_v2.py — 升级版 GPT 风格语言模型 (纯 NumPy)

v2 升级 (相对 v1 mini_transformer_lm.py):
  ✅ Multi-Head Attention (4 heads, d_head=32)
  ✅ 多层堆叠 (3 Transformer Blocks)
  ✅ Pre-LN LayerNorm (子层前归一化)
  ✅ GELU 激活函数 (替代 ReLU)
  ✅ 数值梯度校验 (--grad-check)

架构:
  Embedding → [LN→MultiHeadAttn→+x→LN→FFN(GELU)→+x] × 3 → Final LN → LM Head
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
except ModuleNotFoundError as exc:
    print("This demo needs numpy. Run: python3 -m pip install numpy", file=sys.stderr)
    raise exc

Array = np.ndarray

# ============================================================
# 辅助函数
# ============================================================

def softmax(x: Array, axis: int = -1) -> Array:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu(x: Array) -> Array:
    """GELU: tanh 近似 (GPT-2 同款)"""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def gelu_grad(x: Array) -> Array:
    """GELU 解析导数"""
    c = np.sqrt(2.0 / np.pi)
    a = 0.044715
    arg = c * (x + a * x**3)
    tanh_val = np.tanh(arg)
    sech2 = 1.0 / np.cosh(arg)**2
    return 0.5 * (1.0 + tanh_val) + 0.5 * x * sech2 * c * (1.0 + 3.0 * a * x**2)


def layer_norm_forward(x: Array, gamma: Array, beta: Array, eps: float = 1e-5
                       ) -> Tuple[Array, Tuple[Array, Array, Array, Array, float]]:
    """LayerNorm 前向。返回 (output, (x, mean, var, x_hat, eps))"""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return x_hat * gamma + beta, (x, mean, var, x_hat, eps)


def layer_norm_backward(dout: Array, cache: Tuple, gamma: Array
                        ) -> Tuple[Array, Array, Array]:
    """LayerNorm 反向。返回 (dx, dgamma, dbeta)"""
    x_orig, mean, var, x_hat, eps = cache
    N_feat = x_orig.shape[-1]

    dgamma = (dout * x_hat).sum(axis=(0, 1))
    dbeta = dout.sum(axis=(0, 1))

    dx_hat = dout * gamma
    dvar = (dx_hat * (x_orig - mean) * (-0.5) * (var + eps)**(-1.5)).sum(axis=-1, keepdims=True)
    dmean = (dx_hat * (-1.0 / np.sqrt(var + eps))).sum(axis=-1, keepdims=True)
    # (x_orig - mean).sum(axis=-1) 解析上为0, 跳过以加速

    dx = dx_hat / np.sqrt(var + eps) + dvar * 2.0 * (x_orig - mean) / N_feat + dmean / N_feat
    return dx, dgamma, dbeta


def cross_entropy_with_grad(logits: Array, targets: Array) -> Tuple[float, Array]:
    """返回 (loss, dlogits) — 与 v1 完全一致"""
    B, S, V = logits.shape
    flat_logits = logits.reshape(B * S, V)
    flat_targets = targets.reshape(B * S)
    probs = softmax(flat_logits, axis=-1)
    picked = probs[np.arange(flat_targets.size), flat_targets]
    loss = -float(np.mean(np.log(picked + 1e-12)))
    dlogits = probs.copy()
    dlogits[np.arange(flat_targets.size), flat_targets] -= 1.0
    dlogits /= flat_targets.size
    return loss, dlogits.reshape(B, S, V)


# ============================================================
# CharTokenizer (与 v1 完全一致)
# ============================================================

@dataclass
class CharTokenizer:
    chars: List[str]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(chars=sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def stoi(self) -> Dict[str, int]:
        return {ch: i for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> Array:
        stoi = self.stoi
        fallback = stoi.get(" ", 0)
        return np.array([stoi.get(ch, fallback) for ch in text], dtype=np.int64)

    def decode(self, ids: Array | List[int]) -> str:
        return "".join(self.chars[int(i)] for i in ids)


# ============================================================
# BPE Tokenizer — 子词分词，压缩率 50-70%
# ============================================================

class BPETokenizer:
    """BPE 子词分词器（纯 Python，零依赖）

    用法:
        tok = BPETokenizer()
        tok.train(corpus_text, vocab_size=2000)
        ids = tok.encode("用户画像：U1001")
        text = tok.decode(ids)
    """

    def __init__(self):
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self._base_chars: set[str] = set()

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """从语料学习 BPE 合并规则"""
        words = text.split()
        corpus = [list(w) + ["</w>"] for w in words]
        chars = set()
        for w in corpus:
            for c in w:
                chars.add(c)
        self._base_chars = chars.copy()
        initial_vocab = len(chars)

        if vocab_size <= initial_vocab:
            if verbose:
                print(f"  BPE: 目标词表({vocab_size}) <= 字符数({initial_vocab})，跳过合并")
            self._build_vocab(corpus)
            return

        num_merges = vocab_size - initial_vocab
        for iteration in range(num_merges):
            pair_counts = Counter()
            for word in corpus:
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i+1])] += 1
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            self.merges.append(best_pair)
            merged = best_pair[0] + best_pair[1]
            for word in corpus:
                i, nw = 0, []
                while i < len(word):
                    if (i + 1 < len(word) and
                        word[i] == best_pair[0] and word[i+1] == best_pair[1]):
                        nw.append(merged); i += 2
                    else:
                        nw.append(word[i]); i += 1
                word[:] = nw

        self._build_vocab(corpus)

    def _build_vocab(self, corpus):
        """构建 token→id 映射（始终保留基础字符）"""
        all_tokens = set(self._base_chars)
        for w in corpus:
            for tok in w:
                all_tokens.add(tok)
        all_tokens = sorted(all_tokens)
        for i, tok in enumerate(all_tokens):
            self.vocab[tok] = i

    def encode(self, text: str) -> "np.ndarray":
        """编码文本 → token id 序列"""
        import numpy as np
        words = text.split()
        all_ids = []
        for word in words:
            tokens = list(word) + ["</w>"]
            for (a, b) in self.merges:
                merged = a + b
                i, nt = 0, []
                while i < len(tokens):
                    if (i + 1 < len(tokens) and
                        tokens[i] == a and tokens[i+1] == b):
                        nt.append(merged); i += 2
                    else:
                        nt.append(tokens[i]); i += 1
                tokens = nt
            for tok in tokens:
                all_ids.append(self.vocab.get(tok, 0))
        return np.array(all_ids, dtype=np.int64)

    def decode(self, ids: "Array | List[int]") -> str:
        """解码 token ids → 文本"""
        id_to_token = {v: k for k, v in self.vocab.items()}
        result = []
        for i in ids:
            tok = id_to_token.get(int(i), "?")
            if tok.endswith("</w>"):
                result.append(tok[:-4])
                result.append(" ")
            elif tok == "</w>":
                result.append(" ")
            else:
                result.append(tok)
        text = "".join(result).strip()
        while "  " in text:
            text = text.replace("  ", " ")
        return text

    def _build_vocab_from_scratch(self):
        """用当前 _base_chars + merges 重建 vocab（应对新增基础字符）"""
        # 模拟 corpus: 把所有基础字符作为"词"，然后应用 merges
        corpus = [[c] for c in sorted(self._base_chars)]
        for (a, b) in self.merges:
            merged = a + b
            for word in corpus:
                i, nw = 0, []
                while i < len(word):
                    if (i+1 < len(word) and word[i] == a and word[i+1] == b):
                        nw.append(merged); i += 2
                    else:
                        nw.append(word[i]); i += 1
                word[:] = nw
        self._build_vocab(corpus)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def chars(self) -> List[str]:
        """兼容 CharTokenizer 接口（用于保存基础字符集）"""
        return sorted(self._base_chars)


# ============================================================
# MiniTransformerV2
# ============================================================

class MiniTransformerV2:
    """多层 Multi-Head Transformer LM (Pre-LN + GELU)"""

    def __init__(self, vocab_size: int, block_size: int, embed_dim: int,
                 hidden_dim: int, num_heads: int, d_head: int, num_layers: int,
                 rng: np.random.Generator, params: Dict[str, Array] | None = None,
                 debug: bool = False):
        assert embed_dim == num_heads * d_head, \
            f"embed_dim({embed_dim}) != num_heads({num_heads}) * d_head({d_head})"
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.d_head = d_head
        self.num_layers = num_layers
        self.rng = rng
        self.debug = debug
        self.params = params if params is not None else self._init_params()

    # ---- 参数初始化 ----
    def _init_params(self) -> Dict[str, Array]:
        c, h, v = self.embed_dim, self.hidden_dim, self.vocab_size
        Nh, Dh = self.num_heads, self.d_head
        L = self.num_layers

        def normal(shape, scale):
            return self.rng.normal(0, scale, size=shape).astype(np.float64)

        p = {}
        # Global
        p["tok_emb"] = normal((v, c), 0.02)
        p["pos_emb"] = normal((self.block_size, c), 0.02)
        p["ln_final_g"] = np.ones(c, dtype=np.float64)
        p["ln_final_b"] = np.zeros(c, dtype=np.float64)
        p["Wlm"] = normal((c, v), 0.02)
        p["blm"] = np.zeros(v, dtype=np.float64)

        for i in range(L):
            # LayerNorm
            p[f"b{i}_ln1_g"] = np.ones(c, dtype=np.float64)
            p[f"b{i}_ln1_b"] = np.zeros(c, dtype=np.float64)
            p[f"b{i}_ln2_g"] = np.ones(c, dtype=np.float64)
            p[f"b{i}_ln2_b"] = np.zeros(c, dtype=np.float64)
            # Multi-Head Attention (per-head QKV)
            for h_idx in range(Nh):
                p[f"b{i}_Wq_{h_idx}"] = normal((c, Dh), 1.0 / math.sqrt(c))
                p[f"b{i}_Wk_{h_idx}"] = normal((c, Dh), 1.0 / math.sqrt(c))
                p[f"b{i}_Wv_{h_idx}"] = normal((c, Dh), 1.0 / math.sqrt(c))
            p[f"b{i}_Wo"] = normal((c, c), 1.0 / math.sqrt(c))
            p[f"b{i}_bo"] = np.zeros(c, dtype=np.float64)
            # FFN (GELU)
            p[f"b{i}_W1"] = normal((c, h), 1.0 / math.sqrt(c))
            p[f"b{i}_b1"] = np.zeros(h, dtype=np.float64)
            p[f"b{i}_W2"] = normal((h, c), 1.0 / math.sqrt(h))
            p[f"b{i}_b2"] = np.zeros(c, dtype=np.float64)

        return p

    # ---- Forward Pass ----
    def forward(self, idx: Array) -> Tuple[Array, Dict]:
        p = self.params
        B, S = idx.shape
        C = self.embed_dim

        # Embedding
        tok_emb = p["tok_emb"][idx]       # (B, S, C)
        pos_emb = p["pos_emb"][:S]        # (S, C)
        x = tok_emb + pos_emb              # (B, S, C)

        block_caches = []

        for i in range(self.num_layers):
            bc = {"x_in": x}

            # --- LN1 + Multi-Head Attention ---
            x_ln1, ln1_cache = layer_norm_forward(x, p[f"b{i}_ln1_g"], p[f"b{i}_ln1_b"])
            bc["x_ln1"] = x_ln1
            bc["ln1_cache"] = ln1_cache

            head_outs, head_caches = [], []
            for h_idx in range(self.num_heads):
                qh = x_ln1 @ p[f"b{i}_Wq_{h_idx}"]    # (B, S, Dh)
                kh = x_ln1 @ p[f"b{i}_Wk_{h_idx}"]
                vh = x_ln1 @ p[f"b{i}_Wv_{h_idx}"]

                scores_h = qh @ np.swapaxes(kh, -1, -2) / math.sqrt(self.d_head)
                mask = np.tril(np.ones((S, S), dtype=bool))
                scores_h = np.where(mask[None, :, :], scores_h, -1e9)
                att_h = softmax(scores_h, axis=-1)
                out_h = att_h @ vh

                head_outs.append(out_h)
                head_caches.append({"q": qh, "k": kh, "v": vh, "att": att_h})

            att_concat = np.concatenate(head_outs, axis=-1)   # (B, S, C)
            bc["att_concat"] = att_concat
            bc["head_caches"] = head_caches

            proj = att_concat @ p[f"b{i}_Wo"] + p[f"b{i}_bo"]
            h_val = x + proj
            bc["h"] = h_val

            # --- LN2 + FFN (GELU) ---
            h_ln2, ln2_cache = layer_norm_forward(h_val, p[f"b{i}_ln2_g"], p[f"b{i}_ln2_b"])
            bc["h_ln2"] = h_ln2
            bc["ln2_cache"] = ln2_cache

            ff_pre = h_ln2 @ p[f"b{i}_W1"] + p[f"b{i}_b1"]   # (B, S, H)
            ff = gelu(ff_pre)                                   # (B, S, H)
            bc["ff_pre"] = ff_pre
            bc["ff"] = ff

            ff_out = ff @ p[f"b{i}_W2"] + p[f"b{i}_b2"]
            x = h_val + ff_out
            bc["out"] = x

            block_caches.append(bc)

        # Final LN + LM Head
        x_final_ln, final_ln_cache = layer_norm_forward(x, p["ln_final_g"], p["ln_final_b"])
        logits = x_final_ln @ p["Wlm"] + p["blm"]

        gcache = {
            "idx": idx, "x_final": x, "x_final_ln": x_final_ln,
            "final_ln_cache": final_ln_cache, "block_caches": block_caches,
        }
        return logits, gcache

    # ---- Backward Pass ----
    def loss_and_grads(self, idx: Array, targets: Array
                       ) -> Tuple[float, Dict[str, Array]]:
        logits, gcache = self.forward(idx)
        loss, dlogits = cross_entropy_with_grad(logits, targets)

        p = self.params
        B, S = idx.shape
        C, Nh, Dh, L = self.embed_dim, self.num_heads, self.d_head, self.num_layers
        grads = {name: np.zeros_like(val) for name, val in p.items()}

        # ====== LM Head ======
        x_final_ln = gcache["x_final_ln"]          # (B*S, C)
        dlogits_flat = dlogits.reshape(B * S, -1)   # (B*S, V)
        xln_flat = x_final_ln.reshape(B * S, C)
        grads["Wlm"] = xln_flat.T @ dlogits_flat   # (C, V)
        grads["blm"] = dlogits.sum(axis=(0, 1))    # (V,)
        dx_final_ln = dlogits @ p["Wlm"].T          # (B, S, C)

        # ====== Final LN ======
        dx, dg, db = layer_norm_backward(dx_final_ln, gcache["final_ln_cache"],
                                         p["ln_final_g"])
        grads["ln_final_g"] = dg
        grads["ln_final_b"] = db

        # ====== Reverse-order block backward ======
        for i in range(L - 1, -1, -1):
            bc = gcache["block_caches"][i]
            dout = dx   # (B, S, C)

            # -- 2) FFN Backward --
            # out = h + ff_out → dh2 = dout, dff_out = dout
            dh_val = dout
            dff_out = dout

            ff = bc["ff"]
            grads[f"b{i}_W2"] = ff.reshape(B*S, -1).T @ dff_out.reshape(B*S, C)
            grads[f"b{i}_b2"] = dff_out.sum(axis=(0, 1))
            dff = dff_out @ p[f"b{i}_W2"].T                # (B, S, H)

            dff_pre = dff * gelu_grad(bc["ff_pre"])         # (B, S, H)

            h_ln2 = bc["h_ln2"]
            grads[f"b{i}_W1"] = h_ln2.reshape(B*S, C).T @ dff_pre.reshape(B*S, -1)
            grads[f"b{i}_b1"] = dff_pre.sum(axis=(0, 1))
            dh_ln2 = dff_pre @ p[f"b{i}_W1"].T              # (B, S, C)

            # LN2 backward
            dh_ln, dg2, db2 = layer_norm_backward(dh_ln2, bc["ln2_cache"],
                                                   p[f"b{i}_ln2_g"])
            grads[f"b{i}_ln2_g"] = dg2
            grads[f"b{i}_ln2_b"] = db2
            dh_val += dh_ln   # residual + LN path combine at h

            # -- 1) Attention Backward --
            # h = x + proj → dproj = dh_val, dx_block = dh_val
            dproj = dh_val
            dx_block = dh_val.copy()

            att_concat = bc["att_concat"]
            grads[f"b{i}_Wo"] = (att_concat.reshape(B*S, C).T
                                 @ dproj.reshape(B*S, C))
            grads[f"b{i}_bo"] = dproj.sum(axis=(0, 1))
            datt_concat = dproj @ p[f"b{i}_Wo"].T           # (B, S, C)

            # Per-head backward
            x_ln1 = bc["x_ln1"]
            dx_ln1 = np.zeros_like(x_ln1)
            mask = np.tril(np.ones((S, S), dtype=bool))

            for h_idx in range(Nh):
                start = h_idx * Dh
                end = (h_idx + 1) * Dh
                dout_h = datt_concat[:, :, start:end]       # (B, S, Dh)
                hc = bc["head_caches"][h_idx]

                datt_h = np.matmul(dout_h, np.swapaxes(hc["v"], -1, -2))
                dv_h = np.matmul(np.swapaxes(hc["att"], -1, -2), dout_h)

                dscores_h = (hc["att"] * (datt_h - np.sum(datt_h * hc["att"],
                                                          axis=-1, keepdims=True)))
                dscores_h *= mask[None, :, :]

                scale = 1.0 / math.sqrt(Dh)
                dq_h = np.matmul(dscores_h, hc["k"]) * scale
                dk_h = np.matmul(np.swapaxes(dscores_h, -1, -2), hc["q"]) * scale

                xln1_flat = x_ln1.reshape(B * S, C)
                grads[f"b{i}_Wq_{h_idx}"] = xln1_flat.T @ dq_h.reshape(B*S, Dh)
                grads[f"b{i}_Wk_{h_idx}"] = xln1_flat.T @ dk_h.reshape(B*S, Dh)
                grads[f"b{i}_Wv_{h_idx}"] = xln1_flat.T @ dv_h.reshape(B*S, Dh)

                dx_ln1 += (dq_h @ p[f"b{i}_Wq_{h_idx}"].T
                           + dk_h @ p[f"b{i}_Wk_{h_idx}"].T
                           + dv_h @ p[f"b{i}_Wv_{h_idx}"].T)

            # LN1 backward
            dx_ln, dg1, db1 = layer_norm_backward(dx_ln1, bc["ln1_cache"],
                                                   p[f"b{i}_ln1_g"])
            grads[f"b{i}_ln1_g"] = dg1
            grads[f"b{i}_ln1_b"] = db1
            dx_block += dx_ln

            dx = dx_block   # upstream to previous block

        # ====== Embedding Gradients ======
        np.add.at(grads["tok_emb"], gcache["idx"], dx)
        grads["pos_emb"][:S] = dx.sum(axis=0)

        return loss, grads

    # ---- Generate (与 v1 类似) ----
    def generate(self, start_ids: Array, max_new_tokens: int,
                 temperature: float, top_k: int | None) -> Array:
        ids = [int(i) for i in start_ids]
        if not ids:
            ids = [int(self.rng.integers(0, self.vocab_size))]
        for _ in range(max_new_tokens):
            context = np.array(ids[-self.block_size:], dtype=np.int64)[None, :]
            logits, _ = self.forward(context)
            next_logits = logits[0, -1] / max(temperature, 1e-6)
            if top_k is not None and 0 < top_k < self.vocab_size:
                keep = np.argpartition(next_logits, -top_k)[-top_k:]
                filtered = np.full_like(next_logits, -1e9)
                filtered[keep] = next_logits[keep]
                next_logits = filtered
            probs = softmax(next_logits[None, :], axis=-1)[0]
            next_id = int(self.rng.choice(self.vocab_size, p=probs))
            ids.append(next_id)
        return np.array(ids, dtype=np.int64)


# ============================================================
# 优化器 & 工具
# ============================================================

class Adam:
    def __init__(self, params: Dict[str, Array], lr: float) -> None:
        self.lr = lr; self.t = 0
        self.m = {n: np.zeros_like(v) for n, v in params.items()}
        self.v = {n: np.zeros_like(v) for n, v in params.items()}

    def step(self, params: Dict[str, Array], grads: Dict[str, Array]) -> None:
        self.t += 1; b1, b2, eps = 0.9, 0.999, 1e-8
        for name in params:
            if name not in grads: continue
            g = grads[name]
            self.m[name] = b1 * self.m[name] + (1 - b1) * g
            self.v[name] = b2 * self.v[name] + (1 - b2) * g * g
            mh = self.m[name] / (1 - b1**self.t)
            vh = self.v[name] / (1 - b2**self.t)
            params[name] -= self.lr * mh / (np.sqrt(vh) + eps)


def learning_rate_at_step(step: int, base_lr: float, min_lr: float,
                          warmup_steps: int, total_steps: int,
                          schedule: str) -> float:
    """训练调度：先 warmup 稳住起步，再 cosine decay 细致收敛。"""
    if schedule == "constant":
        return base_lr
    if schedule != "warmup_cosine":
        raise ValueError(f"unknown lr schedule: {schedule}")
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def clip_grad_norm(grads: Dict[str, Array], max_norm: float) -> float:
    norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for g in grads.values(): g *= scale
    return norm


def sample_batch(ids: Array, batch_size: int, block_size: int,
                 rng: np.random.Generator) -> Tuple[Array, Array]:
    high = len(ids) - block_size - 1
    if high <= 0:
        raise ValueError("dataset too short for block_size")
    starts = rng.integers(0, high, size=batch_size)
    x = np.stack([ids[i:i+block_size] for i in starts])
    y = np.stack([ids[i+1:i+block_size+1] for i in starts])
    return x, y


# ---- Checkpoint ----
def save_checkpoint(path: Path, model: MiniTransformerV2,
                    tokenizer: "CharTokenizer | BPETokenizer") -> None:
    import json as _json
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vocab_size": np.array(model.vocab_size),
        "block_size": np.array(model.block_size),
        "embed_dim": np.array(model.embed_dim),
        "hidden_dim": np.array(model.hidden_dim),
        "num_heads": np.array(model.num_heads),
        "d_head": np.array(model.d_head),
        "num_layers": np.array(model.num_layers),
    }
    if isinstance(tokenizer, BPETokenizer):
        payload["tokenizer_type"] = np.array("bpe")
        payload["bpe_vocab_json"] = np.array(_json.dumps(tokenizer.vocab))
        payload["bpe_merges_json"] = np.array(_json.dumps(tokenizer.merges))
        payload["bpe_base_chars"] = np.array(sorted(tokenizer._base_chars))
    else:
        payload["tokenizer_type"] = np.array("char")
        payload["chars"] = np.array(tokenizer.chars)

    payload.update({f"p_{n}": v for n, v in model.params.items()})
    np.savez(path, **payload)


def load_checkpoint(path: Path, seed: int) -> Tuple[MiniTransformerV2,
                                                      "CharTokenizer | BPETokenizer"]:
    import json as _json
    data = np.load(path, allow_pickle=False)
    tk_type = str(data.get("tokenizer_type", "char"))

    if tk_type == "bpe":
        tokenizer = BPETokenizer()
        tokenizer.vocab = _json.loads(str(data["bpe_vocab_json"]))
        tokenizer.merges = [tuple(p) for p in _json.loads(str(data["bpe_merges_json"]))]
        tokenizer._base_chars = set(str(c) for c in data["bpe_base_chars"].tolist())
    else:
        tokenizer = CharTokenizer(chars=[str(ch) for ch in data["chars"].tolist()])

    params = {n[2:]: data[n].copy() for n in data.files if n.startswith("p_")}
    rng = np.random.default_rng(seed)
    model = MiniTransformerV2(
        vocab_size=int(data["vocab_size"]), block_size=int(data["block_size"]),
        embed_dim=int(data["embed_dim"]), hidden_dim=int(data["hidden_dim"]),
        num_heads=int(data["num_heads"]), d_head=int(data["d_head"]),
        num_layers=int(data["num_layers"]), rng=rng, params=params)
    return model, tokenizer


# ---- 数值梯度校验 ----
def numerical_gradient_check(model: MiniTransformerV2, idx: Array, targets: Array,
                             eps: float = 1e-5, rtol: float = 1e-4):
    """方向导数法校验所有参数的梯度"""
    _, analytical = model.loss_and_grads(idx, targets)
    all_ok = True

    for name in sorted(model.params.keys()):
        param = model.params[name]
        # 随机方向向量
        u = model.rng.normal(0, 1, size=param.shape).astype(np.float64)
        u_norm = np.sqrt(np.sum(u * u))
        if u_norm < 1e-15: continue
        u /= u_norm

        # loss(w + ε*u)
        orig = param.copy()
        param[:] = orig + eps * u
        logits_p, _ = model.forward(idx)
        loss_p, _ = cross_entropy_with_grad(logits_p, targets)

        # loss(w - ε*u)
        param[:] = orig - eps * u
        logits_m, _ = model.forward(idx)
        loss_m, _ = cross_entropy_with_grad(logits_m, targets)

        param[:] = orig  # restore

        num_grad = (loss_p - loss_m) / (2 * eps)
        ana_grad = float(np.sum(analytical[name] * u))
        denom = abs(num_grad) + abs(ana_grad) + 1e-15
        rel_err = abs(num_grad - ana_grad) / denom

        status = "OK" if rel_err < rtol else "FAIL"
        if status == "FAIL": all_ok = False
        marker = "" if rel_err < rtol else f"  <<< MISMATCH (rtol={rtol})"
        print(f"  [{status}] {name:<28s}  num={num_grad:+.6e}  ana={ana_grad:+.6e}  "
              f"rel_err={rel_err:.2e}{marker}")

    return all_ok


# ============================================================
# CLI Commands
# ============================================================

def train_command(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)

    # Load data
    text = Path(args.data).read_text(encoding="utf-8")

    # Init or load model
    if args.init_from:
        model, tokenizer = load_checkpoint(Path(args.init_from), args.seed)
        model.debug = args.debug
    else:
        # Build tokenizer
        if args.tokenizer == "bpe":
            tokenizer = BPETokenizer()
            # 在子集上训练合并规则（速度快，规则泛化好）
            train_sample = text[:args.bpe_train_chars] if len(text) > args.bpe_train_chars else text
            print(f"BPE: training on {len(train_sample)} chars sample "
                  f"(full corpus={len(text)} chars)...")
            tokenizer.train(train_sample, vocab_size=args.bpe_vocab_size, verbose=True)
            # 确保全量语料的所有字符都在基础词表中（避免 OOV → #）
            all_chars = set(text)
            missing = all_chars - tokenizer._base_chars
            if missing:
                tokenizer._base_chars |= missing
                tokenizer._build_vocab_from_scratch()
            print(f"BPE: vocab={tokenizer.vocab_size}, merges={len(tokenizer.merges)}"
                  f"{' (+' + str(len(missing)) + ' chars from full corpus)' if missing else ''}")
        else:
            tokenizer = CharTokenizer.from_text(text)

        model = MiniTransformerV2(
            vocab_size=tokenizer.vocab_size, block_size=args.block_size,
            embed_dim=args.embed_dim, hidden_dim=args.hidden_dim,
            num_heads=args.num_heads, d_head=args.d_head,
            num_layers=args.num_layers, rng=rng, debug=args.debug)

    ids = tokenizer.encode(text)

    # Gradient check
    if args.grad_check:
        print("=== Numerical Gradient Check ===")
        x_chk, y_chk = sample_batch(ids, 2, min(8, args.block_size), rng)
        ok = numerical_gradient_check(model, x_chk, y_chk)
        if not ok:
            print("\n❌ Gradient check FAILED. Aborting training.")
            return
        print("✅ All gradients verified!\n")

    optimizer = Adam(model.params, lr=args.lr)

    print(f"data chars: {len(text)} | vocab: {tokenizer.vocab_size}")
    print(f"model: L={args.num_layers}, heads={args.num_heads}, "
          f"embed={args.embed_dim}, hidden={args.hidden_dim}, "
          f"steps={args.steps}")
    print(f"lr: schedule={args.lr_schedule}, base={args.lr}, "
          f"min={args.min_lr}, warmup_steps={args.warmup_steps}")
    total_params = sum(int(np.prod(v.shape)) for v in model.params.values())
    print(f"params: {total_params:,}")

    train_start_time = time.perf_counter()
    last_log_time = train_start_time
    last_log_step = 0

    for step in range(1, args.steps + 1):
        step_start_time = time.perf_counter()
        x, y = sample_batch(ids, args.batch_size, args.block_size, rng)
        loss, grads = model.loss_and_grads(x, y)
        gn = clip_grad_norm(grads, args.grad_clip)
        optimizer.lr = learning_rate_at_step(
            step, args.lr, args.min_lr, args.warmup_steps,
            args.steps, args.lr_schedule)
        optimizer.step(model.params, grads)
        step_sec = time.perf_counter() - step_start_time

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            now = time.perf_counter()
            interval_steps = step - last_log_step
            avg_step_sec = (now - last_log_time) / max(interval_steps, 1)
            elapsed_sec = now - train_start_time
            print(
                f"step {step:5d} | loss {loss:.4f} | grad_norm {gn:.2f} "
                f"| lr {optimizer.lr:.6f} "
                f"| step_sec {step_sec:.3f} | avg_step_sec {avg_step_sec:.3f} "
                f"| elapsed_sec {elapsed_sec:.1f}"
            )
            last_log_time = now
            last_log_step = step

    # Save
    out_path = Path(args.out)
    save_checkpoint(out_path, model, tokenizer)
    print(f"saved: {out_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M")
    stem, suffix = out_path.stem, out_path.suffix
    ts_path = out_path.with_name(f"{stem}_{ts}{suffix}")
    save_checkpoint(ts_path, model, tokenizer)
    print(f"timestamp copy: {ts_path}")

    # Sample
    prompt_ids = tokenizer.encode(args.sample_prompt)
    generated = model.generate(prompt_ids, args.sample_tokens,
                               args.temperature, args.top_k)
    print("\n--- sample ---")
    print(tokenizer.decode(generated))


def generate_command(args: argparse.Namespace) -> None:
    model, tokenizer = load_checkpoint(Path(args.model), seed=args.seed)
    model.debug = args.debug
    prompt_ids = tokenizer.encode(args.prompt)
    generated = model.generate(prompt_ids, args.max_new_tokens,
                               args.temperature, args.top_k)
    result = tokenizer.decode(generated)
    if args.stop_token and args.stop_token in result:
        result = result.split(args.stop_token)[0] + args.stop_token
    print(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini Transformer v2 — Multi-Head + Multi-Layer + Pre-LN + GELU")
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data", default="data/train_data/all_train.txt")
    tr.add_argument("--out", default="checkpoints/mini_transformer_v2.npz")
    tr.add_argument("--init-from", default=None)
    tr.add_argument("--steps", type=int, default=1000)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--block-size", type=int, default=64)
    tr.add_argument("--embed-dim", type=int, default=128)
    tr.add_argument("--hidden-dim", type=int, default=512)
    tr.add_argument("--num-heads", type=int, default=4)
    tr.add_argument("--d-head", type=int, default=32)
    tr.add_argument("--num-layers", type=int, default=3)
    tr.add_argument("--lr", type=float, default=0.003)
    tr.add_argument("--lr-schedule", choices=["constant", "warmup_cosine"], default="constant")
    tr.add_argument("--warmup-steps", type=int, default=0)
    tr.add_argument("--min-lr", type=float, default=0.0003)
    tr.add_argument("--grad-clip", type=float, default=1.0)
    tr.add_argument("--log-every", type=int, default=50)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--sample-prompt", default="用户画像：U1001")
    tr.add_argument("--sample-tokens", type=int, default=120)
    tr.add_argument("--temperature", type=float, default=0.8)
    tr.add_argument("--top-k", type=int, default=20)
    tr.add_argument("--grad-check", action="store_true", default=False)
    tr.add_argument("--debug", action="store_true", default=False)
    tr.add_argument("--tokenizer", choices=["char", "bpe"], default="char",
                    help="分词器: char(字符级) / bpe(子词级)")
    tr.add_argument("--bpe-vocab-size", type=int, default=2000,
                    help="BPE 目标词表大小")
    tr.add_argument("--bpe-train-chars", type=int, default=80000,
                    help="BPE 训练用字符数（子集加速，默认80K）")
    tr.set_defaults(func=train_command)

    ge = sub.add_parser("generate")
    ge.add_argument("--model", default="checkpoints/mini_transformer_v2.npz")
    ge.add_argument("--prompt", default="问：用户U1001近期最可能的购买意图是什么？答：")
    ge.add_argument("--max-new-tokens", type=int, default=160)
    ge.add_argument("--temperature", type=float, default=0.8)
    ge.add_argument("--top-k", type=int, default=20)
    ge.add_argument("--stop-token", default=None)
    ge.add_argument("--seed", type=int, default=7)
    ge.add_argument("--debug", action="store_true", default=False)
    ge.set_defaults(func=generate_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
