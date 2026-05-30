#!/usr/bin/env python3
"""
A tiny GPT-style language model implemented with NumPy only.

This is intentionally small and educational. It trains a character-level
causal Transformer on a short text file, saves a checkpoint, then can sample
new text from that checkpoint.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
except ModuleNotFoundError as exc:  # pragma: no cover - helpful local message
    print(
        "This demo needs numpy. Run it with the bundled Codex Python, or install numpy:\n"
        "  python3 -m pip install numpy\n",
        file=sys.stderr,
    )
    raise exc


Array = np.ndarray


def softmax(x: Array, axis: int = -1) -> Array:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def cross_entropy_with_grad(logits: Array, targets: Array) -> Tuple[float, Array]:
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


@dataclass
class CharTokenizer:
    chars: List[str]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        return cls(chars=chars)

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


class MiniTransformerLM:
    """One-block causal Transformer language model.

    Architecture:
      token + position embeddings
      -> causal self-attention with a residual connection
      -> ReLU feed-forward network with a residual connection
      -> vocabulary projection
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        embed_dim: int,
        hidden_dim: int,
        rng: np.random.Generator,
        params: Dict[str, Array] | None = None,
        debug: bool = False,
    ) -> None:
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.rng = rng
        self.debug = debug
        self.params = params if params is not None else self._init_params()

    def _init_params(self) -> Dict[str, Array]:
        c = self.embed_dim
        h = self.hidden_dim
        v = self.vocab_size

        def normal(shape: Tuple[int, ...], scale: float) -> Array:
            return self.rng.normal(0.0, scale, size=shape).astype(np.float64)

        return {
            "tok_emb": normal((v, c), 0.02),
            "pos_emb": normal((self.block_size, c), 0.02),
            "Wq": normal((c, c), 1.0 / math.sqrt(c)),
            "Wk": normal((c, c), 1.0 / math.sqrt(c)),
            "Wv": normal((c, c), 1.0 / math.sqrt(c)),
            "Wo": normal((c, c), 1.0 / math.sqrt(c)),
            "bo": np.zeros(c, dtype=np.float64),
            "W1": normal((c, h), 1.0 / math.sqrt(c)),
            "b1": np.zeros(h, dtype=np.float64),
            "W2": normal((h, c), 1.0 / math.sqrt(h)),
            "b2": np.zeros(c, dtype=np.float64),
            "Wlm": normal((c, v), 0.02),
            "blm": np.zeros(v, dtype=np.float64),
        }

    def _debug_log(self, name: str, tensor: Array, show_first: bool = False) -> None:
        """Print shape + [min, max, mean] stats for a tensor."""
        if not self.debug:
            return
        stats = f"shape={tensor.shape}, min={tensor.min():.4f}, max={tensor.max():.4f}, mean={tensor.mean():.4f}"
        prefix = f"  [DEBUG] {name}: {stats}"
        if show_first and tensor.ndim >= 1:
            flat = tensor.reshape(-1)
            prefix += f", first_5={flat[:5].tolist()}"
        print(prefix)

    def forward(self, idx: Array) -> Tuple[Array, Dict[str, Array]]:
        p = self.params
        batch, steps = idx.shape
        if steps > self.block_size:
            raise ValueError(f"sequence length {steps} exceeds block_size {self.block_size}")

        if self.debug:
            print(f"\n{'='*60}")
            print(f"[DEBUG] FORWARD PASS — batch={batch}, steps={steps}")
            print(f"{'='*60}")

        # --- 1. Token + Position Embeddings ---
        tok_emb = p["tok_emb"][idx]          # (batch, steps, embed_dim)
        pos_emb = p["pos_emb"][:steps]       # (steps, embed_dim)
        x = tok_emb + pos_emb                 # (batch, steps, embed_dim)
        self._debug_log("1) tok_emb (indexed)", tok_emb)
        self._debug_log("1) pos_emb (sliced)", pos_emb)
        self._debug_log("1) x = tok_emb + pos_emb", x)

        # --- 2. Q, K, V projections ---
        q = x @ p["Wq"]                       # (batch, steps, embed_dim)
        k = x @ p["Wk"]
        v = x @ p["Wv"]
        self._debug_log("2) Q (x @ Wq)", q)
        self._debug_log("2) K (x @ Wk)", k)
        self._debug_log("2) V (x @ Wv)", v)

        # --- 3. Scaled dot-product attention scores ---
        scale = 1.0 / math.sqrt(self.embed_dim)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale  # (batch, steps, steps)
        self._debug_log("3) attention scores (Q·Kᵀ / √d)", scores)

        # --- 4. Causal mask: prevent attending to future tokens ---
        mask = np.tril(np.ones((steps, steps), dtype=bool))  # lower-triangle = True
        masked_scores = np.where(mask[None, :, :], scores, -1e9)
        self._debug_log("4) masked_scores (future → -1e9)", masked_scores)

        # --- 5. Attention weights (softmax over keys) ---
        att = softmax(masked_scores, axis=-1)  # (batch, steps, steps)
        self._debug_log("5) att (row-wise softmax)", att)
        if self.debug:
            # Show first row's attention distribution
            print(f"  [DEBUG] 5) first row att sum ≈ {att[0, 0, :steps].sum():.4f} (should be 1.0)")

        # --- 6. Weighted sum of values ---
        att_out = np.matmul(att, v)           # (batch, steps, embed_dim)
        self._debug_log("6) att_out (weighted V sum)", att_out)

        # --- 7. Output projection + residual ---
        proj = att_out @ p["Wo"] + p["bo"]
        h = x + proj                           # residual connection
        self._debug_log("7) proj (att_out @ Wo + bo)", proj)
        self._debug_log("7) h = x + proj (after residual)", h)

        # --- 8. Feed-forward network (ReLU) ---
        ff_pre = h @ p["W1"] + p["b1"]
        ff = np.maximum(ff_pre, 0.0)           # ReLU
        self._debug_log("8) ff_pre (before ReLU)", ff_pre)
        self._debug_log(f"8) ff (after ReLU), sparsity={(ff == 0).mean():.2%}", ff)

        # --- 9. FFN output + residual ---
        ff_out = ff @ p["W2"] + p["b2"]
        h2 = h + ff_out                        # residual connection
        self._debug_log("9) ff_out (ff @ W2 + b2)", ff_out)
        self._debug_log("9) h2 = h + ff_out (final hidden)", h2)

        # --- 10. LM Head: project to vocabulary ---
        logits = h2 @ p["Wlm"] + p["blm"]     # (batch, steps, vocab_size)
        self._debug_log("10) logits (project to vocab)", logits)
        if self.debug:
            print(f"{'='*60}\n")

        cache = {
            "idx": idx,
            "x": x,
            "q": q,
            "k": k,
            "v": v,
            "mask": mask,
            "att": att,
            "att_out": att_out,
            "h": h,
            "ff_pre": ff_pre,
            "ff": ff,
            "h2": h2,
        }
        return logits, cache

    def loss_and_grads(self, idx: Array, targets: Array) -> Tuple[float, Dict[str, Array]]:
        logits, cache = self.forward(idx)
        loss, dlogits = cross_entropy_with_grad(logits, targets)

        p = self.params
        c = self.embed_dim
        batch, steps = idx.shape
        grads = {name: np.zeros_like(value) for name, value in p.items()}

        if self.debug:
            print(f"[DEBUG] BACKWARD PASS")
            print(f"  loss={loss:.4f}, dlogits shape={dlogits.shape}")
            print(f"  dlogits stats: min={dlogits.min():.6f}, max={dlogits.max():.6f}, mean={dlogits.mean():.10f}")

        h2 = cache["h2"]
        dlogits_flat = dlogits.reshape(batch * steps, self.vocab_size)
        h2_flat = h2.reshape(batch * steps, c)
        grads["Wlm"] = h2_flat.T @ dlogits_flat
        grads["blm"] = dlogits.sum(axis=(0, 1))
        dh2 = dlogits @ p["Wlm"].T
        self._debug_grad("dlogits → LM head", grads["Wlm"], grads["blm"], dh2, names="Wlm,blm,upstream")

        # h2 = h + ff_out
        dh = dh2.copy()
        dff_out = dh2

        ff = cache["ff"]
        grads["W2"] = ff.reshape(batch * steps, self.hidden_dim).T @ dff_out.reshape(batch * steps, c)
        grads["b2"] = dff_out.sum(axis=(0, 1))
        dff = dff_out @ p["W2"].T
        self._debug_grad("dff_out → FFN-W2", grads["W2"], grads["b2"], dff, names="W2,b2,upstream")

        ff_pre = cache["ff_pre"]
        dff_pre = dff * (ff_pre > 0.0)
        h = cache["h"]
        grads["W1"] = h.reshape(batch * steps, c).T @ dff_pre.reshape(batch * steps, self.hidden_dim)
        grads["b1"] = dff_pre.sum(axis=(0, 1))
        dh += dff_pre @ p["W1"].T
        self._debug_grad("dff_pre → FFN-W1", grads["W1"], grads["b1"], dh, names="W1,b1,upstream")

        # h = x + proj
        dx = dh.copy()
        dproj = dh

        att_out = cache["att_out"]
        grads["Wo"] = att_out.reshape(batch * steps, c).T @ dproj.reshape(batch * steps, c)
        grads["bo"] = dproj.sum(axis=(0, 1))
        datt_out = dproj @ p["Wo"].T
        self._debug_grad("dproj → Wo", grads["Wo"], grads["bo"], datt_out, names="Wo,bo,upstream")

        att = cache["att"]
        v = cache["v"]
        datt = np.matmul(datt_out, np.swapaxes(v, -1, -2))
        dv = np.matmul(np.swapaxes(att, -1, -2), datt_out)

        # softmax backward for each attention row
        dscores = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))
        dscores *= cache["mask"][None, :, :]

        if self.debug:
            print(f"  [DEBUG] softmax backward: datt→dscores max={dscores.max():.6f}, min={dscores.min():.6f}")

        q = cache["q"]
        k = cache["k"]
        scale = 1.0 / math.sqrt(c)
        dq = np.matmul(dscores, k) * scale
        dk = np.matmul(np.swapaxes(dscores, -1, -2), q) * scale

        x = cache["x"]
        x_flat = x.reshape(batch * steps, c)
        grads["Wq"] = x_flat.T @ dq.reshape(batch * steps, c)
        grads["Wk"] = x_flat.T @ dk.reshape(batch * steps, c)
        grads["Wv"] = x_flat.T @ dv.reshape(batch * steps, c)
        self._debug_grad("attention QKV", grads["Wq"], grads["Wk"], grads["Wv"], names="Wq,Wk,Wv")

        dx += dq @ p["Wq"].T
        dx += dk @ p["Wk"].T
        dx += dv @ p["Wv"].T

        np.add.at(grads["tok_emb"], cache["idx"], dx)
        grads["pos_emb"][:steps] = dx.sum(axis=0)
        self._debug_grad("dx → tok_emb/pos_emb", grads["tok_emb"], grads["pos_emb"], dx, names="tok_emb,pos_emb,upstream")

        # Summary of all gradients
        if self.debug:
            print(f"\n[DEBUG] GRADIENT SUMMARY:")
            for name, grad in grads.items():
                print(f"  {name:10s} shape={str(grad.shape):20s} |g|_max={np.abs(grad).max():.6f}, |g|_mean={np.abs(grad).mean():.8f}")
            print()

        return loss, grads

    def _debug_grad(self, stage: str, *arrs: Array, names: str | None = None) -> None:
        """Log gradient stats for one or more arrays."""
        if not self.debug:
            return
        parts = []
        label_list = names.split(",") if names else [f"arr{i}" for i in range(len(arrs))]
        for label, arr in zip(label_list, arrs):
            label = label.strip()
            abs_arr = np.abs(arr)
            parts.append(f"|d{label}|_max={abs_arr.max():.6f}, |d{label}|_mean={abs_arr.mean():.8f}")
        print(f"  [DEBUG] {stage}: {'  '.join(parts)}")

    def generate(
        self,
        start_ids: Array,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
    ) -> Array:
        ids = [int(i) for i in start_ids]
        if not ids:
            ids = [int(self.rng.integers(0, self.vocab_size))]

        if self.debug:
            print(f"[DEBUG] GENERATE: start_len={len(ids)}, max_new={max_new_tokens}, "
                  f"temp={temperature}, top_k={top_k}")

        for step in range(max_new_tokens):
            context = np.array(ids[-self.block_size :], dtype=np.int64)[None, :]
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

            if self.debug:
                top5_idx = np.argpartition(next_logits, -5)[-5:]
                top5_idx = top5_idx[np.argsort(-next_logits[top5_idx])]
                top5_info = ", ".join(
                    f"id={i}(p={probs[i]:.3f})" for i in top5_idx
                )
                print(f"  [DEBUG] step={step:3d}: picked_id={next_id:4d}, prob={probs[next_id]:.4f}")
                print(f"          top5: [{top5_info}]")
        return np.array(ids, dtype=np.int64)


class Adam:
    def __init__(self, params: Dict[str, Array], lr: float) -> None:
        self.lr = lr
        self.t = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(self, params: Dict[str, Array], grads: Dict[str, Array]) -> None:
        self.t += 1
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        for name, param in params.items():
            grad = grads[name]
            self.m[name] = beta1 * self.m[name] + (1.0 - beta1) * grad
            self.v[name] = beta2 * self.v[name] + (1.0 - beta2) * (grad * grad)
            m_hat = self.m[name] / (1.0 - beta1**self.t)
            v_hat = self.v[name] / (1.0 - beta2**self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


def clip_grad_norm(grads: Dict[str, Array], max_norm: float) -> float:
    norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for grad in grads.values():
            grad *= scale
    return norm


def sample_batch(ids: Array, batch_size: int, block_size: int, rng: np.random.Generator) -> Tuple[Array, Array]:
    high = len(ids) - block_size - 1
    if high <= 0:
        raise ValueError("dataset is too short for the chosen block_size")
    starts = rng.integers(0, high, size=batch_size)
    x = np.stack([ids[i : i + block_size] for i in starts])
    y = np.stack([ids[i + 1 : i + block_size + 1] for i in starts])
    return x, y


def save_checkpoint(path: Path, model: MiniTransformerLM, tokenizer: CharTokenizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "chars": np.array(tokenizer.chars),
        "vocab_size": np.array(model.vocab_size),
        "block_size": np.array(model.block_size),
        "embed_dim": np.array(model.embed_dim),
        "hidden_dim": np.array(model.hidden_dim),
    }
    payload.update({f"p_{name}": value for name, value in model.params.items()})
    np.savez(path, **payload)


def load_checkpoint(path: Path, seed: int) -> Tuple[MiniTransformerLM, CharTokenizer]:
    data = np.load(path, allow_pickle=False)
    tokenizer = CharTokenizer(chars=[str(ch) for ch in data["chars"].tolist()])
    params = {name[2:]: data[name].copy() for name in data.files if name.startswith("p_")}
    rng = np.random.default_rng(seed)
    model = MiniTransformerLM(
        vocab_size=int(data["vocab_size"]),
        block_size=int(data["block_size"]),
        embed_dim=int(data["embed_dim"]),
        hidden_dim=int(data["hidden_dim"]),
        rng=rng,
        params=params,
    )
    return model, tokenizer


def train_command(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    text = Path(args.data).read_text(encoding="utf-8")

    if args.init_from:
        model, tokenizer = load_checkpoint(Path(args.init_from), seed=args.seed)
        model.debug = args.debug
        print(f"loaded checkpoint: {args.init_from}")
    else:
        tokenizer = CharTokenizer.from_text(text)
        model = MiniTransformerLM(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            rng=rng,
            debug=args.debug,
        )

    ids = tokenizer.encode(text)
    optimizer = Adam(model.params, lr=args.lr)

    print(f"data chars: {len(text)} | vocab: {tokenizer.vocab_size}")
    print(
        f"model: block={model.block_size}, embed={model.embed_dim}, hidden={model.hidden_dim}, "
        f"steps={args.steps}"
    )
    if args.debug:
        print("DEBUG mode enabled — detailed logs will be printed for the first 2 steps only")
        print()

    train_start_time = time.perf_counter()
    last_log_time = train_start_time
    last_log_step = 0

    for step in range(1, args.steps + 1):
        step_start_time = time.perf_counter()
        x, y = sample_batch(ids, args.batch_size, args.block_size, rng)
        loss, grads = model.loss_and_grads(x, y)
        grad_norm = clip_grad_norm(grads, args.grad_clip)
        optimizer.step(model.params, grads)
        step_sec = time.perf_counter() - step_start_time

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            now = time.perf_counter()
            interval_steps = step - last_log_step
            avg_step_sec = (now - last_log_time) / max(interval_steps, 1)
            elapsed_sec = now - train_start_time
            print(
                f"step {step:4d} | loss {loss:.4f} | grad_norm {grad_norm:.2f} "
                f"| step_sec {step_sec:.3f} | avg_step_sec {avg_step_sec:.3f} "
                f"| elapsed_sec {elapsed_sec:.1f}"
            )
            last_log_time = now
            last_log_step = step
            if args.debug:
                print(f"  [DEBUG] Parameter stats after optimizer step:")
                for name, param in model.params.items():
                    print(f"    {name:10s} shape={str(param.shape):20s} |p|_max={np.abs(param).max():.6f}, |p|_mean={np.abs(param).mean():.8f}")
                print()

        # Only show full forward/backward debug for first 2 steps to avoid flooding
        if args.debug and step == 2:
            model.debug = False
            print("[DEBUG] Disabling per-step forward/backward debug after step 2 "
                  "(parameter stats still shown at log intervals)\n")

    out_path = Path(args.out)
    save_checkpoint(out_path, model, tokenizer)
    print(f"saved checkpoint: {out_path}")

    # Also save a timestamped copy so experiments are never overwritten
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    stem, suffix = out_path.stem, out_path.suffix
    ts_path = out_path.with_name(f"{stem}_{ts}{suffix}")
    save_checkpoint(ts_path, model, tokenizer)
    print(f"timestamped copy: {ts_path}")

    prompt_ids = tokenizer.encode(args.sample_prompt)
    generated = model.generate(prompt_ids, args.sample_tokens, args.temperature, args.top_k)
    print("\n--- sample ---")
    print(tokenizer.decode(generated))


def generate_command(args: argparse.Namespace) -> None:
    model, tokenizer = load_checkpoint(Path(args.model), seed=args.seed)
    model.debug = args.debug
    prompt_ids = tokenizer.encode(args.prompt)
    generated = model.generate(prompt_ids, args.max_new_tokens, args.temperature, args.top_k)
    text = tokenizer.decode(generated)
    if args.stop_token:
        prompt_len = len(args.prompt)
        stop_at = text.find(args.stop_token, prompt_len)
        if stop_at != -1:
            text = text[:stop_at]
    print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tiny NumPy Transformer language-model demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train a tiny Transformer on a text file")
    train.add_argument("--data", default="data/train_data/all_train.txt")
    train.add_argument("--out", default="checkpoints/mini_transformer.npz")
    train.add_argument("--steps", type=int, default=1000)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--block-size", type=int, default=32)
    train.add_argument("--embed-dim", type=int, default=96)
    train.add_argument("--hidden-dim", type=int, default=96)
    train.add_argument("--lr", type=float, default=0.003)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--log-every", type=int, default=50)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--sample-prompt", default="用户画像：U1001")
    train.add_argument("--sample-tokens", type=int, default=120)
    train.add_argument("--temperature", type=float, default=0.8)
    train.add_argument("--top-k", type=int, default=20)
    train.add_argument("--init-from", default=None,
                       help="continue training from an existing checkpoint")
    train.add_argument("--debug", action="store_true", default=False,
                       help="print detailed debug logs for forward/backward pass")
    train.set_defaults(func=train_command)

    generate = subparsers.add_parser("generate", help="sample text from a saved checkpoint")
    generate.add_argument("--model", default="checkpoints/mini_transformer.npz")
    generate.add_argument("--prompt", default="问：用户U1001近期最可能的购买意图是什么？答：")
    generate.add_argument("--max-new-tokens", type=int, default=160)
    generate.add_argument("--temperature", type=float, default=0.8)
    generate.add_argument("--top-k", type=int, default=20)
    generate.add_argument("--stop-token", default=None,
                          help="truncate decoded output at this marker after the prompt")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--debug", action="store_true", default=False,
                          help="print detailed debug logs for generation steps")
    generate.set_defaults(func=generate_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
