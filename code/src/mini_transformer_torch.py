#!/usr/bin/env python3
"""mini_transformer_torch.py — PyTorch 版 v4 (BPE + warmup/cosine + MPS加速)

v4 升级 (相对 v2 NumPy 版):
  ✅ BPE 子词分词器 — 压缩率 50-60%，上下文窗口利用率 ×2-3
  ✅ warmup + cosine decay — 训练稳定 + 精细收敛
  ✅ PyTorch autograd — 自动反向传播，不再手写梯度
  ✅ MPS (Apple Silicon GPU) 加速
  ✅ torch.compile JIT 编译
  ✅ 两阶段训练 (--init-from)

速度对比 (M1 Max, 1.2M params, 500 steps):
  NumPy v2 (CPU):    ~0.4s/step
  PyTorch v4 (CPU):  ~0.05s/step  (8x faster)
  PyTorch v4 (MPS):  ~0.02s/step  (20x faster)
"""

from __future__ import annotations

import argparse, json, math, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:
    print("Need PyTorch: python3 -m pip install torch", file=sys.stderr)
    raise


# ============================================================
# BPE Tokenizer
# ============================================================

class BPETokenizer:
    """BPE 子词分词器 — 纯 Python，零依赖，与 CharTokenizer 接口兼容"""

    def __init__(self):
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self._base_chars: set[str] = set()

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        words = text.split()
        corpus = [list(w) + ["</w>"] for w in words]
        chars = set()
        for w in corpus:
            for c in w:
                chars.add(c)
        self._base_chars = chars.copy()
        initial_vocab = len(chars)

        if vocab_size <= initial_vocab:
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
        all_tokens = set(self._base_chars)
        for w in corpus:
            for tok in w:
                all_tokens.add(tok)
        all_tokens = sorted(all_tokens)
        for i, tok in enumerate(all_tokens):
            self.vocab[tok] = i

    def encode(self, text: str) -> torch.Tensor:
        words = text.split()
        all_ids = []
        for word in words:
            tokens = list(word) + ["</w>"]
            for (a, b) in self.merges:
                merged = a + b
                i, nt = 0, []
                while i < len(tokens):
                    if (i + 1 < len(tokens) and tokens[i] == a and tokens[i+1] == b):
                        nt.append(merged); i += 2
                    else:
                        nt.append(tokens[i]); i += 1
                tokens = nt
            for tok in tokens:
                all_ids.append(self.vocab.get(tok, 0))
        return torch.tensor(all_ids, dtype=torch.long)

    def decode(self, ids: torch.Tensor | list[int]) -> str:
        id_to_token = {v: k for k, v in self.vocab.items()}
        result = []
        for i in ids:
            tok = id_to_token.get(int(i), "?")
            if tok.endswith("</w>"):
                result.append(tok[:-4]); result.append(" ")
            elif tok == "</w>":
                result.append(" ")
            else:
                result.append(tok)
        text = "".join(result).strip()
        while "  " in text:
            text = text.replace("  ", " ")
        return text

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def chars(self) -> list[str]:
        return sorted(self._base_chars)


class CharTokenizer:
    """字符级分词器（兼容旧版）"""

    def __init__(self, chars: list[str]):
        self.chars = chars

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(chars=sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def stoi(self) -> dict[str, int]:
        return {ch: i for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> torch.Tensor:
        stoi = self.stoi
        fallback = stoi.get(" ", 0)
        return torch.tensor([stoi.get(ch, fallback) for ch in text], dtype=torch.long)

    def decode(self, ids: torch.Tensor | list[int]) -> str:
        return "".join(self.chars[int(i)] for i in ids)


Tokenizer = Union[CharTokenizer, BPETokenizer]


# ============================================================
# Model
# ============================================================

class TransformerBlock(nn.Module):
    """Pre-LN Block: LN→MHA→residual→LN→GELU FFN→residual"""

    def __init__(self, embed_dim: int, hidden_dim: int, num_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x),
                          attn_mask=causal_mask, need_weights=False)[0]
        x = x + self.ffn(self.ln2(x))
        return x


class MiniTransformerTorch(nn.Module):
    """PyTorch v4: BPE + Multi-Layer + Multi-Head + Pre-LN + GELU"""

    def __init__(self, vocab_size: int, block_size: int, embed_dim: int,
                 hidden_dim: int, num_heads: int, num_layers: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.embed_dim = embed_dim

        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, hidden_dim, num_heads)
            for _ in range(num_layers)
        ])
        self.ln_final = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch, steps = idx.shape
        if steps > self.block_size:
            steps = self.block_size
            idx = idx[:, :steps]
        pos = torch.arange(steps, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        causal_mask = torch.triu(
            torch.ones(steps, steps, device=idx.device, dtype=torch.bool), diagonal=1)
        for block in self.blocks:
            x = block(x, causal_mask)
        return self.lm_head(self.ln_final(x))

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int,
                 temperature: float, top_k: int) -> torch.Tensor:
        self.eval()
        ids = prompt_ids.clone().to(next(self.parameters()).device)
        for _ in range(max_new_tokens):
            context = ids[-self.block_size:].unsqueeze(0)
            logits = self(context)[0, -1, :]
            if temperature <= 0:
                next_id = torch.argmax(logits)
            else:
                logits = logits / max(temperature, 1e-8)
                if top_k > 0:
                    k = min(top_k, logits.numel())
                    values, indices = torch.topk(logits, k=k)
                    probs = F.softmax(values, dim=-1)
                    next_id = indices[torch.multinomial(probs, 1)[0]]
                else:
                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, 1)[0]
            ids = torch.cat([ids, next_id.view(1)])
        return ids.cpu()


# ============================================================
# Learning Rate Schedule
# ============================================================

def learning_rate_at_step(step: int, base_lr: float, min_lr: float,
                          warmup_steps: int, total_steps: int,
                          schedule: str) -> float:
    if schedule == "constant":
        return base_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * step / warmup_steps
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


# ============================================================
# Data
# ============================================================

def sample_batch(ids: torch.Tensor, batch_size: int, block_size: int,
                 device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    high = len(ids) - block_size - 1
    if high <= 0:
        raise ValueError(f"dataset too short: {len(ids)} tokens, need > {block_size}")
    starts = torch.randint(0, high, (batch_size,))
    x = torch.stack([ids[s:s + block_size] for s in starts]).to(device)
    y = torch.stack([ids[s + 1:s + block_size + 1] for s in starts]).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model: MiniTransformerTorch, ids: torch.Tensor,
                  batch_size: int, block_size: int,
                  eval_batches: int, device: torch.device) -> float:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = sample_batch(ids, batch_size, block_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


# ============================================================
# Checkpoint
# ============================================================

def save_checkpoint(path: Path, model: MiniTransformerTorch,
                    tokenizer: Tokenizer, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "block_size": model.block_size,
            "embed_dim": model.embed_dim,
            "hidden_dim": model.blocks[0].ffn[0].out_features,
            "num_heads": model.blocks[0].attn.num_heads,
            "num_layers": len(model.blocks),
        },
        "state_dict": model.state_dict(),
        "train_args": vars(args),
    }
    # Tokenizer state
    if isinstance(tokenizer, BPETokenizer):
        payload["tokenizer_type"] = "bpe"
        payload["bpe_vocab_json"] = json.dumps(tokenizer.vocab)
        payload["bpe_merges_json"] = json.dumps(tokenizer.merges)
        payload["bpe_base_chars"] = sorted(tokenizer._base_chars)
    else:
        payload["tokenizer_type"] = "char"
        payload["chars"] = tokenizer.chars
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[MiniTransformerTorch, Tokenizer]:
    payload = torch.load(path, map_location=device, weights_only=False)
    config = payload["config"]

    # Tokenizer
    if payload.get("tokenizer_type") == "bpe":
        tokenizer = BPETokenizer()
        tokenizer.vocab = json.loads(payload["bpe_vocab_json"])
        tokenizer.merges = [tuple(p) for p in json.loads(payload["bpe_merges_json"])]
        tokenizer._base_chars = set(payload["bpe_base_chars"])
    else:
        tokenizer = CharTokenizer(chars=list(payload["chars"]))

    model = MiniTransformerTorch(
        vocab_size=tokenizer.vocab_size,
        block_size=int(config["block_size"]),
        embed_dim=int(config["embed_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, tokenizer


# ============================================================
# Speed Optimization
# ============================================================

def setup_device(args: argparse.Namespace) -> torch.device:
    """配置最佳可用设备 + 速度优化"""
    if args.device == "auto" or args.device == "mps":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # TF32 加速 (Ampere+ GPUs)
    torch.set_float32_matmul_precision('high')

    return device


def optimize_model(model: MiniTransformerTorch, device: torch.device) -> MiniTransformerTorch:
    """应用编译优化（CPU/MPS 跳过 compile，避免 OpenMP 依赖）"""
    # torch.compile 在 CPU 上需要 OpenMP (Mac 默认没有)
    # MPS/CUDA 上用 compile 才有明显收益，CPU 上直接 eager 就很快
    if device.type in ("cuda",) and hasattr(torch, 'compile'):
        try:
            import torch._dynamo
            torch._dynamo.config.suppress_errors = True
            model = torch.compile(model, mode="reduce-overhead")
        except Exception:
            pass
    return model


# ============================================================
# Training
# ============================================================

def build_tokenizer(args: argparse.Namespace, text: str,
                    full_text: str | None = None) -> Tokenizer:
    """构建分词器"""
    if args.tokenizer == "bpe":
        tok = BPETokenizer()
        train_sample = text[:args.bpe_train_chars] if len(text) > args.bpe_train_chars else text
        print(f"BPE: training on {len(train_sample)} chars (full={len(text)})...")
        tok.train(train_sample, vocab_size=args.bpe_vocab_size, verbose=True)

        # 补全语料中未覆盖的字符
        full = full_text or text
        all_chars = set(full)
        missing = all_chars - tok._base_chars
        if missing:
            tok._base_chars |= missing
            corpus = [[c] for c in sorted(tok._base_chars)]
            for (a, b) in tok.merges:
                merged = a + b
                for word in corpus:
                    i, nw = 0, []
                    while i < len(word):
                        if i+1 < len(word) and word[i] == a and word[i+1] == b:
                            nw.append(merged); i += 2
                        else:
                            nw.append(word[i]); i += 1
                    word[:] = nw
            tok._build_vocab(corpus)
        print(f"BPE: vocab={tok.vocab_size}, merges={len(tok.merges)}"
              f"{' (+' + str(len(missing)) + ' chars)' if missing else ''}")
        return tok
    else:
        full = full_text or text
        return CharTokenizer.from_text(full)


def train_command(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = setup_device(args)
    print(f"device: {device}")

    # ── 加载数据 ──
    text = Path(args.data).read_text(encoding="utf-8")

    # ── 初始化或加载 ──
    if args.init_from:
        model, tokenizer = load_checkpoint(Path(args.init_from), device)
        model = optimize_model(model, device)
    else:
        # 分词器需要看到全量语料（确保字符覆盖）
        full_text = None
        if args.tokenizer == "bpe":
            test_path = args.test_data
            if test_path and Path(test_path).exists():
                full_text = text + "\n" + Path(test_path).read_text(encoding="utf-8")
            else:
                full_text = text

        tokenizer = build_tokenizer(args, text, full_text)
        model = MiniTransformerTorch(
            vocab_size=tokenizer.vocab_size, block_size=args.block_size,
            embed_dim=args.embed_dim, hidden_dim=args.hidden_dim,
            num_heads=args.num_heads, num_layers=args.num_layers,
        ).to(device)
        model = optimize_model(model, device)

    ids = tokenizer.encode(text).to(device)

    # ── 优化器 ──
    # fused AdamW (CUDA only), fallback to standard
    if device.type == "cuda":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                       weight_decay=args.weight_decay, fused=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                       weight_decay=args.weight_decay)

    # ── 测试集 ──
    test_ids = None
    if args.test_data:
        test_path = Path(args.test_data)
        if test_path.exists():
            test_text = test_path.read_text(encoding="utf-8")
            test_ids = tokenizer.encode(test_text)

    total_params = sum(p.numel() for p in model.parameters())
    tokenizer_name = "bpe" if isinstance(tokenizer, BPETokenizer) else "char"
    print(f"data: {len(text)} chars | vocab: {tokenizer.vocab_size} | tokens: {len(ids)}")
    print(f"model: L={args.num_layers}, heads={args.num_heads}, "
          f"embed={args.embed_dim}, hidden={args.hidden_dim}")
    print(f"params: {total_params:,} | tokenizer: {tokenizer_name}")
    print(f"lr: schedule={args.lr_schedule}, base={args.lr}, min={args.min_lr}, "
          f"warmup={args.warmup_steps}")

    train_start = time.perf_counter()
    last_log_time = train_start
    last_log_step = 0

    for step in range(1, args.steps + 1):
        step_start = time.perf_counter()

        # LR schedule
        lr = learning_rate_at_step(step, args.lr, args.min_lr,
                                    args.warmup_steps, args.steps, args.lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Forward + backward
        x, y = sample_batch(ids, args.batch_size, args.block_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # Logging
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            now = time.perf_counter()
            interval = step - last_log_step
            avg_step = (now - last_log_time) / max(interval, 1)
            elapsed = now - train_start
            extra = ""
            if test_ids is not None:
                tl = estimate_loss(model, test_ids, args.batch_size,
                                   args.block_size, args.eval_batches, device)
                extra = f"| test_loss {tl:.4f} "
            print(f"step {step:5d} | loss {loss.item():.4f} {extra}"
                  f"| grad_norm {float(gn):.2f} | lr {lr:.6f} "
                  f"| step_sec {time.perf_counter() - step_start:.3f} "
                  f"| avg_sec {avg_step:.3f} | elapsed {elapsed:.0f}s")
            last_log_time = now
            last_log_step = step

    # ── 保存 ──
    out_path = Path(args.out)
    save_checkpoint(out_path, model, tokenizer, args)
    print(f"saved: {out_path}")
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    ts_path = out_path.with_name(f"{out_path.stem}_{ts}{out_path.suffix}")
    save_checkpoint(ts_path, model, tokenizer, args)
    print(f"timestamp: {ts_path}")

    # ── 生成样例 ──
    prompt_ids = tokenizer.encode(args.sample_prompt)
    generated = model.generate(prompt_ids, args.sample_tokens,
                                args.temperature, args.top_k)
    print("\n--- sample ---")
    print(tokenizer.decode(generated))


def generate_command(args: argparse.Namespace) -> None:
    device = setup_device(args)
    model, tokenizer = load_checkpoint(Path(args.model), device)
    prompt_ids = tokenizer.encode(args.prompt)
    generated = model.generate(prompt_ids, args.max_new_tokens,
                                args.temperature, args.top_k)
    result = tokenizer.decode(generated)
    if args.stop_token and args.stop_token in result:
        result = result.split(args.stop_token)[0] + args.stop_token
    print(result)


def eval_command(args: argparse.Namespace) -> None:
    device = setup_device(args)
    model, tokenizer = load_checkpoint(Path(args.model), device)
    test_text = Path(args.test_data).read_text(encoding="utf-8")
    test_ids = tokenizer.encode(test_text)
    start = time.perf_counter()
    tl = estimate_loss(model, test_ids, args.batch_size, model.block_size,
                       args.eval_batches, device)
    print(f"test_loss: {tl:.4f} | time: {time.perf_counter() - start:.1f}s")


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mini Transformer Torch v4 — BPE + MPS加速")
    sub = p.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--data", default="data/train_data/all_train_stage1.txt")
    tr.add_argument("--test-data", default="data/test_data/all_test_qa.txt")
    tr.add_argument("--out", default="checkpoints/mini_transformer_torch.pt")
    tr.add_argument("--init-from", default=None)
    tr.add_argument("--steps", type=int, default=2600)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--block-size", type=int, default=64)
    tr.add_argument("--embed-dim", type=int, default=128)
    tr.add_argument("--hidden-dim", type=int, default=512)
    tr.add_argument("--num-heads", type=int, default=4)
    tr.add_argument("--num-layers", type=int, default=3)
    tr.add_argument("--lr", type=float, default=0.003)
    tr.add_argument("--min-lr", type=float, default=0.0003)
    tr.add_argument("--lr-schedule", choices=["constant", "warmup_cosine"],
                    default="warmup_cosine")
    tr.add_argument("--warmup-steps", type=int, default=260)
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--grad-clip", type=float, default=1.0)
    tr.add_argument("--tokenizer", choices=["char", "bpe"], default="bpe")
    tr.add_argument("--bpe-vocab-size", type=int, default=3000)
    tr.add_argument("--bpe-train-chars", type=int, default=80000)
    tr.add_argument("--eval-batches", type=int, default=5)
    tr.add_argument("--log-every", type=int, default=200)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="auto")
    tr.add_argument("--sample-prompt", default="用户画像：U1001")
    tr.add_argument("--sample-tokens", type=int, default=80)
    tr.add_argument("--temperature", type=float, default=0.5)
    tr.add_argument("--top-k", type=int, default=5)
    tr.set_defaults(func=train_command)

    ge = sub.add_parser("generate")
    ge.add_argument("--model", default="checkpoints/mini_transformer_torch.pt")
    ge.add_argument("--prompt", default="问：用户U1001应该匹配哪个商品？答：")
    ge.add_argument("--max-new-tokens", type=int, default=80)
    ge.add_argument("--temperature", type=float, default=0.2)
    ge.add_argument("--top-k", type=int, default=1)
    ge.add_argument("--stop-token", default="<|EOS|>")
    ge.add_argument("--device", default="auto")
    ge.set_defaults(func=generate_command)

    ev = sub.add_parser("eval")
    ev.add_argument("--model", default="checkpoints/mini_transformer_torch.pt")
    ev.add_argument("--test-data", default="data/test_data/all_test_qa.txt")
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--eval-batches", type=int, default=50)
    ev.add_argument("--device", default="auto")
    ev.set_defaults(func=eval_command)

    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
