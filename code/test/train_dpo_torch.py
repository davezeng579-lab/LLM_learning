#!/usr/bin/env python3
"""DPO fine-tuning for mini_transformer_torch checkpoints."""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]


def load_module(source: Path) -> Any:
    spec = importlib.util.spec_from_file_location("mini_transformer_torch", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load source: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_pairs(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    pairs = []
    for block in text.split("==="):
        block = block.strip()
        if not block:
            continue
        q = re.search(r"问：(.+?)\n", block)
        good = re.search(r"【好回答】(.*?)(?:\n【|$)", block, re.DOTALL)
        bad = re.search(r"【坏回答】(.*?)(?:\n【|$)", block, re.DOTALL)
        if q and good and bad:
            pairs.append({
                "prompt": f"问：{q.group(1).strip()}答：",
                "good": good.group(1).strip(),
                "bad": bad.group(1).strip(),
            })
    return pairs


def answer_logprob(model: torch.nn.Module, tokenizer: Any, prompt: str,
                   answer: str, device: torch.device) -> torch.Tensor:
    prompt_ids = tokenizer.encode(prompt).to(device)
    full_ids = tokenizer.encode(prompt + answer).to(device)
    if len(full_ids) < 2 or len(full_ids) <= len(prompt_ids):
        return torch.tensor(-100.0, device=device)

    block_size = model.block_size
    if len(full_ids) > block_size:
        full_ids = full_ids[-block_size:]
        answer_len = min(len(tokenizer.encode(answer)), len(full_ids) - 1)
        start = max(0, len(full_ids) - answer_len - 1)
    else:
        start = max(0, len(prompt_ids) - 1)

    x = full_ids[:-1].unsqueeze(0)
    y = full_ids[1:].unsqueeze(0)
    logits = model(x)
    log_probs = F.log_softmax(logits, dim=-1)
    token_logp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).squeeze(0)
    selected = token_logp[start:]
    return selected.mean()


def evaluate_margin(model: torch.nn.Module, tokenizer: Any, pairs: list[dict[str, str]],
                    device: torch.device) -> tuple[float, float]:
    margins = []
    correct = 0
    model.eval()
    with torch.no_grad():
        for pair in pairs:
            good = answer_logprob(model, tokenizer, pair["prompt"], pair["good"], device)
            bad = answer_logprob(model, tokenizer, pair["prompt"], pair["bad"], device)
            margin = float(good - bad)
            margins.append(margin)
            correct += int(margin > 0)
    model.train()
    return sum(margins) / max(len(margins), 1), correct / max(len(pairs), 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="DPO fine-tune mini transformer")
    parser.add_argument("--model", default="checkpoints/mini_transformer_torch_v16_scale.pt")
    parser.add_argument("--source", default="code/src/mini_transformer_torch.py")
    parser.add_argument("--pairs", default="data/train_data/preference_pairs.txt")
    parser.add_argument("--out", default="checkpoints/mini_transformer_torch_v16_scale_dpo.pt")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    module = load_module(ROOT / args.source)
    main_module = sys.modules.get("__main__")
    if main_module is not None and hasattr(module, "train_command"):
        setattr(main_module, "train_command", module.train_command)
    device = module.setup_device(argparse.Namespace(device=args.device))
    policy, tokenizer = module.load_checkpoint(ROOT / args.model, device)
    reference, _ = module.load_checkpoint(ROOT / args.model, device)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)

    pairs = load_pairs(ROOT / args.pairs)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print("=== log metadata ===")
    print("agent: Codex")
    print("task_summary: DPO preference fine-tuning for ID binding and hallucination reduction")
    print(f"base_model: {args.model}")
    print(f"pairs: {args.pairs} ({len(pairs)})")
    print(f"out: {args.out}")
    print(f"beta: {args.beta}")
    print()

    initial_margin, initial_acc = evaluate_margin(policy, tokenizer, pairs, device)
    print(f"before: avg_margin={initial_margin:.4f}, preference_acc={initial_acc:.2%}")

    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        pair = pairs[(step - 1) % len(pairs)]
        pi_good = answer_logprob(policy, tokenizer, pair["prompt"], pair["good"], device)
        pi_bad = answer_logprob(policy, tokenizer, pair["prompt"], pair["bad"], device)
        with torch.no_grad():
            ref_good = answer_logprob(reference, tokenizer, pair["prompt"], pair["good"], device)
            ref_bad = answer_logprob(reference, tokenizer, pair["prompt"], pair["bad"], device)

        pi_margin = pi_good - pi_bad
        ref_margin = ref_good - ref_bad
        loss = -F.logsigmoid(args.beta * (pi_margin - ref_margin))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"step {step:4d} | loss {float(loss):.4f} "
                f"| pi_margin {float(pi_margin):.4f} | ref_margin {float(ref_margin):.4f} "
                f"| elapsed {time.perf_counter() - start:.1f}s"
            )

    final_margin, final_acc = evaluate_margin(policy, tokenizer, pairs, device)
    print(f"after: avg_margin={final_margin:.4f}, preference_acc={final_acc:.2%}")
    module.save_checkpoint(ROOT / args.out, policy, tokenizer, args)
    print(f"saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
