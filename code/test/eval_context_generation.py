#!/usr/bin/env python3
"""Compare plain generation with retrieval-context generation."""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def load_context_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("generate_with_context", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_qa_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    cases = []
    pattern = re.compile(r"问：(.+?)\s*答：(.+?)(?=\n问：|\n<\|EOS\|>|\n*$)", re.DOTALL)
    for match in pattern.finditer(text):
        question = match.group(1).strip().replace("\n", "")
        answer = match.group(2).strip().split("\n")[0]
        keywords = [
            word for word in re.findall(r"[一-鿿]{2,}|[A-Za-z]{3,}|\d{3,}(?:\.\d+)?", answer)
            if word not in {"公开商品", "购物车", "属于", "类目", "价格为", "评分为"}
        ][:4]
        cases.append({
            "name": question[:36],
            "prompt": f"问：{question}答：",
            "must": keywords or [answer[:8]],
        })
    return cases


def answer_body(output: str, prompt: str) -> str:
    body = output[len(prompt):] if output.startswith(prompt) else output
    cut = len(body)
    for marker in ("\n问：", "\n已知资料：", "\n专项绑定：", "<|EOS|>", "[timing]"):
        pos = body.find(marker)
        if pos != -1:
            cut = min(cut, pos)
    return body[:cut].strip()


def run_plain(python: str, source: Path, model: Path, prompt: str, max_tokens: int) -> str:
    cmd = [
        python, str(source), "generate",
        "--model", str(model),
        "--prompt", prompt,
        "--max-new-tokens", str(max_tokens),
        "--temperature", "0.2",
        "--top-k", "1",
        "--stop-token", "<|EOS|>",
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    return proc.stdout.strip()


def ok(body: str, must: list[str]) -> bool:
    hits = sum(1 for needle in must if needle in body)
    return hits >= max(1, int(len(must) * 0.6))


def main() -> int:
    parser = argparse.ArgumentParser(description="Context generation evaluation")
    parser.add_argument("--model", default="checkpoints/mini_transformer_torch_v16_scale.pt")
    parser.add_argument("--source", default="code/src/mini_transformer_torch.py")
    parser.add_argument("--test-file", default="data/test_data/public_ecommerce_api_curated_qa.txt")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--extractive-only", action="store_true")
    args = parser.parse_args()

    context_mod = load_context_module(ROOT / "code" / "test" / "generate_with_context.py")
    index = context_mod.public_index()
    cases = parse_qa_file(ROOT / args.test_file)
    if args.limit:
        cases = cases[:args.limit]

    print("=== log metadata ===")
    print("agent: Codex")
    print("task_summary: plain generate vs retrieval-context generate on public ecommerce holdout")
    print(f"model: {args.model}")
    print(f"test_file: {args.test_file}")
    print(f"cases: {len(cases)}")
    print()

    start = time.perf_counter()
    plain_pass = 0
    ctx_pass = 0
    extract_pass = 0

    for i, case in enumerate(cases, start=1):
        prompt = case["prompt"]
        must = case["must"]

        plain_ok = False
        ctx_ok = False
        ctx_body = ""
        if not args.extractive_only:
            plain_out = run_plain(args.python, ROOT / args.source, ROOT / args.model, prompt, args.max_tokens)
            plain_body = answer_body(plain_out, prompt)
            plain_ok = ok(plain_body, must)

        hits = context_mod.retrieve(prompt, index)
        extract_answer = context_mod.direct_answer(prompt, hits) or ""
        extract_body = extract_answer
        extract_ok = ok(extract_body, must)

        if not args.extractive_only:
            ctx_context = context_mod.compact_context(prompt, hits)
            ctx_prompt = f"{ctx_context}\n{prompt}" if ctx_context else prompt
            ctx_out = run_plain(args.python, ROOT / args.source, ROOT / args.model, ctx_prompt, args.max_tokens)
            if ctx_out.startswith(ctx_prompt):
                ctx_out = prompt + ctx_out[len(ctx_prompt):]
            ctx_body = answer_body(ctx_out, prompt)
            ctx_ok = ok(ctx_body, must)

        plain_pass += int(plain_ok)
        ctx_pass += int(ctx_ok)
        extract_pass += int(extract_ok)

        if args.extractive_only:
            print(f"[#{i:02d}] extractive={'PASS' if extract_ok else 'FAIL'} | {case['name']}")
        else:
            print(
                f"[#{i:02d}] plain={'PASS' if plain_ok else 'FAIL'} "
                f"context={'PASS' if ctx_ok else 'FAIL'} "
                f"extractive={'PASS' if extract_ok else 'FAIL'} | {case['name']}"
            )
        if not args.extractive_only and not ctx_ok:
            print(f"      ctx got: {ctx_body[:100]}")

    total = len(cases)
    print()
    print("=== summary ===")
    print(f"plain_generate: {plain_pass}/{total}")
    print(f"context_generate: {ctx_pass}/{total}")
    print(f"extractive_context: {extract_pass}/{total}")
    print(f"timing: total_sec={time.perf_counter() - start:.1f}")
    return 0 if ctx_pass == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
