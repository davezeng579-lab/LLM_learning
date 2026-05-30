#!/usr/bin/env python3
"""Batch generation checks for the tiny ecommerce LM.

This is not a strict unit test for language quality. It is a smoke-style
behavior check: each prompt should contain a few key entities or intent words.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


CASES = [
    {
        "name": "U1001 intent",
        "prompt": "问：用户U1001的唯一近期意图是什么？答：",
        "must": ["U1001", "春夏通勤鞋"],
        "must_not": ["U1007"],
    },
    {
        "name": "U1001 product",
        "prompt": "问：用户U1001应该匹配哪个商品？答：",
        "must": ["U1001", "P2001", "通勤"],
        "must_not": ["U1006", "空气炸锅", "U1007"],
    },
    {
        "name": "U1002 product",
        "prompt": "问：用户U1002应该匹配哪个商品？答：",
        "must": ["U1002", "P2002", "婴儿湿巾"],
        "must_not": ["U1001", "通勤鞋"],
    },
    {
        "name": "U1003 product",
        "prompt": "问：用户U1003应该匹配哪个商品？答：",
        "must": ["U1003", "P2003", "机械键盘"],
        "must_not": ["U1007", "宠物"],
    },
    {
        "name": "U1007 intent",
        "prompt": "问：用户U1007的唯一近期意图是什么？答：",
        "must": ["U1007", "宠物用品周期补货"],
        "must_not": ["U1001"],
    },
    {
        "name": "U1008 product",
        "prompt": "问：用户U1008应该匹配哪个商品？答：",
        "must": ["U1008", "P2008", "缓震跑鞋"],
        "must_not": ["U1005", "双肩包"],
    },
    {
        "name": "Real session revenue",
        "prompt": "问：真实会话R5001是否成交？答：",
        "must": ["是否成交"],
        "must_not": [],
    },
    {
        "name": "Real session action",
        "prompt": "问：真实会话R5001适合什么运营动作？答：",
        "must": ["运营动作"],
        "must_not": [],
    },
]


def run_case(python: str, model: Path, source: Path, case: dict[str, object]) -> tuple[bool, str]:
    cmd = [
        python,
        str(source),
        "generate",
        "--model",
        str(model),
        "--prompt",
        str(case["prompt"]),
        "--max-new-tokens",
        "72",
        "--temperature",
        "0.2",
        "--top-k",
        "1",
        "--stop-token",
        "<|EOS|>",
    ]
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    output = proc.stdout.strip()
    answer = output
    answer_body = output
    prompt = str(case["prompt"])
    if output.startswith(prompt):
        rest = output[len(prompt):]
        next_question_at = rest.find("\n问：")
        next_binding_at = rest.find("\n绑定：")
        cut_points = [p for p in (next_question_at, next_binding_at) if p != -1]
        if cut_points:
            rest = rest[:min(cut_points)]
        answer_body = rest.strip()
        answer = prompt + answer_body
    ok = proc.returncode == 0
    for needle in case["must"]:
        ok = ok and needle in answer_body
    for needle in case["must_not"]:
        ok = ok and needle not in answer_body
    return ok, answer


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate generation prompts")
    parser.add_argument("--model", default="checkpoints/mini_transformer.npz")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--source", default="code/src/mini_transformer_lm.py")
    args = parser.parse_args()

    passed = 0
    for case in CASES:
        ok, output = run_case(args.python, Path(args.model), Path(args.source), case)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['name']}")
        print(output)
        print()
        passed += int(ok)

    total = len(CASES)
    print(f"summary: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
