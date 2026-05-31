#!/usr/bin/env python3
"""Batch generation checks for the tiny ecommerce LM.

支持两类测试用例：
  1. 硬编码 CASES — 带 must / must_not 关键词精确校验（默认 8 条）
  2. Q&A 文件 — 从 data/test_data/*.txt 自动解析 问/答 pair
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

# ---- 硬编码核心用例（must / must_not 精确校验）----
CASES: list[dict] = [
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


# ---- 从 Q&A 文件解析测试用例 ----

def parse_qa_file(filepath: Path) -> list[dict]:
    """解析 Q&A 文件（支持 <|EOS|> 或空行分隔）。

    返回测试用例列表，每个用例:
      - name: 问句截断前 30 字
      - prompt: 完整的 "问：xxx答："（用于 generate）
      - must: 从答案中提取的关键词（2字以上）
    """
    text = filepath.read_text(encoding="utf-8")
    cases = []

    # 统一用正则提取所有 问：...答：... pairs
    # 匹配 "问：xxx" 后跟 "答：yyy"（跨行）
    pattern = re.compile(r'问：(.+?)\s*答：(.+?)(?=\n问：|\n*$)', re.DOTALL)
    for m in pattern.finditer(text):
        question = m.group(1).strip().replace('\n', '')
        answer_block = m.group(2).strip()
        answer_clean = answer_block.split('\n')[0].strip()

        if not question or not answer_clean:
            continue

        # 提取答案中的关键词（2字以上的中文/英文词）
        keywords = []
        for word in re.findall(r'[一-鿿]{2,}|[a-zA-Z]{3,}|\d{3,}', answer_clean):
            if word not in ["用户", "适合", "匹配", "推荐", "商品", "是否", "运营动作"]:
                keywords.append(word)
        keywords = keywords[:4]

        cases.append({
            "name": question[:30] + ("..." if len(question) > 30 else ""),
            "prompt": f"问：{question}答：",
            "must": keywords if keywords else [answer_clean[:6]],
            "must_not": [],
        })

    return cases


# ---- 执行单个测试 ----

def run_case(python: str, model: Path, source: Path,
             case: dict, max_tokens: int = 72) -> tuple[bool, str]:
    cmd = [
        python, str(source), "generate",
        "--model", str(model),
        "--prompt", case["prompt"],
        "--max-new-tokens", str(max_tokens),
        "--temperature", "0.2",
        "--top-k", "1",
        "--stop-token", "<|EOS|>",
    ]
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    output = proc.stdout.strip()

    # 截取生成部分（去掉 prompt 前缀和后续无关内容）
    answer_body = output
    prompt = case["prompt"]
    if output.startswith(prompt):
        rest = output[len(prompt):]
        # 截断到下一个 "问：" 或 "绑定：" 或 EOS
        cut = len(rest)
        for pattern in ["\n问：", "\n绑定：", "<|EOS|>"]:
            idx = rest.find(pattern)
            if idx != -1:
                cut = min(cut, idx)
        answer_body = rest[:cut].strip()

    ok = proc.returncode == 0
    # must: 至少匹配 60% 的关键词（放宽误判）
    if case["must"]:
        hits = sum(1 for n in case["must"] if n in answer_body)
        ok = ok and (hits >= max(1, len(case["must"]) * 0.6))
    for needle in case["must_not"]:
        ok = ok and needle not in answer_body
    return ok, answer_body


# ---- 主流程 ----

def main() -> int:
    parser = argparse.ArgumentParser(description="批量评估模型生成质量")
    parser.add_argument("--model", default="checkpoints/mini_transformer.npz")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--source", default="code/src/mini_transformer_lm.py")
    parser.add_argument("--test-file", action="append", default=[],
                        help="Q&A 测试文件路径（可多次指定）")
    parser.add_argument("--test-dir", default=None,
                        help="测试文件目录（自动读取目录下所有 *_qa.txt）")
    parser.add_argument("--core-only", action="store_true",
                        help="仅跑 8 个核心硬编码用例")
    parser.add_argument("--max-tokens", type=int, default=72)
    args = parser.parse_args()

    # 收集测试用例
    all_cases = list(CASES)

    if args.test_dir:
        test_dir = Path(args.test_dir)
        if test_dir.is_dir():
            for f in sorted(test_dir.glob("*_qa.txt")):
                if f not in [Path(p) for p in args.test_file]:
                    args.test_file.append(str(f))

    for fp in args.test_file:
        fpath = Path(fp)
        if fpath.exists():
            parsed = parse_qa_file(fpath)
            all_cases.extend(parsed)
            print(f"[load] {fpath.name}: {len(parsed)} cases")
        else:
            print(f"[warn] file not found: {fp}", file=sys.stderr)

    if args.core_only:
        all_cases = list(CASES)

    if not all_cases:
        print("No test cases found.", file=sys.stderr)
        return 1

    print(f"\n{'='*60}")
    print(f"Running {len(all_cases)} test cases...")
    print(f"{'='*60}\n")

    eval_start = time.perf_counter()
    passed = 0
    failed = []

    for i, case in enumerate(all_cases):
        ok, output = run_case(args.python, Path(args.model), Path(args.source),
                              case, args.max_tokens)
        status = "PASS" if ok else "FAIL"
        name = case["name"]

        # 简短输出（带编号）
        must_str = ",".join(case["must"][:3]) if case["must"] else "-"
        print(f"[{status}] #{i+1:3d} {name:<35s} | expect: {must_str}")
        if not ok:
            print(f"        got: {output[:80]}")
            failed.append(case["name"])

        passed += int(ok)

    total = len(all_cases)
    eval_sec = time.perf_counter() - eval_start
    print(f"\n{'='*60}")
    print(f"summary: {passed}/{total} passed ({100*passed//total if total else 0}%)")
    if failed:
        print(f"failed ({len(failed)}): {', '.join(failed[:10])}")
    print(f"timing: total_sec={eval_sec:.1f}, avg_case_sec={eval_sec/max(total,1):.1f}")
    print(f"{'='*60}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
