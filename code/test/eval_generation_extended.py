#!/usr/bin/env python3
"""扩展生成评估：只调用 generate，不重新训练。

评估目标：
1. 用户-意图-商品绑定是否稳定。
2. 商品属性问答是否能召回关键实体。
3. 真实匿名会话 R5001+ 是否仍然薄弱。
4. 换一种问法时，小模型是否还能泛化。
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any


def load_module(source: Path) -> Any:
    spec = importlib.util.spec_from_file_location("mini_transformer_v2", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load source: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_model(module: Any, model_path: Path, device: str) -> tuple[Any, Any]:
    if hasattr(module, "setup_device"):
        main_module = sys.modules.get("__main__")
        if main_module is not None and hasattr(module, "train_command"):
            setattr(main_module, "train_command", module.train_command)
        torch_device = module.setup_device(argparse.Namespace(device=device))
        return module.load_checkpoint(model_path, torch_device)
    return module.load_checkpoint(model_path, seed=42)


CASES = [
    # 用户-商品强绑定：比原 8 条覆盖更多 U1004-U1006-U1007 多商品场景
    {"group": "binding", "name": "U1001 product", "prompt": "问：用户U1001应该匹配哪个商品？答：", "must": ["U1001", "P2001", "乐福鞋"], "must_not": ["U1005", "P2005"]},
    {"group": "binding", "name": "U1002 intent", "prompt": "问：用户U1002近期最可能的购买意图是什么？答：", "must": ["U1002", "婴儿湿巾"], "must_not": ["U1001", "通勤"]},
    {"group": "binding", "name": "U1003 intent", "prompt": "问：用户U1003近期最可能的购买意图是什么？答：", "must": ["U1003", "机械键盘"], "must_not": ["U1007", "宠物"]},
    {"group": "binding", "name": "U1004 products", "prompt": "问：用户U1004应该匹配哪些商品？答：", "must": ["U1004", "P2004", "P2009"], "must_not": ["U1001", "P2001"]},
    {"group": "binding", "name": "U1005 product", "prompt": "问：用户U1005应该匹配哪个商品？答：", "must": ["U1005", "P2005", "双肩包"], "must_not": ["U1008", "跑鞋"]},
    {"group": "binding", "name": "U1006 product", "prompt": "问：用户U1006应该匹配哪个商品？答：", "must": ["U1006", "P2006", "空气炸锅"], "must_not": ["U1001", "通勤"]},
    {"group": "binding", "name": "U1007 products", "prompt": "问：用户U1007应该匹配哪些商品？答：", "must": ["U1007", "P2007", "P2010"], "must_not": ["U1001", "P2001"]},
    {"group": "binding", "name": "U1008 intent", "prompt": "问：用户U1008近期最可能的购买意图是什么？答：", "must": ["U1008", "缓震跑鞋"], "must_not": ["U1005", "双肩包"]},

    # 商品属性：检查产品知识是否被学到
    {"group": "product", "name": "P2001 attributes", "prompt": "问：商品P2001的核心属性是什么？答：", "must": ["P2001", "乐福鞋"], "must_not": ["P2007", "猫砂"]},
    {"group": "product", "name": "P2002 selling point", "prompt": "问：商品P2002的卖点是什么？答：", "must": ["P2002", "婴儿湿巾"], "must_not": ["P2003", "机械键盘"]},
    {"group": "product", "name": "P2004 reason", "prompt": "问：为什么商品P2004适合用户U1004？答：", "must": ["P2004", "U1004", "商务"], "must_not": ["U1001"]},
    {"group": "product", "name": "P2006 decision", "prompt": "问：商品P2006的主要购买决策点是什么？答：", "must": ["P2006", "容量"], "must_not": ["P2005", "双肩包"]},
    {"group": "product", "name": "P2008 fit", "prompt": "问：为什么商品P2008适合用户U1008？答：", "must": ["P2008", "U1008", "缓震"], "must_not": ["U1005"]},
    {"group": "product", "name": "P2010 cycle", "prompt": "问：商品P2010为什么适合周期购？答：", "must": ["P2010", "滤芯"], "must_not": ["P2001"]},

    # 真实会话：这类是 v3 当前弱项，扩展到多个 ID 看是个例还是系统性问题
    {"group": "real_session", "name": "R5001 revenue", "prompt": "问：真实会话R5001是否成交？答：", "must": ["R5001", "成交=是"], "must_not": ["电商用户画像", "U100"]},
    {"group": "real_session", "name": "R5003 revenue", "prompt": "问：真实会话R5003是否成交？答：", "must": ["R5003", "成交=否"], "must_not": ["U100"]},
    {"group": "real_session", "name": "R5006 action", "prompt": "问：真实会话R5006适合什么运营动作？答：", "must": ["R5006", "优惠券"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session", "name": "R5007 action", "prompt": "问：真实会话R5007适合什么运营动作？答：", "must": ["R5007", "热门商品"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session", "name": "R5017 action", "prompt": "问：真实会话R5017适合什么运营动作？答：", "must": ["R5017", "跳出风险"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session_targeted", "name": "R5001 alt revenue", "prompt": "问：R5001这次访问有没有成交？答：", "must": ["R5001", "已经成交"], "must_not": ["U100"]},
    {"group": "real_session_targeted", "name": "R5006 coupon reason", "prompt": "问：R5006为什么适合优惠券或商品对比提醒？答：", "must": ["R5006", "优惠券"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session_targeted", "name": "R5017 simplify reason", "prompt": "问：R5017为什么适合简化路径？答：", "must": ["R5017", "跳出风险"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session_targeted", "name": "R5002 action", "prompt": "问：真实会话R5002适合什么运营动作？答：", "must": ["R5002", "成交意图强"], "must_not": ["U100", "宠物"]},
    {"group": "real_session_targeted", "name": "R5004 revenue alt", "prompt": "问：R5004是成交还是未成交？答：", "must": ["R5004", "成交会话"], "must_not": ["U100"]},
    {"group": "real_session_targeted", "name": "R5008 reason", "prompt": "问：为什么判断R5008成交意图强？答：", "must": ["R5008", "页面价值"], "must_not": ["U100"]},
    {"group": "real_session_targeted", "name": "R5014 action", "prompt": "问：真实会话R5014适合什么运营动作？答：", "must": ["R5014", "热门商品"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session_targeted", "name": "R5018 action", "prompt": "问：真实会话R5018适合什么运营动作？答：", "must": ["R5018", "跳出风险"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session_targeted", "name": "R5020 revenue alt", "prompt": "问：R5020是成交还是未成交？答：", "must": ["R5020", "成交会话"], "must_not": ["U100"]},
    {"group": "real_session_targeted", "name": "R5021 action", "prompt": "问：真实会话R5021适合什么运营动作？答：", "must": ["R5021", "热门商品"], "must_not": ["宠物", "周期购"]},
    {"group": "real_session_rules", "name": "strong intent signals", "prompt": "问：真实会话成交意图强通常有哪些信号？答：", "must": ["页面价值", "跳出率"], "must_not": ["U100"]},
    {"group": "real_session_rules", "name": "bounce risk signals", "prompt": "问：真实会话跳出风险高通常有哪些信号？答：", "must": ["停留时间", "跳出率"], "must_not": ["U100"]},
    {"group": "real_session_rules", "name": "comparison ops", "prompt": "问：真实会话比较意图强但未成交适合什么运营动作？答：", "must": ["优惠券", "对比"], "must_not": ["宠物"]},

    # 泛化问法：训练语料不完全同字面时，检查模型是否只是背模板
    {"group": "paraphrase", "name": "U1001 recommend alt", "prompt": "问：应该给用户U1001推荐什么？答：", "must": ["U1001", "通勤"], "must_not": ["U1007"]},
    {"group": "paraphrase", "name": "U1004 service", "prompt": "问：用户U1004更看重价格还是服务？答：", "must": ["U1004", "服务"], "must_not": ["U1005"]},
    {"group": "paraphrase", "name": "U1007 ops", "prompt": "问：用户U1007适合什么运营动作？答：", "must": ["U1007", "周期购"], "must_not": ["U1001"]},
    {"group": "paraphrase", "name": "intent method", "prompt": "问：如何根据用户行为判断购买意图？答：", "must": ["搜索", "浏览"], "must_not": []},
    {"group": "paraphrase_targeted", "name": "U1001 current buy", "prompt": "问：用户U1001现在适合买什么？答：", "must": ["U1001", "通勤"], "must_not": ["U1007", "宠物"]},
    {"group": "paraphrase_targeted", "name": "U1004 decision", "prompt": "问：U1004做购买决策时最重视什么？答：", "must": ["U1004", "服务"], "must_not": ["U1005"]},
    {"group": "paraphrase_targeted", "name": "U1007 repeat ops", "prompt": "问：U1007应该做什么复购运营？答：", "must": ["U1007", "周期购"], "must_not": ["U1001"]},
    {"group": "paraphrase_targeted", "name": "intent signals", "prompt": "问：判断用户购买意图要看哪些行为？答：", "must": ["搜索", "浏览"], "must_not": []},
]


def answer_body(output: str, prompt: str) -> str:
    body = output[len(prompt):] if output.startswith(prompt) else output
    cut_points = []
    for marker in ("\n问：", "\n绑定：", "\n专项绑定：", "\n真实会话画像：", "\n商品画像：", "\n用户画像：", "<|EOS|>"):
        pos = body.find(marker)
        if pos != -1:
            cut_points.append(pos)
    if cut_points:
        body = body[:min(cut_points)]
    return body.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Extended generation evaluation")
    parser.add_argument("--model", default="checkpoints/mini_transformer_v3.npz")
    parser.add_argument("--source", default="code/src/mini_transformer_v2.py")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--agent", default="Codex")
    parser.add_argument(
        "--task-summary",
        default="扩展生成评估：仅调用 generate，不重训模型。",
        help="写入日志头部的任务摘要",
    )
    args = parser.parse_args()

    total_start = time.perf_counter()
    print("=== log metadata ===")
    print(f"agent: {args.agent}")
    print(f"task_summary: {args.task_summary}")
    print(f"started_at: {time.strftime('%Y-%m-%d %H:%M:%S %z')}")
    print(f"model: {args.model}")
    print(f"source: {args.source}")
    print(f"device: {args.device}")
    print(f"cases: {len(CASES)}")
    print()

    load_start = time.perf_counter()
    module = load_module(Path(args.source))
    model, tokenizer = load_model(module, Path(args.model), args.device)
    load_sec = time.perf_counter() - load_start

    summary: dict[str, list[bool]] = {}
    eval_start = time.perf_counter()
    for case in CASES:
        prompt = str(case["prompt"])
        prompt_ids = tokenizer.encode(prompt)
        generated = model.generate(prompt_ids, args.max_new_tokens, args.temperature, args.top_k)
        output = tokenizer.decode(generated)
        body = answer_body(output, prompt)

        ok = all(needle in body for needle in case["must"])
        ok = ok and all(needle not in body for needle in case["must_not"])
        summary.setdefault(str(case["group"]), []).append(ok)

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['group']} / {case['name']}")
        print(prompt + body)
        print()

    print("=== group summary ===")
    total_passed = 0
    total_cases = 0
    for group, results in summary.items():
        passed = sum(results)
        total_passed += passed
        total_cases += len(results)
        print(f"{group}: {passed}/{len(results)}")
    eval_sec = time.perf_counter() - eval_start
    total_sec = time.perf_counter() - total_start
    print(f"total: {total_passed}/{total_cases}")
    print(f"timing: load_sec={load_sec:.3f}, eval_sec={eval_sec:.3f}, "
          f"total_sec={total_sec:.3f}, avg_case_sec={eval_sec / max(total_cases, 1):.3f}")
    return 0 if total_passed == total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
