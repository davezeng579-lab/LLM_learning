#!/usr/bin/env python3
"""Generate with lightweight retrieval context.

This is intentionally simple: it detects public ecommerce IDs in the prompt,
loads matching facts from data/raw/public_ecommerce, prepends those facts, and
then calls the existing mini_transformer_torch checkpoint.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "public_ecommerce"


def load_module(source: Path) -> Any:
    spec = importlib.util.spec_from_file_location("mini_transformer_torch", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load source: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_json(name: str) -> Any:
    return json.loads((RAW_DIR / name).read_text(encoding="utf-8"))


def clean(value: Any, default: str = "未知") -> str:
    if value is None:
        return default
    text = str(value).replace("\n", " ").strip()
    return text or default


def money(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "未知"


def public_index() -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}

    for idx, p in enumerate(load_json("dummyjson_products.json")["products"][:85], start=1):
        prefix = "DP1000" if idx <= 70 else "DP2000"
        base = 1000 if idx <= 70 else 2000
        public_id = f"DP{base + (idx if idx <= 70 else idx - 70)}"
        title = clean(p.get("title"))
        category = clean(p.get("category"))
        index[public_id] = {
            "id": public_id,
            "kind": "DummyJSON公开商品",
            "name": title,
            "category": category,
            "price": money(p.get("price")),
            "rating": clean(p.get("rating")),
            "context": (
                f"公开商品{public_id}来自DummyJSON，名称是{title}，属于{category}类目，"
                f"价格为{money(p.get('price'))} USD，评分为{clean(p.get('rating'))}。"
            ),
        }
        _ = prefix

    for idx, p in enumerate(load_json("platzi_products.json")[:27], start=1):
        base = 1000 if idx <= 20 else 2000
        public_id = f"EP{base + (idx if idx <= 20 else idx - 20)}"
        title = clean(p.get("title"))
        category = clean((p.get("category") or {}).get("name"))
        index[public_id] = {
            "id": public_id,
            "kind": "Platzi公开商品",
            "name": title,
            "category": category,
            "price": money(p.get("price")),
            "rating": "未知",
            "context": (
                f"Platzi公开商品{public_id}名称是{title}，属于{category}类目，"
                f"价格为{money(p.get('price'))} USD。"
            ),
        }

    for idx, p in enumerate(load_json("fakestore_products.json")[:20], start=1):
        base = 1000 if idx <= 15 else 2000
        public_id = f"FS{base + (idx if idx <= 15 else idx - 15)}"
        rating = p.get("rating") or {}
        title = clean(p.get("title"))
        category = clean(p.get("category"))
        index[public_id] = {
            "id": public_id,
            "kind": "FakeStore商品",
            "name": title,
            "category": category,
            "price": money(p.get("price")),
            "rating": clean(rating.get("rate")),
            "context": (
                f"FakeStore商品{public_id}名称是{title}，属于{category}类目，"
                f"价格为{money(p.get('price'))} USD，评分为{clean(rating.get('rate'))}。"
            ),
        }

    for idx, c in enumerate(load_json("dummyjson_carts.json")["carts"][:45], start=1):
        base = 1000 if idx <= 35 else 2000
        public_id = f"DC{base + (idx if idx <= 35 else idx - 35)}"
        index[public_id] = {
            "id": public_id,
            "kind": "DummyJSON购物车",
            "name": public_id,
            "category": "购物车",
            "price": money(c.get("discountedTotal")),
            "rating": "未知",
            "context": (
                f"DummyJSON购物车{public_id}有{c.get('totalProducts')}种商品，"
                f"总件数为{c.get('totalQuantity')}，折后总额为{money(c.get('discountedTotal'))} USD。"
                f"适合凑单提醒、优惠力度提示、关联商品推荐和结算转化提醒。"
            ),
        }

    for idx, c in enumerate(load_json("fakestore_carts.json")[:7], start=1):
        base = 1000 if idx <= 5 else 2000
        public_id = f"FC{base + (idx if idx <= 5 else idx - 5)}"
        total_qty = sum(int(p.get("quantity", 0)) for p in c.get("products", []))
        index[public_id] = {
            "id": public_id,
            "kind": "FakeStore购物车",
            "name": public_id,
            "category": "购物车",
            "price": "未知",
            "rating": "未知",
            "context": f"FakeStore购物车{public_id}总件数为{total_qty}，适合提醒用户完成结算并做搭配推荐。",
        }

    return index


def retrieve(prompt: str, index: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    ids = re.findall(r"(?:DP|EP|FS|DC|FC)\d{4}", prompt)
    seen: set[str] = set()
    hits = []
    for item_id in ids:
        if item_id in seen:
            continue
        seen.add(item_id)
        if item_id in index:
            hits.append(index[item_id])
    return hits


def direct_answer(prompt: str, hits: list[dict[str, str]]) -> str | None:
    if not hits:
        return None
    item = hits[0]
    item_id = item["id"]
    if "类目" in prompt and item["category"] != "购物车":
        return f"{item['kind']}{item_id}是{item['name']}，属于{item['category']}类目。"
    if "价格" in prompt or "评分" in prompt:
        return f"{item['kind']}{item_id}价格为{item['price']} USD，评分为{item['rating']}。"
    if "商品种类" in prompt or "总件数" in prompt:
        return item["context"]
    if "运营动作" in prompt:
        return f"{item['kind']}{item_id}适合凑单提醒、优惠力度提示、关联商品推荐和结算转化提醒。"
    return item["context"]


def compact_context(prompt: str, hits: list[dict[str, str]]) -> str:
    if not hits:
        return ""
    item = hits[0]
    item_id = item["id"]
    if "类目" in prompt and item["category"] != "购物车":
        return f"资料：{item_id}名称={item['name']}；类目={item['category']}。"
    if "价格" in prompt or "评分" in prompt:
        return f"资料：{item_id}价格={item['price']} USD；评分={item['rating']}。"
    if "商品种类" in prompt or "总件数" in prompt:
        return f"资料：{item['context']}"
    if "运营动作" in prompt:
        return f"资料：{item_id}运营动作=凑单提醒、优惠力度提示、关联商品推荐、结算转化提醒。"
    return f"资料：{item['context']}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate with retrieved ecommerce context")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", default="checkpoints/mini_transformer_torch_v16_scale.pt")
    parser.add_argument("--source", default="code/src/mini_transformer_torch.py")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--mode", choices=["generate", "extractive"], default="generate")
    parser.add_argument("--show-context", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    index = public_index()
    hits = retrieve(args.prompt, index)
    context = compact_context(args.prompt, hits)

    if args.show_context and context:
        print(context)

    if args.mode == "extractive":
        answer = direct_answer(args.prompt, hits)
        print(args.prompt + (answer or "未检索到相关资料。"))
        print(f"[timing] total_sec={time.perf_counter() - start:.3f}", file=sys.stderr)
        return 0 if answer else 1

    module = load_module(ROOT / args.source)
    device = module.setup_device(argparse.Namespace(device=args.device))
    model, tokenizer = module.load_checkpoint(ROOT / args.model, device)
    full_prompt = f"{context}\n{args.prompt}" if context else args.prompt
    generated = model.generate(
        tokenizer.encode(full_prompt),
        args.max_new_tokens,
        args.temperature,
        args.top_k,
    )
    output = tokenizer.decode(generated)
    if output.startswith(full_prompt):
        output = args.prompt + output[len(full_prompt):]
    print(output)
    print(f"[timing] total_sec={time.perf_counter() - start:.3f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
