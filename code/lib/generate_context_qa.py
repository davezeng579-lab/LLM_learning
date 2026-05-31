#!/usr/bin/env python3
"""Create context-conditioned QA samples for retrieval-style generation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "train_data" / "ecommerce_context_qa.txt"
EOS = "<|EOS|>"


def load_context_module() -> Any:
    path = ROOT / "code" / "test" / "generate_with_context.py"
    spec = importlib.util.spec_from_file_location("generate_with_context", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_block(item_id: str, item: dict[str, str]) -> list[str]:
    context = item["context"]
    kind = item["kind"]
    name = item["name"]
    blocks = []
    if item["category"] != "购物车":
        blocks.append(f"""已知资料：{context}
问：{kind}{name}属于什么类目？
答：{kind}{name}属于{item['category']}类目。""")
        blocks.append(f"""资料：{item_id}名称={name}；类目={item['category']}。
问：{kind}{item_id}属于什么类目？
答：{kind}{item_id}是{name}，属于{item['category']}类目。""")
        blocks.append(f"""已知资料：{context}
问：{kind}{name}的价格和评分是多少？
答：{kind}{name}价格为{item['price']} USD，评分为{item['rating']}。""")
        blocks.append(f"""资料：{item_id}价格={item['price']} USD；评分={item['rating']}。
问：{kind}{item_id}的价格和评分是多少？
答：{kind}{item_id}价格为{item['price']} USD，评分为{item['rating']}。""")
    else:
        blocks.append(f"""已知资料：{context}
问：{kind}{name}的商品种类和总件数是多少？
答：{context}""")
        blocks.append(f"""资料：{context}
问：{kind}{item_id}的商品种类和总件数是多少？
答：{context}""")
        blocks.append(f"""已知资料：{context}
问：{kind}{name}适合什么运营动作？
答：{kind}{name}适合凑单提醒、优惠力度提示、关联商品推荐和结算转化提醒。""")
        blocks.append(f"""资料：{item_id}运营动作=凑单提醒、优惠力度提示、关联商品推荐、结算转化提醒。
问：{kind}{item_id}适合什么运营动作？
答：{kind}{item_id}适合凑单提醒、优惠力度提示、关联商品推荐和结算转化提醒。""")
    return blocks


def main() -> int:
    mod = load_context_module()
    index = mod.public_index()
    blocks: list[str] = []

    # Only train-side IDs. Holdout IDs (200x) stay out of this corpus so they
    # can test whether retrieved context helps with unseen facts.
    for item_id in sorted(index):
        if item_id[2] != "1":
            continue
        blocks.extend(make_block(item_id, index[item_id]))

    OUT.write_text(f"\n{EOS}\n".join(blocks).strip() + "\n", encoding="utf-8")
    print(f"written: {OUT.relative_to(ROOT)}")
    print(f"context qa blocks: {len(blocks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
