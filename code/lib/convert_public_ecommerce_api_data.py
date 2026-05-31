#!/usr/bin/env python3
"""Convert public fake ecommerce API JSON into train/test corpora.

Sources:
- DummyJSON Products/Carts
- Fake Store API Products/Carts
- Platzi Fake Store Products
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "public_ecommerce"
TRAIN_DIR = ROOT / "data" / "train_data"
TEST_DIR = ROOT / "data" / "test_data"
EOS = "<|EOS|>"


def load_json(name: str) -> Any:
    return json.loads((RAW_DIR / name).read_text(encoding="utf-8"))


def text(value: Any, default: str = "未知") -> str:
    if value is None:
        return default
    value = str(value).replace("\n", " ").strip()
    return value if value else default


def price(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "未知"


def write(path: Path, blocks: list[str]) -> None:
    path.write_text(f"\n{EOS}\n".join(blocks).strip() + "\n", encoding="utf-8")


def dummyjson_products() -> tuple[list[str], list[str]]:
    payload = load_json("dummyjson_products.json")
    products = payload["products"]
    train, test = [], []

    for idx, p in enumerate(products[:70], start=1):
        pid = f"DP{1000 + idx}"
        title = text(p.get("title"))
        category = text(p.get("category"))
        desc = text(p.get("description"))
        tags = "、".join(map(text, p.get("tags", [])[:4])) or "综合商品"
        brand = text(p.get("brand"), "无品牌")
        rating = p.get("rating", "未知")
        stock = p.get("stock", "未知")
        discount = p.get("discountPercentage", "0")
        warranty = text(p.get("warrantyInformation"), "未标注")
        shipping = text(p.get("shippingInformation"), "未标注")
        block = f"""公开商品画像：{pid}
来源：DummyJSON Products；原始ID={p.get('id')}。
商品名称：{title}。
类目：{category}；品牌：{brand}；标签：{tags}。
价格：{price(p.get('price'))} USD；折扣={discount}%；评分={rating}；库存={stock}。
商品描述：{desc}
履约信息：质保={warranty}；配送={shipping}。
问：公开商品{pid}属于什么类目？
答：公开商品{pid}属于{category}类目。
问：公开商品{pid}的价格和评分是多少？
答：公开商品{pid}价格为{price(p.get('price'))} USD，评分为{rating}。
问：公开商品{pid}的核心卖点是什么？
答：公开商品{pid}是{title}，核心信息包括{desc[:80]}。
"""
        train.append(block)

    for idx, p in enumerate(products[70:85], start=1):
        pid = f"DP{2000 + idx}"
        title = text(p.get("title"))
        category = text(p.get("category"))
        rating = p.get("rating", "未知")
        test.append(f"""问：公开商品{pid}来自 DummyJSON，它属于什么类目？
答：公开商品{pid}是{title}，属于{category}类目。

问：公开商品{pid}的价格和评分是多少？
答：公开商品{pid}价格为{price(p.get('price'))} USD，评分为{rating}。""")

    return train, test


def platzi_products() -> tuple[list[str], list[str]]:
    products = load_json("platzi_products.json")
    train, test = [], []

    for idx, p in enumerate(products[:20], start=1):
        pid = f"EP{1000 + idx}"
        title = text(p.get("title"))
        category = text((p.get("category") or {}).get("name"))
        desc = text(p.get("description"))
        block = f"""公开商品画像：{pid}
来源：Platzi Fake Store API；原始ID={p.get('id')}。
商品名称：{title}。
类目：{category}；价格：{price(p.get('price'))} USD。
商品描述：{desc}
问：公开商品{pid}是什么？
答：公开商品{pid}是{title}，属于{category}类目。
问：公开商品{pid}适合什么推荐场景？
答：公开商品{pid}适合对{category}类目感兴趣、关注商品描述中相关功能的用户。
"""
        train.append(block)

    for idx, p in enumerate(products[20:27], start=1):
        pid = f"EP{2000 + idx}"
        title = text(p.get("title"))
        category = text((p.get("category") or {}).get("name"))
        test.append(f"""问：Platzi公开商品{pid}属于什么类目？
答：Platzi公开商品{pid}是{title}，属于{category}类目。""")

    return train, test


def fakestore_products() -> tuple[list[str], list[str]]:
    products = load_json("fakestore_products.json")
    train, test = [], []

    for idx, p in enumerate(products[:15], start=1):
        pid = f"FS{1000 + idx}"
        rating = p.get("rating") or {}
        block = f"""公开商品画像：{pid}
来源：Fake Store API Products；原始ID={p.get('id')}。
商品名称：{text(p.get('title'))}。
类目：{text(p.get('category'))}；价格：{price(p.get('price'))} USD；评分={rating.get('rate', '未知')}；评价数={rating.get('count', '未知')}。
商品描述：{text(p.get('description'))}
问：FakeStore商品{pid}的类目和价格是什么？
答：FakeStore商品{pid}属于{text(p.get('category'))}，价格为{price(p.get('price'))} USD。
问：FakeStore商品{pid}的评价表现如何？
答：FakeStore商品{pid}评分为{rating.get('rate', '未知')}，评价数为{rating.get('count', '未知')}。
"""
        train.append(block)

    for idx, p in enumerate(products[15:20], start=1):
        pid = f"FS{2000 + idx}"
        test.append(f"""问：FakeStore商品{pid}属于什么类目？
答：FakeStore商品{pid}是{text(p.get('title'))}，属于{text(p.get('category'))}类目，价格为{price(p.get('price'))} USD。""")

    return train, test


def dummyjson_carts() -> tuple[list[str], list[str]]:
    carts = load_json("dummyjson_carts.json")["carts"]
    train, test = [], []

    for idx, c in enumerate(carts[:35], start=1):
        cid = f"DC{1000 + idx}"
        products = c.get("products", [])
        top_titles = "、".join(text(p.get("title")) for p in products[:4])
        block = f"""公开购物车行为：{cid}
来源：DummyJSON Carts；原始购物车ID={c.get('id')}；匿名用户ID=DUser{c.get('userId')}。
购物车统计：商品种类={c.get('totalProducts')}，总件数={c.get('totalQuantity')}，原价总额={price(c.get('total'))} USD，折后总额={price(c.get('discountedTotal'))} USD。
代表商品：{top_titles}。
问：公开购物车{cid}有多少种商品和多少件商品？
答：公开购物车{cid}有{c.get('totalProducts')}种商品，总件数为{c.get('totalQuantity')}。
问：公开购物车{cid}的折后金额是多少？
答：公开购物车{cid}折后总额为{price(c.get('discountedTotal'))} USD。
问：公开购物车{cid}适合什么运营动作？
答：公开购物车{cid}适合做凑单提醒、优惠力度提示、关联商品推荐和结算转化提醒。
"""
        train.append(block)

    for idx, c in enumerate(carts[35:45], start=1):
        cid = f"DC{2000 + idx}"
        test.append(f"""问：DummyJSON购物车{cid}的商品种类和总件数是多少？
答：DummyJSON购物车{cid}有{c.get('totalProducts')}种商品，总件数为{c.get('totalQuantity')}。

问：DummyJSON购物车{cid}适合什么运营动作？
答：适合凑单提醒、优惠力度提示、关联商品推荐和结算转化提醒。""")

    return train, test


def fakestore_carts() -> tuple[list[str], list[str]]:
    carts = load_json("fakestore_carts.json")
    train, test = [], []

    for idx, c in enumerate(carts[:5], start=1):
        cid = f"FC{1000 + idx}"
        products = c.get("products", [])
        total_qty = sum(int(p.get("quantity", 0)) for p in products)
        product_ids = "、".join(f"productId={p.get('productId')}×{p.get('quantity')}" for p in products)
        train.append(f"""公开购物车行为：{cid}
来源：Fake Store API Carts；原始购物车ID={c.get('id')}；匿名用户ID=FUser{c.get('userId')}。
购物车日期：{text(c.get('date'))}。
商品明细：{product_ids}。
问：FakeStore购物车{cid}包含多少件商品？
答：FakeStore购物车{cid}总件数为{total_qty}。
问：FakeStore购物车{cid}适合什么运营动作？
答：适合提醒用户完成结算，并根据购物车商品做搭配推荐。
""")

    for idx, c in enumerate(carts[5:7], start=1):
        cid = f"FC{2000 + idx}"
        total_qty = sum(int(p.get("quantity", 0)) for p in c.get("products", []))
        test.append(f"""问：FakeStore购物车{cid}总件数是多少？
答：FakeStore购物车{cid}总件数为{total_qty}。""")

    return train, test


def main() -> int:
    train_blocks: list[str] = []
    test_blocks: list[str] = []

    for fn in (dummyjson_products, platzi_products, fakestore_products,
               dummyjson_carts, fakestore_carts):
        train, test = fn()
        train_blocks.extend(train)
        test_blocks.extend(test)

    write(TRAIN_DIR / "ecommerce_public_api_products_qa.txt",
          [b for b in train_blocks if "公开商品画像" in b])
    write(TRAIN_DIR / "ecommerce_public_api_carts_qa.txt",
          [b for b in train_blocks if "公开购物车行为" in b])
    write(TEST_DIR / "public_ecommerce_api_curated_qa.txt", test_blocks)

    print(f"train product/cart blocks: {len(train_blocks)}")
    print(f"test blocks: {len(test_blocks)}")
    print("written:")
    print(" - data/train_data/ecommerce_public_api_products_qa.txt")
    print(" - data/train_data/ecommerce_public_api_carts_qa.txt")
    print(" - data/test_data/public_ecommerce_api_curated_qa.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
