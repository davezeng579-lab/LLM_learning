#!/usr/bin/env python3
"""Rebuild generated train/test aggregate corpora."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "train_data"
TEST = ROOT / "data" / "test_data"
EOS = "<|EOS|>"


STAGE2_FILES = [
    "ecommerce_profiles.txt",
    "ecommerce_intent_qa.txt",
    "ecommerce_user_intent_bindings.txt",
    "ecommerce_real_session_targeted_qa.txt",
    "ecommerce_paraphrase_targeted_qa.txt",
    "ecommerce_product_profiles.txt",
    "ecommerce_product_attribute_qa.txt",
    "ecommerce_cot_qa.txt",
]

CONTEXT_STAGE2_FILES = [
    "ecommerce_context_qa.txt",
]

TEST_FILES = [
    "all_test_qa.txt",
    "extended_test_qa.txt",
    "test_curated_18.txt",
    "real_session_r500x_curated_qa.txt",
    "public_ecommerce_api_curated_qa.txt",
    "olist_test_qa.txt",
    "clickstream_test_qa.txt",
]


def read_existing(base: Path, names: list[str]) -> list[str]:
    chunks = []
    for name in names:
        path = base / name
        if path.exists():
            chunks.append(path.read_text(encoding="utf-8").strip())
        else:
            print(f"[skip] missing {path.relative_to(ROOT)}")
    return [chunk for chunk in chunks if chunk]


def write_joined(path: Path, chunks: list[str]) -> None:
    path.write_text(f"\n{EOS}\n".join(chunks).strip() + "\n", encoding="utf-8")
    print(f"written: {path.relative_to(ROOT)} ({len(path.read_text(encoding='utf-8'))} chars)")


def main() -> int:
    stage1_names = sorted(
        path.name for path in TRAIN.glob("*.txt")
        if not path.name.startswith("all_train")
    )
    stage1 = read_existing(TRAIN, stage1_names)
    local_stage2 = read_existing(TRAIN, STAGE2_FILES)
    context_stage2 = read_existing(TRAIN, CONTEXT_STAGE2_FILES)
    stage2 = []
    for _ in range(12):
        stage2.extend(local_stage2)
    for _ in range(2):
        stage2.extend(context_stage2)
    tests = read_existing(TEST, TEST_FILES)

    write_joined(TRAIN / "all_train_stage1.txt", stage1)
    write_joined(TRAIN / "all_train_stage2.txt", stage2)
    write_joined(TRAIN / "all_train.txt", stage1 + stage2)
    write_joined(TEST / "all_test_extended_qa.txt", tests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
