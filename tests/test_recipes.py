"""按域组合算子 autobots.recipes 测试（chat-QA 组装 + 坐标规整）。

    python tests/test_recipes.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autobots.recipes import (  # noqa: E402
    build_chat_qa_record,
    format_points,
    parse_points,
    regularize_points,
)


def test_build_chat_qa_record_shape_and_ordering():
    r = build_chat_qa_record("Where is the cat?", "[(0.3, 0.4)]", image="/a/b.png", image_first=False)
    assert r["images"] == ["/a/b.png"] and r["videos"] == []
    assert r["messages"][0]["role"] == "user" and r["messages"][0]["content"] == "Where is the cat?\n<|image|>"
    assert r["messages"][1]["content"] == "[(0.3, 0.4)]"
    # image_first=True → 图在前
    r2 = build_chat_qa_record("Q", "A", image="/x.png", image_first=True)
    assert r2["messages"][0]["content"] == "<|image|>\nQ"
    # 无图 → 无占位、images 空
    r3 = build_chat_qa_record("Q", "A")
    assert r3["messages"][0]["content"] == "Q" and r3["images"] == []


def test_ordering_random_but_seeded():
    random.seed(0)
    first = [build_chat_qa_record("Q", "A", image="/x")["messages"][0]["content"].startswith("<|image|>")
             for _ in range(20)]
    assert any(first) and not all(first)          # 两种顺序都出现（各半）


def test_parse_points_tolerant():
    assert parse_points("x=0.467, y=0.347") == [(0.467, 0.347)]
    assert parse_points("Coordinates: (0.7, 0.55)") == [(0.7, 0.55)]
    assert parse_points("The point is at (0.268, 0.717).") == [(0.268, 0.717)]
    assert parse_points("[(0.1, 0.2), (0.3, 0.4)]") == [(0.1, 0.2), (0.3, 0.4)]
    assert parse_points("no numbers here") == []


def test_regularize_points_kills_drift():
    assert regularize_points("x=0.467, y=0.347") == "[(0.467, 0.347)]"
    assert regularize_points("Found at position (0.374, 0.465).") == "[(0.374, 0.465)]"
    assert regularize_points("garbage") == "[]"
    assert format_points([(0.1, 0.2)]) == "[(0.1, 0.2)]"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
