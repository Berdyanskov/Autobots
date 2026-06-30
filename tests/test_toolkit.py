"""autobots.toolkit 通用原语的确定性测试 —— 不联网、不需重依赖（ijson/PIL 路径单独跳过）。

    python tests/test_toolkit.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autobots.toolkit import (  # noqa: E402
    SkipLog,
    build_file_index,
    denormalize_bbox,
    resolve_in_index,
    stream_records,
    write_jsonl,
)


def test_stream_records_jsonl_limit():
    d = Path(tempfile.mkdtemp())
    p = d / "a.jsonl"
    p.write_text("\n".join(json.dumps({"i": i}) for i in range(100)), encoding="utf-8")
    got = list(stream_records(p, limit=5))
    assert len(got) == 5 and got[0]["i"] == 0 and got[4]["i"] == 4   # 取前 N 即停


def test_stream_records_json_array_and_bad_lines():
    d = Path(tempfile.mkdtemp())
    arr = d / "b.json"
    arr.write_text(json.dumps([{"x": 1}, {"x": 2}, {"x": 3}]), encoding="utf-8")
    assert [r["x"] for r in stream_records(arr, limit=2)] == [1, 2]
    # jsonl 含坏行 → 跳过坏行不崩
    jl = d / "c.jsonl"
    jl.write_text('{"x":1}\nNOT JSON\n{"x":2}\n', encoding="utf-8")
    assert [r["x"] for r in stream_records(jl)] == [1, 2]


def test_denormalize_bbox():
    assert denormalize_bbox([0.5, 0.5, 1.0, 1.0], 200, 100) == [100, 50, 200, 100]
    # 已是像素（>1）→ 原样取整
    assert denormalize_bbox([10, 20, 30, 40], 200, 100) == [10, 20, 30, 40]


def test_file_index_consistent_key():
    d = Path(tempfile.mkdtemp())
    (d / "img_001.png").write_text("x")
    (d / "note.txt").write_text("x")
    idx = build_file_index(d, exts=(".png",))
    assert "img_001.png" in idx and "note.txt" not in idx          # exts 过滤
    # 同一键（完整文件名）查得到、绝对路径
    hit = resolve_in_index("img_001.png", idx)
    assert hit is not None and hit.startswith("/") and hit.endswith("img_001.png")
    # 传带目录的路径也能靠基名兜底
    assert resolve_in_index("/somewhere/img_001.png", idx) == hit
    assert resolve_in_index("missing.png", idx) is None


def test_skiplog_diagnoses():
    sl = SkipLog()
    sl.guard(lambda: 1 + 1)                       # 成功
    sl.guard(lambda: 1 / 0)                       # ZeroDivisionError
    sl.skip("image not found")
    sl.skip("image not found")
    assert sl.kept == 1
    s = sl.summary()
    assert "image not found×2" in s and "ZeroDivisionError" in s


def test_write_jsonl_decimal_safe():
    import decimal
    d = Path(tempfile.mkdtemp())
    p = d / "out.jsonl"
    n = write_jsonl([{"bbox": [decimal.Decimal("0.5"), decimal.Decimal("0.25")]}], p)
    assert n == 1
    rec = json.loads(p.read_text().strip())       # Decimal 没崩、读得回
    assert rec["bbox"] == [0.5, 0.25]


def test_parallel_map_concurrent_ordered_safe():
    import time
    from autobots.toolkit import parallel_map

    def f(x):
        if x == 2:
            raise ValueError("boom")
        time.sleep(0.15)
        return x * 10

    t = time.time()
    r = parallel_map(f, [1, 2, 3, 4], workers=4)
    assert r == [10, None, 30, 40]            # 保序、异常→None
    assert time.time() - t < 0.5              # 并发（非 4×0.15=0.6s 串行）
    assert parallel_map(f, []) == []


def test_build_file_index_cache_hit():
    from autobots.toolkit import build_file_index
    d = Path(tempfile.mkdtemp())
    (d / "a.png").write_text("x")
    (d / "b.png").write_text("x")
    i1 = build_file_index(d, exts=(".png",))              # 建 + 写缓存
    assert set(i1) == {"a.png", "b.png"}
    assert build_file_index(d, exts=(".png",)) == i1      # 目录不变 → 命中缓存、一致
    assert build_file_index(d, exts=(".png",), cache=False) == i1  # cache=False 绕过缓存仍正确


def test_eval_gen_budget_scales_with_batch():
    from autobots.gating.quality_gate import eval_gen_budget
    assert eval_gen_budget({"eval_batch_size": 50, "gen_time_base_sec": 300,
                            "gen_time_per_record_sec": 40}) == 2300
    assert eval_gen_budget({"eval_batch_size": 6, "gen_time_base_sec": 300,
                            "gen_time_per_record_sec": 40}) == 540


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
