"""通用生成器骨架 autobots.harness 测试（骨架固定/洞留给 agent）。

    python tests/test_harness.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autobots.harness import SchemaConformingWriter, run_generator, stream_items  # noqa: E402

_SCHEMA = {"type": "object",
           "properties": {"messages": {"type": "array"}, "images": {"type": "array"},
                          "videos": {"type": "array"}},
           "required": ["messages", "images", "videos"]}


def _rec(q="Q", a="A"):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            "images": [], "videos": []}


def test_writer_conforms_and_rejects():
    p = Path(tempfile.mkdtemp()) / "o.jsonl"
    w = SchemaConformingWriter(p, _SCHEMA)
    assert w.write(_rec()) is True
    assert w.write({"messages": []}) is False          # 缺 images/videos → 拒
    assert w.write("not a dict") is False               # 非 dict → 拒
    w.close()
    assert w.written == 1 and w.rejected == 2
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["images"] == []


def _write_input(n):
    d = Path(tempfile.mkdtemp())
    (d / "in.jsonl").write_text("\n".join(json.dumps({"i": i}) for i in range(n)), encoding="utf-8")
    (d / "target_schema.json").write_text(json.dumps(_SCHEMA), encoding="utf-8")
    return d


def test_limit_is_output_target():
    d = _write_input(1000)
    out = d / "out.jsonl"
    n = run_generator(lambda item: [_rec(q=str(item["i"]))], base_dir=d,
                      argv=["--input", str(d / "in.jsonl"), "--output", str(out), "--limit", "3"])
    assert n == 3                                        # 产满 3 条即停（不是读 3 条输入）
    assert len([l for l in out.read_text().splitlines() if l.strip()]) == 3


def test_skips_exceptions_and_bad_schema():
    d = _write_input(20)
    out = d / "out.jsonl"

    def gen(item):
        i = item["i"]
        if i % 5 == 0:
            raise ValueError("boom")          # 洞抛异常 → 该条跳过、不崩
        if i % 5 == 1:
            return [{"messages": []}]          # 不合 schema → writer 拒
        return [_rec(q=str(i))]

    n = run_generator(gen, base_dir=d,
                      argv=["--input", str(d / "in.jsonl"), "--output", str(out), "--limit", "100"])
    # 20 条输入：i%5==0(4条)抛异常跳过；i%5==1(4条)被拒；其余 12 条合格写出
    assert n == 12
    assert all("messages" in json.loads(l) and len(json.loads(l)["messages"]) == 2
               for l in out.read_text().splitlines() if l.strip())


def test_scan_cap_stops_when_hole_produces_nothing():
    # 洞条条产 0（如依赖缺/API错）→ 不该为凑 --limit 把整个大输入读到底(会超时)，扫到 max_dry(500)即停
    d = Path(tempfile.mkdtemp())
    (d / "in.jsonl").write_text("\n".join(json.dumps({"i": i}) for i in range(2000)), encoding="utf-8")
    out = d / "out.jsonl"
    calls = {"n": 0}

    def broken(item):
        calls["n"] += 1
        return []                                    # 永远产不出

    n = run_generator(broken, base_dir=d,
                      argv=["--input", str(d / "in.jsonl"), "--output", str(out), "--limit", "50"])
    assert n == 0
    assert calls["n"] == 500                          # 停在 max_dry=500，没扫完 2000（否则会超时）


def test_no_schema_writes_all():
    d = Path(tempfile.mkdtemp())
    (d / "in.jsonl").write_text("\n".join(json.dumps({"i": i}) for i in range(3)), encoding="utf-8")
    out = d / "out.jsonl"
    # 无 target_schema.json → 不校验，照写
    n = run_generator(lambda item: [{"anything": item["i"]}], base_dir=d,
                      argv=["--input", str(d / "in.jsonl"), "--output", str(out), "--limit", "100"])
    assert n == 3


def test_custom_read_items_for_other_formats():
    # 输入不是 jsonl，而是"每行一个物件名"的纯文本 + 一个图目录 —— agent 用自己的 read_items 解析
    d = _write_input(0)                                  # 复用：造 target_schema.json
    src = Path(tempfile.mkdtemp())
    (src / "objects.txt").write_text("cat\ndog\nbird\n", encoding="utf-8")

    def read_items(input_source):                        # 任务专用输入解析洞
        for line in Path(input_source).read_text().splitlines():
            if line.strip():
                yield {"name": line.strip()}

    out = d / "out.jsonl"
    n = run_generator(lambda it: [_rec(q=f"where is the {it['name']}")],
                      read_items=read_items, base_dir=d,
                      argv=["--input", str(src / "objects.txt"), "--output", str(out), "--limit", "100"])
    assert n == 3                                        # 骨架控制流对【非 jsonl 输入】照样通用
    qs = [json.loads(l)["messages"][0]["content"] for l in out.read_text().splitlines() if l.strip()]
    assert qs == ["where is the cat", "where is the dog", "where is the bird"]


def test_stream_items_indexes():
    d = Path(tempfile.mkdtemp())
    (d / "a.jsonl").write_text("\n".join(json.dumps({"x": i}) for i in range(5)), encoding="utf-8")
    got = list(stream_items(d / "a.jsonl", limit=3))
    assert [i for i, _ in got] == [0, 1, 2] and got[2][1]["x"] == 2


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
