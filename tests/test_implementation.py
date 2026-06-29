"""ImplementationAgent (P2) 的确定性测试 —— 不联网。

    python tests/test_implementation.py
    pytest tests/test_implementation.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cargorush.agents.implementation_agent import write_code_files  # noqa: E402
from cargorush.core.schemas import CodeFile, ImplementationOutput  # noqa: E402
from cargorush.gating.quality_gate import assess_implementation  # noqa: E402


def test_write_code_files_confined_and_roundtrip():
    g = Path(tempfile.mkdtemp())
    cfs = [
        CodeFile(path="generator.py", content="print('x')\n"),
        CodeFile(path="utils/io.py", content="# helper\n"),
        CodeFile(path="generated/already_prefixed.py", content="ok=1\n"),  # 前缀会被剥掉
        CodeFile(path="../evil.py", content="bad"),                        # 越界跳过
    ]
    written = write_code_files(cfs, g)
    assert "generator.py" in written and "utils/io.py" in written
    assert "already_prefixed.py" in written
    assert (g / "generator.py").read_text() == "print('x')\n"
    assert (g / "utils/io.py").exists()
    assert not (g.parent / "evil.py").exists()  # 越界没写出去


def test_gate_pass_on_valid_entrypoint():
    g = Path(tempfile.mkdtemp())
    (g / "generator.py").write_text("import json\nprint('ok')\n", encoding="utf-8")
    res = assess_implementation(
        ImplementationOutput(files=["generator.py"], entrypoint="generated/generator.py",
                             how_to_run="PYTHONPATH=src python generated/generator.py"), g)
    assert res.ok and not res.issues


def test_gate_fail_on_syntax_error_and_missing():
    g = Path(tempfile.mkdtemp())
    (g / "bad.py").write_text("def (:\n", encoding="utf-8")
    bad = assess_implementation(ImplementationOutput(files=["bad.py"], entrypoint="bad.py"), g)
    assert not bad.ok and any("语法" in i for i in bad.issues)
    missing = assess_implementation(
        ImplementationOutput(files=["x.py"], entrypoint="nope.py"), g)
    assert not missing.ok and any("入口不存在" in i for i in missing.issues)


def test_runtime_image_data_url():
    from cargorush.runtime import _image_data_url
    img = Path(tempfile.mkdtemp()) / "a.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0test")
    url = _image_data_url(str(img), None)
    assert url.startswith("data:image/jpeg;base64,")
    # 纯 b64 自动补前缀
    assert _image_data_url(None, "QUJD").startswith("data:image/jpeg;base64,QUJD")


def test_resolve_input_finds_file_under_root():
    from cargorush.agents.implementation_agent import _resolve_input
    base = Path(tempfile.mkdtemp())
    (base / "sub").mkdir()
    (base / "sub" / "data.jsonl").write_text('{"a":1}\n', encoding="utf-8")
    # 相对路径 + read_roots 解析到真实文件
    got = _resolve_input("sub/data.jsonl", [str(base)], ".")
    assert got is not None and got.name == "data.jsonl"
    # 定位不到返回 None
    assert _resolve_input("nope/x.jsonl", [str(base)], ".") is None
    assert _resolve_input("", None, ".") is None


def test_detect_entrypoint_prefers_sh_then_generator():
    from cargorush.agents.implementation_agent import _detect_entrypoint
    g = Path(tempfile.mkdtemp())
    (g / "generator.py").write_text("x=1\n")
    (g / "run.sh").write_text("#!/bin/bash\n")
    (g / "stage1.py").write_text("y=1\n")
    # declared 存在 → 用 declared
    assert _detect_entrypoint(g, "generated/generator.py") == "generator.py"
    # declared 不存在 → 优先 run.sh
    assert _detect_entrypoint(g, "generated/nope.py") == "run.sh"


def test_smoke_flags_stub_generator_without_model_call():
    # 生成器不引用 cargorush.runtime/llm_* → 疑似 stub，gate 必须 FAIL（早于真跑）
    from cargorush.agents.implementation_agent import smoke_run_generator
    from cargorush.core.schemas import (DesignOutput, TargetDataSchema, FieldSpec,
                                        GeneratorPrompt, GeneratorRuntime, ModelRouting)
    g = Path(tempfile.mkdtemp())
    (g / "generator.py").write_text(
        "import json, argparse\n# 直接回显，不调模型\nprint('stub')\n", encoding="utf-8")
    do = DesignOutput(
        target_schema=TargetDataSchema(fields=[FieldSpec(name="a", type="string", description="x")]),
        generator_prompt=GeneratorPrompt(system_prompt="s", user_template="t"),
        runtime=GeneratorRuntime(input_source="x.jsonl"),
        model_routing=ModelRouting(generator="generator"))
    res = smoke_run_generator(do, g, "generated/generator.py", target_root=".", limit=1)
    assert res.ok is False
    assert any("stub" in i or "未调用模型" in i for i in res.issues)


def test_check_media_paths_flags_relative_and_missing():
    from cargorush.agents.implementation_agent import _check_media_paths
    g = Path(tempfile.mkdtemp())
    real = g / "ok.png"
    real.write_text("x")
    recs = [
        {"images": [str(real)]},                       # 绝对且存在 -> ok
        {"images": ["runs/abc/marked/foo.jpg"]},       # 相对 -> flag
        {"images": ["/nope/missing_xyz.png"]},         # 绝对但不存在 -> flag
    ]
    issues = _check_media_paths(recs)
    assert any("相对" in i for i in issues)
    assert any("不存在" in i for i in issues)
    assert _check_media_paths([{"images": [str(real)]}]) == []


def test_p0_p1_p2_graph_compiles():
    from cargorush.graph.build_graph import build_p0_p1_p2_graph
    nodes = set(build_p0_p1_p2_graph().get_graph().nodes)
    assert {"p0_context_learning", "p1_design", "p2_implementation"} <= nodes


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
