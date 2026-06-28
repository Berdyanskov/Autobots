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
