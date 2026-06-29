"""conda 沙箱环境管理的确定性测试 —— 不真建 conda 环境（那太慢，放实跑验证）。

    python tests/test_sandbox.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cargorush.runtime.sandbox import (  # noqa: E402
    filter_allowlist,
    fingerprint,
    load_cfg,
    read_requirements,
)


def test_load_cfg_has_mirror_and_allowlist():
    cfg = load_cfg()
    assert cfg["pip_index"].startswith("https://")
    assert "pillow" in [a.lower() for a in cfg["pip_allowlist"]]
    assert "python-dotenv" in cfg["runtime_base"]


def test_filter_allowlist_accepts_and_rejects():
    allow = ["pillow", "numpy", "opencv-python-headless"]
    acc, rej = filter_allowlist(
        ["pillow==10.2", "numpy", "torch", "# comment", "", "requests>=2"], allow)
    assert "pillow==10.2" in acc and "numpy" in acc
    assert "torch" in rej and "requests>=2" in rej
    assert "# comment" not in acc + rej  # 注释/空行被忽略


def test_fingerprint_content_addressed_stable_and_sensitive():
    cfg = load_cfg()
    full1, h1, name1 = fingerprint(["pillow"], cfg)
    full2, h2, name2 = fingerprint(["pillow"], cfg)       # 同依赖 -> 同名（复用）
    full3, h3, name3 = fingerprint(["pillow", "numpy"], cfg)  # 依赖变 -> 另名
    assert h1 == h2 and name1 == name2
    assert h1 != h3 and name1 != name3
    assert name1.startswith("cargorush-env-")
    # runtime_base 始终包含
    assert "langchain-openai" in full1


def test_read_requirements(tmp=None):
    d = Path(tempfile.mkdtemp())
    (d / "requirements.txt").write_text("pillow==10.2\n# c\n\nnumpy\n", encoding="utf-8")
    assert read_requirements(d) == ["pillow==10.2", "numpy"]
    assert read_requirements(Path(tempfile.mkdtemp())) == []  # 无文件 -> 空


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
