"""L2 本地模型注册表测试（菜单加载 + 渲染 + 按 kind 筛 + 空菜单降级）。

    python tests/test_solvers_registry.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autobots.solvers.registry import (  # noqa: E402
    find_by_kind,
    load_registry,
    render_menu,
)


def test_load_real_registry_has_grounding_dino():
    cards = load_registry()   # 读真实 configs/models_local.yaml
    ids = {c.get("id") for c in cards}
    assert "grounding-dino-tiny" in ids
    dino = next(c for c in cards if c["id"] == "grounding-dino-tiny")
    assert dino["kind"] == "detect"
    assert dino["model_id"] == "IDEA-Research/grounding-dino-tiny"
    assert "point-localization" in dino["task_tags"]


def test_find_by_kind():
    assert all(c["kind"] == "detect" for c in find_by_kind("detect"))
    assert find_by_kind("nonexistent-kind") == []


def test_render_menu_shows_card_fields():
    s = render_menu()
    assert "grounding-dino-tiny" in s and "开放词表" in s
    assert "point-localization" in s          # 任务标签可见 → P1 能按标签匹配
    assert "短板" in s and "回退 VLM" in s      # 短板 + 降级原则都在


def test_empty_menu_advises_fallback():
    d = Path(tempfile.mkdtemp()) / "empty.yaml"
    d.write_text("models: []\n", encoding="utf-8")
    assert load_registry(d) == []
    s = render_menu(load_registry(d))
    assert "空" in s and ("LLM/VLM" in s or "传统算法" in s)


def test_sandbox_injects_hf_home():
    # HF_HOME 等应写进沙箱 env 配置（生成器子进程据此找预下模型）
    from autobots.runtime.sandbox import load_cfg
    env = load_cfg().get("env") or {}
    assert "HF_HOME" in env and "hf_cache" in env["HF_HOME"]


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
