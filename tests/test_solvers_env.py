"""L0 环境探针测试（确定性部分 + 渲染逻辑；GPU 探测依赖硬件，只验结构不断言有卡）。

    python tests/test_solvers_env.py
"""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autobots.solvers.env import probe_env, render_env_summary  # noqa: E402


def test_probe_env_shape():
    e = probe_env(hf_home="/tmp/nonexist_hf")
    for k in ("platform", "python", "cpu_count", "disk_free_gb", "gpus",
              "gpu_count", "gpu_free_mb", "hf_home", "hf_home_writable"):
        assert k in e, f"缺字段 {k}"
    assert isinstance(e["gpus"], list)
    assert e["gpu_count"] == len(e["gpus"])
    # gpu_free_mb = 各卡 free 的最大；无卡则 0
    assert e["gpu_free_mb"] == max((g["free_mb"] for g in e["gpus"]), default=0)
    assert e["hf_home"] == "/tmp/nonexist_hf"
    assert e["hf_home_writable"] is False   # 不存在 → 不可写


def test_render_with_gpu():
    env = {"gpus": [{"name": "RTX 4090", "total_mb": 49140, "used_mb": 46553, "free_mb": 2087}],
           "gpu_count": 1, "gpu_free_mb": 2087, "cpu_count": 128, "disk_free_gb": 100.0,
           "hf_home": "/data/hf", "hf_home_writable": True}
    s = render_env_summary(env)
    assert "RTX 4090" in s and "2087MB" in s
    assert "最大单卡空闲显存 2087MB" in s      # P1 据此判塞不塞得下
    assert "/data/hf" in s and "可写" in s


def test_render_no_gpu_advises_fallback():
    env = {"gpus": [], "gpu_count": 0, "gpu_free_mb": 0, "cpu_count": 8,
           "disk_free_gb": 50.0, "hf_home": "", "hf_home_writable": False}
    s = render_env_summary(env)
    assert "无可用 GPU" in s                   # 无卡 → 明确建议降级 CPU/传统/大模型
    assert "别选需 GPU 的重模型" in s
    assert "未设" in s                          # HF_HOME 未设的提示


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
