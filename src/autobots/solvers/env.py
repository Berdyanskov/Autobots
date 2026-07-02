"""L0 环境探针（refine0702-solvers.md）：确定性探测机器软硬件条件，喂 P1 选型决策。

为什么确定性：选"用 GPU 小模型 / CPU / 大模型 / 传统算法"必须基于【真实硬件事实】而非 LLM 猜
（bin-2）。用 nvidia-smi/shutil 等系统查询，【不依赖 torch】（编排环境未装 torch，小模型在沙箱里跑）。
不做联网重活；HF 可达/模型下载是模式 A 里人预置的事，运行时不实时探。
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess


def _probe_gpus() -> list[dict]:
    """用 nvidia-smi 探每张卡的显存（不依赖 torch）。无 GPU / 无 nvidia-smi → 空列表。"""
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if out.returncode != 0:
        return []
    gpus: list[dict] = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                gpus.append({"name": parts[0], "total_mb": int(parts[1]),
                             "used_mb": int(parts[2]), "free_mb": int(parts[3])})
            except ValueError:
                continue
    return gpus


def probe_env(hf_home: str | None = None) -> dict:
    """确定性探测运行环境。返回可 JSON 序列化的 dict，喂 P1 上下文（类似 DataProfile）。

    关键字段：gpus（各卡显存）、gpu_free_mb（最大空闲，决定能否塞下 GPU 模型）、
    disk_free_gb、cpu_count、hf_home（缓存位置，是否存在/可写）。
    """
    gpus = _probe_gpus()
    hf = (hf_home or os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE") or "").strip()
    try:
        disk_free_gb = round(shutil.disk_usage(os.getcwd()).free / 1e9, 1)
    except OSError:
        disk_free_gb = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "disk_free_gb": disk_free_gb,
        "gpus": gpus,
        "gpu_count": len(gpus),
        # 最大单卡空闲显存——P1 判"能否现在塞下 GPU 模型"的关键（显存是动态的、会被别的进程占）
        "gpu_free_mb": max((g["free_mb"] for g in gpus), default=0),
        "hf_home": hf,
        "hf_home_writable": bool(hf) and os.path.isdir(hf) and os.access(hf, os.W_OK),
    }


def render_env_summary(env: dict | None = None) -> str:
    """把探针结果渲染成喂 P1 的紧凑文本（像 LLM 路由清单/DataProfile 一样注入上下文）。"""
    env = env if env is not None else probe_env()
    lines = ["【运行环境（确定性探测，据此选 GPU小模型/CPU/大模型/传统算法）】"]
    gpus = env.get("gpus") or []
    if gpus:
        for i, g in enumerate(gpus):
            lines.append(f"  · GPU{i} {g['name']}：显存 {g['total_mb']}MB，"
                         f"【当前空闲 {g['free_mb']}MB】（已用 {g['used_mb']}MB）")
        lines.append(f"  · 最大单卡空闲显存 {env.get('gpu_free_mb', 0)}MB"
                     "——显存是动态的、可能被别的进程占，选 GPU 模型前按此判是否塞得下、塞不下则降级 CPU/大模型/传统算法")
    else:
        lines.append("  · 无可用 GPU（或无 nvidia-smi）→ 优先 CPU 轻量模型/传统算法/大模型 API，别选需 GPU 的重模型")
    lines.append(f"  · CPU {env.get('cpu_count')} 核 | 磁盘空闲 {env.get('disk_free_gb')}GB")
    hf = env.get("hf_home")
    lines.append(f"  · 模型缓存 HF_HOME：{hf or '（未设）'}"
                 + ("（可写）" if env.get("hf_home_writable") else "（不可写/未设——预置模型可能不可用）"))
    return "\n".join(lines)
