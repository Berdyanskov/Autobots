"""L2 本地模型注册表（refine0702-solvers.md 模式A）：加载 configs/models_local.yaml 的人策展菜单，
渲染成【能力卡菜单】喂 P1。P1 按"子问题任务标签 ↔ 卡片 task_tags"匹配选型，没有合适的就回退 VLM。

设计红线（[[prompt-generality-boundary]]）：这是【菜单事实】(bin-2)+【选型原则】(bin-1)，
具体"哪个模型"由人策展进 yaml、P1 从菜单选——不把"GUI 用 X"写进通用 prompt。
"""
from __future__ import annotations

from pathlib import Path


def _default_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "models_local.yaml"


def load_registry(path=None) -> list[dict]:
    """读菜单 → 能力卡列表。文件缺失/空 → 空列表（等价于"无预置模型，全用 LLM/VLM/传统算法"）。"""
    import yaml
    p = Path(path) if path else _default_path()
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return data.get("models", []) or []


def find_by_kind(kind: str, cards=None) -> list[dict]:
    """按 kind（detect/ocr/segment…）筛卡片——L1 适配器/接线用。"""
    cards = cards if cards is not None else load_registry()
    return [c for c in cards if c.get("kind") == kind]


def render_menu(cards=None) -> str:
    """渲染成喂 P1 的能力卡菜单（像 LLM 路由清单一样注入上下文）。"""
    cards = cards if cards is not None else load_registry()
    if not cards:
        return ("【可用本地小模型菜单】空——暂无预置专用模型。"
                "各子问题用 LLM/VLM 路由或标准库传统算法；别臆造不存在的本地模型。")
    lines = ["【可用本地小模型菜单（预置·经策展；按子问题任务标签匹配选，没有合适的就回退 VLM，别硬套）】"]
    for c in cards:
        lines.append(f"  · [{c.get('kind')}] {c.get('id')} — {c.get('model_id')}")
        lines.append(f"      擅长：{str(c.get('good_at', '')).strip()}")
        lines.append(f"      IO：{str(c.get('io', '')).strip()}")
        lines.append(f"      任务标签：{c.get('task_tags', [])}｜硬件：{c.get('hardware', '')}")
        if c.get("limits"):
            lines.append(f"      短板（据此判该不该用它）：{str(c.get('limits')).strip()}")
    lines.append("  选型原则：每个子问题选【能胜任的最便宜】工具；开放式语言/推理留给 LLM/VLM；"
                 "本地模型要 env 探针显示硬件塞得下才用，塞不下则降级。")
    return "\n".join(lines)
