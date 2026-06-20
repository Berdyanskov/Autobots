"""LangGraph 节点封装。

节点是「读 state → 干活 → 返回要更新的 state 字段」的纯函数式包装：
业务逻辑仍住在 pipelines/ 与 agents/，节点只负责接线与产物落盘。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..agents.context_learning_agent import run_context_learning
from .state import GraphState


def _new_run_id() -> str:
    # 运行时用本地时间生成；同秒多次运行可由调用方显式传 run_id 覆盖
    return "run_" + time.strftime("%Y%m%d_%H%M%S", time.localtime())


def p0_context_learning_node(state: GraphState) -> dict[str, Any]:
    """P0 节点：理解 project_root 指向的项目，产出 ProjectUnderstanding + markdown。

    读：project_root（必需）、run_id / runs_dir（可选）
    写：run_id、understanding、understanding_md_path
    """
    project_root = state.get("project_root")
    if not project_root:
        raise ValueError("GraphState 缺少 project_root")

    run_id = state.get("run_id") or _new_run_id()
    run_dir = Path(state.get("runs_dir", "runs")) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    md_path = run_dir / "project_understanding.md"

    understanding = run_context_learning(project_root, output_path=md_path)

    return {
        "run_id": run_id,
        "understanding": understanding,
        "understanding_md_path": str(md_path),
    }
