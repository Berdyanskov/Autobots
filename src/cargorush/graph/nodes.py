"""LangGraph 节点封装。

节点是「读 state → 干活 → 返回要更新的 state 字段」的纯函数式包装：
业务逻辑仍住在 pipelines/ 与 agents/，节点只负责接线与产物落盘。
产物统一落 runs/<run_id>/iter_<iteration>/。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import json
import logging

from ..agents.context_learning_agent import run_context_learning
from ..agents.design_agent import run_design
from ..agents.implementation_agent import run_implementation
from ..gating.quality_gate import (
    assess_design,
    assess_implementation,
    assess_understanding,
)
from .state import GraphState

logger = logging.getLogger(__name__)


def _new_run_id() -> str:
    # 运行时用本地时间生成；同秒多次运行可由调用方显式传 run_id 覆盖
    return "run_" + time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _iter_dir(state: GraphState, run_id: str, iteration: int) -> Path:
    d = Path(state.get("runs_dir", "runs")) / run_id / f"iter_{iteration}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def p0_context_learning_node(state: GraphState) -> dict[str, Any]:
    """P0 节点：理解 project_root 指向的项目，产出 ProjectUnderstanding + markdown。

    读：project_root（必需）、run_id / runs_dir / iteration（可选）
    写：run_id、iteration、understanding、understanding_md_path
    """
    project_root = state.get("project_root")
    if not project_root:
        raise ValueError("GraphState 缺少 project_root")

    run_id = state.get("run_id") or _new_run_id()
    iteration = state.get("iteration", 0)
    iter_dir = _iter_dir(state, run_id, iteration)
    md_path = iter_dir / "project_understanding.md"

    understanding = run_context_learning(
        project_root, output_path=md_path,
        extra_read_roots=state.get("extra_read_roots"))

    gate = assess_understanding(understanding)  # 确定性自检闸
    (iter_dir / "p0_gate.json").write_text(
        json.dumps(gate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("P0 %s", gate.summary())

    return {
        "run_id": run_id,
        "iteration": iteration,
        "understanding": understanding,
        "understanding_md_path": str(md_path),
        "p0_gate": gate.to_dict(),
    }


def p1_design_node(state: GraphState) -> dict[str, Any]:
    """P1 节点：基于 P0 理解设计生成器与质检方案，产出 DesignOutput + 两份 md。

    读：understanding（必需）、project_root、run_id、runs_dir、iteration
    写：design、design_spec_path
    """
    understanding = state.get("understanding")
    if understanding is None:
        raise ValueError("GraphState 缺少 understanding（需先跑 P0）")
    project_root = state.get("project_root")
    if not project_root:
        raise ValueError("GraphState 缺少 project_root")

    run_id = state.get("run_id") or _new_run_id()
    iteration = state.get("iteration", 0)
    iter_dir = _iter_dir(state, run_id, iteration)
    runs_root = Path(state.get("runs_dir", "runs")) / run_id

    design = run_design(
        understanding, project_root,
        version=iteration + 1,          # review_instruction_v{iter+1}
        runs_root=runs_root,
        output_dir=iter_dir,
        extra_read_roots=state.get("extra_read_roots"),
    )

    gate = assess_design(design)  # 确定性自检闸
    (iter_dir / "p1_gate.json").write_text(
        json.dumps(gate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("P1 %s", gate.summary())

    return {
        "design": design,
        "design_spec_path": str(iter_dir / "generator_design_spec.md"),
        "p1_gate": gate.to_dict(),
    }


def p2_implementation_node(state: GraphState) -> dict[str, Any]:
    """P2 节点：据 DesignOutput 写出可执行生成器代码到 iter_<i>/generated/。

    读：design（必需）、project_root、run_id、runs_dir、iteration
    写：implementation、p2_gate
    """
    design = state.get("design")
    if design is None:
        raise ValueError("GraphState 缺少 design（需先跑 P1）")
    project_root = state.get("project_root")
    if not project_root:
        raise ValueError("GraphState 缺少 project_root")

    run_id = state.get("run_id") or _new_run_id()
    iteration = state.get("iteration", 0)
    iter_dir = _iter_dir(state, run_id, iteration)
    generated_dir = iter_dir / "generated"

    impl = run_implementation(
        design, project_root,
        generated_dir=generated_dir,
        extra_read_roots=state.get("extra_read_roots"),
        output_path=iter_dir / "implementation.md")

    gate = assess_implementation(impl, generated_dir)  # 含入口 py_compile 校验
    (iter_dir / "p2_gate.json").write_text(
        json.dumps(gate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("P2 %s", gate.summary())

    return {
        "implementation": impl,
        "p2_gate": gate.to_dict(),
    }
