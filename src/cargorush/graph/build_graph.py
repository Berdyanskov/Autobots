"""装配 LangGraph StateGraph。

- build_p0_graph()    : 仅 P0（项目学习）。
- build_p0_p1_graph() : P0 → P1（设计）。
后续 P2/P3/P4 在此追加节点与（条件）边；P3 的循环/质检分支/人工中断用 LangGraph 的
条件边、interrupt、checkpointer 实现。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    p0_context_learning_node,
    p1_design_node,
    p2_implementation_node,
)
from .state import GraphState


def build_p0_graph(checkpointer=None):
    """构建仅含 P0 的图（可独立运行 / 测试）。"""
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", END)
    return g.compile(checkpointer=checkpointer)


def build_p0_p1_graph(checkpointer=None):
    """构建 P0 → P1 的图。"""
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_node("p1_design", p1_design_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", "p1_design")
    g.add_edge("p1_design", END)
    return g.compile(checkpointer=checkpointer)


def _init_state(project_root: str, run_id: str | None, runs_dir: str,
                extra_read_roots: list[str] | None) -> GraphState:
    init: GraphState = {"project_root": project_root, "runs_dir": runs_dir}
    if run_id:
        init["run_id"] = run_id
    if extra_read_roots:
        init["extra_read_roots"] = extra_read_roots
    return init


def build_p0_p1_p2_graph(checkpointer=None):
    """构建 P0 → P1 → P2 的图。"""
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_node("p1_design", p1_design_node)
    g.add_node("p2_implementation", p2_implementation_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", "p1_design")
    g.add_edge("p1_design", "p2_implementation")
    g.add_edge("p2_implementation", END)
    return g.compile(checkpointer=checkpointer)


def run_p0(project_root: str, run_id: str | None = None, runs_dir: str = "runs",
           extra_read_roots: list[str] | None = None) -> GraphState:
    """便捷入口：跑一次 P0 图并返回最终 state（含 understanding）。"""
    return build_p0_graph().invoke(_init_state(project_root, run_id, runs_dir, extra_read_roots))


def run_p0_p1(project_root: str, run_id: str | None = None, runs_dir: str = "runs",
              extra_read_roots: list[str] | None = None) -> GraphState:
    """便捷入口：跑一次 P0 → P1 图并返回最终 state（含 understanding 与 design）。"""
    return build_p0_p1_graph().invoke(_init_state(project_root, run_id, runs_dir, extra_read_roots))


def run_p0_p1_p2(project_root: str, run_id: str | None = None, runs_dir: str = "runs",
                 extra_read_roots: list[str] | None = None) -> GraphState:
    """便捷入口：跑一次 P0 → P1 → P2 图（含写出生成器代码）。"""
    return build_p0_p1_p2_graph().invoke(
        _init_state(project_root, run_id, runs_dir, extra_read_roots))


if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser(description="跑 CargoRush 闭环（默认仅 P0；--p1 到设计；--p2 到实现）")
    p.add_argument("project_root", nargs="?", default=".", help="待理解/增强的目标项目根")
    p.add_argument("--p1", action="store_true", help="跑到 P1 设计阶段")
    p.add_argument("--p2", action="store_true", help="跑到 P2 实现阶段（写出生成器代码；隐含 --p1）")
    p.add_argument("--data-root", action="append", default=None, dest="data_roots",
                   help="项目树之外、允许只读的数据根（可重复，如共享数据湖 OS-Atlas 路径）")
    args = p.parse_args()

    if args.p2:
        final = run_p0_p1_p2(args.project_root, extra_read_roots=args.data_roots)
    elif args.p1:
        final = run_p0_p1(args.project_root, extra_read_roots=args.data_roots)
    else:
        final = run_p0(args.project_root, extra_read_roots=args.data_roots)
    print("run_id:", final.get("run_id"), "| iteration:", final.get("iteration"))
    print("understanding md:", final.get("understanding_md_path"), "| P0 gate:", final.get("p0_gate"))
    if args.p1 or args.p2:
        print("design spec:", final.get("design_spec_path"), "| P1 gate:", final.get("p1_gate"))
    if args.p2:
        print("implementation:", final.get("p2_gate"))
