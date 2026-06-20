"""装配 LangGraph StateGraph。

目前只接入 P0（项目学习）节点：START → p0 → END。
后续阶段（P1 设计、P2 实现、P3 生成+质检闭环、P4 放量）在此追加节点与（条件）边，
P3 的循环 / 质检分支 / 人工中断用 LangGraph 的条件边、interrupt、checkpointer 实现。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import p0_context_learning_node
from .state import GraphState


def build_p0_graph(checkpointer=None):
    """构建仅含 P0 的图（可独立运行 / 测试）。

    Args:
        checkpointer: 可选，LangGraph checkpointer，用于断点续跑。
    """
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", END)
    return g.compile(checkpointer=checkpointer)


def run_p0(project_root: str, run_id: str | None = None, runs_dir: str = "runs") -> GraphState:
    """便捷入口：跑一次 P0 图并返回最终 state（含 understanding）。"""
    graph = build_p0_graph()
    init: GraphState = {"project_root": project_root, "runs_dir": runs_dir}
    if run_id:
        init["run_id"] = run_id
    return graph.invoke(init)


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "."
    final = run_p0(target)
    print("run_id:", final.get("run_id"))
    print("md:", final.get("understanding_md_path"))
    print(final["understanding"].to_markdown())
