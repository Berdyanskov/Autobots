"""装配 LangGraph StateGraph。

- build_p0_graph()    : 仅 P0（项目学习）。
- build_p0_p1_graph() : P0 → P1（设计）。
后续 P2/P3/P4 在此追加节点与（条件）边；P3 的循环/质检分支/人工中断用 LangGraph 的
条件边、interrupt、checkpointer 实现。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    iterguard_edge,
    p0_context_learning_node,
    p1_design_node,
    p1_gate_edge,
    p2_implementation_node,
    p3_check_edge,
    p3_qc_node,
    p3_repair_node,
)
from .state import GraphState

# P1 自检闸硬 issue → halt 转人工（拦车，不白烧下游）；否则进 P2。三图复用。
_P1_BRANCH = {"continue": "p2_implementation", "halt": END}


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
                extra_read_roots: list[str] | None,
                input_source_override: str | None = None,
                max_iterations: int | None = None,
                target_example: str | None = None) -> GraphState:
    init: GraphState = {"project_root": project_root, "runs_dir": runs_dir}
    if run_id:
        init["run_id"] = run_id
    if extra_read_roots:
        init["extra_read_roots"] = extra_read_roots
    if input_source_override:
        init["input_source_override"] = input_source_override
    if max_iterations is not None:
        init["max_iterations"] = max_iterations
    if target_example:
        init["target_example"] = target_example
    return init


def build_p0_p1_p2_graph(checkpointer=None):
    """构建 P0 → P1 → P2 的图。"""
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_node("p1_design", p1_design_node)
    g.add_node("p2_implementation", p2_implementation_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", "p1_design")
    g.add_conditional_edges("p1_design", p1_gate_edge, _P1_BRANCH)
    g.add_edge("p2_implementation", END)
    return g.compile(checkpointer=checkpointer)


def build_p0_p1_p2_p3_graph(checkpointer=None):
    """构建 P0 → P1 → P2 → P3（v1 QC 单趟）的图。"""
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_node("p1_design", p1_design_node)
    g.add_node("p2_implementation", p2_implementation_node)
    g.add_node("p3_qc", p3_qc_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", "p1_design")
    g.add_conditional_edges("p1_design", p1_gate_edge, _P1_BRANCH)
    g.add_edge("p2_implementation", "p3_qc")
    g.add_edge("p3_qc", END)
    return g.compile(checkpointer=checkpointer)


def build_p0_p1_p2_p3loop_graph(checkpointer=None):
    """构建 P0→P1→P2→P3 + 修复闭环（v2）：
    p3_qc →[P3_Check] pass→END / fail→p3_repair →[IterGuard] continue→p3_qc / stop→END。"""
    g = StateGraph(GraphState)
    g.add_node("p0_context_learning", p0_context_learning_node)
    g.add_node("p1_design", p1_design_node)
    g.add_node("p2_implementation", p2_implementation_node)
    g.add_node("p3_qc", p3_qc_node)
    g.add_node("p3_repair", p3_repair_node)
    g.add_edge(START, "p0_context_learning")
    g.add_edge("p0_context_learning", "p1_design")
    g.add_conditional_edges("p1_design", p1_gate_edge, _P1_BRANCH)
    g.add_edge("p2_implementation", "p3_qc")
    g.add_conditional_edges("p3_qc", p3_check_edge, {"pass": END, "repair": "p3_repair"})
    g.add_conditional_edges("p3_repair", iterguard_edge, {"continue": "p3_qc", "stop": END})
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


def run_p0_p1_p2_p3(project_root: str, run_id: str | None = None, runs_dir: str = "runs",
                    extra_read_roots: list[str] | None = None,
                    input_source_override: str | None = None,
                    target_example: str | None = None) -> GraphState:
    """便捷入口：跑一次 P0 → P1 → P2 → P3（v1 QC 单趟）图。"""
    return build_p0_p1_p2_p3_graph().invoke(
        _init_state(project_root, run_id, runs_dir, extra_read_roots,
                    input_source_override, target_example=target_example))


def run_p0_p1_p2_p3loop(project_root: str, run_id: str | None = None, runs_dir: str = "runs",
                        extra_read_roots: list[str] | None = None,
                        input_source_override: str | None = None,
                        max_iterations: int = 3,
                        target_example: str | None = None) -> GraphState:
    """便捷入口：跑 P0→P1→P2→P3 + 修复闭环（v2），到质检通过或 IterGuard 上限。"""
    # 修复循环可能多轮，放宽 LangGraph 递归上限（节点数 × 轮数）
    return build_p0_p1_p2_p3loop_graph().invoke(
        _init_state(project_root, run_id, runs_dir, extra_read_roots,
                    input_source_override, max_iterations, target_example),
        {"recursion_limit": 50})


if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser(description="跑 Autobots 闭环（默认仅 P0；--p1 到设计；--p2 到实现）")
    p.add_argument("project_root", nargs="?", default=".", help="待理解/增强的目标项目根")
    p.add_argument("--p1", action="store_true", help="跑到 P1 设计阶段")
    p.add_argument("--p2", action="store_true", help="跑到 P2 实现阶段（写出生成器代码；隐含 --p1）")
    p.add_argument("--p3", action="store_true", help="跑到 P3 接地质检（v1 QC 单趟；隐含 --p2）")
    p.add_argument("--p3-loop", action="store_true", dest="p3_loop",
                   help="跑 P3 + 修复闭环（v2：质检不过则 3.3 修复→再质检，到 IterGuard 上限）")
    p.add_argument("--max-iter", type=int, default=3, dest="max_iter",
                   help="修复循环最大迭代数（IterGuard 上限，默认 3）")
    p.add_argument("--data-root", action="append", default=None, dest="data_roots",
                   help="项目树之外、允许只读的数据根（可重复，如共享数据湖 OS-Atlas 路径）")
    p.add_argument("--input-source", default=None, dest="input_source",
                   help="显式 pin 生成器输入源（覆盖 P1 设计里的 runtime.input_source；"
                        "P0 挑标注文件非确定性时用它兜底，如 .../OS-Atlas/web_domain/fineweb_3m.json）")
    p.add_argument("--target-example", default=None, dest="target_example",
                   help="输出样例文件（确定性派生 target_schema；缺省自动探测项目内 example.jsonl）")
    args = p.parse_args()

    if args.p3_loop:
        final = run_p0_p1_p2_p3loop(args.project_root, extra_read_roots=args.data_roots,
                                    input_source_override=args.input_source,
                                    max_iterations=args.max_iter, target_example=args.target_example)
    elif args.p3:
        final = run_p0_p1_p2_p3(args.project_root, extra_read_roots=args.data_roots,
                                input_source_override=args.input_source,
                                target_example=args.target_example)
    elif args.p2:
        final = run_p0_p1_p2(args.project_root, extra_read_roots=args.data_roots)
    elif args.p1:
        final = run_p0_p1(args.project_root, extra_read_roots=args.data_roots)
    else:
        final = run_p0(args.project_root, extra_read_roots=args.data_roots)
    _p3 = args.p3 or args.p3_loop
    print("run_id:", final.get("run_id"), "| iteration:", final.get("iteration"))
    print("understanding md:", final.get("understanding_md_path"), "| P0 gate:", final.get("p0_gate"))
    if args.p1 or args.p2 or _p3:
        print("design spec:", final.get("design_spec_path"), "| P1 gate:", final.get("p1_gate"))
    if args.p2 or _p3:
        print("implementation:", final.get("p2_gate"))
    if _p3:
        print("P3 verdict:", final.get("p3_verdict"))
    if args.p3_loop:
        print("P3 history:", final.get("p3_history"))
        print("P3 best:", final.get("p3_best"))
