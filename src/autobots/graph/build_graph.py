"""装配 LangGraph StateGraph。

- build_p0_graph()    : 仅 P0（项目学习）。
- build_p0_p1_graph() : P0 → P1（设计）。
后续 P2/P3/P4 在此追加节点与（条件）边；P3 的循环/质检分支/人工中断用 LangGraph 的
条件边、interrupt、checkpointer 实现。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    _new_run_id,
    human_review_node,
    human_route_edge,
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


def build_p0_p1_p2_p3loop_graph(checkpointer=None, human_review: bool = False):
    """构建 P0→P1→P2→P3 + 修复闭环（v2）；human_review=True 时再挂人工审核环（v3，refine0702 §1）。

    默认（human_review=False，全自动）：p3_qc pass→END。
    human_review=True：p3_qc pass→human_review →[人工] approve→END / revise→p3_repair / redesign→p1_design
    （需 checkpointer 才能 interrupt 暂停+续跑）。"""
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
    g.add_conditional_edges("p3_repair", iterguard_edge, {"continue": "p3_qc", "stop": END})
    if human_review:
        g.add_node("human_review", human_review_node)
        g.add_conditional_edges("p3_qc", p3_check_edge, {"pass": "human_review", "repair": "p3_repair"})
        g.add_conditional_edges("human_review", human_route_edge,
                                {"approve": END, "revise": "p3_repair", "redesign": "p1_design"})
    else:
        g.add_conditional_edges("p3_qc", p3_check_edge, {"pass": END, "repair": "p3_repair"})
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


def _make_checkpointer(runs_dir: str, run_id: str):
    """文件型 SqliteSaver，落 runs/<run_id>/checkpoint.sqlite（跨进程续跑 = 人工审核暂停后恢复的地基）。"""
    import sqlite3
    from pathlib import Path
    from langgraph.checkpoint.sqlite import SqliteSaver
    d = Path(runs_dir) / run_id
    d.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(d / "checkpoint.sqlite"), check_same_thread=False)
    return SqliteSaver(conn)


def _is_paused(result: dict) -> bool:
    """图是否停在 interrupt（人工审核）。invoke 返回含 __interrupt__ 即暂停。"""
    return isinstance(result, dict) and "__interrupt__" in result


def run_p0_p1_p2_p3loop(project_root: str, run_id: str | None = None, runs_dir: str = "runs",
                        extra_read_roots: list[str] | None = None,
                        input_source_override: str | None = None,
                        max_iterations: int = 3,
                        target_example: str | None = None,
                        human_review: bool = False) -> GraphState:
    """便捷入口：跑 P0→P1→P2→P3 + 修复闭环（默认全自动，质检 PASS 即收尾）。
    human_review=True 时质检 PASS 后在 human_review 暂停（interrupt），返回含 __interrupt__；
    用 resume_p3loop 注入人工决定续跑。"""
    run_id = run_id or _new_run_id()
    ck = _make_checkpointer(runs_dir, run_id) if human_review else None  # interrupt 才需要 checkpointer
    graph = build_p0_p1_p2_p3loop_graph(checkpointer=ck, human_review=human_review)
    cfg = {"recursion_limit": 50}
    if human_review:
        cfg["configurable"] = {"thread_id": run_id}
    return graph.invoke(
        _init_state(project_root, run_id, runs_dir, extra_read_roots,
                    input_source_override, max_iterations, target_example), cfg)


def resume_p3loop(run_id: str, decision: str, patch: str = "", runs_dir: str = "runs") -> GraphState:
    """人工审核后续跑：从 checkpoint 恢复，注入 {decision, patch}，按 approve/revise/redesign 分流。
    可能再次停在下一轮 human_review（返回含 __interrupt__），如此往复直到 approve。"""
    from langgraph.types import Command
    graph = build_p0_p1_p2_p3loop_graph(
        checkpointer=_make_checkpointer(runs_dir, run_id), human_review=True)
    cfg = {"recursion_limit": 50, "configurable": {"thread_id": run_id}}
    return graph.invoke(Command(resume={"decision": decision, "patch": patch}), cfg)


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
    p.add_argument("--resume", default=None, dest="resume_run_id",
                   help="人工审核后续跑：传要恢复的 run_id（从 runs/<run_id>/checkpoint.sqlite 恢复）")
    p.add_argument("--decision", default="approve", choices=["approve", "revise", "redesign"],
                   help="人工决定：approve 通过定版 / revise 回P3.3微调 / redesign 回P1重设计")
    p.add_argument("--patch", default="", help="人工否决时给的方向（自由文本，喂修复/重设计 brief）")
    p.add_argument("--human-review", action="store_true", dest="human_review",
                   help="开启人工审核环（质检 PASS 后暂停转人工；默认关=全自动，PASS 即收尾）")
    args = p.parse_args()

    def _report_pause(result):
        """暂停在人工审核 → 打印待办与续跑命令。返回 True 表示已暂停。"""
        if not _is_paused(result):
            return False
        rf = ""
        try:
            rf = (result["__interrupt__"][0].value or {}).get("review_file", "")
        except Exception:  # noqa: BLE001
            pass
        rid = result.get("run_id") or args.resume_run_id
        print(f"\n⏸  已暂停待人工审核。审核料：{rf}")
        print(f"   续跑：python -m autobots.graph.build_graph --resume {rid} "
              f"--decision approve|revise|redesign [--patch \"方向\"]")
        return True

    if args.resume_run_id:
        final = resume_p3loop(args.resume_run_id, args.decision, args.patch)
        if not _report_pause(final):
            print("✅ 人工 approve，闭环收尾。run_id:", args.resume_run_id)
            print("P3 best:", final.get("p3_best"))
        raise SystemExit(0)

    if args.p3_loop:
        final = run_p0_p1_p2_p3loop(args.project_root, extra_read_roots=args.data_roots,
                                    input_source_override=args.input_source,
                                    max_iterations=args.max_iter, target_example=args.target_example,
                                    human_review=args.human_review)
        if _report_pause(final):
            raise SystemExit(0)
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
