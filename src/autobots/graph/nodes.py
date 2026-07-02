"""LangGraph 节点封装。

节点是「读 state → 干活 → 返回要更新的 state 字段」的纯函数式包装：
业务逻辑仍住在 pipelines/ 与 agents/，节点只负责接线与产物落盘。
产物统一落 runs/<run_id>/iter_<iteration>/。
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import json
import logging

import shutil

from ..agents.context_learning_agent import run_context_learning
from ..agents.design_agent import run_design
from ..agents.implementation_agent import run_implementation, run_repair, smoke_run_generator
from ..gating.quality_gate import (
    _load_eval_cfg,
    assess_cross_stage,
    assess_design,
    assess_implementation,
    assess_understanding,
    eval_gen_budget,
)
from ..pipelines.p3_qc import build_failure_report, run_p3_qc
from .state import GraphState

from langgraph.types import interrupt

logger = logging.getLogger(__name__)


def _new_run_id() -> str:
    # 时间戳 + pid：秒级时间戳并发易撞（同秒起多个 run → 同一 run_id → 写进同一目录、iter 互相覆盖），
    # 附 pid 保证【并发唯一】。调用方仍可显式传 run_id 覆盖。
    return "run_" + time.strftime("%Y%m%d_%H%M%S", time.localtime()) + f"_{os.getpid()}"


_REPO_ROOT = Path(__file__).resolve().parents[3]  # src/autobots/graph/nodes.py -> 仓库根


def _runs_root(state: GraphState) -> Path:
    """runs 根目录：相对路径锚定到【仓库根】（而非 CWD），避免落到 src/runs/（refine0628 M1）。"""
    rd = Path(state.get("runs_dir", "runs"))
    return rd if rd.is_absolute() else _REPO_ROOT / rd


def _iter_dir(state: GraphState, run_id: str, iteration: int) -> Path:
    d = _runs_root(state) / run_id / f"iter_{iteration}"
    d.mkdir(parents=True, exist_ok=True)
    return d


_SAMPLE_NAMES = ("example.jsonl", "examples.jsonl", "sample.jsonl", "samples.jsonl",
                 "example.json", "demo.jsonl")


def _autodetect_sample(project_root) -> str:
    """自动探测【项目内已有的合成样例文件】（输出训练格式样例）。找到返回绝对路径，否则空串。"""
    root = Path(project_root)
    for name in _SAMPLE_NAMES:
        p = root / name
        if p.is_file():
            return str(p)
    return ""


def _verdict_score(v: dict) -> float:
    """给一轮 BatchVerdict 打"接近通过"的分，用于择优保留。
    通过最高；【没产出真实数据】(超时/跳过/空批)永远最差——绝不能让啥也没产的迭代当 best；
    有真实数据时【接地率主导】，硬失败数只做轻微 tie-break。"""
    if v.get("passed"):
        return 100.0 + float(v.get("grounding_pass_rate", 0.0))
    stats = v.get("stats")
    total = stats.get("total", 0) if isinstance(stats, dict) else 0
    if not total:
        return -100.0  # 超时/跳过/空批 → 最差，绝不当 best
    return float(v.get("grounding_pass_rate", 0.0)) - 0.05 * len(v.get("hard_failures", []))


def _produced(vd: dict) -> bool:
    """这轮是否【真产出了数据】。stats 为空（验收闸没过/生成挂/空批）= 没产出 = bootstrap 失败，
    与"产出了但质量差"是两码事——用来把"救活"和"提质"分开计数（refine0701）。"""
    stats = vd.get("stats")
    return bool(isinstance(stats, dict) and stats.get("total", 0))


def _update_best(state: GraphState, iteration: int, verdict: dict) -> dict:
    """返回更新后的 p3_best（当前轮更优则取代）。"""
    best = dict(state.get("p3_best") or {})
    score = _verdict_score(verdict)
    if not best or score > best.get("score", float("-inf")):
        best = {"iteration": iteration, "score": round(score, 3), "verdict": verdict}
    return best


def _history_entry(state: GraphState, iteration: int, vd: dict) -> dict:
    """迭代台账一条：{这轮改了什么 / 判定 / 接地率 / 为何失败}（refine0630 §5：喂给 repair 别重复试）。"""
    return {
        "iteration": iteration,
        "change": (state.get("last_repair_change") or "P2 初版")[:120],
        "passed": bool(vd.get("passed")),
        "produced": _produced(vd),
        "grounding": round(float(vd.get("grounding_pass_rate", 0.0)), 3),
        "fails": [str(h)[:70] for h in vd.get("hard_failures", [])][:3],
    }


def ledger_text(history: list) -> str:
    """把迭代台账渲染成给 repair 的紧凑文本（让它看清"试过什么、结果如何"，别重复死路）。"""
    if not history:
        return ""
    lines = ["【已试过的迭代台账（别重复试过且失败的改法）】"]
    for h in history:
        st = "PASS" if h.get("passed") else f"FAIL(接地{h.get('grounding', 0):.0%})"
        lines.append(f"- iter{h.get('iteration')}：改了「{h.get('change', '?')}」→ {st}"
                     + (f"；卡点 {h.get('fails')}" if h.get("fails") else ""))
    return "\n".join(lines)


# 验收闸墙钟上限：比 P3.1 批量(900s)早拦住"规模上才超时"的生成器，省一整轮 QC
_ACCEPTANCE_TIMEOUT = 600


def _acceptance_smoke(design, generated_dir, entrypoint, *, read_roots, target_root):
    """P2/修复节点的【验收闸】：用 gen_batch 量级真跑（agent 内循环 run_smoke 仍 limit=2 快迭代）。
    并按耗时【外推到 eval 量级】——"gen 量能过、eval 量会超时"的生成器在验收阶段就被拦（refine0630 §9 P2），
    而非到 P3.1 才崩、白烧一轮。预算随 batch 缩放（eval_gen_budget），并以单条耗时为准减固定开销偏差。"""
    import time
    cfg = _load_eval_cfg()
    gen_n = int(cfg.get("gen_batch_size", cfg.get("batch_size", 8)))
    eval_n = int(cfg.get("eval_batch_size", cfg.get("batch_size", gen_n)))
    budget = eval_gen_budget(cfg)
    base = int(cfg.get("gen_time_base_sec", 300))
    t0 = time.monotonic()
    res = smoke_run_generator(design, generated_dir, entrypoint, read_roots=read_roots,
                              target_root=target_root, limit=gen_n, timeout=_ACCEPTANCE_TIMEOUT)
    elapsed = time.monotonic() - t0
    # 扣掉固定开销(base)估【每条】成本，再外推到 eval 量（避免把建索引等一次性开销当每条、误杀）
    if res.ok and gen_n > 0 and eval_n > gen_n:
        per_record = max(0.0, (elapsed - base)) / gen_n
        est = base + per_record * eval_n
        if est > budget:
            res.ok = False
            res.issues.append(
                f"按 gen 量({gen_n}条 {elapsed:.0f}s，扣固定{base}s估每条{per_record:.0f}s)外推，"
                f"eval 量({eval_n}条)约需 {est:.0f}s ＞ 预算 {budget}s——放大会超时；"
                "请【并发调 VLM】(autobots.toolkit.parallel_map) / 限每条调用次数")
    return res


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
    runs_root = _runs_root(state) / run_id

    # 输出契约【确定性派生】：从合成样例文件（--target-example 或自动探测项目内 example.jsonl）
    # 抽出 target_schema，强制覆盖、移出 P0 飘忽的 synthesized 分类（refine0628-output-schema-drift）。
    from ..agents.design_agent import derive_target_schema
    target_example = (state.get("target_example") or "").strip() or _autodetect_sample(project_root)
    anchor = derive_target_schema(target_example) if target_example else None
    if anchor:
        logger.info("P1 [target_schema 从合成样例确定性派生] %s -> %s",
                    Path(target_example).name, [f.name for f in anchor.fields])

    # C1（refine0628）：design【不】拿 extra_read_roots——P0 广探发现任务即可，design 拿到数据湖
    # 会被海量文件名带偏、重新发现一个错任务。工具权限按阶段差异化。
    design = run_design(
        understanding, project_root,
        version=iteration + 1,          # review_instruction_v{iter+1}
        runs_root=runs_root,
        output_dir=iter_dir,
        target_schema_anchor=anchor,
        direction_patch=(state.get("direction_patch") or ""),  # 人工 redesign 打回的方向（refine0702 §1.4）
    )

    # 显式 pin：P0 对"精确挑出标注文件"非确定性，允许用户覆盖 input_source（最稳）
    override = (state.get("input_source_override") or "").strip()
    if override:
        design.runtime.input_source = override
        (iter_dir / "design_output.json").write_text(
            design.model_dump_json(indent=2), encoding="utf-8")
        logger.info("P1 [input_source 被显式 pin 覆盖] -> %s", override)

    gate = assess_design(design)
    cross = assess_cross_stage(understanding, design,  # 跨阶段一致性（C3 + 输出契约确定性锚）
                               output_fields=[f.name for f in anchor.fields] if anchor else None)
    gate.issues += cross.issues
    gate.warnings += cross.warnings
    gate.ok = gate.ok and cross.ok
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

    gate = assess_implementation(impl, generated_dir)  # 静态：写出 + 入口 py_compile
    # 最强 gate：验收闸（batch 级 limit）真跑 + 按 P1.target_schema 校验（catches 规模上才超时/崩）
    smoke = _acceptance_smoke(design, generated_dir, impl.entrypoint,
                              read_roots=state.get("extra_read_roots"), target_root=project_root)
    gate.issues += smoke.issues
    gate.warnings += smoke.warnings
    gate.ok = gate.ok and smoke.ok
    (iter_dir / "p2_gate.json").write_text(
        json.dumps(gate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("P2 %s", gate.summary())

    return {
        "implementation": impl,
        "p2_gate": gate.to_dict(),
    }


def p3_qc_node(state: GraphState) -> dict[str, Any]:
    """P3 节点（v1 QC 单趟）：小规模生成 → A/B/C 接地质检 → 布尔判定。

    读：design（必需）、project_root、run_id、runs_dir、iteration、extra_read_roots
    写：p3_verdict
    """
    design = state.get("design")
    if design is None:
        raise ValueError("GraphState 缺少 design（需先跑 P1/P2）")
    project_root = state.get("project_root")
    if not project_root:
        raise ValueError("GraphState 缺少 project_root")

    run_id = state.get("run_id") or _new_run_id()
    iteration = state.get("iteration", 0)
    iter_dir = _iter_dir(state, run_id, iteration)
    generated_dir = iter_dir / "generated"

    # 验收闸已 FAIL（生成器没跑通/超时）→ 不必再花时间 QC（必然 0 条/超时），直接出 FAIL 判定、
    # 把闸的报错带进失败报告供修复用，省一整轮无谓的 batch 生成。
    p2g = state.get("p2_gate") or {}
    if p2g and not p2g.get("ok", True):
        from ..core.schemas import BatchVerdict
        verdict = BatchVerdict(passed=False, grounding_pass_rate=0.0,
                               hard_failures=["生成器未通过验收闸，跳过质检直接判 FAIL：" + "; ".join(p2g.get("issues", []))[:200]])
        (iter_dir / "batch_review_summary.md").write_text(verdict.to_markdown(), encoding="utf-8")
        logger.info("P3 [QC iter=%d 跳过：验收闸未过] %s", iteration, p2g.get("issues"))
        vd = verdict.model_dump()
        history = list(state.get("p3_history", []))
        history.append(_history_entry(state, iteration, vd))
        return {"p3_verdict": vd, "p3_history": history,
                "p3_best": _update_best(state, iteration, vd)}

    verdict = run_p3_qc(
        design, generated_dir,
        read_roots=state.get("extra_read_roots"),
        target_root=project_root,
        iter_dir=iter_dir,
        logger=logger, iteration=iteration)
    logger.info("P3 [QC iter=%d %s] | 接地通过率 %.0f%%", iteration,
                "PASS" if verdict.passed else "FAIL", verdict.grounding_pass_rate * 100)

    vd = verdict.model_dump()
    history = list(state.get("p3_history", []))
    history.append(_history_entry(state, iteration, vd))
    best = _update_best(state, iteration, vd)
    if best.get("iteration") == iteration:
        logger.info("P3 [iter=%d 刷新最佳] score=%.3f", iteration, best.get("score", 0))
    return {"p3_verdict": vd, "p3_history": history, "p3_best": best}


def p1_gate_edge(state: GraphState) -> str:
    """P1 设计自检闸有【硬 issue】（如 target_schema 漂成输入形状）→ halt 转人工，
    别让坏契约白烧整轮 P2(代码生成+验收)+P3(生成+评审)（refine0630 §9 P1）。否则 continue。"""
    g = state.get("p1_gate") or {}
    if g.get("ok", True):
        return "continue"
    logger.warning("P1 [gate 有硬 issue，拦车转人工，不下跑 P2/P3]：%s", g.get("issues"))
    return "halt"


def p3_check_edge(state: GraphState) -> str:
    """P3_Check 条件边：质检通过 → 转人工审核(pass)；否则 → 修复(repair)。
    注：自动质检 PASS 不再直接 END——refine0702 §1：还要过人工闸（通过才定版/放量）。"""
    v = state.get("p3_verdict") or {}
    return "pass" if v.get("passed") else "repair"


def _human_review_md(state: GraphState, run_id: str) -> str:
    """汇人工审核所需全部料（refine0702 §1.2：样本 + QC判定 + assumptions + 轨迹 + 护栏flag）。"""
    best = state.get("p3_best") or {}
    vd = best.get("verdict") or state.get("p3_verdict") or {}
    stats = vd.get("stats") or {}
    best_it = best.get("iteration", state.get("iteration", 0))
    L = [f"# 人工审核请求 — run `{run_id}`", "",
         f"**最佳迭代** iter {best_it}（score {best.get('score')}）", "",
         "## 一、QC 自动判定",
         f"- 判定：**{'PASS' if vd.get('passed') else 'FAIL'}**",
         f"- 接地通过率：**{vd.get('grounding_pass_rate', 0):.1%}**（弃权率 {vd.get('abstain_rate', 0):.0%}）"]
    if stats:
        L.append(f"- schema {stats.get('schema_valid_rate', 0):.0%} | distinct-2 {stats.get('distinct_2', 0):.2f} "
                 f"| 单条重复度 {stats.get('repetition_rate', 0):.2f} | 去重率 {stats.get('dedup_rate', 0):.0%} "
                 f"| 样本数 {stats.get('total', 0)}")
    for w in vd.get("soft_warnings", []):
        L.append(f"- {w}" if str(w).startswith("⚠️") else f"- ⚠️ {w}")
    # 低置信 assumptions（refine0702 §1.2：人工正是要复核它们）
    pu = state.get("understanding")
    assumptions = getattr(pu, "assumptions", None) if pu is not None else None
    if assumptions:
        low = [a for a in assumptions if str(getattr(a, "confidence", "")).lower() == "low"]
        if low:
            L += ["", "## 二、低置信假设（请重点复核）"]
            L += [f"- {getattr(a, 'statement', a)}" for a in low[:8]]
    # 迭代轨迹
    L += ["", "## 三、迭代轨迹", ledger_text(state.get("p3_history", [])) or "（无）"]
    # 最佳批次样本
    L += ["", "## 四、最佳批次样本（抽看质量/方向）"]
    bp = _iter_dir(state, run_id, best_it) / "dataset_batch.jsonl"
    if bp.exists():
        rows = [ln for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in rows[:5]:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            msgs = r.get("messages") or []
            q = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            L.append(f"- Q: {q[:100].strip()}\n  A: {a[:120].strip()}")
    L += ["", "## 五、请决定（用 CLI 续跑，本进程已暂停）",
          f"- 通过定版：`--resume {run_id} --decision approve`",
          f"- 微调回P3.3：`--resume {run_id} --decision revise --patch \"方向，如：描述再具体、别产验证类\"`",
          f"- 重设计回P1：`--resume {run_id} --decision redesign --patch \"设计级问题，如：任务理解偏了/覆盖缺X类\"`"]
    return "\n".join(L)


def human_review_node(state: GraphState) -> dict[str, Any]:
    """人工审核闸（refine0702 §1）：QC PASS 后暂停，把料写盘 + interrupt；
    人工用 --resume 注入决定（approve/revise/redesign + direction_patch），从断点续跑。"""
    run_id = state.get("run_id") or _new_run_id()
    review_path = _runs_root(state) / run_id / "human_review.md"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(_human_review_md(state, run_id), encoding="utf-8")
    logger.info("P3 [⏸ 待人工审核] 料已写 %s —— 用 `--resume %s --decision approve|revise|redesign [--patch ...]` 续跑",
                review_path, run_id)
    decision = interrupt({"review_file": str(review_path), "run_id": run_id})  # 暂停；resume 时返回注入值
    if not isinstance(decision, dict):
        decision = {"decision": str(decision)}
    d = (decision.get("decision") or "approve").strip()
    patch = (decision.get("patch") or "").strip()
    logger.info("P3 [人工决定=%s]%s", d, ("｜patch: " + patch[:100]) if patch else "")
    return {"human_decision": d, "direction_patch": patch}


def human_route_edge(state: GraphState) -> str:
    """人工决定分流（refine0702 §1.4）：approve→END / revise→P3.3修复 / redesign→P1重设计。"""
    d = (state.get("human_decision") or "approve").strip()
    if d == "revise":
        return "revise"
    if d == "redesign":
        return "redesign"
    return "approve"


def p3_repair_node(state: GraphState) -> dict[str, Any]:
    """3.3 修复：据质检报错，在【上一轮生成器】基础上针对性修复，产出新 iter 的生成器。

    读：design、p3_verdict、iteration、project_root、extra_read_roots
    写：iteration(+1)、implementation、p2_gate（修复后再过一道试跑闸）
    """
    design = state.get("design")
    project_root = state.get("project_root")
    run_id = state.get("run_id") or _new_run_id()
    cur_iter = state.get("iteration", 0)
    new_iter = cur_iter + 1

    # keep-best：从【迄今最佳】迭代的生成器出发修复（而非可能已 regress 的 latest），
    # 并据【最佳那轮】的质检报错来修——避免坏修复在 regression 上累加、葬送好结果。
    best = state.get("p3_best") or {}
    src_iter = best.get("iteration", cur_iter)
    src_dir = _iter_dir(state, run_id, src_iter)
    new_dir = _iter_dir(state, run_id, new_iter)
    new_gen = new_dir / "generated"
    if new_gen.exists():
        shutil.rmtree(new_gen)
    shutil.copytree(src_dir / "generated", new_gen, ignore=shutil.ignore_patterns("__pycache__"))

    # 失败报告 = 【人工方向(若有，最高优先)】+ 迭代台账（试过什么/为何失败）+ 最佳那轮的具体报错
    patch = (state.get("direction_patch") or "").strip()
    report = ((f"【人工审核方向·最高优先，务必据此改】\n{patch}\n\n" if patch else "")
              + ledger_text(state.get("p3_history", [])) + "\n\n"
              + build_failure_report(src_dir, best.get("verdict") or state.get("p3_verdict") or {}))
    logger.info("P3.3 [修复 iter %d→%d，从最佳 iter %d 出发] 据报错+台账修复生成器…",
                cur_iter, new_iter, src_iter)
    impl = run_repair(design, project_root, generated_dir=new_gen, failure_report=report,
                      extra_read_roots=state.get("extra_read_roots"),
                      output_path=new_dir / "implementation.md")
    (new_dir / "generator_patch.md").write_text(
        f"# Generator Patch (从最佳 iter {src_iter} → iter {new_iter})\n\n"
        f"## 修复针对的质检报错（来自 iter {src_iter}）\n\n{report}\n\n"
        f"## 修复说明\n\n{impl.notes or '-'}\n", encoding="utf-8")

    # 修复后再过验收闸（batch 级 limit，确保规模上也跑通、不会在 P3.1 才超时）
    smoke = _acceptance_smoke(design, new_gen, impl.entrypoint,
                              read_roots=state.get("extra_read_roots"), target_root=project_root)
    (new_dir / "p2_gate.json").write_text(
        json.dumps(smoke.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("P3.3 [修复后试跑闸] %s", smoke.summary())

    # 记下这轮"改了什么"，供下一轮 QC 写进台账（让 repair 看清历史尝试）
    change = (impl.notes or "未说明改动").strip().replace("\n", " ")[:120]
    return {"iteration": new_iter, "implementation": impl, "p2_gate": smoke.to_dict(),
            "last_repair_change": change}


def iterguard_edge(state: GraphState) -> str:
    """IterGuard 条件边。把两种失败分开算，别让"救活"被"提质"的早停掐死（refine0701）：
      · bootstrap 失败（验收闸没过 / 生成器没产出）→ 不是质量差，不喂质量早停；
        末尾【连续 K_boot 轮救不活】才停（默认 3）。生成器一旦跑通，streak 归零、进质量阶段。
      · 质量迭代（真产出但没过阈值）→ 只在【已产出的迭代间】算无提升；连续 K 轮无提升才早停
        （别在 best 附近原地震荡白烧，refine0630 §5/§9-P3）。
    到最大迭代一律 stop。否则 continue 回 P3 再质检。"""
    it = state.get("iteration", 0)
    if it >= state.get("max_iterations", 3):
        logger.info("IterGuard [到达最大迭代 %d，强制退出转人工]", state.get("max_iterations", 3))
        return "stop"
    hist = state.get("p3_history") or []
    # 救活预算：末尾连续几轮没产出（生成器还没跑通）——独立计数，别被质量早停提前判死
    tail_boot = 0
    for h in reversed(hist):
        if h.get("produced"):
            break
        tail_boot += 1
    boot_k = state.get("bootstrap_max_rounds", 3)
    if tail_boot >= boot_k:
        logger.info("IterGuard [连续 %d 轮生成器跑不通/没产出，救不活，转人工]", tail_boot)
        return "stop"
    # 质量无提升早停：只在【已产出】的迭代间算（bootstrap 失败不参与）；best 还没产出则不触发（仍在救活）
    produced = [h for h in hist if h.get("produced")]
    best_it = (state.get("p3_best") or {}).get("iteration")
    k = state.get("early_stop_rounds", 2)
    if produced and best_it is not None and any(h.get("iteration") == best_it for h in produced):
        last_produced = max(h.get("iteration", 0) for h in produced)
        if last_produced - best_it >= k:
            logger.info("IterGuard [质量连续 %d 轮无提升(best=iter%d)，早停转人工]", last_produced - best_it, best_it)
            return "stop"
    return "continue"
