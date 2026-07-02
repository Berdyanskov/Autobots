"""P3 v1：小规模生成 + 自动化接地质检（QC 单趟：生成 → A/B/C → 判定）。

修复循环（3.3）+ IterGuard + LangGraph 循环留作 P3 v2。本模块产出：
  dataset_batch.jsonl（3.1）、rule_check_results.json（B）、chunk_reviews/（A）、batch_review_summary.md（C）
并返回 BatchVerdict。生成器执行复用 P2 的沙箱链路（requirements.txt → conda env）。
"""

from __future__ import annotations

import json
from pathlib import Path

from ..agents.eval_agents.chunk_review_agent import review_batch
from ..agents.implementation_agent import (
    _detect_entrypoint,
    _resolve_input,
    _run_generator,
)
from ..core.schemas import DesignOutput
from ..evaluators.batch_evaluator import evaluate_batch
from ..gating.quality_gate import _load_eval_cfg, aggregate_and_judge, eval_gen_budget
from ..runtime.sandbox import ensure_env, read_requirements


def generate_batch(design: DesignOutput, generated_dir, *, read_roots, target_root,
                   n: int, out_path, timeout: int = 900) -> list:
    """3.1：跑生成器产 n 条到 out_path（沙箱感知）。返回记录列表。"""
    gdir = Path(generated_dir)
    entry_rel = _detect_entrypoint(gdir, design.runtime.entrypoint)
    if not (gdir / entry_rel).exists():
        raise RuntimeError("未找到可执行入口")
    inp = _resolve_input((design.runtime.input_source or "").strip(), read_roots, target_root)
    if inp is None:
        raise RuntimeError(f"定位不到 input_source: {design.runtime.input_source!r}")
    python_exe = None
    reqs = read_requirements(gdir)
    if reqs:
        python_exe = ensure_env(reqs, log_dir=gdir.parent)["python"]

    rc, tail, out = _run_generator(gdir, entry_rel, inp, n, timeout, python_exe=python_exe)
    if rc != 0 or not out.exists():
        raise RuntimeError(f"批量生成失败(rc={rc}): …{tail}")
    # 逐行解析、坏行跳过计数（一行坏不丢整批——refine0630 §9 P4）
    records, bad = [], 0
    for ln in out.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                records.append(json.loads(ln))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"[generate_batch] 跳过 {bad} 个非法 JSON 行，保留 {len(records)} 条", flush=True)
    Path(out_path).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    return records


def build_failure_report(iter_dir, verdict_dict: dict, max_reasons: int = 6) -> str:
    """把 P3 判定的硬/软信号 + 若干条失败评审理由，汇成给 3.3 修复 agent 的报错清单。"""
    iter_dir = Path(iter_dir)
    lines = ["【接地质检未通过——需修复的问题】"]
    for h in verdict_dict.get("hard_failures", []):
        lines.append(f"- [硬] {h}")
    for w in verdict_dict.get("soft_warnings", []):
        lines.append(f"- [软] {w}")
    # 载入实际记录（把失败条的真实 Q/A 摆给修复 agent 看——比抽象理由更能定位生成器缺陷）。
    # A/B 分治（refine0702 §2.1）：A 逐条 Q/A 按 review index 回查，必须读【A 实评的抽样】grounding_sample
    # （index 才对齐）；无抽样文件则回退全量池（向后兼容旧 run）。B 批级证据读【全量池】dataset_batch。
    def _load_indexed(path):
        d = {}
        if path.exists():
            for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines()):
                if ln.strip():
                    try:
                        d[i] = json.loads(ln)
                    except json.JSONDecodeError:
                        pass
        return d

    pool_recs = _load_indexed(iter_dir / "dataset_batch.jsonl")
    sample_path = iter_dir / "grounding_sample.jsonl"
    sample_recs = _load_indexed(sample_path) if sample_path.exists() else pool_recs

    def _qa_snippet(idx):
        r = sample_recs.get(idx)
        if not isinstance(r, dict):
            return ""
        msgs = r.get("messages") or []
        q = a = ""
        for m in msgs:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                if m.get("role") == "user":
                    q = m["content"]
                elif m.get("role") == "assistant":
                    a = m["content"]
        return f"\n    Q: {q[:90].strip()}\n    A(实际生成，看它哪不对): {a[:160].strip()}"

    # 收集 grounded=false 的具体理由 + 实际烂答案（最能指出生成器哪错了）
    reasons = []
    cdir = iter_dir / "chunk_reviews"
    if cdir.exists():
        for f in sorted(cdir.glob("chunk_review_*.json")):
            try:
                ch = json.loads(f.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            for r in ch.get("reviews", []):
                if not r.get("grounded") and r.get("reason"):
                    reasons.append(f"- 第{r.get('index')}条 fail：{r['reason'][:140]}{_qa_snippet(r.get('index'))}")
    if reasons:
        lines.append("\n【逐条接地失败：评审理由 + 实际生成的 Q/A（据此定位生成逻辑/prompt 缺陷）】")
        lines += reasons[:max_reasons]

    # 批级指标失败时附【可操作证据】（refine0629 乙：让 B 的反馈像 A 一样可定位，而非光秃数字）
    hard_text = " ".join(verdict_dict.get("hard_failures", []))
    if pool_recs and any(k in hard_text for k in ("重复度", "distinct", "重复率")):
        from ..evaluators.batch_evaluator import batch_evidence
        ev = batch_evidence([pool_recs[i] for i in sorted(pool_recs)])
        evlines: list[str] = []
        if "重复度" in hard_text and ev["repetition"]:
            evlines += ["  · 最重复的样本（看高频重复词 → 多半是 prompt/模板在自我重复）："]
            evlines += [f"    {x}" for x in ev["repetition"]]
        if "distinct" in hard_text and ev["diversity"]:
            evlines.append(f"  · 全批最常复现的词组（多样性低 = 套话/模板过多）：{ev['diversity']}")
        if "重复率" in hard_text and ev["dedup"]:
            evlines += ["  · 完全重复的记录（采样撞车）："] + [f"    {x}" for x in ev["dedup"]]
        if evlines:
            lines.append("\n【批级指标失败的具体证据（据此定位是哪条/哪些词在重复，针对性改）】")
            lines += evlines
    return "\n".join(lines)


def run_p3_qc(design: DesignOutput, generated_dir, *, read_roots, target_root, iter_dir,
              eval_config=None, logger=None, iteration: int = 0):
    """P3 v1 QC 单趟。返回 BatchVerdict；产物写到 iter_dir。"""
    iter_dir = Path(iter_dir)
    cfg = _load_eval_cfg(eval_config)
    batch_size = int(cfg.get("eval_batch_size", cfg.get("batch_size", 24)))  # 质检只信 eval 量
    chunk_size = int(cfg.get("chunk_size", 8))

    def log(m):
        if logger:
            logger.info(m)

    # 3.1 小规模生成（生成器可能挂——P2 gate 已 FAIL；P3 不该被带崩，优雅出 FAIL 判定）
    log(f"P3.1 生成 {batch_size} 条…")
    try:
        records = generate_batch(design, generated_dir, read_roots=read_roots,
                                 target_root=target_root, n=batch_size,
                                 out_path=iter_dir / "dataset_batch.jsonl",
                                 timeout=eval_gen_budget(cfg))  # 预算随 batch 缩放
    except Exception as e:  # noqa: BLE001
        from ..core.schemas import BatchVerdict
        log(f"P3.1 生成失败：{str(e)[:200]}")
        verdict = BatchVerdict(passed=False, grounding_pass_rate=0.0,
                               hard_failures=[f"3.1 批量生成失败（生成器跑挂）：{str(e)[:200]}"])
        (iter_dir / "batch_review_summary.md").write_text(verdict.to_markdown(), encoding="utf-8")
        return verdict
    log(f"P3.1 实得 {len(records)} 条")

    # B 确定性批级评估——在【全量池】上算（refine0702 §2.1：集合级指标 distinct/dedup 在子集上
    # 会系统性低估问题；B 近零成本，必须全量）。
    stats = evaluate_batch(records, (design.target_schema.json_schema or None))
    (iter_dir / "rule_check_results.json").write_text(
        stats.model_dump_json(indent=2), encoding="utf-8")
    log(f"P3.B（全量 {len(records)} 条）schema合法率={stats.schema_valid_rate:.0%} "
        f"去重率={stats.dedup_rate:.0%} distinct-2={stats.distinct_2:.2f}")

    # A 逐条接地评审——【抽样】即可（refine0702 §2.1/§2.2：接地率是逐条均值，随机抽样是无偏估计，
    # 省 VLM）。仅当 池 > a_sample_size 才抽；抽样写出 grounding_sample.jsonl，失败报告据它按 index 回查 Q/A。
    a_n = int(cfg.get("a_sample_size", batch_size))
    if len(records) > a_n:
        import random
        # 种子【随迭代号变】→ 每轮换一批评审样本（refine0702 §2.3/§7.1：防生成器"应试"固定评估集；
        # 固定种子会每轮抽同一批 index、正踩应试）。同轮内可复现。
        idx = sorted(random.Random(20260702 + iteration).sample(range(len(records)), a_n))
        sample = [records[i] for i in idx]
        log(f"P3.A 从 {len(records)} 条池随机抽 {a_n} 条评审（轮换种子，接地率无偏估计，省 VLM）")
    else:
        sample = records
    (iter_dir / "grounding_sample.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sample), encoding="utf-8")
    chunks, flat = review_batch(sample, chunk_size=chunk_size, route="reviewer")
    cdir = iter_dir / "chunk_reviews"
    cdir.mkdir(parents=True, exist_ok=True)
    for ch in chunks:
        (cdir / f"chunk_review_{ch.chunk_id}.json").write_text(
            ch.model_dump_json(indent=2), encoding="utf-8")
    gp = (sum(1 for r in flat if r.grounded) / len(flat)) if flat else 0.0
    log(f"P3.A 接地通过率={gp:.0%}（{sum(1 for r in flat if r.grounded)}/{len(flat)}）")

    # C 聚合判定
    verdict = aggregate_and_judge(flat, stats, config_path=eval_config)
    (iter_dir / "batch_review_summary.md").write_text(verdict.to_markdown(), encoding="utf-8")
    log(f"P3.C 判定={'PASS' if verdict.passed else 'FAIL'} "
        + ("| 硬信号未达标: " + "; ".join(verdict.hard_failures) if verdict.hard_failures else ""))
    return verdict
