"""P0/P1 产出后的【确定性自检闸】（refine0627 的 F）。

目的：自治流水线没有人把关，别带着空洞产物进入 P2。节点产出后跑一道纯确定性检查：
- issues（硬问题）：必填结构字段为空 → 触发 run_* 的有界再投一轮（INVESTIGATE）。
- warnings（软提醒）：阻塞问题多 / 低置信假设多 / IO 契约或规则 impl 不完整 → 记录、供人工/未来 P3 IterGuard 参考。
不做联网/LLM，O(1)。
"""

from __future__ import annotations

import py_compile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GateResult:
    ok: bool
    issues: list[str] = field(default_factory=list)     # 硬问题（必填字段空）
    warnings: list[str] = field(default_factory=list)   # 软提醒

    def summary(self) -> str:
        head = "PASS" if self.ok else "FAIL"
        parts = [f"[gate {head}]"]
        if self.issues:
            parts.append("issues: " + "; ".join(self.issues))
        if self.warnings:
            parts.append("warnings: " + "; ".join(self.warnings))
        return " | ".join(parts)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "issues": self.issues, "warnings": self.warnings}


def assess_understanding(pu) -> GateResult:
    """P0 产物自检。"""
    issues: list[str] = []
    warnings: list[str] = []

    if not (pu.task.goal or "").strip():
        issues.append("task.goal 为空")
    if not (pu.task.task_type or "").strip():
        warnings.append("task.task_type 为空")
    if pu.raw_data.exists and not (pu.raw_data.path or "").strip():
        warnings.append("raw_data 标记存在但 path 为空")
    if pu.raw_data.exists and not pu.raw_data.fields:
        warnings.append("raw_data 标记存在但 fields 未知")
    if pu.generation.exists and not pu.generation.steps:
        issues.append("generation 标记存在但 steps 为空（未讲清流程）")
    if pu.evaluation.exists and not pu.evaluation.steps:
        warnings.append("evaluation 标记存在但 steps 为空")
    if pu.blocking_questions:
        warnings.append(f"{len(pu.blocking_questions)} 个阻塞问题待解")
    low = [a for a in pu.assumptions if (a.confidence or "").lower() == "low"]
    if low:
        warnings.append(f"{len(low)} 个低置信假设需复核")

    return GateResult(ok=not issues, issues=issues, warnings=warnings)


def assess_design(do) -> GateResult:
    """P1 产物自检（含 E 的可执行性：IO 契约 / runtime / 规则 impl）。"""
    issues: list[str] = []
    warnings: list[str] = []

    if not do.target_schema.fields:
        issues.append("target_schema.fields 为空")
    if not (do.generator_prompt.system_prompt or "").strip():
        issues.append("generator_prompt.system_prompt 为空")
    if not (do.generator_prompt.user_template or "").strip():
        issues.append("generator_prompt.user_template 为空")
    if not do.generation_plan:
        issues.append("generation_plan 为空")
    if not do.review_rules:
        issues.append("review_rules 为空")

    thin = [s.name for s in do.generation_plan if not s.uses and not s.outputs]
    if thin:
        warnings.append(f"{len(thin)} 个生成步骤缺 uses/outputs（IO 契约不完整）")
    if not (do.runtime.input_source or "").strip():
        warnings.append("runtime.input_source 为空")
    if not (do.runtime.scale_target or "").strip():
        warnings.append("runtime.scale_target 为空（规模目标未定）")
    no_impl = [r.id for r in do.review_rules if not (r.impl or "").strip()]
    if no_impl:
        warnings.append(f"{len(no_impl)} 条规则缺 impl（未落到具体库/路由）")
    if do.blocking_questions:
        warnings.append(f"{len(do.blocking_questions)} 个阻塞问题待解")

    return GateResult(ok=not issues, issues=issues, warnings=warnings)


def assess_cross_stage(pu, do, output_fields=None) -> GateResult:
    """跨阶段一致性（refine0628 C3 + output-schema-drift §3.5）：P1.target_schema 是否仍是【输出训练形状】。

    output_fields：从合成样例【确定性派生】的输出字段（最权威的输出锚）。给定则以它为准。
    否则退回 P0 的 synthesized 字段。【绝不】拿 raw（输入标注）字段当输出锚——target==raw 正是
    "输出 schema 漂成输入形状"的灾难（本次 0% 的根因），要主动逮住而非放行。
    """
    issues: list[str] = []
    warnings: list[str] = []

    target = {f.name for f in do.target_schema.fields}
    raw_fields = set(pu.raw_data.fields) if pu.raw_data.fields else set()

    anchor: set[str] = set()
    anchor_src = ""
    if output_fields:
        anchor, anchor_src = set(output_fields), "合成样例(确定性派生)"
    elif pu.synthesized_data.exists and pu.synthesized_data.fields:
        anchor, anchor_src = set(pu.synthesized_data.fields), "P0.synthesized_data"

    if not target:
        issues.append("P1.target_schema.fields 为空，无法核对是否贴合输出训练格式")
    elif anchor:
        if not (anchor & target):
            issues.append(
                f"P1.target_schema{sorted(target)} 与{anchor_src}输出字段{sorted(anchor)} 无交集"
                "（疑似 target_schema 偏离了输出训练形状）")
    elif raw_fields and target == raw_fields:
        # 没有输出锚，但 target 与 raw 输入字段【完全相同】= 输出漂成输入形状（没做 raw→输出转换）
        issues.append(
            f"P1.target_schema{sorted(target)} 与【输入标注】字段完全相同——疑似输出 schema 漂成输入形状"
            "（数据合成必须把 raw 变换成训练格式；请用 --target-example 指定输出样例确认正确输出 schema）")
    else:
        warnings.append("无输出样例可锚定 target_schema（建议 --target-example 提供 example.jsonl 以确定性派生）")

    return GateResult(ok=not issues, issues=issues, warnings=warnings)


def assess_implementation(impl, generated_dir) -> GateResult:
    """P2 产物自检：是否写出文件、入口是否存在且能 py_compile（语法）。"""
    issues: list[str] = []
    warnings: list[str] = []
    gdir = Path(generated_dir)

    if not impl.files:
        issues.append("未写出任何文件")
    entry_rel = impl.entrypoint
    if entry_rel.startswith("generated/"):
        entry_rel = entry_rel[len("generated/"):]
    entry = gdir / entry_rel
    if not entry.exists():
        issues.append(f"入口不存在: {impl.entrypoint}")
    else:
        try:
            py_compile.compile(str(entry), doraise=True)
        except py_compile.PyCompileError as e:
            issues.append(f"入口语法错误: {str(e)[:120]}")
    if impl.blocking_questions:
        warnings.append(f"{len(impl.blocking_questions)} 个阻塞问题待解")
    if not (impl.how_to_run or "").strip():
        warnings.append("how_to_run 为空")

    return GateResult(ok=not issues, issues=issues, warnings=warnings)


# ---------------------------------------------------------------------------
# C：P3 接地质检的聚合判定（A 逐条 + B 批级 → 布尔，读 eval.yaml 策略）
# ---------------------------------------------------------------------------

def _load_eval_cfg(config_path=None) -> dict:
    from pathlib import Path as _P
    import yaml
    path = _P(config_path) if config_path else _P(__file__).resolve().parents[3] / "configs" / "eval.yaml"
    if not path.exists():
        return {}
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("eval", {}) or {}


def eval_gen_budget(cfg: dict | None = None) -> int:
    """eval 量级生成的墙钟预算 = base + 每条预算 × eval_batch_size（随 batch 缩放，refine0630）。
    被 P3.1 generate_batch 的 timeout 与验收闸外推的预算共用。"""
    cfg = cfg if cfg is not None else _load_eval_cfg()
    eval_n = int(cfg.get("eval_batch_size", cfg.get("batch_size", 24)))
    base = int(cfg.get("gen_time_base_sec", 300))
    per = int(cfg.get("gen_time_per_record_sec", 40))
    return base + per * eval_n


def aggregate_and_judge(reviews, stats, *, config_path=None):
    """C：合并 A（逐条接地评审）与 B（批级统计），按 eval.yaml 策略塌缩成 BatchVerdict。
    硬信号优先：任一硬信号不达标 → passed=False（无论软信号多好）。"""
    from ..core.schemas import BatchVerdict

    cfg = _load_eval_cfg(config_path)
    hard = cfg.get("hard", {})
    batch = cfg.get("batch", {})
    soft = cfg.get("soft", {})

    n = len(reviews)
    # 弃权（reviewer 解析/调用失败）移出接地率分母——别把评审仪器失误算成数据差（D3 去偏）
    judged = [r for r in reviews if not getattr(r, "abstained", False)]
    nj = len(judged)
    abstain_rate = ((n - nj) / n) if n else 0.0
    grounding_pass_rate = (sum(1 for r in judged if r.grounded) / nj) if nj else 0.0
    avg_quality = (sum(r.quality for r in judged) / nj) if nj else 0.0

    hard_failures: list[str] = []
    soft_warnings_extra: list[str] = []
    gmin = hard.get("grounding_pass_rate_min", 0.8)
    if nj == 0 and n:
        hard_failures.append(f"全部 {n} 条评审弃权（reviewer 解析/调用失败），无法判定接地——需修评审仪器")
    elif nj and grounding_pass_rate < gmin:
        hard_failures.append(f"接地通过率 {grounding_pass_rate:.2%} < 下限 {gmin:.0%}（已剔除 {n-nj} 条弃权）")
    amax = hard.get("abstain_rate_max", 0.4)
    if abstain_rate > amax:
        soft_warnings_extra.append(
            f"评审弃权率 {abstain_rate:.0%} 偏高（>{amax:.0%}）——reviewer 不稳，接地率可信度打折，建议修评审")
    # 满分护栏（refine0702 §7.2）：接地率异常高 → 疑 reviewer 偏松/未鉴别（假阳性），挂显著警告。
    # 不硬判 fail（人工闸未建前硬判会死循环，修复救不了"裁判太松"）；人工闸落地后升级为硬路由转人工。
    guard = cfg.get("guardrails", {})
    sus = guard.get("suspicious_grounding_min", 0.95)
    if nj >= 10 and grounding_pass_rate >= sus:
        soft_warnings_extra.append(
            f"⚠️ 接地率 {grounding_pass_rate:.0%} 异常高（≥{sus:.0%}）——有鉴别力的裁判在真实合成数据上极少给满分，"
            f"reviewer 可能偏松/未鉴别（假阳性风险），此结果需【人工抽检校准】后才可信（refine0702 §7.2）")
    smin = hard.get("schema_valid_rate_min", 1.0)
    if stats and stats.schema_valid_rate < smin:
        hard_failures.append(f"schema 合法率 {stats.schema_valid_rate:.2%} < 下限 {smin:.0%}")
    if stats:
        dmax = batch.get("dedup_rate_max", 0.2)
        if stats.dedup_rate > dmax:
            hard_failures.append(f"重复率 {stats.dedup_rate:.2%} > 上限 {dmax:.0%}")
        d2min = batch.get("distinct_2_min", 0.3)
        if stats.distinct_2 < d2min:
            hard_failures.append(f"distinct-2 {stats.distinct_2:.2f} < 下限 {d2min}")
        rmax = batch.get("repetition_rate_max", 0.5)
        if stats.repetition_rate > rmax:
            hard_failures.append(f"单条重复度 {stats.repetition_rate:.2f} > 上限 {rmax}")

    soft_warnings: list[str] = list(soft_warnings_extra)
    qwarn = soft.get("quality_min_warn", 0.5)
    if nj and avg_quality < qwarn:
        soft_warnings.append(f"平均质量分 {avg_quality:.2f} < 告警线 {qwarn}")

    passed = not hard_failures
    if soft.get("enforce_soft", False) and soft_warnings:
        passed = False

    return BatchVerdict(
        passed=passed, grounding_pass_rate=grounding_pass_rate, abstain_rate=abstain_rate,
        avg_quality=avg_quality, hard_failures=hard_failures, soft_warnings=soft_warnings, stats=stats)
