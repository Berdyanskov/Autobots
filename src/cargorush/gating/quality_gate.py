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
