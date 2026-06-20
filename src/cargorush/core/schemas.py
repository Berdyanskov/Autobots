import json
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 结构化输出契约（P0 的产物 → P1 的输入）（context_learning_agent 适用）
#
# 设计：模型只负责【填字段】（要素），渲染成报告版式是 to_markdown() 的职责。
# 字段说明同时充当模型填写时的指引，故写得具体些。所有描述性字段用中文。
# ---------------------------------------------------------------------------

class TaskDefinition(BaseModel):
    """1. 项目目标：要生成什么数据。"""
    goal: str = Field(description="通俗、清晰、高信息密度地说明本项目要合成/增强什么数据")
    task_type: str = Field(description="任务类型，如 QA / grounding / 数学推理 / 代码 等")
    examples: list[str] = Field(default_factory=list, description="若干示例，帮助阐述目标（可空）")
    notes: str = Field("", description="补充说明或不确定之处")


class DataSection(BaseModel):
    """一类数据的结构（维度2）+ 分布（维度3）。用于 raw_data / synthesized_data 两类。"""
    exists: bool = Field(description="该类数据是否存在；不存在填 false 并在 notes 说明")
    path: str = Field("", description="相对项目根的路径（文件或目录），若有")
    data_format: str = Field("jsonl", description="数据格式，目前仅允许 jsonl")
    fields: list[str] = Field(default_factory=list, description="每条样本的字段名列表")
    example: dict = Field(default_factory=dict, description="一条代表性样本（值可截断）")
    coverage: dict[str, float] = Field(
        default_factory=dict, description="类别 -> 占比（如 {'button': 0.7}）；未知留空")
    gaps: list[str] = Field(default_factory=list, description="覆盖不足 / 缺失的类别")
    notes: str = Field("", description="格式约束/字段语义/分布说明；不存在时说明后续规划")


class PipelineStep(BaseModel):
    """生成/评估流程中的一步（对应报告里的 4.x) / 5.x)）。"""
    name: str = Field(description="该步的概述名称")
    files: list[str] = Field(default_factory=list, description="涉及的脚本/文件（相对路径）")
    outputs: list[str] = Field(default_factory=list, description="该步的输出文件（相对路径，如有）")
    explanation: str = Field(description="该步如何运作（通俗、清晰、高信息密度，可若干自然段）")


class LogicUnderstanding(BaseModel):
    """当前生成逻辑（维度4）/ 当前评估逻辑（维度5）：分步讲清已实现的流程。"""
    exists: bool = Field(description="是否已有该逻辑；没有填 false")
    kind: str = Field("", description="类型概述，如 prompt-based/template-based/rule-based/exact-match/unit-test 等")
    steps: list[PipelineStep] = Field(default_factory=list, description="按执行顺序的各步；没有则空")
    notes: str = Field("", description="补充说明；不存在时如实写明")


class ConstraintReport(BaseModel):
    """6. 工程约束。"""
    budget: str = Field("unknown", description="预算 / 成本限制")
    network_allowed: Optional[bool] = Field(None, description="是否允许联网")
    models: list[str] = Field(default_factory=list, description="可用模型")
    speed_requirement: str = Field("unknown", description="速度 / 吞吐要求")
    dependencies: list[str] = Field(default_factory=list, description="关键依赖框架")


class ProjectUnderstanding(BaseModel):
    """ContextLearningAgent 的最终产物（P0 -> P1 的类型化契约）。"""
    task: TaskDefinition
    raw_data: DataSection = Field(description="项目用于合成新数据的原始数据（通常非 QA 对形式）")
    synthesized_data: DataSection = Field(description="项目已经合成的示例数据")
    generation: LogicUnderstanding = Field(description="当前已实现的数据生成逻辑")
    evaluation: LogicUnderstanding = Field(description="当前已实现的评估逻辑")
    constraints: ConstraintReport
    open_questions: list[str] = Field(
        default_factory=list, description="信息不足、需人工确认的问题（不要编造答案）")

    # -------------------- 渲染（版式集中在此，模型不负责排版）--------------------
    @staticmethod
    def _fmt_list(xs: list[str]) -> str:
        return "、".join(xs) if xs else "-"

    @staticmethod
    def _data_structure_block(d: "DataSection") -> list[str]:
        if not d.exists:
            return [f"- 不存在。{d.notes or '需后续规划收集/生成。'}"]
        return [
            f"- 路径：{d.path or '-'}（格式：{d.data_format}）",
            f"- 字段：{ProjectUnderstanding._fmt_list(d.fields) if d.fields else '未知'}",
            f"- 示例：`{json.dumps(d.example, ensure_ascii=False)}`",
            f"- 说明：{d.notes or '-'}",
        ]

    @staticmethod
    def _data_distribution_block(d: "DataSection") -> list[str]:
        if not d.exists:
            return ["- 不存在。"]
        dist = json.dumps(d.coverage, ensure_ascii=False) if d.coverage else "未知"
        return [
            f"- 分布：{dist}",
            f"- 缺口：{ProjectUnderstanding._fmt_list(d.gaps)}",
        ]

    @staticmethod
    def _logic_block(logic: "LogicUnderstanding", sec: int) -> list[str]:
        if not logic.exists:
            return [f"- 不存在。{logic.notes or '需后续设计实现。'}"]
        out = [f"- 类型：{logic.kind or '-'}"]
        for i, s in enumerate(logic.steps, 1):
            out += [
                f"  {sec}.{i}) {s.name}",
                f"- 涉及文件/脚本：{ProjectUnderstanding._fmt_list(s.files)}",
                f"- 输出文件：{ProjectUnderstanding._fmt_list(s.outputs)}",
                f"- {s.explanation}",
            ]
        if logic.notes:
            out.append(f"- 备注：{logic.notes}")
        return out

    def to_markdown(self) -> str:
        """渲染成 project_understanding.md（保留 6 维编号与 2.1/2.2、3.1/3.2 拆分）。"""
        t, c = self.task, self.constraints
        lines = [
            "# Project Understanding",
            "",
            "## 1. 项目目标",
            f"- 目标：{t.goal}",
            f"- 任务类型：{t.task_type}",
            f"- 示例：{self._fmt_list(t.examples)}",
            f"- 备注：{t.notes or '-'}",
            "",
            "## 2. 数据结构",
            "### 2.1 项目用于合成的原始数据",
            *self._data_structure_block(self.raw_data),
            "### 2.2 项目已合成的示例数据",
            *self._data_structure_block(self.synthesized_data),
            "",
            "## 3. 数据分布",
            "### 3.1 项目用于合成的原始数据",
            *self._data_distribution_block(self.raw_data),
            "### 3.2 项目已合成的示例数据",
            *self._data_distribution_block(self.synthesized_data),
            "",
            "## 4. 当前生成逻辑",
            *self._logic_block(self.generation, 4),
            "",
            "## 5. 当前评估逻辑",
            *self._logic_block(self.evaluation, 5),
            "",
            "## 6. 工程约束",
            f"- 预算：{c.budget}",
            f"- 联网：{c.network_allowed}",
            f"- 模型：{self._fmt_list(c.models)}",
            f"- 速度要求：{c.speed_requirement}",
            f"- 关键依赖：{self._fmt_list(c.dependencies)}",
            "",
            "## 待确认问题",
            *([f"- {q}" for q in self.open_questions] or ["- 无"]),
            "",
        ]
        return "\n".join(lines)
