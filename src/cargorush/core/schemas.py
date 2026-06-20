import json
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 结构化输出契约（P0 的产物 → P1 的输入）（context_learning_agent适用）
# ---------------------------------------------------------------------------

class TaskDefinition(BaseModel):
    """1. 项目目标：要生成什么数据。"""
    goal: str = Field(description="一句话说明本项目要合成 / 增强什么数据")
    task_type: str = Field(description="任务类型，如 QA / grounding / 数学推理 / 代码 等")
    notes: str = Field("", description="补充说明或不确定之处")


class DataSchema(BaseModel):
    """2. 数据结构：现有数据长什么样（仅 jsonl）。"""
    fields: list[str] = Field(default_factory=list, description="每条样本的字段名列表")
    example: dict = Field(default_factory=dict, description="一条代表性样本（值可截断）")
    format_notes: str = Field("", description="格式约束 / 字段语义说明")


class CoverageReport(BaseModel):
    """3. 数据分布：覆盖了哪些类别、缺什么。"""
    distribution: dict[str, float] = Field(
        default_factory=dict, description="类别 -> 占比（如 {'button': 0.7}）；未知留空"
    )
    gaps: list[str] = Field(default_factory=list, description="覆盖不足 / 缺失的类别")
    has_existing_data: bool = Field(True, description="是否已有现成数据")


class GeneratorUnderstanding(BaseModel):
    """4. 当前生成器。"""
    exists: bool = Field(False, description="是否已有 generator")
    kind: str = Field("", description="prompt-based / template-based / rule-based / synthetic-engine / none")
    location: str = Field("", description="相关代码相对路径，若有")
    notes: str = Field("", description="工作方式简述")


class EvaluationUnderstanding(BaseModel):
    """5. 当前评估器。"""
    exists: bool = Field(False, description="是否已有评测")
    methods: list[str] = Field(default_factory=list, description="如 exact-match / unit-test / reward-model")
    location: str = Field("", description="相关代码相对路径，若有")
    notes: str = Field("", description="评测方式简述")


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
    data_schema: DataSchema
    coverage: CoverageReport
    generator: GeneratorUnderstanding
    evaluation: EvaluationUnderstanding
    constraints: ConstraintReport
    open_questions: list[str] = Field(
        default_factory=list, description="信息不足、需人工确认的问题（不要编造答案）"
    )

    def to_markdown(self) -> str:
        """渲染成 project_understanding.md。"""
        c = self.constraints
        lines = [
            "# Project Understanding",
            "",
            "## 1. 项目目标",
            f"- 目标：{self.task.goal}",
            f"- 任务类型：{self.task.task_type}",
            f"- 备注：{self.task.notes or '-'}",
            "",
            "## 2. 数据结构",
            f"- 字段：{', '.join(self.data_schema.fields) or '未知'}",
            f"- 示例：`{json.dumps(self.data_schema.example, ensure_ascii=False)}`",
            f"- 说明：{self.data_schema.format_notes or '-'}",
            "",
            "## 3. 数据分布",
            f"- 是否已有数据：{'是' if self.coverage.has_existing_data else '否'}",
            f"- 分布：{json.dumps(self.coverage.distribution, ensure_ascii=False) or '未知'}",
            f"- 缺口：{', '.join(self.coverage.gaps) or '-'}",
            "",
            "## 4. 当前生成器",
            f"- 是否存在：{'是' if self.generator.exists else '否'}（{self.generator.kind or 'none'}）",
            f"- 位置：{self.generator.location or '-'}",
            f"- 说明：{self.generator.notes or '-'}",
            "",
            "## 5. 当前评估器",
            f"- 是否存在：{'是' if self.evaluation.exists else '否'}",
            f"- 方法：{', '.join(self.evaluation.methods) or '-'}",
            f"- 位置：{self.evaluation.location or '-'}",
            f"- 说明：{self.evaluation.notes or '-'}",
            "",
            "## 6. 工程约束",
            f"- 预算：{c.budget}",
            f"- 联网：{c.network_allowed}",
            f"- 模型：{', '.join(c.models) or '未知'}",
            f"- 速度要求：{c.speed_requirement}",
            f"- 关键依赖：{', '.join(c.dependencies) or '未知'}",
            "",
            "## 待确认问题",
            *([f"- {q}" for q in self.open_questions] or ["- 无"]),
            "",
        ]
        return "\n".join(lines)