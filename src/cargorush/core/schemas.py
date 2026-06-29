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


class Assumption(BaseModel):
    """对不确定点的【默认决策】——自治模式的主力：先查证，查不到就合理假设并记录依据，流程继续。"""
    topic: str = Field(description="该假设针对的问题/不确定点")
    decision: str = Field(description="据此采取的默认决策/取值（让下游能继续）")
    rationale: str = Field(description="为何这样决定（依据/线索/常识）")
    confidence: str = Field("medium", description="置信度：high / medium / low（low 的应优先被人工/IterGuard 复核）")


class ProjectUnderstanding(BaseModel):
    """ContextLearningAgent 的最终产物（P0 -> P1 的类型化契约）。"""
    task: TaskDefinition
    raw_data: DataSection = Field(description="项目用于合成新数据的原始数据（通常非 QA 对形式）")
    synthesized_data: DataSection = Field(description="项目已经合成的示例数据")
    generation: LogicUnderstanding = Field(description="当前已实现的数据生成逻辑")
    evaluation: LogicUnderstanding = Field(description="当前已实现的评估逻辑")
    constraints: ConstraintReport
    assumptions: list[Assumption] = Field(
        default_factory=list,
        description="对不确定点做出的默认决策（先查证、查不到就合理假设并记依据）；自治模式的主力字段")
    blocking_questions: list[str] = Field(
        default_factory=list,
        description="真查不到、且不决断就无法继续的问题；自治模式下应尽量为空（能假设的都进 assumptions）")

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
            *_render_assumptions(self.assumptions, self.blocking_questions),
        ]
        return "\n".join(lines)


def _render_assumptions(assumptions: list["Assumption"], blocking: list[str]) -> list[str]:
    """假设与阻塞问题的统一渲染（显著呈现，便于人工审核批量复核）。"""
    return [
        "## 假设与决策（已据此继续）",
        *([f"- [{a.confidence}] {a.topic} → 决策：{a.decision}（依据：{a.rationale}）"
           for a in assumptions] or ["- 无"]),
        "",
        "## 阻塞问题（需人工/上游解决）",
        *([f"- {q}" for q in blocking] or ["- 无"]),
        "",
    ]


# ---------------------------------------------------------------------------
# P1 设计阶段契约（design_agent 的产物）
#
# 同样：模型只填字段；generator_design_spec.md / review_instruction_v*.md 由
# to_spec_markdown() / to_review_markdown() 确定性渲染。schema/eval 是 P1 的【输出】，
# 仅落 runs/<run_id>/iter_<i>/，不自动写 configs/。
# ---------------------------------------------------------------------------

class FieldSpec(BaseModel):
    """目标数据的一个字段。"""
    name: str = Field(description="字段名")
    type: str = Field(description="类型，如 string / int / list / dict / bbox 等")
    description: str = Field(description="字段语义")
    required: bool = Field(True, description="是否必填")


class TargetDataSchema(BaseModel):
    """P1 定义的目标数据格式（P2 生成、B 校验都依据它）。"""
    data_format: str = Field("jsonl", description="目前仅 jsonl")
    fields: list[FieldSpec] = Field(default_factory=list, description="字段列表")
    json_schema: dict = Field(default_factory=dict,
                              description="标准 JSON Schema（供 B 确定性校验，可空）")
    example: Optional[dict] = Field(None, description="一条真实输出样例（确定性派生时填入，供 P2 对齐格式）")
    notes: str = Field("", description="格式约束 / 字段间关系")


class DiversityControl(BaseModel):
    """多样性控制策略（写进生成器设计）。"""
    temperature: float = Field(0.8, description="采样温度")
    top_p: float = Field(0.95, description="核采样 top-p")
    negative_prompts: list[str] = Field(default_factory=list, description="负向提示词")
    strategy_notes: str = Field("", description="多样性策略说明，如种子多样化 / 约束采样")


class FewShotExample(BaseModel):
    """引导生成的少样本示例；input/output 形状应贴合 target_schema。"""
    input: dict = Field(default_factory=dict, description="输入示例")
    output: dict = Field(default_factory=dict, description="期望输出示例（贴合目标 schema）")


class GeneratorPrompt(BaseModel):
    """生成器 Prompt 的结构化核心组件。"""
    system_prompt: str = Field(description="生成器大模型的系统提示词")
    user_template: str = Field(description="含占位符的用户输入模板（统一用 {var} 风格）")
    input_variables: list[str] = Field(default_factory=list,
                                        description="user_template 用到的占位符名")
    few_shot: list[FewShotExample] = Field(default_factory=list, description="Few-shot 示例集")
    diversity: DiversityControl = Field(default_factory=DiversityControl)


class GenStep(BaseModel):
    """生成流程的一步——【IO 可执行契约】，让 P2 能据此直接实现，而非读散文。"""
    name: str = Field(description="该步名称")
    inputs: list[str] = Field(default_factory=list,
                              description="输入源/路径/格式（相对项目根或外部数据根）")
    uses: str = Field("", description="该步用什么实现：模型路由名(generator/reviewer/nli) 或 工具/库(如 MobileSAM、脚本)")
    outputs: list[str] = Field(default_factory=list,
                               description="输出 artifact 的路径/格式（相对 runs/<run_id>/iter_<i>/）")
    params: dict = Field(default_factory=dict,
                         description="运行时参数：batch 大小 / 每次采样数 / 去重键 / 阈值等")
    description: str = Field(description="该步如何运作")


class GeneratorRuntime(BaseModel):
    """生成器整体运行时契约：P2 据此产出可执行代码、P3 据此运行。"""
    entrypoint: str = Field("generated/generator.py",
                            description="生成器入口脚本（相对 runs/<run_id>/iter_<i>/）")
    input_source: str = Field("", description="原始数据源路径 + 格式")
    output_path: str = Field("", description="生成数据落盘路径 + 格式")
    scale_target: str = Field("", description="规模目标，如 '原始数据 5-10 倍' 或具体条数")
    sampling: dict = Field(default_factory=dict,
                           description="采样/批参数：batch_size / 并发 / seed / 去重键 等")


class ReviewRule(BaseModel):
    """一条质检规则；显式标注落到 A（逐条语义/工具校验）还是 B（批级死脚本）。"""
    id: str = Field(description="规则 id，如 R1 / schema_ok")
    applies_to: str = Field(description='"A"=多智能体逐条评审 / "B"=确定性批级脚本')
    type: str = Field(description="规则类型，如 schema/format/exact-match/semantic/contradiction/repetition")
    check: str = Field(description="判定方式或阈值，如 '>0.95' / '字段齐全且类型匹配' / '无重复 ngram'")
    impl: str = Field("", description="具体实现：库/函数(如 jsonschema、rouge_score ROUGE-L、固定 NLI) 或模型路由名(reviewer/nli)")
    desc: str = Field(description="规则说明")


class ModelRouting(BaseModel):
    """P1 决定下游各 agent 用哪个【路由名】（须存在于 models.yaml 的 agents: 下）。
    只填路由名、不谈具体厂商；换模型只改 models.yaml 一处。"""
    generator: str = Field("generator", description="生成器模型的路由名（多模态任务需 VLM 端点）")
    reviewer: str = Field("reviewer", description="A 类逐条评审模型的路由名（多模态任务需 VLM）")
    nli: str = Field("nli", description="B 类 NLI / 探针模型的路由名")


class DesignOutput(BaseModel):
    """design_agent 的最终产物（P1 -> P2/P3 的类型化契约）。"""
    target_schema: TargetDataSchema = Field(description="目标数据格式")
    generation_plan: list[GenStep] = Field(default_factory=list, description="生成流程拆解（每步含 IO 契约）")
    runtime: GeneratorRuntime = Field(
        default_factory=GeneratorRuntime, description="生成器运行时契约（入口/输入源/输出/规模/采样）")
    generator_prompt: GeneratorPrompt = Field(description="生成器 Prompt 核心组件")
    model_routing: ModelRouting = Field(
        default_factory=ModelRouting, description="下游各 agent 的模型路由名（见 models.yaml）")
    review_rules: list[ReviewRule] = Field(default_factory=list, description="结构化质检规则（分流 A/B）")
    adversarial_checkpoints: list[str] = Field(
        default_factory=list,
        description="对抗性检查点：设想生成器偷懒/幻觉/复读，供 chunk_review(A) 专项核查")
    rationale: str = Field("", description="设计论述/取舍说明（保留模型的话，不重写结构化内容）")
    assumptions: list[Assumption] = Field(
        default_factory=list, description="对不确定点做出的默认决策（先查证、查不到就合理假设并记依据）")
    blocking_questions: list[str] = Field(
        default_factory=list, description="真查不到、且不决断就无法继续的问题；应尽量为空")

    # -------------------- 渲染 --------------------
    @staticmethod
    def _fmt_list(xs: list[str]) -> str:
        return "、".join(xs) if xs else "-"

    def _step_lines(self) -> list[str]:
        """渲染每个生成步骤的 IO 契约。"""
        out: list[str] = []
        for i, s in enumerate(self.generation_plan, 1):
            out += [
                f"  2.{i}) {s.name}",
                f"- 输入：{self._fmt_list(s.inputs)}",
                f"- 实现(模型路由/工具)：{s.uses or '-'}",
                f"- 输出：{self._fmt_list(s.outputs)}",
                f"- 参数：{json.dumps(s.params, ensure_ascii=False) if s.params else '-'}",
                f"- 说明：{s.description}",
            ]
        return out

    def to_spec_markdown(self) -> str:
        """渲染 generator_design_spec.md（P2 实现阶段的输入）。"""
        ts, gp, dv = self.target_schema, self.generator_prompt, self.generator_prompt.diversity
        rt = self.runtime
        lines = [
            "# Generator Design Spec",
            "",
            "## 1. 目标数据格式",
            f"- 格式：{ts.data_format}",
            "- 字段：",
            *([f"  - `{f.name}` ({f.type}{'，必填' if f.required else '，可选'})：{f.description}"
               for f in ts.fields] or ["  - （未定义）"]),
            f"- JSON Schema：`{json.dumps(ts.json_schema, ensure_ascii=False)}`",
            f"- 说明：{ts.notes or '-'}",
            "",
            "## 2. 生成流程拆解（每步含 IO 契约）",
            *(self._step_lines() or ["- （未拆解）"]),
            "",
            "## 3. 生成器运行时契约",
            f"- 入口：{rt.entrypoint}",
            f"- 输入源：{rt.input_source or '-'}",
            f"- 输出：{rt.output_path or '-'}",
            f"- 规模目标：{rt.scale_target or '-'}",
            f"- 采样/批参数：{json.dumps(rt.sampling, ensure_ascii=False) if rt.sampling else '-'}",
            "",
            "## 4. 生成器 Prompt",
            "### 4.1 System Prompt",
            gp.system_prompt or "-",
            "### 4.2 User Template",
            "```",
            gp.user_template or "-",
            "```",
            f"- 占位符：{self._fmt_list(gp.input_variables)}",
            "### 4.3 Few-shot 示例",
            *([f"- 输入 `{json.dumps(e.input, ensure_ascii=False)}` → 输出 "
               f"`{json.dumps(e.output, ensure_ascii=False)}`" for e in gp.few_shot]
              or ["- （无）"]),
            "### 4.4 多样性控制",
            f"- temperature={dv.temperature}，top_p={dv.top_p}",
            f"- 负向提示：{self._fmt_list(dv.negative_prompts)}",
            f"- 策略：{dv.strategy_notes or '-'}",
            "",
            "## 5. 模型路由（见 models.yaml 的 agents:）",
            f"- 生成器：{self.model_routing.generator}",
            f"- 评审(A)：{self.model_routing.reviewer}",
            f"- NLI(B)：{self.model_routing.nli}",
            "",
            "## 6. 设计论述",
            self.rationale or "-",
            "",
            *_render_assumptions(self.assumptions, self.blocking_questions),
        ]
        return "\n".join(lines)

    def to_review_markdown(self) -> str:
        """渲染 review_instruction_v*.md（A/B 质检指南）。"""
        a_rules = [r for r in self.review_rules if (r.applies_to or "").upper() == "A"]
        b_rules = [r for r in self.review_rules if (r.applies_to or "").upper() == "B"]
        other = [r for r in self.review_rules
                 if (r.applies_to or "").upper() not in ("A", "B")]

        def _rule_lines(rules):
            return [f"- [{r.id}] ({r.type}) {r.desc}　判定：{r.check}　实现：{r.impl or '-'}"
                    for r in rules] or ["- （无）"]

        lines = [
            "# Review Instruction",
            "",
            "## A. 多智能体逐条接地评审（chunk_review_agent）",
            *_rule_lines(a_rules),
            "",
            "### A 对抗性检查点（设想生成器偷懒/幻觉/复读）",
            *([f"- {c}" for c in self.adversarial_checkpoints] or ["- （无）"]),
            "",
            "## B. 确定性批级评估（死脚本）",
            *_rule_lines(b_rules),
            "",
        ]
        if other:
            lines += ["## 未分流规则（需明确 A/B）", *_rule_lines(other), ""]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# P2 实现阶段契约（implementation_agent 的产物）
# ---------------------------------------------------------------------------

class CodeFile(BaseModel):
    """一个要写入 generated/ 的代码文件（由模型产出 content，框架负责落盘）。"""
    path: str = Field(description="相对 generated/ 的文件路径，如 generator.py、utils/io.py")
    content: str = Field(description="文件的【完整】内容（可运行代码，不要省略）")


class ImplementationOutput(BaseModel):
    """P2 implementation_agent 的产物：生成器代码文件（content 由模型给，框架写盘）。"""
    code_files: list[CodeFile] = Field(
        default_factory=list, description="要写入 generated/ 的代码文件（path + 完整 content）")
    files: list[str] = Field(default_factory=list,
                             description="（框架据 code_files 落盘后回填）已写入的文件相对路径")
    entrypoint: str = Field("generated/generator.py",
                            description="生成器入口脚本（相对 iter 目录）")
    how_to_run: str = Field("", description="如何运行：命令 + 必要环境（如 PYTHONPATH=src）")
    notes: str = Field("", description="实现说明 / 与设计 spec 的偏差")
    assumptions: list[Assumption] = Field(
        default_factory=list, description="实现中做的默认决策（查不到就合理假设并记依据）")
    blocking_questions: list[str] = Field(
        default_factory=list, description="真无法继续的问题；应尽量为空")

    def to_markdown(self) -> str:
        lines = [
            "# Implementation",
            "",
            f"- 入口：{self.entrypoint}",
            f"- 运行方式：{self.how_to_run or '-'}",
            "- 文件：",
            *([f"  - {f}" for f in self.files] or ["  - （无）"]),
            f"- 说明：{self.notes or '-'}",
            "",
            *_render_assumptions(self.assumptions, self.blocking_questions),
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# P3 接地质检的结构化契约（A 逐条评审 / B 批级统计 / C 聚合判定）
# ---------------------------------------------------------------------------

class GroundingReview(BaseModel):
    """A：单条记录的接地评审结果。硬信号 = grounded；软信号 = quality/complexity。"""
    index: int = Field(description="该条在批次中的下标")
    grounded: bool = Field(description="硬信号：描述/答案是否真正对应输入（如图中 bbox 内元素）")
    abstained: bool = Field(False, description="评审弃权（reviewer 解析失败/调用失败，非数据问题）——应移出接地率分母，不计 fail")
    quality: float = Field(0.5, description="软信号：内容质量 0~1")
    complexity: float = Field(0.5, description="软信号：复杂度/信息量 0~1")
    reason: str = Field("", description="判定简要理由（尤其 fail 的原因）")


class ChunkReview(BaseModel):
    """A：一个 chunk 的逐条评审。"""
    chunk_id: int = Field(description="chunk 序号")
    reviews: list[GroundingReview] = Field(default_factory=list)


class BatchStats(BaseModel):
    """B：批级确定性统计（死脚本产出，可复现）。"""
    total: int = 0
    schema_valid: int = 0
    schema_valid_rate: float = 1.0
    dedup_rate: float = 0.0          # 重复条占比
    distinct_1: float = 1.0          # distinct-unigram
    distinct_2: float = 1.0          # distinct-bigram
    avg_len: float = 0.0             # 文本平均长度（字符）
    repetition_rate: float = 0.0     # 单条内重复度均值
    issues: list[str] = Field(default_factory=list)


class BatchVerdict(BaseModel):
    """C：聚合判定结果。"""
    passed: bool = Field(description="质检是否通过（按 eval.yaml 策略）")
    grounding_pass_rate: float = Field(0.0, description="接地通过率 = grounded / 已判定条数（已剔除 abstain）")
    abstain_rate: float = Field(0.0, description="评审弃权占比（reviewer 解析/调用失败，不计入接地率分母）")
    avg_quality: float = 0.0
    hard_failures: list[str] = Field(default_factory=list, description="未达标的硬信号")
    soft_warnings: list[str] = Field(default_factory=list)
    stats: Optional[BatchStats] = None

    def to_markdown(self) -> str:
        lines = [
            "# Batch Review Summary (P3 接地质检)",
            "",
            f"- **判定**：{'✅ 通过' if self.passed else '❌ 不通过'}",
            f"- 接地通过率：{self.grounding_pass_rate:.2%}（已剔除弃权）",
            f"- 评审弃权率：{self.abstain_rate:.2%}（reviewer 解析/调用失败，不计入接地率分母）",
            f"- 平均质量分：{self.avg_quality:.2f}",
        ]
        if self.stats:
            s = self.stats
            lines += [
                "",
                "## B 批级统计",
                f"- schema 合法率：{s.schema_valid_rate:.2%}（{s.schema_valid}/{s.total}）",
                f"- 重复率：{s.dedup_rate:.2%}",
                f"- distinct-1 / distinct-2：{s.distinct_1:.2f} / {s.distinct_2:.2f}",
                f"- 平均长度：{s.avg_len:.0f} 字符；单条重复度：{s.repetition_rate:.2f}",
                *([f"- ⚠️ {i}" for i in s.issues]),
            ]
        if self.hard_failures:
            lines += ["", "## 硬信号未达标", *[f"- ❌ {h}" for h in self.hard_failures]]
        if self.soft_warnings:
            lines += ["", "## 软信号告警", *[f"- ⚠️ {w}" for w in self.soft_warnings]]
        return "\n".join(lines)
