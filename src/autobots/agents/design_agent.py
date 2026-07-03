"""DesignAgent (P1) — 设计阶段。

输入：P0 产出的结构化 ProjectUnderstanding（由节点注入 prompt，不重读磁盘）。
产出：结构化 DesignOutput → 渲染 generator_design_spec.md + review_instruction_v*.md，
      仅落 runs/<run_id>/iter_<i>/（不自动写 configs/）。

设计要点（见与用户的评审共识）：
- schema / 质检规则是 P1 的【输出】，不是输入；不读不存在的 configs/schemas、configs/eval。
- 两个文件系统分清：探查工具作用于【目标项目根】(被增强的项目)，read_prior_design 作用于
  【Autobots 侧 runs/<run_id>/】。
- 复用 P0 的受限/带上限工具（repo_tree/file_reader/code_search/...）探查目标项目已有的生成器与数据。
- 模型只填 DesignOutput 字段；两份 .md 由 schema 的 to_*_markdown() 渲染。
- 复用 core/agent_io 的结构化输出回退（应对 Qwen397B 缺 structured_response）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..core.agent_io import invoke_structured_agent
from ..core.llm_config import get_model_for_agent
from ..core.schemas import DesignOutput, ProjectUnderstanding
from .context_learning_agent import make_tools  # 复用目标根的受限探查工具

AGENT_NAME = "design"  # 对应 configs/models.yaml 的 agents.design


def make_design_tools(runs_root: str | Path | None = None):
    """design 专属工具：JSON Schema 校验、prompt 占位符 dry-run、（可选）读上一轮设计。"""
    import jsonschema
    from langchain_core.tools import tool

    @tool
    def validate_json_schema(schema_content: str) -> str:
        """校验一段 JSON Schema 是否语法合法。

        Args:
            schema_content: JSON 字符串形式的 JSON Schema。
        """
        try:
            obj = json.loads(schema_content)
        except json.JSONDecodeError as e:
            return f"JSON 解析失败: {e}"
        try:
            jsonschema.Draft202012Validator.check_schema(obj)
            return "OK: 合法的 JSON Schema"
        except jsonschema.exceptions.SchemaError as e:
            return f"非法 JSON Schema: {e.message}"

    @tool
    def dry_run_prompt_compile(template: str, variables: list[str]) -> str:
        """检查 prompt 模板的 {占位符} 是否与给定变量匹配（统一 {var} 风格）。

        Args:
            template: 含占位符的模板字符串。
            variables: 代码侧将提供的变量名列表。
        """
        placeholders = set(re.findall(r"\{([a-zA-Z_]\w*)\}", template))
        given = set(variables or [])
        missing = sorted(placeholders - given)   # 模板用到但未声明
        unused = sorted(given - placeholders)    # 声明了但模板没用
        try:
            template.format(**{k: "x" for k in placeholders})
            fmt = "占位符可正常 format"
        except Exception as e:  # noqa: BLE001
            fmt = f"format 失败: {e}"
        return (f"模板占位符: {sorted(placeholders) or '无'}\n"
                f"未声明(模板用到但 variables 缺): {missing or '无'}\n"
                f"未使用(variables 多余): {unused or '无'}\n{fmt}")

    tools = [validate_json_schema, dry_run_prompt_compile]

    if runs_root is not None:
        root = Path(runs_root).resolve()

        @tool
        def read_prior_design(version: int) -> str:
            """读取本 run 上一轮迭代的设计产物 iter_<version>/design_output.json（首轮无历史）。

            Args:
                version: 迭代号，对应 runs/<run_id>/iter_<version>/。
            """
            p = root / f"iter_{version}" / "design_output.json"
            if not p.exists():
                return f"不存在: iter_{version}/design_output.json（首轮无历史，可忽略）"
            return p.read_text(encoding="utf-8", errors="ignore")[:8000]

        tools.append(read_prior_design)

    return tools


SYSTEM_PROMPT = (
    "你是一名资深的数据合成方案设计师，负责 P1 设计阶段。\n"
    "输入是 P0 阶段产出的《项目理解报告》（已在用户消息中给出）。你的任务：据此设计本项目的\n"
    "数据生成器与质检方案，把结果【填进结构化对象 DesignOutput 的各字段】。\n"
    "所有描述性字段用中文，通俗清晰、信息密度高；你只填要素，不要自己排版/写整篇 markdown。\n"
    "整条流水线【全自动】、没有人来答疑：处理不确定性用三步——先 INVESTIGATE 查证，查不到就 "
    "ASSUME 做默认决策写进 assumptions（含 confidence），只有真无法继续才写 blocking_questions（尽量空）。"
    "凡该拍板的（数据规模、正负比、采样参数等）都自己定并记依据；禁止编造事实，但合理假设不算编造。\n\n"
    "按以下思路推进：\n"
    "1) Align 对齐：先读理解报告；必要时用工具探查【目标项目】已有的生成器/评估代码与真实数据"
    "（repo_tree / code_search / file_reader / dataset_sampler / dataset_statistics）。\n"
    "2) Decompose 拆解：把合成目标拆成可控步骤填入 generation_plan。每步是【IO 可执行契约】，"
    "不要写散文——填 inputs（输入源/路径/格式）、uses（用哪个模型路由名或工具/库）、outputs（输出 "
    "artifact 路径/格式）、params（batch/采样数/去重键/阈值等）、description（如何运作）。让 P2 能照着实现。\n"
    "3) Draft 草拟：定义 target_schema；写 generator_prompt（system_prompt / user_template 用 {var} 占位 / "
    "few_shot 贴合 target_schema / diversity）；填 runtime 运行时契约（entrypoint 默认 generated/generator.py、"
    "input_source 原始数据源、output_path 输出落盘、scale_target 规模目标【该拍板就拍，别只丢 blocking】、sampling 采样参数）。\n"
    "4) Adversarial 对抗性评审设计：写 adversarial_checkpoints；把质检规则填进 review_rules——每条标注 "
    "applies_to（'A' 逐条语义/工具校验 / 'B' 确定性死脚本），并填 impl【具体实现】：B 落到具体库/函数"
    "（如 jsonschema、rouge_score 的 ROUGE-L、固定 NLI 模型），A 落到模型路由名（reviewer/nli）。规则要能被真正执行。"
    "**这些规则由下游 P3 质检统一执行，不是让 P2 在生成器里自建一道 reviewer 过滤——生成器只管生产、不自评审。**\n"
    "5) 模型路由 model_routing：只填【路由名】（generator / reviewer / nli），不谈具体厂商——"
    "换模型由 models.yaml 统一管理。若任务是多模态（如 GUI 截图），generator/reviewer 应是 VLM 路由。\n\n"
    "自检：用 validate_json_schema 校验你写的 target_schema.json_schema；用 dry_run_prompt_compile "
    "校验 user_template 的占位符与 input_variables 一致。\n"
    "【高效收敛】探查类工具调用控制在约 10 次以内；信息足够即停止探索。\n"
    "完成后用中文【详尽总结你的设计方案】，逐条覆盖：目标数据格式（字段/JSON Schema）、生成流程每一步、"
    "生成器 system_prompt/user_template（占位符）/few-shot/多样性、模型路由名、质检规则（标明 A/B）、"
    "对抗性检查点、设计论述、关键 assumptions 及依据。无需自己输出 JSON，写清楚文字结论即可。"
)


def build_design_agent(target_project_root: str | Path, runs_root: str | Path | None = None,
                       model=None, extra_read_roots: list[str] | None = None):
    """构造 DesignAgent（编译后的 LangGraph agent）。

    Args:
        target_project_root: 被增强的目标项目根（探查工具作用于此）。
        runs_root: 本 run 的目录 runs/<run_id>（read_prior_design 作用于此；可空）。
        model: 可选，默认按 configs/models.yaml 的 agents.design 路由构造。
        extra_read_roots: 目标项目树之外、允许只读的数据根白名单。
    """
    from langchain.agents import create_agent

    root = Path(target_project_root).resolve()
    if model is None:
        model = get_model_for_agent(AGENT_NAME)
    tools = make_tools(root, extra_read_roots) + make_design_tools(runs_root)
    # 不挂 response_format：纯探索 + 文字总结，结构化由 coerce 统一完成（对 DeepSeek 更稳）。
    return create_agent(model, tools=tools, system_prompt=SYSTEM_PROMPT)


def _first_record(path: Path):
    """读样例文件首条记录（兼容 jsonl / json 数组）。失败返回 None。"""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        return json.loads(line)
                    except json.JSONDecodeError:
                        break  # 可能是 json 数组，落到下面整读
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data[0]
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _jtype(v) -> str:
    return {list: "array", dict: "object", str: "string", bool: "boolean",
            int: "integer", float: "number"}.get(type(v), "string")


def derive_target_schema(sample_path):
    """从【已有合成样例文件】确定性派生 target_schema（结构契约不靠 LLM 判断，refine0628-output-schema-drift）。
    失败返回 None。"""
    from ..core.schemas import FieldSpec, TargetDataSchema
    rec = _first_record(Path(sample_path))
    if not isinstance(rec, dict) or not rec:
        return None
    fields = [FieldSpec(name=k, type=_jtype(v),
                        description=f"来自合成样例 {Path(sample_path).name} 的字段（确定性派生）")
              for k, v in rec.items()]
    schema = {"type": "object",
              "properties": {k: {"type": _jtype(v)} for k, v in rec.items()},
              "required": list(rec.keys())}
    return TargetDataSchema(fields=fields, json_schema=schema, example=rec)


def _design_brief(pu: ProjectUnderstanding, output_anchor=None) -> str:
    """注入 P0 报告 + 任务锚（goal/输出样例字段）+ 运行时能力约束（C1/H3 防漂移）。
    output_anchor（从合成样例确定性派生的 TargetDataSchema）优先；【绝不回退 raw.fields】——
    raw 是输入形状，永远不可能是正确的输出 schema（refine0628-output-schema-drift §3.1）。"""
    import json as _json

    from ..runtime import RUNTIME_CAPABILITIES

    syn = pu.synthesized_data
    raw = pu.raw_data
    if output_anchor is not None:
        out_fields = [f.name for f in output_anchor.fields]
        out_example = output_anchor.example
    else:
        out_fields = syn.fields            # 只用 synthesized；【不再 or raw.fields】
        out_example = syn.example
    return (
        "请据下面 P0《项目理解报告》完成 P1 生成器与质检方案设计，产出 DesignOutput。\n\n"
        "【硬约束·任务锚定】本设计【只为】这个目标服务，禁止另立新任务：\n"
        f"- P0.task.goal：{pu.task.goal}\n"
        "- 【输出】target_schema 必须贴合【已合成样例(最终训练格式)】的字段集："
        f"{out_fields or '未知——必须是训练格式(如 messages/images/videos)，【严禁】用 raw 输入标注字段(img_filename/bbox 等)当输出'}\n"
        f"  样例（真实一条）：{_json.dumps(out_example, ensure_ascii=False)}\n"
        "  （可增列，但样例核心字段必须保留；不要凭输入标注/目录结构另造一套字段。）\n"
        "  ⚠️【答案值格式·必对】除字段结构外，样例里【答案的具体形态/单位/约定】"
        "（如坐标是否归一化到 0–1、点/框的结构、文本格式）也必须与样例一致，且要【明确写进生成器 "
        "system_prompt / user_template】，别让生成模型自己猜——否则常见错误：产出像素坐标而非归一化、格式跑偏。\n"
        "  target_schema = 最终训练格式；生成流程可用中间表示，但 generation_plan 的【最后一步】必须是"
        "『组装成 target_schema 格式』，保证产出可直接训练。\n"
        "- 【数据质量】设计的生成要让每条产出对【输入】真正接地、有信息量、能被质检客观判定；"
        "避免无信息/占位式/自我重复的产出。\n"
        "- 【输入】runtime.input_source 必须指向 P0 的【原始输入数据】（raw_data，是待加工素材，不是已合成样例文件）："
        f"path={raw.path or '未知'}，字段={raw.fields or '未知'}。\n"
        "  ⚠️ input_source 只能是【裸文件路径】（绝对路径，或相对原始数据根的路径），"
        "【不要】带条数/字段/任何说明文字或括号注释——它会被直接当文件路径打开。\n"
        "  生成器做『读原始数据 → 加工 → 产出 target_schema 形状』的转换；输入字段【可不同于】输出字段，别把两者混为一谈。\n\n"
        "【运行时能力约束】生成器/评审将运行在如下环境，设计的每一步都不得超出它：\n"
        f"{RUNTIME_CAPABILITIES}\n\n"
        + _solver_menu_block()
        + "=== P0 项目理解报告 ===\n" + pu.to_markdown()
    )


def _solver_menu_block() -> str:
    """注入【实时环境探测 + 本地小模型菜单】（refine0702 L0/L2/L3）：让 P1 按硬件+菜单选型
    （接地事实类子问题优先专用工具/传统算法，开放式语言用 LLM/VLM，塞不下就降级）。探测失败则跳过。"""
    try:
        from ..solvers import render_env_summary, render_menu
        return (render_env_summary() + "\n\n" + render_menu() + "\n"
                "【选型指引·据此设计 generation_plan】先看本任务【答案本身】是不是一个可被工具客观获取的"
                "【接地事实】（如目标的点/框坐标、文字内容、类别）：若是、且上面菜单有能胜任的工具，"
                "generation_plan 就【必须用该工具取事实】、让 VLM 只负责组织语言——"
                "【别让 VLM 直接猜坐标/位置】（它说不准精确位置，是之前接地率上不去的主因）。"
                "开放式语言/推理才用 LLM/VLM。选本地模型前对照上面 env 空闲显存判是否塞得下，塞不下则降级 CPU/大模型/传统算法。\n\n")
    except Exception:  # noqa: BLE001
        return ""


def run_design(understanding: ProjectUnderstanding, target_project_root: str | Path, *,
               version: int = 1, runs_root: str | Path | None = None,
               output_dir: str | Path | None = None, model=None,
               extra_read_roots: list[str] | None = None,
               refine_rounds: int = 1, target_schema_anchor=None,
               direction_patch: str = "") -> DesignOutput:
    """跑一次 P1：基于 P0 理解产出 DesignOutput，并按需写出三份产物到 output_dir。

    refine_rounds：自检闸发现【硬问题】（必填字段空）时有界再投几轮（默认 1）。
    target_schema_anchor：从合成样例【确定性派生】的 TargetDataSchema；给定则【强制覆盖】design.target_schema
    （结构契约不靠 LLM，refine0628-output-schema-drift），并作为输出锚注入 brief。
    """
    from ..gating.quality_gate import assess_cross_stage, assess_design

    root = Path(target_project_root).resolve()
    if model is None:
        model = get_model_for_agent(AGENT_NAME)
    agent = build_design_agent(root, runs_root=runs_root, model=model,
                               extra_read_roots=extra_read_roots)

    def _anchor(d):  # 确定性覆盖输出契约
        if target_schema_anchor is not None:
            d.target_schema = target_schema_anchor
        return d

    brief = _design_brief(understanding, target_schema_anchor)
    if direction_patch.strip():  # 人工审核打回·重设计方向（refine0702 §1.4），最高优先注入
        brief = (f"【人工审核打回·重设计方向（最高优先，务必据此调整设计）】\n{direction_patch.strip()}\n\n"
                 + brief)
    messages = [{"role": "user", "content": brief}]
    design = _anchor(invoke_structured_agent(agent, model, messages, DesignOutput))

    _anchor_fields = [f.name for f in target_schema_anchor.fields] if target_schema_anchor else None

    def _combined_gate(d):  # 必填项 + 跨阶段一致性（C3）一起判
        g = assess_design(d)
        c = assess_cross_stage(understanding, d, output_fields=_anchor_fields)
        g.issues += c.issues
        g.ok = g.ok and c.ok
        return g

    for _ in range(max(0, refine_rounds)):
        gate = _combined_gate(design)
        if gate.ok:
            break
        messages = messages + [{"role": "user", "content":
            "上一轮设计有以下问题，请修正后重新总结（务必让 target_schema 贴合 P0 已合成样例的字段，"
            "且本设计就是为 P0 的 task.goal 服务，不要另立新任务）：\n"
            + "\n".join("- " + i for i in gate.issues)}]
        design = _anchor(invoke_structured_agent(agent, model, messages, DesignOutput))

    if output_dir is not None:
        d = Path(output_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "generator_design_spec.md").write_text(design.to_spec_markdown(), encoding="utf-8")
        (d / f"review_instruction_v{version}.md").write_text(
            design.to_review_markdown(), encoding="utf-8")
        (d / "design_output.json").write_text(
            design.model_dump_json(indent=2), encoding="utf-8")
    return design
