"""DesignAgent (P1) 的确定性测试 —— 不联网、不调用 LLM。

    python tests/test_design.py        # 直接跑（无需 pytest）
    pytest tests/test_design.py         # 若已安装 pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cargorush.agents.design_agent import make_design_tools  # noqa: E402
from cargorush.core.schemas import (  # noqa: E402
    Assumption,
    DesignOutput,
    DiversityControl,
    FewShotExample,
    FieldSpec,
    GeneratorPrompt,
    GeneratorRuntime,
    GenStep,
    ModelRouting,
    ReviewRule,
    TargetDataSchema,
)


def _sample_design() -> DesignOutput:
    return DesignOutput(
        target_schema=TargetDataSchema(
            fields=[FieldSpec(name="instruction", type="string", description="自然语言指令"),
                    FieldSpec(name="bbox", type="list", description="千分刻度框")],
            json_schema={"type": "object", "properties": {"instruction": {"type": "string"}}}),
        generation_plan=[
            GenStep(name="种子生成", inputs=["data/raw/seed.jsonl"], uses="generator",
                    outputs=["generated/seed.jsonl"], params={"batch": 32},
                    description="先生成多样种子指令"),
            GenStep(name="演化", inputs=["generated/seed.jsonl"], uses="generator",
                    outputs=["generated/evolved.jsonl"], description="对种子做难度演化")],
        runtime=GeneratorRuntime(input_source="data/raw/*.jsonl", output_path="generated/out.jsonl",
                                 scale_target="5万条", sampling={"seed": 42}),
        generator_prompt=GeneratorPrompt(
            system_prompt="你是GUI指令生成器", user_template="针对元素 {element} 生成指令",
            input_variables=["element"],
            few_shot=[FewShotExample(input={"element": "登录按钮"}, output={"instruction": "点击登录"})],
            diversity=DiversityControl(temperature=0.9, negative_prompts=["不要复读"])),
        review_rules=[
            ReviewRule(id="R1", applies_to="B", type="schema", check="字段齐全且类型匹配",
                       impl="jsonschema", desc="schema校验"),
            ReviewRule(id="R2", applies_to="A", type="semantic", check="指令与框语义一致",
                       impl="reviewer", desc="逐条语义评审")],
        adversarial_checkpoints=["检查是否复读种子", "检查bbox是否凭空捏造"],
        rationale="先种子后演化以兼顾多样性与难度",
        model_routing=ModelRouting(generator="vlm_gen", reviewer="vlm_rev", nli="nli"),
        assumptions=[Assumption(topic="目标规模", decision="5万条", rationale="基线规模",
                                confidence="low")],
        blocking_questions=[],
    )


def test_spec_markdown_renders():
    md = _sample_design().to_spec_markdown()
    assert "# Generator Design Spec" in md
    assert "`instruction` (string" in md
    assert "2.1) 种子生成" in md and "2.2) 演化" in md
    assert "{element}" in md
    assert "temperature=0.9" in md
    assert "生成器：vlm_gen" in md
    assert "假设与决策" in md and "目标规模" in md
    # E：每步 IO 契约 + runtime 渲染
    assert "实现(模型路由/工具)：generator" in md
    assert "generated/seed.jsonl" in md
    assert "## 3. 生成器运行时契约" in md and "规模目标：5万条" in md


def test_review_markdown_splits_A_B():
    md = _sample_design().to_review_markdown()
    # A 与 B 规则分流到各自小节
    assert "## A. 多智能体逐条接地评审" in md and "[R2]" in md
    assert "## B. 确定性批级评估" in md and "[R1]" in md
    # E：规则 impl 渲染
    assert "实现：jsonschema" in md and "实现：reviewer" in md
    # 对抗性检查点
    assert "检查是否复读种子" in md


def test_validate_json_schema_tool():
    tools = {t.name: t for t in make_design_tools()}
    ok = tools["validate_json_schema"].invoke({"schema_content": '{"type": "object"}'})
    assert ok.startswith("OK")
    bad = tools["validate_json_schema"].invoke({"schema_content": '{"type": 123}'})
    assert "非法" in bad
    broken = tools["validate_json_schema"].invoke({"schema_content": "{not json"})
    assert "解析失败" in broken


def test_dry_run_prompt_compile_tool():
    tools = {t.name: t for t in make_design_tools()}
    out = tools["dry_run_prompt_compile"].invoke(
        {"template": "针对 {element} 生成 {style}", "variables": ["element"]})
    # style 模板用到但未声明 -> 报 missing
    assert "style" in out
    assert "未声明" in out


def test_read_prior_design_gated(tmp_path=None):
    import tempfile
    d = Path(tempfile.mkdtemp())
    tools = {t.name: t for t in make_design_tools(runs_root=d)}
    assert "read_prior_design" in tools
    # 首轮无历史
    assert "不存在" in tools["read_prior_design"].invoke({"version": 0})
    # 无 runs_root 时不挂这个工具
    assert "read_prior_design" not in {t.name for t in make_design_tools()}


def test_p0_p1_graph_compiles():
    from cargorush.graph.build_graph import build_p0_p1_graph
    nodes = set(build_p0_p1_graph().get_graph().nodes)
    assert "p0_context_learning" in nodes and "p1_design" in nodes


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
