"""确定性自检闸（F）的单测 —— 不联网。

    python tests/test_gating.py
    pytest tests/test_gating.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cargorush.core.schemas import (  # noqa: E402
    Assumption,
    ConstraintReport,
    DataSection,
    DesignOutput,
    DiversityControl,
    FieldSpec,
    GeneratorPrompt,
    GenStep,
    LogicUnderstanding,
    ProjectUnderstanding,
    ReviewRule,
    TargetDataSchema,
    TaskDefinition,
)
from cargorush.gating.quality_gate import (  # noqa: E402
    assess_cross_stage,
    assess_design,
    assess_understanding,
)


def _pu(goal="合成X", gen_exists=False, gen_steps=None):
    return ProjectUnderstanding(
        task=TaskDefinition(goal=goal, task_type="qa"),
        raw_data=DataSection(exists=False),
        synthesized_data=DataSection(exists=False),
        generation=LogicUnderstanding(exists=gen_exists, steps=gen_steps or []),
        evaluation=LogicUnderstanding(exists=False),
        constraints=ConstraintReport(),
    )


def test_understanding_pass():
    g = assess_understanding(_pu())
    assert g.ok and not g.issues


def test_understanding_hard_issue_goal_empty():
    g = assess_understanding(_pu(goal=""))
    assert not g.ok
    assert any("goal" in i for i in g.issues)


def test_understanding_hard_issue_generation_no_steps():
    # generation 标记存在却没 steps → 硬问题
    g = assess_understanding(_pu(gen_exists=True, gen_steps=[]))
    assert not g.ok and any("steps" in i for i in g.issues)


def test_understanding_blocking_is_warning_not_issue():
    pu = _pu()
    pu.blocking_questions = ["缺 VLM 端点?"]
    pu.assumptions = [Assumption(topic="规模", decision="5k", rationale="基线", confidence="low")]
    g = assess_understanding(pu)
    assert g.ok  # 阻塞问题/低置信假设只是 warning，不阻断
    assert g.warnings


def _do(with_fields=True, with_rules=True):
    return DesignOutput(
        target_schema=TargetDataSchema(
            fields=[FieldSpec(name="q", type="string", description="问")] if with_fields else []),
        generation_plan=[GenStep(name="step1", description="d")],
        generator_prompt=GeneratorPrompt(system_prompt="s", user_template="t {x}",
                                         input_variables=["x"]),
        review_rules=[ReviewRule(id="R1", applies_to="B", type="schema", check="ok",
                                 desc="d")] if with_rules else [],
    )


def test_design_hard_issue_empty_fields_and_rules():
    g = assess_design(_do(with_fields=False, with_rules=False))
    assert not g.ok
    assert any("target_schema.fields" in i for i in g.issues)
    assert any("review_rules" in i for i in g.issues)


def test_design_warns_on_thin_io_and_missing_impl():
    g = assess_design(_do())  # step 无 uses/outputs、rule 无 impl、runtime 空
    assert g.ok  # 都是 warning
    assert any("IO 契约" in w for w in g.warnings)
    assert any("impl" in w for w in g.warnings)


def _pu_with_synth(fields):
    pu = _pu()
    pu.synthesized_data = DataSection(exists=True, fields=fields)
    return pu


def test_cross_stage_pass_when_fields_overlap():
    pu = _pu_with_synth(["messages", "images", "videos"])
    do = _do()
    do.target_schema = TargetDataSchema(fields=[FieldSpec(name="messages", type="list", description="对话")])
    assert assess_cross_stage(pu, do).ok


def test_cross_stage_flags_drift_no_overlap():
    # P0 样例是 messages/images/videos，design 却另立 image_path/section_id/md5_hash → 漂移
    pu = _pu_with_synth(["messages", "images", "videos"])
    do = _do()
    do.target_schema = TargetDataSchema(fields=[
        FieldSpec(name="image_path", type="string", description="x"),
        FieldSpec(name="section_id", type="string", description="x"),
        FieldSpec(name="md5_hash", type="string", description="x")])
    g = assess_cross_stage(pu, do)
    assert not g.ok and any("无交集" in i for i in g.issues)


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
