"""ContextLearningAgent (P0) 的确定性测试 —— 不联网、不调用 LLM。

可两种方式运行：
    python tests/test_context_learning.py      # 直接跑（无需 pytest）
    pytest tests/test_context_learning.py       # 若已安装 pytest
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

# 让 src/ 布局在未安装包时也可导入（plain python 运行时需要；pytest 下亦生效）
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cargorush.agents.context_learning_agent import (  # noqa: E402
    build_tree,
    code_search,
    make_tools,
)
from cargorush.core.schemas import (  # noqa: E402
    Assumption,
    ConstraintReport,
    DataSection,
    LogicUnderstanding,
    PipelineStep,
    ProjectUnderstanding,
    TaskDefinition,
)

ROOT = Path(__file__).resolve().parents[1]


def _tools():
    return {t.name: t for t in make_tools(ROOT)}


def test_tools_have_descriptions():
    tools = make_tools(ROOT)
    assert len(tools) == 6
    assert all(t.description for t in tools), "每个 @tool 都必须有 description"


def test_repo_tree_skips_ignored_dirs():
    tree = build_tree(ROOT)
    assert ".git/" not in tree
    assert "__pycache__/" not in tree
    assert tree.splitlines()[0].endswith("/")  # 根目录在第一行


def test_path_safety():
    tools = _tools()
    fr = tools["file_reader_tool"]
    # 越界
    assert "越界" in fr.invoke({"file_path": "../../../etc/passwd"})
    # 密钥文件被拒（用精确的拒绝信息判定，避免与文件正文里的“密钥”二字混淆）
    assert "拒绝读取密钥" in fr.invoke({"file_path": ".env"})
    # 模板放行：未被密钥规则拦截，且确实读到了内容
    out = fr.invoke({"file_path": ".env.example"})
    assert "拒绝读取密钥" not in out
    assert out.startswith("# .env.example")


def test_dataset_statistics_and_sampler():
    tools = _tools()
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        rel = Path(d).relative_to(ROOT)
        ds = Path(d) / "data.jsonl"
        ds.write_text(
            "\n".join(json.dumps({"q": "x" * 500, "label": lbl}) for lbl in ["a", "a", "b"]),
            encoding="utf-8",
        )
        fp = f"{rel}/data.jsonl"
        stats = json.loads(tools["dataset_statistics_tool"].invoke(
            {"file_path": fp, "label_field": "label"}))
        assert stats["scanned_lines"] == 3
        assert stats["label_distribution"] == {"a": 2, "b": 1}
        assert set(stats["fields"]) == {"q", "label"}
        # 超长字段值被截断
        sample = tools["dataset_sampler_tool"].invoke({"file_path": fp, "n": 2})
        assert "truncated" in sample


def test_code_search_python_fallback():
    # 此环境无真实 rg，应走纯 Python 回退并命中
    out = code_search(ROOT, ROOT / "src", "class ProjectUnderstanding")
    assert "context_learning_agent.py" not in out  # 模型已搬到 core/schemas.py
    assert "schemas.py" in out and "无匹配" not in out and "未安装" not in out


def test_project_understanding_markdown():
    pu = ProjectUnderstanding(
        task=TaskDefinition(goal="g", task_type="qa", examples=["e1"]),
        raw_data=DataSection(exists=True, path="data/raw", fields=["img", "label"],
                             coverage={"button": 0.7}, gaps=["slider"]),
        synthesized_data=DataSection(exists=False, notes="尚未合成"),
        generation=LogicUnderstanding(
            exists=True, kind="prompt-based",
            steps=[PipelineStep(name="渲染SoM", files=["gen/render.py"],
                                outputs=["batches/x.jsonl"], explanation="对每张图标框后调 VLM。")]),
        evaluation=LogicUnderstanding(exists=False, notes="待设计"),
        constraints=ConstraintReport(),
        assumptions=[Assumption(topic="目标规模", decision="先按 5k 条", rationale="小批验证",
                                confidence="medium")],
        blocking_questions=["缺多模态端点?"],
    )
    md = pu.to_markdown()
    assert "# Project Understanding" in md
    # 6 维编号与 2.1/2.2、3.1/3.2 拆分
    assert "### 2.1" in md and "### 3.2" in md
    # 生成逻辑按 4.x) 分步渲染（版式由 to_markdown 负责，模型不排版）
    assert "4.1) 渲染SoM" in md
    assert "涉及文件/脚本：gen/render.py" in md
    # 不存在的数据/逻辑应如实标注
    assert "尚未合成" in md
    # 三态：assumptions 与 blocking 都显著呈现
    assert "假设与决策" in md and "目标规模" in md and "[medium]" in md
    assert "阻塞问题" in md and "缺多模态端点?" in md


def test_p0_graph_compiles():
    # 仅编译，不 invoke（不联网、不花钱）
    from cargorush.graph.build_graph import build_p0_graph

    graph = build_p0_graph()
    nodes = set(graph.get_graph().nodes)
    assert "p0_context_learning" in nodes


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
