"""ImplementationAgent (P2) — 实现阶段。

输入：P1 的 DesignOutput（生成器设计 spec）。产出：把【可执行生成器代码】写到
runs/<run_id>/iter_<i>/generated/，入口 generator.py。

设计（v1，吸取教训）：**直接结构化代码生成**，而非 tool-using agent——
让模型据 spec 直接产出 code_files:[{path, content}]，由【框架写盘】（不依赖模型调写工具，
也不给数据湖探索工具，避免被海量文件带偏、把 spec 弄丢）。spec 已含 IO 契约/schema/few-shot，
单次生成足矣。生成器运行时经 cargorush.runtime 的 llm_text/llm_vlm 按路由名调模型。
"""

from __future__ import annotations

from pathlib import Path

from ..core.agent_io import coerce_structured
from ..core.llm_config import get_model_for_agent
from ..core.schemas import DesignOutput, ImplementationOutput

AGENT_NAME = "implementation"

IMPL_INSTRUCTION = (
    "你是资深 Python 工程师，负责 P2 实现：把下面的《生成器设计 spec》落地成【可运行的数据生成器代码】，"
    "产出结构化对象 ImplementationOutput，其中 code_files 给出要写入 generated/ 的文件（path + 完整 content）。\n"
    "框架会把 code_files 写到磁盘——所以请把【完整可运行代码】直接写进 content，不要省略、不要只描述。\n\n"
    "【运行时调模型的唯一方式】生成器代码必须这样调大模型（不要自己写 openai/SDK）：\n"
    "    from cargorush.runtime import llm_text, llm_vlm\n"
    "    desc = llm_vlm('generator', prompt, image_path=img)   # 多模态，传图片路径，返回 str\n"
    "    ans  = llm_text('nli', prompt)                        # 纯文本，返回 str\n"
    "路由名（generator/reviewer/nli）见 spec 的『模型路由』。\n\n"
    "【运行环境约束】只有标准库 + cargorush.runtime，**无 PIL/opencv/numpy**。\n"
    "  - 需让 VLM 关注某 bbox 时【不要画框】，把坐标写进文字 prompt（如 'the element at box [x1,y1,x2,y2]'）连整图给 llm_vlm。\n"
    "  - 只用 json/argparse/pathlib/os/random 等标准库。\n\n"
    "generator.py 必须：\n"
    "  - 按 runtime 契约读 input_source、按 generation_plan 各步实现、输出符合 target_schema 的 jsonl；\n"
    "  - argparse：--input（默认 runtime.input_source）、--output（默认 runtime.output_path）、--limit N（小规模试跑前 N 项）；\n"
    "  - 逐样本 try/except，单条失败跳过并计数，不让整批崩；末尾打印写出条数；\n"
    "  - 能被 `PYTHONPATH=src python <generated/generator.py> --limit 2`（从仓库根运行）跑通。\n"
    "  - 处理相对路径稳健：图片路径若是相对名，结合 input_source 所在目录解析。\n\n"
    "同时填 entrypoint（默认 generated/generator.py）、how_to_run、notes、关键 assumptions（该拍板就拍）。"
)


def write_code_files(code_files, generated_dir: str | Path) -> list[str]:
    """把模型产出的 code_files 写到 generated/（路径限制在 generated/ 内）。返回已写相对路径。"""
    gdir = Path(generated_dir).resolve()
    written: list[str] = []
    for cf in code_files:
        rel = cf.path
        if rel.startswith("generated/"):
            rel = rel[len("generated/"):]
        p = (gdir / rel).resolve()
        if p != gdir and gdir not in p.parents:  # 越界跳过
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(cf.content, encoding="utf-8")
        written.append(str(Path(rel).as_posix()))
    return written


def _pick_entrypoint(declared: str, written: list[str]) -> str:
    """校正入口：优先模型声明且确实写了的；否则 generator.py；否则第一个 .py。"""
    norm = declared[len("generated/"):] if declared.startswith("generated/") else declared
    if norm in written:
        return f"generated/{norm}"
    if "generator.py" in written:
        return "generated/generator.py"
    pys = [w for w in written if w.endswith(".py")]
    return f"generated/{pys[0]}" if pys else declared


def run_implementation(design: DesignOutput, target_project_root: str | Path = ".", *,
                       generated_dir: str | Path, model=None,
                       extra_read_roots: list[str] | None = None,
                       output_path: str | Path | None = None) -> ImplementationOutput:
    """跑一次 P2：据 DesignOutput 直接生成生成器代码并写到 generated_dir。"""
    gdir = Path(generated_dir)
    gdir.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = get_model_for_agent(AGENT_NAME)

    spec = design.to_spec_markdown()
    messages = [{"role": "user", "content": spec}]
    impl = coerce_structured(model, messages, ImplementationOutput, instruction=IMPL_INSTRUCTION)

    written = write_code_files(impl.code_files, gdir)  # 框架写盘，files 以磁盘为准
    impl.files = written
    impl.entrypoint = _pick_entrypoint(impl.entrypoint, written)

    if output_path is not None:
        Path(output_path).write_text(impl.to_markdown(), encoding="utf-8")
    return impl
