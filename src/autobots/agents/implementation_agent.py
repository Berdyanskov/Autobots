"""ImplementationAgent (P2) — 实现阶段（执行反馈型编码 agent，refine0628-p2-capability 方案 A）。

输入：P1 的 DesignOutput。产出：可执行生成器代码写到 runs/<run_id>/iter_<i>/generated/。

为何是【执行反馈】而非一次性盲发：实测「一次性 coerce(spec)→code_files」连简单 spec 都发错
（没读 spec、套熟悉模板、输入格式臆测）。本版改为 tool-using agent，在 spec 钉锚下
「读真实输入 → 写多文件 → run_smoke 真跑 → 读报错 → 改」，直到 smoke 通过 gate。
对 implementation 而言 spec 就是锚、执行反馈正是纠偏手段（与 design 怕漂移的取舍相反）。

工具探索限定在【目标项目 + 声明的数据根】（只读）与【自己写的 generated/】；smoke 在现有
Lang 环境跑（生成代码暂仍 stdlib + autobots.runtime，bbox 用文字坐标）。conda 沙箱放开装库是后续 B。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..core.agent_io import invoke_structured_agent
from ..core.llm_config import get_model_for_agent
from ..core.schemas import DesignOutput, ImplementationOutput
from ..runtime import RUNTIME_CAPABILITIES
from ..harness import HARNESS_API
from ..recipes import RECIPES_API
from .context_learning_agent import _harden_tools, make_tools

AGENT_NAME = "implementation"
_REPO_ROOT = Path(__file__).resolve().parents[3]  # src/autobots/agents/... -> 仓库根


# ---------------------------------------------------------------------------
# 输入定位 + 试跑（既被 run_smoke 工具用，也被 P2 节点 gate 用）
# ---------------------------------------------------------------------------

def _resolve_input(input_source: str, read_roots: list[str] | None, target_root: str | Path):
    """把 runtime.input_source 解析成真实存在的路径（文件或目录均可）。找不到返回 None。"""
    if not input_source:
        return None
    cands = [Path(input_source)]
    for base in [target_root, *(read_roots or []), _REPO_ROOT]:
        cands.append(Path(base) / input_source)
    for c in cands:
        try:
            if c.exists():
                return c
        except OSError:
            continue
    return None


def _entry_rel(entrypoint: str) -> str:
    return entrypoint[len("generated/"):] if entrypoint.startswith("generated/") else entrypoint


def _detect_entrypoint(generated_dir: str | Path, declared: str) -> str:
    """探测真实入口（相对 generated/）：优先 declared（若存在）→ run.sh → generator.py → 第一个 .sh/.py。"""
    gdir = Path(generated_dir)
    files = _list_disk_files(gdir)
    norm = _entry_rel(declared or "")
    if norm and norm in files:
        return norm
    for cand in ("run.sh", "generator.py"):
        if cand in files:
            return cand
    for f in files:
        if f.endswith((".sh", ".py")):
            return f
    return norm or "generator.py"


def _run_generator(generated_dir, entry_rel, inp, limit, timeout=240, python_exe=None):
    """在子进程跑生成器入口（.sh 用 bash、.py 用 python_exe；PYTHONPATH=src，cwd=仓库根）。
    python_exe 缺省用本解释器；有沙箱时传沙箱 conda 环境的 python。返回 (rc, out_tail, out_path)。"""
    py = python_exe or sys.executable
    out = Path(tempfile.mkdtemp()) / "smoke_out.jsonl"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    # 让 .sh 里的 `python` 解析到选定解释器（沙箱 env 或本 env，均含 autobots 依赖）
    env["PATH"] = str(Path(py).parent) + os.pathsep + env.get("PATH", "")
    # 注入沙箱配置的 env（HF_HOME 等——本地小模型缓存走持久大盘、跨 run 共享，refine0702 §4）
    try:
        from ..runtime.sandbox import load_cfg as _load_sb
        for _k, _v in (_load_sb().get("env") or {}).items():
            env[str(_k)] = str(_v)
    except Exception:  # noqa: BLE001
        pass
    entry_path = str(Path(generated_dir) / entry_rel)
    runner = ["bash", entry_path] if entry_rel.endswith(".sh") else [py, entry_path]
    cmd = runner + ["--input", str(inp), "--output", str(out), "--limit", str(limit)]
    try:
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"试跑超时(>{timeout}s)", out
    tail = ((proc.stderr or "") + (proc.stdout or ""))[-600:]
    return proc.returncode, tail, out


_MEDIA_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".mp4", ".mov", ".avi")


def _iter_media_paths(obj):
    """递归找出记录里像媒体文件路径的字符串值。"""
    if isinstance(obj, str):
        if obj.lower().endswith(_MEDIA_EXT):
            yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_media_paths(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_media_paths(v)


def _check_media_paths(records, sample: int = 5) -> list[str]:
    """检查前若干条记录里的图片/视频路径：必须绝对且存在。相对/缺失 → issue。"""
    rel, missing = [], []
    for r in records[:sample]:
        for p in _iter_media_paths(r):
            if not Path(p).is_absolute():
                rel.append(p)
            elif not Path(p).exists():
                missing.append(p)
    out = []
    if rel:
        out.append(f"输出含【相对】图片/文件路径（必须绝对路径）：{rel[:3]}")
    if missing:
        out.append(f"输出图片/文件路径【不存在】：{missing[:3]}")
    return out


def _check_input_provenance(records, inp, read_roots, target_root, sample: int = 5) -> list[str]:
    """输出图片必须来自【声明的输入域】= input_source 所在目录 + --data-roots（refine0703 B1）。
    指向域外（尤其项目内 benchmark 目录）→ issue：防生成器无视 input_source pin、去抓未声明的数据。
    通用原则（非任务配方）：只从声明的输入取数据，别乱翻项目内其它文件/目录。"""
    roots = []
    try:
        ip = Path(inp).resolve()
        roots.append(ip if ip.is_dir() else ip.parent)
    except Exception:  # noqa: BLE001
        pass
    for r in (read_roots or []):
        try:
            roots.append(Path(r).resolve())
        except Exception:  # noqa: BLE001
            pass
    if not roots:
        return []   # 无可判定的域 → 不误报

    def _under(p) -> bool:
        try:
            pr = Path(p).resolve()
        except Exception:  # noqa: BLE001
            return True  # 解析不了就不误报
        return any(pr == root or str(pr).startswith(str(root) + os.sep) for root in roots)

    bad = []
    for rec in records[:sample]:
        for p in _iter_media_paths(rec):
            if Path(p).is_absolute() and Path(p).exists() and not _under(p) and p not in bad:
                bad.append(p)
    if bad:
        return [f"输出图片不在【声明的输入域】(input_source/--data-root)内：{bad[:3]}——"
                "生成器疑似读取了【未声明的数据】（如项目内 benchmark 目录）；只允许从 input_source(+data-roots) 取数据"]
    return []


def smoke_run_generator(design: DesignOutput, generated_dir: str | Path, entrypoint: str, *,
                        read_roots: list[str] | None = None, target_root: str | Path = ".",
                        limit: int = 2, timeout: int = 240):
    """试跑校验（P2 最强 gate）：真跑生成器 + 按 target_schema 校验输出。返回 GateResult。"""
    from ..gating.quality_gate import GateResult

    entry_rel = _detect_entrypoint(generated_dir, entrypoint)
    if not (Path(generated_dir) / entry_rel).exists():
        return GateResult(ok=False, issues=["未找到可执行入口（generated/ 下无 .py/.sh）"])

    # 静态防 stub：合成任务的生成器必须【真调某个求解器】（LLM/VLM 或本地 solver 适配器），
    # 否则就是产出 schema 合法但空洞记录、骗过 gate 的 stub。（refine0702：solver 也算真调，不再强制 llm_*）
    gdir = Path(generated_dir)
    code = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                     for p in gdir.rglob("*")
                     if p.is_file() and p.suffix in (".py", ".sh") and "__pycache__" not in p.parts)
    routes_a_model = bool((design.model_routing.generator or "").strip()
                          or (design.model_routing.reviewer or "").strip())
    if routes_a_model and not any(s in code for s in
                                  ("autobots.runtime", "llm_vlm", "llm_text", "autobots.solvers")):
        return GateResult(ok=False, issues=[
            "生成器全程未调用任何求解器（无 llm_vlm/llm_text 也无 autobots.solvers 引用）——疑似 stub；"
            "合成任务必须经模型/求解器生成内容：语言用 llm_vlm/llm_text，接地事实（坐标/文字）用 solver 适配器"])

    src = (design.runtime.input_source or "").strip()
    if not src:
        return GateResult(ok=True, warnings=["试跑跳过：runtime.input_source 未指定"])
    inp = _resolve_input(src, read_roots, target_root)
    if inp is None:
        return GateResult(ok=False, issues=[
            f"runtime.input_source 指定为 {src!r} 但定位不到（input 契约断裂；须是真实存在的裸路径）"])

    # 沙箱：生成器若声明了 generated/requirements.txt（allow-list 内），在 conda 沙箱备好再用其 python 跑
    python_exe = None
    extra_warn: list[str] = []
    from ..runtime.sandbox import ensure_env, read_requirements
    reqs = read_requirements(generated_dir)
    # 自动补 solver 依赖：洞 import 了 autobots.solvers / torch / transformers 却漏声明 → 补上，
    # 免得 agent 忘写 requirements 导致 import torch 失败、条条跳（refspatial7 的坑）。
    try:
        code = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                         for p in Path(generated_dir).rglob("*.py") if "__pycache__" not in p.parts)
        if any(s in code for s in ("autobots.solvers", "import torch", "from transformers", "import transformers")):
            have = {r.split("==")[0].split(">")[0].strip().lower() for r in reqs}
            reqs = list(reqs) + [d for d in ("torch", "transformers") if d not in have]
    except Exception:  # noqa: BLE001
        pass
    if reqs:
        try:
            info = ensure_env(reqs, log_dir=Path(generated_dir).parent)
            python_exe = info["python"]
            if info.get("rejected"):
                extra_warn.append(f"requirements 被 allow-list 拒绝: {info['rejected']}")
        except Exception as e:  # noqa: BLE001
            return GateResult(ok=False, issues=[f"沙箱环境准备失败: {str(e)[:200]}"])

    rc, tail, out = _run_generator(generated_dir, entry_rel, inp, limit, timeout, python_exe=python_exe)
    if rc is None:
        return GateResult(ok=False, issues=[tail])
    if rc != 0:
        return GateResult(ok=False, issues=[f"试跑失败(rc={rc}): …{tail}"])
    if not out.exists():
        return GateResult(ok=False, issues=["试跑未产出输出文件"])

    issues: list[str] = []
    warnings: list[str] = []
    records = []
    for ln in out.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            try:
                records.append(json.loads(ln))
            except json.JSONDecodeError:
                issues.append("输出含非法 JSON 行")
                break
    if not records:
        # 透出生成器 stderr/stdout 尾部（含 SkipLog 的"跳了多少/为什么"），让修复 agent 能自诊断
        # "0 条"的根因，而非只看到一个秃信号（refine0630 §6.3/§9）
        issues.append("试跑产出 0 条（代码跑通但没生成数据）。生成器输出尾部（看跳过原因/报错）：…"
                      + (tail or "(无输出)"))
    schema = design.target_schema.json_schema or {}
    if records and schema:
        try:
            import jsonschema
            for r in records[:limit]:
                jsonschema.validate(r, schema)
        except jsonschema.exceptions.ValidationError as e:
            issues.append(f"输出不符合 target_schema: {str(e.message)[:160]}")
        except Exception:  # noqa: BLE001
            warnings.append("target_schema.json_schema 非法，跳过输出校验")
    if records:  # 图片/文件路径必须是【绝对路径】且真实存在（防相对路径 / 回退复制样例）
        issues += _check_media_paths(records)
        issues += _check_input_provenance(records, inp, read_roots, target_root)
    if not issues:
        warnings.append(f"试跑产出 {len(records)} 条并通过 schema 校验"
                        + (f"（沙箱 env 已装 {reqs}）" if reqs else ""))
    return GateResult(ok=not issues, issues=issues, warnings=extra_warn + warnings)


# ---------------------------------------------------------------------------
# 写盘助手
# ---------------------------------------------------------------------------

def write_code_files(code_files, generated_dir: str | Path) -> list[str]:
    """把 code_files 写到 generated/（路径限制在 generated/ 内）。返回已写相对路径。"""
    gdir = Path(generated_dir).resolve()
    written: list[str] = []
    for cf in code_files:
        rel = cf.path[len("generated/"):] if cf.path.startswith("generated/") else cf.path
        p = (gdir / rel).resolve()
        if p != gdir and gdir not in p.parents:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(cf.content, encoding="utf-8")
        written.append(Path(rel).as_posix())
    return written


def _list_disk_files(generated_dir: Path) -> list[str]:
    return sorted(str(x.relative_to(generated_dir).as_posix())
                  for x in generated_dir.rglob("*")
                  if x.is_file() and "__pycache__" not in x.parts)


def _pick_entrypoint(declared: str, files: list[str]) -> str:
    norm = declared[len("generated/"):] if declared.startswith("generated/") else declared
    if norm in files:
        return f"generated/{norm}"
    if "generator.py" in files:
        return "generated/generator.py"
    pys = [f for f in files if f.endswith(".py")]
    return f"generated/{pys[0]}" if pys else (declared or "generated/generator.py")


# ---------------------------------------------------------------------------
# Agent 工具
# ---------------------------------------------------------------------------

# 框架固定的骨架入口（agent 禁改）：import 骨架 + agent 的洞 generate_records，run_generator 驱动。
_GENERATOR_SKELETON = (
    "# 框架固定骨架入口（勿改）。业务逻辑在 generate_records.py。\n"
    "from pathlib import Path\n"
    "from autobots.harness import run_generator\n"
    "import generate_records as _g\n\n"
    "if __name__ == '__main__':\n"
    "    run_generator(_g.generate_records, read_items=getattr(_g, 'read_items', None),\n"
    "                  base_dir=Path(__file__).parent)\n"
)


def write_harness_scaffold(generated_dir: str | Path, design: DesignOutput) -> None:
    """写死骨架入口 generator.py + target_schema.json（框架管、agent 不碰）。agent 只填 generate_records.py。"""
    import json as _json
    gdir = Path(generated_dir)
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "generator.py").write_text(_GENERATOR_SKELETON, encoding="utf-8")
    schema = design.target_schema.json_schema or None
    if schema:
        (gdir / "target_schema.json").write_text(
            _json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")


def make_impl_tools(generated_dir: str | Path, design: DesignOutput,
                    read_roots: list[str] | None, target_root: str | Path):
    """生成器代码读写 + 试跑反馈工具，全部限定在 generated/ 内（试跑跑在 Lang 环境）。"""
    from langchain_core.tools import tool

    gdir = Path(generated_dir).resolve()

    def _safe(rel: str) -> Path:
        rel = rel[len("generated/"):] if rel.startswith("generated/") else rel
        p = (gdir / rel).resolve()
        if p != gdir and gdir not in p.parents:
            raise ValueError(f"路径越界（仅允许 generated/ 内）：{rel}")
        return p

    @tool
    def write_code_file(rel_path: str, content: str) -> str:
        """把【完整】文件内容写入 generated/<rel_path>。★你只写 generate_records.py（洞）；
        generator.py 是框架管的固定骨架入口，禁改（写它会被拒）。"""
        base = (rel_path[len("generated/"):] if rel_path.startswith("generated/") else rel_path).strip("/")
        if base.lower() == "generator.py":
            return ("拒绝：generator.py 是框架固定的骨架入口（已写好、禁改）。你【只写 generate_records.py】，"
                    "实现 generate_records(item)->list[dict]（+可选 read_items）。骨架负责 main/循环/--limit/写出/schema校验。")
        p = _safe(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"已写入 {rel_path}（{len(content)} 字符）"

    @tool
    def read_generated_file(rel_path: str) -> str:
        """读回 generated/<rel_path> 内容（最多 8000 字符）。"""
        p = _safe(rel_path)
        return p.read_text(encoding="utf-8", errors="ignore")[:8000] if p.exists() else f"不存在: {rel_path}"

    @tool
    def list_generated() -> str:
        """列出 generated/ 下已写的文件。"""
        return "\n".join(_list_disk_files(gdir)) or "(空)"

    @tool
    def run_smoke(limit: int = 2) -> str:
        """【真跑】当前 generated/generator.py（--limit N）并按 target_schema 校验输出，返回结果。
        会真实调用 VLM（费用）；写完代码必须用它验证，失败据返回的报错修代码再试。"""
        res = smoke_run_generator(design, gdir, design.runtime.entrypoint or "generated/generator.py",
                                  read_roots=read_roots, target_root=target_root, limit=limit)
        return res.summary()

    impl = _harden_tools([write_code_file, read_generated_file, list_generated, run_smoke])
    # 复用 P0 的只读探查工具（repo_tree/file_reader/dataset_sampler 等），作用于目标项目 + 数据根，
    # 让 agent 先【看清真实输入】再写代码（直击"输入格式臆测"根因）。
    return make_tools(Path(target_root).resolve(), read_roots) + impl


IMPL_SYSTEM = (
    "你是资深 Python 工程师，负责 P2 实现。**生成器 = 框架固定骨架 + 你填的一个洞**："
    "你【只写 generated/generate_records.py】一个文件——实现 `generate_records(item)->list[dict]`"
    "（把一个输入单元变成 0+ 条符合 target_schema 的记录），输入非 jsonl 时另写可选 `read_items`。"
    "**generator.py 是框架已写死的骨架入口，禁改**；main/循环/--limit/逐条容错/按 schema 校验写出/汇总都由骨架管，你别写这些样板。"
    "整条流水线全自动、无人答疑。\n\n"
    "【铁律·忠实 spec】严格按 spec 的 target_schema 字段输出、按 generation_plan 各步实现，"
    "调模型用 spec『模型路由』里的路由名。**不要套用你熟悉的模板、不要臆造字段/任务**。\n"
    "【铁律·真调模型】生成器必须用 llm_vlm/llm_text 真正调模型来【合成】内容，"
    "**严禁产出空洞/占位/直接回显输入的 stub 记录**骗过 schema——那等于没干活。\n"
    "【铁律·产出质量（通用原则，非任务配方）】这三条对任何合成任务都成立、必须遵守：\n"
    "  ① 简洁：给模型的 prompt 要让它【只输出成品内容】——客观、简洁、**不复述任务、不输出编号推理/思考过程**"
    "（啰嗦复读会拉高重复度、压低多样性、质检不过）。\n"
    "  ② 真接地：每条记录的答案必须【真正回答/描述它对应的那个输入】、有信息量、能被质检客观判定；"
    "**严禁无信息的占位答案**（如裸 'Yes'/'No'、回显问题）。\n"
    "  ③ 失败要诊断：逐样本处理用 try/except，跳过时【记录原因】（用 `autobots.toolkit.SkipLog`）、末尾 print 到 stderr；"
    "**严禁静默产 0 条**让人猜。\n"
    "【铁律·只从声明的输入取数据】数据【只能】来自 spec 的 runtime.input_source（+ 允许的 data-roots）；"
    "**严禁读取项目目录内其它文件/子目录当数据源**（那常是参考/评测资料，不是你的输入）。"
    "**严禁硬编码任何路径**、**严禁把输出样例/示例文件当输入回退复制**冒充合成；"
    "input_source 无可用数据时要【报错退出 / 写 blocking_questions】，绝不静默把样例洗一遍、也绝不去别处翻数据。\n"
    "【铁律·只管生产、不自评审（分层职责，通用原则）】生成器的职责是【产出数据】，接地质检由下游 P3 统一做。"
    "spec 里的 review_rules / adversarial_checkpoints 是【P3 评判用的规格，不是让你在生成器里自建一道 reviewer 过滤】——"
    "**严禁在生成器内部再调 reviewer/打分把大批样本筛掉**（那会双重评审、翻倍 VLM 成本，还把产出批量吞没到远小于 --limit，"
    "让质检拿不到足量样本）。每条只做【能否成型】的确定性自检（字段齐全 / 路径真实存在 / schema 合法），"
    "不合格就丢弃并【继续读下一条补足到 N】，不做主观质量打分过滤。\n"
    "【铁律·绝对路径】输出记录里的文件路径**必须绝对且真实存在**；若生成派生文件，写到 `Path(--output).parent` 下、用绝对路径。\n\n"
    "【执行反馈工作流（必须照做）——这是你纠错的【主要手段】，报错/质检说什么就针对性改什么】\n"
    "  1) 先用 repo_tree / file_reader / dataset_sampler 看清【真实输入】：input_source 指向什么、真实结构/字段是什么，别臆测。"
    "（探查只用只读工具；不要把探索脚本写进 generated/——generated/ 只放最终生成器代码。）\n"
    "  2) 用 write_code_file 写 **generate_records.py**（就这一个洞文件；generator.py 是框架骨架、禁改，写它会被拒）。\n"
    "  3) 用 run_smoke 真跑验证；**失败 / 产 0 条 / schema 不符 / 任何报错都要读懂并针对性改代码再跑**，直到 run_smoke PASS。\n"
    "  4) 改不动时把卡点写进 blocking_questions，别假装完成。\n\n"
    "【运行环境能力（严格遵守）】\n"
    f"{RUNTIME_CAPABILITIES}\n\n"
    f"{HARNESS_API}\n"
    f"{RECIPES_API}\n"
    "【你只写 generate_records.py】generate_records(item)->list[dict]：一个输入单元 → 0+ 条【符合 target_schema】的记录；"
    "输入非 jsonl/json 数组时另写可选 read_items(input_source) 懒 yield 单元。骨架已管 main/--limit(产出目标)/"
    "逐条 try-except 跳过并计数/按 target_schema 校验后写出/汇总——**这些样板一律别写**。"
    "组装 target_schema 记录、把自由文本坐标规整成 [(x,y)] 等，**优先调 autobots.recipes 的算子**（见上），别自己写易错正则/拼装。\n"
    "完成后用中文总结写了哪些文件、入口、如何运行、关键 assumptions。"
)


def _impl_brief(design: DesignOutput) -> str:
    fields = [f"{f.name}:{f.type}" for f in design.target_schema.fields]
    return (
        "请据下面《生成器设计 spec》**只写 generated/generate_records.py**（洞：generate_records(item)[+可选 read_items]），"
        "并跑通 run_smoke。generator.py 骨架已就位、禁改。\n\n"
        f"【必须严格输出的 target_schema 字段】{fields or '（spec 未列，按 spec 文字）'}\n"
        f"【输入 runtime.input_source】{design.runtime.input_source!r}\n\n"
        "=== 设计 spec ===\n" + design.to_spec_markdown()
    )


def build_implementation_agent(target_project_root, generated_dir, design, model=None,
                               read_roots: list[str] | None = None):
    from langchain.agents import create_agent

    if model is None:
        model = get_model_for_agent(AGENT_NAME)
    tools = make_impl_tools(generated_dir, design, read_roots, target_project_root)
    return create_agent(model, tools=tools, system_prompt=IMPL_SYSTEM)


def run_implementation(design: DesignOutput, target_project_root: str | Path = ".", *,
                       generated_dir: str | Path, model=None,
                       extra_read_roots: list[str] | None = None,
                       output_path: str | Path | None = None,
                       recursion_limit: int = 40) -> ImplementationOutput:
    """跑一次 P2：执行反馈型 agent 只填洞 generate_records，迭代到 run_smoke 通过。"""
    gdir = Path(generated_dir)
    gdir.mkdir(parents=True, exist_ok=True)
    write_harness_scaffold(gdir, design)   # 骨架入口 + target_schema.json 就位；agent 只写 generate_records.py
    root = Path(target_project_root).resolve()
    if model is None:
        model = get_model_for_agent(AGENT_NAME)

    agent = build_implementation_agent(root, gdir, design, model=model, read_roots=extra_read_roots)
    messages = [{"role": "user", "content": _impl_brief(design)}]
    # agent 在循环里用工具写码 + run_smoke；结束后 coerce 出元数据。recursion_limit 给足（迭代需多步）。
    impl = invoke_structured_agent(agent, model, messages, ImplementationOutput,
                                   recursion_limit=recursion_limit)

    impl.files = _list_disk_files(gdir)  # 以磁盘实际文件为准
    impl.entrypoint = "generated/" + _detect_entrypoint(gdir, impl.entrypoint)  # 支持 .sh 编排
    if output_path is not None:
        Path(output_path).write_text(impl.to_markdown(), encoding="utf-8")
    return impl


# ---------------------------------------------------------------------------
# 3.3 修复：复用执行反馈型 agent，但喂"现有代码 + 质检报错 → 针对性修"的修复 brief
# ---------------------------------------------------------------------------

def _repair_brief(design: DesignOutput, failure_report: str) -> str:
    return (
        "【修复任务】generated/ 里已有一版【能跑通】的生成器（先用 list_generated / read_generated_file 看现有代码），"
        "但【接地质检】发现以下【数据质量问题】。请据报错【针对性、增量地】修改现有代码来修复：\n\n"
        f"{failure_report}\n\n"
        "【怎么修】仔细读上面每条失败的【具体理由 + 实际生成的 Q/A】，自己定位是生成逻辑/prompt/采样的哪一步导致的，"
        "再做最小改动修它。失败报告里的现象（如某条答案与输入不符、某指标超标）就是你定位根因的依据——按现象推根因，别套固定配方。\n"
        "⚠️【防回退】**别为改一个指标牺牲已跑通/已合格的部分**：保住上一版的速度（--limit N 仍要几分钟内跑完）与已达标项，"
        "只【增量】改导致质检不过的那部分；改完用 run_smoke 确认仍跑通（产出≥1条且过 schema）。完成后中文总结改了什么、为什么。\n\n"
        "=== 生成器设计 spec（保持一致，输出仍是 target_schema 训练格式）===\n"
        + design.to_spec_markdown()
    )


def run_repair(design: DesignOutput, target_project_root: str | Path, *,
               generated_dir: str | Path, failure_report: str, model=None,
               extra_read_roots: list[str] | None = None,
               output_path: str | Path | None = None,
               recursion_limit: int = 40) -> ImplementationOutput:
    """3.3：在【已有生成器代码】基础上，据质检报错执行反馈式地针对性修复（迭代到 run_smoke 仍通过）。"""
    gdir = Path(generated_dir)
    write_harness_scaffold(gdir, design)   # 重申骨架入口 + schema（防复制来的目录缺/被动过）
    root = Path(target_project_root).resolve()
    if model is None:
        model = get_model_for_agent(AGENT_NAME)

    agent = build_implementation_agent(root, gdir, design, model=model, read_roots=extra_read_roots)
    messages = [{"role": "user", "content": _repair_brief(design, failure_report)}]
    impl = invoke_structured_agent(agent, model, messages, ImplementationOutput,
                                   recursion_limit=recursion_limit)
    impl.files = _list_disk_files(gdir)
    impl.entrypoint = "generated/" + _detect_entrypoint(gdir, impl.entrypoint)
    if output_path is not None:
        Path(output_path).write_text(impl.to_markdown(), encoding="utf-8")
    return impl
