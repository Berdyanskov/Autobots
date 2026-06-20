"""ContextLearningAgent (P0) — v1.

理解一个既有项目，产出结构化的 `ProjectUnderstanding` 与 markdown 摘要，供后续
DesignAgent / ImplementationAgent / RepairAgent 共享。

设计要点（见 plan/context_learning_agent.md）：
- 工具返回值会被直接灌进 LLM 上下文，因此每个工具都自带「截断 / 上限 / 路径限制」。
- 文件 / 检索类工具一律限制在 project_root 之内，并拒绝读取 .env 等密钥文件。
- 先做确定性预采集（collect_context_pack，无 LLM），再让 agent 基于它推理并深挖。
- agent 终态是「填满 ProjectUnderstanding」这个带类型的契约，而非自由文本。
- 用工厂函数构造，避免 import 时副作用，便于测试与被 LangGraph 节点组装。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# 安全 / 上限 常量
# ---------------------------------------------------------------------------

# 遍历 / 检索时跳过的目录
IGNORE_DIRS = {
    ".git", ".hg", ".svn",
    ".venv", "venv", "env",
    "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".cache", ".idea", ".vscode",
    "dist", "build", ".eggs",
    # 本项目运行时产物（见根级 .gitignore）
    "data", "runs", "experiments", "models",
}

# 禁止读取的密钥类文件（避免把密钥灌进 LLM 上下文 / 发给 API 提供方）
_SECRET_EXACT = {".env", "id_rsa", "id_ed25519", ".netrc"}
_SECRET_SUFFIX = (".key", ".pem", ".p12", ".keystore")
_SECRET_SUBSTR = ("secret", "credential", "password", "token")

# 各工具输出上限（控制 token / 上下文占用）
MAX_TREE_ENTRIES = 400
MAX_TREE_DEPTH = 6
MAX_FILE_LINES = 300
MAX_SEARCH_MATCHES = 80
MAX_FIELD_VALUE_CHARS = 200
MAX_SAMPLE_ROWS = 50


# ---------------------------------------------------------------------------
# 结构化输出契约（P0 的产物 → P1 的输入）
# ---------------------------------------------------------------------------

from ..core.schemas import (TaskDefinition, 
                            DataSchema, 
                            CoverageReport, 
                            GeneratorUnderstanding, 
                            EvaluationUnderstanding, 
                            ConstraintReport, 
                            ProjectUnderstanding,
                            )


# ---------------------------------------------------------------------------
# 路径安全
# ---------------------------------------------------------------------------

def _is_secret(name: str) -> bool:
    low = name.lower()
    if name in _SECRET_EXACT:
        return True
    if name == ".env.example":  # 模板可读
        return False
    if low.endswith(_SECRET_SUFFIX):
        return True
    return any(s in low for s in _SECRET_SUBSTR)


def _safe_resolve(project_root: Path, rel: str) -> Path:
    """把相对路径解析到 project_root 之内；越界或指向密钥文件则抛错。"""
    root = project_root.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"路径越界（仅允许 project_root 内）：{rel}")
    if _is_secret(target.name):
        raise ValueError(f"拒绝读取密钥类文件：{target.name}")
    return target


# ---------------------------------------------------------------------------
# 确定性采集器（纯函数，无 LLM）—— 既被工具复用，也用于预采集 context pack
# ---------------------------------------------------------------------------

def build_tree(project_root: Path, max_depth: int = MAX_TREE_DEPTH,
               max_entries: int = MAX_TREE_ENTRIES) -> str:
    root = project_root.resolve()
    if not root.exists():
        return f"Path does not exist: {root}"

    lines: list[str] = [root.name + "/"]
    count = 0
    truncated = False

    def walk(dir_path: Path, prefix: str, depth: int) -> None:
        nonlocal count, truncated
        if depth > max_depth:
            return
        try:
            children = sorted(
                (c for c in dir_path.iterdir() if c.name not in IGNORE_DIRS),
                key=lambda p: (p.is_file(), p.name.lower()),
            )
        except (PermissionError, OSError):
            return
        for i, child in enumerate(children):
            if count >= max_entries:
                truncated = True
                return
            last = i == len(children) - 1
            conn = "└── " if last else "├── "
            lines.append(prefix + conn + child.name + ("/" if child.is_dir() else ""))
            count += 1
            if child.is_dir():
                walk(child, prefix + ("    " if last else "│   "), depth + 1)

    walk(root, "", 1)
    if truncated:
        lines.append(f"... （已在 {max_entries} 条处截断；可对子目录单独调用本工具）")
    return "\n".join(lines)


def analyze_dependencies(project_root: Path) -> str:
    root = project_root.resolve()
    out: list[str] = []
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        try:
            import tomllib
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            deps = (data.get("project", {}) or {}).get("dependencies", []) or []
            out.append("pyproject.toml dependencies:\n" + "\n".join(f"  - {d}" for d in deps) if deps
                       else "pyproject.toml: 未声明 dependencies")
        except Exception as e:  # noqa: BLE001
            out.append(f"pyproject.toml 解析失败: {e}")
    req = root / "requirements.txt"
    if req.exists():
        out.append("requirements.txt:\n" + req.read_text(encoding="utf-8", errors="ignore")[:2000])
    return "\n\n".join(out) or "未找到 pyproject.toml / requirements.txt"


def _py_code_search(root: Path, target: Path, pattern: str,
                    max_matches: int) -> list[str]:
    """纯 Python 正则检索（ripgrep 不可用时的回退），跳过 IGNORE_DIRS 与二进制文件。"""
    try:
        rx = re.compile(pattern)
    except re.error as e:
        return [f"正则错误: {e}"]

    def iter_files(base: Path):
        if base.is_file():
            yield base
            return
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in IGNORE_DIRS for part in p.relative_to(base).parts):
                continue
            yield p

    hits: list[str] = []
    for path in iter_files(target):
        try:
            if path.stat().st_size > 2_000_000:  # 跳过 >2MB 的大文件
                continue
            with path.open(encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f, 1):
                    if "\x00" in line:  # 二进制
                        break
                    if rx.search(line):
                        rel = path.relative_to(root)
                        hits.append(f"{rel}:{i}:{line.rstrip()[:200]}")
                        if len(hits) >= max_matches:
                            return hits
        except OSError:
            continue
    return hits


def code_search(root: Path, target: Path, pattern: str,
                max_matches: int = MAX_SEARCH_MATCHES) -> str:
    """在 target 内检索 pattern；优先用 ripgrep，缺失则纯 Python 回退。"""
    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "--line-number", "--no-heading", "--color", "never",
               "--max-columns", "200", "-m", "5"]
        for d in IGNORE_DIRS:
            cmd += ["--glob", f"!{d}/"]
        cmd += ["--", pattern, str(target)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode in (0, 1):
                hits = [ln.replace(str(root) + "/", "") for ln in proc.stdout.splitlines()]
            else:
                return f"检索出错: {proc.stderr.strip()}"
        except (subprocess.TimeoutExpired, OSError):
            hits = _py_code_search(root, target, pattern, max_matches)
    else:
        hits = _py_code_search(root, target, pattern, max_matches)

    if not hits:
        return f"无匹配: {pattern}"
    truncated = len(hits) > max_matches
    hits = hits[:max_matches]
    suffix = f"\n... （超过 {max_matches} 条，已截断）" if truncated else ""
    return "\n".join(hits) + suffix


def collect_context_pack(project_root: Path) -> str:
    """确定性预采集：树 + 依赖。作为 agent 的初始上下文，减少其试探性调用。"""
    root = project_root.resolve()
    return (
        f"# 项目预采集（确定性，无需再次调用对应工具）\n"
        f"project_root = {root}\n\n"
        f"## 目录结构\n```\n{build_tree(root)}\n```\n\n"
        f"## 依赖\n```\n{analyze_dependencies(root)}\n```\n"
    )


# ---------------------------------------------------------------------------
# 工具工厂（用闭包注入 project_root，实现路径限制 + 便于测试）
# ---------------------------------------------------------------------------

def make_tools(project_root: Path):
    from langchain_core.tools import tool

    root = project_root.resolve()

    @tool
    def repo_tree_tool(sub_path: str = ".") -> str:
        """返回项目（或其某子目录）的目录树。

        Args:
            sub_path: 相对 project_root 的子目录，默认 "." 为整个项目。
        已自动跳过 .git/.venv/node_modules/data 等目录，并在 400 条处截断。
        """
        try:
            target = _safe_resolve(root, sub_path)
        except ValueError as e:
            return str(e)
        if not target.exists():
            return f"路径不存在: {sub_path}"
        return build_tree(target)

    @tool
    def file_reader_tool(file_path: str, start_line: int = 1,
                         max_lines: int = MAX_FILE_LINES) -> str:
        """读取项目内某个文件的部分内容（带行号）。

        Args:
            file_path: 相对 project_root 的文件路径。
            start_line: 起始行（从 1 开始）。
            max_lines: 最多返回的行数（上限 300）。
        仅能读取 project_root 内、且非密钥类的文件。
        """
        try:
            path = _safe_resolve(root, file_path)
        except ValueError as e:
            return str(e)
        if not path.exists() or not path.is_file():
            return f"文件不存在: {file_path}"
        max_lines = max(1, min(max_lines, MAX_FILE_LINES))
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError as e:
            return f"读取失败: {e}"
        start = max(1, start_line)
        end = min(start + max_lines - 1, len(lines))
        body = "\n".join(f"{i}\t{lines[i - 1]}" for i in range(start, end + 1))
        header = f"# {file_path}  (lines {start}-{end} / {len(lines)})\n"
        return header + body

    @tool
    def code_search_tool(pattern: str, sub_path: str = ".") -> str:
        """用 ripgrep 在项目内做正则代码检索，返回 文件:行号:内容。

        Args:
            pattern: 正则或关键字，如 'generator' / 'def reward' / 'schema'.
            sub_path: 限定检索目录，默认整个项目。
        结果最多返回 80 条匹配。
        """
        try:
            target = _safe_resolve(root, sub_path)
        except ValueError as e:
            return str(e)
        if not target.exists():
            return f"路径不存在: {sub_path}"
        return code_search(root, target, pattern)

    @tool
    def dataset_sampler_tool(file_path: str, n: int = 10) -> str:
        """从 jsonl 数据集均匀抽样若干条，超长字段值会被截断。

        Args:
            file_path: 相对 project_root 的 .jsonl 文件。
            n: 抽样条数（上限 50）。
        """
        try:
            path = _safe_resolve(root, file_path)
        except ValueError as e:
            return str(e)
        if not path.exists():
            return f"文件不存在: {file_path}"
        n = max(1, min(n, MAX_SAMPLE_ROWS))
        rows: list[str] = []
        with path.open(encoding="utf-8", errors="ignore") as f:
            all_lines = [ln for ln in f if ln.strip()]
        if not all_lines:
            return "数据集为空"
        step = max(1, len(all_lines) // n)
        for ln in all_lines[::step][:n]:
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            for k, v in list(obj.items()):
                if isinstance(v, str) and len(v) > MAX_FIELD_VALUE_CHARS:
                    obj[k] = v[:MAX_FIELD_VALUE_CHARS] + "…(truncated)"
            rows.append(json.dumps(obj, ensure_ascii=False))
        return f"# 共 {len(all_lines)} 条，抽样 {len(rows)} 条\n" + "\n".join(rows)

    @tool
    def dataset_statistics_tool(file_path: str, label_field: str = "") -> str:
        """统计 jsonl 数据集的规模 / 字段 / 平均长度 / 标签分布（紧凑 JSON）。

        Args:
            file_path: 相对 project_root 的 .jsonl 文件。
            label_field: 若指定，统计该字段的取值分布。
        """
        try:
            path = _safe_resolve(root, file_path)
        except ValueError as e:
            return str(e)
        if not path.exists():
            return f"文件不存在: {file_path}"
        size = 0
        total_len = 0
        fields: set[str] = set()
        dist: dict[str, int] = {}
        with path.open(encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                size += 1
                total_len += len(ln)
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                fields.update(obj.keys())
                if label_field and label_field in obj:
                    dist[str(obj[label_field])] = dist.get(str(obj[label_field]), 0) + 1
        stats = {
            "size": size,
            "avg_line_chars": round(total_len / size, 1) if size else 0,
            "fields": sorted(fields),
        }
        if label_field:
            top = dict(sorted(dist.items(), key=lambda kv: -kv[1])[:20])
            stats["label_distribution"] = top
        return json.dumps(stats, ensure_ascii=False, indent=2)

    @tool
    def config_reader_tool(file_path: str) -> str:
        """读取配置文件（yaml / json / toml / .env.example）帮助理解约束。

        Args:
            file_path: 相对 project_root 的配置文件路径。
        """
        return file_reader_tool.invoke({"file_path": file_path, "max_lines": MAX_FILE_LINES})

    return [
        repo_tree_tool,
        file_reader_tool,
        code_search_tool,
        dataset_sampler_tool,
        dataset_statistics_tool,
        config_reader_tool,
    ]


# ---------------------------------------------------------------------------
# Agent 构造 + 运行
# ---------------------------------------------------------------------------

# 对应 configs/models.yaml 里的 agents.context_learning（统一路由由 core/llm_config 解析）
AGENT_NAME = "context_learning"


def default_model():
    """按 configs/models.yaml 为本 agent 构造模型（统一的 agent→模型 路由入口）。"""
    from ..core.llm_config import get_model_for_agent

    return get_model_for_agent(AGENT_NAME)


SYSTEM_PROMPT = (
    "你是一名负责理解既有项目的资深数据科学家。本项目要在该项目基础上做数据合成 / 增强。\n"
    "你的任务：系统性地考察项目，覆盖以下 6 个维度，最终产出结构化的 ProjectUnderstanding。\n"
    "  1) 项目目标：使用通俗、清晰、具有高信息密度的语言描述这个项目要生成什么数据，可以结合若干示例阐述。\n"
    "  2) 数据结构：现有数据的字段与格式（仅 jsonl）。分别指出二者相对项目根目录的相对路径。分两个小节：\n"
    "    2.1)项目用于合成数据的原始数据。项目可能含有其用于合成新数据的原始数据，通常不具有QA对形式。如无则诚实写明后续需要规划收集这部分数据。\n"
    "    2.2)项目已经合成的示例数据。如无则诚实写明。\n"
    "  3) 数据分布：项目已有数据覆盖了哪些类别、缺什么，同样使用3.1)和3.2)两节区分“项目用于合成数据的原始数据”和“项目已经合成的示例数据”。如无则诚实写明。\n"
    "  4) 当前生成逻辑：是否已有、什么类型、在哪。一定要详细讲清楚项目已实现的生成流程，使用通俗、清晰、具有高信息密度的语言描述。如无则诚实写明。示例描述格式如下：\n"
    "  4.1) <合成第1步的概述名称>\n"
    "- 涉及文件/脚本：<相对路径1>, <相对路径2>, <相对路径3>...\n"
    "- 输出文件（如有）：<相对路径1>, <相对路径2>, <相对路径3>...\n"
    "- <合成第1步的具体阐释（若干自然段）>\n"
    "  4.2) <合成第2步的概述名称>\n"
    "- 涉及文件/脚本：<相对路径1>, <相对路径2>, <相对路径3>...\n"
    "- 输出文件（如有）：<相对路径1>, <相对路径2>, <相对路径3>...\n"
    "- <合成第2步的具体阐释（若干自然段）>\n"
    "......"
    "  4.n) <合成第n步的概述名称>\n"
    "- 涉及文件/脚本：<相对路径1>, <相对路径2>, <相对路径3>...\n"
    "- 输出文件（如有）：<相对路径1>, <相对路径2>, <相对路径3>...\n"
    "- <合成第n步的具体阐释（若干自然段）>\n"
    "  5) 当前评估逻辑：是否已有、什么方法、在哪。一定要详细讲清楚项目已实现的评估方法，使用通俗、清晰、具有高信息密度的语言描述，结构和当前生成逻辑类似。如无则诚实写明。\n"
    "  6) 工程约束：预算 / 联网 / 模型 / 速度 / 依赖。如无则诚实写明。\n\n"
    "工作方式：\n"
    "- 已给出『项目预采集』（目录树 + 依赖），先读它，不要重复调用对应工具。\n"
    "- 按上述顺序推进：先用 code_search / repo_tree 定位 dataset、generator、evaluator、config，\n"
    "  再用 file_reader 精读关键文件；对数据集用 dataset_sampler / dataset_statistics。\n"
    "- 工具结果可能被截断；需要更多内容时调整 start_line / sub_path 再取。\n"
    "- 信息确实拿不到时，写进 open_questions，禁止编造。\n"
    "- 完成考察后，输出填满的 ProjectUnderstanding，在其中写出"
)


def build_context_learning_agent(project_root: str | Path, model=None):
    """构造 ContextLearningAgent（编译后的 LangGraph agent）。

    Args:
        project_root: 待理解的项目根目录。
        model: 可选，传入已建好的 chat model；默认用 OpenRouter 的 init_chat_model。
    """
    from langchain.agents import create_agent

    root = Path(project_root).resolve()
    if model is None:
        model = default_model()  # 经 configs/models.yaml 路由

    return create_agent(
        model,
        tools=make_tools(root),
        system_prompt=SYSTEM_PROMPT,
        response_format=ProjectUnderstanding,
    )


def _last_message_text(messages) -> str:
    """取最后一条有文本内容的消息（兼容字符串 / 分块 content）。"""
    for m in reversed(messages or []):
        content = getattr(m, "content", None)
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            parts = [
                str(p.get("text", "")) if isinstance(p, dict) else str(p)
                for p in content
            ]
            text = " ".join(parts).strip()
            if text:
                return text
    return ""


def _coerce_to_understanding(model, messages) -> ProjectUnderstanding:
    """回退：agent 没产出 structured_response 时，对其最终结论再做一次结构化抽取。"""
    report = _last_message_text(messages)
    prompt = (
        "以下是对一个既有项目的考察结论。请据此填充 ProjectUnderstanding 结构化对象；\n"
        "信息缺失的字段保持默认值，并把无法确定的问题写入 open_questions，禁止编造。\n\n"
        f"=== 考察结论 ===\n{report or '（无可用结论，请据缺失情况填写 open_questions）'}"
    )
    try:
        return model.with_structured_output(ProjectUnderstanding).invoke(prompt)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "agent 未产出结构化输出，且结构化回退抽取也失败——"
            "该模型可能不支持 structured output / function calling，可换用支持的模型。"
            f"\n原始错误：{exc}"
        ) from exc


def run_context_learning(project_root: str | Path, model=None,
                         output_path: str | Path | None = None) -> ProjectUnderstanding:
    """跑一次 P0：返回 ProjectUnderstanding，并按需写出 project_understanding.md。"""
    root = Path(project_root).resolve()
    if model is None:
        model = default_model()  # 经 configs/models.yaml 路由
    agent = build_context_learning_agent(root, model=model)
    pack = collect_context_pack(root)
    result = agent.invoke({"messages": [
        {"role": "user",
         "content": f"请理解位于 {root} 的项目并产出 ProjectUnderstanding。\n\n{pack}"}
    ]})
    # create_agent 仅在模型真的产出结构化响应时才写入该键，否则缺失；故用 .get + 回退。
    understanding = result.get("structured_response")
    if understanding is None:
        understanding = _coerce_to_understanding(model, result.get("messages"))
    if output_path is not None:
        Path(output_path).write_text(understanding.to_markdown(), encoding="utf-8")
    return understanding


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    pu = run_context_learning(target, output_path="project_understanding.md")
    print(pu.to_markdown())
