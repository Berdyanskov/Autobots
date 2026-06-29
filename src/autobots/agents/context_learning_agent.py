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

import itertools
import json
import os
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
# 总字符上限：行/条数之外再兜底字符数，防止超长行/超大记录撑爆上下文（DeepSeek 也只有 ~1M）
MAX_FILE_CHARS = 12000          # 单次文件读取返回的最大字符数
MAX_SAMPLE_CHARS = 8000         # dataset_sampler 返回的最大字符数
MAX_RECORD_CHARS = 600          # 单条样本序列化后的最大字符数
MAX_SCAN_LINES = 200_000        # dataset_statistics 最多扫描的行数（O(1) 内存，只计数）
MAX_SAMPLE_SCAN = 5000          # dataset_sampler 最多缓存的行数（会驻留内存，故更小）
# 遍历成本上限（防数据湖巨型目录卡死：上限要在【遍历过程中】生效，不能先 materialize 全树）
MAX_TREE_DIR_ENTRIES = 1000     # build_tree 每个目录最多读取的条目数（islice，巨型目录不全量列）
MAX_SEARCH_SCAN_FILES = 8000    # code_search 最多扫描的文件数（os.walk 惰性 + 剪枝）
MAX_SEARCH_SECONDS = 15         # code_search 墙钟上限（数据湖/慢盘兜底，到点即停）


# ---------------------------------------------------------------------------
# 结构化输出契约（P0 的产物 → P1 的输入）
# ---------------------------------------------------------------------------

from ..core.schemas import ProjectUnderstanding  # 仅用其作为结构化输出契约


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


def _resolve_in_roots(rel: str, allowed_roots: list[Path]) -> Path:
    """把路径解析到【任一允许的根】之内：相对路径相对 allowed_roots[0]（project_root），
    绝对路径按原样解析；越界或指向密钥文件则抛错。allowed_roots 可含外部数据白名单。"""
    roots = [Path(r).resolve() for r in allowed_roots]
    p = Path(rel)
    target = p.resolve() if p.is_absolute() else (roots[0] / rel).resolve()
    if not any(target == r or r in target.parents for r in roots):
        raise ValueError(f"路径越界（仅允许 project_root 或白名单数据根内）：{rel}")
    if _is_secret(target.name):
        raise ValueError(f"拒绝读取密钥类文件：{target.name}")
    return target


def _safe_resolve(project_root: Path, rel: str) -> Path:
    """单根版（兼容旧调用 / 测试）：仅限 project_root 内。"""
    return _resolve_in_roots(rel, [project_root])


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
            # 巨型目录只读前 N 条（islice 惰性），绝不先 materialize 整个目录
            scanned = list(itertools.islice(dir_path.iterdir(), MAX_TREE_DIR_ENTRIES))
            children = sorted(
                (c for c in scanned if c.name not in IGNORE_DIRS),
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
    import time

    try:
        rx = re.compile(pattern)
    except re.error as e:
        return [f"正则错误: {e}"]

    deadline = time.monotonic() + MAX_SEARCH_SECONDS

    def iter_files(base: Path):
        if base.is_file():
            yield base
            return
        scanned = 0
        # os.walk 惰性遍历 + 原地剪掉 IGNORE_DIRS（不下降进去）；扫描文件数 + 墙钟双封顶，防数据湖卡死
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
            for fn in filenames:
                yield Path(dirpath) / fn
                scanned += 1
                if scanned >= MAX_SEARCH_SCAN_FILES or time.monotonic() > deadline:
                    return

    hits: list[str] = []
    for path in iter_files(target):
        if time.monotonic() > deadline:
            break
        try:
            if path.stat().st_size > 2_000_000:  # 跳过 >2MB 的大文件
                continue
            with path.open(encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f, 1):
                    if "\x00" in line:  # 二进制
                        break
                    if rx.search(line):
                        try:
                            rel = path.relative_to(root)
                        except ValueError:  # 外部白名单根，显示绝对路径
                            rel = path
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


def collect_context_pack(project_root: Path, extra_read_roots: list[str] | None = None) -> str:
    """确定性预采集：树 + 依赖（+ 外部数据根）。作为 agent 的初始上下文，减少其试探性调用。"""
    root = project_root.resolve()
    roots_block = ""
    if extra_read_roots:
        listed = "\n".join(f"- {Path(r).resolve()}" for r in extra_read_roots)
        roots_block = ("\n## 可只读访问的外部数据根（原始数据常在此；用绝对路径去实测其标注/jsonl 文本）\n"
                       f"{listed}\n")
    return (
        f"# 项目预采集（确定性，无需再次调用对应工具）\n"
        f"project_root = {root}\n\n"
        f"## 目录结构\n```\n{build_tree(root)}\n```\n\n"
        f"## 依赖\n```\n{analyze_dependencies(root)}\n```\n"
        f"{roots_block}"
    )


# ---------------------------------------------------------------------------
# 工具工厂（用闭包注入 project_root，实现路径限制 + 便于测试）
# ---------------------------------------------------------------------------

def _harden_tools(tools: list):
    """给每个工具套一层异常护栏：任何未预料的异常都返回错误串，绝不让单次工具调用把整个图带崩
    （全自动流水线没有人来恢复）。包装 .func，保留工具名/描述/schema 不变。"""
    for t in tools:
        orig = getattr(t, "func", None)
        if orig is None:
            continue

        def guarded(*args, __orig=orig, __name=t.name, **kwargs):
            try:
                return __orig(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                return f"工具 {__name} 执行出错（已忽略，可换参数/换工具重试）：{type(e).__name__}: {e}"

        t.func = guarded
    return tools


def make_tools(project_root: Path, extra_read_roots: list[str] | None = None):
    """探查工具集。extra_read_roots：项目树之外、允许【只读】的数据根白名单
    （数据合成项目的原始数据常在共享数据湖里）。仍走 _is_secret 拦截、仍套字符上限。"""
    from langchain_core.tools import tool

    root = project_root.resolve()
    allowed = [root] + [Path(r).resolve() for r in (extra_read_roots or [])]

    def safe(rel: str) -> Path:  # 解析到 project_root 或白名单根内
        return _resolve_in_roots(rel, allowed)

    @tool
    def repo_tree_tool(sub_path: str = ".") -> str:
        """返回项目（或其某子目录）的目录树。

        Args:
            sub_path: 相对 project_root 的子目录，默认 "." 为整个项目。
        已自动跳过 .git/.venv/node_modules/data 等目录，并在 400 条处截断。
        """
        try:
            target = safe(sub_path)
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
            path = safe(file_path)
        except ValueError as e:
            return str(e)
        if not path.exists() or not path.is_file():
            return f"文件不存在: {file_path}"
        max_lines = max(1, min(max_lines, MAX_FILE_LINES))
        start = max(1, start_line)
        end_limit = start + max_lines - 1
        collected: list[str] = []
        chars = 0
        last = start - 1
        more = False
        note = ""
        try:
            # 流式逐行读，绝不 read_text 整个文件（巨型文件会 OOM）
            with path.open(encoding="utf-8", errors="ignore") as f:
                for i, raw in enumerate(f, 1):
                    if i < start:
                        continue
                    if i > end_limit:
                        more = True
                        break
                    piece = f"{i}\t{raw.rstrip(chr(10))}"
                    if chars + len(piece) > MAX_FILE_CHARS:  # 字符上限兜底超长行
                        collected.append(piece[: max(0, MAX_FILE_CHARS - chars)])
                        last = i
                        note = (f"\n…(超过 {MAX_FILE_CHARS} 字符已截断；该文件行很长，"
                                "可减小 max_lines 或改用 code_search 定位)")
                        break
                    collected.append(piece)
                    chars += len(piece) + 1
                    last = i
        except OSError as e:
            return f"读取失败: {e}"
        if not collected:
            return f"# {file_path}（第 {start} 行起无内容）"
        tail = "+" if more else ""
        header = f"# {file_path}  (lines {start}-{last}{tail})\n"
        return header + "\n".join(collected) + note

    @tool
    def code_search_tool(pattern: str, sub_path: str = ".") -> str:
        """用 ripgrep 在项目内做正则代码检索，返回 文件:行号:内容。

        Args:
            pattern: 正则或关键字，如 'generator' / 'def reward' / 'schema'.
            sub_path: 限定检索目录，默认整个项目。
        结果最多返回 80 条匹配。
        """
        try:
            target = safe(sub_path)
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
            path = safe(file_path)
        except ValueError as e:
            return str(e)
        if not path.exists():
            return f"文件不存在: {file_path}"
        n = max(1, min(n, MAX_SAMPLE_ROWS))
        # 流式扫描，最多读 MAX_SCAN_LINES 行（巨型文件不全量读入内存）
        buf: list[str] = []
        more = False
        with path.open(encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.strip():
                    buf.append(ln)
                if len(buf) >= MAX_SAMPLE_SCAN:
                    more = any(True for _ in f) or False  # 是否还有剩余
                    break
        if not buf:
            return "数据集为空"
        step = max(1, len(buf) // n)
        rows: list[str] = []
        total = 0
        for ln in buf[::step][:n]:
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):  # 仅 dict 才逐字段截断；非 dict（裸 float/list 等）原样 dump
                for k, v in list(obj.items()):
                    if isinstance(v, str) and len(v) > MAX_FIELD_VALUE_CHARS:
                        obj[k] = v[:MAX_FIELD_VALUE_CHARS] + "…(truncated)"
            s = json.dumps(obj, ensure_ascii=False)
            if len(s) > MAX_RECORD_CHARS:  # 整条兜底（含超大非字符串字段，如 mask 数组）
                s = s[:MAX_RECORD_CHARS] + "…(record truncated)"
            if total + len(s) > MAX_SAMPLE_CHARS:  # 总字符上限
                rows.append("…(更多样本因总长上限省略)")
                break
            rows.append(s)
            total += len(s)
        scanned = f"扫描前 {len(buf)} 行{'+(文件更长)' if more else ''}"
        return f"# {scanned}，抽样 {len(rows)} 条\n" + "\n".join(rows)

    @tool
    def dataset_statistics_tool(file_path: str, label_field: str = "") -> str:
        """统计 jsonl 数据集的规模 / 字段 / 平均长度 / 标签分布（紧凑 JSON）。

        Args:
            file_path: 相对 project_root 的 .jsonl 文件。
            label_field: 若指定，统计该字段的取值分布。
        """
        try:
            path = safe(file_path)
        except ValueError as e:
            return str(e)
        if not path.exists():
            return f"文件不存在: {file_path}"
        size = 0
        total_len = 0
        non_dict = 0
        fields: set[str] = set()
        dist: dict[str, int] = {}
        capped = False
        with path.open(encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                if size >= MAX_SCAN_LINES:   # 巨型文件只统计前 N 行
                    capped = True
                    break
                size += 1
                total_len += len(ln)
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):  # 裸 float/list/str 等非对象行，仅计数
                    non_dict += 1
                    continue
                fields.update(obj.keys())
                if label_field and label_field in obj:
                    dist[str(obj[label_field])] = dist.get(str(obj[label_field]), 0) + 1
        stats = {
            "scanned_lines": size,
            "note": f"仅统计前 {MAX_SCAN_LINES} 行（文件更大）" if capped else "全量统计",
            "non_dict_lines": non_dict,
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

    tools = [
        repo_tree_tool,
        file_reader_tool,
        code_search_tool,
        dataset_sampler_tool,
        dataset_statistics_tool,
        config_reader_tool,
    ]
    return _harden_tools(tools)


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
    "你是一名负责理解既有项目的资深数据科学家。本项目要在该项目（数据合成/增强）基础上工作，"
    "且整条流水线是【全自动智能体】运行——没有人来回答你的疑问。\n"
    "你的任务：系统考察项目，把发现【填进结构化对象 ProjectUnderstanding 的各字段】。\n"
    "所有描述性字段一律用中文，通俗清晰、信息密度高；你只填要素，不要自己排版/写 markdown。\n\n"
    "【处理不确定性：三步，绝不轻易留空】\n"
    "  1) INVESTIGATE 先查证：用工具多查一轮（含下方『可只读访问的外部数据根』，原始数据常在那里）。\n"
    "  2) ASSUME 查不到就合理假设：做出默认决策写进 assumptions（topic/decision/rationale/confidence），"
    "让下游能继续；这是主力——凡该拍板的（数据规模、正负比、默认参数等）都自己定并记依据。\n"
    "  3) FLAG 仅在真查不到且不决断就无法继续时，才写 blocking_questions（应尽量为空）。\n"
    "禁止编造事实；但『合理假设并标注 confidence』不算编造，是自治要求。\n\n"
    "要覆盖的内容（对应字段）：\n"
    "1) task：goal 说清要合成/增强什么数据；task_type；examples。\n"
    "2) 【务必分清两类数据，别弄混】：\n"
    "   - synthesized_data = 项目【期望输出】的样例（如 example.jsonl）：哪怕只有几条、哪怕是别处给的范例，"
    "也算『已合成示例』，exists=true；不要因『本项目还没跑过生成』就判不存在。\n"
    "   - raw_data = 生成器的【输入素材】（待加工的原始数据，如标注/截图数据集 OS-Atlas）：是【输入】，不是输出。\n"
    "   - 两者【形状通常不同】：别把期望输出样例的字段（如 messages/images）当成原始数据的字段。\n"
    "   - 【以 README/说明文档的明确划分为准】：若文档说『原始数据在 X』『example.jsonl 是示例/展示』，"
    "则 raw_data=X（去 X 实测真实字段）、synthesized_data=example.jsonl（exists=true）——即便 example.jsonl 里看着像成品数据，"
    "它也是『期望输出的示例』而非原始输入。\n"
    "   各填 exists / path / data_format / fields / example / coverage / gaps / notes。原始数据在外部根时用绝对路径，"
    "并用 dataset_sampler / file_reader 实测其【真实标注字段】（如 OS-Atlas 标注 json 里的 img_filename/instruction/bbox），"
    "别凭目录名臆测。\n"
    "   - 【grounding/元素定位类任务·关键】生成所需的 (图, bbox, 元素) 标注通常在【独立的标注文件】里"
    "（json/jsonl，字段含 img_filename + bbox + instruction/elements），【不在】图片目录里。"
    "raw_data.path 必须指向这个【标注文件】（它才是 image+bbox 的来源），【别只指图片目录】——否则生成器拿不到 bbox 无法合成、"
    "会退而复制样例。主动用 repo_tree / code_search 在数据根各子目录找这类标注文件。\n"
    "   - 【必须精确到单个文件】raw_data.path 要精确到【那一个标注文件】（如 .../web_domain/seeclick_web.json），"
    "【不是】数据集根目录——根目录下常有多个无关/超大 json（prompts.json、fineweb_3m.json 2.4GB、各 domain 的标注），"
    "指向根目录会让生成器把它们全捞起来、格式不一解析出 0 条。多个候选时，选与【期望输出样例(synthesized)的图片所在域/来源】"
    "匹配的那个（如 example.jsonl 的图在 web_domain → 选 web_domain 下的标注文件），并 dataset_sampler 实测确认其含 img_filename+bbox。\n"
    "3) generation 与 evaluation：填 exists / kind / steps(name+files+outputs+explanation) / notes；"
    "务必查看主项目根目录下的生成/处理脚本（如 build_*.py），别漏已有逻辑；没有则 exists=false。\n"
    "4) constraints：budget / network_allowed / models / speed_requirement / dependencies。\n"
    "5) assumptions（主力）与 blocking_questions（尽量空）。\n\n"
    "工作方式：\n"
    "- 已给出『项目预采集』（目录树 + 依赖 + 外部数据根），先读它，不要重复调用对应工具。\n"
    "- 先 code_search/repo_tree 定位，再 file_reader 精读；数据集用 dataset_sampler/dataset_statistics；"
    "不要逐个文件全读。【高效收敛】总工具调用约 12 次以内；第三方依赖目录不必深挖。\n"
    "- 完成考察后，用中文【详尽总结你的发现】，逐条覆盖 1-5 各维度（含你做的关键 assumptions 及依据）。"
    "无需自己输出 JSON，写清楚文字结论即可。"
)


def build_context_learning_agent(project_root: str | Path, model=None,
                                 extra_read_roots: list[str] | None = None):
    """构造 ContextLearningAgent（编译后的 LangGraph agent）。

    Args:
        project_root: 待理解的项目根目录。
        model: 可选，传入已建好的 chat model；默认按 configs/models.yaml 路由构造。
        extra_read_roots: 项目树之外、允许只读的数据根白名单（共享数据湖里的原始数据）。
    """
    from langchain.agents import create_agent

    root = Path(project_root).resolve()
    if model is None:
        model = default_model()  # 经 configs/models.yaml 路由

    # 不挂 response_format：agent 纯做工具探索 + 文字总结，结构化由 invoke_structured_agent 的
    # coerce 统一完成（对 DeepSeek 更稳，避免 ToolStrategy 终结不可靠）。
    return create_agent(model, tools=make_tools(root, extra_read_roots),
                        system_prompt=SYSTEM_PROMPT)


def run_context_learning(project_root: str | Path, model=None,
                         output_path: str | Path | None = None,
                         extra_read_roots: list[str] | None = None,
                         refine_rounds: int = 1) -> ProjectUnderstanding:
    """跑一次 P0：返回 ProjectUnderstanding，并按需写出 project_understanding.md。

    refine_rounds：自检闸发现【硬问题】（必填字段空）时有界再投几轮 INVESTIGATE（默认 1）。
    """
    from ..core.agent_io import invoke_structured_agent
    from ..gating.quality_gate import assess_understanding

    root = Path(project_root).resolve()
    if model is None:
        model = default_model()  # 经 configs/models.yaml 路由
    agent = build_context_learning_agent(root, model=model, extra_read_roots=extra_read_roots)
    pack = collect_context_pack(root, extra_read_roots)
    messages = [{"role": "user",
                 "content": f"请理解位于 {root} 的项目并产出 ProjectUnderstanding。\n\n{pack}"}]
    understanding = invoke_structured_agent(agent, model, messages, ProjectUnderstanding)

    for _ in range(max(0, refine_rounds)):  # 仅硬问题触发再投，软提醒不触发（避免浪费）
        gate = assess_understanding(understanding)
        if gate.ok:
            break
        messages = messages + [{"role": "user", "content":
            "上一轮以下【必填项】仍空缺，请重点用工具查证、查不到就合理假设(写进 assumptions)，再重新总结：\n"
            + "\n".join("- " + i for i in gate.issues)}]
        understanding = invoke_structured_agent(agent, model, messages, ProjectUnderstanding)

    if output_path is not None:
        Path(output_path).write_text(understanding.to_markdown(), encoding="utf-8")
    return understanding


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    pu = run_context_learning(target, output_path="project_understanding.md")
    print(pu.to_markdown())
