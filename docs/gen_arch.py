"""确定性架构文档生成器——从代码/配置/LangGraph 抽取，零 LLM token。

    conda activate Lang && PYTHONPATH=src python docs/gen_arch.py

产出 docs/ARCHITECTURE.md（in-repo 单一真相）。推飞书见 docs/sync_feishu.sh。
架构变了就重跑本脚本，别手改 ARCHITECTURE.md（会被覆盖）。
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "autobots"


def _git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "(未知)"


def _docstring_head(py: Path) -> str:
    """取模块 docstring 首行（无则空）。用 ast，不 import（避免副作用/重依赖）。"""
    try:
        mod = ast.parse(py.read_text(encoding="utf-8"))
        doc = ast.get_docstring(mod) or ""
        return doc.strip().splitlines()[0] if doc.strip() else ""
    except Exception:  # noqa: BLE001
        return ""


def module_tree() -> str:
    """src/autobots 各包 → 文件职责表（docstring 首行）。"""
    lines: list[str] = []
    pkgs = sorted({p.parent for p in SRC.rglob("*.py")},
                  key=lambda d: str(d.relative_to(SRC)))
    for pkg in pkgs:
        rel = pkg.relative_to(SRC)
        title = "autobots" if str(rel) == "." else f"autobots.{str(rel).replace('/', '.')}"
        files = sorted(f for f in pkg.glob("*.py") if f.name != "__init__.py")
        # __init__.py 有实质 docstring 也列
        init = pkg / "__init__.py"
        if init.exists() and _docstring_head(init):
            files = [init, *files]
        if not files:
            continue
        lines.append(f"\n### `{title}`\n")
        for f in files:
            head = _docstring_head(f) or "—"
            lines.append(f"- **{f.name}** — {head}")
    return "\n".join(lines)


def graph_mermaid() -> str:
    """LangGraph P3 闭环流程图（draw_mermaid），精简标签以适配飞书画板。"""
    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from autobots.graph.build_graph import build_p0_p1_p2_p3loop_graph
        raw = build_p0_p1_p2_p3loop_graph().get_graph().draw_mermaid()
    except Exception as e:  # noqa: BLE001
        return f"> ⚠️ 未能生成流程图（需 conda activate Lang）：{e}"
    # 精简：去 config 头、<p>/</p>、&nbsp;、classDef 行、:::first/:::last（飞书画板渲染不稳）
    raw = re.sub(r"^---\n.*?\n---\n", "", raw, flags=re.DOTALL)
    out = []
    for ln in raw.splitlines():
        s = ln.strip()
        if s.startswith("classDef") or s.startswith("class "):
            continue
        ln = ln.replace("<p>", "").replace("</p>", "").replace("&nbsp;", " ")
        ln = ln.replace(":::first", "").replace(":::last", "")
        out.append(ln)
    return "```mermaid\n" + "\n".join(out).strip() + "\n```"


def config_table() -> str:
    """eval.yaml / sandbox.yaml 的关键旋钮 → 表格。确定性读，不解释。"""
    import yaml
    parts: list[str] = []
    ev = (yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8")) or {}).get("eval", {})
    if ev:
        parts.append("**接地质检判定（configs/eval.yaml · eval）**\n")
        parts.append("| 键 | 值 |\n| --- | --- |")

        def _flat(d, pfx=""):
            rows = []
            for k, v in d.items():
                if isinstance(v, dict):
                    rows += _flat(v, f"{pfx}{k}.")
                else:
                    rows.append(f"| `{pfx}{k}` | {v} |")
            return rows
        parts += _flat(ev)
    sb = (yaml.safe_load((ROOT / "configs" / "sandbox.yaml").read_text(encoding="utf-8")) or {}).get("sandbox", {})
    if sb:
        parts.append("\n**沙箱（configs/sandbox.yaml · sandbox）**\n")
        parts.append("| 键 | 值 |\n| --- | --- |")
        for k in ("backend", "python", "runtime_base", "pip_index", "setup_timeout_sec", "smoke_timeout_sec"):
            if k in sb:
                parts.append(f"| `{k}` | {sb[k]} |")
    return "\n".join(parts)


def toolkit_api() -> str:
    """通用 toolkit 能力清单（TOOLKIT_API 本就是现成声明）。"""
    try:
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from autobots.toolkit import TOOLKIT_API
        return "```\n" + TOOLKIT_API.strip() + "\n```"
    except Exception as e:  # noqa: BLE001
        return f"> ⚠️ 未能读取 TOOLKIT_API：{e}"


def build() -> str:
    rev = _git_rev()
    return f"""# Autobots 架构（自动生成，勿手改）

> 由 `docs/gen_arch.py` 从代码/配置/LangGraph **确定性生成**，基于 commit `{rev}`。
> 架构变了重跑脚本，别手改本文件。

## 1. 闭环流程（P0→P1→P2→P3 质检/修复循环）

{graph_mermaid()}

条件边：P1 自检硬 issue → `halt` 转人工；P3 质检 `pass` → 收尾 / `repair` → 修复；
IterGuard `continue` 回质检 / `stop`（到最大迭代、连续 K 轮救不活、或质量连续 K 轮无提升）。

## 2. 模块职责
{module_tree()}

## 3. 关键配置
{config_table()}

## 4. 通用 toolkit 原语（领域无关、经测试；agent 调用而非重造）
{toolkit_api()}
"""


def main():
    out = ROOT / "docs" / "ARCHITECTURE.md"
    out.write_text(build(), encoding="utf-8")
    print(f"已生成 {out.relative_to(ROOT)}（{len(out.read_text(encoding='utf-8'))} 字）")


if __name__ == "__main__":
    main()
