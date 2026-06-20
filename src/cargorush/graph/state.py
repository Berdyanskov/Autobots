"""LangGraph 全局状态。

整个 P0→P4 闭环共享这一份 state；每个节点只读它需要的字段、返回要更新的字段
（LangGraph 会做浅合并）。用 total=False 让节点可以只返回部分字段。

当前仅落实 P0 相关字段，后续阶段（design_spec / batches / signals / iteration…）
在此追加即可，无需改动已有节点。
"""

from __future__ import annotations

from typing import TypedDict

from ..core.schemas import ProjectUnderstanding


class GraphState(TypedDict, total=False):
    # ---- 输入 ----
    project_root: str            # 待理解 / 增强的目标项目根目录
    run_id: str                  # 本次运行标识；缺省由 P0 节点生成
    runs_dir: str                # 运行产物根目录，默认 "runs"

    # ---- P0: 项目学习 产物 ----
    understanding: ProjectUnderstanding      # 结构化项目认知（P1 的输入契约）
    understanding_md_path: str               # project_understanding.md 落盘路径

    # ---- 预留给后续阶段（P1-P4） ----
    # design_spec: ...
    # batches: ...
    # signals: ...
    # iteration: int
