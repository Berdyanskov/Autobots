"""LangGraph 全局状态。

整个 P0→P4 闭环共享这一份 state；每个节点只读它需要的字段、返回要更新的字段
（LangGraph 会做浅合并）。用 total=False 让节点可以只返回部分字段。

当前仅落实 P0 相关字段，后续阶段（design_spec / batches / signals / iteration…）
在此追加即可，无需改动已有节点。
"""

from __future__ import annotations

from typing import TypedDict

from ..core.schemas import DesignOutput, ImplementationOutput, ProjectUnderstanding


class GraphState(TypedDict, total=False):
    # ---- 输入 ----
    project_root: str            # 待理解 / 增强的目标项目根目录
    run_id: str                  # 本次运行标识；缺省由 P0 节点生成
    runs_dir: str                # 运行产物根目录，默认 "runs"
    iteration: int               # 当前迭代号（P0 置 0；P3 修复循环递增）
    extra_read_roots: list[str]  # 项目树之外、允许只读的数据根白名单（共享数据湖里的原始数据）

    # ---- P0: 项目学习 产物 ----
    understanding: ProjectUnderstanding      # 结构化项目认知（P1 的输入契约）
    understanding_md_path: str               # project_understanding.md 落盘路径
    p0_gate: dict                            # P0 自检闸结果 {ok, issues, warnings}

    # ---- P1: 设计 产物 ----
    design: DesignOutput                     # 结构化设计（P2/P3 的输入契约）
    design_spec_path: str                    # generator_design_spec.md 落盘路径
    p1_gate: dict                            # P1 自检闸结果 {ok, issues, warnings}

    # ---- P2: 实现 产物 ----
    implementation: ImplementationOutput     # 生成器代码清单与入口
    p2_gate: dict                            # P2 自检闸结果（含入口 py_compile）

    # ---- 预留给后续阶段（P3-P4） ----
    # P2 生成的【可执行生成器代码】落 runs/<run_id>/iter_<i>/generated/（随 iter 版本化）。
    # generated_dir: str
    # batches: ...
    # signals: ...
