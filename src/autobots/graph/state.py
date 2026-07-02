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
    input_source_override: str   # 显式 pin 生成器输入源（覆盖 P1 设计里的 runtime.input_source）；
                                 # P0 对"精确挑出匹配输出域的标注文件"非确定性、不可靠时用它兜底
    target_example: str          # 输出样例文件（如 example.jsonl）：确定性派生 target_schema、移出 P0 飘忽分类；
                                 # 缺省自动探测项目内 example.jsonl（refine0628-output-schema-drift）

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

    # ---- P3: 小规模生成 + 接地质检 + 修复循环（v2）----
    p3_verdict: dict                         # BatchVerdict（接地通过率/批级统计/硬软信号/布尔判定）
    max_iterations: int                      # IterGuard 上限（修复循环最多迭代几轮；默认 3）
    early_stop_rounds: int                   # 【质量】连续几轮无提升就早停（默认 2，refine0630 §5；只算已产出的迭代）
    bootstrap_max_rounds: int                # 【救活】连续几轮生成器跑不通/没产出就停（默认 3，refine0701：与质量早停分离）
    p3_history: list                         # 迭代台账：每轮 {iteration, change, passed, produced, grounding, fails}
    p3_best: dict                            # 迄今最佳迭代 {iteration, score, verdict}；修复从它出发、避免 regression 丢结果
    last_repair_change: str                  # 上一轮修复"改了什么"（impl.notes 摘要）→ 写进下轮台账

    # ---- 人工审核环（refine0702 §1：interrupt+checkpointer）----
    human_decision: str                      # 人工决定：approve（通过）/ revise（→P3.3微调）/ redesign（→P1重设计）
    direction_patch: str                     # 人工否决时给的【自由文本方向】——当新约束喂修复/重设计 brief

    # ---- 预留 P4 ----
    # batches / signals / scaleup ...
