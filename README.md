# Autobots — 自动化数据合成多智能体系统

> **状态：研究原型 / 已归档。** 本项目是一次探索——用多智能体系统**自动开发数据合成流程**。
> 它没有做到生产可用，但沿途积累的架构思路与设计原则本身有参考价值，故开源。
> 作者已决定在此基础上重新开发，本仓库定格于探索阶段。

Autobots 想解决的问题：给定一个「原始数据 + 期望输出样例」的项目，让一套 agent **自主设计并实现出一条数据合成流水线**，
产出符合目标训练格式的数据——而不是由人针对每个任务手搓脚本。核心追求是**通用能力**，不是某个任务的专用流水线。

技术栈：Python + [LangGraph](https://github.com/langchain-ai/langgraph) / LangChain，OpenAI 兼容的 LLM/VLM 端点。

---

## 一、它怎么工作：P0 → P1 → P2 → P3 闭环

```mermaid
flowchart TD
  START([项目：原始数据 + 输出样例]) --> P0[P0 上下文学习<br/>读项目/数据/样例 → 理解报告]
  P0 --> P1[P1 设计<br/>target_schema / 生成计划 / 质检规则 / 选型]
  P1 -->|自检闸: 契约错| HALT([转人工]):::stop
  P1 -->|通过| P2[P2 实现<br/>骨架固定，agent 只填洞 generate_records]
  P2 --> QC[P3 质检 · 小批全批<br/>A 逐条接地评审 + B 批级统计 + C 聚合判定]
  QC -->|pass| DONE([产出可用批次]):::done
  QC -->|fail| REPAIR[P3.3 修复<br/>从历史最佳出发，据报错+台账针对性改]
  REPAIR --> GUARD{IterGuard 双层早停}
  GUARD -->|救活/提质未到顶| QC
  GUARD -->|救不活 / 质量到顶 / 到最大迭代| HALT
  classDef stop fill:#fde,stroke:#c69
  classDef done fill:#dfe,stroke:#6c9
```

- **P0 上下文学习** — 读目标项目、原始数据、输出样例，产出《项目理解报告》。
- **P1 设计** — 定义 `target_schema`、生成器 prompt、生成计划（每步是 IO 可执行契约）、质检规则、模型/求解器选型。带自检闸：契约错（如输出 schema 漂成输入形状）直接拦车转人工。
- **P2 实现** — 执行反馈型编码 agent。**生成器 = 框架固定骨架 + agent 只填的一个洞**（见下）。产出的代码在 conda 沙箱里试跑验证。
- **P3 接地质检（A/B/C）** — **A** 逐条接地评审（reviewer VLM 判每条答案是否真对应输入，解析失败→弃权不冤枉算错）；**B** 确定性批级统计（schema 合法率/去重/多样性/重复度）；**C** 按 `configs/eval.yaml` 策略聚合成布尔判定。
- **修复闭环 + IterGuard** — 不达标则从**历史最佳**迭代出发针对性修复（keep-best，坏修复不顶替最佳）；**bootstrap/质量分离**：跑不通（救活失败）与质量差走两套预算，互不误杀；连续无提升/到顶则早停转人工。
- **人工审核环（opt-in）** — `--human-review` 时质检通过后 `interrupt()` 暂停转人工，`--resume` 注入决定（approve / 回 P3.3 微调 / 回 P1 重设计），SqliteSaver 断点续跑。

## 二、核心设计原则（这才是本项目的看点）

1. **通用性三箱**（本项目反复强调的红线）——防止系统退化成"手搓的单任务流水线"：
   - **① 通用原则** 进 agent prompt（忠实 spec、结构契约从文件确定性派生、接地事实优先用工具、从执行/质检反馈学…）；
   - **② 任务事实** 走确定性派生（`--input-source` pin 输入、`--target-example` 派生 `target_schema`），不靠 LLM 猜；
   - **③ 任务技巧** 进经测试的工具库 / 按域算子，agent 调用而非每轮从零重推。
   *任务专用的"哪个模型 / 哪些目录"永远进配置/菜单，绝不硬编进框架 prompt。*

2. **确定性契约去 LLM 化** — 输入/输出的结构性契约从 ground-truth 文件确定性派生，绕开 P0/P1 的非确定性；跨阶段闸主动逮"输出 schema 漂成输入形状"这类灾难。

3. **"骨架 + 洞"生成器**（`autobots.harness`）— 任何合成任务的**控制流骨架都一样**（读输入→逐单元产≥0条→按 schema 校验写出→逐条容错→汇总），故骨架固定、通用、测过；agent 只填两个任务专用的洞：`read_items`（解析输入格式，有默认）+ `generate_records`（一个单元→若干输出）。把"每轮从零写整个生成器"的高方差机械错（写循环/写出/schema 校验/依赖声明）从结构上消除。复杂控制走"逃生舱"：用骨架的测过零件自己组控制流。

4. **混合求解器**（`autobots.solvers`）— 接地事实（坐标/框/文字）用**专用小模型/传统算法**拿（比 VLM 猜更准更省），LLM/VLM 只负责组织语言。含环境探针（按显存自动 GPU/CPU）、本地模型注册表 + 能力卡菜单（人策展）、检测器适配器（GroundingDINO）。

## 三、仓库结构

```
src/autobots/
  graph/         LangGraph 装配：build_graph（三/四种图）、nodes（节点+条件边）、state
  agents/        P0 context_learning / P1 design / P2 implementation
    eval_agents/ P3-A 逐条接地评审（chunk_review_agent）
  pipelines/     p3_qc：P3 质检单趟（生成→A/B/C→判定）
  evaluators/    batch_evaluator：P3-B 确定性批级统计
  gating/        quality_gate：各阶段确定性自检闸 + P3-C 聚合判定
  runtime/       生成器运行时（llm_text/llm_vlm 按路由调模型）+ sandbox（conda/venv 沙箱）
  harness/       通用生成器骨架（骨架+洞）
  recipes/       按域组合算子（chat-QA 组装 / 坐标规整）— opt-in
  solvers/       求解器能力面：env 探针 / registry 菜单 / detect 适配器
  toolkit/       领域无关的数据合成原语（流式IO/并发/图片索引/安全跳过…）
  core/          schemas（数据契约）、llm_config（模型路由）、agent_io
configs/         models.yaml（模型端点+路由）、eval.yaml（质检策略）、
                 sandbox.yaml（沙箱）、models_local.yaml（本地小模型菜单+能力卡）
tests/           确定性单测（不联网、不花钱），覆盖各模块
```
（各模块 docstring 保留了设计决策的出处标注，可循迹了解每处的来龙去脉。）

## 四、安装与运行

**环境**：Python 3.12。涉及编排的运行需一个装了 langgraph/langchain 的环境（下称 `Lang`）。

```bash
# 依赖（示意；按需 pin 版本）
pip install langgraph langchain langchain-openai pyyaml python-dotenv socksio jsonschema ijson pillow

# 配置模型端点：把密钥/URL 写进 .env（configs/models.yaml 用 ${ENV} 引用，绝不提交真实值）
cp .env.example .env   # 若无则手建，填 configs/models.yaml 里引用的 ${...} 变量
```

`configs/models.yaml` 用 OpenAI 兼容端点；内网端点可加 `no_proxy: true` 让框架自动绕代理。

**跑一条完整流水线**（产物落 `runs/<run_id>/iter_*/`）：

```bash
export PYTHONPATH=src
python -m autobots.graph.build_graph --p3-loop --max-iter 8 \
  <目标项目根>/ \
  --data-root <项目外允许只读的数据根> \
  --input-source <显式 pin 的输入文件> \
  --target-example <输出样例 jsonl，确定性派生 target_schema>
```

分阶段跑：`--p1` 到设计 / `--p2` 到实现 / `--p3` 单趟质检 / `--p3-loop` 全闭环；`--human-review` 开人工审核环。

**测试**（确定性、不联网、不花钱）：

```bash
export PYTHONPATH=src
for t in tests/test_*.py; do python "$t"; done
```

## 五、现状、局限与教训（诚实版）

在两个测试用例上验证过：**从 OS-Atlas 合成 GUI grounding QA**（能自主收敛到干净、接地良好的数据），
以及**从 laion 图文合成空间指代点定位 QA**（更硬，作为压力测试）。主要教训：

- **"骨架+洞"确实消灭了一整类机械低级错**（写循环/写出/schema/依赖），但**语义管线设计错**（用哪个短语检测、问题类型是否匹配答案）光靠骨架治不了——需要把质检反馈更强地拧进编码循环。
- **prose/prompt 措辞对高方差生成器不可靠**：物理隔离（把不该读的数据移出项目根）、确定性契约、结构性约束，比"在 prompt 里叮嘱"可靠得多。
- **接地质检 ≠ 训练效用**：`correct ≠ useful`——一条 100% 接地但任何模型都会做的数据训练无用。本项目只有接地闸，缺"下游效用/难度"维度。
- **VLM 当接地裁判有可信度上限**（假阴/假阳都有），确定性工具校验事实是更高杠杆的方向。

这些原则与教训，是这段探索最值得带走的东西。

## 六、许可

开源许可见 `LICENSE`（若未附带请按需补充）。这是研究原型，**非生产可用**，按现状（as-is）提供。
