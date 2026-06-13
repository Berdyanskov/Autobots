# 项目规划：自动化数据合成与增强多智能体系统


## 初步设想的系统流程
```mermaid
flowchart TB
    %% 核心思想与标题
    subgraph Title ["LLM 驱动的数据合成器工作流（可持续迭代的闭环）"]
        direction TB
        Philosophy["核心思想：设计 ➔ 生成 ➔ 接地质检 ➔ 人工校准 ➔ 迭代修复 ➔ 再生成，直到质量与覆盖度满足目标"]
    end

    %% 前置准备阶段
    P0["0. 项目学习 (Context Learning)<br><br>• 学习现有项目与数据<br>• 了解基础设施与约束<br>• 总结事实、假设与经验<br><br><b>输出：</b>project_understanding.md"]

    P1["1. 设计阶段 (Design)<br><br>• 明确目标与数据定义<br>• 设计 schema / prompts / 策略<br>• 设计评估规则与指标<br>• 定义质检规则与标准<br><br><b>输出：</b><br>generator_design_spec.md<br>review_instruction_v*.md"]

    P2["2. 实现阶段 (Implementation)<br><br>• 实现生成器代码<br>• 实现 prompts / 模板<br>• 实现评估与工具函数<br>• 配置运行环境与工具链<br><br><b>输出：</b>generator_vX 代码与配置"]

    P0 --> P1 --> P2

    %% 3. 小规模生成 + 自动化接地质检 闭环
    subgraph P3 ["3. 小规模生成 + 自动化接地质检 (持续迭代循环)"]
        direction TB
        P3_1["3.1 小规模合成 (生成批次)<br><br>• 生成小批数据 (如 500 ~ 5,000 条)<br>• 输出 dataset_batch_i.jsonl<br>• 记录生成配置与元信息"]

        subgraph P3_2 ["3.2 自动化接地质检 (小规模结果评估)"]
            direction LR
            P3_2_A["A. 多智能体接地评审 (逐条 · 并行)<br><br>数据切分为多个 chunk (如 25 ~ 50 条 / chunk)<br>Agent 1, Agent 2 ... Agent N 并行<br>每个 Agent 是工具型，可：<br>• 跑沙箱单测 / 为该题写校验脚本 / 验数学答案<br>• 语义评审 + 多步推理有效性判断<br><br><b>每个 chunk 输出 chunk_review_i.md：</b><br>• 硬信号：逐条接地正确性 (pass/fail)<br>• 软信号：质量、复杂性 向量<br>• 不含多样性 (集合级指标，单 chunk 判不了)"]

            P3_2_B["B. 确定性脚本接地评估 (批级 · 死脚本)<br><br>• Schema / 字段 / 类型 / 格式 校验<br>• 批级统计 (ngram / 特征工程)：<br>　完整性 / 覆盖率 / 多样性 / 去重率<br>• 可读性 (困惑度 / 长度 / 重复度)<br>• 固定 NLI / 探针模型：矛盾 / 逻辑一致性<br>　(语义检验，但固定权重、可复现)<br><br><b>输出：</b>rule_check_results.json"]

            P3_2_C["C. 结果聚合与判定 (Aggregator)<br><br>• 合并各 chunk review (硬信号 / 软信号 分开)<br>• 关联 B 的统计与 NLI 结果<br>• 汇总：接地通过率、质量分、覆盖率、多样性<br>• 按显式可配置判定策略 ➔ 布尔结论<br>　硬信号走硬阈值；软信号另一套；多轴冲突有优先级<br><br><b>输出：</b>batch_review_summary.md"]

            P3_2_A --> P3_2_C
            P3_2_B --> P3_2_C
        end

        P3_Check{"质检通过？<br>(聚合后的布尔结论)"}

        IterGuard{"达到最大迭代数？"}

        P3_3["3.3 LLM 实施修复与调整 (自动迭代)<br><br>• 分析聚合报告中的问题根因<br>• 调整生成器代码 / prompts / 规则 / 过滤逻辑 / 采样策略等<br>• 更新评估规则 (如有必要)<br>• 记录修改内容与原因: generator_patch_i.md<br>• 产出新版本: generator_v(X+1)、instruction_v(Y+1)、config 更新等"]

        P3_1 --> P3_2_A
        P3_1 --> P3_2_B
        P3_2_C --> P3_Check
        P3_Check -- No --> P3_3
        P3_3 --> IterGuard
        IterGuard -- 否 --> P3_1
    end

    P2 --> P3_1

    %% 消息通知与人工审核流程
    Msg["消息通知"]
    P3_Check -- Yes --> Msg
    IterGuard -- 强制退出 --> Msg

    subgraph HumanWorkflow ["人工审核流程 (Human Review Workflow)"]
        direction TB
        H_Review["人工审核 (Human Review)<br><br>• 人工查看质检报告与样本<br>• 判断数据质量、方向与覆盖度<br>• 可能更新方向、规则或业务需求<br><br><b>输出：</b>human_review_i.md"]

        H_Pass["✔ 审核通过 (Yes)<br><br>• 数据质量与方向符合预期<br>• 覆盖度达到当前阶段目标<br>• 决定进入大规模生成"]

        H_Fail["✘ 审核不通过 (No)<br><br>• 方向偏差 / 质量不足 / 覆盖不够<br>• 需要调整方向或标准"]

        H_Adjust["重新调整方向 (人工校准)<br><br>• 更新 review_instruction_v(X+1).md<br>• 更新评估规则 / 业务需求 / 约束等<br><br><b>输出：</b>direction_patch_i.md"]

        H_Review --> H_Pass
        H_Review --> H_Fail
        H_Fail --> H_Adjust
    end

    Msg --> H_Review
    H_Adjust -. 回到自动修复 .-> P3_3

    %% 大规模生成与发布
    P4["4. 大规模生成 / 定版发布<br><br>• 生成大规模数据集 (如 50K ~ 500K + ...)<br>• 最终评估与验收<br>• 固定版本、PR & 发布数据集<br><br><b>输出：</b>final_dataset.jsonl"]

    H_Pass --> P4

    %% 配色（区分阶段）
    classDef prep fill:#e3f2fd,stroke:#1976d2,color:#000
    classDef autoloop fill:#e8f5e9,stroke:#388e3c,color:#000
    classDef human fill:#fff3e0,stroke:#f57c00,color:#000
    classDef repair fill:#fce4ec,stroke:#c2185b,color:#000

    class P0,P1,P2 prep
    class P3_1,P3_2_A,P3_2_B,P3_2_C,P3_Check,IterGuard autoloop
    class Msg,H_Review,H_Pass,H_Fail,H_Adjust,P4 human
    class P3_3 repair
```

显然，串行的 P0、P1、P2 使用同一个 Agent 即可。

在质检环节中：
- **A（多智能体接地评审）** 是多个工具型 Agent 分 chunk 并行，逐条做接地检验（跑沙箱单测 / 为该题写校验脚本 / 验数学答案）+ 语义评审 + 多步推理有效性；每个 chunk 输出含硬信号（接地正确性）与软信号（质量、复杂性）。
- **B（确定性脚本接地评估）** 是死脚本，做批级统计（ngram / 特征工程：完整性 / 覆盖率 / 多样性 / 去重率）、可读性，以及用固定 NLI / 探针模型做矛盾 / 逻辑一致性的语义检验——固定权重、可复现。
- **C（结果聚合与判定）** 聚合 A、B 的结果，硬信号与软信号分开，按显式可配置判定策略输出布尔结论。

其中结果聚合（C）、判断是否质检通过、修复迭代（3.3）等阶段需要使用 Agent。多样性 / 覆盖率等集合级指标只在 B（统计）或 C（聚合）产出，不放进单 chunk 的 A。

全部 Agent 都通过 api 调用 LLM，如果本地部署大模型则需要自行配置 api（即本项目不提供 vllm 等本地部署方式）。

## 实现方式
- **框架（已确认）**：Python + **Langchain 系列**。其中**核心闭环（P3）用 LangGraph 的 `StateGraph` 实现**：循环（IterGuard→P3_1）、条件分支（P3_Check）、人工中断（H_Review）分别对应 LangGraph 的条件边、`interrupt()` 与 checkpointer，不自己手写调度器。
- **LLM 接入**：全部经 API（当前用 OpenRouter，`init_chat_model(..., model_provider="openrouter")`）；不提供 vllm 等本地部署。固定 NLI/探针等小模型可本地加载，缓存到 `models/`（gitignore）。
- **可视化**：实现 webui 工作流可视化。**默认 Streamlit/Gradio 直连 pipeline**（最快出可视化）；`api/`（FastAPI）作为可选后端，仅在需要多人协作 / 长跑任务解耦时再启用，初期不铺。
- **密钥**：一律从 `.env` 读取（`load_dotenv()`），代码内禁止硬编码；提交 `.env.example` 占位模板。

## 目录结构规划

> 设计原则：① **运行时产物（数据/迭代报告）放项目根、与源码包 `src/` 分离并 gitignore**；② **优先复用 Langchain/LangGraph 原语**（消息类型、`@tool`、`create_agent`、State/条件边/checkpointer），`core/` 只留有项目语义的薄封装；③ 所有带 `_i` 的产物按 **`runs/<run_id>/iter_<i>/`** 组织，保证可复现、可断点续跑、人工审核可定位单轮上下文。

```text
CargoRush/
│
├── README.md
├── pyproject.toml                 # 依赖与打包（单一来源，弃用 requirements.txt）
├── .env.example                   # 密钥模板（可提交）；真实 .env 已 gitignore
├── .gitignore
│
├── configs/
│   ├── base.yaml
│   ├── generator.yaml
│   ├── eval.yaml                  # 含 C 的判定策略（硬阈值/软信号权重/冲突优先级）
│   ├── prompts/
│   │   ├── design_prompt.md
│   │   ├── generator_prompt.md
│   │   ├── review_prompt.md
│   │   └── repair_prompt.md
│   └── schemas/
│       ├── data_schema.json
│       ├── eval_schema.json
│       └── agent_io_schema.json
│
├── src/cargorush/                 # 可导入的 Python 包（仅源码，无运行时数据）
│   ├── core/                      # 薄封装层（不重复造 Langchain 的轮子）
│   │   ├── llm_client.py          # OpenRouter 封装 + 重试 + 成本/token 记录
│   │   └── config.py              # 配置加载（pydantic-settings + yaml）
│   │
│   ├── graph/                     # ⭐ LangGraph 装配（替代手写 orchestrator/controller）
│   │   ├── state.py               # 全局状态 TypedDict（dataset/signals/iter/run_id...）
│   │   ├── nodes.py               # 把各 pipeline/agent 包成 graph 节点
│   │   ├── edges.py               # 条件边：P3_Check、IterGuard 出口判定
│   │   └── build_graph.py         # 装配 StateGraph + checkpointer（断点续跑）
│   │
│   ├── pipelines/                 # P0-P4 各阶段业务逻辑（被 graph 节点调用）
│   │   ├── p0_context_learning.py
│   │   ├── p1_design.py
│   │   ├── p2_implementation.py
│   │   ├── p3_iterative_loop.py   # ⭐ 核心闭环（生成→质检→修复）
│   │   └── p4_scaleup_release.py
│   │
│   ├── agents/                    # 所有 LLM Agent（均基于 create_agent）
│   │   ├── context_learning_agent.py
│   │   ├── design_agent.py
│   │   ├── implementation_agent.py # 让 Agent 产出/修改生成器代码
│   │   ├── human_proxy_agent.py    # 可选：辅助人工审核
│   │   │
│   │   ├── eval_agents/
│   │   │   └── chunk_review_agent.py   # A：单一工具型 Agent，逐条接地评审
│   │   │                               #   tools: 沙箱单测/写校验脚本/验数学/检索
│   │   │                               #   (接地+语义+多步推理由它通览整条完成)
│   │   ├── aggregator_agent.py    # C 的软信号叙述性综合（仅 LLM 解读，不做判定）
│   │   └── supervisor_agent.py    # 修复策略 / stop condition 辅助
│   │
│   ├── tools/                     # @tool 定义（供 Agent 调用）
│   │   ├── sandbox_runner.py      # 跑沙箱单测
│   │   ├── checker_writer.py      # 为单题写校验脚本
│   │   └── math_verifier.py
│   │
│   ├── evaluators/                # B：纯确定性评估（死脚本，可复现）
│   │   ├── schema_checker.py
│   │   ├── ngram_stats.py
│   │   ├── diversity_metrics.py   # 集合级：多样性/覆盖率
│   │   ├── dedup_checker.py
│   │   ├── readability.py
│   │   ├── nli_checker.py         # 固定 NLI/探针模型，固定权重
│   │   └── batch_evaluator.py     # 汇总产出 rule_check_results.json
│   │
│   ├── gating/
│   │   └── quality_gate.py        # C 的确定性判定：信号→布尔（读 eval.yaml 策略）
│   │
│   ├── storage/
│   │   ├── dataset_store.py       # 数据读写抽象（指向根级 data/）
│   │   ├── run_store.py           # runs/<run_id>/iter_<i>/ 产物读写 + manifest
│   │   └── config_snapshot.py     # generator/instruction 版本快照（轻量，非 git 回退）
│   │
│   ├── notify/
│   │   └── feishu.py              # 「消息通知」：质检通过/强制退出 → 飞书 bot
│   │
│   ├── workflows/
│   │   ├── chunking.py            # dataset -> chunks
│   │   └── batching.py
│   │
│   └── utils/
│       ├── logging_utils.py
│       ├── retry.py
│       ├── hashing.py
│       ├── parallel.py            # chunk 并行执行
│       └── serialization.py
│
├── webui/                         # ⭐ 工作流可视化（默认直连 pipeline）
│   ├── app.py                     # Streamlit / Gradio entry
│   ├── pages/
│   │   ├── dashboard.py
│   │   ├── pipeline_view.py
│   │   ├── batch_view.py
│   │   ├── eval_view.py
│   │   └── debug_view.py
│   └── components/
│       ├── graph_view.py          # flowchart / DAG 可视化
│       ├── table_view.py
│       ├── sample_view.py
│       └── metrics_panel.py       # 含成本/token 用量面板
│
├── api/                           # （可选）FastAPI 后端，需要解耦/远程长跑时再启用
│   ├── main.py
│   ├── routes/
│   │   ├── pipeline.py
│   │   ├── evaluate.py
│   │   └── dataset.py
│   ├── schemas/
│   └── dependencies.py
│
├── scripts/
│   ├── run_pipeline.py            # 跑 graph（支持 --resume <run_id>）
│   ├── run_batch_generate.py
│   ├── run_eval.py
│   └── export_final_dataset.py
│
├── tests/
│   ├── test_agents.py
│   ├── test_evaluators.py
│   ├── test_graph.py
│   └── test_gating.py
│
├── docs/
│   ├── architecture.md
│   ├── design_spec.md
│   ├── evaluation_protocol.md
│   └── ui_spec.md
│
├── data/                          # 运行时数据（gitignore）：原始/批次/最终
│   ├── raw/
│   ├── batches/
│   └── final/
│
├── runs/                          # 运行/迭代产物（gitignore）⭐ 串起每轮上下文
│   └── <run_id>/
│       ├── manifest.json          # run 级配置、git sha、起止时间
│       └── iter_<i>/
│           ├── dataset_batch.jsonl
│           ├── chunk_reviews/      # A：chunk_review_*.md（硬/软信号）
│           ├── rule_check_results.json   # B
│           ├── batch_review_summary.md   # C
│           ├── generator_patch.md        # 3.3 修复记录
│           ├── human_review.md           # 人工审核
│           └── direction_patch.md        # 人工校准
│
├── experiments/                   # 实验记录（gitignore）
└── models/                        # 本地 NLI/探针模型缓存（gitignore）
```

### 相对初版的主要调整
1. **新增 `src/cargorush/graph/`**：用 LangGraph `StateGraph` 承载 P3 闭环，删去手写的 `orchestrator.py` / `iteration_controller.py` / `core/state.py`。
2. **`core/` 瘦身**：删 `agent_base.py` / `tool_registry.py` / `message_types.py`（Langchain 已提供），仅留 `llm_client.py`（含成本记录）与 `config.py`。
3. **数据出 `src/`**：`data/`、`runs/`、`experiments/`、`models/` 全部移到项目根并 gitignore；新增 `runs/<run_id>/iter_<i>/` 统一组织带 `_i` 的产物。
4. **A 收敛为单一 `chunk_review_agent`**：接地/语义/多步推理由同一 Agent 通览完成，沙箱单测、写校验脚本、验数学下沉为 `src/cargorush/tools/` 里的 `@tool`（而非三个并列 Agent，省 ~3× 调用）。
5. **C 职责拆清**：`gating/quality_gate.py` 做确定性判定（信号→布尔，读 `eval.yaml` 策略），`aggregator_agent.py` 只做软信号叙述性综合。
6. **新增 `src/cargorush/notify/feishu.py`**：承载流程图里的「消息通知」。
7. **`versioning.py` 降级为 `config_snapshot.py`**：只做配置/prompt 版本快照，避免回到已废弃的 git 回退式版本壁垒。
8. **webui 默认直连、`api/` 标记为可选**；`requirements.txt` 并入 `pyproject.toml`。
