# 项目规划：自动化数据合成与增强多智能体系统


## 初步设想的系统流程
```mermaid
flowchart TB
    %% 核心思想与标题
    subgraph Title ["LLM 驱动的数据合成器工作流（可持续迭代的闭环）"]
        direction TB
        Philosophy["核心思想：设计 ➔ 生成 ➔ 质检 ➔ 人工校准 ➔ 迭代修复 ➔ 再生成，直到质量与覆盖度满足目标"]
    end

    %% 前置准备阶段
    P0["0. 项目学习 (Context Learning)<br><br>• 学习现有项目与数据<br>• 了解基础设施与约束<br>• 总结事实、假设与经验<br><br><b>输出：</b>project_understanding.md"]
    
    P1["1. 设计阶段 (Design)<br><br>• 明确目标与数据定义<br>• 设计 schema / prompts / 策略<br>• 设计评估规则与指标<br>• 定义质检规则与标准<br><br><b>输出：</b><br>generator_design_spec.md<br>review_instruction_v*.md"]
    
    P2["2. 实现阶段 (Implementation)<br><br>• 实现生成器代码<br>• 实现 prompts / 模板<br>• 实现评估与工具函数<br>• 配置运行环境与工具链<br><br><b>输出：</b>generator_vX 代码与配置"]

    P0 --> P1 --> P2

    %% 3. 小规模生成 + 自动化质检 闭环
    subgraph P3 ["3. 小规模生成 + 自动化质检 (持续迭代循环)"]
        direction TB
        P3_1["3.1 小规模合成 (生成批次)<br><br>• 生成小批数据 (如 500 ~ 5,000 条)<br>• 输出 dataset_batch_i.jsonl<br>• 记录生成配置与元信息"]
        
        subgraph P3_2 ["3.2 自动化质检 (小规模结果评估)"]
            direction LR
            P3_2_A["A. 结果评估 (Agent Review) (并行评审)<br><br>将数据切分为多个 chunk (如 25 ~ 50 条 / chunk)<br>Agent 1, Agent 2 ... Agent N<br><br><b>每个 chunk 输出：</b><br>• chunk_review_i.md (含合规性、问题、证据、建议)<br>• False Positives (已排除)"]
            
            P3_2_B["B. 规则检查 (Deterministic Check) (确定性检查)<br><br>• Schema 校验<br>• 必填字段 / 类型 / 格式<br>• 完整性 / 覆盖率 / 多样性<br>• 逻辑一致性 / 可读性<br>• 问题识别与改进建议<br><br><b>输出：</b>rule_check_results.json"]
            
            P3_2_C["C. 结果聚合 (Aggregator)<br><br>• 合并所有 chunk 的 review 结果<br>• 关联规则检查结果<br>• 统计汇总：质量分、覆盖率、问题分布等<br>• 生成总体结论与关键问题<br><br><b>输出：</b>batch_review_summary.md (汇总报告)"]
            
            P3_2_A --> P3_2_C
            P3_2_B --> P3_2_C
        end
        
        P3_Check{"质检通过？<br>(自动化结果)"}
        
        P3_3["3.3 LLM 实施修复与调整 (自动迭代)<br><br>• 分析聚合报告中的问题根因<br>• 调整生成器代码 / prompts / 规则 / 过滤逻辑 / 采样策略等<br>• 更新评估规则 (如有必要)<br>• 记录修改内容与原因: generator_patch_i.md<br>• 产出新版本: generator_v(X+1)、instruction_v(Y+1)、config 更新等"]

        P3_1 --> P3_2
        P3_2_C --> P3_Check
        P3_Check -- No --> P3_3
        P3_3 --> P3_1
    end

    P2 --> P3_1

    %% 消息通知与人工审核流程
    Msg["消息通知"]
    P3_Check -- Yes --> Msg

    subgraph HumanWorkflow ["人工审核流程 (Human Review Workflow)"]
        direction TB
        H_Review["人工审核 (Human Review)<br><br>• 人工查看质检报告与样本<br>• 判断数据质量、方向与覆盖度<br>• 可能更新方向、规则或业务需求<br><br><b>输出：</b>human_review_i.md"]
        
        H_Pass["✔ 审核通过 (Yes)<br><br>• 数据质量与方向符合预期<br>• 覆盖度达到当前阶段目标<br>• 决定进入大规模生成"]
        
        H_Fail["✘ 审核不通过 (No)<br><br>• 方向偏差 / 质量不足 / 覆盖不够<br>• 需要调整方向或标准<br>• 更新指令 / 规则 / 策略"]
        
        H_Adjust["重新调整方向 (人工校准)<br><br>• 更新 review_instruction_v(X+1).md<br>• 更新评估规则 / 业务需求 / 约束等<br><br><b>输出：</b>direction_patch_i.md"]
        
        H_Fix["LLM 实施修复与调整 (自动迭代)<br><br>• 调整生成器 / prompts / 规则 / 策略<br>• 更新版本: generator_v(X+1)<br>• 记录修改内容: generator_patch_i.md"]
        
        H_Return["回到修复与迭代<br><br>LLM 实施修复与调整 (3.3)<br>➔ 回到小规模合成 (3.1)"]

        H_Review --> H_Pass
        H_Review --> H_Fail
        H_Fail --> H_Adjust
        H_Adjust --> H_Fix
        H_Fix --> H_Return
    end

    Msg --> H_Review
    H_Return -.-> P3_3

    %% 大规模生成与发布
    P4["4. 大规模生成 / 定版发布<br><br>• 生成大规模数据集 (如 50K ~ 500K + ...)<br>• 最终评估与验收<br>• 固定版本、PR & 发布数据集<br><br><b>输出：</b>final_dataset.jsonl"]
    
    H_Pass --> P4

    %% 底部说明信息（核心产物、关键原则、迭代节奏、图例）
    subgraph BottomInfo ["全流程补充说明与关键原则"]
        direction LR
        
        subgraph Artifacts ["核心产物 (全流程产出)"]
            direction TB
            A1["project_understanding.md (我们现在有什么)"]
            A2["generator_design_spec.md (我们准备怎么做)"]
            A3["review_instruction_v*.md (用什么标准评审)"]
            A4["dataset_batch_i.jsonl (本轮数据)"]
            A5["chunk_review_i.md (每个 chunk 评审结果)"]
            A6["rule_check_results.json (规则检查结果)"]
            A7["batch_review_summary.md (汇总报告)"]
            A8["generator_patch_i.md (修复记录)"]
            A9["direction_patch_i.md (方向调整记录)"]
            A10["generator_vX (合成器代码与配置)"]
            A11["final_dataset.jsonl (最终数据集)"]
            A12["human_review_i.md (人工审核记录)"]
        end

        subgraph Rhythm ["迭代节奏 (建议)"]
            direction TB
            R1["• 每 1 ~ 2 小时一轮迭代循环"]
            R2["• 小规模快速试错，及时校准方向"]
            R3["• 持续提升数据质量与覆盖度"]
            R4["• 直到满足质量与业务目标"]
        end

        subgraph Principles ["关键原则"]
            direction TB
            Pr1["✔ 短周期迭代：快速发现问题，及时校准方向"]
            Pr2["✔ 双重质检：Agent 语义评审 + 规则确定性检查"]
            Pr3["✔ 人机协同：LLM 自主迭代 + 人工最终把关"]
            Pr4["✔ 全程留痕：所有决策与修改可追溯"]
            Pr5["✔ 可复用 & 可扩展：模块化设计，支持规模化"]
        end

        subgraph Legend ["图例说明"]
            direction TB
            L1["➔ 流程方向"]
            L2["-.➔ 迭代回路"]
            L3["■ 前置准备 (0~2)"]
            L4["■ 自动化循环 (3)"]
            L5["■ 人工参与 (4~5)"]
            L6["■ 修复与迭代 (回到3)"]
        end
    end
```

显然，串行的P0、P1、P2使用同一个Agent即可。
在质检环节中，结果聚合阶段、判断是否质检通过阶段和“LLM 实施修复与调整自动迭代”阶段需要使用Agent。当然多Agent分chunk审查更需要多智能体。

全部Agent都通过api调用LLM，如果本地部署大模型则需要自行配置api（即本项目不提供vllm等本地部署方式）。

## 实现方式
初步认为应当使用Langchain的python实现
且认为应当实现webui的工作流可视化