# 项目规划：自动化数据合成与增强多智能体系统


## 初步设想的系统流程
```mermaid
graph TD
    %% 阶段 0 到 2
    P0[0. 项目学习 Context Learning] -->|输出 project_understanding.md| P1[1. 设计阶段 Design]
    P1 -->|输出 generator_design_spec.md, review_instruction_v*.md| P2[2. 实现阶段 Implementation]
    P2 -->|输出 generator_vX 代码与配置| P3_1[3.1 小规模合成]

    %% 阶段 3 内部循环
    subgraph Stage3 [3. 小规模生成 + 自动化质检 持续迭代循环]
        P3_1 -->|输出 dataset_batch_i.jsonl| P3_2[3.2 自动化质检 小规模结果评估]
        P3_2 --> P3_2_A[A. 结果评估 Agent Review]
        P3_2 --> P3_2_B[B. 规则检查 Deterministic Check]
        P3_2 --> P3_2_C[C. 结果聚合 Aggregator]
        P3_2_A -->|每个 chunk 输出 chunk_review_i.md| P3_2_C
        P3_2_B -->|输出 rule_check_results.json| P3_2_C
        P3_2_C -->|输出 batch_review_summary.md| COND_QC{质检通过? 自动化结果}
        
        COND_QC -->|No| P3_3[3.3 LLM 实施修复与调整 自动迭代]
        P3_3 -->|产生新版本 generator_v X+1| P3_1
    end

    %% 质检通过后的分支
    COND_QC -->|Yes / 消息通知| Human_Workflow{人工审核流程 Human Review Workflow}
    
    %% 人工审核分支
    Human_Workflow -->|审核通过 Yes| P4[4. 大规模生成 / 定版发布]
    Human_Workflow -->|审核不通过 No| P_Realign[重新调整方向 人工校准]
    
    P_Realign -->|输出 direction_patch_i.md| P_LLM_Fix[LLM 实施修复与调整 自动迭代]
    P_LLM_Fix -->|回到修复与迭代| P3_3
    P4 -->|最终数据交付| OUT[final_dataset.jsonl]
```

显然，串行的P0、P1、P2使用同一个Agent即可。
在质检环节中，结果聚合阶段、判断是否质检通过阶段和“LLM 实施修复与调整自动迭代”阶段需要使用Agent。当然多Agent分chunk审查更需要多智能体。

全部Agent都通过api调用LLM，如果本地部署大模型则需要自行配置api（即本项目不提供vllm等本地部署方式）。

## 实现方式
初步认为应当使用Langchain的python实现
且认为应当实现webui的工作流可视化