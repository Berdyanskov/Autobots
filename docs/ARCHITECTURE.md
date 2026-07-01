# Autobots 架构（自动生成，勿手改）

> 由 `docs/gen_arch.py` 从代码/配置/LangGraph **确定性生成**，基于 commit `898e74d`。
> 架构变了重跑脚本，别手改本文件。

## 1. 闭环流程（P0→P1→P2→P3 质检/修复循环）

```mermaid
graph TD;
	__start__([__start__])
	p0_context_learning(p0_context_learning)
	p1_design(p1_design)
	p2_implementation(p2_implementation)
	p3_qc(p3_qc)
	p3_repair(p3_repair)
	__end__([__end__])
	__start__ --> p0_context_learning;
	p0_context_learning --> p1_design;
	p1_design -.  halt  .-> __end__;
	p1_design -.  continue  .-> p2_implementation;
	p2_implementation --> p3_qc;
	p3_qc -.  pass  .-> __end__;
	p3_qc -.  repair  .-> p3_repair;
	p3_repair -.  stop  .-> __end__;
	p3_repair -.  continue  .-> p3_qc;
```

条件边：P1 自检硬 issue → `halt` 转人工；P3 质检 `pass` → 收尾 / `repair` → 修复；
IterGuard `continue` 回质检 / `stop`（到最大迭代、连续 K 轮救不活、或质量连续 K 轮无提升）。

## 2. 模块职责

### `autobots.agents`

- **context_learning_agent.py** — ContextLearningAgent (P0) — v1.
- **design_agent.py** — DesignAgent (P1) — 设计阶段。
- **implementation_agent.py** — ImplementationAgent (P2) — 实现阶段（执行反馈型编码 agent，refine0628-p2-capability 方案 A）。

### `autobots.agents.eval_agents`

- **chunk_review_agent.py** — A：多智能体接地评审（逐条 · 并行）。

### `autobots.core`

- **agent_io.py** — Agent 输出处理通用工具：结构化输出失败时的回退抽取。
- **llm_config.py** — 统一的 agent→模型 路由加载器。
- **schemas.py** — —

### `autobots.evaluators`

- **batch_evaluator.py** — B：确定性批级接地评估（死脚本，固定权重、可复现）。

### `autobots.gating`

- **quality_gate.py** — P0/P1 产出后的【确定性自检闸】（refine0627 的 F）。

### `autobots.graph`

- **build_graph.py** — 装配 LangGraph StateGraph。
- **nodes.py** — LangGraph 节点封装。
- **state.py** — LangGraph 全局状态。

### `autobots.pipelines`

- **p3_qc.py** — P3 v1：小规模生成 + 自动化接地质检（QC 单趟：生成 → A/B/C → 判定）。

### `autobots.runtime`

- **__init__.py** — 生成器运行时助手：给 P2 产出的 generated/ 代码一个极简的"按路由名调模型"API。
- **sandbox.py** — conda 沙箱环境管理（refine0628-p2-capability 方案 B1）。

### `autobots.toolkit`

- **__init__.py** — autobots.toolkit — 通用数据合成原语（领域无关、经测试）。

## 3. 关键配置
**接地质检判定（configs/eval.yaml · eval）**

| 键 | 值 |
| --- | --- |
| `eval_batch_size` | 50 |
| `gen_batch_size` | 8 |
| `chunk_size` | 10 |
| `gen_time_base_sec` | 300 |
| `gen_time_per_record_sec` | 40 |
| `hard.grounding_pass_rate_min` | 0.8 |
| `hard.schema_valid_rate_min` | 1.0 |
| `hard.abstain_rate_max` | 0.4 |
| `batch.dedup_rate_max` | 0.2 |
| `batch.distinct_2_min` | 0.3 |
| `batch.repetition_rate_max` | 0.5 |
| `soft.quality_min_warn` | 0.5 |
| `soft.enforce_soft` | False |
| `priority` | hard_first |

**沙箱（configs/sandbox.yaml · sandbox）**

| 键 | 值 |
| --- | --- |
| `backend` | conda |
| `python` | 3.12 |
| `runtime_base` | ['python-dotenv', 'pyyaml', 'langchain-openai', 'socksio', 'pillow'] |
| `pip_index` | https://pypi.tuna.tsinghua.edu.cn/simple |
| `setup_timeout_sec` | 1200 |
| `smoke_timeout_sec` | 300 |

## 4. 通用 toolkit 原语（领域无关、经测试；agent 调用而非重造）
```
【可用原语 autobots.toolkit（经测试，优先调用、别从零重造易错逻辑）】：
  from autobots.toolkit import stream_records, image_size, denormalize_bbox, \
      build_file_index, resolve_in_index, SkipLog, write_jsonl, parallel_map, parse_vlm_json
  parallel_map(fn, items, workers=8) → 【并发】跑 fn（保序，IO密集如 VLM 必用）：N 次调用墙钟 ~N×延迟/workers，大 batch 全靠它提速（VLM 慢，串行 N 条会超时）
  stream_records(path, limit=N) → 流式取前 N 条即停（jsonl/json数组通吃，自动 Decimal→float）
  image_size(path)->(w,h)真实尺寸；denormalize_bbox(bbox,w,h)->像素框（用真实尺寸、非占位）
  build_file_index(dir, exts=('.png',)) + resolve_in_index(name, index) → 文件名↔绝对路径（键一致，避免找不到）
  SkipLog(): .guard(fn,*a) 包裹逐样本处理 / .skip('原因') / 末尾 print(.summary(), file=sys.stderr) → 别静默产0条
  write_jsonl(records, path) → 写出（Decimal 安全）
  parse_vlm_json(raw)->dict|None → 从 VLM/LLM 文本稳健抽 JSON（去```围栏/括号配平抽{...}）；失败返 None 则 skip/重试/弃权，别默认瞎判——别再自己写 markdown 剥离正则
```
