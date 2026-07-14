# Autobots — an automated data-synthesis multi-agent system

> **Status: research prototype / archived.** An exploration of using a multi-agent system to
> *automatically develop data-synthesis pipelines*. It never reached production quality, but the
> architecture and design principles are worth sharing, so it is open-sourced as-is. The author has
> moved on to a fresh rewrite; this repo is frozen at the exploration stage.

Given a project (raw data + a sample of the desired output), Autobots tries to have a set of agents
**autonomously design and implement a data-synthesis pipeline** that produces training data in the
target format — instead of hand-writing a script per task. The goal is a *general* capability, not a
pipeline tuned to one task.

Stack: Python + [LangGraph](https://github.com/langchain-ai/langgraph) / LangChain, over any
OpenAI-compatible LLM/VLM endpoint.

## Pipeline

A LangGraph state machine runs a closed loop:

1. **P0 — Context learning.** Read the project, raw data and output sample → an understanding report.
2. **P1 — Design.** Define the `target_schema`, generation plan, QC rules and model/solver selection; a
   self-check gate halts to a human if the contract is wrong.
3. **P2 — Implementation.** An execution-feedback coding agent writes the generator (a **fixed skeleton plus
   one hole**, see below), smoke-tested in a conda sandbox.
4. **P3 — Grounding QC.** *A* per-record grounding review by a reviewer VLM; *B* deterministic batch stats
   (schema/dedup/diversity); *C* aggregation into a pass/fail verdict.
5. **Repair loop + IterGuard.** On failure, repair from the best iteration (keep-best); "can't run" and "low
   quality" get separate budgets; stop early on no improvement. An optional `--human-review` gate pauses via
   `interrupt()` and resumes from a SQLite checkpoint (approve / back to repair / back to redesign).

## Key design principles

1. **The "three-box" generality boundary** — the red line against degenerating into a single-task pipeline:
   **① general principles** in agent prompts; **② task facts** derived deterministically (`--input-source`
   pins the input, `--target-example` derives the `target_schema`), never LLM-guessed; **③ task techniques**
   in a tested toolkit / per-domain operators. Task-specific choices (which model, which dirs) live in
   config/menus, never hard-coded into framework prompts.
2. **Deterministic contracts over LLM guessing** — input/output structure is derived from ground-truth
   files, bypassing P0/P1 non-determinism.
3. **"Skeleton + hole" generators** (`autobots.harness`) — every synthesis task shares one control flow
   (read → per unit produce ≥0 records → schema-validate on write → skip-and-count on error → summarize), so
   the skeleton is fixed and tested; the agent fills only two holes: `read_items` (parse the input; has a
   default) and `generate_records` (one unit → records). This structurally removes a whole class of
   mechanical errors.
4. **Hybrid solvers** (`autobots.solvers`) — grounded facts (coordinates, boxes, text) come from specialized
   models / classical algorithms; the LLM/VLM only phrases them. Includes an env probe (auto GPU/CPU), a
   local model registry with capability cards, and a detector adapter (GroundingDINO).

## Repository layout

```
src/autobots/
  graph/      LangGraph assembly: build_graph, nodes (+ conditional edges), state
  agents/     P0 context_learning / P1 design / P2 implementation (+ eval_agents: P3-A review)
  pipelines/  p3_qc: one QC pass (generate → A/B/C → verdict)
  evaluators/ batch_evaluator: P3-B deterministic batch stats
  gating/     quality_gate: per-stage self-check gates + P3-C aggregation
  runtime/    generator runtime (llm_text/llm_vlm) + sandbox (conda/venv)
  harness/    the "skeleton + hole" generator scaffold
  recipes/    per-domain composition operators (chat-QA assembly / coord regularization) — opt-in
  solvers/    solver capability surface: env probe / registry menu / detect adapter
  toolkit/    domain-agnostic synthesis primitives (streaming IO, concurrency, safe-skip, ...)
  core/       schemas (data contracts), llm_config (model routing), agent_io
configs/      models.yaml, eval.yaml, sandbox.yaml, models_local.yaml
tests/        deterministic unit tests (offline, no API cost)
```

## Install & run

Python 3.12; an environment with langgraph/langchain installed.

```bash
pip install langgraph langchain langchain-openai pyyaml python-dotenv socksio jsonschema ijson pillow

cp .env.example .env          # fill the ${...} vars referenced by configs/models.yaml (keys stay out of git)

export PYTHONPATH=src
python -m autobots.graph.build_graph --p3-loop --max-iter 8 \
  <project_root>/ \
  --data-root <read-only data root outside the project> \
  --input-source <explicit input file to pin> \
  --target-example <output sample jsonl; target_schema is derived from it>
```

Stage flags: `--p1` / `--p2` / `--p3` / `--p3-loop`; `--human-review` enables the human gate.
Run the tests with `export PYTHONPATH=src && for t in tests/test_*.py; do python "$t"; done`.

## Status, limitations, lessons

Validated on two cases: synthesizing GUI-grounding QA from OS-Atlas (converges to clean, well-grounded
data), and synthesizing spatial-referring point QA from image+caption (harder, used as a stress test).
The main takeaways:

- The **skeleton + hole** design removes a whole class of mechanical errors, but **semantic pipeline
  mistakes** (which phrase to detect, whether the question type fits the answer) it cannot fix — those need
  the QC feedback wired more tightly into the coding loop.
- **Prompt wording is unreliable against a high-variance generator.** Physical isolation, deterministic
  contracts and structural constraints beat "asking nicely in the prompt".
- **Grounded ≠ useful for training.** A 100%-grounded but trivial sample is useless; this project only has a
  grounding gate and lacks a downstream-utility / difficulty dimension.
- Using a **VLM as the grounding judge has a credibility ceiling** (both false positives and negatives);
  verifying facts with deterministic tools is the higher-leverage direction.

## License

MIT — see `LICENSE`. Research prototype, provided **as-is**, not production-ready.
