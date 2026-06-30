"""P3 接地质检的确定性测试（B 批级统计 + C 聚合判定 + 图编译）—— 不联网。

    python tests/test_p3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autobots.core.schemas import BatchStats, GroundingReview  # noqa: E402
from autobots.evaluators.batch_evaluator import evaluate_batch, record_text  # noqa: E402
from autobots.gating.quality_gate import aggregate_and_judge  # noqa: E402


def _rec(q, a, img="x.png"):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            "images": [img], "videos": []}


SCHEMA = {"type": "object", "properties": {"messages": {"type": "array"}, "images": {"type": "array"}},
          "required": ["messages", "images"]}


def test_record_text_extracts_messages():
    t = record_text(_rec("问题A", "答案B"))
    assert "问题A" in t and "答案B" in t


def test_evaluate_batch_basic_stats():
    recs = [_rec(f"描述 box {i}", f"这是按钮 number {i} 的清晰描述") for i in range(5)]
    s = evaluate_batch(recs, SCHEMA)
    assert s.total == 5 and s.schema_valid == 5 and s.schema_valid_rate == 1.0
    assert s.dedup_rate == 0.0          # 全不同
    assert 0.0 < s.distinct_2 <= 1.0
    assert s.avg_len > 0


def test_evaluate_batch_detects_dupes():
    recs = [_rec("一样的问题", "一样的答案") for _ in range(4)]
    s = evaluate_batch(recs, SCHEMA)
    assert s.dedup_rate == 0.75         # 4 条仅 1 种 -> 3/4 重复


def test_evaluate_batch_schema_invalid():
    recs = [_rec("q", "a"), {"images": []}]   # 第二条缺 messages
    s = evaluate_batch(recs, SCHEMA)
    assert s.schema_valid == 1 and s.schema_valid_rate == 0.5


def _reviews(n_grounded, n_total, quality=0.8):
    return [GroundingReview(index=i, grounded=(i < n_grounded), quality=quality)
            for i in range(n_total)]


def _good_stats():
    return BatchStats(total=10, schema_valid=10, schema_valid_rate=1.0, dedup_rate=0.0,
                      distinct_1=0.9, distinct_2=0.8, avg_len=120, repetition_rate=0.1)


def test_aggregate_pass():
    v = aggregate_and_judge(_reviews(10, 10), _good_stats())
    assert v.passed is True and not v.hard_failures
    assert v.grounding_pass_rate == 1.0


def test_aggregate_hard_fail_low_grounding():
    v = aggregate_and_judge(_reviews(5, 10), _good_stats())   # 50% < 80%
    assert v.passed is False
    assert any("接地通过率" in h for h in v.hard_failures)


def test_aggregate_abstain_excluded_from_denominator():
    # 10 条：8 grounded、2 弃权 → 接地率应为 8/8=100%（弃权移出分母），不是 8/10=80%
    revs = [GroundingReview(index=i, grounded=True) for i in range(8)]
    revs += [GroundingReview(index=i, grounded=False, abstained=True) for i in (8, 9)]
    v = aggregate_and_judge(revs, _good_stats())
    assert abs(v.grounding_pass_rate - 1.0) < 1e-9   # 8/8，弃权不计 fail
    assert abs(v.abstain_rate - 0.2) < 1e-9
    assert v.passed is True


def test_prose_verdict_fallback():
    from autobots.agents.eval_agents.chunk_review_agent import _prose_verdict
    assert _prose_verdict("答案答非所问，未描述该元素") is False
    assert _prose_verdict("该答案准确描述了框内按钮，完全一致") is True
    assert _prose_verdict("这是一段没有判定信号的文字") is None


def test_aggregate_hard_fail_dupes():
    s = _good_stats()
    s.dedup_rate = 0.5                                        # > 0.2 上限
    v = aggregate_and_judge(_reviews(10, 10), s)
    assert v.passed is False and any("重复率" in h for h in v.hard_failures)


def test_verdict_markdown_renders():
    v = aggregate_and_judge(_reviews(9, 10), _good_stats())
    md = v.to_markdown()
    assert "接地通过率" in md and "批级统计" in md


def test_p3_graph_compiles():
    from autobots.graph.build_graph import build_p0_p1_p2_p3_graph
    assert build_p0_p1_p2_p3_graph() is not None


def test_iterguard_early_stop_on_no_improvement():
    from autobots.graph.nodes import iterguard_edge
    base = {"max_iterations": 8}
    # best=iter1，已质检到 iter3（连续2轮没超过 best）→ 早停
    s1 = {**base, "iteration": 3, "p3_history": [{"iteration": i} for i in range(4)], "p3_best": {"iteration": 1}}
    assert iterguard_edge(s1) == "stop"
    # best 就是最新质检轮 → 继续
    s2 = {**base, "iteration": 2, "p3_history": [{"iteration": i} for i in range(3)], "p3_best": {"iteration": 2}}
    assert iterguard_edge(s2) == "continue"
    # 到最大迭代 → 停
    assert iterguard_edge({"iteration": 8, "max_iterations": 8}) == "stop"


def test_ledger_records_change_and_fails():
    from autobots.graph.nodes import _history_entry, ledger_text
    e = _history_entry({"last_repair_change": "改用 SkipLog 诊断跳过"}, 1,
                       {"passed": False, "grounding_pass_rate": 0.55, "hard_failures": ["distinct-2 0.18 < 0.3"]})
    assert e["change"] == "改用 SkipLog 诊断跳过" and e["grounding"] == 0.55 and e["fails"]
    txt = ledger_text([e])
    assert "iter1" in txt and "SkipLog" in txt and "distinct" in txt
    # iter0 无 last_repair_change → "P2 初版"
    assert _history_entry({}, 0, {"passed": False})["change"] == "P2 初版"


def test_p1_gate_edge_halts_on_hard_issue():
    from autobots.graph.nodes import p1_gate_edge
    assert p1_gate_edge({"p1_gate": {"ok": False, "issues": ["target==raw"]}}) == "halt"
    assert p1_gate_edge({"p1_gate": {"ok": True}}) == "continue"
    assert p1_gate_edge({}) == "continue"  # 缺省不拦


def test_p3_loop_graph_and_edges():
    from autobots.graph.build_graph import build_p0_p1_p2_p3loop_graph
    from autobots.graph.nodes import iterguard_edge, p3_check_edge
    assert build_p0_p1_p2_p3loop_graph() is not None
    assert p3_check_edge({"p3_verdict": {"passed": True}}) == "pass"
    assert p3_check_edge({"p3_verdict": {"passed": False}}) == "repair"
    assert iterguard_edge({"iteration": 1, "max_iterations": 3}) == "continue"
    assert iterguard_edge({"iteration": 3, "max_iterations": 3}) == "stop"


def test_keep_best_scoring_and_update():
    from autobots.graph.nodes import _update_best, _verdict_score
    passed = {"passed": True, "grounding_pass_rate": 0.83, "hard_failures": [], "stats": {"total": 50}}
    near = {"passed": False, "grounding_pass_rate": 0.83, "hard_failures": ["重复度超标"], "stats": {"total": 50}}
    timeout = {"passed": False, "grounding_pass_rate": 0.0, "hard_failures": ["试跑超时"], "stats": None}
    assert _verdict_score(passed) > _verdict_score(near) > _verdict_score(timeout)
    # 【核心修复】真实 60% 批次必须 > 啥也没产的超时空批（哪怕后者硬失败更少）
    real60 = {"passed": False, "grounding_pass_rate": 0.6,
              "hard_failures": ["接地", "distinct", "重复度"], "stats": {"total": 50}}
    skip = {"passed": False, "grounding_pass_rate": 0.0, "hard_failures": ["未过验收闸"], "stats": None}
    assert _verdict_score(real60) > _verdict_score(skip)
    # near(iter0) 保留为 best；timeout(iter1) 不该取代它
    b0 = _update_best({}, 0, near)
    assert b0["iteration"] == 0
    b1 = _update_best({"p3_best": b0}, 1, timeout)
    assert b1["iteration"] == 0  # 空批不顶替真实最佳
    b2 = _update_best({"p3_best": b1}, 2, passed)
    assert b2["iteration"] == 2  # 通过的才顶替


def test_build_failure_report():
    import json
    import os
    import tempfile
    from autobots.pipelines.p3_qc import build_failure_report
    d = tempfile.mkdtemp()
    os.makedirs(d + "/chunk_reviews")
    json.dump({"chunk_id": 0, "reviews": [
        {"index": 1, "grounded": False, "reason": "答非所问，仅答 Yes"},
        {"index": 0, "grounded": True, "reason": "ok"}]},
        open(d + "/chunk_reviews/chunk_review_0.json", "w"))
    r = build_failure_report(d, {"hard_failures": ["接地率 50% < 80%"], "soft_warnings": ["质量低"]})
    assert "接地率" in r and "答非所问" in r and "质量低" in r
    assert "ok" not in r  # grounded=True 的不进报告


def test_batch_evidence_actionable():
    from autobots.evaluators.batch_evaluator import batch_evidence
    recs = [_rec("q", "button button button red red the the the the"),
            _rec("q", "button button button red red the the the the")]
    ev = batch_evidence(recs)
    assert ev["repetition"] and "重复度" in ev["repetition"][0]      # 指出最重复样本
    assert any("button" in d for d in ev["diversity"])               # 指出复现词组
    assert ev["dedup"] and "内容相同" in ev["dedup"][0]               # 指出重复记录


def test_failure_report_includes_batch_evidence():
    import json
    import os
    import tempfile
    from autobots.pipelines.p3_qc import build_failure_report
    d = tempfile.mkdtemp()
    with open(d + "/dataset_batch.jsonl", "w") as f:
        for _ in range(3):
            f.write(json.dumps(_rec("q", "the the the the button button button")) + "\n")
    os.makedirs(d + "/chunk_reviews")
    # 硬信号含"单条重复度" → 报告应附重复证据（哪条/哪些词）
    r = build_failure_report(d, {"hard_failures": ["单条重复度 0.6 > 上限 0.5"], "soft_warnings": []})
    assert "具体证据" in r and ("重复度" in r and "高频重复词" in r)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
