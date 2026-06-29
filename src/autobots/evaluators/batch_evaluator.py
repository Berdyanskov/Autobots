"""B：确定性批级接地评估（死脚本，固定权重、可复现）。

只做轻量、零下载的确定性指标：schema 合法率、去重率、ngram 多样性（distinct-1/2）、
可读性（长度/单条重复度）。固定 NLI/探针模型的语义一致性检验留作后续（需本地模型）。
集合级指标（多样性/覆盖）只在这里（B）算，不放进逐条的 A。
"""

from __future__ import annotations

import json
import re

from ..core.schemas import BatchStats

_WORD = re.compile(r"\w+", re.UNICODE)


def record_text(rec) -> str:
    """从一条记录抽取用于统计的文本。优先 messages 的各 content，退回整条 JSON 串。"""
    if isinstance(rec, dict) and isinstance(rec.get("messages"), list):
        parts = []
        for m in rec["messages"]:
            if isinstance(m, dict):
                c = m.get("content")
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):  # 多模态 content
                    parts += [seg.get("text", "") for seg in c if isinstance(seg, dict)]
        if parts:
            return "\n".join(parts)
    return json.dumps(rec, ensure_ascii=False)


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _distinct_n(all_tokens_per_rec: list[list[str]], n: int) -> float:
    total, seen = 0, set()
    for toks in all_tokens_per_rec:
        for i in range(len(toks) - n + 1):
            g = tuple(toks[i:i + n])
            seen.add(g)
            total += 1
    return (len(seen) / total) if total else 1.0


def _repetition_rate(toks: list[str]) -> float:
    """单条内重复度 = 1 - 去重 token 占比（无 token 记 0）。"""
    return (1.0 - len(set(toks)) / len(toks)) if toks else 0.0


def evaluate_batch(records: list, json_schema: dict | None = None) -> BatchStats:
    total = len(records)
    if total == 0:
        return BatchStats(total=0, schema_valid_rate=0.0, issues=["批次为空"])

    issues: list[str] = []

    # schema 合法率
    valid = total
    if json_schema:
        try:
            import jsonschema
            valid = 0
            for r in records:
                try:
                    jsonschema.validate(r, json_schema)
                    valid += 1
                except jsonschema.exceptions.ValidationError:
                    pass
        except Exception:  # noqa: BLE001
            issues.append("json_schema 非法或校验不可用，schema 合法率按 1.0 计")
            valid = total

    texts = [record_text(r) for r in records]
    toks_per = [_tokens(t) for t in texts]

    # 去重率（按归一化文本精确去重）
    norm = [re.sub(r"\s+", " ", t.strip().lower()) for t in texts]
    dedup_rate = 1.0 - (len(set(norm)) / total)

    stats = BatchStats(
        total=total,
        schema_valid=valid,
        schema_valid_rate=valid / total,
        dedup_rate=dedup_rate,
        distinct_1=_distinct_n(toks_per, 1),
        distinct_2=_distinct_n(toks_per, 2),
        avg_len=sum(len(t) for t in texts) / total,
        repetition_rate=sum(_repetition_rate(t) for t in toks_per) / total,
        issues=issues,
    )
    return stats
