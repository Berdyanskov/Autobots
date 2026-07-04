"""autobots.harness —— 通用生成器骨架（refine0704-harness.md 的"骨架+洞"）。

任何数据合成生成器的控制流骨架都一样：读输入 → 逐条处理 → 每条产 ≥0 条输出 → 按 target_schema
校验后写 JSONL → 逐条容错跳过 → 汇总。**骨架固定（通用、测过），agent 只填一个洞函数**
`generate_records(item) -> list[dict]`。骨架挪走了那些反复写错的样板（SkipLog/流式/写出/schema 校验/
--limit 语义），结构上不可能再犯桶 1 机械错。

用法（P2 产出的 generator.py 就这几行）：
    from pathlib import Path
    from autobots.harness import run_generator
    from generate_records import generate_records   # agent 写的唯一文件
    if __name__ == "__main__":
        run_generator(generate_records, base_dir=Path(__file__).parent)

洞的边界 = 通用性边界（refine0704 §4）：骨架管"怎么跑一个合成器"（通用），不碰"这个任务怎么解"
（用哪个工具/怎么接/prompt——留给洞内的 generate_records，agent 自由）。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


def stream_items(input_source, limit=None):
    """流式读输入，yield (index, item)。复用 toolkit.stream_records（jsonl / json 数组通吃、
    Decimal 安全、取前 N 即停）。大文件不炸内存。"""
    from ..toolkit import stream_records
    for i, item in enumerate(stream_records(input_source, limit=limit)):
        yield i, item


class SchemaConformingWriter:
    """逐条按 target_schema.json_schema 校验后写 JSONL；不合格【拒写 + 计数 + 记原因】，脏记录不进产物。
    只做【schema 层符合性】（字段 / 类型 / 必填）——这是【通用】的；**字段内的值约定**（如答案字符串是
    `[(x,y)]` 还是 `x=0.5`）schema 管不到、也不在此管（那是任务专用，留洞内 + example few-shot + QC 反馈）。"""

    def __init__(self, path, json_schema=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8")
        self.schema = json_schema or None
        self.written = 0
        self.rejected = 0
        self.reasons: Counter = Counter()
        self._validate = self._make_validator(self.schema)

    @staticmethod
    def _make_validator(schema):
        if not schema:
            return None
        try:
            import jsonschema
            v = jsonschema.Draft7Validator(schema)

            def _val(rec):
                errs = sorted(v.iter_errors(rec), key=lambda e: list(e.path))
                return (True, "") if not errs else (False, str(errs[0].message)[:80])
            return _val
        except Exception:  # noqa: BLE001 —— jsonschema 不可用则退化到"必填键"检查
            required = list(schema.get("required") or list(schema.get("properties", {})))

            def _val(rec):
                miss = [k for k in required if k not in rec]
                return (True, "") if not miss else (False, f"缺字段 {miss}")
            return _val

    def write(self, rec) -> bool:
        if not isinstance(rec, dict):
            self.rejected += 1
            self.reasons[f"非dict({type(rec).__name__})"] += 1
            return False
        if self._validate:
            ok, why = self._validate(rec)
            if not ok:
                self.rejected += 1
                self.reasons[why] += 1
                return False
        self._f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        self.written += 1
        return True

    def summary(self) -> str:
        top = "，".join(f"{k}×{n}" for k, n in self.reasons.most_common(3))
        return (f"[Writer] 写出 {self.written} 条，拒 {self.rejected} 条(schema不符)"
                + (f"：{top}" if top else ""))

    def close(self):
        self._f.close()


def _load_schema(base_dir):
    """骨架从 generated/target_schema.json 读 target_schema 的 json_schema（框架在 P2 setup 时写入）。
    没有则不校验（writer 直接写）——保持 harness 独立可测。"""
    if not base_dir:
        return None
    p = Path(base_dir) / "target_schema.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def run_generator(generate_records, *, base_dir=None, argv=None) -> int:
    """骨架 main。解析 --input/--output/--limit/--seed → 派生 schema → 流式读 →
    逐条 SkipLog.guard 调 generate_records(item)→list[dict] → SchemaConformingWriter 校验写出 → 汇总。

    - generate_records：agent 写的唯一洞函数。吃一条输入 item、返回 0 或多条【符合 target_schema】的输出记录。
      抛异常 → 该条跳过 + 计数，不崩整批。
    - --limit N = **产出目标**：流式读到写满 N 条【合格】输出即停（跳过的不算），不是"读 N 条输入"。
    """
    from ..toolkit import SkipLog
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    random.seed(args.seed)                          # 洞内可用 random（如图文顺序各半），可复现
    schema = _load_schema(base_dir)
    writer = SchemaConformingWriter(args.output, schema)
    skip = SkipLog()
    target = args.limit

    for _i, item in stream_items(args.input, limit=None):   # 不限输入条数；靠产出目标停
        recs = skip.guard(generate_records, item) or []
        for rec in (recs if isinstance(recs, list) else [recs]):
            writer.write(rec)
        if target and writer.written >= target:     # 产满 N 条合格输出即停
            break

    writer.close()
    print(writer.summary(), file=sys.stderr)
    print(skip.summary(), file=sys.stderr)
    print(f"[harness] wrote {writer.written} records to {args.output}", file=sys.stderr)
    return writer.written


# 注入 P2 prompt 的骨架契约（能力声明，非配方）：告诉 agent 只写 generate_records。
HARNESS_API = (
    "【生成器骨架 autobots.harness——你【只写洞函数 generate_records】，不写 main/循环/读写/SkipLog/schema 校验】：\n"
    "  你的 generator.py 固定就这几行（照抄，别改）：\n"
    "    from pathlib import Path\n"
    "    from autobots.harness import run_generator\n"
    "    from generate_records import generate_records\n"
    "    if __name__ == '__main__':\n"
    "        run_generator(generate_records, base_dir=Path(__file__).parent)\n"
    "  你【只写 generate_records.py】，实现一个函数：\n"
    "    def generate_records(item: dict) -> list[dict]:\n"
    "        '''item = 输入源的一条记录；返回 0 或多条【符合 target_schema】的输出记录。'''\n"
    "  骨架已负责：流式读输入、--limit(=产出目标)、逐条 try/except 跳过并计数、按 target_schema 校验后写 JSONL、汇总。\n"
    "  **别自己写这些样板**。洞里按需调：llm_vlm/llm_text（语言）、autobots.solvers 的 detect 等（接地事实）、toolkit 原语。\n"
)
