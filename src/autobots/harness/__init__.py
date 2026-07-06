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

from ..toolkit import SkipLog  # noqa: F401 —— re-export，逃生舱一处 import


def default_read_items(input_source):
    """【默认输入解析】jsonl / json 数组 → 逐条 yield item（复用 toolkit.stream_records，流式、Decimal 安全）。
    覆盖【最常见】格式。parquet / csv / 图片目录 / 嵌套 json 等【其它格式】由 agent 写自己的 read_items 覆盖
    （见 HARNESS_API）——因为"怎么解析这个输入"本身是任务专用的、不属于通用骨架。"""
    from ..toolkit import stream_records
    yield from stream_records(input_source, limit=None)


def stream_items(input_source, limit=None):
    """流式读输入 yield (index, item)（默认解析器的便捷包装，供洞内直接用）。"""
    for i, item in enumerate(default_read_items(input_source)):
        if limit is not None and i >= limit:
            break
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


load_target_schema = _load_schema   # 公开别名：逃生舱里 agent 自己建 writer 时取 schema 用


def run_generator(generate_records, *, read_items=None, base_dir=None, argv=None) -> int:
    """骨架 main（通用控制流；输入解析与单元转换都是洞、可换）。
    解析 --input/--output/--limit/--seed → 派生 schema → 【read_items 解析输入为单元流】 →
    逐单元 SkipLog.guard 调 generate_records(item)→list[dict] → SchemaConformingWriter 校验写出 → 汇总。

    两个洞（都任务专用，由 agent 填；骨架只做通用胶水）：
    - read_items(input_source)->可迭代单元：**怎么解析这个输入格式**。缺省 default_read_items（jsonl/json 数组）；
      parquet/csv/图片目录/嵌套 json 由 agent 提供自己的 read_items 覆盖（懒迭代，配合 --limit 早停）。
    - generate_records(item)->list[dict]：把一个单元变成 0+ 条【符合 target_schema】的输出。抛异常→该单元跳过+计数。

    --limit N = **产出目标**：读到写满 N 条【合格】输出即停（跳过/被拒的不算），不是"读 N 条输入"。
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
    reader = read_items or default_read_items       # 输入解析洞：缺省 jsonl/json，agent 可覆盖
    target = args.limit
    # 扫描上限：洞若【产不出】(如依赖缺/API 用错→条条跳)，别为凑 N 把整个大文件读到底→超时把诊断淹了。
    # 连续 max_dry 条没产出即判"洞坏了"、及时停，让 SkipLog 原因浮出（比一个"超时"有用得多）。
    max_dry = 500
    max_scan = target * 200 if target else 200_000
    scanned = dry = 0

    for item in reader(args.input):                 # 懒迭代
        scanned += 1
        before = writer.written
        recs = skip.guard(generate_records, item) or []
        for rec in (recs if isinstance(recs, list) else [recs]):
            writer.write(rec)
        dry = 0 if writer.written > before else dry + 1
        if target and writer.written >= target:     # 产满 N 条合格输出即停
            break
        if dry >= max_dry or scanned >= max_scan:   # 产不出→提前停，别扫到超时
            reason = f"连续{dry}条未产出" if dry >= max_dry else f"达扫描上限{max_scan}"
            print(f"[harness] 提前停：扫 {scanned} 条仅产出 {writer.written} 条（{reason}）"
                  "——生成逻辑可能坏了(依赖缺/API用错/全被跳)，见下方跳过原因。", file=sys.stderr)
            break

    writer.close()
    print(writer.summary(), file=sys.stderr)
    print(skip.summary(), file=sys.stderr)
    print(f"[harness] wrote {writer.written} records to {args.output}", file=sys.stderr)
    return writer.written


# 注入 P2 prompt 的骨架契约（能力声明，非配方）：告诉 agent 只填洞。
HARNESS_API = (
    "【生成器骨架 autobots.harness——你【只填洞函数】，不写 main/循环/写出/SkipLog/schema 校验/--limit】：\n"
    "  你的 generator.py 固定就这几行（照抄，别改）：\n"
    "    from pathlib import Path\n"
    "    from autobots.harness import run_generator\n"
    "    import generate_records as _g\n"
    "    if __name__ == '__main__':\n"
    "        run_generator(_g.generate_records, read_items=getattr(_g, 'read_items', None),\n"
    "                      base_dir=Path(__file__).parent)\n"
    "  你【只写 generate_records.py】，实现【1 个必需函数 + 1 个可选函数】：\n"
    "  ① 必需 def generate_records(item) -> list[dict]：把【一个输入单元】变成 0+ 条【符合 target_schema】的输出记录。\n"
    "  ② 可选 def read_items(input_source)：**怎么解析这个输入格式**、yield 出一个个处理单元。\n"
    "     —— 输入是 jsonl / json 数组时【不用写】(骨架默认逐条读)；输入是 parquet/csv/图片目录/嵌套 json 等时【才写它】，\n"
    "        务必【懒迭代/流式 yield】(大文件不炸、配合 --limit 早停)。\n"
    "  骨架已负责：认 --limit(=产出目标)、逐单元 try/except 跳过并计数、按 target_schema 校验后写 JSONL、随机种子、汇总。\n"
    "  **别自己写这些样板**。洞里按需调：llm_vlm/llm_text（语言）、autobots.solvers 的 detect 等（接地事实）、toolkit 原语。\n"
    "\n"
    "  【复杂控制？先想能不能塞进洞】多数“复杂”能靠【把单元定义得更丰富】化进两个洞、不必改控制流：\n"
    "   批处理→read_items yield 一个批当单元；多阶段/先建索引→read_items 里先做第一阶段再 yield；\n"
    "   配对/join→read_items yield 出一对；单元内生成→自检→重生→在 generate_records 内部循环。\n"
    "  【逃生舱·仅当真表达不了时】全局去重/类别配平/“凑够均衡才停”这类**跨样本全局控制**，run_generator 的\n"
    "   逐单元循环表达不了 → 你可【自己写 main 控制流】，但**务必用骨架这几个测过的零件**（保住桶1保证、别手写）：\n"
    "     from autobots.harness import SchemaConformingWriter, stream_items, SkipLog\n"
    "     writer=SchemaConformingWriter(out, schema); 自己的控制流里 writer.write(rec)（自动 schema 校验+拒脏）;\n"
    "     用 stream_items 流式读、SkipLog 逐条容错、末尾 writer.close()+print(summary)。\n"
    "  **默认走逐单元洞（方差最小）；只有逐单元真装不下才用逃生舱。**\n"
)
