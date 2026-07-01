"""autobots.toolkit — 通用数据合成原语（领域无关、经测试）。

生成器代码 import 调用这些【验证过的】building blocks，而不是每轮从零重推易错逻辑
（流式读大文件 / 坐标换算 / 文件名→路径解析 / 安全跳过并诊断 / Decimal 安全写出）。
refine0630 §6.2 + 统一原则：最大化"有接地的杠杆"，最小化"从零推导"。

重依赖（ijson / PIL）一律【惰性 import】——`import autobots.toolkit` 在缺这些库的环境也能成功，
只有真调到对应函数时才需要该库（由生成器 requirements.txt 声明、框架装进沙箱）。

这里只放【领域无关】原语；真正不可约的领域件（如"在截图上画红框"）放按域扩展包（autobots.toolkit.<domain>），
由 DataProfile 探测到任务类型时才挂载，不进通用路径。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

_CACHE_DIR = Path(os.environ.get("AUTOBOTS_CACHE_DIR", "/tmp/autobots_cache"))


def parallel_map(fn, items, workers: int = 8):
    """并发对 items 跑 fn（线程池，适合 VLM/网络等【IO 密集】；保持输入顺序）。
    把 N 次 VLM 调用的墙钟从 N×延迟 降到 ~N×延迟/workers——大 batch 的关键提速。
    某项抛异常 → 该位置结果为 None（不崩整批；调用方可 `[r for r in res if r is not None]` 过滤）。"""
    from concurrent.futures import ThreadPoolExecutor
    items = list(items)
    if not items:
        return []

    def _safe(x):
        try:
            return fn(x)
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        return list(ex.map(_safe, items))


def _to_native(o):
    """递归把 Decimal 转 float（ijson 解析数字成 Decimal，json.dumps 不了）。"""
    import decimal
    if isinstance(o, decimal.Decimal):
        return float(o)
    if isinstance(o, dict):
        return {k: _to_native(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_to_native(v) for v in o]
    return o


def stream_records(path, limit=None):
    """流式产出 jsonl 或 json 数组文件的记录，最多 limit 条【即停】。
    不全量进内存、不为采样扫全文件；数字统一转原生 float（避开 Decimal 序列化坑）。
    用法：`for rec in stream_records(p, limit=50): ...`"""
    path = str(path)
    n = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        head = f.read(1)
    if head != "[":  # jsonl：逐行（stdlib 天然惰性）
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield rec
                n += 1
                if limit and n >= limit:
                    return
        return
    # json 数组：优先 ijson 流式（大文件必需）
    try:
        import ijson
        with open(path, "rb") as f:
            for obj in ijson.items(f, "item"):
                yield _to_native(obj)
                n += 1
                if limit and n >= limit:
                    return
        return
    except ImportError:
        pass
    # 兜底：json.load（非流式，仅小文件可接受）
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for obj in (data if isinstance(data, list) else [data]):
        yield obj
        n += 1
        if limit and n >= limit:
            return


def image_size(path):
    """读真实图像尺寸 (宽, 高)。需 pillow（惰性 import）。
    ——反归一化坐标【必须】用真实尺寸，别用 1000×1000 之类占位。"""
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


def denormalize_bbox(bbox, width, height):
    """归一化 bbox [x1,y1,x2,y2]∈[0,1] → 像素 [x1,y1,x2,y2]（按【真实】width,height）。
    若已是像素坐标(任一>1)则原样取整返回。"""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
        return [round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)]
    return [round(x1), round(y1), round(x2), round(y2)]


def _index_cache_path(directory, ex) -> Path:
    key = hashlib.sha256((os.path.abspath(str(directory)) + "|" + str(ex)).encode()).hexdigest()[:16]
    return _CACHE_DIR / f"fileindex_{key}.json"


def build_file_index(directory, exts=None, cache: bool = True):
    """一次性建 {完整文件名: 绝对路径} 索引（os.scandir）。键用【完整文件名】，与 resolve_in_index 查找端一致——
    避免"建索引用 stem、查找用全名"导致【图存在却 not found】。
    cache=True：把索引缓存到盘（按目录+exts，目录 mtime 不变则复用），跨迭代/跨 run 省掉海量 scandir（D5）。"""
    ex = tuple(e.lower() for e in exts) if exts else None
    # 盘缓存命中（目录 mtime 一致）→ 直接返回，省 scandir
    if cache:
        cp = _index_cache_path(directory, ex)
        try:
            if cp.exists():
                blob = json.loads(cp.read_text(encoding="utf-8"))
                if blob.get("mtime") == os.stat(directory).st_mtime:
                    return blob["index"]
        except (OSError, json.JSONDecodeError, KeyError):
            pass
    index: dict[str, str] = {}
    try:
        with os.scandir(directory) as it:
            for e in it:
                if e.is_file() and (ex is None or e.name.lower().endswith(ex)):
                    index[e.name] = os.path.abspath(e.path)
    except (FileNotFoundError, NotADirectoryError):
        return index
    if cache:
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _index_cache_path(directory, ex).write_text(
                json.dumps({"mtime": os.stat(directory).st_mtime, "index": index}), encoding="utf-8")
        except OSError:
            pass
    return index


def resolve_in_index(filename, index):
    """按【完整文件名】在索引里查绝对路径；再退基名。查不到返回 None（让调用方记录"图真缺"而非静默）。"""
    return index.get(filename) or index.get(os.path.basename(str(filename)))


class SkipLog:
    """安全跳过并【诊断】：逐样本处理时收集"跳了多少、为什么"，别静默产 0 条。
    末尾把 summary() 打到 stderr，框架会把它透给修复 agent（refine0630 §4：0 条要说为什么）。

    用法：
        sl = SkipLog()
        for rec in stream_records(p, limit=N):
            img = resolve_in_index(rec['img_filename'], index)
            if img is None:
                sl.skip("image not found"); continue
            out = sl.guard(process_one, rec, img)   # process_one 抛异常会被记原因
            if out is not None: results.append(out)
        print(sl.summary(), file=sys.stderr)
    """

    def __init__(self):
        self.kept = 0
        self.reasons: dict[str, int] = {}

    def guard(self, fn, *args, **kwargs):
        """跑 fn：成功 kept+1 返回结果；异常记下原因、返回 None。"""
        try:
            r = fn(*args, **kwargs)
            self.kept += 1
            return r
        except Exception as e:  # noqa: BLE001 —— 逐样本鲁棒，单条坏不崩整批
            key = f"{type(e).__name__}: {str(e)[:80]}"
            self.reasons[key] = self.reasons.get(key, 0) + 1
            return None

    def skip(self, reason: str):
        """显式记一次跳过（如"image not found"）。"""
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def summary(self) -> str:
        if not self.reasons:
            return f"[SkipLog] kept={self.kept}, 无跳过"
        top = sorted(self.reasons.items(), key=lambda kv: -kv[1])[:6]
        return (f"[SkipLog] kept={self.kept}, 跳过 {sum(self.reasons.values())} 条，主要原因: "
                + "; ".join(f"{k}×{v}" for k, v in top))


def write_jsonl(records, path) -> int:
    """把记录逐条写成 jsonl（default=float 避开 Decimal 序列化报错）。返回写出条数。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            n += 1
    return n


def _first_balanced_object(s: str) -> str:
    """抽出第一个括号配平的 {...} 子串（忽略字符串内/转义的花括号）；找不到返回空串。"""
    start = s.find("{")
    if start < 0:
        return ""
    depth = 0
    in_str = esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return ""


def parse_vlm_json(raw):
    """从 VLM/LLM 文本里稳健抽出一个 JSON 对象（dict）。

    VLM 常在 JSON 外裹 ```json``` 围栏、或前后加散文/编号推理，直接 json.loads 会崩。
    策略：① 去 markdown 围栏后整体试 loads；② 失败则用括号配平抽出第一个平衡的 {...} 再 loads。
    全失败返回 None——调用方据此 skip/重试/弃权（别默认瞎判 False，refine0701）。"""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s).strip()
    for cand in (s, _first_balanced_object(s)):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


# 给 impl agent 的【薄 API 清单】——注入 prompt，让它知道有这些经测试的原语、写出调用它们的代码。
# 这是【能力声明】（通用），不是"该画框/该过滤"之类的任务配方。
TOOLKIT_API = (
    "【可用原语 autobots.toolkit（经测试，优先调用、别从零重造易错逻辑）】：\n"
    "  from autobots.toolkit import stream_records, image_size, denormalize_bbox, \\\n"
    "      build_file_index, resolve_in_index, SkipLog, write_jsonl, parallel_map, parse_vlm_json\n"
    "  parallel_map(fn, items, workers=8) → 【并发】跑 fn（保序，IO密集如 VLM 必用）：N 次调用墙钟 ~N×延迟/workers，"
    "大 batch 全靠它提速（VLM 慢，串行 N 条会超时）\n"
    "  stream_records(path, limit=N) → 流式取前 N 条即停（jsonl/json数组通吃，自动 Decimal→float）\n"
    "  image_size(path)->(w,h)真实尺寸；denormalize_bbox(bbox,w,h)->像素框（用真实尺寸、非占位）\n"
    "  build_file_index(dir, exts=('.png',)) + resolve_in_index(name, index) → 文件名↔绝对路径（键一致，避免找不到）\n"
    "  SkipLog(): .guard(fn,*a) 包裹逐样本处理 / .skip('原因') / 末尾 print(.summary(), file=sys.stderr) → 别静默产0条\n"
    "  write_jsonl(records, path) → 写出（Decimal 安全）\n"
    "  parse_vlm_json(raw)->dict|None → 从 VLM/LLM 文本稳健抽 JSON（去```围栏/括号配平抽{...}）；"
    "失败返 None 则 skip/重试/弃权，别默认瞎判——别再自己写 markdown 剥离正则\n"
)
