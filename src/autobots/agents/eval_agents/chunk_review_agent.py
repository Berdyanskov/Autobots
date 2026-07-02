"""A：多智能体接地评审（逐条 · 并行）。

对每条生成记录做【接地正确性】判定：用 reviewer（多模态）看 图 + bbox + 描述，
判断描述/答案是否真正对应输入（硬信号 grounded），并给质量/复杂度软信号。
按 chunk 切分、线程并行（VLM 调用是 IO 密集）。集合级指标（多样性等）不在这里，归 B。

注：当前为 VLM 语义接地评审；可验证域（代码/数学）的"跑沙箱单测/写校验脚本"是 A 的另一类工具，
后续按域接入（plan.md 4），此处先覆盖本项目的图像 grounding。
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from ...core.schemas import ChunkReview, GroundingReview
from ...runtime import llm_text, llm_vlm

_REVIEW_PROMPT = (
    "你是严格、爱挑错的数据质检员。下面是一条【合成的图文 Grounding QA】。请判断其【接地正确性】：\n"
    "问题：{question}\n"
    "答案：{answer}\n\n"
    "判定标准：答案是否【真实、准确】地对应图中【被指代的目标（元素/物体/区域/位置/坐标）】"
    "——位置对、目标类型对、文字/外观/属性描述无臆造、无张冠李戴；答非所问、占位式答案（如仅'Yes'）判 false。\n"
    "【立场·必读，防放水】你的职责是【挑错】而非放行。**默认怀疑**：只有当你能在图中【明确指认】"
    "答案所述目标、且各要素都对得上时才判 grounded=true；任何一处不确定、无法核实、含糊、或需要你"
    "『脑补』才能自圆其说 → 判 false。只看图作答、别脑补。**真实合成数据极少全对，轻易判 true 就是失职。**\n"
    "【输出格式·务必照做】你的回复【第一行】就必须是这个 JSON 对象（之后不要再写任何内容）：\n"
    "{{\"grounded\": true/false, \"quality\": 0~1, \"complexity\": 0~1, \"reason\": \"简要理由(<=40字)\"}}"
)

# 抽取含 grounded 的扁平 JSON 对象（VLM 常先推理后给 JSON、或被截断，故宽松抓取）
_OBJ_RE = re.compile(r"\{[^{}]*?\"grounded\"[^{}]*?\}", re.S)


def _loads_tolerant(s: str):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = _OBJ_RE.search(s)            # 抓含 "grounded" 的那个对象（容忍前后散文/截断）
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            return None
    return None


def _qa_of(rec) -> tuple[str, str, str | None]:
    """从记录抽 (问题, 答案, 图片路径)。兼容 messages/images 格式。"""
    q, a, img = "", "", None
    if isinstance(rec, dict):
        msgs = rec.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                c = m.get("content")
                text = c if isinstance(c, str) else (
                    " ".join(seg.get("text", "") for seg in c if isinstance(seg, dict))
                    if isinstance(c, list) else "")
                if m.get("role") == "user":
                    q += text
                elif m.get("role") == "assistant":
                    a += text
        imgs = rec.get("images")
        if isinstance(imgs, list) and imgs:
            img = imgs[0]
    return q.strip(), a.strip(), img


def _review_call(route: str, prompt: str, img: str | None) -> str:
    """调 reviewer（纯文/多模态）。VLM 不支持 response_format=json_object（带图返回空），
    故靠『JSON 放最前』的 prompt + 宽松抽取保证可解析。"""
    return llm_vlm(route, prompt, image_path=img) if img else llm_text(route, prompt)


# 散文兜底：JSON 抓不到时，从评审散文里启发式判 grounded（reviewer 爱回推理散文）。返回 True/False/None。
_POS = ("\"grounded\": true", "grounded=true", "接地正确", "准确描述", "描述准确", "完全一致", "匹配", "正确接地", "判定为真")
_NEG = ("\"grounded\": false", "grounded=false", "答非所问", "未描述", "不准确", "不匹配", "张冠李戴",
        "无效", "占位", "臆造", "错误", "不一致")


def _prose_verdict(text: str):
    t = text.lower()
    has_pos = any(k.lower() in t for k in _POS)
    has_neg = any(k.lower() in t for k in _NEG)
    if has_neg and not has_pos:
        return False
    if has_pos and not has_neg:
        return True
    return None  # 模糊 → 不强判，交给 abstain


def review_record(rec, index: int, *, route: str = "reviewer") -> GroundingReview:
    q, a, img = _qa_of(rec)
    prompts = [  # 第 2 次更强硬：只要一行 JSON
        _REVIEW_PROMPT.format(question=q[:1500] or "(空)", answer=a[:2000] or "(空)"),
        "【只输出一行 JSON、不要任何其它文字/推理】"
        + _REVIEW_PROMPT.format(question=q[:1500] or "(空)", answer=a[:2000] or "(空)")]
    raw = ""
    for p in prompts:
        try:
            raw = _review_call(route, p, img)
        except Exception as e:  # noqa: BLE001
            # 调用失败是【评审仪器问题】，非数据问题 → 弃权，不计 fail
            return GroundingReview(index=index, grounded=False, abstained=True,
                                   quality=0.0, complexity=0.0, reason=f"评审调用失败(弃权): {str(e)[:100]}")
        obj = _loads_tolerant(raw)
        if isinstance(obj, dict) and "grounded" in obj:
            def _f(v, d=0.5):
                try:
                    return max(0.0, min(1.0, float(v)))
                except (TypeError, ValueError):
                    return d
            return GroundingReview(
                index=index, grounded=bool(obj.get("grounded")),
                quality=_f(obj.get("quality")), complexity=_f(obj.get("complexity")),
                reason=str(obj.get("reason", ""))[:300])
    # 两次都没抓到 JSON：从散文启发式兜底
    pv = _prose_verdict(raw)
    if pv is not None:
        return GroundingReview(index=index, grounded=pv, quality=(0.7 if pv else 0.2),
                               reason=f"散文兜底判定 grounded={pv}: {raw[:100]}")
    # 仍判不了 → 【弃权】（reviewer 仪器失误，移出分母，绝不计 fail，避免系统性低估接地率）
    return GroundingReview(index=index, grounded=False, abstained=True, quality=0.0, complexity=0.0,
                           reason=f"评审输出无法解析(弃权): {str(raw)[:100]}")


def review_batch(records: list, *, chunk_size: int = 8, route: str = "reviewer",
                 max_workers: int = 4) -> tuple[list[ChunkReview], list[GroundingReview]]:
    """逐条评审整批；按 chunk 组织、线程并行。返回 (各 chunk 评审, 扁平的逐条评审)。"""
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        flat = list(ex.map(lambda p: review_record(p[1], p[0], route=route),
                           list(enumerate(records))))
    chunks: list[ChunkReview] = []
    for cid, start in enumerate(range(0, len(flat), chunk_size)):
        chunks.append(ChunkReview(chunk_id=cid, reviews=flat[start:start + chunk_size]))
    return chunks, flat
