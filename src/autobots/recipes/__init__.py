"""autobots.recipes —— 【按域】组合算子（refine0704-autodata §4.1"算子库"）。

这些【不是宇宙通用】：是特定输出域/答案形态的可复用算子（如 chat-SFT 图文格式、坐标）。opt-in——
agent 在洞里【按需选用】，不进通用骨架路径（守 [[prompt-generality-boundary]]：通用骨架 + 按域算子 + 任务 recipe）。
目的：把洞内反复写错的样板（图文顺序拼装、从自由文本抽坐标并规整格式）降成【调一个测过的算子】，
灭桶1/格式漂移（problems Q4 + refine0704-autodata §3.2 的"结构化格式消解析错"的通用版）。
"""
from __future__ import annotations

import random
import re


def build_chat_qa_record(question, answer, image=None, *, image_first=None, videos=None) -> dict:
    """组装一条 chat-SFT 记录 messages/images/videos（多 chat-QA 任务共用的输出格式）。
    含 `<|image|>` 占位与图文顺序：image_first=None → 随机各半（骨架已 seed，可复现）。
    只管【组装成该格式】；答案内容/值约定由调用方给（洞内业务）。"""
    q, a = str(question).strip(), str(answer).strip()
    imgs = [image] if isinstance(image, str) else (list(image) if image else [])
    if imgs:
        if image_first is None:
            image_first = random.random() < 0.5
        user = f"<|image|>\n{q}" if image_first else f"{q}\n<|image|>"
    else:
        user = q
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": a}],
            "images": imgs, "videos": list(videos or [])}


_NUM = re.compile(r"[-+]?\d*\.\d+|[-+]?\d+")


def parse_points(text) -> list[tuple[float, float]]:
    """从【自由文本】抽出 (x,y) 点列表——容忍 'x=0.4, y=0.3' / '(0.4,0.3)' / '[(0.4, 0.3)]' /
    'The point is at (0.27, 0.72).' 等各种写法（VLM 常不按格式）。按出现顺序两两配对。"""
    nums = [float(x) for x in _NUM.findall(str(text))]
    return [(round(nums[i], 4), round(nums[i + 1], 4)) for i in range(0, len(nums) - 1, 2)]


def format_points(points) -> str:
    """点列表 → '[(x, y), ...]' 字符串（点定位答案的标准形态）。空 → '[]'。"""
    return "[" + ", ".join(f"({x}, {y})" for x, y in points) + "]"


def regularize_points(text) -> str:
    """把 VLM 自由文本形式的坐标答案【规整成 '[(x, y)]'】。抽不到点 → '[]'。
    直接灭 refspatial 观察到的 'x=0.467, y=0.347' / 'Coordinates: (0.7, 0.55)' 格式漂移。"""
    return format_points(parse_points(text))


RECIPES_API = (
    "【按域组合算子 autobots.recipes（opt-in，任务对上就用、别硬套；把洞内易错样板降成调一个测过的算子）】：\n"
    "  from autobots.recipes import build_chat_qa_record, regularize_points, parse_points\n"
    "  build_chat_qa_record(question, answer, image=path) → 组装 messages/images/videos（含<|image|>占位+图文顺序各半）\n"
    "  regularize_points(vlm_text) → 把自由文本坐标规整成 '[(x, y)]'（VLM 输出 'x=0.4,y=0.3' 之类时用它，别自己写正则）\n"
)
