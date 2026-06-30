"""生成器运行时助手：给 P2 产出的 generated/ 代码一个极简的"按路由名调模型"API。

P2 写的生成器只需：
    from autobots.runtime import llm_text, llm_vlm
    desc = llm_vlm("generator", "描述红框内的元素", image_path="a.png")
    ans  = llm_text("nli", "判断是否蕴含：...")
路由名（generator/reviewer/nli）在 configs/models.yaml 的 agents 下，换模型只改那里。
模型实例按路由名缓存，避免每条样本都重建。
"""

from __future__ import annotations

import base64
import mimetypes
from functools import lru_cache

from ..toolkit import TOOLKIT_API as _TOOLKIT_API  # toolkit 无重依赖顶层 import，无循环

# 运行时能力【单一声明】——design 与 implementation 的 prompt 都引用它，保证设计自由度与
# 实现约束一次对齐（refine0628 H3）。生成器代码就跑在这套能力上。
RUNTIME_CAPABILITIES = (
    "生成器代码的运行环境 = Python 标准库 + autobots.runtime + 【可声明的第三方库】。\n"
    "调模型唯一方式（按 models.yaml 的路由名）：\n"
    "  from autobots.runtime import llm_text, llm_vlm\n"
    "  desc = llm_vlm('generator', prompt, image_path=img)   # 多模态（传图），返回 str\n"
    "  ans  = llm_text('nli', prompt)                        # 纯文本，返回 str\n"
    "【依赖】需要第三方库就写进 generated/requirements.txt（每行一个，可带版本），框架在 conda 沙箱装好；"
    "仅允许 allow-list 内的库（见 configs/sandbox.yaml，含 pillow/opencv-python-headless/numpy/datasets/ijson 等常用项）。\n"
    "【大输入】输入可能很大（GB 级文件 / 海量目录）：流式/惰性处理、取所需即停，别全量读进内存。\n"
    "【调模型生成内容】给模型的 prompt 要让它【只输出所需的成品内容：简洁、不复述任务、不输出思考过程】。\n"
    + _TOOLKIT_API   # 注入 autobots.toolkit 薄 API 清单（优先调验证过的原语，别每轮从零重推）
)


@lru_cache(maxsize=None)
def _model(route: str):
    from ..core.llm_config import get_model_for_agent
    return get_model_for_agent(route)


def llm_text(route: str, prompt: str) -> str:
    """按路由名调【文本】模型，返回回复文本。"""
    return _model(route).invoke(prompt).content


def _image_data_url(image_path: str | None, image_b64: str | None) -> str:
    if image_path:
        data = base64.b64encode(open(image_path, "rb").read()).decode()
        mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
        return f"data:{mime};base64,{data}"
    if image_b64:
        return image_b64 if image_b64.startswith("data:") else "data:image/jpeg;base64," + image_b64
    raise ValueError("llm_vlm 需要 image_path 或 image_b64")


def llm_vlm(route: str, prompt: str, image_path: str | None = None,
            image_b64: str | None = None) -> str:
    """按路由名调【多模态】模型；传 image_path 或 image_b64（二选一）。返回回复文本。"""
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": _image_data_url(image_path, image_b64)}},
    ]
    resp = _model(route).invoke([{"role": "user", "content": content}])
    return resp.content if isinstance(resp.content, str) else str(resp.content)
