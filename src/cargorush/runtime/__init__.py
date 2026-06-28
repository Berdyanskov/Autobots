"""生成器运行时助手：给 P2 产出的 generated/ 代码一个极简的"按路由名调模型"API。

P2 写的生成器只需：
    from cargorush.runtime import llm_text, llm_vlm
    desc = llm_vlm("generator", "描述红框内的元素", image_path="a.png")
    ans  = llm_text("nli", "判断是否蕴含：...")
路由名（generator/reviewer/nli）在 configs/models.yaml 的 agents 下，换模型只改那里。
模型实例按路由名缓存，避免每条样本都重建。
"""

from __future__ import annotations

import base64
import mimetypes
from functools import lru_cache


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
