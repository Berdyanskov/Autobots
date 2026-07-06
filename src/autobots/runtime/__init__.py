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
    "生成器代码的运行环境 = Python 标准库 + autobots.runtime/solvers + 【可声明的第三方库】。\n"
    "【两类能力，每个子问题选『能胜任的最便宜』那个】：\n"
    "① LLM/VLM（开放式语言/推理/描述，按 models.yaml 路由名）：\n"
    "    from autobots.runtime import llm_text, llm_vlm\n"
    "    desc = llm_vlm('generator', prompt, image_path=img)   # 多模态（传图），返回 str\n"
    "    ans  = llm_text('nli', prompt)                        # 纯文本，返回 str\n"
    "② 本地求解器适配器（给【接地事实】类子问题——坐标/定位/文字/类型，比 VLM 猜更准更省；"
    "用哪个模型见【设计选定 / 本地模型菜单】）：\n"
    "    from autobots.solvers.detect import detect, point_from_box\n"
    "    hits = detect(image_path, phrase)   # 签名就是 detect(image_path, phrase)，仅可选 box_threshold=0.3/\n"
    "    #   text_threshold=0.25；【别传 score_threshold/top_k 等不存在的参数】。返回 [{box:[x1,y1,x2,y2]归一化,\n"
    "    #   label, score}]（score降序）；无命中返 []（据此 skip/降级 VLM，别硬编坐标）；点定位取 point_from_box(hits[0]['box'])\n"
    "【混合分解原则·高杠杆·务必执行】把任务拆成子问题后，逐个判断：该子问题的答案是不是一个"
    "【可被专用工具客观获取的接地事实】——目标的【位置/点/框坐标】、【文字内容】、【类别】等？"
    "若是、且上面②有能胜任的工具，就【必须用工具取该事实】，**别让 VLM/LLM 猜**——"
    "尤其【坐标/定位：VLM 说不准精确的点或框，靠它猜必然接地率低】。VLM/LLM 只负责把工具给的事实"
    "组织成流畅语言。这是打接地率天花板的最关键杠杆（接地事实用工具、语言用 VLM）。\n"
    "【依赖】需要第三方库就写进 generated/requirements.txt（每行一个，可带版本），框架在沙箱装好；"
    "仅允许 allow-list 内的库（见 configs/sandbox.yaml，含 pillow/numpy/ijson/torch/transformers 等）。"
    "用 detect 等求解器【必须声明 torch、transformers】（沙箱自动建 venv 继承系统 GPU torch）。\n"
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
