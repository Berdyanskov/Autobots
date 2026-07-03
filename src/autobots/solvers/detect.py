"""L1 detect 适配器（refine0702-solvers.md）：开放词表检测器的统一接口，封"加载+调用+输出归一化"。

用法（生成器/评审在沙箱里调）：
    from autobots.solvers.detect import detect, point_from_box
    hits = detect("a.jpg", "the orange box")      # -> [{box:[x1,y1,x2,y2]归一化, label, score}]
    if hits: cx, cy = point_from_box(hits[0]["box"])   # 取最高分框中心 = 点定位

设计（refine0702）：
- §7.4.C：模型实例 lru_cache 缓存 + 设备只选一次——绝不每条记录重载（比 VLM 还慢）。
- L0 联动：按 probe_env 的 gpu_free_mb 自动选 GPU/CPU，显存不够就降级 CPU，不 OOM。
- torch/transformers 惰性 import：没装这些的编排层也能 import 本模块，真正调用时才需要（在沙箱里装）。
- 无命中显式返回空列表 → 调用方据此 skip/降级 VLM，别硬编坐标。
"""
from __future__ import annotations

from functools import lru_cache

_DEFAULT_MODEL = "IDEA-Research/grounding-dino-tiny"
_MIN_GPU_FREE_MB = 2500   # 空闲显存低于此 → 用 CPU（GroundingDINO-tiny 推理约 1.5-2GB，留余量）


def _pick_device() -> str:
    """按 L0 探针的实时空闲显存选设备（显存动态、会被别的进程占）。"""
    try:
        from .env import probe_env
        return "cuda" if probe_env().get("gpu_free_mb", 0) >= _MIN_GPU_FREE_MB else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


@lru_cache(maxsize=4)
def _load(model_id: str, device: str):
    """加载 processor+model 到设备并缓存（同 model_id+device 只加载一次）。需沙箱装 torch/transformers。"""
    import torch  # noqa: F401
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    return proc, model


def detect(image_path: str, phrase: str, *, model_id: str = _DEFAULT_MODEL,
           box_threshold: float = 0.3, text_threshold: float = 0.25) -> list[dict]:
    """对一句指代短语做开放词表检测。返回 [{box:[x1,y1,x2,y2]归一化0-1, label, score}]，按 score 降序。
    无命中 → []（调用方据此 skip/降级）。box 归一化便于直接算点/跨图对齐。"""
    import torch
    from PIL import Image

    device = _pick_device()
    proc, model = _load(model_id, device)
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    text = phrase.strip().lower()
    if not text.endswith("."):
        text += "."                       # GroundingDINO 约定：小写、以句点结尾
    inputs = proc(images=img, text=text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    res = proc.post_process_grounded_object_detection(
        outputs, inputs["input_ids"], threshold=box_threshold,
        text_threshold=text_threshold, target_sizes=[(H, W)])[0]
    hits = []
    labels = res.get("text_labels") or res.get("labels") or [""] * len(res["boxes"])
    for box, score, label in zip(res["boxes"], res["scores"], labels):
        x1, y1, x2, y2 = (float(v) for v in box.tolist())
        hits.append({"box": [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)],
                     "label": str(label), "score": round(float(score), 4)})
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits


def point_from_box(box: list) -> tuple[float, float]:
    """框（归一化 [x1,y1,x2,y2]）→ 中心点（归一化）。点定位任务的标准取法。"""
    x1, y1, x2, y2 = box
    return round((x1 + x2) / 2, 4), round((y1 + y2) / 2, 4)
