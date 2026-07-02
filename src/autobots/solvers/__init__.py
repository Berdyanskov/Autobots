"""autobots.solvers —— 求解器能力面（refine0702-solvers.md 模式 A）。

分层：
- env.py     ：L0 环境探针 probe_env()（确定性，喂 P1 决定用 GPU小模型/大模型/传统算法）。
- （后续）registry.py：L2 本地模型注册表 + 能力卡（人策展菜单）。
- （后续）adapters ：L1 按类别的求解器适配器（ocr/detect/segment…），封下载+调用+输出归一化。

设计红线（[[prompt-generality-boundary]]）：能力面提供【类别】适配器 + 【菜单】，具体"用哪个模型"是
人策展的注册表事实（bin-2）/ P1 从菜单选（bin-1 原则），绝不把"GUI 用 X"写进通用 prompt。
"""
from .env import probe_env, render_env_summary  # noqa: F401
from .registry import find_by_kind, load_registry, render_menu  # noqa: F401
