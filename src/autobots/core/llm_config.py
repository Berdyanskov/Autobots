"""统一的 agent→模型 路由加载器。

读取 configs/models.yaml（命名端点表 + agent 指派），密钥 / 内网 URL 用 ${ENV} 引用 .env，
对外提供：
- resolve_agent(name)      -> 解析后的端点配置 dict（base_url/api_key/model/params）
- get_model_for_agent(name)-> 构造好的 langchain ChatModel

设计：
- 端点的 ${ENV} 只在【被某 agent 真正用到时】才解析，故未使用的端点缺密钥也不报错。
- agent 未列出时回落到 defaults.endpoint；defaults 的参数（temperature 等）可被 agent 覆盖。
- 配置路径优先级：显式入参 > 环境变量 AUTOBOTS_MODELS_CONFIG > 仓库默认 configs/models.yaml。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

# defaults 中会下发给模型构造的参数白名单（其余键忽略，避免误传）
_PARAM_KEYS = ("temperature", "max_tokens", "timeout", "top_p")
_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _default_config_path() -> Path:
    env = os.environ.get("AUTOBOTS_MODELS_CONFIG")
    if env:
        return Path(env)
    # src/autobots/core/llm_config.py -> parents[3] = 仓库根
    return Path(__file__).resolve().parents[3] / "configs" / "models.yaml"


def _interp(value: Any, ctx: str) -> Any:
    """把字符串里的 ${ENV} 替换为环境变量值；缺失则抛清晰错误。递归处理 dict/list。"""
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            name = m.group(1)
            v = os.environ.get(name)
            if v is None:
                raise RuntimeError(
                    f"{ctx}: 环境变量 ${{{name}}} 未设置（请在 .env 配置；勿提交真实值）")
            return v
        return _ENV_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _interp(v, f"{ctx}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [_interp(v, ctx) for v in value]
    return value


def _load_raw(config_path: str | Path | None) -> dict:
    from dotenv import load_dotenv

    load_dotenv()  # 让 ${ENV} 能从 .env 解析
    import yaml

    path = Path(config_path) if config_path else _default_config_path()
    if not path.exists():
        raise FileNotFoundError(f"模型路由配置不存在: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def resolve_agent(agent_name: str, config_path: str | Path | None = None) -> dict:
    """解析某 agent 的端点配置，返回 {endpoint, base_url, api_key, model, params}。"""
    cfg = _load_raw(config_path)
    endpoints: dict = cfg.get("endpoints") or {}
    defaults: dict = cfg.get("defaults") or {}
    agents: dict = cfg.get("agents") or {}

    spec = agents.get(agent_name)
    if spec is None:
        ep_id, overrides = defaults.get("endpoint"), {}
    elif isinstance(spec, str):
        ep_id, overrides = spec, {}
    elif isinstance(spec, dict):
        ep_id = spec.get("endpoint") or defaults.get("endpoint")
        overrides = {k: v for k, v in spec.items() if k != "endpoint"}
    else:
        raise RuntimeError(f"agents.{agent_name} 必须是端点名(str)或映射(dict)，得到 {type(spec)}")

    if not ep_id:
        raise RuntimeError(
            f"agent '{agent_name}' 未指定端点，且 defaults.endpoint 也缺失")
    if ep_id not in endpoints:
        raise RuntimeError(
            f"未知端点 '{ep_id}'（agent '{agent_name}'）；可选: {sorted(endpoints)}")

    ep = _interp(endpoints[ep_id], f"endpoints.{ep_id}")
    for req in ("base_url", "api_key", "model"):
        if not ep.get(req):
            raise RuntimeError(f"端点 '{ep_id}' 缺少必填字段 {req}")

    params = {k: defaults[k] for k in _PARAM_KEYS if k in defaults}
    params.update({k: v for k, v in overrides.items() if k in _PARAM_KEYS})

    return {"endpoint": ep_id, "base_url": ep["base_url"],
            "api_key": ep["api_key"], "model": ep["model"], "params": params,
            "extra_body": ep.get("extra_body"),  # 端点级透传（如 Qwen 关思考）
            "no_proxy": ep.get("no_proxy", False)}  # 内网端点：绕外网代理直连


def get_model_for_agent(agent_name: str, config_path: str | Path | None = None):
    """按 configs/models.yaml 为指定 agent 构造 langchain ChatModel（OpenAI 兼容）。"""
    r = resolve_agent(agent_name, config_path)
    from langchain_openai import ChatOpenAI

    # 内网端点绕代理：把 host 加进 NO_PROXY，httpx（走 env 代理自动探测）便对它直连，
    # 不经外网 SOCKS 代理（否则内网 vllm 端点 SSL 连不上）。免去每次跑手设 NO_PROXY。
    if r.get("no_proxy"):
        from urllib.parse import urlparse
        host = urlparse(r["base_url"]).hostname
        if host:
            for var in ("NO_PROXY", "no_proxy"):
                cur = os.environ.get(var, "")
                if host not in cur.split(","):
                    os.environ[var] = (cur + "," + host).lstrip(",")

    kwargs: dict[str, Any] = {"model": r["model"], "api_key": r["api_key"],
                              "base_url": r["base_url"], **r["params"]}
    if r.get("extra_body"):
        kwargs["extra_body"] = r["extra_body"]
    return ChatOpenAI(**kwargs)
