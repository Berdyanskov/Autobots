"""Agent 输出处理通用工具：结构化输出失败时的回退抽取。

create_agent(response_format=Schema) 仅在模型【真的产出结构化响应】时才写
state['structured_response']；弱模型（如经 vLLM 的 Qwen397B）常用纯文本作答 → 该键缺失。
本模块提供统一回退：对 agent 的最终结论再用 model.with_structured_output(schema) 抽取一次。
P0 (context_learning) 与 P1 (design) 共用，避免重复。
"""

from __future__ import annotations

import json
import re


def last_message_text(messages) -> str:
    """取最后一条有文本内容的消息（兼容字符串 / 分块 content）。"""
    for m in reversed(messages or []):
        content = getattr(m, "content", None)
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            parts = [str(p.get("text", "")) if isinstance(p, dict) else str(p)
                     for p in content]
            text = " ".join(parts).strip()
            if text:
                return text
    return ""


def transcript(messages, max_chars: int = 50000) -> str:
    """把对话历史拍平成【纯文本考察记录】（任务 + 各步分析 + 工具结果）。

    关键：不要把带 tool_calls 的原始消息塞回模型——实测 DeepSeek 会困惑、产出空。
    用干净文本（如 P0 的 md）反而能稳定产出结构化结果。
    """
    parts: list[str] = []
    for m in messages or []:
        content = getattr(m, "content", None)
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            text = " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p)
                            for p in content).strip()
        else:
            text = ""
        if not text:
            continue
        role = type(m).__name__
        name = getattr(m, "name", None)
        if role == "ToolMessage":
            parts.append(f"[工具结果{(' ' + name) if name else ''}]\n{text}")
        elif role == "HumanMessage":
            parts.append(f"[任务]\n{text}")
        else:  # AIMessage 的文字部分
            parts.append(f"[分析]\n{text}")
    blob = "\n\n".join(parts)
    return blob[-max_chars:] if len(blob) > max_chars else blob  # 超长保留较新内容


# 结构化抽取的健壮性参数
COERCE_MAX_TOKENS = 24000        # 抽取时的输出预算，防大 schema 的 JSON 被截断（DeepSeek 上限 32768）
MAX_COERCE_INPUT_CHARS = 16000   # 喂给抽取的文本上限，聚焦输入、避免模型跑偏


def _loads_tolerant(content: str):
    """容错解析：先直接 json.loads；失败则截取第一个 { 到最后一个 } 再试。"""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def coerce_structured(model, messages, schema, *, instruction: str | None = None,
                      retries: int = 2):
    """把 agent 的结论做结构化抽取，产出 schema 实例。

    用 **json_object 模式**（schema 入 prompt → 模型直接输出 JSON → pydantic 校验），而非
    function-calling：DeepSeek 对深嵌套 schema 的 function-calling 会"罢工"（返回空 tool_calls），
    json 模式则稳。优先喂 agent 的最终文字总结，太短才退回 transcript；输入截断聚焦；带重试。
    """
    instr = instruction or (
        "请根据下面的内容填充对象；信息缺失的字段保持默认值，"
        "并把无法确定的问题写入 assumptions / blocking_questions，禁止编造。")
    summary = last_message_text(messages)
    body = summary if len(summary) >= 200 else transcript(messages)
    if len(body) > MAX_COERCE_INPUT_CHARS:
        body = body[:MAX_COERCE_INPUT_CHARS] + "\n…(已截断)"
    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    prompt = (f"{instr}\n严格输出一个 JSON 对象（不要任何多余文字 / 代码围栏），匹配以下 JSON Schema：\n"
              f"{schema_json}\n\n=== 内容 ===\n{body or '（无内容，请据缺失情况如实填写）'}")

    try:  # 调大输出预算（仅此抽取调用），避免大 schema 的 JSON 被截断
        runnable = model.model_copy(update={"max_tokens": COERCE_MAX_TOKENS})
    except Exception:  # noqa: BLE001
        runnable = model
    runnable = runnable.bind(response_format={"type": "json_object"})

    last_err: Exception | None = None
    for _ in range(retries + 1):
        try:
            resp = runnable.invoke(prompt)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            return schema.model_validate(_loads_tolerant(content))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
    raise RuntimeError(
        f"结构化抽取（json 模式）多次失败（{getattr(schema, '__name__', schema)}）：{last_err}")


def invoke_structured_agent(agent, model, messages, schema, *, recursion_limit: int = 20):
    """跑 agent 并取结构化结果，返回 schema 实例。

    用 stream(values) 累积状态并设 recursion_limit：
    - agent 不收敛（撞步数上限）或上下文超长时，用【已收集到的消息】回退抽取，永远有产出；
    - 正常结束且产出了 structured_response 则直接用。
    这避免了自由 tool-using agent 在大项目上无休止调用工具、把上下文撑爆（>1M）的问题。
    """
    from langgraph.errors import GraphRecursionError

    last: dict = {"messages": list(messages)}
    try:
        for state in agent.stream({"messages": messages}, stream_mode="values",
                                  config={"recursion_limit": recursion_limit}):
            last = state
    except GraphRecursionError:
        pass  # 用已累积的 last 状态回退
    except Exception as e:  # noqa: BLE001
        if "maximum context length" not in str(e):
            raise  # 非上下文超限的真错误照常抛出
        # 上下文超限：同样用已累积消息回退

    obj = (last or {}).get("structured_response")
    if obj is None:
        obj = coerce_structured(model, (last or {}).get("messages"), schema)
    return obj
