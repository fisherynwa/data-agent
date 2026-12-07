"""The agent harness: provider-neutral types, an OpenAI-compatible model adapter,
a tool registry with schemas from type hints, and the agent loop.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import types
import uuid
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Literal,
    Protocol,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

# ============================================================================
# Types
# ============================================================================
# Provider-neutral data types.
#
# The harness never touches SDK objects outside the "Model adapter" section. Everything the loop
# sees is one of these plain dataclasses, which is what makes the loop testable
# with a scripted fake model.

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string exactly as the model produced it


@dataclass
class AssistantTurn:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


@dataclass
class Event:
    """Emitted by the loop so UIs / loggers can observe without coupling."""
    kind: str  # "assistant" | "tool_call" | "tool_result" | "max_turns"
    data: dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Model adapter
# ============================================================================
# Model adapters.
#
# `Model` is the only seam between the harness and an LLM provider. Anything
# with a `complete(messages, tools) -> AssistantTurn` method works: the real
# OpenAI-compatible client below, or a scripted fake in tests.

class Model(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn: ...


class OpenAICompatibleModel:
    """Chat Completions client: works with OpenAI, Ollama, vLLM, LM Studio,
    OpenRouter, llama.cpp server, etc. — anything speaking /v1/chat/completions."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        from openai import OpenAI  # imported lazily so tests don't need it

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            # Local servers usually ignore the key but the SDK insists on one.
            api_key=api_key or os.environ.get("OPENAI_API_KEY") or "not-needed",
        )

    def complete(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:  # some servers reject an empty tools list
            kwargs["tools"] = tools
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        calls = [
            ToolCall(
                # Some local servers omit ids; the protocol needs them to pair results.
                id=tc.id or f"call_{uuid.uuid4().hex[:12]}",
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (msg.tool_calls or [])
        ]
        usage = None
        if resp.usage:
            usage = {
                "input_tokens": resp.usage.prompt_tokens or 0,
                "output_tokens": resp.usage.completion_tokens or 0,
            }
        return AssistantTurn(msg.content, calls, choice.finish_reason, usage)


# ============================================================================
# Tool registry
# ============================================================================
# Tool registry.
#
# Design points:
# - Schemas are derived from the Python signature + Google-style docstring, so a
#   tool is defined once and can't drift from its schema.
# - `execute` NEVER raises. Every failure (unknown tool, bad JSON, wrong args,
#   exception inside the tool) becomes a string the model can read and recover
#   from. A harness that crashes on a malformed tool call is a harness that
#   dies on every weak model.

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # -- registration -------------------------------------------------------
    def register(self, fn: Callable | None = None, *, name: str | None = None):
        """Use as `@registry.register` or `@registry.register(name="x")`."""

        def wrap(f: Callable) -> Callable:
            tool = build_tool(f, name=name)
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool
            return f

        return wrap(fn) if fn is not None else wrap

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    # -- execution ----------------------------------------------------------
    def execute(self, call: ToolCall) -> str:
        tool = self._tools.get(call.name)
        if tool is None:
            return f"Error: unknown tool '{call.name}'. Available tools: {', '.join(self._tools)}."

        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as e:
            return f"Error: arguments for '{call.name}' were not valid JSON ({e}). Retry with a JSON object."
        if not isinstance(args, dict):
            return f"Error: arguments for '{call.name}' must be a JSON object, got {type(args).__name__}."

        # Bind first so signature errors are reported as *argument* errors,
        # not confused with TypeErrors raised inside the tool body.
        try:
            inspect.signature(tool.fn).bind(**args)
        except TypeError as e:
            return f"Error: bad arguments for '{call.name}': {e}. Expected schema: {json.dumps(tool.parameters)}"

        try:
            result = tool.fn(**args)
        except Exception as e:  # noqa: BLE001 — deliberately broad
            return f"Error: {call.name} raised {type(e).__name__}: {e}"
        return _to_text(result)


def _to_text(result: Any) -> str:
    if result is None:
        return "(no output)"
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, indent=2, default=str)
    except TypeError:
        return str(result)


# ---------------------------------------------------------------------------
# Schema generation
# ---------------------------------------------------------------------------
def build_tool(fn: Callable, name: str | None = None) -> Tool:
    summary, param_docs = _parse_docstring(fn.__doc__)
    hints = get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []

    for pname, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        prop = _json_type(hints.get(pname, Any))
        if pname in param_docs:
            prop["description"] = param_docs[pname]
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        elif param.default is not None:
            prop["default"] = param.default
        props[pname] = prop

    params: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        params["required"] = required
    return Tool(name or fn.__name__, summary or fn.__name__, params, fn)


def _json_type(tp: Any) -> dict[str, Any]:
    simple = {str: "string", int: "integer", float: "number", bool: "boolean"}
    if tp in simple:
        return {"type": simple[tp]}
    origin, args = get_origin(tp), get_args(tp)
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if origin is list or tp is list:
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin is dict or tp is dict:
        return {"type": "object"}
    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _json_type(non_none[0])
        return {"anyOf": [_json_type(a) for a in non_none]}
    return {}  # Any / unknown: unconstrained


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return (description, {param: description}) from a Google-style docstring."""
    lines = inspect.cleandoc(doc or "").splitlines()
    desc: list[str] = []
    params: dict[str, str] = {}
    section: str | None = None
    current: str | None = None

    for line in lines:
        stripped = line.strip()
        if not line.startswith((" ", "\t")) and re.fullmatch(r"[A-Z][A-Za-z ]*:", stripped):
            section = stripped[:-1].lower()
            current = None
            continue
        if section in ("args", "arguments", "parameters"):
            m = re.match(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", stripped)
            if m and line.startswith((" ", "\t")) and not line.startswith(("        ", "\t\t")):
                current = m.group(1)
                params[current] = m.group(2)
            elif current and stripped:
                params[current] += " " + stripped
        elif section is None:
            desc.append(line)
    return "\n".join(desc).strip(), params


# ============================================================================
# Agent loop
# ============================================================================
# The agent loop.
#
#     while turns remain:
#         reply = model(messages, tools)
#         append reply
#         if no tool calls: return reply.text
#         for each call: append execute(call)
#
# Everything else in a harness (permissions, compaction, subagents, streaming)
# hangs off hooks in this loop. Keep the loop itself boring.

@dataclass
class AgentConfig:
    max_turns: int = 25               # model calls per run() — the runaway guard
    max_tool_output_chars: int = 20_000  # per tool result, protects the context window


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0


class Agent:
    def __init__(
        self,
        model: Model,
        tools: ToolRegistry,
        system_prompt: str,
        config: AgentConfig | None = None,
        on_event: Callable[[Event], None] | None = None,
        stop_when: Callable[[], bool] | None = None,
    ):
        # stop_when: checked after each batch of tool calls; lets a "terminal"
        # tool (e.g. submit_verdict) end the run without another model call.
        self.stop_when = stop_when or (lambda: False)
        self.model = model
        self.tools = tools
        self.system_prompt = system_prompt
        self.config = config or AgentConfig()
        self.on_event = on_event or (lambda e: None)
        self.usage = Usage()
        self.messages: list[dict] = []
        self.reset()

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]

    # -- main loop ----------------------------------------------------------
    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(self.config.max_turns):
            reply = self.model.complete(self.messages, self.tools.schemas())
            self._track_usage(reply)
            self.messages.append(_assistant_message(reply))
            self.on_event(Event("assistant", {"text": reply.text, "tool_calls": reply.tool_calls,
                                              "finish_reason": reply.finish_reason}))

            if not reply.tool_calls:
                return reply.text or ""

            # Every tool_call id MUST get exactly one tool message, in order,
            # before the next model call — otherwise most APIs reject the request.
            for call in reply.tool_calls:
                self.on_event(Event("tool_call", {"call": call}))
                output = truncate(self.tools.execute(call), self.config.max_tool_output_chars)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                self.on_event(Event("tool_result", {"call": call, "output": output}))

            if self.stop_when():
                return reply.text or ""

        # Budget exhausted. Transcript is still valid (ends in tool results),
        # so the user can simply say "continue".
        self.on_event(Event("max_turns", {"max_turns": self.config.max_turns}))
        return f"[stopped after {self.config.max_turns} model calls without a final answer — say 'continue' to resume]"

    def _track_usage(self, reply: AssistantTurn) -> None:
        self.usage.model_calls += 1
        if reply.usage:
            self.usage.input_tokens += reply.usage.get("input_tokens", 0)
            self.usage.output_tokens += reply.usage.get("output_tokens", 0)


def _assistant_message(reply: AssistantTurn) -> dict:
    msg: dict = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:  # omit when empty: some servers reject tool_calls: []
        msg["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls
        ]
    return msg


def truncate(text: str, limit: int) -> str:
    """Keep head and tail: errors and summaries usually live at the end."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n[... {omitted} characters truncated ...]\n\n{text[-tail:]}"
