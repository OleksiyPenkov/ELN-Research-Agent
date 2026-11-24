from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class UsageRow:
    model_id: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float
    estimated_cost_usd: float | None
    tool_calls_requested: int


@dataclass
class ToolResponse:
    text: str
    json_payload: dict | None
    tool_calls: list[dict]
    usage: UsageRow


@runtime_checkable
class LLMProtocol(Protocol):
    def complete_json(
        self,
        prompt: str,
        schema: dict,
        system: str | None = None,
        seed: int | None = None,
    ) -> tuple[dict, UsageRow]: ...

    def complete_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str | None = None,
        seed: int | None = None,
    ) -> ToolResponse: ...


def _estimate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    cost_per_1m_in: float,
    cost_per_1m_out: float,
) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * cost_per_1m_in + output_tokens * cost_per_1m_out) / 1_000_000.0


def _parse_json_object(text: str) -> dict | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    for match in _CODE_FENCE_RE.finditer(stripped):
        candidates.append(match.group(1).strip())
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(stripped[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _normalize_tool_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        parsed = _parse_json_object(raw)
        return parsed if parsed is not None else {}
    return {}


def _to_openai_tool(tool: dict) -> dict:
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return tool
    parameters = tool.get("parameters") or tool.get("input_schema") or tool.get("inputSchema") or {"type": "object"}
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": parameters,
        },
    }


def _to_anthropic_tool(tool: dict) -> dict:
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = tool["function"]
        return {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object"},
        }
    schema = tool.get("input_schema") or tool.get("inputSchema") or tool.get("parameters") or {"type": "object"}
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "input_schema": schema,
    }


def _extract_react_tool_calls(
    payload: dict | None,
    allowed_tool_names: set[str] | None = None,
) -> list[dict]:
    if not isinstance(payload, dict) or "final" in payload:
        return []
    calls: list[dict] = []
    raw_list = payload.get("tool_calls")
    if isinstance(raw_list, list):
        for idx, item in enumerate(raw_list, start=1):
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("action") or item.get("tool")
            if isinstance(name, str) and name and (allowed_tool_names is None or name in allowed_tool_names):
                args = _normalize_tool_args(item.get("arguments", item.get("args", item.get("input", {}))))
                calls.append({"id": str(item.get("id") or f"react_{idx}"), "name": name, "arguments": args})
        return calls

    name = payload.get("action") or payload.get("tool")
    if isinstance(name, str) and name and (allowed_tool_names is None or name in allowed_tool_names):
        args = _normalize_tool_args(payload.get("arguments", payload.get("args", payload.get("input", {}))))
        calls.append({"id": str(payload.get("id") or "react_1"), "name": name, "arguments": args})
    return calls


def _react_system_prompt(base_system: str | None, tools: list[dict]) -> str:
    specs = []
    for tool in tools:
        t = _to_anthropic_tool(tool)
        specs.append({"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]})
    instructions = (
        "Tool calls are executed via JSON envelopes. "
        'To call a tool, respond ONLY with JSON: {"action": "<tool_name>", "arguments": {...}} '
        'or {"tool_calls": [{"name": "<tool_name>", "arguments": {...}}]}. '
        'When finished, respond with plain text or {"final": "..."}.\n'
        f"Available tools:\n{json.dumps(specs)}"
    )
    return f"{base_system}\n\n{instructions}" if base_system else instructions


def _openai_messages_for_react(messages: list[dict], system_prompt: str) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            out[0]["content"] = f"{content}\n\n{out[0]['content']}"
        elif role == "tool":
            name = msg.get("name") or msg.get("tool_call_id") or "tool"
            body = content if isinstance(content, str) else json.dumps(content)
            out.append({"role": "user", "content": f"[tool_result:{name}] {body}"})
        else:
            if not content and msg.get("tool_calls"):
                body = json.dumps({"tool_calls": msg["tool_calls"]})
            else:
                body = content if isinstance(content, str) else json.dumps(content)
            out.append({"role": role, "content": body})
    return out


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        model_id: str,
        api_key: str = "",
        timeout: float = 120.0,
        cost_per_1m_in: float = 0.0,
        cost_per_1m_out: float = 0.0,
        enable_native_tools: bool = True,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout = timeout
        self.cost_per_1m_in = cost_per_1m_in
        self.cost_per_1m_out = cost_per_1m_out
        self.enable_native_tools = enable_native_tools
        self._client = client
        self._transport = transport

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, payload: dict) -> tuple[dict, float]:
        t0 = time.monotonic()
        if self._client is not None:
            resp = self._client.post(self._endpoint(), headers=self._headers(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(transport=self._transport, timeout=self.timeout) as client:
                resp = client.post(self._endpoint(), headers=self._headers(), json=payload)
                resp.raise_for_status()
                data = resp.json()
        return data, time.monotonic() - t0

    def _usage_from_response(self, data: dict, elapsed: float, tool_calls_requested: int) -> UsageRow:
        raw = data.get("usage") or {}
        in_tok = raw.get("prompt_tokens", raw.get("input_tokens"))
        out_tok = raw.get("completion_tokens", raw.get("output_tokens"))
        return UsageRow(
            model_id=self.model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            seconds=elapsed,
            estimated_cost_usd=_estimate_cost(in_tok, out_tok, self.cost_per_1m_in, self.cost_per_1m_out),
            tool_calls_requested=tool_calls_requested,
        )

    def complete_json(
        self,
        prompt: str,
        schema: dict,
        system: str | None = None,
        seed: int | None = None,
    ) -> tuple[dict, UsageRow]:
        schema_note = f"Respond with a JSON object matching this schema:\n{json.dumps(schema)}"
        sys_text = f"{system}\n\n{schema_note}" if system else schema_note
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if seed is not None:
            payload["seed"] = seed
        data, elapsed = self._post(payload)
        content = data["choices"][0]["message"].get("content") or ""
        parsed = _parse_json_object(content)
        if parsed is None:
            raise ValueError(f"Expected JSON object from {self.model_id}, got: {content[:200]!r}")
        return parsed, self._usage_from_response(data, elapsed, 0)

    def complete_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str | None = None,
        seed: int | None = None,
    ) -> ToolResponse:
        if self.enable_native_tools:
            req_messages = list(messages)
            if system:
                req_messages = [{"role": "system", "content": system}, *req_messages]
            payload: dict[str, Any] = {
                "model": self.model_id,
                "messages": req_messages,
            }
            if tools:
                payload["tools"] = [_to_openai_tool(t) for t in tools]
                payload["tool_choice"] = "auto"
            if seed is not None:
                payload["seed"] = seed
            data, elapsed = self._post(payload)
            msg = data["choices"][0]["message"]
            text = msg.get("content") or ""
            tool_calls: list[dict] = []
            for idx, tc in enumerate(msg.get("tool_calls") or [], start=1):
                fn = tc.get("function") or {}
                tool_calls.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "name": fn.get("name", ""),
                        "arguments": _normalize_tool_args(fn.get("arguments", {})),
                    }
                )
            json_payload = _parse_json_object(text) if text else None
            usage = self._usage_from_response(data, elapsed, len(tool_calls))
            return ToolResponse(text=text, json_payload=json_payload, tool_calls=tool_calls, usage=usage)

        sys_prompt = _react_system_prompt(system, tools)
        payload = {
            "model": self.model_id,
            "messages": _openai_messages_for_react(messages, sys_prompt),
        }
        if seed is not None:
            payload["seed"] = seed
        data, elapsed = self._post(payload)
        text = data["choices"][0]["message"].get("content") or ""
        json_payload = _parse_json_object(text)
        allowed_names = {_to_anthropic_tool(t)["name"] for t in tools}
        tool_calls = _extract_react_tool_calls(json_payload, allowed_tool_names=allowed_names)
        usage = self._usage_from_response(data, elapsed, len(tool_calls))
        return ToolResponse(text=text, json_payload=json_payload, tool_calls=tool_calls, usage=usage)


class AnthropicMessagesLLM:
    def __init__(
        self,
        model_id: str = "claude-sonnet-5-5",
        api_key: str = "",
        base_url: str = "https://api.anthropic.com",
        timeout: float = 120.0,
        max_tokens: int = 4096,
        cost_per_1m_in: float = 0.0,
        cost_per_1m_out: float = 0.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.cost_per_1m_in = cost_per_1m_in
        self.cost_per_1m_out = cost_per_1m_out
        self._client = client
        self._transport = transport

    def _endpoint(self) -> str:
        if self.base_url.endswith("/v1/messages"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/messages"
        return f"{self.base_url}/v1/messages"

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def _post(self, payload: dict) -> tuple[dict, float]:
        t0 = time.monotonic()
        if self._client is not None:
            resp = self._client.post(self._endpoint(), headers=self._headers(), json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(transport=self._transport, timeout=self.timeout) as client:
                resp = client.post(self._endpoint(), headers=self._headers(), json=payload)
                resp.raise_for_status()
                data = resp.json()
        return data, time.monotonic() - t0

    def _usage_from_response(self, data: dict, elapsed: float, tool_calls_requested: int) -> UsageRow:
        raw = data.get("usage") or {}
        in_tok = raw.get("input_tokens")
        out_tok = raw.get("output_tokens")
        return UsageRow(
            model_id=self.model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            seconds=elapsed,
            estimated_cost_usd=_estimate_cost(in_tok, out_tok, self.cost_per_1m_in, self.cost_per_1m_out),
            tool_calls_requested=tool_calls_requested,
        )

    def _convert_messages(self, messages: list[dict], system: str | None) -> tuple[str | None, list[dict]]:
        sys_parts: list[str] = [system] if system else []
        out: list[dict] = []

        def _as_blocks(val: Any) -> list[dict]:
            if isinstance(val, list):
                return list(val)
            if isinstance(val, str):
                return [{"type": "text", "text": val}] if val else []
            if val is None:
                return []
            return [{"type": "text", "text": json.dumps(val)}]

        def _append_role(role: str, content: Any) -> None:
            if out and out[-1]["role"] == role:
                merged = _as_blocks(out[-1]["content"])
                merged.extend(_as_blocks(content))
                out[-1]["content"] = merged
            else:
                out.append({"role": role, "content": content})

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                if isinstance(content, str) and content:
                    sys_parts.append(content)
                continue
            if role == "assistant" and msg.get("tool_calls"):
                blocks: list[dict] = []
                if isinstance(content, str) and content:
                    blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    blocks.extend(content)
                for idx, tc in enumerate(msg["tool_calls"], start=1):
                    if isinstance(tc.get("function"), dict):
                        fn = tc["function"]
                        name = fn.get("name", "")
                        args = _normalize_tool_args(fn.get("arguments", {}))
                    else:
                        name = tc.get("name", "")
                        args = _normalize_tool_args(tc.get("arguments", tc.get("input", {})))
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_{idx}"),
                            "name": name,
                            "input": args,
                        }
                    )
                _append_role("assistant", blocks)
                continue
            if role == "tool":
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": str(msg.get("tool_call_id") or msg.get("id") or "tool_1"),
                    "content": content if isinstance(content, str) else json.dumps(content),
                }
                if msg.get("is_error"):
                    block["is_error"] = True
                _append_role("user", [block])
                continue
            _append_role(role, content)
        return ("\n\n".join(sys_parts) if sys_parts else None), out

    def complete_json(
        self,
        prompt: str,
        schema: dict,
        system: str | None = None,
        seed: int | None = None,
    ) -> tuple[dict, UsageRow]:
        schema_note = f"Respond strictly with a JSON object matching this schema:\n{json.dumps(schema)}"
        sys_text = f"{system}\n\n{schema_note}" if system else schema_note
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "system": sys_text,
            "messages": [{"role": "user", "content": prompt}],
        }
        data, elapsed = self._post(payload)
        text_parts: list[str] = []
        tool_obj: dict | None = None
        for block in data.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use" and isinstance(block.get("input"), dict) and tool_obj is None:
                tool_obj = block["input"]
        text = "".join(text_parts)
        parsed = tool_obj if tool_obj is not None else _parse_json_object(text)
        if parsed is None:
            raise ValueError(f"Expected JSON object from {self.model_id}, got: {text[:200]!r}")
        return parsed, self._usage_from_response(data, elapsed, 0)

    def complete_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str | None = None,
        seed: int | None = None,
    ) -> ToolResponse:
        sys_text, converted = self._convert_messages(messages, system)
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "messages": converted,
        }
        if tools:
            payload["tools"] = [_to_anthropic_tool(t) for t in tools]
        if sys_text:
            payload["system"] = sys_text
        data, elapsed = self._post(payload)
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for idx, block in enumerate(data.get("content") or [], start=1):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id") or f"toolu_{idx}"),
                        "name": block.get("name", ""),
                        "arguments": _normalize_tool_args(block.get("input", {})),
                    }
                )
        text = "".join(text_parts)
        json_payload = _parse_json_object(text) if text else None
        usage = self._usage_from_response(data, elapsed, len(tool_calls))
        return ToolResponse(text=text, json_payload=json_payload, tool_calls=tool_calls, usage=usage)


class ScriptedLLM:
    def __init__(
        self,
        script: Callable[[Any, Any], Any] | Iterable[Any],
        model_id: str = "scripted",
    ):
        self.model_id = model_id
        self.calls: list[dict] = []
        if callable(script):
            self._fn: Callable[[Any, Any], Any] | None = script
            self._iter = None
        else:
            self._fn = None
            self._iter = iter(list(script))

    def _next_output(self, payload: Any, spec: Any) -> Any:
        if self._fn is not None:
            return self._fn(payload, spec)
        assert self._iter is not None
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise RuntimeError("ScriptedLLM output sequence exhausted") from exc

    def complete_json(
        self,
        prompt: str,
        schema: dict,
        system: str | None = None,
        seed: int | None = None,
    ) -> tuple[dict, UsageRow]:
        t0 = time.monotonic()
        self.calls.append({"method": "complete_json", "prompt": prompt, "schema": schema, "system": system, "seed": seed})
        out = self._next_output(prompt, schema)
        elapsed = time.monotonic() - t0
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], dict) and isinstance(out[1], UsageRow):
            return out
        if isinstance(out, dict):
            return out, UsageRow(self.model_id, 0, 0, elapsed, 0.0, 0)
        raise TypeError(f"Unsupported ScriptedLLM complete_json output: {type(out).__name__}")

    def complete_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str | None = None,
        seed: int | None = None,
    ) -> ToolResponse:
        t0 = time.monotonic()
        self.calls.append({"method": "complete_tools", "messages": messages, "tools": tools, "system": system, "seed": seed})
        out = self._next_output(messages, tools)
        elapsed = time.monotonic() - t0
        if isinstance(out, ToolResponse):
            return out
        if isinstance(out, dict):
            tool_calls = list(out.get("tool_calls") or [])
            text = str(out.get("text", "")) if "text" in out else ("" if tool_calls else json.dumps(out))
            json_payload = out.get("json_payload") if "json_payload" in out else (None if "text" in out else out)
            usage = out.get("usage")
            if not isinstance(usage, UsageRow):
                usage = UsageRow(self.model_id, 0, 0, elapsed, 0.0, len(tool_calls))
            return ToolResponse(text=text, json_payload=json_payload, tool_calls=tool_calls, usage=usage)
        if isinstance(out, str):
            return ToolResponse(
                text=out,
                json_payload=_parse_json_object(out),
                tool_calls=[],
                usage=UsageRow(self.model_id, 0, 0, elapsed, 0.0, 0),
            )
        raise TypeError(f"Unsupported ScriptedLLM complete_tools output: {type(out).__name__}")
