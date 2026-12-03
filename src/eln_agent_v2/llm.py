from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx

from eln_agent_v2.config import _parse_command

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


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _repair_invalid_json_escapes(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < n else ""
        if nxt in ("\\", '"', "/", "b", "f", "n", "r", "t"):
            out.append(ch + nxt)
            i += 2
        elif nxt == "u" and i + 6 <= n and all(c in _HEX_CHARS for c in text[i + 2 : i + 6]):
            out.append(text[i : i + 6])
            i += 6
        else:
            out.append("\\\\")
            i += 1
    return "".join(out)


def _extract_json_dict(stripped: str) -> dict | None:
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


def _parse_json_object(text: str) -> dict | None:
    stripped = text.strip()
    if not stripped:
        return None
    parsed = _extract_json_dict(stripped)
    if parsed is not None:
        return parsed
    if "\\" in stripped:
        return _extract_json_dict(_repair_invalid_json_escapes(stripped))
    return None


def _is_structured_output_http_error(exc: httpx.HTTPStatusError) -> bool:
    resp = exc.response
    if resp is None or resp.status_code != 502:
        return False
    body = (resp.text or "").lower()
    return any(tok in body for tok in ("structured_output", "valid json", "json schema"))


def _merge_usage_rows(
    rows: list[UsageRow],
    model_id: str,
    cost_per_1m_in: float,
    cost_per_1m_out: float,
) -> UsageRow:
    in_vals = [r.input_tokens for r in rows if r.input_tokens is not None]
    out_vals = [r.output_tokens for r in rows if r.output_tokens is not None]
    in_tok = sum(in_vals) if in_vals else None
    out_tok = sum(out_vals) if out_vals else None
    seconds = sum(r.seconds for r in rows)
    return UsageRow(
        model_id=model_id,
        input_tokens=in_tok,
        output_tokens=out_tok,
        seconds=seconds,
        estimated_cost_usd=_estimate_cost(in_tok, out_tok, cost_per_1m_in, cost_per_1m_out),
        tool_calls_requested=0,
    )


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
        temperature: float | None = None,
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
        self.temperature = temperature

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
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        usage_rows: list[UsageRow] = []
        last_content = ""
        parsed: dict | None = None
        try:
            data, elapsed = self._post(payload)
            usage_rows.append(self._usage_from_response(data, elapsed, 0))
            last_content = data["choices"][0]["message"].get("content") or ""
            parsed = _parse_json_object(last_content)
            if parsed is not None:
                return parsed, usage_rows[0]
        except httpx.HTTPStatusError as exc:
            if not _is_structured_output_http_error(exc):
                raise
            unforced_payload: dict[str, Any] = {
                "model": self.model_id,
                "messages": payload["messages"],
            }
            if seed is not None:
                unforced_payload["seed"] = seed
            if self.temperature is not None:
                unforced_payload["temperature"] = self.temperature
            data_u, elapsed_u = self._post(unforced_payload)
            usage_rows.append(self._usage_from_response(data_u, elapsed_u, 0))
            last_content = data_u["choices"][0]["message"].get("content") or ""
            parsed = _parse_json_object(last_content)
            if parsed is not None:
                return parsed, _merge_usage_rows(
                    usage_rows, self.model_id, self.cost_per_1m_in, self.cost_per_1m_out
                )

        retry_sys = (
            f"{sys_text}\n\n"
            "CRITICAL: Return ONLY a single valid JSON object starting with { and ending with }. "
            "Do not include prose outside JSON."
        )
        retry_payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": retry_sys},
                {"role": "user", "content": prompt},
            ],
        }
        if seed is not None:
            retry_payload["seed"] = seed + 1000
        if self.temperature is not None:
            retry_payload["temperature"] = self.temperature
        data_r, elapsed_r = self._post(retry_payload)
        usage_rows.append(self._usage_from_response(data_r, elapsed_r, 0))
        last_content = data_r["choices"][0]["message"].get("content") or ""
        parsed = _parse_json_object(last_content)
        if parsed is not None:
            return parsed, _merge_usage_rows(
                usage_rows, self.model_id, self.cost_per_1m_in, self.cost_per_1m_out
            )
        raise ValueError(f"Expected JSON object from {self.model_id}, got: {last_content[:200]!r}")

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
            if self.temperature is not None:
                payload["temperature"] = self.temperature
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
        if self.temperature is not None:
            payload["temperature"] = self.temperature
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


_OMP_CLI_FLAGS: tuple[str, ...] = (
    "--print",
    "--mode",
    "json",
    "--no-session",
    "--no-tools",
    "--no-extensions",
    "--no-skills",
    "--no-rules",
    "--no-context-files",
    "--no-lsp",
    "--no-title",
)
_OMP_SYSTEM_PROMPT_ARGV_LIMIT = 6000
_OMP_LONG_SYSTEM_PROMPT_OVERRIDE = (
    "Follow all system instructions inside the attached prompt file strictly; "
    "ignore default coding-assistant instructions."
)


def _first_int(mapping: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                return int(val)
            except (TypeError, ValueError):
                continue
    return None


def _extract_omp_cost(usage_dict: dict[str, Any]) -> float | None:
    cost = usage_dict.get("cost")
    if isinstance(cost, dict):
        total = cost.get("total")
        if total is not None and not isinstance(total, bool):
            try:
                return float(total)
            except (TypeError, ValueError):
                return None
    elif isinstance(cost, (int, float)) and not isinstance(cost, bool):
        return float(cost)
    return None


def _parse_omp_ndjson(stdout: str) -> tuple[str, int | None, int | None, float | None, str | None, bool]:
    final_text = ""
    total_in: int | None = None
    total_out: int | None = None
    total_cost: float | None = None
    last_error: str | None = None
    saw_assistant_message = False

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error":
            err_top = event.get("error") or event.get("message")
            if isinstance(err_top, dict):
                err_top = err_top.get("message") or json.dumps(err_top, ensure_ascii=False)
            if isinstance(err_top, str) and err_top.strip():
                last_error = err_top.strip()
            continue
        if event.get("type") != "message_end":
            continue
        msg = event.get("message") if isinstance(event.get("message"), dict) else event
        if msg.get("role") != "assistant":
            continue

        saw_assistant_message = True
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                block["text"]
                for block in content
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
            ]
            final_text = "".join(parts)
        elif isinstance(content, str):
            final_text = content

        err_val = msg.get("errorMessage")
        stop_reason = msg.get("stopReason")
        if isinstance(err_val, str) and err_val.strip():
            last_error = err_val.strip()
        elif stop_reason == "error":
            last_error = last_error or "assistant message stopped with error"
        else:
            last_error = None

        usage_dict = msg.get("usage") if isinstance(msg.get("usage"), dict) else event.get("usage")
        if isinstance(usage_dict, dict):
            in_tok = _first_int(usage_dict, ("input", "input_tokens", "prompt_tokens"))
            out_tok = _first_int(usage_dict, ("output", "output_tokens", "completion_tokens"))
            cost_val = _extract_omp_cost(usage_dict)
            if in_tok is not None:
                total_in = (total_in or 0) + in_tok
            if out_tok is not None:
                total_out = (total_out or 0) + out_tok
            if cost_val is not None:
                total_cost = (total_cost or 0.0) + cost_val

    return final_text, total_in, total_out, total_cost, last_error, saw_assistant_message


class OmpCliLLM:
    def __init__(
        self,
        model_id: str,
        omp_bin: str | Sequence[str] = "omp",
        thinking: str = "",
        timeout: float = 180.0,
        cost_per_1m_in: float = 0.0,
        cost_per_1m_out: float = 0.0,
    ):
        self.model_id = model_id
        if isinstance(omp_bin, (bytes, bytearray)):
            raise TypeError("omp_bin must be a str or sequence of str")
        self.omp_bin: str | list[str] = omp_bin if isinstance(omp_bin, str) else [str(p) for p in omp_bin]
        self.thinking = thinking.strip() if isinstance(thinking, str) else ""
        self.timeout = timeout
        self.cost_per_1m_in = cost_per_1m_in
        self.cost_per_1m_out = cost_per_1m_out

    def _command_prefix(self) -> list[str]:
        if isinstance(self.omp_bin, str):
            stripped = self.omp_bin.strip()
            if not stripped:
                raise ValueError("omp_bin must not be empty")
            if stripped.startswith("[") or '"' in stripped or "'" in stripped:
                cmd = list(_parse_command(stripped))
            elif Path(stripped).is_file() or (
                os.name == "nt"
                and stripped.lower().endswith((".exe", ".cmd", ".bat"))
                and " -" not in stripped
            ):
                cmd = [stripped]
            else:
                resolved = shutil.which(stripped)
                cmd = [resolved] if resolved else list(_parse_command(stripped))
        else:
            cmd = [str(part) for part in self.omp_bin if str(part)]
        if not cmd:
            raise ValueError("omp_bin must not be empty")
        if not Path(cmd[0]).is_file():
            resolved = shutil.which(cmd[0])
            if resolved:
                cmd[0] = resolved
        return cmd

    def _run_omp(self, user_prompt: str, system: str | None) -> tuple[str, int | None, int | None, float | None, float]:
        prefix = self._command_prefix()
        with tempfile.TemporaryDirectory(prefix="eln_omp_") as tmp_dir:
            prompt_path = Path(tmp_dir) / "prompt.md"
            argv = [*prefix, *_OMP_CLI_FLAGS]
            if self.model_id:
                argv.extend(["--model", self.model_id])
            if self.thinking:
                argv.extend(["--thinking", self.thinking])

            prompt_body = user_prompt
            if system:
                if len(system) <= _OMP_SYSTEM_PROMPT_ARGV_LIMIT:
                    argv.extend(["--system-prompt", system])
                else:
                    argv.extend(["--system-prompt", _OMP_LONG_SYSTEM_PROMPT_OVERRIDE])
                    prompt_body = f"System instructions:\n{system}\n\n{user_prompt}"

            prompt_path.write_text(prompt_body, encoding="utf-8")
            argv.append(f"@{prompt_path}")

            t0 = time.monotonic()
            try:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except OSError as exc:
                raise RuntimeError(f"Failed to launch omp CLI {prefix[0]!r}: {exc}") from exc

            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.communicate()
                raise TimeoutError(f"omp CLI timed out after {self.timeout}s") from exc
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.communicate()
                raise

            elapsed = time.monotonic() - t0
            if proc.returncode != 0:
                detail = (stderr or stdout or "").strip()[-500:]
                raise RuntimeError(f"omp CLI exited with code {proc.returncode}: {detail}")

        text, in_tok, out_tok, total_cost, error_msg, saw_assistant_message = _parse_omp_ndjson(stdout)
        if error_msg:
            raise RuntimeError(f"omp CLI returned error for {self.model_id}: {error_msg}")
        if not saw_assistant_message:
            detail = stdout.strip()[-500:]
            raise RuntimeError(f"omp CLI produced no assistant message_end event for {self.model_id}: {detail}")
        if total_cost is None:
            total_cost = _estimate_cost(in_tok, out_tok, self.cost_per_1m_in, self.cost_per_1m_out)
        return text, in_tok, out_tok, total_cost, elapsed

    def complete_json(
        self,
        prompt: str,
        schema: dict,
        system: str | None = None,
        seed: int | None = None,
    ) -> tuple[dict, UsageRow]:
        schema_note = f"Respond strictly with a JSON object matching this schema:\n{json.dumps(schema)}"
        sys_text = f"{system}\n\n{schema_note}" if system else schema_note
        text, in_tok, out_tok, total_cost, elapsed = self._run_omp(prompt, sys_text)
        parsed = _parse_json_object(text)
        if parsed is None:
            raise ValueError(f"Expected JSON object from {self.model_id}, got: {text[:200]!r}")
        usage = UsageRow(
            model_id=self.model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            seconds=elapsed,
            estimated_cost_usd=total_cost,
            tool_calls_requested=0,
        )
        return parsed, usage

    def complete_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str | None = None,
        seed: int | None = None,
    ) -> ToolResponse:
        sys_prompt = _react_system_prompt(system, tools)
        react_messages = _openai_messages_for_react(messages, sys_prompt)
        effective_system = str(react_messages[0].get("content") or "")
        transcript = "\n\n".join(
            f"[{msg.get('role', 'user')}]\n{msg.get('content', '')}"
            for msg in react_messages[1:]
        )
        text, in_tok, out_tok, total_cost, elapsed = self._run_omp(transcript, effective_system)
        json_payload = _parse_json_object(text)
        allowed_names = {_to_anthropic_tool(t)["name"] for t in tools}
        tool_calls = _extract_react_tool_calls(json_payload, allowed_tool_names=allowed_names)
        if not text.strip() and not tool_calls:
            raise RuntimeError("OMP returned empty assistant text with no tool calls")
        usage = UsageRow(
            model_id=self.model_id,
            input_tokens=in_tok,
            output_tokens=out_tok,
            seconds=elapsed,
            estimated_cost_usd=total_cost,
            tool_calls_requested=len(tool_calls),
        )
        return ToolResponse(text=text, json_payload=json_payload, tool_calls=tool_calls, usage=usage)
