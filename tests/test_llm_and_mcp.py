from __future__ import annotations

import json

import httpx
import pytest

from eln_agent_v2.config import load_config
from eln_agent_v2.llm import (
    AnthropicMessagesLLM,
    LLMProtocol,
    OpenAICompatibleLLM,
    ScriptedLLM,
    ToolResponse,
    UsageRow,
)
from eln_agent_v2.mcp_client import WRITE_TOOLS, CallLog, MCPError, StdioMCP


def test_openai_compatible_and_anthropic_parse_usage_and_tools(httpx_mock_transport):
    captured_oai: list[dict] = []

    def oai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_oai.append(body)
        if body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Checking items.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "list_items",
                                            "arguments": json.dumps({"project_id": 4}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 50},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
        )

    llm = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="local-qwen",
        api_key="test-key",
        cost_per_1m_in=1.0,
        cost_per_1m_out=2.0,
        transport=httpx_mock_transport(oai_handler),
    )
    assert isinstance(llm, LLMProtocol)

    out, usage = llm.complete_json("ping", {"type": "object"}, seed=7)
    assert out == {"ok": True}
    assert usage.model_id == "local-qwen"
    assert usage.input_tokens == 120 and usage.output_tokens == 30 and usage.seconds >= 0.0
    assert usage.tool_calls_requested == 0
    assert usage.estimated_cost_usd == pytest.approx((120 * 1.0 + 30 * 2.0) / 1_000_000)
    assert captured_oai[0]["seed"] == 7

    tools = [{"name": "list_items", "description": "List items", "input_schema": {"type": "object"}}]
    resp = llm.complete_tools([{"role": "user", "content": "list"}], tools=tools, seed=11)
    assert isinstance(resp, ToolResponse)
    assert resp.text == "Checking items."
    assert resp.tool_calls == [{"id": "call_1", "name": "list_items", "arguments": {"project_id": 4}}]
    assert resp.usage.input_tokens == 200 and resp.usage.output_tokens == 50
    assert resp.usage.tool_calls_requested == 1
    assert captured_oai[1]["seed"] == 11

    captured_ant: list[dict] = []

    def ant_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "ant-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        body = json.loads(request.content.decode("utf-8"))
        captured_ant.append(body)
        if body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "text", "text": "Inspecting"},
                        {"type": "tool_use", "id": "toolu_1", "name": "list_items", "input": {"limit": 5}},
                    ],
                    "usage": {"input_tokens": 150, "output_tokens": 40},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "usage": {"input_tokens": 120, "output_tokens": 30},
            },
        )

    ant = AnthropicMessagesLLM(
        model_id="claude-sonnet-5-5",
        api_key="ant-key",
        cost_per_1m_in=3.0,
        cost_per_1m_out=15.0,
        transport=httpx_mock_transport(ant_handler),
    )
    assert isinstance(ant, LLMProtocol)

    ant_out, ant_usage = ant.complete_json("ping", {"type": "object"})
    assert ant_out == {"ok": True}
    assert ant_usage.input_tokens == 120 and ant_usage.output_tokens == 30 and ant_usage.seconds >= 0.0
    assert ant_usage.estimated_cost_usd == pytest.approx((120 * 3.0 + 30 * 15.0) / 1_000_000)

    ant_resp = ant.complete_tools([{"role": "user", "content": "list"}], tools=tools)
    assert ant_resp.text == "Inspecting"
    assert ant_resp.tool_calls == [{"id": "toolu_1", "name": "list_items", "arguments": {"limit": 5}}]
    assert ant_resp.usage.input_tokens == 150 and ant_resp.usage.output_tokens == 40
    assert ant_resp.usage.tool_calls_requested == 1


def test_openai_compatible_react_fallback_when_native_tools_disabled(httpx_mock_transport):
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '```json\n{"action": "list_items", "arguments": {"folder_id": 9}}\n```',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 25},
            },
        )

    llm = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="strata-local",
        enable_native_tools=False,
        transport=httpx_mock_transport(handler),
    )
    tools = [{"name": "list_items", "description": "List items", "input_schema": {"type": "object"}}]
    resp = llm.complete_tools([{"role": "user", "content": "q"}], tools=tools, seed=3)
    assert "tools" not in captured[0]
    assert captured[0]["seed"] == 3
    assert resp.tool_calls[0]["name"] == "list_items"
    assert resp.tool_calls[0]["arguments"] == {"folder_id": 9}
    assert resp.usage.tool_calls_requested == 1


def test_scripted_llm_callable_and_iterable():
    seq_llm = ScriptedLLM(
        [
            {"answer": 42},
            ToolResponse(
                text="calling",
                json_payload=None,
                tool_calls=[{"id": "c1", "name": "list_items", "arguments": {}}],
                usage=UsageRow("scripted", 10, 5, 0.01, 0.0, 1),
            ),
        ]
    )
    data, usage = seq_llm.complete_json("p", {"type": "object"})
    assert data == {"answer": 42}
    assert usage.model_id == "scripted"
    tr = seq_llm.complete_tools([{"role": "user", "content": "hi"}], tools=[])
    assert tr.tool_calls[0]["name"] == "list_items"

    fn_llm = ScriptedLLM(lambda payload, spec: {"echo": payload, "tool_calls": [{"id": "c2", "name": "get_item", "arguments": {"id": 1}}]})
    tr2 = fn_llm.complete_tools([{"role": "user", "content": "go"}], tools=[])
    assert tr2.tool_calls[0]["name"] == "get_item"
    assert tr2.usage.tool_calls_requested == 1


def test_stdio_mcp_refuses_write_tools_in_read_only_mode(fake_mcp_server_script):
    argv, log_file = fake_mcp_server_script
    call_log = CallLog()
    with StdioMCP("eln", argv, call_log) as mcp:
        for tool in ("add_value", "create_series", "update_series_plan", "delete_file"):
            assert tool in WRITE_TOOLS
            with pytest.raises(MCPError) as exc_info:
                mcp.call(tool, item_id=1)
            assert exc_info.value.kind == "unauthorized"
            assert exc_info.value.tool == tool

        assert not log_file.exists()
        assert mcp.unauthorized_attempts == ["add_value", "create_series", "update_series_plan", "delete_file"]
        assert len(call_log.failures()) == 4

        result = mcp.call("list_items", limit=3)
        assert result == {"tool": "list_items", "args": {"limit": 3}}
        assert call_log.count("eln") == 5

    assert log_file.exists()
    written = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert written == [{"name": "list_items", "arguments": {"limit": 3}}]


def test_stdio_mcp_allowed_writes_allowlist_and_limits(fake_mcp_server_script):
    argv, _ = fake_mcp_server_script
    call_log = CallLog()
    with StdioMCP(
        "eln",
        argv,
        call_log,
        allowed_writes={"add_value"},
        tool_allowlist={"add_value", "huge", "boom"},
        max_response_chars=100,
    ) as mcp:
        res = mcp.call("add_value", value=1.5)
        assert res == {"tool": "add_value", "args": {"value": 1.5}}

        with pytest.raises(MCPError) as exc_allow:
            mcp.call("list_items")
        assert exc_allow.value.kind == "unauthorized"

        with pytest.raises(MCPError) as exc_big:
            mcp.call("huge")
        assert exc_big.value.kind == "too_large"

        with pytest.raises(MCPError) as exc_err:
            mcp.call("boom")
        assert exc_err.value.kind == "tool_error"


def test_config_loads_from_env():
    cfg = load_config(
        {
            "ELN_AGENT_LLM_PROVIDER": "anthropic",
            "ELN_AGENT_LLM_MODEL": "claude-sonnet-5-5",
            "ANTHROPIC_API_KEY": "sk-test",
            "ELN_AGENT_NATIVE_TOOLS": "false",
            "ELN_AGENT_MCP_TIMEOUT": "45",
        }
    )
    assert cfg.llm_provider == "anthropic"
    assert cfg.llm_model == "claude-sonnet-5-5"
    assert cfg.llm_api_key == "sk-test"
    assert cfg.llm_enable_native_tools is False
    assert cfg.mcp_timeout == 45.0
