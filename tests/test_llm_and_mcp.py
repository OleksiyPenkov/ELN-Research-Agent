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


def test_anthropic_multi_turn_tool_loop_payload(httpx_mock_transport):
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "text", "text": "Fetching both items."},
                        {"type": "tool_use", "id": "toolu_a", "name": "get_item", "input": {"id": 1}},
                        {"type": "tool_use", "id": "toolu_b", "name": "get_item", "input": {"id": 2}},
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 45},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Both items retrieved."}],
                "usage": {"input_tokens": 220, "output_tokens": 20},
            },
        )

    ant = AnthropicMessagesLLM(
        model_id="claude-sonnet-5-5",
        api_key="ant-key",
        transport=httpx_mock_transport(handler),
    )
    tools = [{"name": "get_item", "description": "Get item", "input_schema": {"type": "object"}}]
    messages: list[dict] = [{"role": "user", "content": "Compare items 1 and 2."}]
    turn1 = ant.complete_tools(messages, tools=tools)
    assert len(turn1.tool_calls) == 2

    messages.append({"role": "assistant", "content": turn1.text, "tool_calls": turn1.tool_calls})
    messages.append({"role": "tool", "tool_call_id": "toolu_a", "content": '{"id": 1}'})
    messages.append({"role": "tool", "tool_call_id": "toolu_b", "content": '{"id": 2}'})

    turn2 = ant.complete_tools(messages, tools=tools)
    assert turn2.text == "Both items retrieved."
    assert turn2.tool_calls == []

    second_msgs = captured[1]["messages"]
    assert [m["role"] for m in second_msgs] == ["user", "assistant", "user"]
    assert second_msgs[1]["content"] == [
        {"type": "text", "text": "Fetching both items."},
        {"type": "tool_use", "id": "toolu_a", "name": "get_item", "input": {"id": 1}},
        {"type": "tool_use", "id": "toolu_b", "name": "get_item", "input": {"id": 2}},
    ]
    assert second_msgs[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_a", "content": '{"id": 1}'},
        {"type": "tool_result", "tool_use_id": "toolu_b", "content": '{"id": 2}'},
    ]


def test_react_fallback_does_not_misclassify_final_json_with_name(httpx_mock_transport):
    responses = iter(
        [
            '{"name": "Specimen-01", "thickness_A": 42.5}',
            '{"final": "Summary ready", "action": "list_items", "name": "Specimen-01"}',
            '{"name": "list_items", "arguments": {"limit": 5}}',
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": next(responses)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15},
            },
        )

    llm = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="strata-local",
        enable_native_tools=False,
        transport=httpx_mock_transport(handler),
    )
    tools = [{"name": "list_items", "description": "List items", "input_schema": {"type": "object"}}]

    r1 = llm.complete_tools([{"role": "user", "content": "q"}], tools=tools)
    assert r1.tool_calls == []
    assert r1.json_payload == {"name": "Specimen-01", "thickness_A": 42.5}

    r2 = llm.complete_tools([{"role": "user", "content": "q"}], tools=tools)
    assert r2.tool_calls == []
    assert r2.json_payload is not None and r2.json_payload["final"] == "Summary ready"

    r3 = llm.complete_tools([{"role": "user", "content": "q"}], tools=tools)
    assert r3.tool_calls == []


def test_config_loads_from_env():
    from pathlib import Path
    from eln_agent_v2 import mcp_client
    from eln_agent_v2.config import _parse_command

    assert not hasattr(mcp_client, "FailureList")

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

    win_exe = "tools\\eln-community\\mcp_server.exe"
    plugins_dir = "tools\\eln-community\\plugins"
    v1_dir = "src_ref\\eln_agent"
    cfg_strata = load_config(
        {
            "STRATA_BASE_URL": "http://127.0.0.1:9090/v1",
            "ELN_COMMUNITY_MCP_EXE": win_exe,
            "ELN_COMMUNITY_PLUGINS": plugins_dir,
            "ELN_V1_SRC": v1_dir,
        }
    )
    assert cfg_strata.llm_base_url == "http://127.0.0.1:9090/v1"
    assert cfg_strata.strata_base_url == "http://127.0.0.1:9090/v1"
    assert cfg_strata.eln_community_mcp_exe == win_exe
    assert cfg_strata.eln_mcp_command == (win_exe,)
    assert cfg_strata.eln_community_plugins == Path(plugins_dir)
    assert cfg_strata.eln_v1_src == Path(v1_dir)

    parsed_cmd = _parse_command('"Program Files\\ELN\\mcp.exe" --stdio --dir tools\\db', posix=False)
    assert parsed_cmd == ("Program Files\\ELN\\mcp.exe", "--stdio", "--dir", "tools\\db")


def test_anthropic_coalesces_same_role_messages_and_omits_empty_tools(httpx_mock_transport):
    captured_ant: list[dict] = []

    def ant_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_ant.append(body)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Budget synthesis done."}],
                "usage": {"input_tokens": 50, "output_tokens": 10},
            },
        )

    ant = AnthropicMessagesLLM(
        model_id="claude-sonnet-5-5",
        api_key="ant-key",
        transport=httpx_mock_transport(ant_handler),
    )
    budget_messages = [
        {"role": "user", "content": "Inspect item 1."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "toolu_1", "name": "get_item", "arguments": {"item_id": 1}}],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": '{"id": 1}'},
        {"role": "user", "content": "Tool budget reached. Provide your final answer now."},
    ]
    resp = ant.complete_tools(budget_messages, tools=[])
    assert resp.text == "Budget synthesis done."
    assert "tools" not in captured_ant[0]
    sent_msgs = captured_ant[0]["messages"]
    assert [m["role"] for m in sent_msgs] == ["user", "assistant", "user"]
    assert sent_msgs[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"id": 1}'},
        {"type": "text", "text": "Tool budget reached. Provide your final answer now."},
    ]

    _, merged_users = ant._convert_messages(
        [
            {"role": "user", "content": "First part."},
            {"role": "user", "content": "Second part."},
        ],
        system=None,
    )
    assert merged_users == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "First part."},
                {"type": "text", "text": "Second part."},
            ],
        }
    ]

    captured_oai: list[dict] = []

    def oai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_oai.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "No tools reply."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )

    oai = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="local-qwen",
        enable_native_tools=True,
        transport=httpx_mock_transport(oai_handler),
    )
    oai_resp = oai.complete_tools([{"role": "user", "content": "hello"}], tools=[])
    assert oai_resp.text == "No tools reply."
    assert "tools" not in captured_oai[0]
    assert "tool_choice" not in captured_oai[0]



def test_openai_compatible_llm_temperature_and_config_parsing(httpx_mock_transport):
    from eln_agent_v2.config import load_config

    assert load_config({}).llm_temperature == pytest.approx(0.2)
    assert load_config({"ELN_AGENT_LLM_TEMPERATURE": "0.0"}).llm_temperature == pytest.approx(0.0)
    assert load_config({"ELN_AGENT_LLM_TEMPERATURE": "none"}).llm_temperature is None

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    oai = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="local-inkling",
        temperature=0.2,
        transport=httpx_mock_transport(handler),
    )
    parsed, _ = oai.complete_json("ping", {"type": "object"})
    assert parsed == {"ok": True}
    oai.complete_tools([{"role": "user", "content": "hi"}], tools=[])
    assert captured[0]["temperature"] == pytest.approx(0.2)
    assert captured[1]["temperature"] == pytest.approx(0.2)


def test_parse_json_object_repairs_invalid_latex_escapes_preserving_valid():
    from eln_agent_v2.llm import _parse_json_object

    raw = r'{"direct_answer": "Shift is \Delta = 4.2 \AA\nLine \"quoted\" \\kept \u00b1 0.1"}'
    parsed = _parse_json_object(raw)
    assert parsed is not None
    ans = parsed["direct_answer"]
    assert "\\Delta = 4.2 \\AA" in ans
    assert "\nLine " in ans
    assert '"quoted"' in ans
    assert "\\kept" in ans
    assert "\u00b1 0.1" in ans


def test_openai_compatible_llm_complete_json_502_structured_output_recovery(httpx_mock_transport):
    captured_unforced: list[dict] = []

    def handler_unforced(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_unforced.append(body)
        if "response_format" in body:
            return httpx.Response(
                502,
                json={"error": {"code": "structured_output_failed", "message": "invalid \\escape"}},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": r'{"direct_answer": "4.2 \AA"}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    oai_unforced = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="local-inkling",
        temperature=0.6,
        transport=httpx_mock_transport(handler_unforced),
    )
    parsed1, usage1 = oai_unforced.complete_json("ping", {"type": "object"}, seed=2)
    assert parsed1 == {"direct_answer": "4.2 \\AA"}
    assert len(captured_unforced) == 2
    assert "response_format" not in captured_unforced[1]
    assert captured_unforced[1]["seed"] == 2
    assert usage1.input_tokens == 100
    assert usage1.output_tokens == 20

    captured_retry: list[dict] = []

    def handler_seed_retry(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_retry.append(body)
        if len(captured_retry) == 1:
            return httpx.Response(
                502,
                json={"error": {"code": "structured_output_failed", "message": "not json"}},
            )
        if len(captured_retry) == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "## Plain markdown prose"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": '{"direct_answer": "Recovered"}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            },
        )

    oai_retry = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="local-inkling",
        temperature=0.6,
        transport=httpx_mock_transport(handler_seed_retry),
    )
    parsed2, usage2 = oai_retry.complete_json("ping", {"type": "object"}, seed=2)
    assert parsed2 == {"direct_answer": "Recovered"}
    assert len(captured_retry) == 3
    assert captured_retry[2]["seed"] == 1002
    assert "CRITICAL: Return ONLY a single valid JSON object" in captured_retry[2]["messages"][0]["content"]
    assert usage2.input_tokens == 220
    assert usage2.output_tokens == 25

    def handler_bad_502(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": {"code": "bad_gateway", "message": "upstream down"}})

    oai_bad = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8081/v1",
        model_id="local-inkling",
        transport=httpx_mock_transport(handler_bad_502),
    )
    with pytest.raises(httpx.HTTPStatusError):
        oai_bad.complete_json("ping", {"type": "object"}, seed=2)
