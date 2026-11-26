from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from eln_agent_v2 import OmpCliLLM as TopLevelOmpCliLLM
from eln_agent_v2.config import AgentConfig, load_config
from eln_agent_v2.evaluation.cli import _build_llm_from_config
from eln_agent_v2.llm import LLMProtocol, OmpCliLLM, ToolResponse, UsageRow


def _is_pid_running(pid: int) -> bool:
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _write_fake_omp_shim(tmp_path: Path, log_path: Path) -> Path:
    shim = tmp_path / "fake_omp.py"
    shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"LOG_PATH = Path({str(log_path)!r})",
                "argv = sys.argv[1:]",
                "prompt_text = ''",
                "for arg in argv:",
                "    if arg.startswith('@'):",
                "        prompt_text = Path(arg[1:]).read_text(encoding='utf-8')",
                "with LOG_PATH.open('a', encoding='utf-8') as f:",
                "    f.write(json.dumps({'argv': argv, 'prompt_text': prompt_text}) + '\\n')",
                "if 'ping_multi_usage' in prompt_text:",
                "    events = [",
                "        {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'draft'}], 'usage': {'input_tokens': 100, 'output_tokens': 20}}},",
                "        {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'checking'}, {'type': 'text', 'text': '{\"final_ok\": true}'}], 'usage': {'prompt_tokens': 50, 'completion_tokens': 10}}},",
                "    ]",
                "elif 'ping_react_final' in prompt_text:",
                "    events = [",
                "        {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': '{\"final\": \"Done inspecting.\"}'}], 'usage': {'input': 80, 'output': 15, 'cost': {'total': 0.0002}}}},",
                "    ]",
                "elif 'ping_react_tool' in prompt_text:",
                "    events = [",
                "        {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'need item list'}, {'type': 'text', 'text': '```json\\n{\"action\": \"list_items\", \"arguments\": {\"project_id\": 1}}\\n```'}], 'usage': {'input': 120, 'output': 30, 'cost': {'total': 0.0005}}}},",
                "    ]",
                "else:",
                "    sys.stdout.write('non-json startup noise\\n')",
                "    events = [",
                "        {'type': 'turn_start'},",
                "        {'type': 'message_end', 'message': {'role': 'user', 'content': [{'type': 'text', 'text': prompt_text}]}},",
                "        {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'internal reasoning'}, {'type': 'text', 'text': '{\"status\": \"ok\", \"count\": 3}'}], 'usage': {'input': 210, 'output': 45, 'cost': {'total': 0.0012}}}},",
                "    ]",
                "for ev in events:",
                "    sys.stdout.write(json.dumps(ev) + '\\n')",
                "sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    return shim


def test_omp_cli_llm_parses_json_events_usage_and_react_tools(tmp_path: Path):
    log_path = tmp_path / "omp_calls.jsonl"
    shim = _write_fake_omp_shim(tmp_path, log_path)

    llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(shim)],
        thinking="high",
        timeout=30.0,
        cost_per_1m_in=2.0,
        cost_per_1m_out=6.0,
    )
    assert isinstance(llm, LLMProtocol)

    out, usage = llm.complete_json("ping_json", {"type": "object"}, system="Be precise.")
    assert out == {"status": "ok", "count": 3}
    assert isinstance(usage, UsageRow)
    assert usage.model_id == "deepseek/deepseek-flash"
    assert usage.input_tokens == 210
    assert usage.output_tokens == 45
    assert usage.seconds >= 0.0
    assert usage.estimated_cost_usd == pytest.approx(0.0012)
    assert usage.tool_calls_requested == 0

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    argv0 = calls[0]["argv"]
    for flag in (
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
    ):
        assert flag in argv0
    assert argv0[argv0.index("--model") + 1] == "deepseek/deepseek-flash"
    assert argv0[argv0.index("--thinking") + 1] == "high"
    assert "--system-prompt" in argv0
    assert "Be precise." in argv0[argv0.index("--system-prompt") + 1]
    assert any(a.startswith("@") for a in argv0)
    assert calls[0]["prompt_text"] == "ping_json"

    long_sys = "S" * 6500
    out_multi, usage_multi = llm.complete_json("ping_multi_usage", {"type": "object"}, system=long_sys)
    assert out_multi == {"final_ok": True}
    assert usage_multi.input_tokens == 150
    assert usage_multi.output_tokens == 30
    assert usage_multi.estimated_cost_usd == pytest.approx((150 * 2.0 + 30 * 6.0) / 1_000_000.0)

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert "--system-prompt" in calls[1]["argv"]
    override_sp = calls[1]["argv"][calls[1]["argv"].index("--system-prompt") + 1]
    assert "attached prompt file" in override_sp
    assert len(override_sp) < 500
    assert long_sys in calls[1]["prompt_text"]
    assert "ping_multi_usage" in calls[1]["prompt_text"]

    tools = [{"name": "list_items", "description": "List items", "input_schema": {"type": "object"}}]
    resp1 = llm.complete_tools(
        [{"role": "user", "content": "ping_react_tool"}],
        tools=tools,
        system="Use tools.",
    )
    assert isinstance(resp1, ToolResponse)
    assert resp1.tool_calls == [{"id": "react_1", "name": "list_items", "arguments": {"project_id": 1}}]
    assert resp1.usage.tool_calls_requested == 1
    assert resp1.usage.estimated_cost_usd == pytest.approx(0.0005)

    resp2 = llm.complete_tools(
        [
            {"role": "user", "content": "ping_react_tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "react_1", "name": "list_items", "arguments": {"project_id": 1}}],
            },
            {
                "role": "tool",
                "name": "list_items",
                "tool_call_id": "react_1",
                "content": '{"items": []}',
            },
            {"role": "user", "content": "ping_react_final"},
        ],
        tools=tools,
        system="Use tools.",
    )
    assert resp2.tool_calls == []
    assert resp2.usage.tool_calls_requested == 0
    assert resp2.json_payload == {"final": "Done inspecting."}

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert "[tool_result:list_items]" in calls[3]["prompt_text"]


def test_omp_cli_llm_handles_timeout_and_non_json_output(tmp_path: Path):
    fail_shim = tmp_path / "fail_omp.py"
    fail_shim.write_text(
        "\n".join(
            [
                "import sys",
                "sys.stderr.write('authentication failed\\n')",
                "sys.exit(2)",
            ]
        ),
        encoding="utf-8",
    )
    fail_llm = OmpCliLLM(model_id="deepseek/deepseek-flash", omp_bin=[sys.executable, str(fail_shim)])
    with pytest.raises(RuntimeError, match="exit"):
        fail_llm.complete_json("ping", {"type": "object"})

    bad_json_shim = tmp_path / "bad_json_omp.py"
    bad_json_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "ev = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'not valid json at all'}], 'usage': {'input': 10, 'output': 5}}}",
                "sys.stdout.write(json.dumps(ev) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    bad_json_llm = OmpCliLLM(model_id="deepseek/deepseek-flash", omp_bin=[sys.executable, str(bad_json_shim)])
    with pytest.raises(ValueError, match="Expected JSON object"):
        bad_json_llm.complete_json("ping", {"type": "object"})

    err_event_shim = tmp_path / "err_event_omp.py"
    err_event_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "sys.stdout.write(json.dumps({'type': 'error', 'message': 'rate limit exceeded'}) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    err_event_llm = OmpCliLLM(model_id="deepseek/deepseek-flash", omp_bin=[sys.executable, str(err_event_shim)])
    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        err_event_llm.complete_json("ping", {"type": "object"})

    malformed_ndjson_shim = tmp_path / "malformed_ndjson_omp.py"
    malformed_ndjson_shim.write_text(
        "\n".join(
            [
                "import sys",
                "sys.stdout.write('plain text without ndjson\\n{\"type\": \"message_end\", \"truncated\"\\n')",
            ]
        ),
        encoding="utf-8",
    )
    malformed_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(malformed_ndjson_shim)],
    )
    with pytest.raises(RuntimeError, match="no assistant message_end"):
        malformed_llm.complete_tools(
            [{"role": "user", "content": "ping"}],
            tools=[{"name": "list_items", "description": "List items", "input_schema": {"type": "object"}}],
        )
    with pytest.raises(RuntimeError, match="no assistant message_end"):
        malformed_llm.complete_json("ping", {"type": "object"})

    partial_err_shim = tmp_path / "partial_err_omp.py"
    partial_err_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "ev = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'partial output'}], 'errorMessage': 'stream interrupted', 'stopReason': 'error'}}",
                "sys.stdout.write(json.dumps(ev) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    partial_err_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(partial_err_shim)],
    )
    with pytest.raises(RuntimeError, match="stream interrupted"):
        partial_err_llm.complete_tools([{"role": "user", "content": "ping"}], tools=[])

    trailing_err_shim = tmp_path / "trailing_err_omp.py"
    trailing_err_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "ev1 = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': '{\"ok\": true}'}], 'stopReason': 'stop'}}",
                "ev2 = {'type': 'error', 'message': 'post-turn failure'}",
                "sys.stdout.write(json.dumps(ev1) + '\\n' + json.dumps(ev2) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    trailing_err_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(trailing_err_shim)],
    )
    with pytest.raises(RuntimeError, match="post-turn failure"):
        trailing_err_llm.complete_json("ping", {"type": "object"})

    stop_err_shim = tmp_path / "stop_err_omp.py"
    stop_err_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "ev1 = {'type': 'error', 'message': 'upstream failure'}",
                "ev2 = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'partial'}], 'stopReason': 'error'}}",
                "sys.stdout.write(json.dumps(ev1) + '\\n' + json.dumps(ev2) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    stop_err_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(stop_err_shim)],
    )
    with pytest.raises(RuntimeError, match="upstream failure"):
        stop_err_llm.complete_tools([{"role": "user", "content": "ping"}], tools=[])

    recovered_shim = tmp_path / "recovered_omp.py"
    recovered_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "ev1 = {'type': 'error', 'message': 'transient error'}",
                "ev2 = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': '{\"recovered\": true}'}], 'stopReason': 'stop', 'usage': {'input': 10, 'output': 5}}}",
                "sys.stdout.write(json.dumps(ev1) + '\\n' + json.dumps(ev2) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    recovered_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(recovered_shim)],
    )
    recovered_out, _ = recovered_llm.complete_json("ping", {"type": "object"})
    assert recovered_out == {"recovered": True}

    pid_file = tmp_path / "sleep.pid"
    sleep_shim = tmp_path / "sleep_omp.py"
    sleep_shim.write_text(
        "\n".join(
            [
                "import os, time",
                "from pathlib import Path",
                f"Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')",
                "time.sleep(30)",
            ]
        ),
        encoding="utf-8",
    )
    slow_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(sleep_shim)],
        timeout=0.3,
    )
    with pytest.raises((TimeoutError, subprocess.TimeoutExpired)):
        slow_llm.complete_json("ping", {"type": "object"})

    assert pid_file.is_file()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    while _is_pid_running(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _is_pid_running(child_pid)


def test_config_and_cli_load_omp_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    assert TopLevelOmpCliLLM is OmpCliLLM
    default_cfg = AgentConfig()
    assert default_cfg.omp_bin == "omp"
    assert default_cfg.llm_thinking == ""

    spaced_dir = tmp_path / "OMP Suite"
    spaced_dir.mkdir()
    spaced_exe = spaced_dir / "omp.exe"
    spaced_exe.write_text("", encoding="utf-8")

    cfg = load_config(
        {
            "ELN_AGENT_LLM_PROVIDER": "omp",
            "ELN_AGENT_LLM_MODEL": "Qwen/Strata",
            "ELN_AGENT_OMP_BIN": f'"{spaced_exe}"',
            "ELN_AGENT_THINKING": "medium",
            "ELN_AGENT_LLM_TIMEOUT": "240",
            "ELN_AGENT_COST_PER_1M_IN": "0.5",
            "ELN_AGENT_COST_PER_1M_OUT": "1.5",
        }
    )
    assert cfg.llm_provider == "omp"
    assert cfg.llm_model == "Qwen/Strata"
    assert cfg.omp_bin == str(spaced_exe)
    assert cfg.llm_thinking == "medium"
    assert cfg.llm_timeout == 240.0

    monkeypatch.setenv("ELN_AGENT_LLM_PROVIDER", "omp")
    monkeypatch.setenv("ELN_AGENT_LLM_MODEL", "deepseek/deepseek-flash")
    monkeypatch.setenv("ELN_AGENT_OMP_BIN", f'"{spaced_exe}"')
    monkeypatch.setenv("ELN_AGENT_THINKING", "low")
    monkeypatch.setenv("ELN_AGENT_LLM_TIMEOUT", "180")
    monkeypatch.setenv("ELN_AGENT_COST_PER_1M_IN", "0.25")
    monkeypatch.setenv("ELN_AGENT_COST_PER_1M_OUT", "0.75")

    llm = _build_llm_from_config()
    assert isinstance(llm, OmpCliLLM)
    assert llm.model_id == "deepseek/deepseek-flash"
    assert llm.omp_bin == str(spaced_exe)
    assert llm.thinking == "low"
    assert llm.timeout == 180.0
    assert llm.cost_per_1m_in == 0.25
    assert llm.cost_per_1m_out == 0.75
    assert llm._command_prefix() == [str(spaced_exe)]


def test_omp_cli_llm_devnull_stdin_thinking_only_error_which_and_b2_final_unwrap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from eln_agent_v2.evaluation.arms import _run_b2_tool_loop, run_qa_arm
    from eln_agent_v2.gateway.holdout import HoldoutSpec

    stdin_shim = tmp_path / "stdin_omp.py"
    stdin_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "data = sys.stdin.read()",
                "ev = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': json.dumps({'stdin_len': len(data)})}], 'usage': {'input': 5, 'output': 5}}}",
                "sys.stdout.write(json.dumps(ev) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    stdin_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(stdin_shim)],
        timeout=5.0,
    )
    out, _ = stdin_llm.complete_json("ping", {"type": "object"})
    assert out == {"stdin_len": 0}

    thinking_only_shim = tmp_path / "thinking_only_omp.py"
    thinking_only_shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "ev = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'reasoning only'}], 'usage': {'input': 20, 'output': 10}}}",
                "sys.stdout.write(json.dumps(ev) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )
    thinking_llm = OmpCliLLM(
        model_id="deepseek/deepseek-flash",
        omp_bin=[sys.executable, str(thinking_only_shim)],
    )
    with pytest.raises(RuntimeError, match="empty assistant text"):
        thinking_llm.complete_tools(
            [{"role": "user", "content": "ping"}],
            tools=[{"name": "list_items", "description": "List", "input_schema": {"type": "object"}}],
        )

    fake_bin = tmp_path / "fake_omp_bin.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda name: str(fake_bin) if name == "omp" else None)
    assert OmpCliLLM(model_id="m", omp_bin="omp")._command_prefix() == [str(fake_bin)]

    log_path = tmp_path / "b2_calls.jsonl"
    shim = _write_fake_omp_shim(tmp_path, log_path)
    b2_llm = OmpCliLLM(model_id="deepseek/deepseek-flash", omp_bin=[sys.executable, str(shim)])

    class _StubMCP:
        def list_tools(self):
            return [{"name": "list_items", "description": "List", "inputSchema": {"type": "object"}}]

        def call(self, tool: str, **args):
            return {"items": []}

    final_text, final_json, _, _, _, _, _, _ = _run_b2_tool_loop(
        user_prompt="ping_react_final",
        system_prompt="Be concise.",
        eln_mcp=_StubMCP(),
        zotero_mcp=None,
        llm=b2_llm,
        seed=1,
    )
    assert final_text == "Done inspecting."
    assert final_json == {"final": "Done inspecting."}

    fake_eln = tmp_path / "fake_eln_b2.py"
    fake_eln.write_text(
        "\n".join(
            [
                "import json, sys",
                "TOOLS = [{'name': n, 'description': n, 'inputSchema': {'type': 'object'}} for n in ('list_projects','list_folders','list_items','get_item')]",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize': out = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'fake', 'version': '1'}, 'capabilities': {'tools': {}}}}",
                "  elif m == 'tools/list': out = {'jsonrpc': '2.0', 'id': rid, 'result': {'tools': TOOLS}}",
                "  elif m == 'tools/call':",
                "    name = msg['params']['name']",
                "    payload = {'projects': [{'id': 1, 'title': 'P1'}]} if name == 'list_projects' else ({'folders': []} if name == 'list_folders' else ({'items': [{'id': 1001, 'project_id': 1, 'title': 'M-101'}]} if name == 'list_items' else {'id': 1001, 'project_id': 1, 'title': 'M-101'}))",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'content': [{'type': 'text', 'text': json.dumps(payload)}]}}",
                "  else: out = {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown'}}",
                "  sys.stdout.write(json.dumps(out) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    qa_res = run_qa_arm(
        arm="B2_tool_llm",
        question={"id": "Q1", "project_id": 1, "question": "ping_react_final"},
        holdout=HoldoutSpec(allowed_projects=frozenset({1})),
        upstream_cmd=[sys.executable, "-u", str(fake_eln)],
        zotero_cmd=[],
        llm=b2_llm,
        seed=1,
    )
    assert qa_res["answer_md"] == "Done inspecting."


def test_omp_cli_llm_isolates_without_extension_flags(tmp_path: Path):
    log_path = tmp_path / "isolate_calls.jsonl"
    shim = tmp_path / "isolate_omp.py"
    shim.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"LOG_PATH = Path({str(log_path)!r})",
                "argv = sys.argv[1:]",
                "prompt_args = [a[1:] for a in argv if a.startswith('@')]",
                "prompt_text = Path(prompt_args[-1]).read_text(encoding='utf-8') if prompt_args else ''",
                "with LOG_PATH.open('a', encoding='utf-8') as f:",
                "    f.write(json.dumps({'argv': argv, 'prompt_text': prompt_text}) + '\\n')",
                "ev = {'type': 'message_end', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': '{\"ok\": true}'}], 'usage': {'input': 50, 'output': 10}}}",
                "sys.stdout.write(json.dumps(ev) + '\\n')",
            ]
        ),
        encoding="utf-8",
    )

    llm = OmpCliLLM(model_id="deepseek/deepseek-flash", omp_bin=[sys.executable, str(shim)])
    out1, _ = llm.complete_json("ping", {"type": "object"}, system="Short system rule.")
    assert out1 == {"ok": True}

    long_sys = "X" * 6500
    out2, _ = llm.complete_json("ping", {"type": "object"}, system=long_sys)
    assert out2 == {"ok": True}

    text3, _, _, _, _ = llm._run_omp("ping", system=None)
    assert json.loads(text3) == {"ok": True}

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 3

    for rec in records:
        argv = rec["argv"]
        for flag in (
            "--no-tools",
            "--no-extensions",
            "--no-skills",
            "--no-rules",
            "--no-context-files",
            "--no-lsp",
            "--no-title",
        ):
            assert flag in argv
        for forbidden in ("-e", "--extension", "--hook", "--trusted-extension"):
            assert forbidden not in argv
            assert not any(a.startswith(f"{forbidden}=") for a in argv)

    argv0 = records[0]["argv"]
    assert "--system-prompt" in argv0
    assert "Short system rule." in argv0[argv0.index("--system-prompt") + 1]

    argv1 = records[1]["argv"]
    assert "--system-prompt" in argv1
    override_sp = argv1[argv1.index("--system-prompt") + 1]
    assert "attached prompt file" in override_sp
    assert long_sys in records[1]["prompt_text"]

    assert "--system-prompt" not in records[2]["argv"]
    assert records[2]["prompt_text"] == "ping"

