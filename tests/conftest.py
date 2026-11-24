from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import httpx
import pytest


@pytest.fixture
def httpx_mock_transport():
    def _make(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
        return httpx.MockTransport(handler)

    return _make


@pytest.fixture
def fake_mcp_server_script(tmp_path: Path) -> tuple[list[str], Path]:
    log_file = tmp_path / "server_calls.jsonl"
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(
        "\n".join(
            [
                "import json, sys",
                f"LOG_PATH = {str(log_file)!r}",
                "for raw in sys.stdin:",
                "    raw = raw.strip()",
                "    if not raw:",
                "        continue",
                "    msg = json.loads(raw)",
                "    method = msg.get('method')",
                "    if method == 'notifications/initialized':",
                "        continue",
                "    rid = msg.get('id')",
                "    if method == 'initialize':",
                "        res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'fake', 'version': '0.1'}, 'capabilities': {}}",
                "    elif method == 'tools/list':",
                "        res = {'tools': [{'name': 'list_items', 'description': 'List items', 'inputSchema': {'type': 'object'}}, {'name': 'add_value', 'description': 'Add value', 'inputSchema': {'type': 'object'}}]}",
                "    elif method == 'tools/call':",
                "        params = msg.get('params', {})",
                "        with open(LOG_PATH, 'a', encoding='utf-8') as f:",
                "            f.write(json.dumps(params) + '\\n')",
                "        name = params.get('name')",
                "        args = params.get('arguments', {})",
                "        if name == 'boom':",
                "            res = {'isError': True, 'content': [{'type': 'text', 'text': 'exploded'}]}",
                "        elif name == 'huge':",
                "            res = {'content': [{'type': 'text', 'text': 'x' * 500}]}",
                "        else:",
                "            res = {'content': [{'type': 'text', 'text': json.dumps({'tool': name, 'args': args})}]}",
                "    else:",
                "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown'}}) + '\\n')",
                "        sys.stdout.flush()",
                "        continue",
                "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                "    sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    return [sys.executable, "-u", str(script)], log_file
