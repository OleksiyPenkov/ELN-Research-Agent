from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field


class MCPError(RuntimeError):
    def __init__(self, tool: str, message: str, kind: str = "tool_error"):
        super().__init__(f"{tool}: {message}")
        self.tool = tool
        self.kind = kind
        self.message = message


class FailureList(list):
    LOST = re.compile(r"\w+ server lost after (?:timeout|pipe closed|server exit)")

    def append(self, text):
        m = self.LOST.search(str(text))
        if m:
            text = m.group()
            if text in self:
                return
        super().append(text)

    def extend(self, items):
        for item in items:
            self.append(item)

    def __iadd__(self, items):
        self.extend(items)
        return self


@dataclass
class CallRecord:
    server: str
    tool: str
    args: dict
    ok: bool
    seconds: float
    response_chars: int
    error: str | None = None


@dataclass
class CallLog:
    records: list[CallRecord] = field(default_factory=list)

    def count(self, server: str | None = None) -> int:
        return sum(1 for r in self.records if server is None or r.server == server)

    def failures(self) -> list[CallRecord]:
        return [r for r in self.records if not r.ok]


WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "add_value",
        "add_values",
        "add_derived_value",
        "update_value",
        "remove_value",
        "remove_values",
        "create_item",
        "update_item",
        "move_item",
        "reparent_item",
        "create_folder",
        "move_folder",
        "create_project",
        "upload_file",
        "delete_file",
        "rename_file",
        "move_file",
        "reattach_file",
        "repair_files",
        "relocate_item_files",
        "assign_tag",
        "unassign_tag",
        "create_tag",
        "wiki_create_page",
        "wiki_update_page",
        "propose_hypothesis",
        "update_hypothesis",
        "attach_run",
        "detach_run",
        "cite_evidence",
        "remove_evidence",
        "submit_conclusion",
        "abandon_hypothesis",
        "create_series",
        "update_series_plan",
    }
)


class StdioMCP:
    def __init__(
        self,
        name: str,
        argv: list[str],
        log: CallLog,
        allowed_writes: set[str] | None = None,
        timeout: float = 120.0,
        max_response_chars: int = 400_000,
        env: dict[str, str] | None = None,
        tool_allowlist: set[str] | None = None,
    ):
        self.name = name
        self.log = log
        self.allowed_writes = set(allowed_writes) if allowed_writes is not None else None
        self.tool_allowlist = set(tool_allowlist) if tool_allowlist is not None else None
        self.max_response_chars = max_response_chars
        self.timeout = timeout
        self.unauthorized_attempts: list[str] = []
        self.lost: str | None = None
        self._id = 0
        self._q: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        self._closed = False
        try:
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, **(env or {})},
                bufsize=0,
            )
        except OSError as exc:
            raise MCPError("start", f"{argv[0]}: {exc}", "unavailable") from exc
        self._reader_thread = threading.Thread(target=self._reader, daemon=True)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()
        try:
            self.server_info = self._request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "eln-agent-v2", "version": "0.1.0"},
                },
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except MCPError as exc:
            self.close()
            raise MCPError(
                "initialize",
                f"{exc.message}; stderr: {' '.join(self._stderr)[-500:]}",
                "unavailable",
            ) from exc

    def __enter__(self) -> StdioMCP:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _reader(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if line:
                    try:
                        self._q.put(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        except (OSError, ValueError):
            pass
        self._q.put(None)

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for line in self.proc.stderr:
                self._stderr.append(line.decode("utf-8", "replace").strip())
                del self._stderr[:-20]
        except (OSError, ValueError):
            pass

    def _send(self, msg: dict) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except OSError as exc:
            self.lost = "pipe closed"
            raise MCPError(msg.get("method", "?"), f"server pipe closed: {exc}", "unavailable") from exc

    def _request(self, method: str, params: dict) -> dict:
        self._id += 1
        rid = self._id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + self.timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.lost = "timeout"
                raise MCPError(method, "timeout", "timeout")
            try:
                msg = self._q.get(timeout=left)
            except queue.Empty:
                self.lost = "timeout"
                raise MCPError(method, "timeout", "timeout")
            if msg is None:
                self.lost = "server exit"
                raise MCPError(method, "server exited", "unavailable")
            if msg.get("id") != rid:
                continue
            if "error" in msg:
                raise MCPError(method, json.dumps(msg["error"]), "protocol_error")
            return msg["result"]

    def list_tools(self) -> list[dict]:
        return self._request("tools/list", {})["tools"]

    def call(self, tool: str, **args):
        write_refused = tool in WRITE_TOOLS and (self.allowed_writes is None or tool not in self.allowed_writes)
        allowlist_refused = self.tool_allowlist is not None and tool not in self.tool_allowlist
        if write_refused or allowlist_refused:
            self.unauthorized_attempts.append(tool)
            self.log.records.append(CallRecord(self.name, tool, args, False, 0.0, 0, "refused_by_agent_guard"))
            raise MCPError(tool, "tool not allowed in this workflow", kind="unauthorized")
        if self.lost:
            raise MCPError(tool, f"{self.name.upper()} server lost after {self.lost}", "unavailable")
        t0 = time.monotonic()
        try:
            res = self._request("tools/call", {"name": tool, "arguments": args})
        except MCPError as exc:
            self.log.records.append(CallRecord(self.name, tool, args, False, time.monotonic() - t0, 0, exc.message))
            raise
        dt = time.monotonic() - t0
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if res.get("isError"):
            self.log.records.append(CallRecord(self.name, tool, args, False, dt, len(text), text[:300]))
            raise MCPError(tool, text[:2000])
        if len(text) > self.max_response_chars:
            self.log.records.append(CallRecord(self.name, tool, args, False, dt, len(text), "response_too_large"))
            raise MCPError(tool, f"response of {len(text)} chars exceeds cap {self.max_response_chars}", "too_large")
        self.log.records.append(CallRecord(self.name, tool, args, True, dt, len(text)))
        if "structuredContent" in res:
            return res["structuredContent"]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                if stream and not stream.closed:
                    stream.close()
            except OSError:
                pass
