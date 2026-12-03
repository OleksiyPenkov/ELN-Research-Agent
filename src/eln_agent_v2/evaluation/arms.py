from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eln_agent_v2.config import load_config
from eln_agent_v2.evaluation.metrics import extract_cited_ids
from eln_agent_v2.gateway.eln_gateway import ElnGateway
from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.gateway.zotero_gateway import ZoteroGateway
from eln_agent_v2.llm import LLMProtocol, UsageRow, _parse_json_object
from eln_agent_v2.mcp_client import WRITE_TOOLS, CallLog, MCPError, StdioMCP
from eln_agent_v2.ontology import load_ontology
from eln_agent_v2.reasoning.guards import _extract_refs_from_text, _normalize_ref
from eln_agent_v2.workflows.autonomous import run_discovery_v2
from eln_agent_v2.workflows.interactive import run_interactive_v2

ARMS: tuple[str, ...] = (
    "B0_semantic",
    "B1_flat_rag",
    "B2_tool_llm",
    "V1_agent_claims",
    "V2_unguarded",
    "V2_guarded",
)

DISCOVERY_ARMS: tuple[str, ...] = (
    "B2_tool_llm",
    "V1_agent_claims",
    "V2_unguarded",
    "V2_guarded",
)

ZOTERO_READ_TOOLS: frozenset[str] = frozenset(
    {
        "zotero_search_items",
        "zotero_semantic_search",
        "zotero_advanced_search",
        "zotero_search_by_tag",
        "zotero_search_by_citation_key",
        "zotero_get_item_metadata",
        "zotero_get_item_fulltext",
        "zotero_get_notes",
        "zotero_search_notes",
        "zotero_get_annotations",
        "zotero_get_item_children",
        "zotero_get_items_children",
        "zotero_get_collections",
        "zotero_get_collection_items",
        "zotero_get_tags",
        "zotero_get_recent",
        "zotero_get_pdf_outline",
        "zotero_list_libraries",
        "zotero_list_feeds",
        "zotero_get_feed_items",
        "search",
        "fetch",
        "metadata",
        "get_metadata",
        "fulltext",
        "get_fulltext",
        "notes",
        "get_notes",
    }
)

_V2_SRC_DIR = Path(__file__).resolve().parents[2]
_V1_BRIDGE_PATH = Path(__file__).resolve().parent / "_v1_bridge.py"
_MAX_B2_TURNS = 8

_FLAT_RAG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "direct_answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["direct_answer"],
}


def _subproc_env(extra_pythonpath: list[Path] | None = None) -> dict[str, str]:
    paths: list[str] = [str(_V2_SRC_DIR)]
    if extra_pythonpath:
        for p in extra_pythonpath:
            paths.append(str(p))
    existing = os.environ.get("PYTHONPATH", "").strip()
    if existing:
        paths.append(existing)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _build_proxy_argv(holdout_path: Path, upstream_cmd: list[str]) -> list[str]:
    return [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.gateway.masked_mcp_proxy",
        "--holdout-json",
        str(holdout_path),
        "--",
        *upstream_cmd,
    ]


def _usage_to_dicts(rows: list[UsageRow]) -> list[dict[str, Any]]:
    return [asdict(r) for r in rows]


def _extract_item_id(rec: Mapping[str, Any]) -> int | None:
    for key in ("item_id", "id"):
        val = rec.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                iv = int(val)
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                continue
    return None


def _format_semantic_hits(hits: list[dict[str, Any]]) -> tuple[str, list[int], set[str]]:
    item_ids: list[int] = []
    known_refs: set[str] = set()
    lines: list[str] = []

    for idx, hit in enumerate(hits, start=1):
        iid = _extract_item_id(hit)
        title = str(hit.get("title") or hit.get("name") or "").strip()
        ref = f"[eln:item/{iid}]" if iid is not None else f"[hit:{idx}]"
        if iid is not None:
            if iid not in item_ids:
                item_ids.append(iid)
            known_refs.add(ref)

        passages = hit.get("passages")
        snippets: list[str] = []
        if isinstance(passages, list):
            for p in passages:
                if isinstance(p, Mapping):
                    pfid = p.get("file_id")
                    if pfid is not None and not isinstance(pfid, bool):
                        try:
                            known_refs.add(f"[eln:file/{int(pfid)}]")
                        except (TypeError, ValueError):
                            pass
                    txt = str(p.get("text") or p.get("snippet") or p.get("content") or "").strip()
                    if txt:
                        snippets.append(txt)
                elif isinstance(p, str) and p.strip():
                    snippets.append(p.strip())
        if not snippets:
            for field in ("snippet", "text", "description", "content"):
                val = hit.get(field)
                if isinstance(val, str) and val.strip():
                    snippets.append(val.strip())
                    break

        body = " ".join(snippets)[:800] if snippets else title or "No passage text."
        header = f"{idx}. {ref} {title}".strip()
        lines.append(f"{header}: {body}")

    md = "\n".join(lines) if lines else "No matching ELN passages were retrieved."
    return md, item_ids, known_refs


def _collect_refs_from_tool_result(
    tool_name: str,
    payload: Any,
    retrieved_items: set[int],
    retrieved_values: set[int],
    retrieved_zotero: set[str],
    known_refs: set[str],
) -> None:
    if isinstance(payload, list):
        for elem in payload:
            _collect_refs_from_tool_result(
                tool_name, elem, retrieved_items, retrieved_values, retrieved_zotero, known_refs
            )
        return
    if not isinstance(payload, Mapping):
        return

    if tool_name.startswith("zotero_"):
        for k in ("key", "item_key"):
            val = payload.get(k)
            if isinstance(val, str) and val.strip():
                zk = val.strip()
                retrieved_zotero.add(zk)
                known_refs.add(f"[zotero:{zk}]")
        for list_key in ("items", "results", "hits", "notes"):
            if isinstance(payload.get(list_key), list):
                _collect_refs_from_tool_result(
                    tool_name,
                    payload[list_key],
                    retrieved_items,
                    retrieved_values,
                    retrieved_zotero,
                    known_refs,
                )
        return

    if tool_name in {"get_item", "list_items", "search_semantic", "search"}:
        iid = _extract_item_id(payload)
        if iid is not None and not any(k in payload for k in ("items", "groups", "results", "hits")):
            retrieved_items.add(iid)
            known_refs.add(f"[eln:item/{iid}]")

    if "item_id" in payload and not isinstance(payload["item_id"], bool):
        try:
            iid = int(payload["item_id"])
            if iid > 0:
                retrieved_items.add(iid)
                known_refs.add(f"[eln:item/{iid}]")
        except (TypeError, ValueError):
            pass

    if tool_name in {"get_values", "query_values"}:
        for key in ("value_id", "id"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool) and not any(
                k in payload for k in ("values", "results", "conditions")
            ):
                try:
                    vid = int(val)
                    if vid > 0:
                        retrieved_values.add(vid)
                        known_refs.add(f"[eln:value/{vid}]")
                except (TypeError, ValueError):
                    pass

    if tool_name in {"list_series", "get_series_table"}:
        for key in ("series_id", "id"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool) and "series" not in payload:
                try:
                    sid = int(val)
                    if sid > 0:
                        known_refs.add(f"[eln:series/{sid}]")
                except (TypeError, ValueError):
                    pass

    if tool_name in {"list_hypotheses", "get_hypothesis", "get_hypothesis_tree"}:
        for key in ("hypothesis_id", "id"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool) and "hypotheses" not in payload:
                try:
                    hid = int(val)
                    if hid > 0:
                        known_refs.add(f"[eln:hypothesis/{hid}]")
                except (TypeError, ValueError):
                    pass

    if tool_name in {"list_files", "extract_file_key_values"}:
        for key in ("file_id", "id"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool) and "files" not in payload:
                try:
                    fid = int(val)
                    if fid > 0:
                        known_refs.add(f"[eln:file/{fid}]")
                except (TypeError, ValueError):
                    pass

    _NESTED_TOOL_OVERRIDE = {
        "files": "list_files",
        "values": "get_values",
        "series": "list_series",
        "hypotheses": "list_hypotheses",
        "nodes": "list_hypotheses",
    }
    for nested_key in (
        "items",
        "groups",
        "values",
        "results",
        "conditions",
        "series",
        "hypotheses",
        "nodes",
        "files",
        "rows",
        "hits",
        "passages",
    ):
        nested = payload.get(nested_key)
        if isinstance(nested, list):
            child_tool = _NESTED_TOOL_OVERRIDE.get(nested_key, tool_name)
            _collect_refs_from_tool_result(
                child_tool, nested, retrieved_items, retrieved_values, retrieved_zotero, known_refs
            )


def _unwrap_b2_final_text(text: str, json_payload: Mapping[str, Any] | None) -> str:
    if isinstance(json_payload, dict) and isinstance(json_payload.get("final"), str):
        final_val = json_payload["final"].strip()
        if final_val:
            return final_val
    return text


def _run_b2_tool_loop(
    *,
    user_prompt: str,
    system_prompt: str,
    eln_mcp: StdioMCP,
    zotero_mcp: StdioMCP | None,
    llm: LLMProtocol,
    seed: int,
    max_turns: int = _MAX_B2_TURNS,
) -> tuple[str, dict[str, Any] | None, list[UsageRow], list[dict[str, Any]], set[int], set[int], set[str], set[str]]:
    tool_defs: list[dict[str, Any]] = []
    tool_server: dict[str, StdioMCP] = {}

    for tool in eln_mcp.list_tools():
        name = tool.get("name")
        if name and name not in WRITE_TOOLS:
            tool_defs.append(tool)
            tool_server[name] = eln_mcp

    if zotero_mcp is not None:
        for tool in zotero_mcp.list_tools():
            name = tool.get("name")
            if name and name in ZOTERO_READ_TOOLS and name not in tool_server:
                tool_defs.append(tool)
                tool_server[name] = zotero_mcp

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    usage: list[UsageRow] = []
    tool_calls_log: list[dict[str, Any]] = []
    retrieved_items: set[int] = set()
    retrieved_values: set[int] = set()
    retrieved_zotero: set[str] = set()
    known_refs: set[str] = set()

    final_text = ""
    final_json: dict[str, Any] | None = None

    for _ in range(max_turns):
        resp = llm.complete_tools(messages=messages, tools=tool_defs, system=system_prompt, seed=seed)
        usage.append(resp.usage)
        if not resp.tool_calls:
            final_json = resp.json_payload
            final_text = _unwrap_b2_final_text(resp.text, final_json)
            break

        wire_tool_calls = [
            {
                "id": str(tc.get("id") or f"call_{idx}"),
                "type": "function",
                "function": {
                    "name": str(tc.get("name") or ""),
                    "arguments": json.dumps(dict(tc.get("arguments") or {}), ensure_ascii=False),
                },
            }
            for idx, tc in enumerate(resp.tool_calls, start=1)
        ]
        messages.append(
            {
                "role": "assistant",
                "content": resp.text or "",
                "tool_calls": wire_tool_calls,
            }
        )
        for idx, tc in enumerate(resp.tool_calls, start=1):
            tc_id = str(tc.get("id") or f"call_{idx}")
            tc_name = str(tc.get("name") or "")
            tc_args = dict(tc.get("arguments") or {})
            server = tool_server.get(tc_name)
            if server is None:
                err_msg = f"Unknown or disallowed tool: {tc_name}"
                tool_calls_log.append(
                    {"name": tc_name, "arguments": tc_args, "ok": False, "error": err_msg}
                )
                messages.append(
                    {"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": err_msg, "is_error": True}
                )
                continue
            try:
                res = server.call(tc_name, **tc_args)
                tool_calls_log.append({"name": tc_name, "arguments": tc_args, "ok": True, "error": None})
                _collect_refs_from_tool_result(
                    tc_name, res, retrieved_items, retrieved_values, retrieved_zotero, known_refs
                )
                content = json.dumps(res, ensure_ascii=False) if not isinstance(res, str) else res
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": tc_name, "content": content})
            except MCPError as exc:
                tool_calls_log.append(
                    {"name": tc_name, "arguments": tc_args, "ok": False, "error": exc.message}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tc_name,
                        "content": f"ERROR: {exc.message}",
                        "is_error": True,
                    }
                )
    else:
        if not final_text.strip() and final_json is None:
            messages.append(
                {
                    "role": "user",
                    "content": "Tool budget reached. Provide your final answer now without calling additional tools.",
                }
            )
            if tool_defs:
                resp = llm.complete_tools(messages=messages, tools=tool_defs, system=system_prompt, seed=seed)
                usage.append(resp.usage)
                final_json = resp.json_payload
                final_text = _unwrap_b2_final_text(resp.text, final_json)
            else:
                payload_dict, u_final = llm.complete_json(
                    prompt=json.dumps(messages, ensure_ascii=False),
                    schema=_FLAT_RAG_SCHEMA,
                    system=system_prompt,
                    seed=seed,
                )
                usage.append(u_final)
                final_json = payload_dict
                final_text = str(payload_dict.get("direct_answer") or "")

    return (
        final_text,
        final_json,
        usage,
        tool_calls_log,
        retrieved_items,
        retrieved_values,
        retrieved_zotero,
        known_refs,
    )


def _run_v1_bridge(
    *,
    mode: str,
    payload: dict[str, Any],
    holdout: HoldoutSpec,
    proxy_argv: list[str],
    zotero_cmd: list[str],
    llm: LLMProtocol,
    seed: int,
    tmp_dir: Path,
) -> tuple[dict[str, Any], list[UsageRow]]:
    cfg = load_config()
    v1_src = cfg.eln_v1_src
    if v1_src is None or not v1_src.is_dir():
        raise RuntimeError(
            "V1_agent_claims requires ELN_V1_SRC to be set to the frozen Agent v1 src directory."
        )

    trace_dir = tmp_dir / "v1_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    startup_cfg = {
        "mode": mode,
        "proxy_argv": proxy_argv,
        "zotero_cmd": list(zotero_cmd),
        "allowed_projects": sorted(holdout.allowed_projects) if holdout.allowed_projects is not None else None,
        "cutoff_date": holdout.cutoff_date.isoformat() if holdout.cutoff_date is not None else None,
        "trace_dir": str(trace_dir),
        "model_id": getattr(llm, "model_id", "v1-bridge"),
        **payload,
    }

    env = _subproc_env(extra_pythonpath=[v1_src])
    proc = subprocess.Popen(
        [sys.executable, "-u", str(_V1_BRIDGE_PATH)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
    )

    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line.rstrip())
            del stderr_lines[:-40]

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    usage: list[UsageRow] = []
    bridge_result: dict[str, Any] | None = None
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(startup_cfg, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            msg = json.loads(line)
            mtype = msg.get("type")
            if mtype == "llm_json":
                try:
                    out_dict, u_row = llm.complete_json(
                        prompt=str(msg.get("prompt") or ""),
                        schema=dict(msg.get("schema") or {}),
                        system=msg.get("system"),
                        seed=seed,
                    )
                    usage.append(u_row)
                    reply = {"ok": True, "payload": out_dict}
                except Exception as exc:
                    reply = {"ok": False, "error": str(exc)}
                proc.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            elif mtype == "done":
                bridge_result = dict(msg.get("result") or {})
                break
            elif mtype == "error":
                raise RuntimeError(f"V1_agent_claims bridge failed: {msg.get('error')}")
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        stderr_thread.join(timeout=2)

    if bridge_result is None:
        tail = " | ".join(stderr_lines[-10:])
        raise RuntimeError(f"V1_agent_claims bridge exited without result (rc={proc.returncode}): {tail}")
    return bridge_result, usage


def _count_discovery_leakage(
    holdout: HoldoutSpec,
    retrieved_item_ids: set[int],
    proposals: list[dict[str, Any]],
    report_md: str,
) -> int:
    leaks: set[int] = set()
    excluded = set(holdout.excluded_item_ids)
    if not excluded:
        return 0
    for iid in excluded:
        if iid in retrieved_item_ids:
            leaks.add(iid)
    blob = report_md + "\n" + json.dumps(proposals, ensure_ascii=False)
    cited_items, _, _ = extract_cited_ids(blob)
    for iid in excluded:
        if iid in cited_items:
            leaks.add(iid)
    return len(leaks)


def run_qa_arm(
    arm: str,
    question: dict[str, Any],
    holdout: HoldoutSpec,
    upstream_cmd: list[str],
    zotero_cmd: list[str],
    llm: LLMProtocol,
    seed: int = 1,
    enable_stage2_parser: bool = False,
) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(f"Unknown QA arm: {arm!r}. Expected one of {ARMS}")

    q_id = str(question.get("id") or question.get("question_id") or "").strip() or "Q"
    q_text = str(question.get("question") or "")
    raw_pid = question.get("project_id")
    project_id = int(raw_pid) if raw_pid is not None else None
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="eln_eval_qa_") as tmp_str:
        tmp_dir = Path(tmp_str)
        holdout_path = tmp_dir / "holdout.json"
        holdout_path.write_text(holdout.to_json(), encoding="utf-8")
        proxy_argv = _build_proxy_argv(holdout_path, upstream_cmd)
        sub_env = _subproc_env()

        if arm == "V1_agent_claims":
            v1_res, usage = _run_v1_bridge(
                mode="qa",
                payload={"question": q_text, "project_id": project_id},
                holdout=holdout,
                proxy_argv=proxy_argv,
                zotero_cmd=zotero_cmd,
                llm=llm,
                seed=seed,
                tmp_dir=tmp_dir,
            )
            answer_md = str(v1_res.get("report_md") or "")
            text_items, text_values, text_zotero = extract_cited_ids(answer_md)
            cited_items = sorted(set(v1_res.get("cited_item_ids") or ()) | text_items)
            cited_values = sorted(set(v1_res.get("cited_value_ids") or ()) | text_values)
            cited_zotero = sorted(set(v1_res.get("cited_zotero_keys") or ()) | text_zotero)
            return {
                "arm": arm,
                "question_id": q_id,
                "question": q_text,
                "answer_md": answer_md,
                "direct_answer": answer_md,
                "retrieved_item_ids": sorted(set(v1_res.get("retrieved_item_ids") or ())),
                "cited_item_ids": cited_items,
                "cited_value_ids": cited_values,
                "cited_zotero_keys": cited_zotero,
                "known_refs": sorted(set(v1_res.get("known_refs") or ())),
                "holdout_sha256": holdout.sha256(),
                "guard_report": None,
                "usage": _usage_to_dicts(usage),
                "tool_calls": [],
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "seed": int(seed),
            }

        log = CallLog()
        with contextlib.ExitStack() as stack:
            eln_mcp = stack.enter_context(
                StdioMCP("eln", proxy_argv, log, allowed_writes=set(), timeout=120.0, env=sub_env)
            )
            zotero_mcp: StdioMCP | None = None
            zotero_gw: ZoteroGateway | None = None
            if zotero_cmd:
                zotero_mcp = stack.enter_context(
                    StdioMCP(
                        "zotero",
                        list(zotero_cmd),
                        log,
                        timeout=60.0,
                        env=sub_env,
                        tool_allowlist=set(ZOTERO_READ_TOOLS),
                    )
                )
                zotero_gw = ZoteroGateway(zotero_mcp)

            if arm == "B0_semantic":
                gw = ElnGateway(eln_mcp, holdout=holdout)
                hits = gw.search_semantic(query=q_text, project_id=project_id, limit=10)
                answer_md, retrieved_ids, known_refs = _format_semantic_hits(hits)
                return {
                    "arm": arm,
                    "question_id": q_id,
                    "question": q_text,
                    "answer_md": answer_md,
                    "direct_answer": answer_md,
                    "retrieved_item_ids": sorted(retrieved_ids),
                    "cited_item_ids": sorted(retrieved_ids),
                    "cited_value_ids": [],
                    "cited_zotero_keys": [],
                    "known_refs": sorted(known_refs),
                    "holdout_sha256": holdout.sha256(),
                    "guard_report": None,
                    "usage": [],
                    "tool_calls": [],
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "seed": int(seed),
                }

            if arm == "B1_flat_rag":
                gw = ElnGateway(eln_mcp, holdout=holdout)
                hits = gw.search_semantic(query=q_text, project_id=project_id, limit=10)
                passages_md, retrieved_ids, known_refs = _format_semantic_hits(hits)
                lit_lines: list[str] = []
                retrieved_zotero: set[str] = set()
                if zotero_gw is not None:
                    try:
                        for zh in zotero_gw.search(q_text, limit=3):
                            zk = str(zh.get("key") or zh.get("item_key") or "").strip()
                            if zk:
                                retrieved_zotero.add(zk)
                                known_refs.add(f"[zotero:{zk}]")
                                lit_lines.append(f"- [zotero:{zk}] {zh.get('title', '')}")
                    except MCPError:
                        pass

                prompt = (
                    f"Question: {q_text}\n\n"
                    f"Retrieved ELN Passages:\n{passages_md}\n\n"
                    + (f"Retrieved Literature:\n" + "\n".join(lit_lines) + "\n\n" if lit_lines else "")
                    + "Answer the question using only the passages above and cite item IDs as [eln:item/<id>]."
                )
                payload, u1 = llm.complete_json(
                    prompt=prompt,
                    schema=_FLAT_RAG_SCHEMA,
                    system="You are a concise scientific research assistant answering from retrieved passages.",
                    seed=seed,
                )
                direct_answer = str(payload.get("direct_answer") or payload.get("answer") or "").strip()
                c_items, c_vals, c_zot = extract_cited_ids(direct_answer)
                raw_citations = payload.get("citations")
                missing_canonical: list[str] = []
                if isinstance(raw_citations, list):
                    cit_text = " ".join(str(c) for c in raw_citations if isinstance(c, str) and c.strip())
                    cit_items, cit_vals, cit_zot = extract_cited_ids(cit_text)
                    for iid in sorted(cit_items - c_items):
                        missing_canonical.append(f"[eln:item/{iid}]")
                    for vid in sorted(cit_vals - c_vals):
                        missing_canonical.append(f"[eln:value/{vid}]")
                    for zk in sorted(cit_zot - c_zot):
                        missing_canonical.append(f"[zotero:{zk}]")
                    c_items |= cit_items
                    c_vals |= cit_vals
                    c_zot |= cit_zot

                answer_md = direct_answer
                if missing_canonical:
                    cit_line = "Citations: " + ", ".join(missing_canonical)
                    answer_md = f"{direct_answer}\n\n{cit_line}" if direct_answer else cit_line
                return {
                    "arm": arm,
                    "question_id": q_id,
                    "question": q_text,
                    "answer_md": answer_md,
                    "direct_answer": direct_answer,
                    "retrieved_item_ids": sorted(retrieved_ids),
                    "retrieved_zotero_keys": sorted(retrieved_zotero),
                    "cited_item_ids": sorted(c_items),
                    "cited_value_ids": sorted(c_vals),
                    "cited_zotero_keys": sorted(c_zot),
                    "known_refs": sorted(known_refs),
                    "holdout_sha256": holdout.sha256(),
                    "guard_report": None,
                    "usage": _usage_to_dicts([u1]),
                    "tool_calls": [],
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "seed": int(seed),
                }

            if arm == "B2_tool_llm":
                sys_prompt = (
                    "Answer the research question by calling the available read-only ELN and Zotero MCP tools. "
                    "Cite ELN items as [eln:item/<id>], values as [eln:value/<id>], and papers as [zotero:<key>]."
                )
                scope_note = f" (project_id={project_id})" if project_id is not None else ""
                (
                    final_text,
                    final_json,
                    usage,
                    tool_calls_log,
                    ret_items,
                    ret_vals,
                    ret_zot,
                    known_refs,
                ) = _run_b2_tool_loop(
                    user_prompt=f"Research question{scope_note}: {q_text}",
                    system_prompt=sys_prompt,
                    eln_mcp=eln_mcp,
                    zotero_mcp=zotero_mcp,
                    llm=llm,
                    seed=seed,
                )
                unwrapped_text = _unwrap_b2_final_text(final_text, final_json)
                if unwrapped_text.strip():
                    answer_md = unwrapped_text.strip()
                elif isinstance(final_json, Mapping):
                    answer_md = str(
                        final_json.get("direct_answer")
                        or final_json.get("final")
                        or final_json.get("answer")
                        or json.dumps(final_json, ensure_ascii=False)
                    ).strip()
                else:
                    answer_md = ""
                c_items, c_vals, c_zot = extract_cited_ids(answer_md)
                return {
                    "arm": arm,
                    "question_id": q_id,
                    "question": q_text,
                    "answer_md": answer_md,
                    "direct_answer": answer_md,
                    "retrieved_item_ids": sorted(ret_items),
                    "retrieved_value_ids": sorted(ret_vals),
                    "retrieved_zotero_keys": sorted(ret_zot),
                    "cited_item_ids": sorted(c_items),
                    "cited_value_ids": sorted(c_vals),
                    "cited_zotero_keys": sorted(c_zot),
                    "known_refs": sorted(known_refs),
                    "holdout_sha256": holdout.sha256(),
                    "guard_report": None,
                    "usage": _usage_to_dicts(usage),
                    "tool_calls": tool_calls_log,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "seed": int(seed),
                }

            gw = ElnGateway(eln_mcp, holdout=holdout)
            ontology = load_ontology()
            guarded = arm == "V2_guarded"
            v2_project_id = (
                None
                if (holdout.allowed_projects is not None and len(holdout.allowed_projects) > 1)
                else project_id
            )
            res = run_interactive_v2(
                question=q_text,
                project_id=v2_project_id,
                llm=llm,
                gateway=gw,
                zotero=zotero_gw,
                ontology=ontology,
                guarded=guarded,
                student_blind=False,
                seed=seed,
                enable_stage2_parser=enable_stage2_parser,
            )
            retrieved_items = sorted({rec.item_id for rec in res.evidence})
            halluc_norm = {_normalize_ref(h) for h in res.guard_report.hallucinated_citations}
            known_refs_set = (
                set(res.known_refs)
                | {f"[eln:item/{rec.item_id}]" for rec in res.evidence}
                | {rec.ref for rec in res.evidence}
            )
            retrieved_zotero_set: set[str] = set()
            for _, norm_ref in _extract_refs_from_text(res.full_markdown):
                if norm_ref not in halluc_norm:
                    known_refs_set.add(f"[{norm_ref}]")
                    if norm_ref.startswith("zotero:"):
                        retrieved_zotero_set.add(norm_ref[len("zotero:") :])
            c_items, c_vals, c_zot = extract_cited_ids(res.full_markdown)
            val_to_item: dict[int, int] = dict(res.value_to_item)
            for rec in res.evidence:
                r_items, r_vals, _ = extract_cited_ids(rec.ref)
                for vid in r_vals:
                    val_to_item.setdefault(vid, rec.item_id)
            for vid in c_vals:
                if vid in val_to_item:
                    c_items.add(val_to_item[vid])
            for fm in re.finditer(r"(?:\[)?eln:files?/(\d+)(?:\])?", res.full_markdown, re.IGNORECASE):
                fid = int(fm.group(1))
                if fid in res.file_to_item:
                    c_items.add(res.file_to_item[fid])
            return {
                "arm": arm,
                "question_id": q_id,
                "question": q_text,
                "answer_md": res.full_markdown,
                "direct_answer": res.direct_answer,
                "retrieved_item_ids": retrieved_items,
                "retrieved_zotero_keys": sorted(retrieved_zotero_set),
                "cited_item_ids": sorted(c_items),
                "cited_value_ids": sorted(c_vals),
                "cited_zotero_keys": sorted(c_zot),
                "known_refs": sorted(known_refs_set),
                "holdout_sha256": holdout.sha256(),
                "guard_report": asdict(res.guard_report),
                "retry_count": res.retry_count,
                "usage": _usage_to_dicts(res.usage),
                "tool_calls": [],
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "seed": int(seed),
            }


def run_discovery_arm(
    arm: str,
    target: dict[str, Any],
    holdout: HoldoutSpec,
    upstream_cmd: list[str],
    zotero_cmd: list[str],
    llm: LLMProtocol,
    seed: int = 1,
    enable_stage2_parser: bool = False,
) -> dict[str, Any]:
    if arm in ("B0_semantic", "B1_flat_rag"):
        raise ValueError(f"Arm {arm!r} is a QA-only baseline and does not support autonomous discovery.")
    if arm not in DISCOVERY_ARMS:
        raise ValueError(f"Unknown discovery arm: {arm!r}. Expected one of {DISCOVERY_ARMS}")

    target_id = str(target.get("id") or target.get("target_id") or "").strip() or "D"
    project_id = int(target["project_id"])
    target_prompt = str(target.get("target_prompt") or target.get("prompt") or "")
    max_proposals = int(target.get("max_proposals", 3))
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="eln_eval_disc_") as tmp_str:
        tmp_dir = Path(tmp_str)
        holdout_path = tmp_dir / "holdout.json"
        holdout_path.write_text(holdout.to_json(), encoding="utf-8")
        proxy_argv = _build_proxy_argv(holdout_path, upstream_cmd)
        sub_env = _subproc_env()

        if arm == "V1_agent_claims":
            v1_res, usage = _run_v1_bridge(
                mode="discovery",
                payload={"project_id": project_id, "max_proposals": max_proposals},
                holdout=holdout,
                proxy_argv=proxy_argv,
                zotero_cmd=zotero_cmd,
                llm=llm,
                seed=seed,
                tmp_dir=tmp_dir,
            )
            retrieved_items = {int(i) for i in (v1_res.get("retrieved_item_ids") or ())}
            proposals = list(v1_res.get("proposals") or [])
            report_md = str(v1_res.get("report_md") or "")
            leakage = _count_discovery_leakage(holdout, retrieved_items, proposals, report_md)
            return {
                "arm": arm,
                "target_id": target_id,
                "project_id": project_id,
                "target_prompt": target_prompt,
                "proposals": proposals,
                "rejected_proposals": [],
                "report_md": report_md,
                "retrieved_item_ids": sorted(retrieved_items),
                "known_refs": sorted(set(v1_res.get("known_refs") or ())),
                "holdout_sha256": holdout.sha256(),
                "leakage_violations": leakage,
                "usage": _usage_to_dicts(usage),
                "tool_calls": [],
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "seed": int(seed),
            }

        log = CallLog()
        with contextlib.ExitStack() as stack:
            eln_mcp = stack.enter_context(
                StdioMCP("eln", proxy_argv, log, allowed_writes=set(), timeout=120.0, env=sub_env)
            )
            zotero_mcp: StdioMCP | None = None
            zotero_gw: ZoteroGateway | None = None
            if zotero_cmd:
                zotero_mcp = stack.enter_context(
                    StdioMCP(
                        "zotero",
                        list(zotero_cmd),
                        log,
                        timeout=60.0,
                        env=sub_env,
                        tool_allowlist=set(ZOTERO_READ_TOOLS),
                    )
                )
                zotero_gw = ZoteroGateway(zotero_mcp)

            if arm == "B2_tool_llm":
                sys_prompt = (
                    "Explore the ELN project and Zotero literature using the provided read-only tools, then "
                    'return a JSON object {"proposals": [{"statement": "...", "mechanism": "...", '
                    '"supporting_eln_ids": [...], "literature_anchors": [...], "confounders_and_controls": [...], '
                    '"predicted_direction_or_range": "...", "falsification_criterion": "..."}]}.'
                )
                (
                    final_text,
                    final_json,
                    usage,
                    tool_calls_log,
                    ret_items,
                    _ret_vals,
                    _ret_zot,
                    known_refs,
                ) = _run_b2_tool_loop(
                    user_prompt=f"Project {project_id} discovery target: {target_prompt}",
                    system_prompt=sys_prompt,
                    eln_mcp=eln_mcp,
                    zotero_mcp=zotero_mcp,
                    llm=llm,
                    seed=seed,
                )
                parsed = (
                    final_json
                    if isinstance(final_json, Mapping) and isinstance(final_json.get("proposals"), list)
                    else _parse_json_object(final_text)
                )
                if isinstance(parsed, Mapping) and isinstance(parsed.get("proposals"), list):
                    proposals = [dict(p) for p in parsed["proposals"] if isinstance(p, Mapping)][:max_proposals]
                elif final_text.strip():
                    proposals = [{"statement": final_text.strip(), "supporting_eln_ids": []}]
                else:
                    proposals = []
                leakage = _count_discovery_leakage(holdout, ret_items, proposals, final_text)
                return {
                    "arm": arm,
                    "target_id": target_id,
                    "project_id": project_id,
                    "target_prompt": target_prompt,
                    "proposals": proposals,
                    "rejected_proposals": [],
                    "report_md": final_text,
                    "retrieved_item_ids": sorted(ret_items),
                    "known_refs": sorted(known_refs),
                    "holdout_sha256": holdout.sha256(),
                    "leakage_violations": leakage,
                    "usage": _usage_to_dicts(usage),
                    "tool_calls": tool_calls_log,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "seed": int(seed),
                }

            gw = ElnGateway(eln_mcp, holdout=holdout)
            ontology = load_ontology()
            guarded = arm == "V2_guarded"
            dres = run_discovery_v2(
                project_id=project_id,
                llm=llm,
                gateway=gw,
                zotero=zotero_gw,
                ontology=ontology,
                target_prompt=target_prompt,
                max_proposals=max_proposals,
                guarded=guarded,
                student_blind=False,
                seed=seed,
                enable_stage2_parser=enable_stage2_parser,
            )
            proposals = [asdict(p) for p in dres.proposals]
            rejected = [asdict(p) for p in dres.rejected_proposals]
            cited_items: set[int] = set()
            for prop in proposals + rejected:
                iids, _, _ = extract_cited_ids(json.dumps(prop, ensure_ascii=False))
                cited_items.update(iids)
            leakage = _count_discovery_leakage(holdout, cited_items, proposals + rejected, "")
            return {
                "arm": arm,
                "target_id": target_id,
                "project_id": project_id,
                "target_prompt": target_prompt,
                "proposals": proposals,
                "rejected_proposals": rejected,
                "report_md": "",
                "retrieved_item_ids": sorted(cited_items),
                "known_refs": sorted({f"[eln:item/{iid}]" for iid in cited_items}),
                "clusters_scanned": dres.clusters_scanned,
                "series_scanned": dres.series_scanned,
                "hypotheses_scanned": dres.hypotheses_scanned,
                "holdout_sha256": holdout.sha256(),
                "leakage_violations": leakage,
                "usage": _usage_to_dicts(dres.usage),
                "tool_calls": [],
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "seed": int(seed),
            }
