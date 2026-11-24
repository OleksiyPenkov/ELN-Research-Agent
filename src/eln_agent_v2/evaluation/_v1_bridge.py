from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

_EXAMINED_ZOTERO_LINE_RE = re.compile(r"Zotero items examined:\s*(.+)", re.IGNORECASE)
_ZOTERO_TOKEN_RE = re.compile(r"\[zotero:([A-Za-z0-9_-]+)\]", re.IGNORECASE)
_ZOTERO_SEARCH_TOOLS = frozenset(
    {
        "zotero_search_items",
        "zotero_semantic_search",
        "zotero_advanced_search",
        "zotero_search_by_tag",
        "zotero_search_by_citation_key",
        "search",
    }
)
_ZOTERO_METADATA_TOOLS = frozenset({"zotero_get_item_metadata", "metadata", "get_metadata", "fetch"})
_ZOTERO_FULLTEXT_TOOLS = frozenset({"zotero_get_item_fulltext", "fulltext", "get_fulltext"})
_ZOTERO_NOTES_TOOLS = frozenset({"zotero_get_notes", "notes", "get_notes"})


def _format_zotero_authors(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if not isinstance(raw, list):
        return ""
    names: list[str] = []
    for entry in raw:
        if isinstance(entry, str) and entry.strip():
            names.append(entry.strip())
        elif isinstance(entry, Mapping):
            name = str(entry.get("name") or "").strip()
            if not name:
                first = str(entry.get("firstName") or "").strip()
                last = str(entry.get("lastName") or "").strip()
                name = " ".join(part for part in (first, last) if part)
            if name:
                names.append(name)
    return ", ".join(names)


def _format_zotero_search_md(items: list[Any]) -> str:
    lines = [f"# Search Results ({len(items)})", ""]
    if not items:
        lines.append("No items found.")
        return "\n".join(lines)
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            continue
        data = item.get("data") if isinstance(item.get("data"), Mapping) else {}
        key = str(item.get("key") or item.get("item_key") or data.get("key") or "").strip()
        title = str(item.get("title") or data.get("title") or key or "Untitled").strip()
        authors = _format_zotero_authors(item.get("authors") or item.get("creators") or data.get("creators"))
        date_val = str(item.get("year") or item.get("date") or data.get("date") or "").strip()
        venue = str(item.get("venue") or data.get("publicationTitle") or "").strip()
        doi = str(item.get("doi") or data.get("DOI") or "").strip()
        abstract = str(item.get("abstract") or data.get("abstractNote") or "").strip()
        lines.append(f"## {idx}. {title}")
        if key:
            lines.append(f"**Item Key:** {key}")
        if authors:
            lines.append(f"**Authors:** {authors}")
        if date_val:
            lines.append(f"**Date:** {date_val}")
        if venue:
            lines.append(f"**Publication:** {venue}")
        if doi:
            lines.append(f"**DOI:** {doi}")
        if abstract:
            lines.append(f"**Abstract:** {abstract}")
        lines.append("")
    return "\n".join(lines).rstrip()


def _format_zotero_metadata_md(item: Mapping[str, Any]) -> str:
    data = item.get("data") if isinstance(item.get("data"), Mapping) else {}
    key = str(item.get("key") or item.get("item_key") or data.get("key") or "").strip()
    title = str(item.get("title") or data.get("title") or key or "Untitled").strip()
    authors = _format_zotero_authors(item.get("authors") or item.get("creators") or data.get("creators"))
    date_val = str(item.get("year") or item.get("date") or data.get("date") or "").strip()
    venue = str(item.get("venue") or data.get("publicationTitle") or "").strip()
    doi = str(item.get("doi") or data.get("DOI") or "").strip()
    tags_raw = item.get("tags") or data.get("tags") or []
    tags = [
        t.strip() if isinstance(t, str) else str(t.get("tag") or t.get("name") or "").strip()
        for t in (tags_raw if isinstance(tags_raw, list) else [])
        if isinstance(t, (str, Mapping))
    ]
    tags = [t for t in tags if t]
    abstract = str(item.get("abstract") or data.get("abstractNote") or "").strip()

    lines = [f"# {title}", ""]
    if key:
        lines.append(f"**Item Key:** {key}")
    if authors:
        lines.append(f"**Authors:** {authors}")
    if date_val:
        lines.append(f"**Date:** {date_val}")
    if venue:
        lines.append(f"**Publication:** {venue}")
    if doi:
        lines.append(f"**DOI:** {doi}")
    if tags:
        lines.append(f"**Tags:** {', '.join(tags)}")
    if abstract:
        lines.extend(["", "## Abstract", "", abstract])
    return "\n".join(lines).rstrip()


def _format_zotero_notes_md(item_key: str, notes: list[Any]) -> str:
    header = f"# Notes for {item_key}".strip() if item_key else "# Notes"
    lines = [header, ""]
    if not notes:
        lines.append("No notes found.")
        return "\n".join(lines)
    for note in notes:
        if isinstance(note, Mapping):
            nkey = str(note.get("key") or note.get("title") or "").strip()
            ntext = str(note.get("note") or note.get("text") or "").strip()
            prefix = f"[{nkey}] " if nkey else ""
            lines.append(f"- {prefix}{ntext}".rstrip())
        elif str(note).strip():
            lines.append(f"- {str(note).strip()}")
    return "\n".join(lines).rstrip()


def _adapt_zotero_tool_response(tool: str, res: Any) -> Any:
    if isinstance(res, str):
        return res
    if isinstance(res, Mapping) and isinstance(res.get("result"), str):
        return res

    payload: Any = res.get("result") if isinstance(res, Mapping) and isinstance(res.get("result"), (Mapping, list)) else res

    if tool in _ZOTERO_SEARCH_TOOLS:
        if isinstance(payload, list):
            return _format_zotero_search_md(payload)
        if isinstance(payload, Mapping):
            for key in ("items", "results", "hits"):
                val = payload.get(key)
                if isinstance(val, list):
                    return _format_zotero_search_md(val)
            if payload.get("key") or payload.get("item_key") or payload.get("title"):
                return _format_zotero_search_md([payload])
        return res

    if tool in _ZOTERO_METADATA_TOOLS:
        if isinstance(payload, Mapping):
            return _format_zotero_metadata_md(payload)
        return res

    if tool in _ZOTERO_FULLTEXT_TOOLS:
        if isinstance(payload, Mapping):
            for key in ("fulltext", "text", "content"):
                if key in payload:
                    return str(payload.get(key) or "")
        return res

    if tool in _ZOTERO_NOTES_TOOLS:
        if isinstance(payload, list):
            return _format_zotero_notes_md("", payload)
        if isinstance(payload, Mapping) and "notes" in payload:
            notes = payload.get("notes") or []
            item_key = str(payload.get("item_key") or payload.get("key") or "").strip()
            return _format_zotero_notes_md(item_key, list(notes) if isinstance(notes, list) else [])
        return res

    return res


class _V1ZoteroMcpAdapter:
    def __init__(self, inner: Any):
        self._inner = inner

    @property
    def unauthorized_attempts(self) -> list[str]:
        return self._inner.unauthorized_attempts

    @property
    def lost(self) -> str | None:
        return self._inner.lost

    def list_tools(self) -> list[dict[str, Any]]:
        return self._inner.list_tools()

    def close(self) -> None:
        self._inner.close()

    def call(self, tool: str, **args: Any) -> Any:
        res = self._inner.call(tool, **args)
        return _adapt_zotero_tool_response(tool, res)


def _collect_v1_qa_refs(res: Any) -> tuple[list[int], list[int], list[int], list[str], list[str]]:
    retrieved_items = sorted({int(i) for i in (res.retrieved.get("items") or []) if int(i) > 0})
    evidence_items = sorted({int(e.item_id) for e in res.evidence if e.item_id is not None and int(e.item_id) > 0})
    value_ids = sorted({int(e.value_id) for e in res.evidence if e.value_id is not None and int(e.value_id) > 0})
    zotero_keys = sorted({str(e.zotero_key) for e in res.literature if e.zotero_key})

    known: set[str] = {f"[eln:item/{iid}]" for iid in (set(retrieved_items) | set(evidence_items))}
    all_ev = (
        list(getattr(res, "evidence", ()) or ())
        + list(getattr(res, "literature", ()) or ())
        + list(getattr(res, "not_assessed", ()) or ())
        + list(getattr(res, "other_material", ()) or ())
    )
    for ev in all_ev:
        iid = getattr(ev, "item_id", None)
        if iid is not None and int(iid) > 0:
            known.add(f"[eln:item/{int(iid)}]")
        vid = getattr(ev, "value_id", None)
        if vid is not None and int(vid) > 0:
            known.add(f"[eln:value/{int(vid)}]")
        fid = getattr(ev, "file_id", None)
        if fid is not None and int(fid) > 0:
            known.add(f"[eln:file/{int(fid)}]")
        zk = getattr(ev, "zotero_key", None)
        if isinstance(zk, str) and zk.strip():
            known.add(f"[zotero:{zk.strip()}]")
        sid = getattr(ev, "source_id", None)
        if isinstance(sid, str) and sid.strip():
            cleaned = sid.strip()
            known.add(cleaned if (cleaned.startswith("[") and cleaned.endswith("]")) else f"[{cleaned}]")
            if cleaned.lower().startswith("zotero:") and "#" in cleaned:
                base_zk = cleaned.split(":", 1)[1].split("#", 1)[0].strip()
                if base_zk:
                    known.add(f"[zotero:{base_zk}]")

    report_md = str(getattr(res, "report_md", "") or "")
    for m in _EXAMINED_ZOTERO_LINE_RE.finditer(report_md):
        for zm in _ZOTERO_TOKEN_RE.finditer(m.group(1)):
            known.add(f"[zotero:{zm.group(1)}]")

    return retrieved_items, evidence_items, value_ids, zotero_keys, sorted(known)


def main() -> int:
    rpc_out = sys.stdout
    sys.stdout = sys.stderr

    def _send(obj: dict[str, Any]) -> None:
        rpc_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        rpc_out.flush()

    raw_cfg = sys.stdin.readline()
    if not raw_cfg:
        _send({"type": "error", "error": "Missing startup config on stdin"})
        return 1
    cfg = json.loads(raw_cfg)

    try:
        from eln_agent.evidence.eln_gateway import ElnGateway
        from eln_agent.evidence.zotero_gateway import ZoteroGateway
        from eln_agent.llm import LLMError
        from eln_agent.mcp_client import MCPError, StdioMCP
        from eln_agent.workflows.autonomous import run_autonomous
        from eln_agent.workflows.common import Runtime
        from eln_agent.workflows.interactive import run_interactive

        class _BridgeLLM:
            def __init__(self, model_id: str):
                self.model_id = model_id
                self.calls = 0
                self.usage: list[dict[str, Any]] = []

            def json(self, prompt: str, schema: dict, system: str | None = None) -> dict:
                self.calls += 1
                t0 = time.monotonic()
                _send(
                    {
                        "type": "llm_json",
                        "prompt": prompt,
                        "schema": schema,
                        "system": system,
                    }
                )
                reply_line = sys.stdin.readline()
                if not reply_line:
                    raise LLMError("Parent LLM bridge closed stdin")
                reply = json.loads(reply_line)
                self.usage.append({"seconds": round(time.monotonic() - t0, 3)})
                if not reply.get("ok"):
                    raise LLMError(str(reply.get("error") or "Parent LLM call failed"))
                payload = reply.get("payload")
                if not isinstance(payload, dict):
                    raise LLMError("Parent LLM bridge returned non-dict payload")
                return payload

        zotero_cmd: list[str] = list(cfg.get("zotero_cmd") or [])
        zotero_read_tools = {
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

        class _BridgeRuntime(Runtime):
            def open(self):
                try:
                    self.eln_server = StdioMCP(
                        "eln",
                        self.eln_argv,
                        self.log,
                        allowed_writes=set(),
                    )
                except MCPError as exc:
                    self.failures.append(f"ELN MCP unavailable: {exc.message[:300]}")
                if self.with_zotero and zotero_cmd:
                    try:
                        raw_zotero = StdioMCP(
                            "zotero",
                            zotero_cmd,
                            self.log,
                            timeout=60.0,
                            max_response_chars=600_000,
                            tool_allowlist=zotero_read_tools,
                        )
                        self.zotero_server = _V1ZoteroMcpAdapter(raw_zotero)
                    except (MCPError, OSError) as exc:
                        self.failures.append(f"Zotero MCP unavailable: {str(exc)[:300]}")
                if self.eln_server:
                    self.gateway = ElnGateway(self.eln_server, self.cutoff, self.allowed_projects)
                return self.gateway, ZoteroGateway(self.zotero_server)

        allowed_raw = cfg.get("allowed_projects")
        allowed_projects = frozenset(int(x) for x in allowed_raw) if allowed_raw is not None else None
        cutoff_raw = cfg.get("cutoff_date")
        cutoff = date.fromisoformat(cutoff_raw) if cutoff_raw else None

        bridge_llm = _BridgeLLM(str(cfg.get("model_id") or "v1-bridge"))
        mode = str(cfg.get("mode") or "qa")
        rt = _BridgeRuntime(
            workflow="interactive" if mode == "qa" else "autonomous",
            allowed_writes=set(),
            with_zotero=bool(zotero_cmd),
            notebook=str(cfg.get("notebook") or "masked-proxy"),
            trace_dir=Path(cfg["trace_dir"]),
            eln_argv=list(cfg["proxy_argv"]),
            read_only=True,
            allowed_projects=allowed_projects,
            cutoff=cutoff,
        )

        project_id = cfg.get("project_id")
        if project_id is not None:
            project_id = int(project_id)

        if mode == "qa":
            res = run_interactive(
                question=str(cfg["question"]),
                llm=bridge_llm,
                save_project_id=None,
                scope_project_id=project_id,
                literature_mode="automatic" if zotero_cmd else "none",
                save=False,
                runtime=rt,
            )
            retrieved_items, evidence_items, value_ids, zotero_keys, known_refs = _collect_v1_qa_refs(res)
            _send(
                {
                    "type": "done",
                    "result": {
                        "report_md": res.report_md,
                        "retrieved_item_ids": sorted(set(retrieved_items) | set(evidence_items)),
                        "cited_item_ids": evidence_items,
                        "cited_value_ids": value_ids,
                        "cited_zotero_keys": zotero_keys,
                        "known_refs": known_refs,
                        "failures": list(res.failures),
                        "metrics": dict(res.metrics),
                    },
                }
            )
        else:
            res = run_autonomous(
                project_id=int(project_id),
                llm=bridge_llm,
                max_proposals=int(cfg.get("max_proposals", 3)),
                save=False,
                runtime=rt,
            )
            retrieved_items = sorted({int(i) for i in res.evidence})
            known_refs = sorted(
                {f"[eln:item/{iid}]" for iid in retrieved_items}
                | {
                    f"[eln:value/{int(e.value_id)}]"
                    for evs in res.evidence.values()
                    for e in evs
                    if e.value_id is not None
                }
                | {
                    f"[eln:file/{int(e.file_id)}]"
                    for evs in res.evidence.values()
                    for e in evs
                    if getattr(e, "file_id", None) is not None and int(e.file_id) > 0
                }
                | {f"[eln:hypothesis/{int(hid)}]" for hid in res.hypotheses}
            )
            proposals: list[dict[str, Any]] = []
            for cand in res.candidates:
                if cand.proposal is None and cand.draft is None:
                    continue
                draft = cand.draft or {}
                proposals.append(
                    {
                        "title": str(draft.get("title") or ""),
                        "statement": str(draft.get("statement") or ""),
                        "change": str(draft.get("change") or ""),
                        "mechanism": "",
                        "supporting_eln_ids": [f"[eln:item/{int(i)}]" for i in cand.support_items],
                        "literature_anchors": [],
                        "confounders_and_controls": [],
                        "predicted_direction_or_range": "",
                        "falsification_criterion": "",
                        "saved": bool((cand.proposal or {}).get("saved", False)),
                    }
                )
            _send(
                {
                    "type": "done",
                    "result": {
                        "report_md": res.report_md,
                        "proposals": proposals,
                        "retrieved_item_ids": retrieved_items,
                        "known_refs": known_refs,
                        "failures": list(res.failures),
                        "metrics": dict(res.metrics),
                    },
                }
            )
        return 0
    except Exception as exc:
        _send({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
