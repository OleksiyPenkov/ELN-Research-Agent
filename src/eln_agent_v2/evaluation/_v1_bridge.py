from __future__ import annotations

import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

_EXAMINED_ZOTERO_LINE_RE = re.compile(r"Zotero items examined:\s*(.+)", re.IGNORECASE)
_ZOTERO_TOKEN_RE = re.compile(r"\[zotero:([A-Za-z0-9_-]+)\]", re.IGNORECASE)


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
                        self.zotero_server = StdioMCP(
                            "zotero",
                            zotero_cmd,
                            self.log,
                            timeout=60.0,
                            tool_allowlist=zotero_read_tools,
                        )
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
