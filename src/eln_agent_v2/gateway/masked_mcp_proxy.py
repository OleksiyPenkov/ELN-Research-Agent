from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping
from typing import Any, BinaryIO

from eln_agent_v2.gateway.holdout import (
    HoldoutSpec,
    extract_max_temperature_c,
    parse_record_date,
)
from eln_agent_v2.mcp_client import WRITE_TOOLS, CallLog, MCPError, StdioMCP

_LIST_ENVELOPE_KEYS = (
    "items",
    "values",
    "results",
    "folders",
    "projects",
    "series",
    "hypotheses",
    "files",
    "rows",
    "points",
    "hits",
    "entries",
    "logs",
    "links",
    "comments",
    "protocols",
    "signatures",
    "issues",
    "data",
)

_COUNT_KEYS = ("total", "count", "returned", "total_count", "total_points")


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _item_id_of(record: Mapping[str, Any], *, allow_generic_id: bool = True) -> int | None:
    keys = ("item_id", "id") if allow_generic_id else ("item_id",)
    for key in keys:
        val = _as_int(record.get(key))
        if val is not None:
            return val
    return None


def _project_id_of(record: Mapping[str, Any]) -> int | None:
    return _as_int(record.get("project_id"))


def _folder_id_of(record: Mapping[str, Any]) -> int | None:
    for key in ("folder_id", "target_folder_id"):
        val = _as_int(record.get(key))
        if val is not None:
            return val
    return None


def _first_int(record: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = _as_int(record.get(key))
        if val is not None:
            return val
    return None


def _decode_tool_result(res: Mapping[str, Any]) -> tuple[Any, bool, bool]:
    has_structured = "structuredContent" in res and res["structuredContent"] is not None
    text = "".join(
        c.get("text", "")
        for c in res.get("content", [])
        if isinstance(c, Mapping) and c.get("type") == "text"
    )
    if has_structured:
        return res["structuredContent"], True, True
    if not text:
        return None, False, False
    try:
        return json.loads(text), False, True
    except json.JSONDecodeError:
        return text, False, False


def _encode_tool_result(payload: Any, *, had_structured: bool, is_json: bool) -> dict[str, Any]:
    text = json.dumps(payload) if is_json else str(payload if payload is not None else "")
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if had_structured:
        out["structuredContent"] = payload
    return out


def _error_result(message: str) -> dict[str, Any]:
    return {"isError": True, "content": [{"type": "text", "text": message}]}


def _extract_list_envelope(payload: Any, preferred_keys: tuple[str, ...] = _LIST_ENVELOPE_KEYS) -> tuple[list[Any] | None, str | None]:
    if isinstance(payload, list):
        return payload, None
    if isinstance(payload, Mapping):
        for key in preferred_keys:
            if isinstance(payload.get(key), list):
                return payload[key], key
    return None, None


def _rebuild_list_envelope(original: Any, key: str | None, rows: list[Any]) -> Any:
    if key is None:
        return rows
    out = dict(original)
    out[key] = rows
    for count_key in _COUNT_KEYS:
        if count_key in out and isinstance(out[count_key], int):
            out[count_key] = len(rows)
    return out


class MaskedMcpProxy:
    def __init__(
        self,
        upstream_argv: list[str],
        holdout: HoldoutSpec,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ):
        self.upstream_argv = list(upstream_argv)
        self.holdout = holdout
        self.holdout_spec_sha256 = holdout.sha256()
        self.scoped_calls: list[dict[str, Any]] = []
        self._upstream = StdioMCP(
            "upstream",
            self.upstream_argv,
            CallLog(),
            allowed_writes=set(),
            timeout=timeout,
            env=env,
        )
        self._upstream_tools: set[str] | None = None
        self._indexed = False
        self._file_index_complete = False
        self._projects: dict[int, dict[str, Any]] = {}
        self._folders: dict[int, dict[str, Any]] = {}
        self._items: dict[int, dict[str, Any]] = {}
        self._item_values: dict[int, list[dict[str, Any]]] = {}
        self._series_meta: dict[int, dict[str, Any]] = {}
        self._file_to_item: dict[int, int] = {}
        self._hidden_folder_ids: set[int] = set(holdout.excluded_folder_ids)
        self._hidden_item_ids: set[int] = set(holdout.excluded_item_ids)

    def __enter__(self) -> MaskedMcpProxy:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self._upstream.close()

    def _raw_upstream_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._upstream._request("tools/call", {"name": name, "arguments": arguments})

    def _upstream_tool_names(self) -> set[str]:
        if self._upstream_tools is None:
            try:
                self._upstream_tools = {t["name"] for t in self._upstream.list_tools() if "name" in t}
            except MCPError:
                self._upstream_tools = set()
        return self._upstream_tools

    def _safe_upstream_payload(self, name: str, arguments: dict[str, Any]) -> Any | None:
        if name in WRITE_TOOLS:
            return None
        tools = self._upstream_tool_names()
        if tools and name not in tools:
            return None
        try:
            res = self._raw_upstream_call(name, arguments)
        except MCPError:
            return None
        if res.get("isError"):
            return None
        payload, _, _ = _decode_tool_result(res)
        return payload

    def _index_item_record(self, rec: Mapping[str, Any]) -> None:
        iid = _item_id_of(rec)
        if iid is None:
            return
        existing = self._items.get(iid, {})
        merged = dict(existing)
        merged.update(rec)
        self._items[iid] = merged
        embedded_vals = rec.get("values")
        if isinstance(embedded_vals, list):
            self._item_values.setdefault(iid, [])
            for v in embedded_vals:
                if isinstance(v, Mapping):
                    self._item_values[iid].append(dict(v))

    def _recompute_hidden(self) -> None:
        hidden_folders = set(self.holdout.excluded_folder_ids)
        for fid, folder in self._folders.items():
            pid = _project_id_of(folder)
            if not self.holdout.is_project_allowed(pid):
                hidden_folders.add(fid)

        changed = True
        while changed:
            changed = False
            for fid, folder in self._folders.items():
                if fid in hidden_folders:
                    continue
                parent_fid = _first_int(folder, "parent_folder_id", "parent_id")
                if parent_fid is not None and parent_fid in hidden_folders:
                    hidden_folders.add(fid)
                    changed = True

        hidden_items = set(self.holdout.excluded_item_ids)
        for iid, item in self._items.items():
            if iid in hidden_items:
                continue
            pid = _project_id_of(item)
            if self.holdout.allowed_projects is not None and not self.holdout.is_project_allowed(pid):
                hidden_items.add(iid)
                continue
            fid = _folder_id_of(item)
            if fid is not None and fid in hidden_folders:
                hidden_items.add(iid)
                continue
            if self.holdout.cutoff_date is not None:
                rec_date = parse_record_date(item)
                if rec_date is not None and rec_date > self.holdout.cutoff_date:
                    hidden_items.add(iid)
                    continue
            if self.holdout.max_temperature_c is not None:
                max_t = extract_max_temperature_c(item, self._item_values.get(iid))
                if max_t is not None and max_t > self.holdout.max_temperature_c:
                    hidden_items.add(iid)
                    continue

        changed = True
        while changed:
            changed = False
            for iid, item in self._items.items():
                if iid in hidden_items:
                    continue
                parent_iid = _first_int(item, "parent_id", "parent_item_id")
                if parent_iid is not None and parent_iid in hidden_items:
                    hidden_items.add(iid)
                    changed = True

        self._hidden_folder_ids = hidden_folders
        self._hidden_item_ids = hidden_items

    def _ensure_index(self) -> None:
        if self._indexed:
            return
        self._indexed = True

        proj_payload = self._safe_upstream_payload("list_projects", {})
        proj_rows, _ = _extract_list_envelope(proj_payload, ("projects", "items", "results"))
        project_ids: list[int] = []
        if proj_rows:
            for p in proj_rows:
                if isinstance(p, Mapping):
                    pid = _as_int(p.get("id") if "id" in p else p.get("project_id"))
                    if pid is not None:
                        self._projects[pid] = dict(p)
                        project_ids.append(pid)

        if project_ids:
            for pid in project_ids:
                f_payload = self._safe_upstream_payload("list_folders", {"project_id": pid})
                f_rows, _ = _extract_list_envelope(f_payload, ("folders", "items", "results"))
                for f in f_rows or ():
                    if isinstance(f, Mapping):
                        fid = _as_int(f.get("id") if "id" in f else f.get("folder_id"))
                        if fid is not None:
                            row = dict(f)
                            row.setdefault("project_id", pid)
                            self._folders[fid] = row

                i_payload = self._safe_upstream_payload("list_items", {"project_id": pid})
                i_rows, _ = _extract_list_envelope(i_payload, ("items", "results"))
                for it in i_rows or ():
                    if isinstance(it, Mapping):
                        row = dict(it)
                        row.setdefault("project_id", pid)
                        self._index_item_record(row)

                if self.holdout.max_temperature_c is not None:
                    v_payload = self._safe_upstream_payload("query_values", {"project_id": pid})
                    v_rows, _ = _extract_list_envelope(v_payload, ("values", "results", "items"))
                    for v in v_rows or ():
                        if isinstance(v, Mapping):
                            viid = _as_int(v.get("item_id"))
                            if viid is not None:
                                self._item_values.setdefault(viid, []).append(dict(v))
        else:
            f_payload = self._safe_upstream_payload("list_folders", {})
            f_rows, _ = _extract_list_envelope(f_payload, ("folders", "items", "results"))
            for f in f_rows or ():
                if isinstance(f, Mapping):
                    fid = _as_int(f.get("id") if "id" in f else f.get("folder_id"))
                    if fid is not None:
                        self._folders[fid] = dict(f)

            i_payload = self._safe_upstream_payload("list_items", {})
            i_rows, _ = _extract_list_envelope(i_payload, ("items", "results"))
            for it in i_rows or ():
                if isinstance(it, Mapping):
                    self._index_item_record(it)

            if self.holdout.max_temperature_c is not None:
                v_payload = self._safe_upstream_payload("query_values", {})
                v_rows, _ = _extract_list_envelope(v_payload, ("values", "results", "items"))
                for v in v_rows or ():
                    if isinstance(v, Mapping):
                        viid = _as_int(v.get("item_id"))
                        if viid is not None:
                            self._item_values.setdefault(viid, []).append(dict(v))

        self._recompute_hidden()

        if self.holdout.max_temperature_c is not None and len(self._items) <= 200:
            needs_detail = [
                iid
                for iid, it in self._items.items()
                if iid not in self._hidden_item_ids and "description" not in it
            ]
            for iid in needs_detail:
                detail = self._safe_upstream_payload("get_item", {"item_id": iid})
                if isinstance(detail, Mapping):
                    self._index_item_record(detail)
            if needs_detail:
                self._recompute_hidden()

    def _ensure_file_index(self) -> None:
        self._ensure_index()
        if self._file_index_complete:
            return
        self._file_index_complete = True
        for iid in list(self._items):
            f_payload = self._safe_upstream_payload("list_files", {"item_id": iid})
            f_rows, _ = _extract_list_envelope(f_payload, ("files", "items", "results"))
            for f in f_rows or ():
                if isinstance(f, Mapping):
                    fid = _as_int(f.get("id") if "id" in f else f.get("file_id"))
                    if fid is not None:
                        self._file_to_item[fid] = iid

    def _ensure_series_meta(self) -> None:
        self._ensure_index()
        if self._series_meta:
            return
        pids = list(self._projects) if self._projects else [None]
        for pid in pids:
            args = {"project_id": pid} if pid is not None else {}
            payload = self._safe_upstream_payload("list_series", args)
            rows, _ = _extract_list_envelope(payload, ("series", "items", "results"))
            for s in rows or ():
                if isinstance(s, Mapping):
                    sid = _as_int(s.get("id") if "id" in s else s.get("series_id"))
                    if sid is not None:
                        self._series_meta[sid] = dict(s)

    def _is_item_hidden(self, item_id: int | None) -> bool:
        if item_id is None:
            return False
        self._ensure_index()
        if item_id in self._hidden_item_ids:
            return True
        if item_id not in self._items:
            detail = self._safe_upstream_payload("get_item", {"item_id": item_id})
            if isinstance(detail, Mapping):
                self._index_item_record(detail)
                self._recompute_hidden()
                return item_id in self._hidden_item_ids
        return False

    def _is_record_visible(self, record: Mapping[str, Any], *, allow_generic_id: bool = True) -> bool:
        self._ensure_index()
        pid = _project_id_of(record)
        if pid is not None and not self.holdout.is_project_allowed(pid):
            return False

        fid = _folder_id_of(record)
        if fid is not None and fid in self._hidden_folder_ids:
            return False

        iid = _item_id_of(record, allow_generic_id=allow_generic_id)
        if iid is not None and self._is_item_hidden(iid):
            return False

        parent_iid = _first_int(record, "parent_id", "parent_item_id")
        if parent_iid is not None and self._is_item_hidden(parent_iid):
            return False

        entity_type = str(record.get("entity_type") or "").strip().lower()
        entity_id = _as_int(record.get("entity_id"))
        if entity_type and entity_id is not None:
            if entity_type == "item" and self._is_item_hidden(entity_id):
                return False
            if entity_type == "folder" and entity_id in self._hidden_folder_ids:
                return False
            if entity_type == "project" and not self.holdout.is_project_allowed(entity_id):
                return False

        if self.holdout.cutoff_date is not None:
            rec_date = parse_record_date(record)
            if rec_date is not None and rec_date > self.holdout.cutoff_date:
                return False

        if self.holdout.max_temperature_c is not None:
            extra_vals = self._item_values.get(iid) if iid is not None else None
            max_t = extract_max_temperature_c(record, extra_vals)
            if max_t is not None and max_t > self.holdout.max_temperature_c:
                return False

        if iid is not None and self.holdout.allowed_projects is not None:
            known = self._items.get(iid)
            if known is not None and not self.holdout.is_project_allowed(_project_id_of(known)):
                return False
            if pid is None and known is None:
                return False

        return True

    def _sanitize_item_dict(self, item: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(item)
        for key in ("children", "links", "linked_items"):
            if isinstance(out.get(key), list):
                cleaned = []
                for entry in out[key]:
                    if isinstance(entry, Mapping):
                        if self._is_record_visible(entry):
                            cleaned.append(entry)
                    elif isinstance(entry, int):
                        if not self._is_item_hidden(entry):
                            cleaned.append(entry)
                    else:
                        cleaned.append(entry)
                out[key] = cleaned
        if isinstance(out.get("files"), list):
            out["files"] = [
                f for f in out["files"]
                if not isinstance(f, Mapping) or self._is_record_visible(f, allow_generic_id=False)
            ]
        return out

    def _filter_series_record(self, series: Mapping[str, Any]) -> dict[str, Any] | None:
        pid = _project_id_of(series)
        if pid is not None and not self.holdout.is_project_allowed(pid):
            return None
        fid = _folder_id_of(series)
        if fid is not None and fid in self._hidden_folder_ids:
            return None
        if self.holdout.cutoff_date is not None:
            rec_date = parse_record_date(series)
            if rec_date is not None and rec_date > self.holdout.cutoff_date:
                return None

        out = dict(series)
        if isinstance(out.get("item_ids"), list):
            out["item_ids"] = [
                iid for iid in out["item_ids"] if not self._is_item_hidden(_as_int(iid))
            ]
        for rows_key in ("rows", "points", "items", "runs"):
            if isinstance(out.get(rows_key), list):
                filtered_rows = [
                    r for r in out[rows_key]
                    if not isinstance(r, Mapping) or self._is_record_visible(r, allow_generic_id=False)
                ]
                out[rows_key] = filtered_rows
                for ck in _COUNT_KEYS:
                    if ck in out and isinstance(out[ck], int):
                        out[ck] = len(filtered_rows)
        return out

    def _filter_hypothesis_record(self, hyp: Mapping[str, Any]) -> dict[str, Any] | None:
        pid = _project_id_of(hyp)
        if pid is not None and not self.holdout.is_project_allowed(pid):
            return None
        fid = _folder_id_of(hyp)
        if fid is not None and fid in self._hidden_folder_ids:
            return None
        scalar_iid = _as_int(hyp.get("item_id"))
        if scalar_iid is not None and self._is_item_hidden(scalar_iid):
            return None
        if self.holdout.cutoff_date is not None:
            rec_date = parse_record_date(hyp)
            if rec_date is not None and rec_date > self.holdout.cutoff_date:
                return None
        if self.holdout.max_temperature_c is not None:
            max_t = extract_max_temperature_c(hyp)
            if max_t is not None and max_t > self.holdout.max_temperature_c:
                return None

        out = dict(hyp)
        had_item_refs = False
        remaining_refs = 0

        if isinstance(out.get("item_ids"), list):
            orig = out["item_ids"]
            if orig:
                had_item_refs = True
            filtered_ids = [x for x in orig if not self._is_item_hidden(_as_int(x))]
            out["item_ids"] = filtered_ids
            remaining_refs += len(filtered_ids)

        for ref_key in ("runs", "evidence", "items"):
            if isinstance(out.get(ref_key), list):
                orig = out[ref_key]
                if orig:
                    had_item_refs = True
                filtered_refs = [
                    r for r in orig
                    if not isinstance(r, Mapping) or self._is_record_visible(r, allow_generic_id=(ref_key == "items"))
                ]
                out[ref_key] = filtered_refs
                remaining_refs += len(filtered_refs)

        if had_item_refs and remaining_refs == 0:
            return None

        if isinstance(out.get("children"), list):
            cleaned_children = []
            for ch in out["children"]:
                if isinstance(ch, Mapping):
                    filtered_ch = self._filter_hypothesis_record(ch)
                    if filtered_ch is not None:
                        cleaned_children.append(filtered_ch)
            out["children"] = cleaned_children

        return out

    def _record_audit(self, tool: str, decision: str, arguments: Mapping[str, Any]) -> None:
        self.scoped_calls.append(
            {
                "tool": tool,
                "decision": decision,
                "holdout_spec_sha256": self.holdout_spec_sha256,
                "args_keys": sorted(str(k) for k in arguments),
            }
        )

    def _recompute_project_stats(self, project_id: int, upstream_payload: Any) -> dict[str, Any]:
        self._ensure_index()
        visible_items = [
            it
            for iid, it in self._items.items()
            if iid not in self._hidden_item_ids and _project_id_of(it) == project_id
        ]
        visible_folders = [
            f
            for fid, f in self._folders.items()
            if fid not in self._hidden_folder_ids and _project_id_of(f) == project_id
        ]

        base = dict(upstream_payload) if isinstance(upstream_payload, Mapping) else {}
        out: dict[str, Any] = {"project_id": project_id}
        for safe_key in ("project_title", "title", "name", "description"):
            if safe_key in base:
                out[safe_key] = base[safe_key]
        if "project_title" not in out and project_id in self._projects:
            title = self._projects[project_id].get("title") or self._projects[project_id].get("name")
            if title:
                out["project_title"] = title

        out["item_count"] = len(visible_items)
        out["folder_count"] = len(visible_folders)
        if "total_items" in base:
            out["total_items"] = len(visible_items)
        if "total_folders" in base:
            out["total_folders"] = len(visible_folders)
        if "items_by_type" in base or "by_type" in base:
            by_type = dict(Counter(str(it.get("item_type") or "unknown") for it in visible_items))
            if "items_by_type" in base:
                out["items_by_type"] = by_type
            if "by_type" in base:
                out["by_type"] = by_type
        if "items_by_level" in base or "by_level" in base:
            by_level = dict(Counter(str(it.get("level")) for it in visible_items if it.get("level") is not None))
            if "items_by_level" in base:
                out["items_by_level"] = by_level
            if "by_level" in base:
                out["by_level"] = by_level

        if any(k in base for k in ("value_count", "total_values", "values_count")):
            v_payload = self._safe_upstream_payload("query_values", {"project_id": project_id})
            v_rows, _ = _extract_list_envelope(v_payload, ("values", "results", "items"))
            visible_values = [
                v for v in (v_rows or ()) if isinstance(v, Mapping) and self._is_record_visible(v, allow_generic_id=False)
            ]
            if "value_count" in base:
                out["value_count"] = len(visible_values)
            if "total_values" in base:
                out["total_values"] = len(visible_values)
            if "values_count" in base:
                out["values_count"] = len(visible_values)

        return out

    def handle_tools_list(self) -> dict[str, Any]:
        raw_tools = self._upstream.list_tools()
        filtered = [t for t in raw_tools if t.get("name") not in WRITE_TOOLS]
        return {"tools": filtered}

    def handle_tool_call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name in WRITE_TOOLS:
            self._record_audit(name, "refused_write", args)
            return _error_result(f"Refused write tool '{name}' in read-only masked proxy")

        self._ensure_index()

        req_pid = _as_int(args.get("project_id"))
        req_fid = _as_int(args.get("folder_id"))
        req_iid = _as_int(args.get("item_id") if "item_id" in args else args.get("id"))

        if name in {
            "get_item",
            "get_values",
            "list_files",
            "get_item_tags",
            "get_item_links",
            "get_comments",
            "get_protocols",
            "get_signatures",
            "wiki_get_page",
        }:
            if req_iid is not None and self._is_item_hidden(req_iid):
                self._record_audit(name, "masked", args)
                return _error_result(f"Item {req_iid} not found")

        if name in {
            "extract_file_key_values",
            "extract_file_data",
            "list_file_columns",
            "get_file_columns",
            "download_file",
        }:
            file_id = _as_int(args.get("file_id"))
            if file_id is not None:
                if file_id not in self._file_to_item:
                    self._ensure_file_index()
                owner_iid = self._file_to_item.get(file_id)
                if owner_iid is not None and self._is_item_hidden(owner_iid):
                    self._record_audit(name, "masked", args)
                    return _error_result(f"File {file_id} not found")
                if (
                    owner_iid is None
                    and self.holdout.allowed_projects is not None
                    and "list_files" in self._upstream_tool_names()
                ):
                    self._record_audit(name, "masked", args)
                    return _error_result(f"File {file_id} not found")

        if name == "get_project_stats":
            if req_pid is not None and not self.holdout.is_project_allowed(req_pid):
                self._record_audit(name, "masked", args)
                return _error_result(f"Project {req_pid} not found")

        if name == "find_hypotheses_for_item":
            raw_ids = args.get("item_ids")
            if isinstance(raw_ids, list):
                visible_ids = [x for x in raw_ids if not self._is_item_hidden(_as_int(x))]
                if not visible_ids:
                    self._record_audit(name, "masked", args)
                    return _encode_tool_result({"hypotheses": []}, had_structured=False, is_json=True)
                args["item_ids"] = visible_ids

        if name in {"list_folders", "list_items", "query_values", "search", "search_semantic", "list_series", "list_hypotheses", "get_hypothesis_tree"}:
            if req_pid is not None and not self.holdout.is_project_allowed(req_pid):
                self._record_audit(name, "masked", args)
                key_map = {
                    "list_folders": "folders",
                    "list_items": "items",
                    "query_values": "values",
                    "search": "results",
                    "search_semantic": "results",
                    "list_series": "series",
                    "list_hypotheses": "hypotheses",
                    "get_hypothesis_tree": "hypotheses",
                }
                return _encode_tool_result({key_map[name]: [], "total": 0}, had_structured=False, is_json=True)
            if req_fid is not None and req_fid in self._hidden_folder_ids:
                self._record_audit(name, "masked", args)
                key_name = "items" if name == "list_items" else "results"
                return _encode_tool_result({key_name: [], "total": 0}, had_structured=False, is_json=True)

        try:
            raw_res = self._raw_upstream_call(name, args)
        except MCPError as exc:
            self._record_audit(name, "upstream_error", args)
            return _error_result(str(exc))

        if raw_res.get("isError"):
            self._record_audit(name, "upstream_error", args)
            return raw_res

        payload, had_structured, is_json = _decode_tool_result(raw_res)
        if not is_json:
            self._record_audit(name, "allowed", args)
            return raw_res

        filtered, blocked_error = self._filter_tool_payload(name, args, payload)
        if blocked_error is not None:
            self._record_audit(name, "masked", args)
            return _error_result(blocked_error)

        self._record_audit(name, "allowed", args)
        return _encode_tool_result(filtered, had_structured=had_structured, is_json=True)

    def _filter_tool_payload(
        self,
        name: str,
        args: Mapping[str, Any],
        payload: Any,
    ) -> tuple[Any, str | None]:
        if name == "list_projects":
            rows, key = _extract_list_envelope(payload, ("projects", "items", "results"))
            if rows is not None:
                visible = []
                for p in rows:
                    if not isinstance(p, Mapping):
                        continue
                    pid = _as_int(p.get("id") if "id" in p else p.get("project_id"))
                    if self.holdout.is_project_allowed(pid):
                        cleaned = dict(p)
                        if pid is not None and "item_count" in cleaned:
                            cleaned["item_count"] = sum(
                                1
                                for iid, it in self._items.items()
                                if iid not in self._hidden_item_ids and _project_id_of(it) == pid
                            )
                        visible.append(cleaned)
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "list_folders":
            rows, key = _extract_list_envelope(payload, ("folders", "items", "results"))
            if rows is not None:
                visible = []
                for f in rows:
                    if not isinstance(f, Mapping):
                        continue
                    fid = _as_int(f.get("id") if "id" in f else f.get("folder_id"))
                    pid = _project_id_of(f)
                    if fid is not None and fid in self._hidden_folder_ids:
                        continue
                    if pid is not None and not self.holdout.is_project_allowed(pid):
                        continue
                    cleaned = dict(f)
                    if fid is not None and "item_count" in cleaned:
                        cleaned["item_count"] = sum(
                            1
                            for iid, it in self._items.items()
                            if iid not in self._hidden_item_ids and _folder_id_of(it) == fid
                        )
                    visible.append(cleaned)
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "list_items":
            rows, key = _extract_list_envelope(payload, ("items", "results"))
            if rows is not None:
                visible = [
                    self._sanitize_item_dict(it)
                    for it in rows
                    if isinstance(it, Mapping) and self._is_record_visible(it)
                ]
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "get_item":
            if isinstance(payload, Mapping):
                self._index_item_record(payload)
                self._recompute_hidden()
                if not self._is_record_visible(payload):
                    iid = _item_id_of(payload)
                    return None, f"Item {iid} not found"
                return self._sanitize_item_dict(payload), None

        if name in {"query_values", "get_values", "correlate_values", "check_value_drift", "report_value_issues"}:
            rows, key = _extract_list_envelope(payload, ("values", "results", "rows", "issues", "items"))
            if rows is not None:
                visible = [
                    r for r in rows
                    if not isinstance(r, Mapping) or self._is_record_visible(r, allow_generic_id=False)
                ]
                return _rebuild_list_envelope(payload, key, visible), None

        if name in {"search", "search_semantic"}:
            if isinstance(payload, Mapping):
                if any(k in payload for k in ("items", "folders", "files", "values", "hypotheses")) and "results" not in payload:
                    out = dict(payload)
                    if isinstance(out.get("items"), list):
                        out["items"] = [
                            self._sanitize_item_dict(x)
                            for x in out["items"]
                            if isinstance(x, Mapping) and self._is_record_visible(x)
                        ]
                    if isinstance(out.get("folders"), list):
                        out["folders"] = [
                            f for f in out["folders"]
                            if isinstance(f, Mapping)
                            and _as_int(f.get("id") if "id" in f else f.get("folder_id")) not in self._hidden_folder_ids
                            and self.holdout.is_project_allowed(_project_id_of(f))
                        ]
                    for rk in ("files", "values"):
                        if isinstance(out.get(rk), list):
                            out[rk] = [
                                x for x in out[rk]
                                if isinstance(x, Mapping) and self._is_record_visible(x, allow_generic_id=False)
                            ]
                    if isinstance(out.get("hypotheses"), list):
                        out["hypotheses"] = [
                            fh
                            for h in out["hypotheses"]
                            if isinstance(h, Mapping)
                            for fh in (self._filter_hypothesis_record(h),)
                            if fh is not None
                        ]
                    return out, None
            rows, key = _extract_list_envelope(payload, ("results", "items", "hits"))
            if rows is not None:
                visible = [
                    self._sanitize_item_dict(r) if isinstance(r, Mapping) else r
                    for r in rows
                    if not isinstance(r, Mapping) or self._is_record_visible(r)
                ]
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "list_series":
            rows, key = _extract_list_envelope(payload, ("series", "items", "results"))
            if rows is not None:
                visible = []
                for s in rows:
                    if not isinstance(s, Mapping):
                        continue
                    sid = _as_int(s.get("id") if "id" in s else s.get("series_id"))
                    if sid is not None:
                        self._series_meta[sid] = dict(s)
                    filtered_s = self._filter_series_record(s)
                    if filtered_s is not None:
                        visible.append(filtered_s)
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "get_series_table":
            if isinstance(payload, Mapping):
                sid = _as_int(args.get("series_id") or payload.get("series_id") or payload.get("id"))
                merged = dict(payload)
                if sid is not None:
                    if sid not in self._series_meta:
                        self._ensure_series_meta()
                    meta = self._series_meta.get(sid)
                    if meta:
                        for mk in ("project_id", "target_folder_id", "folder_id"):
                            if merged.get(mk) is None and meta.get(mk) is not None:
                                merged[mk] = meta[mk]
                filtered_s = self._filter_series_record(merged)
                if filtered_s is None:
                    return None, f"Series {sid} not found"
                return filtered_s, None

        if name in {"list_hypotheses", "find_hypotheses_for_item", "get_hypothesis_tree"}:
            rows, key = _extract_list_envelope(payload, ("hypotheses", "results", "items", "tree"))
            if rows is not None:
                visible = []
                for h in rows:
                    if not isinstance(h, Mapping):
                        continue
                    fh = self._filter_hypothesis_record(h)
                    if fh is not None:
                        visible.append(fh)
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "get_hypothesis":
            if isinstance(payload, Mapping):
                fh = self._filter_hypothesis_record(payload)
                if fh is None:
                    hid = _as_int(args.get("hypothesis_id") or payload.get("id"))
                    return None, f"Hypothesis {hid} not found"
                return fh, None

        if name == "list_files":
            rows, key = _extract_list_envelope(payload, ("files", "items", "results"))
            if rows is not None:
                req_iid = _as_int(args.get("item_id"))
                visible = []
                for f in rows:
                    if not isinstance(f, Mapping):
                        continue
                    fid = _as_int(f.get("id") if "id" in f else f.get("file_id"))
                    fiid = _as_int(f.get("item_id")) if "item_id" in f else req_iid
                    if fid is not None and fiid is not None:
                        self._file_to_item[fid] = fiid
                    if fiid is not None and self._is_item_hidden(fiid):
                        continue
                    if not self._is_record_visible(f, allow_generic_id=False):
                        continue
                    visible.append(dict(f))
                return _rebuild_list_envelope(payload, key, visible), None

        if name in {"extract_file_key_values", "extract_file_data", "list_file_columns", "get_file_columns", "download_file"}:
            if isinstance(payload, Mapping):
                fid = _as_int(args.get("file_id") or payload.get("file_id"))
                fiid = _as_int(payload.get("item_id"))
                if fid is not None and fiid is not None:
                    self._file_to_item[fid] = fiid
                if fiid is not None and self._is_item_hidden(fiid):
                    return None, f"File {fid} not found"
                if not self._is_record_visible(payload, allow_generic_id=False):
                    return None, f"File {fid} not found"
            return payload, None

        if name == "get_project_stats":
            pid = _as_int(args.get("project_id"))
            if pid is None and isinstance(payload, Mapping):
                pid = _as_int(payload.get("project_id"))
            if pid is not None:
                return self._recompute_project_stats(pid, payload), None

        rows, key = _extract_list_envelope(payload)
        if rows is not None:
            visible = [
                r for r in rows
                if not isinstance(r, Mapping) or self._is_record_visible(r)
            ]
            return _rebuild_list_envelope(payload, key, visible), None

        return payload, None

    def handle_request(self, msg: Mapping[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        if "id" not in msg or method == "notifications/initialized":
            return None
        rid = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": rid, "result": self._upstream.server_info}
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": self.handle_tools_list()}
        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            result = self.handle_tool_call(tool_name, tool_args)
            return {"jsonrpc": "2.0", "id": rid, "result": result}
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(
        self,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
    ) -> None:
        in_stream = stdin if stdin is not None else sys.stdin.buffer
        out_stream = stdout if stdout is not None else sys.stdout.buffer
        try:
            for raw_line in in_stream:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                resp = self.handle_request(msg)
                if resp is not None:
                    out_stream.write((json.dumps(resp) + "\n").encode("utf-8"))
                    out_stream.flush()
        finally:
            self.close()


def _parse_cli_args(argv: list[str] | None = None) -> tuple[HoldoutSpec, list[str]]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        sep = raw.index("--")
        proxy_args = raw[:sep]
        upstream_argv = raw[sep + 1 :]
    else:
        proxy_args = raw
        upstream_argv = []

    parser = argparse.ArgumentParser(prog="masked_mcp_proxy")
    parser.add_argument("--holdout-json", required=True, help="Path to HoldoutSpec JSON file")
    ns, remaining = parser.parse_known_args(proxy_args)
    if not upstream_argv:
        upstream_argv = remaining
    if not upstream_argv:
        parser.error("Upstream command is required after '--'")
    spec = HoldoutSpec.from_json_file(ns.holdout_json)
    return spec, upstream_argv


def main(argv: list[str] | None = None) -> int:
    spec, upstream_argv = _parse_cli_args(argv)
    proxy = MaskedMcpProxy(upstream_argv, spec)
    proxy.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
