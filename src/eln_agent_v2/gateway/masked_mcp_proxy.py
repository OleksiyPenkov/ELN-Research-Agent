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
    extract_temperatures_c_from_text,
    parse_record_date,
)
from eln_agent_v2.mcp_client import WRITE_TOOLS, CallLog, MCPError, StdioMCP

_LIST_ENVELOPE_KEYS = (
    "groups",
    "items",
    "specimens",
    "experiments",
    "tests",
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

_COUNT_KEYS = ("total", "count", "returned", "total_count", "total_points", "total_groups")

_ITEM_SCOPED_TOOLS = frozenset(
    {
        "get_item",
        "get_specimen",
        "get_values",
        "list_experiments",
        "list_tests",
        "list_files",
        "get_item_tags",
        "get_item_links",
        "get_comments",
        "get_protocols",
        "get_signatures",
        "wiki_get_page",
    }
)

_FILE_SCOPED_TOOLS = frozenset(
    {
        "extract_file_key_values",
        "extract_file_data",
        "list_file_columns",
        "get_file_columns",
        "download_file",
    }
)

_GLOBAL_SCHEMA_TOOLS = frozenset(
    {
        "list_value_types",
        "list_tags",
        "list_equipment",
        "list_action_types",
        "list_file_types",
        "list_users",
        "list_audit_rules",
    }
)

_LINK_ITEM_KEYS = (
    "source_item_id",
    "target_item_id",
    "from_item_id",
    "to_item_id",
    "linked_item_id",
    "related_item_id",
    "other_item_id",
    "item_id",
)

_HYPOTHESIS_AGGREGATE_KEYS = (
    "headline",
    "run_count",
    "evidence_count",
    "support_count",
    "contradict_count",
    "summary_stats",
    "aggregates",
)


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _item_id_of(record: Mapping[str, Any], *, allow_generic_id: bool = True) -> int | None:
    keys = ("item_id", "specimen_id", "id") if allow_generic_id else ("item_id", "specimen_id")
    for key in keys:
        val = _as_int(record.get(key))
        if val is not None and val > 0:
            return val
    return None


def _project_id_of(record: Mapping[str, Any]) -> int | None:
    val = _as_int(record.get("project_id"))
    return val if val is not None and val > 0 else None


def _folder_id_of(record: Mapping[str, Any]) -> int | None:
    for key in ("folder_id", "target_folder_id"):
        val = _as_int(record.get(key))
        if val is not None and val > 0:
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


def _extract_list_envelope(
    payload: Any,
    preferred_keys: tuple[str, ...] = _LIST_ENVELOPE_KEYS,
) -> tuple[list[Any] | None, str | None]:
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
        self._series_meta_complete = False
        self._projects: dict[int, dict[str, Any]] = {}
        self._folders: dict[int, dict[str, Any]] = {}
        self._items: dict[int, dict[str, Any]] = {}
        self._item_values: dict[int, list[dict[str, Any]]] = {}
        self._series_meta: dict[int, dict[str, Any]] = {}
        self._hypothesis_cache: dict[int, dict[str, Any] | None] = {}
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
        existing_tags = existing.get("tags")
        merged.update(rec)
        if not merged.get("tags") and existing_tags:
            merged["tags"] = existing_tags
        self._items[iid] = merged
        embedded_vals = rec.get("values")
        if isinstance(embedded_vals, list):
            self._item_values.setdefault(iid, [])
            for v in embedded_vals:
                if isinstance(v, Mapping):
                    self._item_values[iid].append(dict(v))

    def _target_project_ids(self) -> list[int]:
        if self.holdout.allowed_projects is not None:
            return sorted(self.holdout.allowed_projects)
        return sorted(self._projects)

    def _list_items_with_tags(self, project_id: int | None) -> Any | None:
        args: dict[str, Any] = {"include_tags": True}
        if project_id is not None:
            args["project_id"] = project_id
        payload = self._safe_upstream_payload("list_items", args)
        if payload is not None:
            return payload
        fallback_args = {"project_id": project_id} if project_id is not None else {}
        return self._safe_upstream_payload("list_items", fallback_args)

    def _index_project_values(self, project_id: int | None, project_item_ids: list[int]) -> None:
        args = {"project_id": project_id} if project_id is not None else {}
        v_payload = self._safe_upstream_payload("query_values", args)
        v_rows, _ = _extract_list_envelope(v_payload, ("values", "results", "items"))
        for v in v_rows or ():
            if isinstance(v, Mapping):
                viid = _as_int(v.get("item_id"))
                if viid is not None:
                    self._item_values.setdefault(viid, []).append(dict(v))
        truncated = isinstance(v_payload, Mapping) and bool(
            v_payload.get("truncated") or v_payload.get("has_more")
        )
        if truncated and "get_values" in self._upstream_tool_names():
            for iid in project_item_ids:
                gv_payload = self._safe_upstream_payload("get_values", {"item_id": iid})
                gv_rows, _ = _extract_list_envelope(gv_payload, ("values", "results", "items"))
                if gv_rows:
                    self._item_values[iid] = [dict(v) for v in gv_rows if isinstance(v, Mapping)]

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
        if proj_rows:
            for p in proj_rows:
                if isinstance(p, Mapping):
                    pid = _first_int(p, "id", "project_id")
                    if pid is not None:
                        self._projects[pid] = dict(p)

        target_pids = self._target_project_ids()
        if self.holdout.allowed_projects is not None or target_pids:
            for pid in target_pids:
                f_payload = self._safe_upstream_payload("list_folders", {"project_id": pid})
                f_rows, _ = _extract_list_envelope(f_payload, ("folders", "items", "results"))
                for f in f_rows or ():
                    if isinstance(f, Mapping):
                        fid = _first_int(f, "id", "folder_id")
                        if fid is not None:
                            row = dict(f)
                            row.setdefault("project_id", pid)
                            self._folders[fid] = row

                i_payload = self._list_items_with_tags(pid)
                i_rows, _ = _extract_list_envelope(i_payload, ("items", "results"))
                if not i_rows and "list_specimens" in self._upstream_tool_names():
                    s_payload = self._safe_upstream_payload("list_specimens", {"project_id": pid})
                    i_rows, _ = _extract_list_envelope(s_payload, ("specimens", "items", "results"))
                project_item_ids: list[int] = []
                for it in i_rows or ():
                    if isinstance(it, Mapping):
                        row = dict(it)
                        row.setdefault("project_id", pid)
                        self._index_item_record(row)
                        iid = _item_id_of(row)
                        if iid is not None:
                            project_item_ids.append(iid)

                if self.holdout.max_temperature_c is not None:
                    self._index_project_values(pid, project_item_ids)
        else:
            f_payload = self._safe_upstream_payload("list_folders", {})
            f_rows, _ = _extract_list_envelope(f_payload, ("folders", "items", "results"))
            for f in f_rows or ():
                if isinstance(f, Mapping):
                    fid = _first_int(f, "id", "folder_id")
                    if fid is not None:
                        self._folders[fid] = dict(f)

            i_payload = self._list_items_with_tags(None)
            i_rows, _ = _extract_list_envelope(i_payload, ("items", "results"))
            all_item_ids: list[int] = []
            for it in i_rows or ():
                if isinstance(it, Mapping):
                    self._index_item_record(it)
                    iid = _item_id_of(it)
                    if iid is not None:
                        all_item_ids.append(iid)

            if self.holdout.max_temperature_c is not None:
                self._index_project_values(None, all_item_ids)

        self._recompute_hidden()

        if self.holdout.max_temperature_c is not None:
            needs_detail = [
                iid
                for iid, it in self._items.items()
                if iid not in self._hidden_item_ids
                and ("description" not in it or ("entries" not in it and "notes" not in it))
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
        item_ids = set(self._items) | set(self.holdout.excluded_item_ids)
        for iid in sorted(item_ids):
            f_payload = self._safe_upstream_payload("list_files", {"item_id": iid})
            f_rows, _ = _extract_list_envelope(f_payload, ("files", "items", "results"))
            for f in f_rows or ():
                if isinstance(f, Mapping):
                    fid = _first_int(f, "id", "file_id")
                    if fid is not None:
                        self._file_to_item[fid] = iid

    def _ensure_series_meta(self) -> None:
        self._ensure_index()
        if self._series_meta_complete:
            return
        self._series_meta_complete = True
        pids = self._target_project_ids()
        if self.holdout.allowed_projects is not None:
            targets: list[int | None] = list(pids)
        else:
            targets = list(pids) if pids else [None]
        for pid in targets:
            args = {"project_id": pid} if pid is not None else {}
            payload = self._safe_upstream_payload("list_series", args)
            rows, _ = _extract_list_envelope(payload, ("series", "items", "results"))
            for s in rows or ():
                if isinstance(s, Mapping):
                    sid = _first_int(s, "id", "series_id")
                    if sid is not None:
                        self._series_meta[sid] = dict(s)

    def _is_item_hidden(self, item_id: int | None) -> bool:
        if item_id is None or item_id <= 0:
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
            if self.holdout.allowed_projects is not None:
                return True
        return False

    def _is_file_hidden(self, file_id: int | None) -> bool:
        if file_id is None or file_id <= 0:
            return False
        self._ensure_index()
        if file_id not in self._file_to_item:
            self._ensure_file_index()
        owner_iid = self._file_to_item.get(file_id)
        if owner_iid is not None:
            return self._is_item_hidden(owner_iid)
        if self.holdout.is_active() and "list_files" in self._upstream_tool_names():
            return True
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

    def _is_link_record_visible(self, rec: Mapping[str, Any]) -> bool:
        has_explicit_endpoint = False
        for key in _LINK_ITEM_KEYS:
            val = _as_int(rec.get(key))
            if val is not None and val > 0:
                has_explicit_endpoint = True
                if self._is_item_hidden(val):
                    return False
        if not has_explicit_endpoint:
            generic = _as_int(rec.get("id"))
            if generic is not None and generic > 0 and self._is_item_hidden(generic):
                return False
        return self._is_record_visible(rec, allow_generic_id=False)

    def _is_search_hit_visible(self, hit: Mapping[str, Any]) -> bool:
        hit_type = str(hit.get("type") or hit.get("entity_type") or hit.get("kind") or "").strip().lower()
        if hit_type == "folder":
            pid = _project_id_of(hit)
            if pid is not None and not self.holdout.is_project_allowed(pid):
                return False
            fid = _first_int(hit, "folder_id", "id")
            if fid is not None and fid in self._hidden_folder_ids:
                return False
            if (
                self.holdout.allowed_projects is not None
                and pid is None
                and (fid is None or fid not in self._folders)
            ):
                return False
            if fid is not None and fid in self._folders:
                if not self.holdout.is_project_allowed(_project_id_of(self._folders[fid])):
                    return False
            if self.holdout.cutoff_date is not None:
                rec_date = parse_record_date(hit)
                if rec_date is not None and rec_date > self.holdout.cutoff_date:
                    return False
            if self.holdout.max_temperature_c is not None:
                max_t = extract_max_temperature_c(hit)
                if max_t is not None and max_t > self.holdout.max_temperature_c:
                    return False
            return True
        if hit_type == "project":
            return self.holdout.is_project_allowed(_first_int(hit, "project_id", "id"))
        if hit_type == "file":
            file_id = _first_int(hit, "file_id", "id")
            if file_id is not None and self._is_file_hidden(file_id):
                return False
            return self._is_record_visible(hit, allow_generic_id=False)
        if hit_type == "hypothesis":
            return self._filter_hypothesis_record(hit) is not None
        return self._is_record_visible(hit, allow_generic_id=True)

    def _filter_search_group(self, group: Mapping[str, Any]) -> dict[str, Any] | None:
        meta_only = {k: v for k, v in group.items() if k != "passages"}
        if not self._is_search_hit_visible(meta_only):
            return None
        out = dict(group)
        raw_passages = out.get("passages")
        if isinstance(raw_passages, list):
            kept_passages = []
            for p in raw_passages:
                if not isinstance(p, Mapping):
                    kept_passages.append(p)
                    continue
                pfid = _as_int(p.get("file_id"))
                if pfid is not None and self._is_file_hidden(pfid):
                    continue
                if not self._is_record_visible(p, allow_generic_id=False):
                    continue
                kept_passages.append(dict(p))
            if raw_passages and not kept_passages:
                return None
            out["passages"] = kept_passages
        return out

    def _sanitize_item_dict(self, item: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(item)
        for key in ("children", "links", "linked_items"):
            if isinstance(out.get(key), list):
                cleaned = []
                for entry in out[key]:
                    if isinstance(entry, Mapping):
                        if self._is_link_record_visible(entry):
                            cleaned.append(entry)
                    else:
                        as_i = _as_int(entry)
                        if as_i is not None:
                            if not self._is_item_hidden(as_i):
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

    def _sanitize_nested_cell_value(self, value: Any) -> tuple[Any, bool, bool]:
        if isinstance(value, Mapping):
            has_ref = _as_int(value.get("item_id")) is not None
            if not self._is_record_visible(value, allow_generic_id=False):
                return None, True, has_ref
            cleaned_map: dict[str, Any] = {}
            removed_any = False
            nested_has_ref = has_ref
            for k, v in value.items():
                if k in ("item_ids", "excluded_item_ids") and isinstance(v, list):
                    orig_ids = list(v)
                    kept_ids = [x for x in orig_ids if not self._is_item_hidden(_as_int(x))]
                    if len(kept_ids) != len(orig_ids):
                        removed_any = True
                    if orig_ids:
                        nested_has_ref = True
                    cleaned_map[k] = kept_ids
                else:
                    cv, rem, href = self._sanitize_nested_cell_value(v)
                    if rem:
                        removed_any = True
                    if href:
                        nested_has_ref = True
                    if not (isinstance(v, Mapping) and cv is None and rem):
                        cleaned_map[k] = cv
            if has_ref or not removed_any:
                return cleaned_map, removed_any, nested_has_ref
            for list_key in ("hits", "items", "runs", "values", "points"):
                if isinstance(value.get(list_key), list) and value[list_key] and not cleaned_map.get(list_key):
                    return None, True, True
            return cleaned_map, removed_any, nested_has_ref
        if isinstance(value, list):
            kept_list = []
            removed_any = False
            any_ref = False
            for elem in value:
                ce, rem, href = self._sanitize_nested_cell_value(elem)
                if rem:
                    removed_any = True
                if href:
                    any_ref = True
                if isinstance(elem, Mapping) and ce is None and rem:
                    continue
                kept_list.append(ce)
            return kept_list, removed_any, any_ref
        return value, False, False

    def _filter_series_row(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        row_meta = {k: v for k, v in row.items() if k != "cells"}
        if not self._is_record_visible(row_meta, allow_generic_id=False):
            return None
        out = dict(row)
        for id_list_key in ("item_ids", "excluded_item_ids"):
            if isinstance(out.get(id_list_key), list):
                orig = out[id_list_key]
                kept = [x for x in orig if not self._is_item_hidden(_as_int(x))]
                if orig and not kept and id_list_key == "item_ids":
                    return None
                out[id_list_key] = kept

        if "cells" in out:
            raw_cells = out["cells"]
            if isinstance(raw_cells, Mapping):
                cleaned_cells: dict[str, Any] = {}
                had_cell_item_refs = False
                remaining_cell_items = 0
                for col, cval in raw_cells.items():
                    cc, rem, href = self._sanitize_nested_cell_value(cval)
                    if href:
                        had_cell_item_refs = True
                    if isinstance(cval, Mapping) and cc is None and rem:
                        continue
                    if isinstance(cval, list) and href and not cc:
                        continue
                    if href:
                        remaining_cell_items += 1
                    cleaned_cells[col] = cc
                if had_cell_item_refs and remaining_cell_items == 0:
                    return None
                out["cells"] = cleaned_cells
            elif isinstance(raw_cells, list):
                kept_cells = []
                had_cell_item_refs = False
                remaining_cell_items = 0
                for cval in raw_cells:
                    cc, rem, href = self._sanitize_nested_cell_value(cval)
                    if href:
                        had_cell_item_refs = True
                    if isinstance(cval, Mapping) and cc is None and rem:
                        continue
                    if href and (
                        (isinstance(cval, Mapping) and cc is not None)
                        or (isinstance(cval, list) and bool(cc))
                    ):
                        remaining_cell_items += 1
                    kept_cells.append(cc)
                if had_cell_item_refs and remaining_cell_items == 0:
                    return None
                out["cells"] = kept_cells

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

        plan = series.get("plan")
        if isinstance(plan, Mapping):
            plan_pid = _project_id_of(plan)
            if plan_pid is not None and not self.holdout.is_project_allowed(plan_pid):
                return None
            plan_fid = _folder_id_of(plan)
            if plan_fid is not None and plan_fid in self._hidden_folder_ids:
                return None
            if self.holdout.cutoff_date is not None:
                plan_date = parse_record_date(plan)
                if plan_date is not None and plan_date > self.holdout.cutoff_date:
                    return None
            if self.holdout.max_temperature_c is not None:
                plan_t = extract_max_temperature_c(plan)
                if plan_t is not None and plan_t > self.holdout.max_temperature_c:
                    return None

        if self.holdout.max_temperature_c is not None:
            meta_only = {k: v for k, v in series.items() if k not in ("rows", "points", "items", "runs", "plan")}
            series_t = extract_max_temperature_c(meta_only)
            if series_t is not None and series_t > self.holdout.max_temperature_c:
                return None

        out = dict(series)
        for id_list_key in ("item_ids", "excluded_item_ids"):
            if isinstance(out.get(id_list_key), list):
                out[id_list_key] = [
                    iid for iid in out[id_list_key] if not self._is_item_hidden(_as_int(iid))
                ]

        if isinstance(plan, Mapping):
            cleaned_plan = dict(plan)
            for id_list_key in ("item_ids", "excluded_item_ids"):
                if isinstance(cleaned_plan.get(id_list_key), list):
                    cleaned_plan[id_list_key] = [
                        iid for iid in cleaned_plan[id_list_key] if not self._is_item_hidden(_as_int(iid))
                    ]
            if isinstance(cleaned_plan.get("points"), list):
                cleaned_plan["points"] = [
                    fr
                    for p in cleaned_plan["points"]
                    for fr in (self._filter_series_row(p) if isinstance(p, Mapping) else p,)
                    if fr is not None
                ]
            out["plan"] = cleaned_plan

        for rows_key in ("rows", "points", "items", "runs"):
            if isinstance(out.get(rows_key), list):
                filtered_rows = []
                for r in out[rows_key]:
                    if isinstance(r, Mapping):
                        fr = self._filter_series_row(r)
                        if fr is not None:
                            filtered_rows.append(fr)
                    else:
                        filtered_rows.append(r)
                out[rows_key] = filtered_rows
                for ck in _COUNT_KEYS:
                    if ck in out and isinstance(out[ck], int):
                        out[ck] = len(filtered_rows)
        return out

    def _hydrate_hypothesis(self, hyp_id: int) -> dict[str, Any] | None:
        if hyp_id not in self._hypothesis_cache:
            detail = self._safe_upstream_payload("get_hypothesis", {"hypothesis_id": hyp_id})
            self._hypothesis_cache[hyp_id] = dict(detail) if isinstance(detail, Mapping) else None
        return self._hypothesis_cache[hyp_id]

    def _check_hypothesis_refs(self, record: Mapping[str, Any]) -> tuple[bool, int, bool]:
        had_refs = False
        remaining = 0
        stripped = False
        if isinstance(record.get("item_ids"), list):
            orig = record["item_ids"]
            if orig:
                had_refs = True
            kept = [x for x in orig if not self._is_item_hidden(_as_int(x))]
            if len(kept) != len(orig):
                stripped = True
            remaining += len(kept)
        for ref_key in ("runs", "evidence", "items"):
            if isinstance(record.get(ref_key), list):
                orig = record[ref_key]
                if orig:
                    had_refs = True
                kept = [
                    r
                    for r in orig
                    if not isinstance(r, Mapping)
                    or self._is_record_visible(r, allow_generic_id=(ref_key == "items"))
                ]
                if len(kept) != len(orig):
                    stripped = True
                remaining += len(kept)
        return had_refs, remaining, stripped

    def _filter_hypothesis_record_with_status(
        self,
        hyp: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, bool]:
        pid = _project_id_of(hyp)
        if pid is not None and not self.holdout.is_project_allowed(pid):
            return None, True
        fid = _folder_id_of(hyp)
        if fid is not None and fid in self._hidden_folder_ids:
            return None, True
        scalar_iid = _as_int(hyp.get("item_id"))
        if scalar_iid is not None and self._is_item_hidden(scalar_iid):
            return None, True
        if self.holdout.cutoff_date is not None:
            rec_date = parse_record_date(hyp)
            if rec_date is not None and rec_date > self.holdout.cutoff_date:
                return None, True
        if self.holdout.max_temperature_c is not None:
            max_t = extract_max_temperature_c(hyp)
            if max_t is not None and max_t > self.holdout.max_temperature_c:
                return None, True

        out = dict(hyp)
        had_item_refs = False
        remaining_refs = 0
        stripped_any = False

        has_inline_ref_fields = any(
            isinstance(out.get(k), list) for k in ("item_ids", "runs", "evidence", "items")
        )
        if not has_inline_ref_fields and self.holdout.is_active():
            hid = _first_int(out, "id", "hypothesis_id")
            detail = self._hydrate_hypothesis(hid) if hid is not None else None
            if detail is not None:
                d_pid = _project_id_of(detail)
                if d_pid is not None and not self.holdout.is_project_allowed(d_pid):
                    return None, True
                d_fid = _folder_id_of(detail)
                if d_fid is not None and d_fid in self._hidden_folder_ids:
                    return None, True
                d_scalar_iid = _as_int(detail.get("item_id"))
                if d_scalar_iid is not None and self._is_item_hidden(d_scalar_iid):
                    return None, True
                if self.holdout.cutoff_date is not None:
                    d_date = parse_record_date(detail)
                    if d_date is not None and d_date > self.holdout.cutoff_date:
                        return None, True
                if self.holdout.max_temperature_c is not None:
                    d_temp = extract_max_temperature_c(detail)
                    if d_temp is not None and d_temp > self.holdout.max_temperature_c:
                        return None, True
                detail_has_ref_fields = any(
                    isinstance(detail.get(k), list) for k in ("item_ids", "runs", "evidence", "items")
                )
                if detail_has_ref_fields:
                    d_had, d_rem, d_stripped = self._check_hypothesis_refs(detail)
                    if d_had and d_rem == 0:
                        return None, True
                    if d_stripped:
                        stripped_any = True
                else:
                    stripped_any = True
            else:
                stripped_any = True

        if isinstance(out.get("item_ids"), list):
            orig = out["item_ids"]
            if orig:
                had_item_refs = True
            filtered_ids = [x for x in orig if not self._is_item_hidden(_as_int(x))]
            if len(filtered_ids) != len(orig):
                stripped_any = True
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
                if len(filtered_refs) != len(orig):
                    stripped_any = True
                out[ref_key] = filtered_refs
                remaining_refs += len(filtered_refs)

        if had_item_refs and remaining_refs == 0:
            return None, True

        if isinstance(out.get("children"), list):
            orig_children = out["children"]
            cleaned_children = []
            for ch in orig_children:
                if isinstance(ch, Mapping):
                    filtered_ch, child_stripped = self._filter_hypothesis_record_with_status(ch)
                    if child_stripped:
                        stripped_any = True
                    if filtered_ch is not None:
                        cleaned_children.append(filtered_ch)
                    else:
                        stripped_any = True
            out["children"] = cleaned_children

        if stripped_any:
            for agg_key in _HYPOTHESIS_AGGREGATE_KEYS:
                out.pop(agg_key, None)

        return out, stripped_any

    def _filter_hypothesis_record(self, hyp: Mapping[str, Any]) -> dict[str, Any] | None:
        filtered, _ = self._filter_hypothesis_record_with_status(hyp)
        return filtered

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
        verified_file_owner: int | None = None

        if name in _ITEM_SCOPED_TOOLS:
            if req_iid is not None and self._is_item_hidden(req_iid):
                self._record_audit(name, "masked", args)
                return _error_result(f"Item {req_iid} not found")

        if name in _FILE_SCOPED_TOOLS:
            file_id = _as_int(args.get("file_id"))
            if file_id is not None:
                if self._is_file_hidden(file_id):
                    self._record_audit(name, "masked", args)
                    return _error_result(f"File {file_id} not found")
                verified_file_owner = self._file_to_item.get(file_id)

        if name == "get_project_stats":
            if req_pid is None and self.holdout.is_active():
                self._record_audit(name, "masked", args)
                return _error_result("get_project_stats requires project_id under active holdout")
            if req_pid is not None and not self.holdout.is_project_allowed(req_pid):
                self._record_audit(name, "masked", args)
                return _error_result(f"Project {req_pid} not found")

        if name == "find_hypotheses_for_item":
            if "item_id" in args and args["item_id"] is not None:
                scalar_iid = _as_int(args.get("item_id"))
                if scalar_iid is not None and self._is_item_hidden(scalar_iid):
                    self._record_audit(name, "masked", args)
                    return _encode_tool_result({"hypotheses": []}, had_structured=False, is_json=True)
            raw_ids = args.get("item_ids")
            if isinstance(raw_ids, list):
                visible_ids = [x for x in raw_ids if not self._is_item_hidden(_as_int(x))]
                if not visible_ids:
                    self._record_audit(name, "masked", args)
                    return _encode_tool_result({"hypotheses": []}, had_structured=False, is_json=True)
                args["item_ids"] = visible_ids

        if name in {
            "list_folders",
            "list_items",
            "list_specimens",
            "query_values",
            "search",
            "search_semantic",
            "list_series",
            "list_hypotheses",
            "get_hypothesis_tree",
        }:
            if req_pid is not None and not self.holdout.is_project_allowed(req_pid):
                self._record_audit(name, "masked", args)
                key_map = {
                    "list_folders": "folders",
                    "list_items": "items",
                    "list_specimens": "specimens",
                    "query_values": "values",
                    "search": "results",
                    "search_semantic": "groups",
                    "list_series": "series",
                    "list_hypotheses": "hypotheses",
                    "get_hypothesis_tree": "nodes",
                }
                return _encode_tool_result({key_map[name]: [], "total": 0}, had_structured=False, is_json=True)
            if req_fid is not None and req_fid in self._hidden_folder_ids:
                self._record_audit(name, "masked", args)
                key_name = (
                    "specimens"
                    if name == "list_specimens"
                    else ("items" if name == "list_items" else ("groups" if name == "search_semantic" else "results"))
                )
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
            if not self.holdout.is_active() or name in _GLOBAL_SCHEMA_TOOLS:
                self._record_audit(name, "allowed", args)
                return raw_res
            if name in _FILE_SCOPED_TOOLS and verified_file_owner is not None and not self._is_item_hidden(verified_file_owner):
                if (
                    self.holdout.max_temperature_c is not None
                    and isinstance(payload, str)
                    and any(t > self.holdout.max_temperature_c for t in extract_temperatures_c_from_text(payload))
                ):
                    self._record_audit(name, "masked", args)
                    return _error_result(f"File {args.get('file_id')} not found")
                self._record_audit(name, "allowed", args)
                return raw_res
            if name in {"wiki_get_page", "get_protocols", "get_comments"} and req_iid is not None and not self._is_item_hidden(req_iid):
                if (
                    self.holdout.max_temperature_c is not None
                    and isinstance(payload, str)
                    and any(t > self.holdout.max_temperature_c for t in extract_temperatures_c_from_text(payload))
                ):
                    self._record_audit(name, "masked", args)
                    return _error_result(f"Item {req_iid} not found")
                self._record_audit(name, "allowed", args)
                return raw_res
            self._record_audit(name, "masked", args)
            return _error_result(
                f"Tool '{name}' returned non-JSON output that cannot be verified under active holdout"
            )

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
                    pid = _first_int(p, "id", "project_id")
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
                    fid = _first_int(f, "id", "folder_id")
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

        if name in {"list_items", "list_specimens"}:
            rows, key = _extract_list_envelope(payload, ("specimens", "items", "results"))
            if rows is not None:
                visible = [
                    self._sanitize_item_dict(it)
                    for it in rows
                    if isinstance(it, Mapping) and self._is_record_visible(it)
                ]
                return _rebuild_list_envelope(payload, key, visible), None

        if name in {"get_item", "get_specimen"}:
            if isinstance(payload, Mapping):
                self._index_item_record(payload)
                self._recompute_hidden()
                if not self._is_record_visible(payload):
                    iid = _item_id_of(payload)
                    return None, f"Item {iid} not found"
                return self._sanitize_item_dict(payload), None

        if name in {"list_experiments", "list_tests"}:
            rows, key = _extract_list_envelope(payload, ("experiments", "tests", "results", "items"))
            if rows is not None:
                visible = [
                    r for r in rows
                    if not isinstance(r, Mapping) or self._is_record_visible(r, allow_generic_id=False)
                ]
                return _rebuild_list_envelope(payload, key, visible), None

        if name in {"get_experiment", "get_test"}:
            if isinstance(payload, Mapping):
                if not self._is_record_visible(payload, allow_generic_id=False):
                    return None, "Record not found"
                return dict(payload), None

        if name == "get_item_links":
            rows, key = _extract_list_envelope(payload, ("links", "items", "results"))
            if rows is not None:
                visible = [
                    r for r in rows
                    if not isinstance(r, Mapping) or self._is_link_record_visible(r)
                ]
                return _rebuild_list_envelope(payload, key, visible), None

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
                if isinstance(payload.get("groups"), list):
                    kept_groups = []
                    for g in payload["groups"]:
                        if isinstance(g, Mapping):
                            fg = self._filter_search_group(g)
                            if fg is not None:
                                kept_groups.append(fg)
                    out = _rebuild_list_envelope(payload, "groups", kept_groups)
                    if isinstance(out, dict) and isinstance(out.get("total_passages"), int):
                        out["total_passages"] = sum(
                            len(g.get("passages", [])) for g in kept_groups if isinstance(g.get("passages"), list)
                        )
                    return out, None
                if any(k in payload for k in ("items", "folders", "files", "values", "hypotheses")) and "results" not in payload:
                    out = dict(payload)
                    if isinstance(out.get("items"), list):
                        out["items"] = [
                            self._sanitize_item_dict(x)
                            for x in out["items"]
                            if isinstance(x, Mapping) and self._is_search_hit_visible(x)
                        ]
                    if isinstance(out.get("folders"), list):
                        out["folders"] = [
                            f for f in out["folders"]
                            if isinstance(f, Mapping)
                            and _first_int(f, "id", "folder_id") not in self._hidden_folder_ids
                            and self.holdout.is_project_allowed(_project_id_of(f))
                        ]
                    for rk in ("files", "values"):
                        if isinstance(out.get(rk), list):
                            out[rk] = [
                                x for x in out[rk]
                                if isinstance(x, Mapping)
                                and (rk != "files" or not self._is_file_hidden(_first_int(x, "file_id", "id")))
                                and self._is_record_visible(x, allow_generic_id=False)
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
            rows, key = _extract_list_envelope(payload, ("groups", "results", "items", "hits"))
            if rows is not None:
                visible = []
                for r in rows:
                    if not isinstance(r, Mapping):
                        visible.append(r)
                        continue
                    hit_type = str(r.get("type") or r.get("entity_type") or r.get("kind") or "").strip().lower()
                    if hit_type == "hypothesis":
                        fh = self._filter_hypothesis_record(r)
                        if fh is not None:
                            visible.append(fh)
                    elif self._is_search_hit_visible(r):
                        visible.append(dict(r) if hit_type == "folder" else self._sanitize_item_dict(r))
                return _rebuild_list_envelope(payload, key, visible), None

        if name == "list_series":
            rows, key = _extract_list_envelope(payload, ("series", "items", "results"))
            if rows is not None:
                visible = []
                for s in rows:
                    if not isinstance(s, Mapping):
                        continue
                    sid = _first_int(s, "id", "series_id")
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
                    if sid not in self._series_meta and not self._series_meta_complete:
                        self._ensure_series_meta()
                    meta = self._series_meta.get(sid)
                    if meta:
                        for mk in ("project_id", "target_folder_id", "folder_id"):
                            cur_id = _as_int(merged.get(mk))
                            meta_id = _as_int(meta.get(mk))
                            if (cur_id is None or cur_id <= 0) and (meta_id is not None and meta_id > 0):
                                merged[mk] = meta[mk]
                        if merged.get("plan") is None and meta.get("plan") is not None:
                            merged["plan"] = meta["plan"]
                    elif (
                        self.holdout.allowed_projects is not None
                        and _project_id_of(merged) is None
                        and "list_series" in self._upstream_tool_names()
                    ):
                        return None, f"Series {sid} not found"
                filtered_s = self._filter_series_record(merged)
                if filtered_s is None:
                    return None, f"Series {sid} not found"
                return filtered_s, None

        if name == "find_hypotheses_for_item":
            if isinstance(payload, Mapping):
                if isinstance(payload.get("hypotheses"), list):
                    visible = [
                        fh
                        for h in payload["hypotheses"]
                        if isinstance(h, Mapping)
                        for fh in (self._filter_hypothesis_record(h),)
                        if fh is not None
                    ]
                    return _rebuild_list_envelope(payload, "hypotheses", visible), None
                for container_key in ("results", "items"):
                    if isinstance(payload.get(container_key), list):
                        kept_entries = []
                        for entry in payload[container_key]:
                            if not isinstance(entry, Mapping):
                                continue
                            if not self._is_record_visible(entry, allow_generic_id=False):
                                continue
                            cleaned_entry = dict(entry)
                            if isinstance(cleaned_entry.get("hypotheses"), list):
                                cleaned_entry["hypotheses"] = [
                                    fh
                                    for h in cleaned_entry["hypotheses"]
                                    if isinstance(h, Mapping)
                                    for fh in (self._filter_hypothesis_record(h),)
                                    if fh is not None
                                ]
                            kept_entries.append(cleaned_entry)
                        return _rebuild_list_envelope(payload, container_key, kept_entries), None
                if all(_as_int(k) is not None for k in payload) and payload:
                    cleaned_by_item: dict[str, Any] = {}
                    for k, v in payload.items():
                        ki = _as_int(k)
                        if ki is not None and self._is_item_hidden(ki):
                            continue
                        if isinstance(v, list):
                            cleaned_by_item[str(k)] = [
                                fh
                                for h in v
                                if isinstance(h, Mapping)
                                for fh in (self._filter_hypothesis_record(h),)
                                if fh is not None
                            ]
                    return cleaned_by_item, None

        if name == "get_hypothesis_tree":
            if isinstance(payload, Mapping):
                if isinstance(payload.get("root"), Mapping):
                    filtered_root, root_stripped = self._filter_hypothesis_record_with_status(payload["root"])
                    if filtered_root is None:
                        return None, "Hypothesis tree not found"
                    out = dict(payload)
                    out["root"] = filtered_root
                    if root_stripped:
                        for agg_key in _HYPOTHESIS_AGGREGATE_KEYS:
                            out.pop(agg_key, None)
                    return out, None
                rows, key = _extract_list_envelope(payload, ("nodes", "hypotheses", "tree", "roots", "results", "items"))
                if rows is not None:
                    visible = [
                        fh
                        for h in rows
                        if isinstance(h, Mapping)
                        for fh in (self._filter_hypothesis_record(h),)
                        if fh is not None
                    ]
                    return _rebuild_list_envelope(payload, key, visible), None
                if any(k in payload for k in ("id", "hypothesis_id", "runs", "children", "statement")):
                    filtered_single = self._filter_hypothesis_record(payload)
                    if filtered_single is None:
                        return None, "Hypothesis tree not found"
                    return filtered_single, None

        if name in {"list_hypotheses", "find_hypotheses_for_item", "get_hypothesis_tree"}:
            rows, key = _extract_list_envelope(payload, ("nodes", "hypotheses", "results", "items", "tree"))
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
                    fid = _first_int(f, "id", "file_id")
                    fiid = _as_int(f.get("item_id")) if "item_id" in f else req_iid
                    if fid is not None and fiid is not None:
                        self._file_to_item[fid] = fiid
                    if fiid is not None and self._is_item_hidden(fiid):
                        continue
                    if not self._is_record_visible(f, allow_generic_id=False):
                        continue
                    visible.append(dict(f))
                return _rebuild_list_envelope(payload, key, visible), None

        if name in _FILE_SCOPED_TOOLS:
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
            if pid is None:
                if self.holdout.is_active():
                    return None, "get_project_stats requires project_id under active holdout"
                return payload, None
            if not self.holdout.is_project_allowed(pid):
                return None, f"Project {pid} not found"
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
