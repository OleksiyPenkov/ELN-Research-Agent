from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eln_agent_v2.evaluation.arms import ZOTERO_READ_TOOLS
from eln_agent_v2.gateway.eln_gateway import _normalize_file_kv, _unwrap_list
from eln_agent_v2.mcp_client import CallLog, MCPError, StdioMCP

_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_COMPOUND_TOKEN_RE = re.compile(r"[0-9a-z]+(?:[-_/][0-9a-z]+)+")
_DECIMAL_TOKEN_RE = re.compile(r"\d+\.\d+")
_MD_ITEM_KEY_RE = re.compile(r"\*\*Item Key:\*\*\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
_MD_BLOCK_SPLIT_RE = re.compile(r"(?:^|\n)##\s+\d+\.\s+")
_MD_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s*|\]>]+)")
_MD_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MD_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_NON_TABULAR_BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".rar",
        ".7z",
        ".tar",
        ".gz",
        ".pptx",
        ".docx",
        ".opju",
        ".exe",
        ".dll",
    }
)
_UNSUPPORTED_FILE_ERR_TOKENS = (
    "unsupported",
    "not supported",
    "not tabular",
    "no plugin",
    "no reader",
    "cannot extract",
    "rejected the input file",
)


def _file_extension(f_rec: Mapping[str, Any]) -> str:
    raw_ext = str(f_rec.get("extension") or "").strip().lower()
    if raw_ext and raw_ext != ".":
        return raw_ext if raw_ext.startswith(".") else f".{raw_ext}"
    for key in ("file_name", "filename", "full_name", "title"):
        name = str(f_rec.get(key) or "").strip()
        if name:
            suffix = Path(name).suffix.lower()
            if suffix:
                return suffix
    return ""


def _is_unsupported_file_error(message: str) -> bool:
    low = (message or "").lower()
    return any(tok in low for tok in _UNSUPPORTED_FILE_ERR_TOKENS)


def safe_fts5_tokens(query: str, max_tokens: int = 64) -> list[str]:
    norm = unicodedata.normalize("NFKC", query or "")
    seen: set[str] = set()
    tokens: list[str] = []
    for raw_tok in _WORD_TOKEN_RE.findall(norm):
        cleaned = raw_tok.replace('"', "").strip()
        if not cleaned or not any(ch.isalnum() for ch in cleaned):
            continue
        low = cleaned.casefold()
        if low in seen:
            continue
        seen.add(low)
        tokens.append(cleaned)
        if len(tokens) >= max_tokens:
            break
    return tokens


def build_fts5_match_expr(query: str, max_tokens: int = 64) -> str:
    tokens = safe_fts5_tokens(query, max_tokens=max_tokens)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def tokenize_term_weights(text: str) -> dict[str, float]:
    norm = unicodedata.normalize("NFKC", text or "").lower()
    raw_weights: dict[str, float] = {}

    def _add(term: str, weight: float) -> None:
        if term:
            raw_weights[term] = raw_weights.get(term, 0.0) + weight

    for tok in _WORD_TOKEN_RE.findall(norm):
        if not any(ch.isalnum() for ch in tok):
            continue
        _add(tok, 2.0)
        if tok.isalpha() and len(tok) >= 5:
            for idx in range(len(tok) - 3):
                _add(f"g4:{tok[idx : idx + 4]}", 0.5)

    for comp in _COMPOUND_TOKEN_RE.findall(norm):
        joined = comp.replace("-", "").replace("_", "").replace("/", "")
        if len(joined) >= 3:
            _add(joined, 1.5)
            if len(joined) >= 5:
                for idx in range(len(joined) - 3):
                    _add(f"g4:{joined[idx : idx + 4]}", 0.4)

    for dec in _DECIMAL_TOKEN_RE.findall(norm):
        _add(dec, 1.5)

    return {term: 1.0 + math.log(w) for term, w in raw_weights.items() if w > 0.0}


def l2_normalize(vec: Mapping[str, float]) -> dict[str, float]:
    sq_sum = sum(v * v for v in vec.values())
    if sq_sum <= 0.0:
        return {}
    norm = math.sqrt(sq_sum)
    return {k: round(v / norm, 6) for k, v in vec.items() if v > 0.0}


def cosine_similarity(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return float(sum(w * vec_b[t] for t, w in vec_a.items() if t in vec_b))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _first_int(rec: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = _as_int(rec.get(key))
        if val is not None:
            return val
    return None


def _extract_tags_list(raw_tags: Any) -> list[str]:
    if not isinstance(raw_tags, list):
        return []
    out: list[str] = []
    for tag in raw_tags:
        if isinstance(tag, str) and tag.strip():
            out.append(tag.strip())
        elif isinstance(tag, Mapping):
            name = str(tag.get("name") or tag.get("tag") or "").strip()
            if name:
                out.append(name)
    return out


def _collect_text_fragments(value: Any, out: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        s = value.strip()
        if s:
            out.append(s)
        return
    if isinstance(value, (list, tuple)):
        for elem in value:
            _collect_text_fragments(elem, out)
        return
    if isinstance(value, Mapping):
        for key in ("text", "note", "notes", "content", "body", "snippet", "description", "title"):
            if key in value:
                _collect_text_fragments(value[key], out)


def _extract_notes_text(item: Mapping[str, Any]) -> str:
    fragments: list[str] = []
    for key in ("notes", "entries"):
        if key in item:
            _collect_text_fragments(item[key], fragments)
    return "\n".join(fragments)


def _format_properties(raw_props: Any) -> str:
    if isinstance(raw_props, str):
        return raw_props.strip()
    if isinstance(raw_props, Mapping):
        return "; ".join(f"{k}: {v}" for k, v in raw_props.items() if v is not None)
    return ""


def _chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    chunks: list[str] = []
    step = max(1, max_chars - overlap)
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def _extract_series_item_rows(table: Any) -> list[dict[str, Any]]:
    if isinstance(table, list):
        return [dict(r) for r in table if isinstance(r, Mapping)]
    if isinstance(table, Mapping):
        for key in ("rows", "points", "items", "entries"):
            val = table.get(key)
            if isinstance(val, list):
                return [dict(r) for r in val if isinstance(r, Mapping)]
    return []


def _extract_row_item_ids(row: Mapping[str, Any]) -> set[int]:
    ids: set[int] = set()
    iid = _as_int(row.get("item_id"))
    if iid is not None and iid > 0:
        ids.add(iid)
    if isinstance(row.get("item_ids"), list):
        for elem in row["item_ids"]:
            eid = _as_int(elem)
            if eid is not None and eid > 0:
                ids.add(eid)
    cells = row.get("cells")
    if isinstance(cells, Mapping):
        for cell in cells.values():
            _collect_nested_item_ids(cell, ids)
    elif isinstance(cells, list):
        for cell in cells:
            _collect_nested_item_ids(cell, ids)
    return ids


def _collect_nested_item_ids(value: Any, out: set[int]) -> None:
    if isinstance(value, Mapping):
        iid = _as_int(value.get("item_id"))
        if iid is not None and iid > 0:
            out.add(iid)
        for v in value.values():
            if isinstance(v, (Mapping, list)):
                _collect_nested_item_ids(v, out)
    elif isinstance(value, list):
        for elem in value:
            _collect_nested_item_ids(elem, out)


def _extract_hypothesis_item_ids(hyp: Mapping[str, Any]) -> list[int]:
    ids: set[int] = set()
    scalar = _as_int(hyp.get("item_id"))
    if scalar is not None and scalar > 0:
        ids.add(scalar)
    if isinstance(hyp.get("item_ids"), list):
        for elem in hyp["item_ids"]:
            eid = _as_int(elem)
            if eid is not None and eid > 0:
                ids.add(eid)
    for key in ("runs", "evidence", "items"):
        entries = hyp.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, Mapping):
                    eid = _first_int(entry, "item_id", "id") if key == "items" else _as_int(entry.get("item_id"))
                    if eid is not None and eid > 0:
                        ids.add(eid)
    return sorted(ids)


def _create_eln_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=DELETE;

        CREATE TABLE projects (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            item_count INTEGER NOT NULL DEFAULT 0,
            raw_json TEXT NOT NULL
        );

        CREATE TABLE folders (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            parent_folder_id INTEGER,
            title TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            item_count INTEGER NOT NULL DEFAULT 0,
            raw_json TEXT NOT NULL
        );
        CREATE INDEX idx_folders_project ON folders(project_id);

        CREATE TABLE items (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            folder_id INTEGER,
            parent_id INTEGER,
            item_type TEXT NOT NULL DEFAULT '',
            level TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            properties TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            created_date TEXT NOT NULL DEFAULT '',
            modified_date TEXT NOT NULL DEFAULT '',
            raw_json TEXT NOT NULL
        );
        CREATE INDEX idx_items_project ON items(project_id);
        CREATE INDEX idx_items_folder ON items(folder_id);

        CREATE TABLE values_tbl (
            id INTEGER PRIMARY KEY,
            item_id INTEGER NOT NULL,
            project_id INTEGER NOT NULL,
            value_type TEXT NOT NULL DEFAULT '',
            type_title TEXT NOT NULL DEFAULT '',
            rec_type TEXT NOT NULL DEFAULT '',
            value_text TEXT NOT NULL DEFAULT '',
            value_num REAL,
            units TEXT NOT NULL DEFAULT '',
            tolerance REAL,
            description TEXT NOT NULL DEFAULT '',
            raw_json TEXT NOT NULL
        );
        CREATE INDEX idx_values_item ON values_tbl(item_id);
        CREATE INDEX idx_values_project ON values_tbl(project_id);

        CREATE TABLE files (
            id INTEGER PRIMARY KEY,
            item_id INTEGER NOT NULL,
            project_id INTEGER NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            filename TEXT NOT NULL DEFAULT '',
            extension TEXT NOT NULL DEFAULT '',
            file_type TEXT NOT NULL DEFAULT '',
            hash TEXT NOT NULL DEFAULT '',
            kv_raw_json TEXT,
            kv_error TEXT,
            data_json TEXT,
            raw_json TEXT NOT NULL
        );
        CREATE INDEX idx_files_item ON files(item_id);

        CREATE TABLE file_kv (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_id INTEGER NOT NULL,
            item_id INTEGER NOT NULL,
            project_id INTEGER NOT NULL,
            key TEXT NOT NULL DEFAULT '',
            value_text TEXT NOT NULL DEFAULT '',
            value_num REAL,
            units TEXT NOT NULL DEFAULT '',
            raw_json TEXT NOT NULL
        );
        CREATE INDEX idx_file_kv_file ON file_kv(file_id);
        CREATE INDEX idx_file_kv_item ON file_kv(item_id);

        CREATE TABLE series (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            target_folder_id INTEGER,
            title TEXT NOT NULL DEFAULT '',
            purpose TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT '',
            meta_json TEXT NOT NULL,
            table_json TEXT
        );
        CREATE INDEX idx_series_project ON series(project_id);

        CREATE TABLE hypotheses (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            parent_id INTEGER,
            title TEXT NOT NULL DEFAULT '',
            statement TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT '',
            outcome TEXT NOT NULL DEFAULT '',
            item_ids_json TEXT NOT NULL DEFAULT '[]',
            raw_json TEXT NOT NULL
        );
        CREATE INDEX idx_hypotheses_project ON hypotheses(project_id);

        CREATE VIRTUAL TABLE items_fts USING fts5(
            item_id UNINDEXED,
            project_id UNINDEXED,
            folder_id UNINDEXED,
            title,
            tags_text,
            body,
            tokenize='unicode61'
        );

        CREATE TABLE passages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id INTEGER NOT NULL,
            project_id INTEGER NOT NULL,
            folder_id INTEGER,
            file_id INTEGER NOT NULL DEFAULT 0,
            field TEXT NOT NULL,
            text TEXT NOT NULL,
            vec_json TEXT NOT NULL
        );
        CREATE INDEX idx_passages_item ON passages(item_id);
        CREATE INDEX idx_passages_project ON passages(project_id);

        CREATE TABLE tfidf_vocab (
            term TEXT PRIMARY KEY,
            idf REAL NOT NULL
        );

        CREATE TABLE value_types (
            id INTEGER PRIMARY KEY,
            symbol TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            units TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            rec_type TEXT NOT NULL DEFAULT '',
            raw_json TEXT NOT NULL
        );
        """
    )


def _merge_value_row(existing: dict[str, Any] | None, incoming: Mapping[str, Any], item_id: int, project_id: int) -> dict[str, Any]:
    merged = dict(existing) if existing is not None else {}
    for k, v in incoming.items():
        if v is not None or k not in merged:
            merged[k] = v
    merged.setdefault("item_id", item_id)
    merged.setdefault("project_id", project_id)
    vid = _first_int(merged, "id", "value_id")
    if vid is not None:
        merged.setdefault("id", vid)
        merged.setdefault("value_id", vid)
    vtype = str(merged.get("value_type") or merged.get("type_title") or merged.get("type_name") or merged.get("key") or merged.get("name") or "").strip()
    ttitle = str(merged.get("type_title") or merged.get("value_type") or merged.get("type_name") or "").strip()
    if vtype and not merged.get("value_type"):
        merged["value_type"] = vtype
    if ttitle and not merged.get("type_title"):
        merged["type_title"] = ttitle
    return merged


def _safe_call(mcp: StdioMCP, available: set[str], tool: str, **kwargs: Any) -> Any | None:
    if available and tool not in available:
        return None
    try:
        return mcp.call(tool, **kwargs)
    except MCPError:
        return None


def export_eln_snapshot(
    upstream_cmd: list[str],
    project_ids: list[int],
    out_dir: Path,
    *,
    max_file_extracts: int | None = None,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    db_path = out_path / "snapshot.sqlite"
    for candidate in (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
        Path(f"{db_path}-journal"),
    ):
        if candidate.exists():
            candidate.unlink()

    target_pids = list(dict.fromkeys(int(pid) for pid in project_ids))
    target_pid_set = set(target_pids)

    projects_by_id: dict[int, dict[str, Any]] = {}
    folders_by_id: dict[int, dict[str, Any]] = {}
    items_by_id: dict[int, dict[str, Any]] = {}
    values_by_item: dict[int, list[dict[str, Any]]] = {}
    files_by_id: dict[int, dict[str, Any]] = {}
    file_kv_rows: list[dict[str, Any]] = []
    series_by_id: dict[int, dict[str, Any]] = {}
    series_tables: dict[int, Any] = {}
    hypotheses_by_id: dict[int, dict[str, Any]] = {}

    with StdioMCP("eln-export", list(upstream_cmd), CallLog(), allowed_writes=set(), timeout=120.0) as mcp:
        try:
            available_tools = {t["name"] for t in mcp.list_tools() if "name" in t}
        except MCPError:
            available_tools = set()

        proj_res = _safe_call(mcp, available_tools, "list_projects")
        for proj in _unwrap_list(proj_res, ("projects", "items", "results")):
            pid = _first_int(proj, "id", "project_id")
            if pid is not None and pid in target_pid_set:
                row = dict(proj)
                row["id"] = pid
                projects_by_id[pid] = row

        vt_res = _safe_call(mcp, available_tools, "list_value_types")
        raw_value_types = _unwrap_list(vt_res, ("value_types", "items", "results"))

        extract_count = 0
        for pid in target_pids:
            if pid not in projects_by_id:
                projects_by_id[pid] = {"id": pid, "title": f"Project {pid}", "description": ""}

            f_res = _safe_call(mcp, available_tools, "list_folders", project_id=pid)
            for folder in _unwrap_list(f_res, ("folders", "items", "results")):
                fid = _first_int(folder, "id", "folder_id")
                if fid is None:
                    continue
                row = dict(folder)
                row["id"] = fid
                row.setdefault("project_id", pid)
                folders_by_id[fid] = row

            raw_items = _safe_call(mcp, available_tools, "list_items", project_id=pid, include_tags=True)
            if raw_items is None:
                raw_items = _safe_call(mcp, available_tools, "list_items", project_id=pid)
            summary_items = _unwrap_list(raw_items, ("items", "results"))

            val_buckets: dict[int, dict[tuple[Any, ...], dict[str, Any]]] = {}

            def _record_val(iid: int, v_row: Mapping[str, Any]) -> None:
                vid = _first_int(v_row, "id", "value_id")
                dedup_key = (
                    ("id", vid)
                    if vid is not None
                    else (
                        "sig",
                        str(v_row.get("value_type") or v_row.get("type_title") or v_row.get("key") or ""),
                        str(v_row.get("rec_type") or ""),
                        str(v_row.get("value")),
                        str(v_row.get("units") or v_row.get("unit") or ""),
                    )
                )
                bucket = val_buckets.setdefault(iid, {})
                bucket[dedup_key] = _merge_value_row(bucket.get(dedup_key), v_row, iid, pid)

            project_item_ids: list[int] = []
            for summary in summary_items:
                iid = _first_int(summary, "id", "item_id")
                if iid is None:
                    continue
                merged = dict(summary)
                merged["id"] = iid
                merged.setdefault("project_id", pid)
                detail = _safe_call(mcp, available_tools, "get_item", item_id=iid)
                if isinstance(detail, Mapping):
                    summary_tags = merged.get("tags")
                    merged.update(detail)
                    merged["id"] = iid
                    merged.setdefault("project_id", pid)
                    if not merged.get("tags") and summary_tags:
                        merged["tags"] = summary_tags
                items_by_id[iid] = merged
                project_item_ids.append(iid)
                values_by_item.setdefault(iid, [])
                if isinstance(merged.get("values"), list):
                    for v in merged["values"]:
                        if isinstance(v, Mapping):
                            _record_val(iid, v)

            qv_res = _safe_call(mcp, available_tools, "query_values", project_id=pid)
            for v in _unwrap_list(qv_res, ("values", "results", "items")):
                viid = _as_int(v.get("item_id"))
                if viid is not None and viid in items_by_id:
                    _record_val(viid, v)

            if not available_tools or "get_values" in available_tools:
                for iid in project_item_ids:
                    gv_res = _safe_call(mcp, available_tools, "get_values", item_id=iid)
                    if isinstance(gv_res, Mapping):
                        for key in ("values", "conditions", "results", "items"):
                            rows = gv_res.get(key)
                            if isinstance(rows, list):
                                for v in rows:
                                    if isinstance(v, Mapping):
                                        _record_val(iid, v)
                    elif isinstance(gv_res, list):
                        for v in gv_res:
                            if isinstance(v, Mapping):
                                _record_val(iid, v)

            for iid in project_item_ids:
                values_by_item[iid] = list(val_buckets.get(iid, {}).values())

            for iid in project_item_ids:
                item_files_res = _safe_call(mcp, available_tools, "list_files", item_id=iid)
                file_rows = _unwrap_list(item_files_res, ("files", "items", "results"))
                if not file_rows and isinstance(items_by_id[iid].get("files"), list):
                    file_rows = [dict(f) for f in items_by_id[iid]["files"] if isinstance(f, Mapping)]
                for fmeta in file_rows:
                    fid = _first_int(fmeta, "id", "file_id")
                    if fid is None:
                        continue
                    f_rec = dict(fmeta)
                    f_rec["id"] = fid
                    f_rec.setdefault("item_id", iid)
                    f_rec.setdefault("project_id", pid)
                    f_entry: dict[str, Any] = {
                        "id": fid,
                        "item_id": iid,
                        "project_id": pid,
                        "title": str(f_rec.get("title") or f_rec.get("filename") or ""),
                        "filename": str(f_rec.get("file_name") or f_rec.get("filename") or f_rec.get("full_name") or f_rec.get("title") or ""),
                        "extension": str(f_rec.get("extension") or ""),
                        "file_type": str(f_rec.get("file_type") or ""),
                        "hash": str(f_rec.get("hash") or ""),
                        "kv_raw_json": None,
                        "kv_error": None,
                        "data_json": None,
                        "raw": f_rec,
                    }
                    ext = _file_extension(f_rec)
                    if ext in _NON_TABULAR_BINARY_EXTENSIONS:
                        f_entry["kv_error"] = f"Skipped non-tabular attachment ({ext})"
                    elif max_file_extracts is None or extract_count < max_file_extracts:
                        can_kv = not available_tools or "extract_file_key_values" in available_tools
                        can_data = not available_tools or "extract_file_data" in available_tools
                        if can_kv or can_data:
                            extract_count += 1
                        skip_file_data = False
                        if can_kv:
                            try:
                                raw_kv = mcp.call("extract_file_key_values", file_id=fid)
                                if (
                                    isinstance(raw_kv, Mapping)
                                    and isinstance(raw_kv.get("error"), str)
                                    and not any(
                                        k in raw_kv
                                        for k in ("key_values", "values", "entries", "rows", "items", "data", "kv")
                                    )
                                ):
                                    err_msg = raw_kv["error"]
                                    f_entry["kv_error"] = err_msg
                                    if _is_unsupported_file_error(err_msg):
                                        skip_file_data = True
                                else:
                                    if isinstance(raw_kv, Mapping):
                                        kv_payload = dict(raw_kv)
                                        kv_payload.setdefault("file_id", fid)
                                        kv_payload.setdefault("item_id", iid)
                                        kv_payload.setdefault("project_id", pid)
                                    else:
                                        kv_payload = {"file_id": fid, "item_id": iid, "project_id": pid, "key_values": raw_kv}
                                    f_entry["kv_raw_json"] = json.dumps(kv_payload, ensure_ascii=False)
                                    for norm_row in _normalize_file_kv(raw_kv, f_rec):
                                        norm_row["file_id"] = fid
                                        norm_row["item_id"] = iid
                                        norm_row["project_id"] = pid
                                        file_kv_rows.append(norm_row)
                            except MCPError as exc:
                                f_entry["kv_error"] = exc.message
                                if _is_unsupported_file_error(exc.message):
                                    skip_file_data = True
                        if not skip_file_data and can_data:
                            try:
                                raw_data = mcp.call("extract_file_data", file_id=fid)
                                if (
                                    isinstance(raw_data, Mapping)
                                    and isinstance(raw_data.get("error"), str)
                                    and "data" not in raw_data
                                ):
                                    pass
                                elif isinstance(raw_data, Mapping):
                                    data_payload = dict(raw_data)
                                    data_payload.setdefault("file_id", fid)
                                    data_payload.setdefault("item_id", iid)
                                    data_payload.setdefault("project_id", pid)
                                    f_entry["data_json"] = json.dumps(data_payload, ensure_ascii=False)
                                else:
                                    f_entry["data_json"] = json.dumps(raw_data, ensure_ascii=False)
                            except MCPError:
                                pass
                    files_by_id[fid] = f_entry

            s_res = _safe_call(mcp, available_tools, "list_series", project_id=pid)
            for s in _unwrap_list(s_res, ("series", "items", "results")):
                sid = _first_int(s, "id", "series_id")
                if sid is None:
                    continue
                s_meta = dict(s)
                s_meta["id"] = sid
                s_meta.setdefault("project_id", pid)
                t_res = _safe_call(mcp, available_tools, "get_series_table", series_id=sid)
                if isinstance(t_res, Mapping):
                    t_dict = dict(t_res)
                    t_dict.setdefault("series_id", sid)
                    t_dict.setdefault("project_id", pid)
                    if s_meta.get("target_folder_id") is not None and t_dict.get("target_folder_id") is None:
                        t_dict["target_folder_id"] = s_meta["target_folder_id"]
                    if t_dict.get("target_folder_id") is not None and s_meta.get("target_folder_id") is None:
                        s_meta["target_folder_id"] = t_dict["target_folder_id"]
                    series_tables[sid] = t_dict
                series_by_id[sid] = s_meta

            h_res = _safe_call(mcp, available_tools, "list_hypotheses", project_id=pid)
            for h in _unwrap_list(h_res, ("hypotheses", "items", "results")):
                hid = _first_int(h, "id", "hypothesis_id")
                if hid is None:
                    continue
                h_merged = dict(h)
                h_merged["id"] = hid
                h_merged.setdefault("project_id", pid)
                h_detail = _safe_call(mcp, available_tools, "get_hypothesis", hypothesis_id=hid)
                if isinstance(h_detail, Mapping):
                    h_merged.update(h_detail)
                    h_merged["id"] = hid
                    h_merged.setdefault("project_id", pid)
                hypotheses_by_id[hid] = h_merged

    next_synthetic_vid = max(
        [
            vid
            for vlist in values_by_item.values()
            for v in vlist
            for vid in (_first_int(v, "id", "value_id"),)
            if vid is not None
        ]
        or [0]
    ) + 1

    series_by_item: dict[int, list[str]] = {}
    for sid, s_meta in series_by_id.items():
        s_title = str(s_meta.get("title") or s_meta.get("name") or f"Series {sid}").strip()
        s_purpose = str(s_meta.get("purpose") or s_meta.get("description") or "").strip()
        summary_head = f"{s_title}: {s_purpose}" if s_purpose else s_title
        linked_ids: set[int] = set()
        if isinstance(s_meta.get("item_ids"), list):
            for elem in s_meta["item_ids"]:
                eid = _as_int(elem)
                if eid is not None and eid > 0:
                    linked_ids.add(eid)
        t_obj = series_tables.get(sid)
        for row in _extract_series_item_rows(t_obj):
            row_iids = _extract_row_item_ids(row)
            linked_ids.update(row_iids)
            for riid in row_iids:
                row_snippet = ", ".join(
                    f"{k}={v}"
                    for k, v in row.items()
                    if k not in ("cells", "cell_marks") and v not in (None, "", [])
                )
                entry_line = f"{summary_head} ({row_snippet})" if row_snippet else summary_head
                series_by_item.setdefault(riid, []).append(entry_line)
        for liid in linked_ids:
            if liid not in series_by_item or not any(s_title in x for x in series_by_item[liid]):
                series_by_item.setdefault(liid, []).append(summary_head)

    file_kv_by_item_and_file: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for kv in file_kv_rows:
        file_kv_by_item_and_file.setdefault((int(kv["item_id"]), int(kv["file_id"])), []).append(kv)

    files_by_item: dict[int, list[dict[str, Any]]] = {}
    for f_entry in files_by_id.values():
        files_by_item.setdefault(int(f_entry["item_id"]), []).append(f_entry)

    raw_passages: list[dict[str, Any]] = []
    fts_rows: list[tuple[int, int, int, str, str, str]] = []
    total_values_count = 0

    conn = sqlite3.connect(db_path)
    try:
        _create_eln_schema(conn)

        for pid in sorted(projects_by_id):
            proj = projects_by_id[pid]
            conn.execute(
                "INSERT INTO projects (id, title, description, item_count, raw_json) VALUES (?, ?, ?, ?, ?)",
                (
                    pid,
                    str(proj.get("title") or proj.get("name") or ""),
                    str(proj.get("description") or ""),
                    _as_int(proj.get("item_count")) or sum(1 for it in items_by_id.values() if _as_int(it.get("project_id")) == pid),
                    json.dumps(proj, ensure_ascii=False),
                ),
            )

        for fid in sorted(folders_by_id):
            folder = folders_by_id[fid]
            conn.execute(
                "INSERT INTO folders (id, project_id, parent_folder_id, title, description, item_count, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    fid,
                    int(folder.get("project_id") or 0),
                    _first_int(folder, "parent_folder_id", "parent_id"),
                    str(folder.get("title") or folder.get("name") or ""),
                    str(folder.get("description") or ""),
                    _as_int(folder.get("item_count")) or 0,
                    json.dumps(folder, ensure_ascii=False),
                ),
            )

        for iid in sorted(items_by_id):
            item = items_by_id[iid]
            pid = int(item.get("project_id") or 0)
            fid = _first_int(item, "folder_id")
            parent_id = _first_int(item, "parent_id", "parent_item_id")
            item_type = str(item.get("item_type") or item.get("type") or "")
            level = str(item.get("level") or "")
            title = str(item.get("title") or item.get("name") or "")
            description = str(item.get("description") or "")
            props = _format_properties(item.get("properties"))
            notes = _extract_notes_text(item)
            tags = _extract_tags_list(item.get("tags"))
            created_date = str(
                item.get("created_date")
                or item.get("created_at")
                or item.get("date")
                or item.get("recorded_at")
                or ""
            )
            modified_date = str(item.get("modified_date") or item.get("updated_at") or "")

            conn.execute(
                """
                INSERT INTO items (
                    id, project_id, folder_id, parent_id, item_type, level,
                    title, description, properties, notes, tags_json,
                    created_date, modified_date, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iid,
                    pid,
                    fid,
                    parent_id,
                    item_type,
                    level,
                    title,
                    description,
                    props,
                    notes,
                    json.dumps(tags, ensure_ascii=False),
                    created_date,
                    modified_date,
                    json.dumps(item, ensure_ascii=False),
                ),
            )

            item_val_lines: list[str] = []
            for v in values_by_item.get(iid, []):
                vid = _first_int(v, "id", "value_id")
                if vid is None:
                    vid = next_synthetic_vid
                    next_synthetic_vid += 1
                    v = {**v, "id": vid, "value_id": vid}
                vtype = str(v.get("value_type") or v.get("type_title") or v.get("type_name") or v.get("key") or v.get("name") or "")
                ttitle = str(v.get("type_title") or v.get("value_type") or v.get("type_name") or "")
                rec_type = str(v.get("rec_type") or "")
                raw_val = v.get("value")
                val_text = "" if raw_val is None else str(raw_val)
                val_num = _as_float(raw_val)
                units = str(v.get("units") or v.get("unit") or "")
                tol = _as_float(v.get("tolerance"))
                vdesc = str(v.get("description") or "")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO values_tbl (
                        id, item_id, project_id, value_type, type_title, rec_type,
                        value_text, value_num, units, tolerance, description, raw_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        vid,
                        iid,
                        pid,
                        vtype,
                        ttitle,
                        rec_type,
                        val_text,
                        val_num,
                        units,
                        tol,
                        vdesc,
                        json.dumps(v, ensure_ascii=False),
                    ),
                )
                total_values_count += 1
                line_parts = [p for p in (vtype, f"({rec_type})" if rec_type else "", val_text, units, vdesc) if p]
                if line_parts:
                    item_val_lines.append(" ".join(line_parts))

            body_parts: list[str] = []
            if title:
                raw_passages.append(
                    {
                        "item_id": iid,
                        "project_id": pid,
                        "folder_id": fid,
                        "file_id": 0,
                        "field": "title",
                        "text": f"{title} ({item_type})" if item_type else title,
                    }
                )
            if tags:
                tags_joined = ", ".join(tags)
                raw_passages.append(
                    {
                        "item_id": iid,
                        "project_id": pid,
                        "folder_id": fid,
                        "file_id": 0,
                        "field": "tags",
                        "text": tags_joined,
                    }
                )
            else:
                tags_joined = ""

            if props:
                body_parts.append(props)
                for chunk in _chunk_text(props):
                    raw_passages.append(
                        {
                            "item_id": iid,
                            "project_id": pid,
                            "folder_id": fid,
                            "file_id": 0,
                            "field": "properties",
                            "text": chunk,
                        }
                    )

            if description:
                body_parts.append(description)
                for chunk in _chunk_text(description):
                    raw_passages.append(
                        {
                            "item_id": iid,
                            "project_id": pid,
                            "folder_id": fid,
                            "file_id": 0,
                            "field": "description",
                            "text": chunk,
                        }
                    )

            if notes:
                body_parts.append(notes)
                for chunk in _chunk_text(notes):
                    raw_passages.append(
                        {
                            "item_id": iid,
                            "project_id": pid,
                            "folder_id": fid,
                            "file_id": 0,
                            "field": "notes",
                            "text": chunk,
                        }
                    )

            if item_val_lines:
                vals_joined = "; ".join(item_val_lines)
                body_parts.append(vals_joined)
                for idx in range(0, len(item_val_lines), 8):
                    chunk = "; ".join(item_val_lines[idx : idx + 8])
                    raw_passages.append(
                        {
                            "item_id": iid,
                            "project_id": pid,
                            "folder_id": fid,
                            "file_id": 0,
                            "field": "values",
                            "text": chunk,
                        }
                    )

            for f_entry in sorted(files_by_item.get(iid, []), key=lambda x: x["id"]):
                file_id = int(f_entry["id"])
                kv_list = file_kv_by_item_and_file.get((iid, file_id), [])
                if kv_list:
                    kv_strs = [
                        f"{r.get('key', '')}={r.get('value', '')} {r.get('units') or r.get('unit') or ''}".strip()
                        for r in kv_list
                    ]
                    kv_block = f"{f_entry['title'] or f_entry['filename']}: " + ", ".join(kv_strs)
                    body_parts.append(kv_block)
                    for chunk in _chunk_text(kv_block):
                        raw_passages.append(
                            {
                                "item_id": iid,
                                "project_id": pid,
                                "folder_id": fid,
                                "file_id": file_id,
                                "field": "file_kv",
                                "text": chunk,
                            }
                        )
                elif f_entry["data_json"]:
                    try:
                        parsed_data = json.loads(f_entry["data_json"])
                    except json.JSONDecodeError:
                        parsed_data = f_entry["data_json"]
                    d_frags: list[str] = []
                    _collect_text_fragments(parsed_data, d_frags)
                    if d_frags:
                        d_text = " ".join(d_frags)[:1200]
                        body_parts.append(d_text)
                        for chunk in _chunk_text(d_text):
                            raw_passages.append(
                                {
                                    "item_id": iid,
                                    "project_id": pid,
                                    "folder_id": fid,
                                    "file_id": file_id,
                                    "field": "file_data",
                                    "text": chunk,
                                }
                            )

            for s_line in series_by_item.get(iid, []):
                body_parts.append(s_line)
                for chunk in _chunk_text(s_line):
                    raw_passages.append(
                        {
                            "item_id": iid,
                            "project_id": pid,
                            "folder_id": fid,
                            "file_id": 0,
                            "field": "series",
                            "text": chunk,
                        }
                    )

            fts_rows.append(
                (
                    iid,
                    pid,
                    fid if fid is not None else 0,
                    unicodedata.normalize("NFKC", title),
                    unicodedata.normalize("NFKC", tags_joined),
                    unicodedata.normalize("NFKC", "\n".join(body_parts)),
                )
            )

        for file_id in sorted(files_by_id):
            fe = files_by_id[file_id]
            conn.execute(
                """
                INSERT INTO files (
                    id, item_id, project_id, title, filename, extension,
                    file_type, hash, kv_raw_json, kv_error, data_json, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fe["id"],
                    fe["item_id"],
                    fe["project_id"],
                    fe["title"],
                    fe["filename"],
                    fe["extension"],
                    fe["file_type"],
                    fe["hash"],
                    fe["kv_raw_json"],
                    fe["kv_error"],
                    fe["data_json"],
                    json.dumps(fe["raw"], ensure_ascii=False),
                ),
            )

        for kv in file_kv_rows:
            raw_v = kv.get("value")
            conn.execute(
                """
                INSERT INTO file_kv (
                    file_id, item_id, project_id, key, value_text, value_num, units, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(kv["file_id"]),
                    int(kv["item_id"]),
                    int(kv["project_id"]),
                    str(kv.get("key") or kv.get("name") or ""),
                    "" if raw_v is None else str(raw_v),
                    _as_float(raw_v),
                    str(kv.get("units") or kv.get("unit") or ""),
                    json.dumps(kv, ensure_ascii=False),
                ),
            )

        for sid in sorted(series_by_id):
            s_meta = series_by_id[sid]
            t_obj = series_tables.get(sid)
            conn.execute(
                """
                INSERT INTO series (
                    id, project_id, target_folder_id, title, purpose, status, meta_json, table_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    int(s_meta.get("project_id") or 0),
                    _first_int(s_meta, "target_folder_id", "folder_id"),
                    str(s_meta.get("title") or s_meta.get("name") or ""),
                    str(s_meta.get("purpose") or s_meta.get("description") or ""),
                    str(s_meta.get("status") or ""),
                    json.dumps(s_meta, ensure_ascii=False),
                    json.dumps(t_obj, ensure_ascii=False) if t_obj is not None else None,
                ),
            )

        for hid in sorted(hypotheses_by_id):
            h = hypotheses_by_id[hid]
            linked_item_ids = _extract_hypothesis_item_ids(h)
            conn.execute(
                """
                INSERT INTO hypotheses (
                    id, project_id, parent_id, title, statement, status, outcome, item_ids_json, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hid,
                    int(h.get("project_id") or 0),
                    _first_int(h, "parent_id", "parent_hypothesis_id"),
                    str(h.get("title") or ""),
                    str(h.get("statement") or ""),
                    str(h.get("status") or ""),
                    str(h.get("outcome") or ""),
                    json.dumps(linked_item_ids),
                    json.dumps(h, ensure_ascii=False),
                ),
            )

        conn.executemany(
            "INSERT INTO items_fts (item_id, project_id, folder_id, title, tags_text, body) VALUES (?, ?, ?, ?, ?, ?)",
            fts_rows,
        )

        passage_tf_list = [tokenize_term_weights(p["text"]) for p in raw_passages]
        df_counts: Counter[str] = Counter()
        for tf_map in passage_tf_list:
            df_counts.update(tf_map.keys())
        n_passages = len(raw_passages)
        idf_map = {
            term: math.log((n_passages + 1.0) / (df + 1.0)) + 1.0
            for term, df in df_counts.items()
        }

        conn.executemany(
            "INSERT INTO tfidf_vocab (term, idf) VALUES (?, ?)",
            [(term, idf) for term, idf in sorted(idf_map.items())],
        )

        passage_inserts = []
        for p, tf_map in zip(raw_passages, passage_tf_list, strict=True):
            weighted = {term: tf_val * idf_map[term] for term, tf_val in tf_map.items()}
            norm_vec = l2_normalize(weighted)
            passage_inserts.append(
                (
                    p["item_id"],
                    p["project_id"],
                    p["folder_id"],
                    p["file_id"],
                    p["field"],
                    p["text"],
                    json.dumps(norm_vec, separators=(",", ":"), ensure_ascii=False),
                )
            )
        conn.executemany(
            "INSERT INTO passages (item_id, project_id, folder_id, file_id, field, text, vec_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            passage_inserts,
        )

        value_type_rows: list[dict[str, Any]] = []
        used_vt_ids: set[int] = set()
        next_vt_id = 1
        if raw_value_types:
            for vt in raw_value_types:
                vtid = _first_int(vt, "id", "value_type_id")
                while vtid is None or vtid in used_vt_ids:
                    vtid = next_vt_id
                    next_vt_id += 1
                used_vt_ids.add(vtid)
                next_vt_id = max(next_vt_id, vtid + 1)
                title = str(vt.get("title") or vt.get("value_type") or vt.get("name") or vt.get("symbol") or "").strip()
                symbol = str(vt.get("symbol") or "").strip()
                units = str(vt.get("units") or vt.get("unit") or "").strip()
                category = "" if vt.get("category") is None else str(vt.get("category"))
                description = str(vt.get("description") or "").strip()
                rec_type = str(vt.get("rec_type") or "").strip()
                raw_obj = dict(vt)
                raw_obj["id"] = vtid
                raw_obj.setdefault("title", title)
                raw_obj.setdefault("symbol", symbol)
                raw_obj.setdefault("units", units)
                value_type_rows.append(
                    {
                        "id": vtid,
                        "symbol": symbol,
                        "title": title,
                        "units": units,
                        "category": category,
                        "description": description,
                        "rec_type": rec_type,
                        "raw": raw_obj,
                    }
                )
        else:
            seen_vt_tuples: dict[tuple[str, str, str], dict[str, Any]] = {}
            for iid in sorted(values_by_item):
                for v in values_by_item[iid]:
                    vtype = str(
                        v.get("type_title")
                        or v.get("value_type")
                        or v.get("type_name")
                        or v.get("key")
                        or v.get("name")
                        or ""
                    ).strip()
                    if not vtype:
                        continue
                    units = str(v.get("units") or v.get("unit") or "").strip()
                    rec_type = str(v.get("rec_type") or "").strip()
                    sig = (vtype, units, rec_type)
                    if sig not in seen_vt_tuples:
                        seen_vt_tuples[sig] = v
            for (vtype, units, rec_type), sample_v in sorted(
                seen_vt_tuples.items(),
                key=lambda item: (item[0][0].lower(), item[0][1].lower(), item[0][2].lower()),
            ):
                cand_id = _first_int(sample_v, "type_id", "value_type_id")
                if cand_id is not None and cand_id > 0 and cand_id not in used_vt_ids:
                    vtid = cand_id
                else:
                    while next_vt_id in used_vt_ids:
                        next_vt_id += 1
                    vtid = next_vt_id
                used_vt_ids.add(vtid)
                next_vt_id = max(next_vt_id, vtid + 1)
                symbol = str(sample_v.get("type_symbol") or sample_v.get("symbol") or "").strip()
                raw_obj = {
                    "id": vtid,
                    "symbol": symbol,
                    "title": vtype,
                    "units": units,
                    "category": "",
                    "description": "",
                    "rec_type": rec_type,
                    "range_min": None,
                    "range_max": None,
                }
                value_type_rows.append(
                    {
                        "id": vtid,
                        "symbol": symbol,
                        "title": vtype,
                        "units": units,
                        "category": "",
                        "description": "",
                        "rec_type": rec_type,
                        "raw": raw_obj,
                    }
                )

        conn.executemany(
            "INSERT INTO value_types (id, symbol, title, units, category, description, rec_type, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    vt["id"],
                    vt["symbol"],
                    vt["title"],
                    vt["units"],
                    vt["category"],
                    vt["description"],
                    vt["rec_type"],
                    json.dumps(vt["raw"], ensure_ascii=False),
                )
                for vt in value_type_rows
            ],
        )

        conn.commit()
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("VACUUM;")
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.commit()
    finally:
        conn.close()

    for sidecar in (Path(f"{db_path}-wal"), Path(f"{db_path}-shm"), Path(f"{db_path}-journal")):
        if sidecar.exists():
            sidecar.unlink()

    manifest = {
        "snapshot_sha256": _sha256_file(db_path),
        "project_ids": target_pids,
        "counts": {
            "projects": len(projects_by_id),
            "folders": len(folders_by_id),
            "items": len(items_by_id),
            "values": total_values_count,
            "files": len(files_by_id),
            "file_kv": len(file_kv_rows),
            "series": len(series_by_id),
            "hypotheses": len(hypotheses_by_id),
            "value_types": len(value_type_rows),
        },
        "exported_at": datetime.now(UTC).isoformat(),
    }
    (out_path / "snapshot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return db_path


def _pick_zotero_tool(available: set[str], candidates: tuple[str, ...]) -> str:
    for cand in candidates:
        if cand in available:
            return cand
    return candidates[0]


def _extract_zotero_search_hits(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [dict(x) for x in raw if isinstance(x, Mapping)]
    if isinstance(raw, Mapping):
        for list_key in ("items", "results", "hits"):
            val = raw.get(list_key)
            if isinstance(val, list):
                return [dict(x) for x in val if isinstance(x, Mapping)]
        if raw.get("key") or raw.get("item_key"):
            return [dict(raw)]
        text_val = raw.get("result")
        if isinstance(text_val, str):
            raw = text_val
        else:
            return []
    if isinstance(raw, str):
        hits: list[dict[str, Any]] = []
        blocks = _MD_BLOCK_SPLIT_RE.split(raw)
        for block in blocks[1:]:
            lines = block.splitlines()
            title = lines[0].strip() if lines else ""
            m_key = _MD_ITEM_KEY_RE.search(block)
            if m_key:
                hits.append({"key": m_key.group(1), "title": title})
        if not hits:
            for m_key in _MD_ITEM_KEY_RE.finditer(raw):
                hits.append({"key": m_key.group(1)})
        return hits
    return []


def _parse_zotero_metadata(key: str, raw: Any, fallback_hit: Mapping[str, Any] | None = None) -> dict[str, Any]:
    merged: dict[str, Any] = dict(fallback_hit) if fallback_hit else {}
    if isinstance(raw, Mapping):
        merged.update(raw)
    elif isinstance(raw, str):
        m_title = _MD_TITLE_RE.search(raw)
        m_doi = _MD_DOI_RE.search(raw)
        m_year = _MD_YEAR_RE.search(raw)
        if m_title and not merged.get("title"):
            merged["title"] = m_title.group(1).strip()
        if m_doi and not merged.get("doi"):
            merged["doi"] = m_doi.group(1).rstrip(".,)")
        if m_year and not merged.get("year"):
            merged["year"] = int(m_year.group(1))
        if raw.strip() and not merged.get("abstract"):
            merged["abstract"] = raw.strip()[:2500]

    data = dict(merged.get("data")) if isinstance(merged.get("data"), Mapping) else {}
    title = str(merged.get("title") or data.get("title") or "").strip()
    authors = merged.get("authors") or merged.get("creators") or data.get("creators") or []
    year = merged.get("year") or merged.get("date") or data.get("date")
    venue = str(merged.get("venue") or data.get("publicationTitle") or "").strip()
    doi = str(merged.get("doi") or data.get("DOI") or "").strip()
    tags = merged.get("tags") or []
    abstract = str(merged.get("abstract") or merged.get("abstractNote") or data.get("abstractNote") or "").strip()

    if not data:
        data = {
            "key": key,
            "title": title,
            "date": str(year or ""),
            "DOI": doi,
            "publicationTitle": venue,
            "creators": [{"name": a} if isinstance(a, str) else a for a in authors] if isinstance(authors, list) else [],
        }

    out = dict(merged)
    out.update(
        {
            "key": key,
            "item_key": key,
            "title": title,
            "authors": authors,
            "year": year,
            "venue": venue,
            "doi": doi,
            "tags": tags,
            "abstract": abstract,
            "data": data,
        }
    )
    return out


def _normalize_zotero_notes(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [dict(x) if isinstance(x, Mapping) else {"note": str(x)} for x in raw]
    if isinstance(raw, Mapping):
        for key in ("notes", "items", "results"):
            val = raw.get(key)
            if isinstance(val, list):
                return [dict(x) if isinstance(x, Mapping) else {"note": str(x)} for x in val]
        if raw.get("note") or raw.get("text"):
            return [dict(raw)]
        return []
    if isinstance(raw, str) and raw.strip():
        return [{"note": raw.strip()}]
    return []


def _normalize_zotero_fulltext(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        for key in ("fulltext", "text", "content", "result"):
            val = raw.get(key)
            if isinstance(val, str):
                return val
        return json.dumps(raw, ensure_ascii=False)
    return str(raw or "")


def export_zotero_snapshot(
    zotero_cmd: list[str],
    queries: list[str] | None = None,
    item_keys: list[str] | None = None,
    out_dir: Path = Path("."),
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    snap_path = out_path / "zotero_snapshot.json"
    manifest_path = out_path / "zotero_manifest.json"

    hits_by_key: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []

    def _add_key(raw_key: Any, hit_meta: Mapping[str, Any] | None = None) -> None:
        if not raw_key:
            return
        k = str(raw_key).strip()
        if not k:
            return
        if k not in hits_by_key:
            hits_by_key[k] = dict(hit_meta) if hit_meta else {}
            ordered_keys.append(k)
        elif hit_meta:
            merged = dict(hits_by_key[k])
            merged.update(hit_meta)
            hits_by_key[k] = merged

    with StdioMCP(
        "zotero-export",
        list(zotero_cmd),
        CallLog(),
        allowed_writes=set(),
        tool_allowlist=set(ZOTERO_READ_TOOLS),
        timeout=60.0,
        max_response_chars=600_000,
    ) as mcp:
        try:
            available = {t["name"] for t in mcp.list_tools() if "name" in t}
        except MCPError:
            available = set()

        search_tool = _pick_zotero_tool(available, ("zotero_search_items", "search"))
        meta_tool = _pick_zotero_tool(available, ("zotero_get_item_metadata", "metadata", "get_metadata", "fetch"))
        notes_tool = _pick_zotero_tool(available, ("zotero_get_notes", "notes", "get_notes"))
        fulltext_tool = _pick_zotero_tool(available, ("zotero_get_item_fulltext", "fulltext", "get_fulltext"))

        for query in queries or ():
            q_str = str(query or "").strip()
            if not q_str:
                continue
            try:
                raw_hits = mcp.call(search_tool, query=q_str, limit=20)
            except MCPError:
                continue
            for hit in _extract_zotero_search_hits(raw_hits):
                k = hit.get("key") or hit.get("item_key") or hit.get("id")
                _add_key(k, hit)

        for explicit_key in item_keys or ():
            _add_key(explicit_key)

        items_out: list[dict[str, Any]] = []
        for key in sorted(set(ordered_keys)):
            fallback = hits_by_key.get(key)
            raw_meta: Any = None
            try:
                if meta_tool == "fetch":
                    raw_meta = mcp.call(meta_tool, id=key)
                else:
                    raw_meta = mcp.call(meta_tool, item_key=key)
            except MCPError:
                if not fallback:
                    continue
            entry = _parse_zotero_metadata(key, raw_meta, fallback)

            try:
                raw_notes = mcp.call(notes_tool, item_key=key)
                entry["notes"] = _normalize_zotero_notes(raw_notes)
            except MCPError:
                entry.setdefault("notes", [])

            try:
                raw_ft = mcp.call(fulltext_tool, item_key=key)
                entry["fulltext"] = _normalize_zotero_fulltext(raw_ft)
            except MCPError:
                entry.setdefault("fulltext", "")

            items_out.append(entry)

    exported_at = datetime.now(UTC).isoformat()
    snapshot_payload = {
        "items": items_out,
        "queries": list(queries or ()),
        "exported_at": exported_at,
    }
    snap_path.write_text(json.dumps(snapshot_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_payload = {
        "snapshot_sha256": _sha256_file(snap_path),
        "item_count": len(items_out),
        "item_keys": [it["key"] for it in items_out],
        "queries": list(queries or ()),
        "exported_at": exported_at,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return snap_path
