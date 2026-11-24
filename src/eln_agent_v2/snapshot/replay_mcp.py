from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import unicodedata
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

from eln_agent_v2.mcp_client import WRITE_TOOLS
from eln_agent_v2.snapshot.exporter import (
    build_fts5_match_expr,
    cosine_similarity,
    l2_normalize,
    safe_fts5_tokens,
    tokenize_term_weights,
)

_CONDITION_REC_TYPES = frozenset({"EXP_CONDITION", "PROCESS", "SPEC", "CONDITION"})

_READ_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "list_projects",
        "description": "List projects in the frozen ELN snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {"include_archived": {"type": "boolean"}},
        },
    },
    {
        "name": "list_folders",
        "description": "List folders in a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
        },
    },
    {
        "name": "list_items",
        "description": "List ELN items in the frozen snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "folder_id": {"type": "integer"},
                "include_tags": {"type": "boolean"},
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
            },
        },
    },
    {
        "name": "get_item",
        "description": "Get full item metadata, notes, tags, values, and files by item_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"item_id": {"type": "integer"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "query_values",
        "description": "Query typed data values across a project or item.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "item_id": {"type": "integer"},
                "value_type": {"type": "string"},
                "rec_type": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "get_values",
        "description": "Get typed condition and result values for an item.",
        "inputSchema": {
            "type": "object",
            "properties": {"item_id": {"type": "integer"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "search",
        "description": "Keyword search across ELN items using SQLite FTS5.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "project_id": {"type": "integer"},
                "folder_id": {"type": "integer"},
                "item_types": {"type": "array", "items": {"type": "string"}},
                "exclude_item_types": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_semantic",
        "description": "Hybrid FTS5 BM25 + cosine TF-IDF RRF search across ELN item passages.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "project_id": {"type": "integer"},
                "folder_id": {"type": "integer"},
                "item_types": {"type": "array", "items": {"type": "string"}},
                "exclude_item_types": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_value_types",
        "description": "List defined measurement value types in the frozen snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {"category": {"type": "string"}},
        },
    },
    {
        "name": "list_files",
        "description": "List files attached to an item.",
        "inputSchema": {
            "type": "object",
            "properties": {"item_id": {"type": "integer"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "extract_file_key_values",
        "description": "Return frozen extracted key-value pairs for a file.",
        "inputSchema": {
            "type": "object",
            "properties": {"file_id": {"type": "integer"}},
            "required": ["file_id"],
        },
    },
    {
        "name": "extract_file_data",
        "description": "Return frozen extracted tabular/text data for a file.",
        "inputSchema": {
            "type": "object",
            "properties": {"file_id": {"type": "integer"}},
            "required": ["file_id"],
        },
    },
    {
        "name": "list_series",
        "description": "List experiment series in a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
        },
    },
    {
        "name": "get_series_table",
        "description": "Get the full plan and data matrix for an experiment series.",
        "inputSchema": {
            "type": "object",
            "properties": {"series_id": {"type": "integer"}},
            "required": ["series_id"],
        },
    },
    {
        "name": "list_hypotheses",
        "description": "List hypotheses in a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
        },
    },
    {
        "name": "get_hypothesis",
        "description": "Get full hypothesis record by hypothesis_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"hypothesis_id": {"type": "integer"}},
            "required": ["hypothesis_id"],
        },
    },
    {
        "name": "get_hypothesis_tree",
        "description": "Get hypothesis tree nodes for a project or root hypothesis.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "root_id": {"type": "integer"},
            },
        },
    },
    {
        "name": "find_hypotheses_for_item",
        "description": "Find hypotheses linked to one or more item IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_id": {"type": "integer"},
                "item_ids": {"type": "array", "items": {"type": "integer"}},
            },
        },
    },
    {
        "name": "get_item_links",
        "description": "Get links recorded on an item.",
        "inputSchema": {
            "type": "object",
            "properties": {"item_id": {"type": "integer"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "get_item_tags",
        "description": "Get tags assigned to an item.",
        "inputSchema": {
            "type": "object",
            "properties": {"item_id": {"type": "integer"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "get_project_stats",
        "description": "Get counts of items, folders, values, files, series, and hypotheses for a project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
        },
    },
]


class _ToolNotFoundError(Exception):
    pass


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _require_int(args: Mapping[str, Any], *keys: str) -> int:
    for key in keys:
        val = _as_int(args.get(key))
        if val is not None:
            return val
    raise _ToolNotFoundError(f"Missing required integer argument: {keys[0]}")


def _parse_type_filter(raw: Any) -> set[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        return {cleaned} if cleaned else None
    if isinstance(raw, (list, tuple, set, frozenset)):
        vals = {str(x).strip().lower() for x in raw if x is not None and str(x).strip()}
        return vals or None
    return None


def _item_type_matches(
    item_type: str,
    include_types: set[str] | None,
    exclude_types: set[str] | None,
) -> bool:
    norm = item_type.strip().lower()
    if include_types is not None and norm not in include_types:
        return False
    if exclude_types is not None and norm in exclude_types:
        return False
    return True


class ElnReplayServer:
    def __init__(self, snapshot_db: Path):
        self.db_path = Path(snapshot_db)
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Snapshot database not found: {self.db_path}")
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        self.conn = sqlite3.connect(uri, uri=True)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only = ON;")

        self._idf: dict[str, float] = {
            row["term"]: float(row["idf"])
            for row in self.conn.execute("SELECT term, idf FROM tfidf_vocab").fetchall()
        }
        self._item_types: dict[int, str] = {
            int(row["id"]): str(row["item_type"] or "").strip().lower()
            for row in self.conn.execute("SELECT id, item_type FROM items").fetchall()
        }
        self._passages: list[dict[str, Any]] = []
        self._passages_by_item: dict[int, list[dict[str, Any]]] = {}
        for row in self.conn.execute(
            "SELECT id, item_id, project_id, folder_id, file_id, field, text, vec_json FROM passages ORDER BY id"
        ).fetchall():
            entry = {
                "id": int(row["id"]),
                "item_id": int(row["item_id"]),
                "project_id": int(row["project_id"]),
                "folder_id": _as_int(row["folder_id"]),
                "file_id": int(row["file_id"]),
                "field": str(row["field"]),
                "text": str(row["text"]),
                "vec": json.loads(row["vec_json"]),
            }
            self._passages.append(entry)
            self._passages_by_item.setdefault(entry["item_id"], []).append(entry)

        self._handlers: dict[str, Callable[[Mapping[str, Any]], Any]] = {
            "list_projects": self._list_projects,
            "list_folders": self._list_folders,
            "list_items": self._list_items,
            "get_item": self._get_item,
            "query_values": self._query_values,
            "get_values": self._get_values,
            "search": self._search,
            "search_semantic": self._search_semantic,
            "list_files": self._list_files,
            "extract_file_key_values": self._extract_file_key_values,
            "extract_file_data": self._extract_file_data,
            "list_series": self._list_series,
            "get_series_table": self._get_series_table,
            "list_hypotheses": self._list_hypotheses,
            "get_hypothesis": self._get_hypothesis,
            "get_hypothesis_tree": self._get_hypothesis_tree,
            "find_hypotheses_for_item": self._find_hypotheses_for_item,
            "get_item_links": self._get_item_links,
            "get_item_tags": self._get_item_tags,
            "get_project_stats": self._get_project_stats,
            "list_value_types": self._list_value_types,
        }

    def close(self) -> None:
        self.conn.close()

    def _list_projects(self, args: Mapping[str, Any]) -> dict[str, Any]:
        include_archived = bool(args.get("include_archived", False))
        projects: list[dict[str, Any]] = []
        for row in self.conn.execute("SELECT id, title, description, item_count, raw_json FROM projects ORDER BY id").fetchall():
            obj = json.loads(row["raw_json"])
            if not include_archived and obj.get("is_archived") is True:
                continue
            obj.setdefault("id", int(row["id"]))
            obj.setdefault("title", row["title"])
            obj.setdefault("description", row["description"])
            obj.setdefault("item_count", int(row["item_count"]))
            projects.append(obj)
        return {"projects": projects}

    def _list_folders(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        sql = "SELECT id, project_id, parent_folder_id, title, item_count, raw_json FROM folders"
        params: tuple[Any, ...] = ()
        if pid is not None:
            sql += " WHERE project_id = ?"
            params = (pid,)
        sql += " ORDER BY id"
        folders: list[dict[str, Any]] = []
        for row in self.conn.execute(sql, params).fetchall():
            obj = json.loads(row["raw_json"])
            obj.setdefault("id", int(row["id"]))
            obj.setdefault("project_id", int(row["project_id"]))
            if row["parent_folder_id"] is not None:
                obj.setdefault("parent_folder_id", int(row["parent_folder_id"]))
            obj.setdefault("title", row["title"])
            folders.append(obj)
        return {"folders": folders}

    def _list_items(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        fid = _as_int(args.get("folder_id"))
        clauses: list[str] = []
        params: list[Any] = []
        if pid is not None:
            clauses.append("project_id = ?")
            params.append(pid)
        if fid is not None:
            clauses.append("folder_id = ?")
            params.append(fid)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT id, project_id, folder_id, title, created_date, raw_json FROM items{where} ORDER BY id",
            tuple(params),
        ).fetchall()
        total = len(rows)
        offset = max(0, _as_int(args.get("offset")) or 0)
        limit = _as_int(args.get("limit"))
        sliced = rows[offset : offset + limit] if (limit is not None and limit > 0) else rows[offset:]
        items: list[dict[str, Any]] = []
        for row in sliced:
            obj = json.loads(row["raw_json"])
            obj.setdefault("id", int(row["id"]))
            obj.setdefault("project_id", int(row["project_id"]))
            if row["folder_id"] is not None:
                obj.setdefault("folder_id", int(row["folder_id"]))
            if row["created_date"]:
                obj.setdefault("created_date", row["created_date"])
            items.append(obj)
        return {"items": items, "total": total}

    def _load_item_row(self, item_id: int) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT id, project_id, folder_id, title, created_date, raw_json FROM items WHERE id = ?",
            (item_id,),
        ).fetchone()
        if row is None:
            raise _ToolNotFoundError(f"Item {item_id} not found")
        return row

    def _get_item(self, args: Mapping[str, Any]) -> dict[str, Any]:
        iid = _require_int(args, "item_id", "id")
        row = self._load_item_row(iid)
        obj = json.loads(row["raw_json"])
        obj.setdefault("id", int(row["id"]))
        obj.setdefault("project_id", int(row["project_id"]))
        if row["folder_id"] is not None:
            obj.setdefault("folder_id", int(row["folder_id"]))
        if row["created_date"] and not obj.get("created_date"):
            obj["created_date"] = row["created_date"]
        if "values" not in obj:
            val_rows = self.conn.execute(
                "SELECT raw_json FROM values_tbl WHERE item_id = ? ORDER BY id",
                (iid,),
            ).fetchall()
            obj["values"] = [json.loads(vr["raw_json"]) for vr in val_rows]
        if "files" not in obj:
            file_rows = self.conn.execute(
                "SELECT raw_json FROM files WHERE item_id = ? ORDER BY id",
                (iid,),
            ).fetchall()
            obj["files"] = [json.loads(fr["raw_json"]) for fr in file_rows]
        return obj

    def _query_values(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        iid = _as_int(args.get("item_id"))
        vtype = str(args.get("value_type") or "").strip().lower()
        rtype = str(args.get("rec_type") or "").strip().lower()
        limit = _as_int(args.get("limit"))

        clauses: list[str] = []
        params: list[Any] = []
        if pid is not None:
            clauses.append("project_id = ?")
            params.append(pid)
        if iid is not None:
            clauses.append("item_id = ?")
            params.append(iid)
        if vtype:
            clauses.append("(LOWER(value_type) = ? OR LOWER(type_title) = ?)")
            params.extend((vtype, vtype))
        if rtype:
            clauses.append("LOWER(rec_type) = ?")
            params.append(rtype)

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT raw_json FROM values_tbl{where} ORDER BY id"
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        values = [json.loads(r["raw_json"]) for r in rows]
        if limit is not None and limit > 0:
            values = values[:limit]
        return {"values": values, "total": len(values), "truncated": False}

    def _get_values(self, args: Mapping[str, Any]) -> dict[str, Any]:
        iid = _require_int(args, "item_id", "id")
        item_row = self._load_item_row(iid)
        rows = self.conn.execute(
            "SELECT rec_type, raw_json FROM values_tbl WHERE item_id = ? ORDER BY id",
            (iid,),
        ).fetchall()
        all_vals: list[dict[str, Any]] = []
        conditions: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for r in rows:
            obj = json.loads(r["raw_json"])
            all_vals.append(obj)
            if str(r["rec_type"] or "").strip().upper() in _CONDITION_REC_TYPES:
                conditions.append(obj)
            else:
                results.append(obj)
        return {
            "item_id": iid,
            "project_id": int(item_row["project_id"]),
            "ancestor_ids": [],
            "values": all_vals,
            "conditions": conditions,
            "results": results,
        }

    def _fts5_item_ranks(
        self,
        query: str,
        project_id: int | None,
        folder_id: int | None,
    ) -> list[tuple[int, float]]:
        match_expr = build_fts5_match_expr(query)
        if not match_expr:
            return []
        clauses = ["items_fts MATCH ?"]
        params: list[Any] = [match_expr]
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if folder_id is not None:
            clauses.append("folder_id = ?")
            params.append(folder_id)
        sql = (
            "SELECT item_id, bm25(items_fts) AS rank_score FROM items_fts "
            f"WHERE {' AND '.join(clauses)} ORDER BY rank_score ASC, item_id ASC"
        )
        try:
            rows = self.conn.execute(sql, tuple(params)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(r["item_id"]), float(r["rank_score"])) for r in rows]

    def _query_vector(self, query: str) -> dict[str, float]:
        q_tf = tokenize_term_weights(query)
        weighted = {term: tf_val * self._idf[term] for term, tf_val in q_tf.items() if term in self._idf}
        return l2_normalize(weighted)

    def _search(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        pid = _as_int(args.get("project_id"))
        fid = _as_int(args.get("folder_id"))
        include_types = _parse_type_filter(args.get("item_types"))
        exclude_types = _parse_type_filter(args.get("exclude_item_types"))
        cap = max(1, _as_int(args.get("limit")) or 20)
        if not query:
            return {"query": query, "total": 0, "results": []}

        fts_hits = self._fts5_item_ranks(query, pid, fid)
        ordered_scores: dict[int, float] = {}
        for iid, bm25_val in fts_hits:
            ordered_scores[iid] = max(0.001, -bm25_val)

        q_norm = unicodedata.normalize("NFKC", query).casefold()
        q_tokens = [t.casefold() for t in safe_fts5_tokens(query)]

        clauses: list[str] = []
        params: list[Any] = []
        if pid is not None:
            clauses.append("project_id = ?")
            params.append(pid)
        if fid is not None:
            clauses.append("folder_id = ?")
            params.append(fid)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        item_rows = self.conn.execute(
            f"SELECT id, project_id, folder_id, item_type, title, description, properties, notes, tags_json, created_date FROM items{where} ORDER BY id",
            tuple(params),
        ).fetchall()
        items_map = {
            int(r["id"]): r
            for r in item_rows
            if _item_type_matches(str(r["item_type"] or ""), include_types, exclude_types)
        }

        for iid, row in items_map.items():
            if iid in ordered_scores:
                continue
            blob = unicodedata.normalize(
                "NFKC",
                " ".join(
                    (
                        str(row["title"] or ""),
                        str(row["description"] or ""),
                        str(row["properties"] or ""),
                        str(row["notes"] or ""),
                        str(row["tags_json"] or ""),
                    )
                ),
            ).casefold()
            if q_norm in blob:
                ordered_scores[iid] = 0.5
            elif q_tokens and all(tok in blob for tok in q_tokens):
                ordered_scores[iid] = 0.25

        ranked_ids = sorted(
            [iid for iid in ordered_scores if iid in items_map],
            key=lambda iid: (-ordered_scores[iid], iid),
        )[:cap]

        results: list[dict[str, Any]] = []
        for iid in ranked_ids:
            row = items_map[iid]
            snippet = str(row["description"] or row["notes"] or row["title"] or "")[:300]
            results.append(
                {
                    "id": iid,
                    "item_id": iid,
                    "type": "item",
                    "kind": "Item",
                    "project_id": int(row["project_id"]),
                    "folder_id": _as_int(row["folder_id"]),
                    "title": str(row["title"] or ""),
                    "entity_name": str(row["title"] or ""),
                    "description": str(row["description"] or ""),
                    "created_date": str(row["created_date"] or ""),
                    "matched_field": "fts5",
                    "snippet": snippet,
                    "score": round(ordered_scores[iid], 6),
                }
            )
        return {"query": query, "total": len(results), "results": results}

    def _search_semantic(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        pid = _as_int(args.get("project_id"))
        fid = _as_int(args.get("folder_id"))
        include_types = _parse_type_filter(args.get("item_types"))
        exclude_types = _parse_type_filter(args.get("exclude_item_types"))
        raw_cap = args.get("top_k") if args.get("top_k") is not None else args.get("limit")
        cap = max(1, _as_int(raw_cap) or 10)
        if not query:
            return {"groups": [], "total": 0, "total_passages": 0, "reranked": True, "sources": ["fts5", "vector"]}

        def _type_ok(item_id: int) -> bool:
            if include_types is None and exclude_types is None:
                return True
            return _item_type_matches(self._item_types.get(item_id, ""), include_types, exclude_types)

        fts_hits = [(iid, score) for iid, score in self._fts5_item_ranks(query, pid, fid) if _type_ok(iid)]
        fts_ranks = {iid: rank for rank, (iid, _) in enumerate(fts_hits, start=1)}

        q_vec = self._query_vector(query)
        q_tokens = [t.casefold() for t in safe_fts5_tokens(query)]

        item_best_cos: dict[int, float] = {}
        passage_scores: dict[int, float] = {}
        for p in self._passages:
            if pid is not None and p["project_id"] != pid:
                continue
            if fid is not None and p["folder_id"] != fid:
                continue
            if not _type_ok(p["item_id"]):
                continue
            cos = cosine_similarity(q_vec, p["vec"])
            passage_scores[p["id"]] = cos
            if cos > 0.0:
                iid = p["item_id"]
                if cos > item_best_cos.get(iid, 0.0):
                    item_best_cos[iid] = cos

        vec_ordered = sorted(item_best_cos.items(), key=lambda kv: (-kv[1], kv[0]))
        vec_ranks = {iid: rank for rank, (iid, _) in enumerate(vec_ordered, start=1)}

        candidate_ids = set(fts_ranks) | set(vec_ranks)
        if not candidate_ids:
            return {"groups": [], "total": 0, "total_passages": 0, "reranked": True, "sources": ["fts5", "vector"]}

        rrf_k = 60.0
        scored_items: list[tuple[float, int, list[str]]] = []
        for iid in candidate_ids:
            rrf = 0.0
            sources: list[str] = []
            if iid in fts_ranks:
                rrf += 1.0 / (rrf_k + fts_ranks[iid])
                sources.append("fts5")
            if iid in vec_ranks:
                rrf += 1.0 / (rrf_k + vec_ranks[iid])
                sources.append("vector")
            scored_items.append((rrf, iid, sources))

        scored_items.sort(key=lambda row: (-row[0], row[1]))
        top_items = scored_items[:cap]

        groups: list[dict[str, Any]] = []
        total_passages = 0
        for rrf_score, iid, sources in top_items:
            row = self.conn.execute(
                "SELECT project_id, folder_id, title, created_date FROM items WHERE id = ?",
                (iid,),
            ).fetchone()
            if row is None:
                continue
            item_pid = int(row["project_id"])
            item_fid = _as_int(row["folder_id"])
            item_title = str(row["title"] or "")

            item_passages = self._passages_by_item.get(iid, [])
            ranked_passages: list[tuple[float, dict[str, Any]]] = []
            for p in item_passages:
                cos = passage_scores.get(p["id"], 0.0)
                low_text = unicodedata.normalize("NFKC", p["text"]).casefold()
                lex_bonus = 0.01 * sum(1 for tok in q_tokens if tok in low_text)
                ranked_passages.append((cos + lex_bonus, p))
            ranked_passages.sort(key=lambda pair: (-pair[0], pair[1]["id"]))

            chosen_passages = []
            for p_score, p in ranked_passages[:5]:
                chosen_passages.append(
                    {
                        "field": p["field"],
                        "file_id": p["file_id"],
                        "item_id": iid,
                        "project_id": item_pid,
                        "folder_id": item_fid,
                        "snippet": p["text"],
                        "text": p["text"],
                        "score": round(p_score, 6),
                    }
                )
            total_passages += len(chosen_passages)
            group: dict[str, Any] = {
                "item_id": iid,
                "project_id": item_pid,
                "folder_id": item_fid,
                "title": item_title,
                "item_title": item_title,
                "score": round(rrf_score, 8),
                "sources": sources,
                "passages": chosen_passages,
            }
            if row["created_date"]:
                group["created_date"] = row["created_date"]
            groups.append(group)

        return {
            "groups": groups,
            "total": len(groups),
            "total_passages": total_passages,
            "reranked": True,
            "sources": ["fts5", "vector"],
        }

    def _list_files(self, args: Mapping[str, Any]) -> dict[str, Any]:
        iid = _require_int(args, "item_id", "id")
        self._load_item_row(iid)
        rows = self.conn.execute(
            "SELECT raw_json FROM files WHERE item_id = ? ORDER BY id",
            (iid,),
        ).fetchall()
        return {"files": [json.loads(r["raw_json"]) for r in rows]}

    def _load_file_row(self, file_id: int) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT id, item_id, project_id, title, kv_raw_json, kv_error, data_json FROM files WHERE id = ?",
            (file_id,),
        ).fetchone()
        if row is None:
            raise _ToolNotFoundError(f"File {file_id} not found")
        return row

    def _extract_file_key_values(self, args: Mapping[str, Any]) -> dict[str, Any]:
        fid = _require_int(args, "file_id", "id")
        row = self._load_file_row(fid)
        if row["kv_error"]:
            raise _ToolNotFoundError(str(row["kv_error"]))
        if row["kv_raw_json"]:
            payload = json.loads(row["kv_raw_json"])
            if isinstance(payload, dict):
                payload.setdefault("file_id", int(row["id"]))
                payload.setdefault("item_id", int(row["item_id"]))
                payload.setdefault("project_id", int(row["project_id"]))
                return payload
        kv_rows = self.conn.execute(
            "SELECT raw_json FROM file_kv WHERE file_id = ? ORDER BY id",
            (fid,),
        ).fetchall()
        if not kv_rows:
            raise _ToolNotFoundError(f"File {fid} has no extractable key-values")
        return {
            "file_id": int(row["id"]),
            "item_id": int(row["item_id"]),
            "project_id": int(row["project_id"]),
            "file_title": str(row["title"] or ""),
            "key_values": [json.loads(r["raw_json"]) for r in kv_rows],
        }

    def _extract_file_data(self, args: Mapping[str, Any]) -> Any:
        fid = _require_int(args, "file_id", "id")
        row = self._load_file_row(fid)
        if row["data_json"]:
            payload = json.loads(row["data_json"])
            if isinstance(payload, dict):
                payload.setdefault("file_id", int(row["id"]))
                payload.setdefault("item_id", int(row["item_id"]))
                payload.setdefault("project_id", int(row["project_id"]))
            return payload
        kv_rows = self.conn.execute(
            "SELECT raw_json FROM file_kv WHERE file_id = ? ORDER BY id",
            (fid,),
        ).fetchall()
        if kv_rows:
            return {
                "file_id": int(row["id"]),
                "item_id": int(row["item_id"]),
                "project_id": int(row["project_id"]),
                "key_values": [json.loads(r["raw_json"]) for r in kv_rows],
            }
        raise _ToolNotFoundError(f"File {fid} data not available in snapshot")

    def _list_series(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        sql = "SELECT meta_json FROM series"
        params: tuple[Any, ...] = ()
        if pid is not None:
            sql += " WHERE project_id = ?"
            params = (pid,)
        sql += " ORDER BY id"
        rows = self.conn.execute(sql, params).fetchall()
        return {"series": [json.loads(r["meta_json"]) for r in rows]}

    def _get_series_table(self, args: Mapping[str, Any]) -> dict[str, Any]:
        sid = _require_int(args, "series_id", "id")
        row = self.conn.execute(
            "SELECT id, project_id, target_folder_id, meta_json, table_json FROM series WHERE id = ?",
            (sid,),
        ).fetchone()
        if row is None:
            raise _ToolNotFoundError(f"Series {sid} not found")
        payload = json.loads(row["table_json"]) if row["table_json"] else json.loads(row["meta_json"])
        if isinstance(payload, dict):
            payload.setdefault("series_id", int(row["id"]))
            payload.setdefault("project_id", int(row["project_id"]))
            if row["target_folder_id"] is not None:
                payload.setdefault("target_folder_id", int(row["target_folder_id"]))
        return payload

    def _list_hypotheses(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        sql = "SELECT raw_json FROM hypotheses"
        params: tuple[Any, ...] = ()
        if pid is not None:
            sql += " WHERE project_id = ?"
            params = (pid,)
        sql += " ORDER BY id"
        rows = self.conn.execute(sql, params).fetchall()
        return {"hypotheses": [json.loads(r["raw_json"]) for r in rows]}

    def _get_hypothesis(self, args: Mapping[str, Any]) -> dict[str, Any]:
        hid = _require_int(args, "hypothesis_id", "id")
        row = self.conn.execute("SELECT raw_json FROM hypotheses WHERE id = ?", (hid,)).fetchone()
        if row is None:
            raise _ToolNotFoundError(f"Hypothesis {hid} not found")
        return json.loads(row["raw_json"])

    def _get_hypothesis_tree(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        root_id = _as_int(args.get("root_id"))
        sql = "SELECT id, project_id, parent_id, raw_json FROM hypotheses"
        params: tuple[Any, ...] = ()
        if pid is not None:
            sql += " WHERE project_id = ?"
            params = (pid,)
        sql += " ORDER BY id"
        rows = self.conn.execute(sql, params).fetchall()
        nodes = [json.loads(r["raw_json"]) for r in rows]
        if root_id is not None:
            by_id = {int(r["id"]): json.loads(r["raw_json"]) for r in rows}
            if root_id not in by_id:
                raise _ToolNotFoundError(f"Hypothesis {root_id} not found")
            children_map: dict[int, list[dict[str, Any]]] = {}
            for r in rows:
                par = _as_int(r["parent_id"])
                if par is not None:
                    children_map.setdefault(par, []).append(by_id[int(r["id"])])

            seen: set[int] = set()

            def _attach(node: dict[str, Any]) -> dict[str, Any]:
                out = dict(node)
                nid = _as_int(out.get("id"))
                if nid is not None:
                    if nid in seen:
                        out["children"] = []
                        return out
                    seen.add(nid)
                if nid is not None and nid in children_map:
                    out["children"] = [
                        _attach(c)
                        for c in children_map[nid]
                        if _as_int(c.get("id")) not in seen
                    ]
                else:
                    out.setdefault("children", [])
                return out

            return _attach(by_id[root_id])
        return {"project_id": pid, "root_id": None, "nodes": nodes}

    def _find_hypotheses_for_item(self, args: Mapping[str, Any]) -> dict[str, Any]:
        wanted: set[int] = set()
        scalar = _as_int(args.get("item_id"))
        if scalar is not None and scalar > 0:
            wanted.add(scalar)
        raw_ids = args.get("item_ids")
        if isinstance(raw_ids, list):
            for elem in raw_ids:
                eid = _as_int(elem)
                if eid is not None and eid > 0:
                    wanted.add(eid)
        if not wanted:
            return {"hypotheses": []}
        matched: list[dict[str, Any]] = []
        for row in self.conn.execute("SELECT item_ids_json, raw_json FROM hypotheses ORDER BY id").fetchall():
            linked = set(int(x) for x in json.loads(row["item_ids_json"]))
            if wanted.intersection(linked):
                matched.append(json.loads(row["raw_json"]))
        return {"hypotheses": matched}

    def _get_item_links(self, args: Mapping[str, Any]) -> dict[str, Any]:
        iid = _require_int(args, "item_id", "id")
        row = self._load_item_row(iid)
        obj = json.loads(row["raw_json"])
        links = obj.get("links") if isinstance(obj.get("links"), list) else []
        return {"links": links}

    def _get_item_tags(self, args: Mapping[str, Any]) -> dict[str, Any]:
        iid = _require_int(args, "item_id", "id")
        row = self._load_item_row(iid)
        obj = json.loads(row["raw_json"])
        tags = obj.get("tags") if isinstance(obj.get("tags"), list) else []
        return {"item_id": iid, "tags": tags}

    def _get_project_stats(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        if pid is not None:
            proj = self.conn.execute("SELECT title FROM projects WHERE id = ?", (pid,)).fetchone()
            if proj is None:
                raise _ToolNotFoundError(f"Project {pid} not found")
            where = " WHERE project_id = ?"
            params: tuple[Any, ...] = (pid,)
            proj_title = str(proj["title"] or "")
        else:
            where = ""
            params = ()
            proj_title = "All Snapshot Projects"

        def _count(table: str) -> int:
            return int(self.conn.execute(f"SELECT COUNT(*) FROM {table}{where}", params).fetchone()[0])

        out: dict[str, Any] = {
            "project_title": proj_title,
            "item_count": _count("items"),
            "folder_count": _count("folders"),
            "value_count": _count("values_tbl"),
            "file_count": _count("files"),
            "series_count": _count("series"),
            "hypothesis_count": _count("hypotheses"),
        }
        if pid is not None:
            out["project_id"] = pid
        return out

    def _list_value_types(self, args: Mapping[str, Any]) -> dict[str, Any]:
        cat_raw = str(args.get("category") or "").strip()
        cat_filter = _as_int(cat_raw) if cat_raw else None
        has_table = bool(
            self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='value_types'"
            ).fetchone()
        )
        value_types: list[dict[str, Any]] = []
        if has_table:
            rows = self.conn.execute("SELECT raw_json FROM value_types ORDER BY id").fetchall()
            for r in rows:
                obj = json.loads(r["raw_json"])
                if cat_filter is not None:
                    if _as_int(obj.get("category")) != cat_filter:
                        continue
                value_types.append(obj)
        else:
            rows = self.conn.execute(
                "SELECT DISTINCT value_type, units, rec_type FROM values_tbl WHERE value_type != '' ORDER BY LOWER(value_type), LOWER(units), LOWER(rec_type)"
            ).fetchall()
            for idx, r in enumerate(rows, start=1):
                value_types.append(
                    {
                        "id": idx,
                        "symbol": "",
                        "title": str(r["value_type"]),
                        "units": str(r["units"] or ""),
                        "category": "",
                        "description": "",
                        "rec_type": str(r["rec_type"] or ""),
                        "range_min": None,
                        "range_max": None,
                    }
                )
        return {"value_types": value_types}

    def handle_request(self, msg: Mapping[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        if "id" not in msg or method == "notifications/initialized":
            return None
        rid = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "eln-snapshot-replay", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": _READ_TOOL_DEFS}}
        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            if tool_name in WRITE_TOOLS:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {
                        "code": -32003,
                        "message": f"Write tool '{tool_name}' is refused by read-only snapshot replay server",
                    },
                }
            handler = self._handlers.get(tool_name)
            if handler is None:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                }
            try:
                payload = handler(tool_args)
            except _ToolNotFoundError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
                }
            text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": text}]},
            }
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
                    out_stream.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                    out_stream.flush()
        finally:
            self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eln_agent_v2.snapshot.replay_mcp")
    parser.add_argument("--snapshot-db", required=True, help="Path to frozen snapshot.sqlite")
    args = parser.parse_args(argv)
    server = ElnReplayServer(Path(args.snapshot_db))
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
