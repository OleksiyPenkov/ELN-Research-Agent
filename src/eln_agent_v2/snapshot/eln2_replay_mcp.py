from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from eln_agent_v2.snapshot.exporter import (
    build_fts5_match_expr,
    cosine_similarity,
    l2_normalize,
    tokenize_term_weights,
)

_ELN2_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "list_projects",
        "description": "List all research projects in the frozen ELN2 snapshot.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_folders",
        "description": "List specimen folders within an ELN2 project.",
        "inputSchema": {
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
            "required": ["project_id"],
        },
    },
    {
        "name": "list_specimens",
        "description": "List specimens (physical samples) in an ELN2 project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "folder_id": {"type": "integer"},
                "name_filter": {"type": "string"},
            },
            "required": ["project_id"],
        },
    },
    {
        "name": "get_specimen",
        "description": "Get detailed info for a single ELN2 specimen including substrate and outcome.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
    {
        "name": "list_experiments",
        "description": "List experiments for a specimen with key deposition parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {"specimen_id": {"type": "integer"}},
            "required": ["specimen_id"],
        },
    },
    {
        "name": "get_experiment",
        "description": "Get detailed experiment including XML log, notes, key parameters, and files.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
    {
        "name": "list_tests",
        "description": "List characterization tests for an experiment and specimen pair with key results.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "experiment_id": {"type": "integer"},
                "specimen_id": {"type": "integer"},
            },
            "required": ["experiment_id", "specimen_id"],
        },
    },
    {
        "name": "get_test",
        "description": "Get detailed test info including log, notes, key results with SD, and files.",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
    {
        "name": "list_files",
        "description": "List attached files for a test or experiment.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "experiment_id": {"type": "integer"},
                "test_id": {"type": "integer"},
            },
        },
    },
    {
        "name": "search",
        "description": "Search ELN2 specimens, experiments, and tests using FTS5 BM25.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "project_id": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_semantic",
        "description": "Hybrid FTS5 BM25 + cosine TF-IDF RRF search across ELN2 specimen bundles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "project_id": {"type": "integer"},
                "top_k": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
]


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


class Eln2ReplayServer:
    def __init__(self, db_path: Path):
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        self.conn = sqlite3.connect(uri, uri=True)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only = ON;")
        self._idf = {
            str(r["term"]): float(r["idf"])
            for r in self.conn.execute("SELECT term, idf FROM idf").fetchall()
        }
        self._passages = [
            {
                "passage_id": int(r["passage_id"]),
                "specimen_id": int(r["specimen_id"]),
                "project_id": int(r["project_id"]),
                "title": str(r["title"]),
                "text": str(r["text"]),
                "vec": json.loads(r["term_weights_json"]),
            }
            for r in self.conn.execute(
                "SELECT passage_id, specimen_id, project_id, title, text, term_weights_json FROM passages"
            ).fetchall()
        ]

    def close(self) -> None:
        self.conn.close()

    def _list_projects(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        rows = self.conn.execute("SELECT raw_json FROM projects ORDER BY id").fetchall()
        return {"projects": [json.loads(r["raw_json"]) for r in rows]}

    def _list_folders(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        if pid is None:
            rows = self.conn.execute("SELECT raw_json FROM folders ORDER BY id").fetchall()
        else:
            rows = self.conn.execute("SELECT raw_json FROM folders WHERE project_id = ? ORDER BY id", (pid,)).fetchall()
        return {"folders": [json.loads(r["raw_json"]) for r in rows]}

    def _list_specimens(self, args: Mapping[str, Any]) -> dict[str, Any]:
        pid = _as_int(args.get("project_id"))
        fid = _as_int(args.get("folder_id"))
        nf = str(args.get("name_filter") or "").strip().casefold()
        sql = "SELECT id, project_id, folder_id, name, substrate, comment, outcome FROM specimens WHERE 1=1"
        params: list[Any] = []
        if pid is not None:
            sql += " AND project_id = ?"
            params.append(pid)
        if fid is not None:
            sql += " AND folder_id = ?"
            params.append(fid)
        sql += " ORDER BY id"
        out: list[dict[str, Any]] = []
        for r in self.conn.execute(sql, params).fetchall():
            if nf and nf not in str(r["name"]).casefold():
                continue
            out.append(
                {
                    "id": int(r["id"]),
                    "project_id": int(r["project_id"]),
                    "folder_id": int(r["folder_id"] or 0),
                    "name": str(r["name"]),
                    "substrate": str(r["substrate"]),
                    "comment": str(r["comment"]),
                    "outcome": str(r["outcome"]),
                }
            )
        return {"specimens": out}

    def _get_specimen(self, args: Mapping[str, Any]) -> dict[str, Any]:
        sid = _as_int(args.get("id") if "id" in args else args.get("specimen_id"))
        if sid is None:
            raise ValueError("Missing specimen id")
        row = self.conn.execute("SELECT raw_json FROM specimens WHERE id = ?", (sid,)).fetchone()
        if row is None:
            raise ValueError(f"Specimen {sid} not found")
        return json.loads(row["raw_json"])

    def _list_experiments(self, args: Mapping[str, Any]) -> dict[str, Any]:
        sid = _as_int(args.get("specimen_id"))
        if sid is None:
            raise ValueError("Missing specimen_id")
        rows = self.conn.execute("SELECT raw_json FROM experiments WHERE specimen_id = ? ORDER BY id", (sid,)).fetchall()
        exps: list[dict[str, Any]] = []
        for r in rows:
            d = json.loads(r["raw_json"])
            exps.append(
                {
                    "id": d.get("id"),
                    "specimen_id": sid,
                    "title": d.get("title", ""),
                    "type": d.get("type", ""),
                    "date": d.get("date", ""),
                    "equipment_id": d.get("equipment_id"),
                    "key_parameters": d.get("key_parameters", []),
                }
            )
        return {"experiments": exps}

    def _get_experiment(self, args: Mapping[str, Any]) -> dict[str, Any]:
        eid = _as_int(args.get("id") if "id" in args else args.get("experiment_id"))
        if eid is None:
            raise ValueError("Missing experiment id")
        row = self.conn.execute("SELECT specimen_id, raw_json FROM experiments WHERE id = ?", (eid,)).fetchone()
        if row is None:
            raise ValueError(f"Experiment {eid} not found")
        d = json.loads(row["raw_json"])
        d.setdefault("specimen_id", int(row["specimen_id"]))
        return d

    def _list_tests(self, args: Mapping[str, Any]) -> dict[str, Any]:
        eid = _as_int(args.get("experiment_id"))
        sid = _as_int(args.get("specimen_id"))
        if eid is None or sid is None:
            raise ValueError("Missing experiment_id or specimen_id")
        rows = self.conn.execute(
            "SELECT raw_json FROM tests WHERE experiment_id = ? AND specimen_id = ? ORDER BY id",
            (eid, sid),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = json.loads(r["raw_json"])
            out.append(
                {
                    "id": d.get("id"),
                    "experiment_id": eid,
                    "specimen_id": sid,
                    "test_type": d.get("test_type", ""),
                    "date": d.get("date", ""),
                    "file_ext": d.get("file_ext", ""),
                    "key_results": d.get("key_results", []),
                }
            )
        return {"tests": out}

    def _get_test(self, args: Mapping[str, Any]) -> dict[str, Any]:
        tid = _as_int(args.get("id") if "id" in args else args.get("test_id"))
        if tid is None:
            raise ValueError("Missing test id")
        row = self.conn.execute("SELECT raw_json FROM tests WHERE id = ?", (tid,)).fetchone()
        if row is None:
            raise ValueError(f"Test {tid} not found")
        return json.loads(row["raw_json"])

    def _list_files(self, args: Mapping[str, Any]) -> dict[str, Any]:
        tid = _as_int(args.get("test_id"))
        eid = _as_int(args.get("experiment_id"))
        if tid is not None:
            rows = self.conn.execute(
                "SELECT raw_json FROM files WHERE owner_kind = 'test' AND owner_id = ? ORDER BY id", (tid,)
            ).fetchall()
        elif eid is not None:
            rows = self.conn.execute(
                "SELECT raw_json FROM files WHERE owner_kind = 'experiment' AND owner_id = ? ORDER BY id", (eid,)
            ).fetchall()
        else:
            rows = []
        return {"files": [json.loads(r["raw_json"]) for r in rows]}

    def _search_rrf(self, query: str, project_id: int | None, top_k: int) -> list[dict[str, Any]]:
        fts_expr = build_fts5_match_expr(query)
        bm25_rank: dict[int, int] = {}
        if fts_expr:
            sql = (
                "SELECT p.passage_id FROM passages_fts f "
                "JOIN passages p ON p.passage_id = f.rowid "
                "WHERE passages_fts MATCH ?"
            )
            params: list[Any] = [fts_expr]
            if project_id is not None:
                sql += " AND p.project_id = ?"
                params.append(project_id)
            sql += " ORDER BY bm25(passages_fts) LIMIT 100"
            for rank, row in enumerate(self.conn.execute(sql, params).fetchall(), start=1):
                bm25_rank[int(row["passage_id"])] = rank

        q_tf = tokenize_term_weights(query)
        q_vec = l2_normalize({t: w * self._idf[t] for t, w in q_tf.items() if t in self._idf})
        cos_scored: list[tuple[float, int]] = []
        for p in self._passages:
            if project_id is not None and p["project_id"] != project_id:
                continue
            sim = cosine_similarity(q_vec, p["vec"])
            if sim > 0.0:
                cos_scored.append((sim, p["passage_id"]))
        cos_scored.sort(key=lambda x: (-x[0], x[1]))
        cos_rank = {pid: rank for rank, (_, pid) in enumerate(cos_scored[:100], start=1)}

        by_pid = {p["passage_id"]: p for p in self._passages}
        all_pids = set(bm25_rank) | set(cos_rank)
        rrf_k = 60.0
        scored: list[tuple[float, int]] = []
        for pid in all_pids:
            score = 0.0
            if pid in bm25_rank:
                score += 1.0 / (rrf_k + bm25_rank[pid])
            if pid in cos_rank:
                score += 1.0 / (rrf_k + cos_rank[pid])
            scored.append((score, pid))
        scored.sort(key=lambda x: (-x[0], x[1]))

        groups: list[dict[str, Any]] = []
        for score, pid in scored[:top_k]:
            p = by_pid[pid]
            groups.append(
                {
                    "item_id": p["specimen_id"],
                    "specimen_id": p["specimen_id"],
                    "project_id": p["project_id"],
                    "title": p["title"],
                    "score": round(score, 6),
                    "passages": [{"text": p["text"][:1200]}],
                }
            )
        return groups

    def _search(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "")
        pid = _as_int(args.get("project_id"))
        limit = max(1, min(50, _as_int(args.get("limit")) or 10))
        groups = self._search_rrf(query, pid, limit)
        return {"results": groups, "total": len(groups)}

    def _search_semantic(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "")
        pid = _as_int(args.get("project_id"))
        top_k = max(1, min(50, _as_int(args.get("top_k")) or _as_int(args.get("limit")) or 10))
        groups = self._search_rrf(query, pid, top_k)
        return {"groups": groups, "total_groups": len(groups)}

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        handlers = {
            "list_projects": self._list_projects,
            "list_folders": self._list_folders,
            "list_specimens": self._list_specimens,
            "get_specimen": self._get_specimen,
            "list_experiments": self._list_experiments,
            "get_experiment": self._get_experiment,
            "list_tests": self._list_tests,
            "get_test": self._get_test,
            "list_files": self._list_files,
            "search": self._search,
            "search_semantic": self._search_semantic,
        }
        fn = handlers.get(name)
        if fn is None:
            return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: {name}"}]}
        try:
            payload = fn(arguments)
        except Exception as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]}

    def handle_request(self, msg: Mapping[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "eln2-replay-mcp", "version": "1.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "notifications/initialized":
            return None
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _ELN2_TOOL_DEFS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            res = self.call_tool(str(params.get("name") or ""), params.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def serve_stdio(db_path: Path, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> None:
    inp = stdin or sys.stdin.buffer
    out = stdout or sys.stdout.buffer
    srv = Eln2ReplayServer(db_path)
    try:
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except json.JSONDecodeError:
                continue
            resp = srv.handle_request(msg)
            if resp is not None:
                out.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                out.flush()
    finally:
        srv.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eln_agent_v2.snapshot.eln2_replay_mcp")
    parser.add_argument("--snapshot-db", required=True)
    args = parser.parse_args(argv)
    serve_stdio(Path(args.snapshot_db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
