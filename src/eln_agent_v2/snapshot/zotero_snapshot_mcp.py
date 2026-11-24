from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from eln_agent_v2.mcp_client import WRITE_TOOLS
from eln_agent_v2.snapshot.exporter import safe_fts5_tokens

_ZOTERO_WRITE_PREFIXES = (
    "zotero_create_",
    "zotero_update_",
    "zotero_delete_",
    "zotero_merge_",
    "zotero_add_",
    "zotero_edit_",
    "zotero_remove_",
)

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "zotero_search_items",
        "description": "Search the frozen Zotero literature snapshot by keyword query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"},
                "limit": {"type": "integer", "description": "Maximum number of hits (default 10)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "zotero_get_item_metadata",
        "description": "Retrieve frozen bibliographic metadata for a Zotero item key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_key": {"type": "string", "description": "Zotero item key"},
            },
            "required": ["item_key"],
        },
    },
    {
        "name": "zotero_get_item_fulltext",
        "description": "Retrieve frozen fulltext excerpt for a Zotero item key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_key": {"type": "string", "description": "Zotero item key"},
            },
            "required": ["item_key"],
        },
    },
    {
        "name": "zotero_get_notes",
        "description": "Retrieve frozen structured notes for a Zotero item key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_key": {"type": "string", "description": "Zotero item key"},
            },
            "required": ["item_key"],
        },
    },
]


class _ZoteroKeyError(Exception):
    pass


def _as_int(val: Any, default: int) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _is_write_tool(name: str) -> bool:
    if name in WRITE_TOOLS:
        return True
    low = name.strip().lower()
    return any(low.startswith(prefix) for prefix in _ZOTERO_WRITE_PREFIXES)


class ZoteroSnapshotServer:
    def __init__(self, catalog_path: Path):
        self.catalog_path = Path(catalog_path)
        if not self.catalog_path.is_file():
            raise FileNotFoundError(f"Zotero snapshot not found: {self.catalog_path}")
        raw = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = list(raw.get("items", []))
        self.by_key: dict[str, dict[str, Any]] = {
            str(entry["key"]): entry for entry in self.items if "key" in entry
        }

    def _score_item(self, item: Mapping[str, Any], tokens: list[str], raw_query: str) -> float:
        title = unicodedata.normalize("NFKC", str(item.get("title") or "")).casefold()
        abstract = unicodedata.normalize("NFKC", str(item.get("abstract") or "")).casefold()
        fulltext = unicodedata.normalize("NFKC", str(item.get("fulltext") or "")).casefold()
        tags = unicodedata.normalize(
            "NFKC",
            " ".join(str(t) for t in (item.get("tags") or ())),
        ).casefold()
        notes = unicodedata.normalize(
            "NFKC",
            " ".join(
                str(n.get("note", "")) if isinstance(n, Mapping) else str(n)
                for n in (item.get("notes") or ())
            ),
        ).casefold()
        combined = " ".join((title, tags, abstract, fulltext, notes))

        score = 0.0
        q_norm = unicodedata.normalize("NFKC", raw_query.strip()).casefold()
        if q_norm and q_norm in combined:
            score += 5.0
        for tok in tokens:
            t = tok.casefold()
            if len(t) < 2 and not t.isdigit():
                continue
            if t in title:
                score += 3.0
            if t in tags:
                score += 2.5
            if t in abstract:
                score += 1.5
            if t in fulltext or t in notes:
                score += 1.0
        return score

    def search_items(self, query: str, limit: int = 10) -> dict[str, Any]:
        tokens = safe_fts5_tokens(query)
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for item in self.items:
            s = self._score_item(item, tokens, query)
            if s > 0.0:
                scored.append((s, str(item["key"]), item))
        scored.sort(key=lambda row: (-row[0], row[1]))
        cap = max(1, int(limit or 10))
        hits = []
        for s, key, item in scored[:cap]:
            hits.append(
                {
                    "key": key,
                    "item_key": key,
                    "title": str(item.get("title") or ""),
                    "authors": list(item.get("authors") or []),
                    "year": item.get("year"),
                    "venue": str(item.get("venue") or ""),
                    "doi": str(item.get("doi") or ""),
                    "tags": list(item.get("tags") or []),
                    "abstract": str(item.get("abstract") or ""),
                    "score": round(s, 3),
                    "data": item.get("data")
                    or {
                        "key": key,
                        "title": str(item.get("title") or ""),
                        "date": str(item.get("year") or ""),
                    },
                }
            )
        return {"query": query, "total": len(hits), "items": hits}

    def _require_item(self, item_key: str) -> dict[str, Any]:
        item = self.by_key.get(item_key)
        if item is None:
            raise _ZoteroKeyError(f"Unknown Zotero snapshot item_key: {item_key}")
        return item

    def get_metadata(self, item_key: str) -> dict[str, Any]:
        item = self._require_item(item_key)
        key = str(item["key"])
        return {
            "key": key,
            "item_key": key,
            "title": str(item.get("title") or ""),
            "authors": list(item.get("authors") or []),
            "year": item.get("year"),
            "venue": str(item.get("venue") or ""),
            "doi": str(item.get("doi") or ""),
            "tags": list(item.get("tags") or []),
            "abstract": str(item.get("abstract") or ""),
            "data": item.get("data")
            or {
                "key": key,
                "title": str(item.get("title") or ""),
                "date": str(item.get("year") or ""),
                "DOI": str(item.get("doi") or ""),
                "publicationTitle": str(item.get("venue") or ""),
            },
        }

    def get_fulltext(self, item_key: str) -> dict[str, Any]:
        item = self._require_item(item_key)
        key = str(item["key"])
        return {
            "key": key,
            "item_key": key,
            "title": str(item.get("title") or ""),
            "fulltext": str(item.get("fulltext") or ""),
        }

    def get_notes(self, item_key: str) -> dict[str, Any]:
        item = self._require_item(item_key)
        key = str(item["key"])
        return {
            "key": key,
            "item_key": key,
            "notes": list(item.get("notes") or []),
        }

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
                    "serverInfo": {"name": "zotero-snapshot-replay", "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": rid, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": {"tools": _TOOLS}}
        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            if _is_write_tool(name):
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {
                        "code": -32003,
                        "message": f"Write tool '{name}' is refused by read-only Zotero snapshot server",
                    },
                }
            try:
                if name == "zotero_search_items":
                    payload = self.search_items(
                        query=str(args.get("query") or ""),
                        limit=_as_int(args.get("limit"), 10),
                    )
                elif name == "zotero_get_item_metadata":
                    payload = self.get_metadata(str(args.get("item_key") or ""))
                elif name == "zotero_get_item_fulltext":
                    payload = self.get_fulltext(str(args.get("item_key") or ""))
                elif name == "zotero_get_notes":
                    payload = self.get_notes(str(args.get("item_key") or ""))
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                    }
            except _ZoteroKeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
                }
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]},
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eln_agent_v2.snapshot.zotero_snapshot_mcp")
    parser.add_argument("--catalog", required=True, help="Path to frozen zotero_snapshot.json")
    args = parser.parse_args(argv)
    server = ZoteroSnapshotServer(Path(args.catalog))
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
