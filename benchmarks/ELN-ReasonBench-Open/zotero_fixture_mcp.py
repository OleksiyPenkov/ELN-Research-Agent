from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_CATALOG = Path(__file__).resolve().parent / "literature_catalog.json"
_TOKEN_RE = re.compile(r"[a-z0-9_/+.-]+", re.IGNORECASE)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "zotero_search_items",
        "description": "Search the ELN-ReasonBench-Open public literature catalog by keyword query.",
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
        "description": "Retrieve bibliographic metadata for a public literature catalog item.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_key": {"type": "string", "description": "Catalog item key"},
            },
            "required": ["item_key"],
        },
    },
    {
        "name": "zotero_get_item_fulltext",
        "description": "Retrieve open fulltext excerpt for a public literature catalog item.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_key": {"type": "string", "description": "Catalog item key"},
            },
            "required": ["item_key"],
        },
    },
    {
        "name": "zotero_get_notes",
        "description": "Retrieve attached structured notes for a public literature catalog item.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_key": {"type": "string", "description": "Catalog item key"},
            },
            "required": ["item_key"],
        },
    },
]


class CatalogServer:
    def __init__(self, catalog_path: Path):
        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = list(raw.get("items", []))
        self.by_key: dict[str, dict[str, Any]] = {
            str(entry["key"]): entry for entry in self.items if "key" in entry
        }

    def _score_item(self, item: dict[str, Any], tokens: list[str], raw_query: str) -> float:
        title = str(item.get("title", "")).lower()
        abstract = str(item.get("abstract", "")).lower()
        fulltext = str(item.get("fulltext", "")).lower()
        tags = " ".join(str(t) for t in item.get("tags", [])).lower()
        notes = " ".join(str(n.get("note", "")) for n in item.get("notes", [])).lower()
        combined = " ".join((title, tags, abstract, fulltext, notes))

        score = 0.0
        q_lower = raw_query.strip().lower()
        if q_lower and q_lower in combined:
            score += 5.0
        for tok in tokens:
            if tok in title:
                score += 3.0
            if tok in tags:
                score += 2.5
            if tok in abstract:
                score += 1.5
            if tok in fulltext or tok in notes:
                score += 1.0
        return score

    def search_items(self, query: str, limit: int = 10) -> dict[str, Any]:
        tokens = [t.lower() for t in _TOKEN_RE.findall(query or "") if len(t) >= 2]
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for item in self.items:
            s = self._score_item(item, tokens, query or "")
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
                    "domain": item.get("domain", ""),
                    "title": item.get("title", ""),
                    "authors": item.get("authors", []),
                    "year": item.get("year"),
                    "venue": item.get("venue", ""),
                    "doi": item.get("doi", ""),
                    "tags": item.get("tags", []),
                    "abstract": item.get("abstract", ""),
                    "score": round(s, 3),
                    "data": {
                        "key": key,
                        "title": item.get("title", ""),
                        "date": str(item.get("year", "")),
                        "creators": [{"name": a} for a in item.get("authors", [])],
                    },
                }
            )
        return {"query": query, "total": len(hits), "items": hits}

    def get_metadata(self, item_key: str) -> dict[str, Any]:
        item = self.by_key.get(item_key)
        if item is None:
            raise KeyError(f"Unknown Zotero catalog item_key: {item_key}")
        key = str(item["key"])
        return {
            "key": key,
            "item_key": key,
            "domain": item.get("domain", ""),
            "title": item.get("title", ""),
            "authors": item.get("authors", []),
            "year": item.get("year"),
            "venue": item.get("venue", ""),
            "doi": item.get("doi", ""),
            "tags": item.get("tags", []),
            "abstract": item.get("abstract", ""),
            "data": {
                "key": key,
                "title": item.get("title", ""),
                "date": str(item.get("year", "")),
                "DOI": item.get("doi", ""),
                "publicationTitle": item.get("venue", ""),
                "creators": [{"name": a} for a in item.get("authors", [])],
            },
        }

    def get_fulltext(self, item_key: str) -> dict[str, Any]:
        item = self.by_key.get(item_key)
        if item is None:
            raise KeyError(f"Unknown Zotero catalog item_key: {item_key}")
        key = str(item["key"])
        return {
            "key": key,
            "item_key": key,
            "title": item.get("title", ""),
            "fulltext": str(item.get("fulltext", "")),
        }

    def get_notes(self, item_key: str) -> dict[str, Any]:
        item = self.by_key.get(item_key)
        if item is None:
            raise KeyError(f"Unknown Zotero catalog item_key: {item_key}")
        key = str(item["key"])
        return {
            "key": key,
            "item_key": key,
            "notes": list(item.get("notes", [])),
        }

    def handle_tool_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "zotero_search_items":
                payload = self.search_items(
                    query=str(arguments.get("query", "")),
                    limit=int(arguments.get("limit", 10)),
                )
            elif name == "zotero_get_item_metadata":
                payload = self.get_metadata(str(arguments.get("item_key", "")))
            elif name == "zotero_get_item_fulltext":
                payload = self.get_fulltext(str(arguments.get("item_key", "")))
            elif name == "zotero_get_notes":
                payload = self.get_notes(str(arguments.get("item_key", "")))
            else:
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
                }
        except KeyError as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": str(exc.args[0])}],
            }
        except Exception as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": str(exc)}],
            }
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def serve_stdio(catalog_path: Path) -> int:
    server = CatalogServer(catalog_path)
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = msg.get("method")
        if method == "notifications/initialized":
            continue
        rid = msg.get("id")
        if method == "initialize":
            res: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "zotero-fixture-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            }
            out = {"jsonrpc": "2.0", "id": rid, "result": res}
        elif method == "tools/list":
            out = {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
        elif method == "tools/call":
            params = msg.get("params") or {}
            res = server.handle_tool_call(
                str(params.get("name", "")),
                dict(params.get("arguments") or {}),
            )
            out = {"jsonrpc": "2.0", "id": rid, "result": res}
        else:
            out = {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Public Zotero stdio MCP fixture over literature_catalog.json.")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to literature_catalog.json")
    args = parser.parse_args(argv)
    return serve_stdio(Path(args.catalog))


if __name__ == "__main__":
    raise SystemExit(main())
