from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from eln_agent_v2.mcp_client import MCPError, StdioMCP


class ZoteroGateway:
    def __init__(self, mcp: StdioMCP):
        self.mcp = mcp
        self._tool_names: set[str] | None = None

    def _tools(self) -> set[str]:
        if self._tool_names is None:
            try:
                self._tool_names = {t["name"] for t in self.mcp.list_tools() if "name" in t}
            except MCPError:
                self._tool_names = set()
        return self._tool_names

    def _pick_tool(self, candidates: tuple[str, ...]) -> str:
        available = self._tools()
        for name in candidates:
            if name in available:
                return name
        return candidates[0]

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        tool = self._pick_tool(("zotero_search_items", "search"))
        try:
            res = self.mcp.call(tool, query=query, limit=limit)
        except MCPError:
            if tool == "search":
                res = self.mcp.call(tool, query=query)
            else:
                raise
        if isinstance(res, list):
            return [dict(x) if isinstance(x, Mapping) else {"text": str(x)} for x in res[:limit]]
        if isinstance(res, Mapping):
            for key in ("items", "results", "hits"):
                if isinstance(res.get(key), list):
                    return [
                        dict(x) if isinstance(x, Mapping) else {"text": str(x)}
                        for x in res[key][:limit]
                    ]
            return [dict(res)]
        if isinstance(res, str) and res.strip():
            return [{"text": res}]
        return []

    def metadata(self, item_key: str) -> dict[str, Any]:
        tool = self._pick_tool(("zotero_get_item_metadata", "metadata", "get_metadata", "fetch"))
        if tool == "fetch":
            res = self.mcp.call(tool, id=item_key)
        else:
            res = self.mcp.call(tool, item_key=item_key)
        if isinstance(res, Mapping):
            return dict(res)
        return {"item_key": item_key, "raw": res}

    def fulltext(self, item_key: str) -> str:
        tool = self._pick_tool(("zotero_get_item_fulltext", "fulltext", "get_fulltext"))
        res = self.mcp.call(tool, item_key=item_key)
        if isinstance(res, str):
            return res
        if isinstance(res, Mapping):
            for key in ("fulltext", "text", "content"):
                val = res.get(key)
                if isinstance(val, str):
                    return val
            return json.dumps(res)
        return str(res or "")

    def notes(self, item_key: str) -> list[dict[str, Any]]:
        tool = self._pick_tool(("zotero_get_notes", "notes", "get_notes"))
        res = self.mcp.call(tool, item_key=item_key)
        if isinstance(res, list):
            return [dict(x) if isinstance(x, Mapping) else {"note": str(x)} for x in res]
        if isinstance(res, Mapping):
            for key in ("notes", "items", "results"):
                if isinstance(res.get(key), list):
                    return [
                        dict(x) if isinstance(x, Mapping) else {"note": str(x)}
                        for x in res[key]
                    ]
            return [dict(res)]
        if isinstance(res, str) and res.strip():
            return [{"note": res}]
        return []
