from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from eln_agent_v2.gateway import (
    ElnGateway,
    HarvestedProject,
    HoldoutSpec,
    MaskedMcpProxy,
    ZoteroGateway,
)
from eln_agent_v2.mcp_client import CallLog, MCPError, StdioMCP

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _proxy_env() -> dict[str, str]:
    existing = os.environ.get("PYTHONPATH", "")
    py_path = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR
    return {"PYTHONPATH": py_path}


def _write_mock_eln_server(
    tmp_path: Path,
    *,
    use_structured_content: bool = False,
    missing_optional_tools: bool = False,
) -> tuple[list[str], Path]:
    log_file = tmp_path / f"upstream_calls_{int(use_structured_content)}_{int(missing_optional_tools)}.jsonl"
    script = tmp_path / f"mock_eln_server_{int(use_structured_content)}_{int(missing_optional_tools)}.py"
    code = f"""
import json
import sys

LOG_PATH = {str(log_file)!r}
USE_STRUCTURED = {bool(use_structured_content)!r}
MISSING_OPTIONAL = {bool(missing_optional_tools)!r}

PROJECTS = [
    {{"id": 15, "title": "Agent Arm A", "item_count": 9}},
    {{"id": 99, "title": "Secret Project", "item_count": 1}},
]

FOLDERS = [
    {{"id": 10, "project_id": 15, "parent_folder_id": None, "title": "Visible Runs", "item_count": 6}},
    {{"id": 72, "project_id": 15, "parent_folder_id": None, "title": "Holdout Folder", "item_count": 1}},
    {{"id": 73, "project_id": 15, "parent_folder_id": 72, "title": "Holdout Subfolder", "item_count": 1}},
    {{"id": 990, "project_id": 99, "parent_folder_id": None, "title": "Secret Folder", "item_count": 1}},
]

ITEMS = {{
    687: {{
        "id": 687,
        "project_id": 15,
        "folder_id": 72,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Holdout specimen 500 C",
        "description": "Explicitly excluded item in folder 72",
        "created_at": "2026-05-01T10:00:00Z",
        "tags": ["material:Cr/Sc"],
        "children": [{{"id": 689, "title": "Child of 687"}}],
    }},
    688: {{
        "id": 688,
        "project_id": 15,
        "folder_id": 73,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Subfolder specimen 400 C",
        "description": "Inside child folder 73 of folder 72",
        "created_at": "2026-05-02T10:00:00Z",
        "tags": [],
    }},
    689: {{
        "id": 689,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": 687,
        "item_type": "Measurement",
        "level": 2,
        "title": "Child measurement of 687",
        "description": "Placed in folder 10 but parent is excluded item 687",
        "created_at": "2026-05-03T10:00:00Z",
        "tags": [],
    }},
    690: {{
        "id": 690,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "High temp anneal 600 C",
        "description": "Annealed at 600 C in vacuum",
        "created_at": "2026-05-04T10:00:00Z",
        "tags": ["material:Mo/Si"],
    }},
    691: {{
        "id": 691,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Nominal anneal 500 C",
        "description": "Mo/Si multilayer specimen annealed at 500 C",
        "notes": "Clean Bragg peak",
        "created_at": "2026-05-05T10:00:00Z",
        "tags": ["material:Mo/Si", "baseline"],
        "children": [
            {{"id": 692, "title": "Boundary anneal 550 C"}},
            {{"id": 690, "title": "High temp anneal 600 C"}},
        ],
    }},
    692: {{
        "id": 692,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": 691,
        "item_type": "Measurement",
        "level": 2,
        "title": "Boundary anneal 550 C",
        "description": "Measured at 550 C boundary",
        "created_at": "2026-05-06T10:00:00Z",
        "tags": [],
    }},
    693: {{
        "id": 693,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Future run 300 C",
        "description": "Created after cutoff date",
        "created_at": "2026-07-01T10:00:00Z",
        "tags": [],
    }},
    694: {{
        "id": 694,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Unlabeled high-T specimen",
        "description": "Temperature only stored in typed values",
        "created_at": "2026-05-07T10:00:00Z",
        "tags": [],
    }},
    695: {{
        "id": 695,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Blank reference run",
        "description": "No coating material recorded anywhere",
        "created_at": "2026-05-08T10:00:00Z",
        "tags": ["arm-a"],
    }},
    990: {{
        "id": 990,
        "project_id": 99,
        "folder_id": 990,
        "parent_id": None,
        "item_type": "Specimen",
        "level": 1,
        "title": "Other project specimen 200 C",
        "description": "Outside allowed_projects",
        "created_at": "2026-05-01T10:00:00Z",
        "tags": [],
    }},
}}

VALUES = [
    {{"id": 1, "item_id": 687, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 68.1, "units": "A"}},
    {{"id": 2, "item_id": 688, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 68.2, "units": "A"}},
    {{"id": 3, "item_id": 689, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 68.3, "units": "A"}},
    {{"id": 4, "item_id": 690, "project_id": 15, "value_type": "Anneal Temperature", "rec_type": "PROCESS", "value": 600.0, "units": "C"}},
    {{"id": 5, "item_id": 691, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 69.5, "units": "A"}},
    {{"id": 6, "item_id": 691, "project_id": 15, "value_type": "Stress", "rec_type": "Unknown", "value": -210.0, "units": "MPa"}},
    {{"id": 7, "item_id": 692, "project_id": 15, "value_type": "Anneal Temperature", "rec_type": "PROCESS", "value": 550.0, "units": "C"}},
    {{"id": 8, "item_id": 693, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 70.0, "units": "A"}},
    {{"id": 9, "item_id": 694, "project_id": 15, "value_type": "Anneal Temperature", "rec_type": "PROCESS", "value": 610.0, "units": "C"}},
    {{"id": 10, "item_id": 695, "project_id": 15, "value_type": "Base Pressure", "rec_type": "SPEC", "value": 1.2e-7, "units": "Torr"}},
    {{"id": 11, "item_id": 990, "project_id": 99, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 55.0, "units": "A"}},
]

SERIES = [
    {{"id": 1, "project_id": 15, "target_folder_id": 10, "title": "Thermal series", "item_ids": [687, 690, 691, 692]}},
    {{"id": 2, "project_id": 15, "target_folder_id": 72, "title": "Holdout folder series", "item_ids": [687, 688]}},
    {{"id": 3, "project_id": 99, "target_folder_id": 990, "title": "Secret series", "item_ids": [990]}},
]

SERIES_TABLES = {{
    1: {{
        "series_id": 1,
        "project_id": 15,
        "target_folder_id": 10,
        "rows": [
            {{"item_id": 687, "temperature_c": 500.0, "period_A": 68.1}},
            {{"item_id": 690, "temperature_c": 600.0, "period_A": 67.0}},
            {{"item_id": 691, "temperature_c": 500.0, "period_A": 69.5}},
            {{"item_id": 692, "temperature_c": 550.0, "period_A": 69.1}},
        ],
        "total": 4,
    }},
    2: {{
        "series_id": 2,
        "project_id": 15,
        "target_folder_id": 72,
        "rows": [{{"item_id": 687, "temperature_c": 500.0}}],
        "total": 1,
    }},
}}

HYPOTHESES = {{
    101: {{
        "id": 101,
        "project_id": 15,
        "title": "Visible thermal stability",
        "statement": "Period stays stable up to 550 C",
        "created_at": "2026-05-10T00:00:00Z",
        "runs": [{{"item_id": 691, "role": "support"}}, {{"item_id": 687, "role": "holdout"}}],
        "item_ids": [691, 687],
    }},
    102: {{
        "id": 102,
        "project_id": 15,
        "title": "Hidden holdout hypothesis",
        "statement": "Only tied to holdout items",
        "created_at": "2026-05-10T00:00:00Z",
        "runs": [{{"item_id": 687, "role": "support"}}, {{"item_id": 690, "role": "support"}}],
        "item_ids": [687, 690],
    }},
    103: {{
        "id": 103,
        "project_id": 99,
        "title": "Other project hypothesis",
        "statement": "Secret",
        "created_at": "2026-05-10T00:00:00Z",
        "runs": [{{"item_id": 990, "role": "support"}}],
        "item_ids": [990],
    }},
}}

FILES = {{
    687: [{{"id": 501, "item_id": 687, "title": "holdout.csv", "file_type": "CSV"}}],
    690: [{{"id": 502, "item_id": 690, "title": "high_temp.csv", "file_type": "CSV"}}],
    691: [
        {{"id": 503, "item_id": 691, "title": "xrr_summary.csv", "file_type": "CSV"}},
        {{"id": 504, "item_id": 691, "title": "micrograph.png", "file_type": "PNG"}},
    ],
}}

FILE_KV = {{
    501: {{"file_id": 501, "item_id": 687, "key_values": [{{"key": "secret_peak", "value": 99.9}}]}},
    502: {{"file_id": 502, "item_id": 690, "key_values": [{{"key": "high_t_peak", "value": 88.8}}]}},
    503: {{"file_id": 503, "item_id": 691, "key_values": [{{"key": "r_max", "value": 0.67}}, {{"key": "period_A", "value": 69.5}}]}},
}}

def wrap_result(payload):
    text = json.dumps(payload)
    if USE_STRUCTURED:
        return {{"structuredContent": payload, "content": [{{"type": "text", "text": text}}]}}
    return {{"content": [{{"type": "text", "text": text}}]}}

TOOLS = [
    "list_projects", "list_folders", "list_items", "get_item",
    "query_values", "get_values", "search", "search_semantic",
    "list_files", "get_project_stats", "add_value", "create_series",
]
if not MISSING_OPTIONAL:
    TOOLS.extend([
        "list_series", "get_series_table",
        "list_hypotheses", "get_hypothesis", "find_hypotheses_for_item",
        "extract_file_key_values", "extract_file_data",
    ])

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    if method == "notifications/initialized":
        continue
    rid = msg.get("id")
    if method == "initialize":
        res = {{"protocolVersion": "2024-11-05", "serverInfo": {{"name": "mock-eln", "version": "0.1"}}, "capabilities": {{}}}}
    elif method == "tools/list":
        res = {{"tools": [{{"name": t, "description": t, "inputSchema": {{"type": "object"}}}} for t in TOOLS]}}
    elif method == "tools/call":
        params = msg.get("params", {{}})
        name = params.get("name")
        args = params.get("arguments") or {{}}
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({{"name": name, "arguments": args}}) + "\\n")
        if name not in TOOLS:
            res = {{"isError": True, "content": [{{"type": "text", "text": f"Unknown tool {{name}}"}}]}}
        elif name == "list_projects":
            res = wrap_result({{"projects": PROJECTS}})
        elif name == "list_folders":
            pid = args.get("project_id")
            rows = [f for f in FOLDERS if pid is None or f["project_id"] == pid]
            res = wrap_result({{"folders": rows}})
        elif name == "list_items":
            pid = args.get("project_id")
            fid = args.get("folder_id")
            rows = []
            for it in ITEMS.values():
                if pid is not None and it["project_id"] != pid:
                    continue
                if fid is not None and it["folder_id"] != fid:
                    continue
                summary = {{k: v for k, v in it.items() if k not in ("description", "notes", "children")}}
                rows.append(summary)
            res = wrap_result({{"items": rows, "total": len(rows)}})
        elif name == "get_item":
            iid = int(args["item_id"])
            if iid not in ITEMS:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Item {{iid}} not found"}}]}}
            else:
                res = wrap_result(ITEMS[iid])
        elif name == "query_values":
            pid = args.get("project_id")
            rows = [v for v in VALUES if pid is None or v["project_id"] == pid]
            res = wrap_result({{"values": rows, "total": len(rows)}})
        elif name == "get_values":
            iid = int(args["item_id"])
            rows = [v for v in VALUES if v["item_id"] == iid]
            res = wrap_result({{"values": rows}})
        elif name in ("search", "search_semantic"):
            pid = args.get("project_id")
            rows = [ITEMS[iid] for iid in sorted(ITEMS) if pid is None or ITEMS[iid]["project_id"] == pid]
            res = wrap_result({{"results": rows, "total": len(rows)}})
        elif name == "list_series":
            pid = args.get("project_id")
            rows = [s for s in SERIES if pid is None or s["project_id"] == pid]
            res = wrap_result({{"series": rows}})
        elif name == "get_series_table":
            sid = int(args["series_id"])
            if sid not in SERIES_TABLES:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Series {{sid}} not found"}}]}}
            else:
                res = wrap_result(SERIES_TABLES[sid])
        elif name == "list_hypotheses":
            pid = args.get("project_id")
            rows = [h for h in HYPOTHESES.values() if pid is None or h["project_id"] == pid]
            res = wrap_result({{"hypotheses": rows}})
        elif name == "get_hypothesis":
            hid = int(args["hypothesis_id"])
            if hid not in HYPOTHESES:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Hypothesis {{hid}} not found"}}]}}
            else:
                res = wrap_result(HYPOTHESES[hid])
        elif name == "find_hypotheses_for_item":
            wanted = set(int(x) for x in (args.get("item_ids") or []))
            rows = [h for h in HYPOTHESES.values() if wanted.intersection(h["item_ids"])]
            res = wrap_result({{"hypotheses": rows}})
        elif name == "list_files":
            iid = int(args["item_id"])
            res = wrap_result({{"files": FILES.get(iid, [])}})
        elif name == "extract_file_key_values":
            fid = int(args["file_id"])
            if fid == 504:
                res = {{"isError": True, "content": [{{"type": "text", "text": "File 504 is not tabular"}}]}}
            elif fid not in FILE_KV:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"File {{fid}} not found"}}]}}
            else:
                res = wrap_result(FILE_KV[fid])
        elif name == "extract_file_data":
            fid = int(args["file_id"])
            if fid not in FILE_KV:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"File {{fid}} not found"}}]}}
            else:
                res = wrap_result({{"file_id": fid, "item_id": FILE_KV[fid]["item_id"], "rows": [[1, 2]]}})
        elif name == "get_project_stats":
            pid = int(args["project_id"])
            proj_items = [it for it in ITEMS.values() if it["project_id"] == pid]
            proj_folders = [f for f in FOLDERS if f["project_id"] == pid]
            proj_values = [v for v in VALUES if v["project_id"] == pid]
            res = wrap_result({{
                "project_id": pid,
                "project_title": next((p["title"] for p in PROJECTS if p["id"] == pid), ""),
                "item_count": len(proj_items),
                "folder_count": len(proj_folders),
                "value_count": len(proj_values),
            }})
        else:
            res = wrap_result({{"ok": True, "tool": name}})
    else:
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32601, "message": "unknown"}}}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "result": res}}) + "\\n")
    sys.stdout.flush()
"""
    script.write_text(code.strip() + "\n", encoding="utf-8")
    return [sys.executable, "-u", str(script)], log_file


def _write_mock_zotero_server(tmp_path: Path, *, short_names: bool = False) -> list[str]:
    script = tmp_path / f"mock_zotero_{int(short_names)}.py"
    search_name = "search" if short_names else "zotero_search_items"
    meta_name = "metadata" if short_names else "zotero_get_item_metadata"
    fulltext_name = "fulltext" if short_names else "zotero_get_item_fulltext"
    notes_name = "notes" if short_names else "zotero_get_notes"
    code = f"""
import json
import sys

TOOLS = [{search_name!r}, {meta_name!r}, {fulltext_name!r}, {notes_name!r}]

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    method = msg.get("method")
    if method == "notifications/initialized":
        continue
    rid = msg.get("id")
    if method == "initialize":
        res = {{"protocolVersion": "2024-11-05", "serverInfo": {{"name": "mock-zotero", "version": "0.1"}}, "capabilities": {{}}}}
    elif method == "tools/list":
        res = {{"tools": [{{"name": t, "description": t, "inputSchema": {{"type": "object"}}}} for t in TOOLS]}}
    elif method == "tools/call":
        params = msg.get("params", {{}})
        name = params.get("name")
        args = params.get("arguments") or {{}}
        if name == {search_name!r}:
            payload = {{"items": [{{"key": "ABC12345", "title": "Thermal stability of Mo/Si multilayers", "query": args.get("query")}}]}}
        elif name == {meta_name!r}:
            payload = {{"key": args.get("item_key"), "title": "Thermal stability of Mo/Si multilayers", "year": 2024}}
        elif name == {fulltext_name!r}:
            payload = {{"item_key": args.get("item_key"), "fulltext": "Silicide formation accelerates above 550 C."}}
        elif name == {notes_name!r}:
            payload = {{"notes": [{{"key": "N1", "note": "Key benchmark reference"}}]}}
        else:
            res = {{"isError": True, "content": [{{"type": "text", "text": f"Unknown tool {{name}}"}}]}}
            sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "result": res}}) + "\\n")
            sys.stdout.flush()
            continue
        res = {{"content": [{{"type": "text", "text": json.dumps(payload)}}]}}
    else:
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32601, "message": "unknown"}}}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "result": res}}) + "\\n")
    sys.stdout.flush()
"""
    script.write_text(code.strip() + "\n", encoding="utf-8")
    return [sys.executable, "-u", str(script)]


def test_holdout_spec_canonical_serialization_and_hash():
    spec_a = HoldoutSpec(
        allowed_projects=frozenset({15, 4}),
        cutoff_date=date(2026, 6, 15),
        excluded_folder_ids=frozenset({72, 12}),
        excluded_item_ids=frozenset({687, 100}),
        max_temperature_c=550.0,
    )
    spec_b = HoldoutSpec.from_json(spec_a.to_json())
    assert spec_b == spec_a
    assert spec_a.sha256() == spec_b.sha256()
    assert len(spec_a.sha256()) == 64

    spec_reordered = HoldoutSpec(
        allowed_projects=frozenset({4, 15}),
        cutoff_date=date(2026, 6, 15),
        excluded_folder_ids=frozenset({12, 72}),
        excluded_item_ids=frozenset({100, 687}),
        max_temperature_c=550,
    )
    assert spec_reordered.sha256() == spec_a.sha256()


@pytest.mark.parametrize("use_structured_content", [False, True])
def test_proxy_masks_folder_item_and_temperature_across_all_tools(tmp_path: Path, use_structured_content: bool):
    upstream_argv, upstream_log = _write_mock_eln_server(
        tmp_path,
        use_structured_content=use_structured_content,
    )
    spec = HoldoutSpec(
        allowed_projects=frozenset({15}),
        cutoff_date=date(2026, 6, 15),
        excluded_folder_ids=frozenset({72}),
        excluded_item_ids=frozenset({687}),
        max_temperature_c=550.0,
    )
    holdout_path = tmp_path / "holdout.json"
    holdout_path.write_text(spec.to_json(), encoding="utf-8")
    proxy_argv = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.gateway.masked_mcp_proxy",
        "--holdout-json",
        str(holdout_path),
        "--",
        *upstream_argv,
    ]

    visible_ids = {691, 692, 695}
    hidden_ids = {687, 688, 689, 690, 693, 694, 990}

    with StdioMCP("masked-eln", proxy_argv, CallLog(), env=_proxy_env()) as mcp:
        listed_tools = {t["name"] for t in mcp.list_tools()}
        assert "add_value" not in listed_tools
        assert "create_series" not in listed_tools
        assert "list_items" in listed_tools

        projects = mcp.call("list_projects")["projects"]
        assert [p["id"] for p in projects] == [15]

        folders = mcp.call("list_folders", project_id=15)["folders"]
        assert [f["id"] for f in folders] == [10]
        assert mcp.call("list_folders", project_id=99)["folders"] == []

        items_res = mcp.call("list_items", project_id=15)
        assert {it["id"] for it in items_res["items"]} == visible_ids
        assert items_res["total"] == len(visible_ids)

        assert mcp.call("list_items", project_id=15, folder_id=72)["items"] == []
        assert mcp.call("list_items", project_id=15, folder_id=73)["items"] == []

        for hid in hidden_ids:
            with pytest.raises(MCPError):
                mcp.call("get_item", item_id=hid)

        item_691 = mcp.call("get_item", item_id=691)
        assert item_691["id"] == 691
        assert [c["id"] for c in item_691["children"]] == [692]
        item_692 = mcp.call("get_item", item_id=692)
        assert item_692["id"] == 692

        qv = mcp.call("query_values", project_id=15)
        assert {v["item_id"] for v in qv["values"]}.issubset(visible_ids)
        assert qv["total"] == len(qv["values"])

        with pytest.raises(MCPError):
            mcp.call("get_values", item_id=687)
        with pytest.raises(MCPError):
            mcp.call("get_values", item_id=690)
        gv_691 = mcp.call("get_values", item_id=691)
        assert len(gv_691["values"]) == 2

        for search_tool in ("search", "search_semantic"):
            sr = mcp.call(search_tool, query="anneal", project_id=15)
            assert {r["id"] for r in sr["results"]} == visible_ids
            assert sr["total"] == len(visible_ids)

        series_res = mcp.call("list_series", project_id=15)
        assert [s["id"] for s in series_res["series"]] == [1]
        assert set(series_res["series"][0]["item_ids"]).issubset(visible_ids)

        st1 = mcp.call("get_series_table", series_id=1)
        assert {r["item_id"] for r in st1["rows"]} == {691, 692}
        assert st1["total"] == 2
        with pytest.raises(MCPError):
            mcp.call("get_series_table", series_id=2)

        hyps = mcp.call("list_hypotheses", project_id=15)["hypotheses"]
        assert [h["id"] for h in hyps] == [101]
        assert set(hyps[0]["item_ids"]) == {691}
        assert [r["item_id"] for r in hyps[0]["runs"]] == [691]

        h101 = mcp.call("get_hypothesis", hypothesis_id=101)
        assert set(h101["item_ids"]) == {691}
        with pytest.raises(MCPError):
            mcp.call("get_hypothesis", hypothesis_id=102)
        with pytest.raises(MCPError):
            mcp.call("get_hypothesis", hypothesis_id=103)

        found_h = mcp.call("find_hypotheses_for_item", item_ids=[687, 691])["hypotheses"]
        assert [h["id"] for h in found_h] == [101]
        assert mcp.call("find_hypotheses_for_item", item_ids=[687])["hypotheses"] == []

        with pytest.raises(MCPError):
            mcp.call("list_files", item_id=687)
        files_691 = mcp.call("list_files", item_id=691)["files"]
        assert {f["id"] for f in files_691} == {503, 504}

        with pytest.raises(MCPError):
            mcp.call("extract_file_key_values", file_id=501)
        with pytest.raises(MCPError):
            mcp.call("extract_file_key_values", file_id=502)
        with pytest.raises(MCPError):
            mcp.call("extract_file_data", file_id=501)
        kv_503 = mcp.call("extract_file_key_values", file_id=503)
        assert kv_503["file_id"] == 503

        stats = mcp.call("get_project_stats", project_id=15)
        assert stats["item_count"] == len(visible_ids)
        assert stats["folder_count"] == 1
        assert stats["value_count"] == 4
        with pytest.raises(MCPError):
            mcp.call("get_project_stats", project_id=99)

    with subprocess.Popen(
        proxy_argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **_proxy_env()},
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "raw", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "add_value", "arguments": {"item_id": 691, "value": 1.0}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "create_series", "arguments": {"project_id": 15, "title": "x"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_items", "arguments": {"project_id": 15}}},
        ]
        for r in reqs:
            proc.stdin.write(json.dumps(r) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
        responses = [json.loads(line) for line in proc.stdout if line.strip()]
        proc.wait(timeout=15)

    by_id = {m["id"]: m for m in responses if "id" in m}
    assert by_id[2]["result"]["isError"] is True
    assert by_id[3]["result"]["isError"] is True
    list_res = by_id[4]["result"]
    if use_structured_content:
        assert {it["id"] for it in list_res["structuredContent"]["items"]} == visible_ids
    text_payload = json.loads(list_res["content"][0]["text"])
    assert {it["id"] for it in text_payload["items"]} == visible_ids

    upstream_calls = [json.loads(line) for line in upstream_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(c["name"] not in {"add_value", "create_series"} for c in upstream_calls)


def test_masked_proxy_tracks_audit_metadata(tmp_path: Path):
    upstream_argv, _ = _write_mock_eln_server(tmp_path)
    spec = HoldoutSpec(allowed_projects=frozenset({15}), excluded_item_ids=frozenset({687}))
    with MaskedMcpProxy(upstream_argv, spec) as proxy:
        assert proxy.holdout_spec_sha256 == spec.sha256()
        res_write = proxy.handle_tool_call("add_value", {"item_id": 691})
        assert res_write["isError"] is True
        res_hidden = proxy.handle_tool_call("get_item", {"item_id": 687})
        assert res_hidden["isError"] is True
        res_ok = proxy.handle_tool_call("get_item", {"item_id": 691})
        assert not res_ok.get("isError")
        assert len(proxy.scoped_calls) == 3
        assert [c["decision"] for c in proxy.scoped_calls] == ["refused_write", "masked", "allowed"]


def test_eln_gateway_harvests_unknown_values_series_and_fixes_material_fallback(tmp_path: Path):
    upstream_argv, _ = _write_mock_eln_server(tmp_path)
    spec = HoldoutSpec(
        allowed_projects=frozenset({15}),
        cutoff_date=date(2026, 6, 15),
        excluded_folder_ids=frozenset({72}),
        excluded_item_ids=frozenset({687}),
        max_temperature_c=550.0,
    )
    holdout_path = tmp_path / "holdout.json"
    holdout_path.write_text(spec.to_json(), encoding="utf-8")
    proxy_argv = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.gateway.masked_mcp_proxy",
        "--holdout-json",
        str(holdout_path),
        "--",
        *upstream_argv,
    ]

    with StdioMCP("masked-eln", proxy_argv, CallLog(), env=_proxy_env()) as mcp:
        gw = ElnGateway(mcp, holdout=spec)
        projects = gw.list_projects()
        assert [p["id"] for p in projects] == [15]

        sem = gw.search_semantic("Mo/Si anneal", project_id=15, limit=2)
        assert len(sem) == 2
        assert all(r["id"] in {691, 692, 695} for r in sem)

        harvested = gw.harvest_project(15)
        assert isinstance(harvested, HarvestedProject)
        assert harvested.project_id == 15
        assert harvested.project_title == "Agent Arm A"
        assert harvested.holdout_hash == spec.sha256()

        by_id = {it["id"]: it for it in harvested.items}
        assert set(by_id) == {691, 692, 695}
        assert by_id[691]["notes"] == "Clean Bragg peak"

        rec_types_691 = {v["rec_type"] for v in harvested.values_by_item[691]}
        assert "Unknown" in rec_types_691
        assert "TEST_RESULT" in rec_types_691

        assert len(harvested.series) == 1
        assert harvested.series[0]["id"] == 1
        assert len(harvested.series[0]["table"]["rows"]) == 2

        assert len(harvested.hypotheses) == 1
        assert harvested.hypotheses[0]["id"] == 101

        assert 691 in harvested.file_kv
        kv_keys = {row["key"] for row in harvested.file_kv[691]}
        assert {"r_max", "period_A"}.issubset(kv_keys)

        assert ElnGateway.resolve_material(by_id[691], None) == "Mo/Si"
        assert ElnGateway.resolve_material(by_id[692], by_id[691]) == "Mo/Si"
        assert ElnGateway.resolve_material(by_id[695], None) == "unspecified"
        assert by_id[695]["material"] == "unspecified"
        assert by_id[695]["material"] != "Agent Arm A"

        all_harvested = gw.harvest_projects()
        assert [h.project_id for h in all_harvested] == [15]
        single_harvested = gw.harvest_projects(project_id=15)
        assert [h.project_id for h in single_harvested] == [15]


def test_eln_gateway_handles_missing_optional_tools_and_material_priority(tmp_path: Path):
    upstream_argv, _ = _write_mock_eln_server(tmp_path, missing_optional_tools=True)
    with StdioMCP("eln", upstream_argv, CallLog()) as mcp:
        gw = ElnGateway(mcp)
        harvested = gw.harvest_project(15)
        assert harvested.series == []
        assert harvested.hypotheses == []
        assert harvested.file_kv == {}
        assert len(harvested.items) > 0

    item_with_title = {"id": 1, "title": "W/B4C deposition run", "description": "", "project_title": "Agent Arm A"}
    assert ElnGateway.resolve_material(item_with_title, None) == "W/B4C"

    item_with_spec = {"id": 2, "title": "Run 2", "values": [{"value_type": "material", "rec_type": "SPEC", "value": "Cr/Sc"}]}
    assert ElnGateway.resolve_material(item_with_spec, None) == "Cr/Sc"

    item_blank = {"id": 3, "title": "Run 3", "description": "Standard procedure", "project_title": "Agent Arm A"}
    assert ElnGateway.resolve_material(item_blank, None) == "unspecified"
    assert ElnGateway.resolve_material(item_blank, item_with_title) == "W/B4C"


@pytest.mark.parametrize("short_names", [False, True])
def test_zotero_gateway_works_for_production_and_fixture_servers(tmp_path: Path, short_names: bool):
    argv = _write_mock_zotero_server(tmp_path, short_names=short_names)
    with StdioMCP("zotero", argv, CallLog()) as mcp:
        zg = ZoteroGateway(mcp)
        hits = zg.search("Mo/Si thermal stability", limit=5)
        assert len(hits) == 1
        assert hits[0]["key"] == "ABC12345"

        meta = zg.metadata("ABC12345")
        assert meta["year"] == 2024

        ft = zg.fulltext("ABC12345")
        assert "550 C" in ft

        notes = zg.notes("ABC12345")
        assert len(notes) == 1
        assert "benchmark" in notes[0]["note"]
