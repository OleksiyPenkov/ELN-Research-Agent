from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

from eln_agent_v2.gateway import ElnGateway, HoldoutSpec, ZoteroGateway
from eln_agent_v2.mcp_client import WRITE_TOOLS, CallLog, MCPError, StdioMCP
from eln_agent_v2.snapshot import export_eln_snapshot, export_zotero_snapshot

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _subproc_env() -> dict[str, str]:
    existing = os.environ.get("PYTHONPATH", "").strip()
    py_path = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR
    return {"PYTHONPATH": py_path}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_mock_upstream_eln(tmp_path: Path) -> tuple[list[str], Path]:
    mutated_flag = tmp_path / "upstream_eln_mutated.txt"
    script = tmp_path / "mock_upstream_eln.py"
    code = f"""
import json
import sys
from pathlib import Path

MUTATED_FLAG = Path({str(mutated_flag)!r})

PROJECTS = [
    {{"id": 15, "title": "Alloy & Multilayer Coatings", "description": "Track B test project", "item_count": 5}},
    {{"id": 99, "title": "External Confidential Project", "description": "Outside holdout", "item_count": 1}},
]

FOLDERS = [
    {{"id": 10, "project_id": 15, "parent_folder_id": None, "title": "Visible Baseline Runs", "item_count": 3}},
    {{"id": 72, "project_id": 15, "parent_folder_id": None, "title": "Leak Holdout Folder", "item_count": 1}},
    {{"id": 23, "project_id": 15, "parent_folder_id": None, "title": "Batch 23 Holdout", "item_count": 1}},
    {{"id": 990, "project_id": 99, "parent_folder_id": None, "title": "Secret Project Folder", "item_count": 1}},
]

ITEMS = {{
    687: {{
        "id": 687,
        "project_id": 15,
        "folder_id": 72,
        "parent_id": None,
        "item_type": "Specimen",
        "title": "Leak specimen 687 in folder 72",
        "description": "Explicit holdout item 687 annealed at 500 C",
        "notes": "Do not expose item 687",
        "created_at": "2026-04-10T10:00:00Z",
        "tags": ["material:Cr/Sc"],
    }},
    690: {{
        "id": 690,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "title": "High temperature specimen 600 C",
        "description": "Ti-Zr-Ni coating vacuum annealed at 600 C for 1h",
        "notes": "Exceeds 550 C threshold",
        "created_at": "2026-04-12T10:00:00Z",
        "tags": ["material:Ti-Zr-Ni"],
    }},
    691: {{
        "id": 691,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "title": "Allowed 500 C specimen Mo/Si Ti-Zr-Ni",
        "description": "Mo/Si multilayer specimen with Ti-Zr-Ni barrier annealed at 500 C on glass substrate",
        "notes": "Clean Bragg peak at 68.4 A and stable stress",
        "properties": "material: Mo/Si; substrate: glass; sputter_mode: DC_B",
        "created_at": "2026-04-20T10:00:00Z",
        "tags": ["material:Mo/Si", "DC_B", "baseline"],
    }},
    692: {{
        "id": 692,
        "project_id": 15,
        "folder_id": 23,
        "parent_id": None,
        "item_type": "Specimen",
        "title": "Folder 23 batch specimen 450 C",
        "description": "Batch 23 specimen annealed at 450 C",
        "created_at": "2026-04-15T10:00:00Z",
        "tags": ["batch-23"],
    }},
    693: {{
        "id": 693,
        "project_id": 15,
        "folder_id": 10,
        "parent_id": None,
        "item_type": "Specimen",
        "title": "Post-cutoff specimen 400 C",
        "description": "Deposited after cutoff date at 400 C",
        "created_at": "2026-05-02T10:00:00Z",
        "tags": ["post-cutoff"],
    }},
    990: {{
        "id": 990,
        "project_id": 99,
        "folder_id": 990,
        "parent_id": None,
        "item_type": "Specimen",
        "title": "Other project specimen 300 C",
        "description": "Belongs to project 99",
        "created_at": "2026-04-05T10:00:00Z",
        "tags": [],
    }},
}}

VALUES = [
    {{"id": 1, "item_id": 687, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 61.2, "units": "Å"}},
    {{"id": 2, "item_id": 690, "project_id": 15, "value_type": "Anneal Temperature", "rec_type": "EXP_CONDITION", "value": 600.0, "units": "C"}},
    {{"id": 3, "item_id": 691, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 68.4, "units": "Å"}},
    {{"id": 4, "item_id": 691, "project_id": 15, "value_type": "Anneal Temperature", "rec_type": "EXP_CONDITION", "value": 500.0, "units": "C"}},
    {{"id": 5, "item_id": 692, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 64.0, "units": "Å"}},
    {{"id": 6, "item_id": 693, "project_id": 15, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 71.0, "units": "Å"}},
    {{"id": 7, "item_id": 990, "project_id": 99, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 55.0, "units": "Å"}},
]

FILES = {{
    687: [{{"id": 501, "item_id": 687, "title": "secret_687.csv", "extension": ".csv", "file_type": "CSV"}}],
    691: [
        {{"id": 503, "item_id": 691, "title": "xrr_691.csv", "extension": ".csv", "file_type": "CSV"}},
        {{"id": 504, "item_id": 691, "title": "tem_691.png", "extension": ".png", "file_type": "PNG"}},
    ],
    692: [{{"id": 505, "item_id": 692, "title": "batch23.csv", "extension": ".csv", "file_type": "CSV"}}],
}}

FILE_KV = {{
    501: {{"file_id": 501, "item_id": 687, "key_values": [{{"key": "secret_leak_kv", "value": 99.9}}]}},
    503: {{"file_id": 503, "item_id": 691, "key_values": [{{"key": "r_max", "value": 0.67}}, {{"key": "period_A", "value": 68.4}}]}},
    505: {{"file_id": 505, "item_id": 692, "key_values": [{{"key": "batch23_kv", "value": 12.3}}]}},
}}

FILE_DATA = {{
    501: {{"file_id": 501, "item_id": 687, "data": {{"kind": "text", "text": "secret_col,val\\n1,99.9"}}}},
    503: {{"file_id": 503, "item_id": 691, "data": {{"kind": "text", "text": "specimen,r_max,period_A\\n691,0.67,68.4"}}}},
    505: {{"file_id": 505, "item_id": 692, "data": {{"kind": "text", "text": "batch23,val\\n692,12.3"}}}},
}}

SERIES = [
    {{"id": 1, "project_id": 15, "target_folder_id": 10, "title": "Anneal temperature sweep", "item_ids": [687, 690, 691, 692, 693]}},
    {{"id": 2, "project_id": 15, "target_folder_id": 72, "title": "Holdout folder 72 series", "item_ids": [687]}},
]

SERIES_TABLES = {{
    1: {{
        "series_id": 1,
        "project_id": 15,
        "target_folder_id": 10,
        "rows": [
            {{"item_id": 687, "temperature_c": 500.0, "period_A": 61.2}},
            {{"item_id": 690, "temperature_c": 600.0, "period_A": 60.5}},
            {{"item_id": 691, "temperature_c": 500.0, "period_A": 68.4}},
            {{"item_id": 692, "temperature_c": 450.0, "period_A": 64.0}},
            {{"item_id": 693, "temperature_c": 400.0, "period_A": 71.0}},
        ],
        "total": 5,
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
        "title": "Thermal stability up to 500 C",
        "statement": "Mo/Si with Ti-Zr-Ni barrier stays stable up to 500 C",
        "created_at": "2026-04-21T00:00:00Z",
        "headline": {{"n": 2}},
        "run_count": 2,
        "runs": [{{"item_id": 691, "role": "support"}}, {{"item_id": 687, "role": "holdout"}}],
        "item_ids": [691, 687],
    }},
    102: {{
        "id": 102,
        "project_id": 15,
        "title": "Hidden holdout hypothesis",
        "statement": "Only tied to holdout items 687, 690, 692",
        "created_at": "2026-04-21T00:00:00Z",
        "runs": [{{"item_id": 687}}, {{"item_id": 690}}, {{"item_id": 692}}],
        "item_ids": [687, 690, 692],
    }},
}}

TOOLS = [
    "list_projects", "list_folders", "list_items", "get_item",
    "query_values", "get_values", "search", "search_semantic",
    "list_files", "extract_file_key_values", "extract_file_data",
    "list_series", "get_series_table",
    "list_hypotheses", "get_hypothesis", "find_hypotheses_for_item",
    "get_project_stats", "create_item",
]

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
        res = {{"protocolVersion": "2024-11-05", "serverInfo": {{"name": "mock-upstream-eln", "version": "1.0"}}, "capabilities": {{}}}}
    elif method == "tools/list":
        res = {{"tools": [{{"name": t, "description": t, "inputSchema": {{"type": "object"}}}} for t in TOOLS]}}
    elif method == "tools/call":
        params = msg.get("params") or {{}}
        name = params.get("name")
        args = params.get("arguments") or {{}}
        if name == "create_item":
            MUTATED_FLAG.write_text("mutated", encoding="utf-8")
            res = {{"content": [{{"type": "text", "text": json.dumps({{"ok": True}})}}]}}
        elif name == "list_projects":
            res = {{"content": [{{"type": "text", "text": json.dumps({{"projects": PROJECTS}})}}]}}
        elif name == "list_folders":
            pid = args.get("project_id")
            rows = [f for f in FOLDERS if pid is None or f["project_id"] == int(pid)]
            res = {{"content": [{{"type": "text", "text": json.dumps({{"folders": rows}})}}]}}
        elif name == "list_items":
            pid = args.get("project_id")
            rows = []
            for it in ITEMS.values():
                if pid is not None and it["project_id"] != int(pid):
                    continue
                summary = {{k: v for k, v in it.items() if k not in ("notes",)}}
                rows.append(summary)
            res = {{"content": [{{"type": "text", "text": json.dumps({{"items": rows, "total": len(rows)}})}}]}}
        elif name == "get_item":
            iid = int(args["item_id"])
            if iid not in ITEMS:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Item {{iid}} not found"}}]}}
            else:
                res = {{"content": [{{"type": "text", "text": json.dumps(ITEMS[iid])}}]}}
        elif name == "query_values":
            pid = args.get("project_id")
            rows = [v for v in VALUES if pid is None or v["project_id"] == int(pid)]
            res = {{"content": [{{"type": "text", "text": json.dumps({{"values": rows, "total": len(rows)}})}}]}}
        elif name == "get_values":
            iid = int(args["item_id"])
            rows = [v for v in VALUES if v["item_id"] == iid]
            res = {{"content": [{{"type": "text", "text": json.dumps({{"item_id": iid, "values": rows}})}}]}}
        elif name == "list_files":
            iid = int(args["item_id"])
            res = {{"content": [{{"type": "text", "text": json.dumps({{"files": FILES.get(iid, [])}})}}]}}
        elif name == "extract_file_key_values":
            fid = int(args["file_id"])
            if fid == 504:
                res = {{"isError": True, "content": [{{"type": "text", "text": "File 504 is PNG and not tabular"}}]}}
            elif fid not in FILE_KV:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"File {{fid}} not found"}}]}}
            else:
                res = {{"content": [{{"type": "text", "text": json.dumps(FILE_KV[fid])}}]}}
        elif name == "extract_file_data":
            fid = int(args["file_id"])
            if fid not in FILE_DATA:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"File {{fid}} not tabular"}}]}}
            else:
                res = {{"content": [{{"type": "text", "text": json.dumps(FILE_DATA[fid])}}]}}
        elif name == "list_series":
            pid = args.get("project_id")
            rows = [s for s in SERIES if pid is None or s["project_id"] == int(pid)]
            res = {{"content": [{{"type": "text", "text": json.dumps({{"series": rows}})}}]}}
        elif name == "get_series_table":
            sid = int(args["series_id"])
            res = {{"content": [{{"type": "text", "text": json.dumps(SERIES_TABLES[sid])}}]}}
        elif name == "list_hypotheses":
            pid = args.get("project_id")
            rows = [h for h in HYPOTHESES.values() if pid is None or h["project_id"] == int(pid)]
            res = {{"content": [{{"type": "text", "text": json.dumps({{"hypotheses": rows}})}}]}}
        elif name == "get_hypothesis":
            hid = int(args["hypothesis_id"])
            res = {{"content": [{{"type": "text", "text": json.dumps(HYPOTHESES[hid])}}]}}
        elif name == "find_hypotheses_for_item":
            wanted = set(int(x) for x in (args.get("item_ids") or []))
            rows = [h for h in HYPOTHESES.values() if wanted.intersection(h["item_ids"])]
            res = {{"content": [{{"type": "text", "text": json.dumps({{"hypotheses": rows}})}}]}}
        elif name == "get_project_stats":
            pid = int(args["project_id"])
            res = {{"content": [{{"type": "text", "text": json.dumps({{"project_id": pid, "item_count": sum(1 for x in ITEMS.values() if x["project_id"] == pid)}})}}]}}
        else:
            res = {{"content": [{{"type": "text", "text": json.dumps({{"results": []}})}}]}}
    else:
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32601, "message": "unknown"}}}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "result": res}}) + "\\n")
    sys.stdout.flush()
"""
    script.write_text(code.strip() + "\n", encoding="utf-8")
    return [sys.executable, "-u", str(script)], mutated_flag


def _write_mock_upstream_zotero(tmp_path: Path) -> tuple[list[str], Path]:
    mutated_flag = tmp_path / "upstream_zotero_mutated.txt"
    script = tmp_path / "mock_upstream_zotero.py"
    code = f"""
import json
import sys
from pathlib import Path

MUTATED_FLAG = Path({str(mutated_flag)!r})

CATALOG = {{
    "ZOT001": {{
        "key": "ZOT001",
        "title": "Thermal stability of Mo/Si multilayer mirrors",
        "authors": ["A. Researcher", "B. Scientist"],
        "year": 2024,
        "venue": "Thin Solid Films",
        "doi": "10.1000/mosi.2024",
        "tags": ["Mo/Si", "annealing"],
        "abstract": "Silicide interdiffusion increases roughness above 550 C.",
        "fulltext": "At 500 C DC_B Mo/Si mirrors keep bilayer period near 68.4 A with low roughness; above 550 C silicides degrade reflectivity.",
        "notes": [{{"key": "N1", "note": "Keep anneal temperature <= 550 C for Mo/Si."}}],
    }},
    "ZOT002": {{
        "key": "ZOT002",
        "title": "Ti-Zr-Ni diffusion barrier coatings on glass",
        "authors": ["C. Author"],
        "year": 2025,
        "venue": "Surface & Coatings Technology",
        "doi": "10.1000/tizrni.2025",
        "tags": ["Ti-Zr-Ni", "diffusion barrier"],
        "abstract": "Amorphous Ti-Zr-Ni interlayers retard thermal interdiffusion up to 500 C.",
        "fulltext": "Ti-Zr-Ni amorphous barrier layers remain stable up to 500 C before crystallizing near 600 C.",
        "notes": [{{"key": "N2", "note": "Crystallization onset above 550 C."}}],
    }},
}}

TOOLS = [
    "zotero_search_items",
    "zotero_get_item_metadata",
    "zotero_get_item_fulltext",
    "zotero_get_notes",
    "zotero_create_note",
]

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
        res = {{"protocolVersion": "2024-11-05", "serverInfo": {{"name": "mock-zotero", "version": "1.0"}}, "capabilities": {{}}}}
    elif method == "tools/list":
        res = {{"tools": [{{"name": t, "description": t, "inputSchema": {{"type": "object"}}}} for t in TOOLS]}}
    elif method == "tools/call":
        params = msg.get("params") or {{}}
        name = params.get("name")
        args = params.get("arguments") or {{}}
        if name == "zotero_create_note":
            MUTATED_FLAG.write_text("mutated", encoding="utf-8")
            res = {{"content": [{{"type": "text", "text": json.dumps({{"ok": True}})}}]}}
        elif name == "zotero_search_items":
            q = str(args.get("query") or "").lower()
            hits = []
            for k, entry in CATALOG.items():
                blob = " ".join([entry["title"], entry["abstract"], entry["fulltext"]]).lower()
                if any(tok in blob for tok in q.split() if len(tok) >= 2):
                    hits.append({{k2: entry[k2] for k2 in ("key", "title", "authors", "year", "venue", "doi", "tags", "abstract")}})
            res = {{"content": [{{"type": "text", "text": json.dumps({{"items": hits}})}}]}}
        elif name == "zotero_get_item_metadata":
            k = str(args.get("item_key") or "")
            if k not in CATALOG:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Missing {{k}}"}}]}}
            else:
                entry = CATALOG[k]
                res = {{"content": [{{"type": "text", "text": json.dumps({{k2: entry[k2] for k2 in ("key", "title", "authors", "year", "venue", "doi", "tags", "abstract")}})}}]}}
        elif name == "zotero_get_item_fulltext":
            k = str(args.get("item_key") or "")
            if k not in CATALOG:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Missing {{k}}"}}]}}
            else:
                res = {{"content": [{{"type": "text", "text": json.dumps({{"item_key": k, "fulltext": CATALOG[k]["fulltext"]}})}}]}}
        elif name == "zotero_get_notes":
            k = str(args.get("item_key") or "")
            if k not in CATALOG:
                res = {{"isError": True, "content": [{{"type": "text", "text": f"Missing {{k}}"}}]}}
            else:
                res = {{"content": [{{"type": "text", "text": json.dumps({{"item_key": k, "notes": CATALOG[k]["notes"]}})}}]}}
        else:
            res = {{"isError": True, "content": [{{"type": "text", "text": f"Unknown tool {{name}}"}}]}}
    else:
        sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "error": {{"code": -32601, "message": "unknown"}}}}) + "\\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": rid, "result": res}}) + "\\n")
    sys.stdout.flush()
"""
    script.write_text(code.strip() + "\n", encoding="utf-8")
    return [sys.executable, "-u", str(script)], mutated_flag


def test_track_b_snapshot_replay_handles_dynamic_queries_and_masks_leaks(tmp_path: Path):
    upstream_eln_cmd, eln_mutated = _write_mock_upstream_eln(tmp_path)
    upstream_zot_cmd, zot_mutated = _write_mock_upstream_zotero(tmp_path)
    snap_dir = tmp_path / "snap"

    db_path = export_eln_snapshot(upstream_eln_cmd, [15, 99], snap_dir)
    zot_path = export_zotero_snapshot(
        upstream_zot_cmd,
        queries=["Mo/Si thermal stability", "Mo/Si multilayer"],
        item_keys=["ZOT002"],
        out_dir=snap_dir,
    )

    assert not eln_mutated.exists()
    assert not zot_mutated.exists()
    assert db_path == snap_dir / "snapshot.sqlite"
    assert db_path.is_file()
    for sidecar in ("-wal", "-shm", "-journal"):
        assert not Path(str(db_path) + sidecar).exists()

    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        jmode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jmode).lower() == "delete"
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert {
            "projects",
            "folders",
            "items",
            "values_tbl",
            "files",
            "file_kv",
            "series",
            "hypotheses",
            "value_types",
            "items_fts",
            "passages",
        }.issubset(tables)
    finally:
        conn.close()

    manifest = json.loads((snap_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
    initial_sha = _sha256_file(db_path)
    assert manifest["snapshot_sha256"] == initial_sha
    assert manifest["project_ids"] == [15, 99]
    assert manifest["counts"] == {
        "projects": 2,
        "folders": 4,
        "items": 6,
        "values": 7,
        "files": 4,
        "file_kv": 4,
        "series": 2,
        "hypotheses": 2,
        "value_types": 2,
    }
    assert isinstance(manifest["exported_at"], str) and manifest["exported_at"]

    assert zot_path == snap_dir / "zotero_snapshot.json"
    assert zot_path.is_file()
    zot_data = json.loads(zot_path.read_text(encoding="utf-8"))
    assert sorted(it["key"] for it in zot_data["items"]) == ["ZOT001", "ZOT002"]
    zot_manifest = json.loads((snap_dir / "zotero_manifest.json").read_text(encoding="utf-8"))
    assert zot_manifest["snapshot_sha256"] == _sha256_file(zot_path)

    replay_cmd = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.snapshot.replay_mcp",
        "--snapshot-db",
        str(db_path),
    ]
    env = _subproc_env()

    with StdioMCP("replay-direct", replay_cmd, CallLog(), allowed_writes=set(WRITE_TOOLS), env=env) as mcp:
        tool_names = {t["name"] for t in mcp.list_tools()}
        assert not (tool_names & set(WRITE_TOOLS))
        assert {
            "list_projects",
            "list_folders",
            "list_items",
            "get_item",
            "query_values",
            "get_values",
            "search",
            "search_semantic",
            "list_files",
            "extract_file_key_values",
            "extract_file_data",
            "list_series",
            "get_series_table",
            "list_hypotheses",
            "get_hypothesis",
            "find_hypotheses_for_item",
            "get_project_stats",
            "list_value_types",
        }.issubset(tool_names)

        for write_tool in ("create_item", "update_item", "delete_file"):
            with pytest.raises(MCPError) as exc_info:
                mcp.call(write_tool, item_id=691, title="hack")
            assert exc_info.value.kind == "protocol_error"
            err_obj = json.loads(exc_info.value.message)
            assert err_obj["code"] in (-32003, -32601)

        with pytest.raises(MCPError) as unk_exc:
            mcp.call("totally_unknown_tool", x=1)
        assert unk_exc.value.kind == "protocol_error"
        assert json.loads(unk_exc.value.message)["code"] == -32601

        sem_1 = mcp.call("search_semantic", query="Mo/Si Bragg peak 68.4 Å", project_id=15, top_k=5)
        groups_1 = sem_1["groups"]
        assert groups_1
        assert groups_1[0]["item_id"] == 691
        assert groups_1[0]["project_id"] == 15
        assert groups_1[0]["folder_id"] == 10
        assert "Mo/Si" in groups_1[0]["title"]
        assert groups_1[0]["score"] > 0.0
        assert groups_1[0]["passages"]

        sem_2 = mcp.call("search_semantic", query="r_max reflectivity file kv", project_id=15, top_k=5)
        assert sem_2["groups"][0]["item_id"] == 691

    assert _sha256_file(db_path) == initial_sha
    for sidecar in ("-wal", "-shm", "-journal"):
        assert not Path(str(db_path) + sidecar).exists()

    holdout = HoldoutSpec(
        allowed_projects=frozenset({15}),
        excluded_folder_ids=frozenset({72, 23}),
        excluded_item_ids=frozenset({687}),
        max_temperature_c=550.0,
        cutoff_date=date(2026, 4, 26),
    )
    holdout_path = tmp_path / "holdout.json"
    holdout_path.write_text(holdout.to_json(), encoding="utf-8")
    masked_cmd = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.gateway.masked_mcp_proxy",
        "--holdout-json",
        str(holdout_path),
        "--",
        *replay_cmd,
    ]
    hidden_ids = {687, 690, 692, 693, 990}

    with StdioMCP("replay-masked", masked_cmd, CallLog(), env=env) as masked:
        projs = masked.call("list_projects")["projects"]
        assert [p["id"] for p in projs] == [15]

        folders = masked.call("list_folders", project_id=15)["folders"]
        assert [f["id"] for f in folders] == [10]

        items = masked.call("list_items", project_id=15)["items"]
        assert [it["id"] for it in items] == [691]

        item_691 = masked.call("get_item", item_id=691)
        assert item_691["id"] == 691
        assert "500 C" in item_691["description"]
        for hid in hidden_ids:
            with pytest.raises(MCPError):
                masked.call("get_item", item_id=hid)

        qv = masked.call("query_values", project_id=15)["values"]
        assert {v["item_id"] for v in qv} == {691}
        assert len(qv) == 2

        for query in ("anneal", "specimen", "600 C", "Holdout", "Batch 23", "post-cutoff", "Ti-Zr-Ni"):
            sr = masked.call("search", query=query, project_id=15)["results"]
            sr_ids = {r["item_id"] for r in sr}
            assert not (sr_ids & hidden_ids), f"search leaked {sr_ids & hidden_ids} for query={query!r}"

            sem = masked.call("search_semantic", query=query, project_id=15, top_k=10)["groups"]
            sem_ids = {g["item_id"] for g in sem}
            assert not (sem_ids & hidden_ids), f"search_semantic leaked {sem_ids & hidden_ids} for query={query!r}"

        sem_ok = masked.call("search_semantic", query="Mo/Si 500 C Bragg peak", project_id=15, top_k=5)["groups"]
        assert [g["item_id"] for g in sem_ok] == [691]

        series_list = masked.call("list_series", project_id=15)["series"]
        assert [s["id"] for s in series_list] == [1]
        assert series_list[0]["item_ids"] == [691]

        st1 = masked.call("get_series_table", series_id=1)
        assert [r["item_id"] for r in st1["rows"]] == [691]
        with pytest.raises(MCPError):
            masked.call("get_series_table", series_id=2)

        hyps = masked.call("list_hypotheses", project_id=15)["hypotheses"]
        assert [h["id"] for h in hyps] == [101]
        assert hyps[0]["item_ids"] == [691]
        assert [r["item_id"] for r in hyps[0]["runs"]] == [691]

        stats = masked.call("get_project_stats", project_id=15)
        assert stats["item_count"] == 1
        assert stats["folder_count"] == 1
        assert stats["value_count"] == 2
        with pytest.raises(MCPError):
            masked.call("get_project_stats", project_id=99)

        files_691 = masked.call("list_files", item_id=691)["files"]
        assert {f["id"] for f in files_691} == {503, 504}
        assert masked.call("extract_file_key_values", file_id=503)["file_id"] == 503
        assert "68.4" in json.dumps(masked.call("extract_file_data", file_id=503))
        with pytest.raises(MCPError):
            masked.call("extract_file_key_values", file_id=501)
        with pytest.raises(MCPError):
            masked.call("extract_file_key_values", file_id=504)

        vt_res = masked.call("list_value_types")
        vt_titles = {(vt["title"], vt["units"], vt.get("rec_type", "")) for vt in vt_res["value_types"]}
        assert ("Period", "Å", "TEST_RESULT") in vt_titles
        assert ("Anneal Temperature", "C", "EXP_CONDITION") in vt_titles

    zot_replay_cmd = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.snapshot.zotero_snapshot_mcp",
        "--catalog",
        str(zot_path),
    ]
    with StdioMCP("zot-replay", zot_replay_cmd, CallLog(), allowed_writes=set(WRITE_TOOLS), env=env) as zmcp:
        z_tools = {t["name"] for t in zmcp.list_tools()}
        assert z_tools == {
            "zotero_search_items",
            "zotero_get_item_metadata",
            "zotero_get_item_fulltext",
            "zotero_get_notes",
        }
        zg = ZoteroGateway(zmcp)
        zhits = zg.search("Ti-Zr-Ni diffusion barrier", limit=5)
        assert zhits and zhits[0]["key"] == "ZOT002"
        zmeta = zg.metadata("ZOT001")
        assert zmeta["year"] == 2024
        zft = zg.fulltext("ZOT001")
        assert "550 C" in zft
        znotes = zg.notes("ZOT002")
        assert znotes and "550 C" in znotes[0]["note"]

        for bad_tool in ("zotero_create_note", "zotero_delete_note", "create_item", "unknown_zot_tool"):
            with pytest.raises(MCPError) as zerr:
                zmcp.call(bad_tool, item_key="ZOT001")
            assert zerr.value.kind == "protocol_error"
            assert json.loads(zerr.value.message)["code"] in (-32003, -32601)


def test_replay_fts5_sanitization_gateway_harvest_and_max_file_extracts(tmp_path: Path):
    upstream_eln_cmd, _ = _write_mock_upstream_eln(tmp_path)
    snap_dir = tmp_path / "snap_cap"
    db_path = export_eln_snapshot(upstream_eln_cmd, [15], snap_dir, max_file_extracts=1)

    manifest = json.loads((snap_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["items"] == 5
    assert manifest["counts"]["file_kv"] <= 2

    replay_cmd = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.snapshot.replay_mcp",
        "--snapshot-db",
        str(db_path),
    ]
    env = _subproc_env()

    nasty_queries = [
        "Ti-Zr-Ni",
        "68.4 Å 500 °C",
        "NOT OR AND NEAR",
        '"unclosed quote',
        "title:Mo/Si* ^peak (500)",
        "--- *** ::: () []",
        "",
    ]
    with StdioMCP("replay-fts", replay_cmd, CallLog(), env=env) as mcp:
        for q in nasty_queries:
            res_kw = mcp.call("search", query=q, project_id=15)
            assert "results" in res_kw
            res_sem = mcp.call("search_semantic", query=q, project_id=15, top_k=5)
            assert "groups" in res_sem

    holdout = HoldoutSpec(
        allowed_projects=frozenset({15}),
        excluded_folder_ids=frozenset({72, 23}),
        excluded_item_ids=frozenset({687}),
        max_temperature_c=550.0,
        cutoff_date=date(2026, 4, 26),
    )
    holdout_path = tmp_path / "holdout.json"
    holdout_path.write_text(holdout.to_json(), encoding="utf-8")
    masked_cmd = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.gateway.masked_mcp_proxy",
        "--holdout-json",
        str(holdout_path),
        "--",
        *replay_cmd,
    ]
    with StdioMCP("replay-gw", masked_cmd, CallLog(), env=env) as masked:
        gw = ElnGateway(masked, holdout=holdout)
        harvested = gw.harvest_project(15)
        assert [it["id"] for it in harvested.items] == [691]
        assert len(harvested.values_by_item[691]) == 2
        assert [s["id"] for s in harvested.series] == [1]
        assert [h["id"] for h in harvested.hypotheses] == [101]


def test_export_unlimited_tabular_files_skips_binary_and_unsupported_fallthrough(tmp_path: Path):
    call_log_path = tmp_path / "extract_calls.jsonl"
    script = tmp_path / "bulk_upstream_eln.py"

    projects = [
        {"id": 1, "title": "Proj 1", "item_count": 2},
        {"id": 2, "title": "Proj 2", "item_count": 1},
    ]
    items = {
        10: {
            "id": 10,
            "project_id": 1,
            "item_type": "Specimen",
            "title": "Item 10",
            "created_at": "2026-04-01T00:00:00Z",
        },
        11: {
            "id": 11,
            "project_id": 1,
            "item_type": "Specimen",
            "title": "Item 11",
            "created_at": "2026-04-02T00:00:00Z",
        },
        20: {
            "id": 20,
            "project_id": 2,
            "item_type": "Specimen",
            "title": "Item 20",
            "created_at": "2026-04-03T00:00:00Z",
        },
    }
    files_by_item: dict[int, list[dict[str, object]]] = {
        10: [
            {"id": 1001, "item_id": 10, "title": "preview.png", "extension": ".png"},
            {"id": 1002, "item_id": 10, "title": "report.pdf", "extension": ".pdf"},
            {"id": 1003, "item_id": 10, "title": "origin.opju", "extension": ".opju"},
            {"id": 1004, "item_id": 10, "title": "unknown.xyz", "extension": ".xyz"},
        ],
        11: [],
        20: [],
    }
    for idx in range(110):
        fid = 2000 + idx
        files_by_item[11].append({"id": fid, "item_id": 11, "title": f"run_{idx}.csv", "extension": ".csv"})
    for idx in range(105):
        fid = 3000 + idx
        files_by_item[20].append({"id": fid, "item_id": 20, "title": f"p2_{idx}.csv", "extension": ".csv"})

    script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"CALL_LOG = Path({str(call_log_path)!r})",
                f"PROJECTS = {projects!r}",
                f"ITEMS = {items!r}",
                f"FILES = {files_by_item!r}",
                "VALUE_TYPES = [{'id': 7, 'symbol': 'H', 'title': 'Hardness', 'units': 'GPa', 'category': 1, 'description': '', 'range_min': 0.0, 'range_max': 100.0}]",
                "TOOLS = ['list_projects', 'list_folders', 'list_items', 'get_item', 'query_values', 'get_values', 'list_files', 'extract_file_key_values', 'extract_file_data', 'list_value_types']",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'bulk', 'version': '1'}, 'capabilities': {}}",
                "  elif m == 'tools/list': res = {'tools': [{'name': t, 'description': t, 'inputSchema': {'type': 'object'}} for t in TOOLS]}",
                "  elif m == 'tools/call':",
                "    name = msg['params']['name']",
                "    args = msg['params'].get('arguments') or {}",
                "    if name == 'list_projects': res = {'content': [{'type': 'text', 'text': json.dumps({'projects': PROJECTS})}]}",
                "    elif name == 'list_folders': res = {'content': [{'type': 'text', 'text': json.dumps({'folders': []})}]}",
                "    elif name == 'list_items':",
                "      pid = int(args['project_id'])",
                "      res = {'content': [{'type': 'text', 'text': json.dumps({'items': [v for v in ITEMS.values() if v['project_id'] == pid]})}]}",
                "    elif name == 'get_item': res = {'content': [{'type': 'text', 'text': json.dumps(ITEMS[int(args['item_id'])])}]}",
                "    elif name in ('query_values', 'get_values'): res = {'content': [{'type': 'text', 'text': json.dumps({'values': []})}]}",
                "    elif name == 'list_value_types': res = {'content': [{'type': 'text', 'text': json.dumps({'value_types': VALUE_TYPES})}]}",
                "    elif name == 'list_files': res = {'content': [{'type': 'text', 'text': json.dumps({'files': FILES.get(int(args['item_id']), [])})}]}",
                "    elif name == 'extract_file_key_values':",
                "      fid = int(args['file_id'])",
                "      with CALL_LOG.open('a', encoding='utf-8') as f: f.write(json.dumps({'tool': name, 'file_id': fid}) + '\\n')",
                "      if fid == 1004:",
                "        res = {'isError': True, 'content': [{'type': 'text', 'text': 'Unsupported format .xyz'}]}",
                "      else:",
                "        res = {'content': [{'type': 'text', 'text': json.dumps({'file_id': fid, 'key_values': [{'key': 'col', 'value': fid}]})}]}",
                "    elif name == 'extract_file_data':",
                "      fid = int(args['file_id'])",
                "      with CALL_LOG.open('a', encoding='utf-8') as f: f.write(json.dumps({'tool': name, 'file_id': fid}) + '\\n')",
                "      res = {'content': [{'type': 'text', 'text': json.dumps({'file_id': fid, 'data': {'rows': [[fid]]}})}]}",
                "    else: res = {'content': [{'type': 'text', 'text': '{}'}]}",
                "  else: res = {}",
                "  sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    cmd = [sys.executable, "-u", str(script)]

    snap_all = tmp_path / "snap_all"
    db_all = export_eln_snapshot(cmd, [1, 2], snap_all)
    manifest_all = json.loads((snap_all / "snapshot_manifest.json").read_text(encoding="utf-8"))
    assert manifest_all["counts"]["file_kv"] == 215
    assert manifest_all["counts"]["value_types"] == 1

    logged = [json.loads(line) for line in call_log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    called_fids = {(entry["tool"], entry["file_id"]) for entry in logged}
    for bin_fid in (1001, 1002, 1003):
        assert ("extract_file_key_values", bin_fid) not in called_fids
        assert ("extract_file_data", bin_fid) not in called_fids
    assert ("extract_file_key_values", 1004) in called_fids
    assert ("extract_file_data", 1004) not in called_fids

    replay_cmd = [sys.executable, "-u", "-m", "eln_agent_v2.snapshot.replay_mcp", "--snapshot-db", str(db_all)]
    holdout_path = tmp_path / "h_bulk.json"
    holdout_path.write_text(HoldoutSpec(allowed_projects=frozenset({1, 2})).to_json(), encoding="utf-8")
    masked_cmd = [
        sys.executable,
        "-u",
        "-m",
        "eln_agent_v2.gateway.masked_mcp_proxy",
        "--holdout-json",
        str(holdout_path),
        "--",
        *replay_cmd,
    ]
    with StdioMCP("bulk-masked", masked_cmd, CallLog(), env=_subproc_env()) as masked:
        vts = masked.call("list_value_types")["value_types"]
        assert vts == [
            {
                "id": 7,
                "symbol": "H",
                "title": "Hardness",
                "units": "GPa",
                "category": 1,
                "description": "",
                "range_min": 0.0,
                "range_max": 100.0,
            }
        ]

    cap_script = tmp_path / "cap_upstream_eln.py"
    cap_log = tmp_path / "cap_calls.jsonl"
    cap_files = {
        10: [
            {"id": 1001, "item_id": 10, "title": "preview.png", "extension": ".png"},
            {"id": 2000, "item_id": 10, "title": "first.csv", "extension": ".csv"},
            {"id": 2001, "item_id": 10, "title": "second.csv", "extension": ".csv"},
        ]
    }
    cap_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"CALL_LOG = Path({str(cap_log)!r})",
                f"FILES = {cap_files!r}",
                "TOOLS = ['list_projects', 'list_folders', 'list_items', 'get_item', 'query_values', 'get_values', 'list_files', 'extract_file_key_values', 'extract_file_data', 'list_value_types']",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'cap', 'version': '1'}, 'capabilities': {}}",
                "  elif m == 'tools/list': res = {'tools': [{'name': t, 'description': t, 'inputSchema': {'type': 'object'}} for t in TOOLS]}",
                "  elif m == 'tools/call':",
                "    name = msg['params']['name']",
                "    args = msg['params'].get('arguments') or {}",
                "    if name == 'list_projects': res = {'content': [{'type': 'text', 'text': json.dumps({'projects': [{'id': 1, 'title': 'P1'}]})}]}" ,
                "    elif name == 'list_folders': res = {'content': [{'type': 'text', 'text': json.dumps({'folders': []})}]}",
                "    elif name == 'list_items': res = {'content': [{'type': 'text', 'text': json.dumps({'items': [{'id': 10, 'project_id': 1, 'title': 'Item 10'}]})}]}",
                "    elif name == 'get_item': res = {'content': [{'type': 'text', 'text': json.dumps({'id': 10, 'project_id': 1, 'title': 'Item 10'})}]}",
                "    elif name == 'list_value_types': res = {'isError': True, 'content': [{'type': 'text', 'text': 'value_types unavailable'}]}",
                "    elif name in ('query_values', 'get_values'): res = {'content': [{'type': 'text', 'text': json.dumps({'values': [{'id': 1, 'item_id': 10, 'project_id': 1, 'value_type': 'Period', 'rec_type': 'TEST_RESULT', 'value': 68.4, 'units': 'Å'}]})}]}",
                "    elif name == 'list_files': res = {'content': [{'type': 'text', 'text': json.dumps({'files': FILES.get(int(args['item_id']), [])})}]}",
                "    elif name in ('extract_file_key_values', 'extract_file_data'):",
                "      fid = int(args['file_id'])",
                "      with CALL_LOG.open('a', encoding='utf-8') as f: f.write(json.dumps({'tool': name, 'file_id': fid}) + '\\n')",
                "      res = {'content': [{'type': 'text', 'text': json.dumps({'file_id': fid, 'key_values': [{'key': 'k', 'value': fid}]})}]}",
                "    else: res = {'content': [{'type': 'text', 'text': '{}'}]}",
                "  else: res = {}",
                "  sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    snap_cap = tmp_path / "snap_cap_png_first"
    export_eln_snapshot([sys.executable, "-u", str(cap_script)], [1], snap_cap, max_file_extracts=1)
    cap_manifest = json.loads((snap_cap / "snapshot_manifest.json").read_text(encoding="utf-8"))
    assert cap_manifest["counts"]["file_kv"] == 1
    assert cap_manifest["counts"]["value_types"] == 1
    cap_logged = [json.loads(line) for line in cap_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {entry["file_id"] for entry in cap_logged} == {2000}


def test_replay_get_item_created_date_item_type_filters_hypothesis_cycle_and_zotero_nulls(tmp_path: Path):
    from eln_agent_v2.snapshot.replay_mcp import ElnReplayServer
    from eln_agent_v2.snapshot.zotero_snapshot_mcp import ZoteroSnapshotServer

    script = tmp_path / "edge_eln.py"
    items = [
        {
            "id": 101,
            "project_id": 1,
            "item_type": "Wiki",
            "title": "Mo/Si Analysis Wiki Summary",
            "description": "Mo/Si roughness summary",
            "created_at": "2026-04-01T00:00:00Z",
        },
        {
            "id": 102,
            "project_id": 1,
            "item_type": "Wiki",
            "title": "Mo/Si Wiki Note Two",
            "description": "Mo/Si roughness notes",
            "created_at": "2026-04-02T00:00:00Z",
        },
        {
            "id": 103,
            "project_id": 1,
            "item_type": "Specimen",
            "title": "Mo/Si Specimen M1",
            "description": "Mo/Si roughness specimen",
            "created_at": "2026-04-03T00:00:00Z",
        },
    ]
    hyps = [
        {"id": 1, "project_id": 1, "parent_id": 2, "title": "H1", "statement": "S1", "item_ids": [103]},
        {"id": 2, "project_id": 1, "parent_id": 1, "title": "H2", "statement": "S2", "item_ids": [103]},
        {"id": 3, "project_id": 1, "parent_id": 3, "title": "H3", "statement": "S3", "item_ids": [103]},
    ]
    script.write_text(
        "\n".join(
            [
                "import json, sys",
                f"ITEMS = {items!r}",
                f"HYPS = {hyps!r}",
                "TOOLS = ['list_projects', 'list_folders', 'list_items', 'get_item', 'query_values', 'get_values', 'list_files', 'list_series', 'list_hypotheses', 'get_hypothesis']",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'edge', 'version': '1'}, 'capabilities': {}}",
                "  elif m == 'tools/list': res = {'tools': [{'name': t, 'description': t, 'inputSchema': {'type': 'object'}} for t in TOOLS]}",
                "  elif m == 'tools/call':",
                "    name = msg['params']['name']",
                "    args = msg['params'].get('arguments') or {}",
                "    if name == 'list_projects': res = {'content': [{'type': 'text', 'text': json.dumps({'projects': [{'id': 1, 'title': 'P1'}]})}]}" ,
                "    elif name == 'list_folders': res = {'content': [{'type': 'text', 'text': json.dumps({'folders': []})}]}",
                "    elif name == 'list_items': res = {'content': [{'type': 'text', 'text': json.dumps({'items': ITEMS})}]}",
                "    elif name == 'get_item': res = {'content': [{'type': 'text', 'text': json.dumps(next(i for i in ITEMS if i['id'] == int(args['item_id'])))}]}",
                "    elif name == 'list_hypotheses': res = {'content': [{'type': 'text', 'text': json.dumps({'hypotheses': HYPS})}]}",
                "    elif name == 'get_hypothesis': res = {'content': [{'type': 'text', 'text': json.dumps(next(h for h in HYPS if h['id'] == int(args['hypothesis_id'])))}]}",
                "    elif name in ('query_values', 'get_values', 'list_files', 'list_series'): res = {'content': [{'type': 'text', 'text': json.dumps({'results': []})}]}",
                "    else: res = {'content': [{'type': 'text', 'text': '{}'}]}",
                "  else: res = {}",
                "  sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )

    snap_dir = tmp_path / "edge_snap"
    db_path = export_eln_snapshot([sys.executable, "-u", str(script)], [1], snap_dir)
    srv = ElnReplayServer(db_path)
    try:
        it = srv._get_item({"item_id": 103})
        assert it["created_date"] == "2026-04-03T00:00:00Z"

        sem_filtered = srv._search_semantic({"query": "Mo/Si roughness", "project_id": 1, "top_k": 1, "item_types": ["Specimen"]})
        assert [g["item_id"] for g in sem_filtered["groups"]] == [103]

        sem_excl = srv._search_semantic({"query": "Mo/Si roughness", "project_id": 1, "top_k": 1, "exclude_item_types": ["Wiki"]})
        assert [g["item_id"] for g in sem_excl["groups"]] == [103]

        kw_filtered = srv._search({"query": "Mo/Si roughness", "project_id": 1, "limit": 1, "item_types": ["Specimen"]})
        assert [r["item_id"] for r in kw_filtered["results"]] == [103]

        kw_excl = srv._search({"query": "Mo/Si roughness", "project_id": 1, "limit": 1, "exclude_item_types": ["Wiki"]})
        assert [r["item_id"] for r in kw_excl["results"]] == [103]

        tree_cycle = srv._get_hypothesis_tree({"project_id": 1, "root_id": 1})
        assert tree_cycle["id"] == 1
        assert [c["id"] for c in tree_cycle["children"]] == [2]
        assert tree_cycle["children"][0]["children"] == []

        tree_self = srv._get_hypothesis_tree({"project_id": 1, "root_id": 3})
        assert tree_self["id"] == 3
        assert tree_self["children"] == []
    finally:
        srv.close()

    zot_null_catalog = tmp_path / "zot_null.json"
    zot_null_catalog.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "key": "NULL1",
                        "title": None,
                        "authors": None,
                        "year": None,
                        "venue": None,
                        "doi": None,
                        "tags": None,
                        "abstract": None,
                        "fulltext": None,
                        "notes": None,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    zsrv = ZoteroSnapshotServer(zot_null_catalog)
    assert zsrv.get_fulltext("NULL1")["fulltext"] == ""
    assert zsrv.get_notes("NULL1")["notes"] == []
    assert zsrv.get_metadata("NULL1")["tags"] == []

    big_text = "A" * 450_000
    big_zot_script = tmp_path / "big_zot.py"
    big_zot_script.write_text(
        "\n".join(
            [
                "import json, sys",
                f"BIG = {big_text!r}",
                "TOOLS = ['zotero_search_items', 'zotero_get_item_metadata', 'zotero_get_item_fulltext', 'zotero_get_notes']",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'big-zot', 'version': '1'}, 'capabilities': {}}",
                "  elif m == 'tools/list': res = {'tools': [{'name': t, 'description': t, 'inputSchema': {'type': 'object'}} for t in TOOLS]}",
                "  elif m == 'tools/call':",
                "    name = msg['params']['name']",
                "    if name == 'zotero_search_items': payload = {'items': [{'key': 'BIG1', 'title': 'Large PDF'}]}",
                "    elif name == 'zotero_get_item_metadata': payload = {'key': 'BIG1', 'title': 'Large PDF'}",
                "    elif name == 'zotero_get_notes': payload = {'key': 'BIG1', 'notes': []}",
                "    else: payload = {'key': 'BIG1', 'fulltext': BIG}",
                "    res = {'content': [{'type': 'text', 'text': json.dumps(payload)}]}",
                "  else: res = {}",
                "  sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    big_snap = export_zotero_snapshot([sys.executable, "-u", str(big_zot_script)], item_keys=["BIG1"], out_dir=tmp_path / "big_zot_out")
    big_data = json.loads(big_snap.read_text(encoding="utf-8"))
    assert len(big_data["items"][0]["fulltext"]) == 450_000
