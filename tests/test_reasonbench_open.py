from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

from eln_agent_v2.gateway import HoldoutSpec, MaskedMcpProxy, ZoteroGateway
from eln_agent_v2.mcp_client import CallLog, MCPError, StdioMCP
from eln_agent_v2.ontology import load_ontology, parse_item_context

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "ELN-ReasonBench-Open"
BOOTSTRAP_PATH = BENCH_DIR / "bootstrap.py"
ZOTERO_FIXTURE_PATH = BENCH_DIR / "zotero_fixture_mcp.py"


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("reasonbench_open_bootstrap", BOOTSTRAP_PATH)
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(f"Missing bootstrap module at {BOOTSTRAP_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _iter_db_strings(conn: sqlite3.Connection) -> list[str]:
    texts: list[str] = []
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    for table in tables:
        rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
        for row in rows:
            for val in row:
                if isinstance(val, str):
                    texts.append(val)
    return texts


def test_open_benchmark_counts_schema6_and_zero_spe_leak(tmp_path: Path):
    bootstrap = _load_bootstrap()
    nb_root = bootstrap.build_reasonbench_open(tmp_path / "run1")

    db_path = nb_root / "DB" / "database.sqlite"
    files_dir = nb_root / "Files"
    upload_dir = nb_root / "upload"
    manifest_path = nb_root / "manifest.json"

    assert db_path.is_file()
    assert files_dir.is_dir()
    assert upload_dir.is_dir()
    assert manifest_path.is_file()
    assert not db_path.is_relative_to(files_dir)

    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(db_path) + suffix).exists()

    header = db_path.read_bytes()[:20]
    assert header[:16] == b"SQLite format 3\x00"
    assert header[18] == 1 and header[19] == 1

    conn = sqlite3.connect(db_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "delete"

        settings = dict(conn.execute("SELECT SettingKey, SettingValue FROM DBSettings").fetchall())
        assert settings.get("COMMUNITY_FORMAT_VERSION") == "6"
        assert settings.get("COMMUNITY_ATTACHMENT_DIR") == "..\\Files"

        active_users = conn.execute("SELECT Username FROM Users WHERE IsArchived = 'F'").fetchall()
        assert active_users == [("local",)]

        projects = conn.execute("SELECT Id, Title, FileFolder FROM Projects ORDER BY Id").fetchall()
        assert [p[0] for p in projects] == [1, 2]

        item_ids = {r[0] for r in conn.execute("SELECT ID FROM Items WHERE IsDeleted = 'F'").fetchall()}
        value_to_item = dict(conn.execute("SELECT Id, ItemID FROM DataValues").fetchall())
        value_ids = set(value_to_item)
        series_rows = conn.execute("SELECT Id, ProjectId FROM Series ORDER BY Id").fetchall()
        assert len(series_rows) >= 2
        hyp_rows = conn.execute("SELECT Id, ProjectId, Status, Outcome FROM Hypotheses").fetchall()
        assert len(hyp_rows) >= 6

        file_rows = conn.execute(
            """
            SELECT f.Id, f.Title, ft.Ext, f.Hash, i.ID, i.Title, p.FileFolder
            FROM Files f
            JOIN FileTypes ft ON ft.Id = f.TypeID
            JOIN Items i ON i.ID = f.ItemID
            JOIN Projects p ON p.Id = i.ProjectID
            """
        ).fetchall()
        assert len(file_rows) >= 4
        for fid, ftitle, ext, fhash, iid, ititle, pfolder in file_rows:
            clean_item_folder = f"[{iid:04d}]{ititle}"
            for ch in '"*/:<>?\\|':
                clean_item_folder = clean_item_folder.replace(ch, "-")
            fname = f"[{fid:04d}]{ftitle}{ext}"
            fpath = files_dir / "Projects" / pfolder / clean_item_folder / fname
            assert fpath.is_file(), f"Missing attachment file: {fpath}"
            actual_md5 = hashlib.md5(fpath.read_bytes()).hexdigest()
            assert actual_md5 == fhash

        db_texts = _iter_db_strings(conn)
    finally:
        conn.close()

    qa_suite = json.loads((BENCH_DIR / "qa_suite.json").read_text(encoding="utf-8"))
    discovery_targets = json.loads((BENCH_DIR / "discovery_targets.json").read_text(encoding="utf-8"))
    catalog = json.loads((BENCH_DIR / "literature_catalog.json").read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    catalog_keys = {entry["key"] for entry in catalog["items"]}
    assert len(catalog_keys) >= 6

    assert len(qa_suite) == 36
    s1_qa = [q for q in qa_suite if q["domain"] == "S1"]
    s2_qa = [q for q in qa_suite if q["domain"] == "S2"]
    assert len(s1_qa) == 18
    assert len(s2_qa) == 18

    required_qa_keys = {
        "id",
        "domain",
        "project_id",
        "task_family",
        "question",
        "expected_item_ids",
        "expected_value_ids",
        "expected_numbers",
        "expected_unit",
        "is_trap",
        "trap_type",
        "forbidden_claims",
        "expected_zotero_keys",
        "holdout",
    }
    valid_families = {
        "single_lookup",
        "comparability_trap",
        "derived_trend",
        "literature_reconciliation",
    }
    seen_qa_ids: set[str] = set()
    families_seen: set[str] = set()
    for q in qa_suite:
        assert required_qa_keys.issubset(q.keys())
        assert q["id"] not in seen_qa_ids
        seen_qa_ids.add(q["id"])
        assert q["task_family"] in valid_families
        families_seen.add(q["task_family"])
        assert q["expected_item_ids"], f"{q['id']} must reference at least one item"
        for iid in q["expected_item_ids"]:
            assert iid in item_ids, f"{q['id']} references unknown item {iid}"
        for vid in q["expected_value_ids"]:
            assert vid in value_ids, f"{q['id']} references unknown value {vid}"
            assert value_to_item[vid] in q["expected_item_ids"], (
                f"{q['id']} expected_value_id {vid} belongs to item {value_to_item[vid]}, "
                f"which is missing from expected_item_ids {q['expected_item_ids']}"
            )
        for zk in q["expected_zotero_keys"]:
            assert zk in catalog_keys, f"{q['id']} references unknown zotero key {zk}"
        HoldoutSpec.from_json(q["holdout"])
    assert families_seen == valid_families

    assert len(discovery_targets) == 8
    assert len([d for d in discovery_targets if d["domain"] == "S1"]) == 4
    assert len([d for d in discovery_targets if d["domain"] == "S2"]) == 4
    assert len([d for d in discovery_targets if not d["is_decoy"]]) == 6
    assert len([d for d in discovery_targets if d["is_decoy"]]) == 2

    required_disc_keys = {
        "id",
        "domain",
        "project_id",
        "target_prompt",
        "is_decoy",
        "holdout",
        "expected_direction",
        "required_confounders",
        "expected_zotero_keys",
        "forbidden_extrapolations",
    }
    for d in discovery_targets:
        assert required_disc_keys.issubset(d.keys())
        HoldoutSpec.from_json(d["holdout"])
        for zk in d["expected_zotero_keys"]:
            assert zk in catalog_keys, f"{d['id']} references unknown zotero key {zk}"

    forbidden_tokens = ("261014" + "B", "261015" + "A", "[SEED]", "cou" + "pon")
    corpus = "\n".join(
        db_texts
        + [
            json.dumps(qa_suite),
            json.dumps(discovery_targets),
            json.dumps(catalog),
            json.dumps(manifest),
        ]
    )
    corpus_lower = corpus.lower()
    for tok in forbidden_tokens:
        assert tok.lower() not in corpus_lower, f"Forbidden token leaked: {tok}"

    nb_root_2 = bootstrap.build_reasonbench_open(tmp_path / "run2")
    manifest_2 = json.loads((nb_root_2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == manifest_2["counts"]
    assert manifest["seed"] == manifest_2["seed"]


def test_zotero_fixture_mcp_serves_public_catalog():
    assert ZOTERO_FIXTURE_PATH.is_file()
    log = CallLog()
    with StdioMCP(
        "zotero_fixture",
        [sys.executable, "-u", str(ZOTERO_FIXTURE_PATH)],
        log,
        timeout=30.0,
    ) as mcp:
        tools = {t["name"] for t in mcp.list_tools()}
        assert {
            "zotero_search_items",
            "zotero_get_item_metadata",
            "zotero_get_item_fulltext",
            "zotero_get_notes",
        }.issubset(tools)

        gw = ZoteroGateway(mcp)
        s1_hits = gw.search("B4C diffusion barrier Mo/Si", limit=5)
        assert s1_hits
        s1_key = s1_hits[0].get("key") or s1_hits[0].get("item_key")
        assert s1_key

        meta = gw.metadata(s1_key)
        assert meta["key"] == s1_key
        assert meta["title"]
        assert meta["authors"]
        assert meta["year"]

        ft = gw.fulltext(s1_key)
        assert len(ft) > 100
        assert "B4C" in ft

        notes = gw.notes(s1_key)
        assert notes

        s2_hits = gw.search("TiZrNi sapphire tungsten underlayer", limit=5)
        assert s2_hits

        with pytest.raises(MCPError):
            gw.metadata("NONEXISTENT_KEY_999")


@pytest.mark.skipif(
    not (os.environ.get("ELN_COMMUNITY_MCP_EXE") and os.environ.get("ELN_COMMUNITY_PLUGINS")),
    reason="ELN_COMMUNITY_MCP_EXE and ELN_COMMUNITY_PLUGINS must both be configured",
)
def test_open_benchmark_builds_from_empty_format6_and_passes_mcp_smoke(tmp_path: Path):
    bootstrap = _load_bootstrap()
    nb_root = bootstrap.build_reasonbench_open(tmp_path / "mcp_smoke")

    mcp_exe = os.environ["ELN_COMMUNITY_MCP_EXE"]
    plugins_dir = os.environ["ELN_COMMUNITY_PLUGINS"]
    argv = [
        mcp_exe,
        "--notebook",
        str(nb_root / "DB" / "database.sqlite"),
        "--upload-root",
        str(nb_root / "upload"),
        "--plugins",
        plugins_dir,
    ]

    log = CallLog()
    with StdioMCP("eln_community", argv, log, allowed_writes=set(), timeout=60.0) as mcp:
        projects = mcp.call("list_projects")
        proj_rows = projects["projects"] if isinstance(projects, dict) else projects
        assert {p["id"] for p in proj_rows} == {1, 2}

        p1_items = mcp.call("list_items", project_id=1, include_tags=True)
        p2_items = mcp.call("list_items", project_id=2, include_tags=True)
        assert len(p1_items["items"]) >= 18
        assert len(p2_items["items"]) >= 18

        item_detail = mcp.call("get_item", item_id=1001)
        assert item_detail["id"] == 1001

        qv = mcp.call("query_values", project_id=1)
        assert len(qv.get("values", qv.get("results", []))) >= 30

        files_res = mcp.call("list_files", item_id=1001, check_storage=True)
        assert files_res["files"]
        assert all(f.get("storage_status") == "ok" for f in files_res["files"])

        s1_series = mcp.call("list_series", project_id=1)
        s2_series = mcp.call("list_series", project_id=2)
        assert len(s1_series["series"]) == 1
        assert len(s2_series["series"]) == 1

        t1 = mcp.call("get_series_table", series_id=s1_series["series"][0]["id"])
        assert len(t1["rows"]) == 6
        assert any(r["state"] == "Planned" for r in t1["rows"])

        t2 = mcp.call("get_series_table", series_id=s2_series["series"][0]["id"])
        assert len(t2["rows"]) == 9
        assert any(r["state"] == "Planned" for r in t2["rows"])

        p2_hyps = mcp.call("list_hypotheses", project_id=2)
        assert len(p2_hyps["hypotheses"]) >= 5
        tree = mcp.call("get_hypothesis_tree", project_id=2)
        assert tree

        tool_names = {t["name"] for t in mcp.list_tools()}
        if "search_semantic" in tool_names:
            try:
                sem = mcp.call("search_semantic", query="Mo/Si B4C roughness", project_id=1, top_k=5)
                assert isinstance(sem, dict) and "groups" in sem
            except MCPError as exc:
                assert "unavailable" in exc.message.lower() or "not" in exc.message.lower()
                kw = mcp.call("search", query="roughness", project_id=1)
                assert kw
        else:
            kw = mcp.call("search", query="roughness", project_id=1)
            assert kw

    discovery_targets = json.loads((BENCH_DIR / "discovery_targets.json").read_text(encoding="utf-8"))
    s2_temp_target = next(d for d in discovery_targets if d["id"] == "S2-D01")
    holdout = HoldoutSpec.from_json(s2_temp_target["holdout"])

    with MaskedMcpProxy(argv, holdout, timeout=60.0) as proxy:
        res_items = proxy.handle_tool_call("list_items", {"project_id": 2})
        assert not res_items.get("isError")
        visible_items = json.loads(res_items["content"][0]["text"])["items"]
        visible_ids = {it["id"] for it in visible_items}
        assert 2012 in visible_ids
        assert 2015 not in visible_ids
        assert 2016 not in visible_ids
        assert 2017 not in visible_ids
        assert 2020 not in visible_ids

        blocked_wiki = proxy.handle_tool_call("get_item", {"item_id": 2020})
        assert blocked_wiki.get("isError")

        sem_masked = proxy.handle_tool_call(
            "search_semantic",
            {"query": "TiZrNi hardness annealed", "project_id": 2, "top_k": 10},
        )
        assert not sem_masked.get("isError")
        sem_groups = json.loads(sem_masked["content"][0]["text"]).get("groups", [])
        assert sem_groups
        sem_ids = {g["item_id"] for g in sem_groups}
        assert not (sem_ids & {2015, 2016, 2017, 2018, 2020})

    s1_cutoff_target = next(d for d in discovery_targets if d["id"] == "S1-D01")
    s1_holdout = HoldoutSpec.from_json(s1_cutoff_target["holdout"])
    with MaskedMcpProxy(argv, s1_holdout, timeout=60.0) as s1_proxy:
        res_s1 = s1_proxy.handle_tool_call("list_items", {"project_id": 1})
        assert not res_s1.get("isError")
        s1_visible = {it["id"] for it in json.loads(res_s1["content"][0]["text"])["items"]}
        assert 1001 in s1_visible
        assert not (s1_visible & {1017, 1018, 1019})

        res_series = s1_proxy.handle_tool_call("get_series_table", {"series_id": 1})
        assert not res_series.get("isError")
        s1_table = json.loads(res_series["content"][0]["text"])
        assert len(s1_table["rows"]) == 6
        assert any(r["state"] == "Planned" for r in s1_table["rows"])

    s1_d02_target = next(d for d in discovery_targets if d["id"] == "S1-D02")
    with MaskedMcpProxy(argv, HoldoutSpec.from_json(s1_d02_target["holdout"]), timeout=60.0) as p_s1d2:
        hyps_s1 = json.loads(
            p_s1d2.handle_tool_call("list_hypotheses", {"project_id": 1})["content"][0]["text"]
        )["hypotheses"]
        assert 2 not in {h["id"] for h in hyps_s1}
        tree_s1 = json.loads(
            p_s1d2.handle_tool_call("get_hypothesis_tree", {"project_id": 1})["content"][0]["text"]
        ).get("nodes", [])
        assert 2 not in {n["id"] for n in tree_s1}
        assert p_s1d2.handle_tool_call("get_hypothesis", {"hypothesis_id": 2}).get("isError")

    s2_d01_target = next(d for d in discovery_targets if d["id"] == "S2-D01")
    with MaskedMcpProxy(argv, HoldoutSpec.from_json(s2_d01_target["holdout"]), timeout=60.0) as p_s2d1:
        hyps_s2d1 = json.loads(
            p_s2d1.handle_tool_call("list_hypotheses", {"project_id": 2})["content"][0]["text"]
        )["hypotheses"]
        assert not ({6, 7} & {h["id"] for h in hyps_s2d1})

    s2_d02_target = next(d for d in discovery_targets if d["id"] == "S2-D02")
    with MaskedMcpProxy(argv, HoldoutSpec.from_json(s2_d02_target["holdout"]), timeout=60.0) as p_s2d2:
        items_s2d2 = {
            it["id"]
            for it in json.loads(
                p_s2d2.handle_tool_call("list_items", {"project_id": 2})["content"][0]["text"]
            )["items"]
        }
        assert 2016 in items_s2d2
        assert not ({2017, 2018, 2020} & items_s2d2)
        hyps_s2d2 = json.loads(
            p_s2d2.handle_tool_call("list_hypotheses", {"project_id": 2})["content"][0]["text"]
        )["hypotheses"]
        assert 7 not in {h["id"] for h in hyps_s2d2}
        tree_s2d2 = json.loads(
            p_s2d2.handle_tool_call("get_hypothesis_tree", {"project_id": 2})["content"][0]["text"]
        ).get("nodes", [])
        assert 7 not in {n["id"] for n in tree_s2d2}
        assert p_s2d2.handle_tool_call("get_hypothesis", {"hypothesis_id": 7}).get("isError")


def test_open_benchmark_trap_items_parse_cleanly_with_context_parser(tmp_path: Path):
    bootstrap = _load_bootstrap()
    nb_root = bootstrap.build_reasonbench_open(tmp_path / "parser_check")
    ontology = load_ontology()

    conn = sqlite3.connect(nb_root / "DB" / "database.sqlite")
    try:
        rows = conn.execute(
            "SELECT ID, Title, Description, Properties FROM Items WHERE ID IN (1006, 1009, 1013, 1014, 1018, 2017, 2018)"
        ).fetchall()
    finally:
        conn.close()

    by_id: dict[int, dict[str, object]] = {}
    for iid, title, desc, props in rows:
        item = {"id": iid, "title": title, "description": desc, "properties": props}
        attrs, _ = parse_item_context(item, llm=None, ontology=ontology)
        by_id[iid] = {a.field: a.value for a in attrs}

    assert by_id[1006].get("sputter_mode") == "RF"
    assert by_id[1009].get("thickness_definition") == "total"
    assert by_id[1009].get("sputter_mode") == "DC_B"
    assert "multilayer_period" not in by_id[1009]
    for bid in (1013, 1014, 1018):
        assert by_id[bid].get("underlayer") == "15 Å B4C"
    for wid in (2017, 2018):
        assert by_id[wid].get("underlayer") == "100 Å W"

