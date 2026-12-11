from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from eln_agent_v2.evaluation.arms import _subproc_env, run_qa_arm
from eln_agent_v2.gateway.eln_gateway import ElnGateway
from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.llm import ScriptedLLM, ToolResponse, UsageRow
from eln_agent_v2.mcp_client import CallLog, StdioMCP
from eln_agent_v2.snapshot.eln2_exporter import _SCHEMA_SQL
from eln_agent_v2.snapshot.exporter import l2_normalize, tokenize_term_weights


def _build_mini_eln2_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(_SCHEMA_SQL)
    conn.execute(
        "INSERT INTO projects(id, title, owner, state, start_date, end_date, folder, description, raw_json) "
        "VALUES (5, 'Bio Si/DLC', 'Tester', 1, '2021-09-07', '', 'Bio', '', ?)",
        (json.dumps({"id": 5, "title": "Bio Si/DLC"}),),
    )
    conn.execute(
        "INSERT INTO specimens(id, project_id, folder_id, name, substrate, comment, outcome, raw_json) "
        "VALUES (145, 5, 0, 'SiDLC(220118A)', 'Glass 12 x 23', 'HT; No bias', '251.3 nm / 9.4 GPa', ?)",
        (json.dumps({"id": 145, "project_id": 5, "folder_id": 0, "name": "SiDLC(220118A)", "substrate": "Glass 12 x 23", "comment": "HT; No bias", "outcome": "251.3 nm / 9.4 GPa"}),),
    )
    conn.execute(
        "INSERT INTO specimens(id, project_id, folder_id, name, substrate, comment, outcome, raw_json) "
        "VALUES (146, 5, 0, 'SiDLC(220120A)', 'Quarz', 'HT; Bio', '328.5 nm / 9.7 GPa', ?)",
        (json.dumps({"id": 146, "project_id": 5, "folder_id": 0, "name": "SiDLC(220120A)", "substrate": "Quarz", "comment": "HT; Bio", "outcome": "328.5 nm / 9.7 GPa"}),),
    )
    conn.execute(
        "INSERT INTO experiments(id, specimen_id, project_id, title, exp_type, exp_date, equipment_id, log, notes, raw_json) "
        "VALUES (143, 145, 5, '', 'Sputtering', '2022-01-18', 1, '', '', ?)",
        (json.dumps({"id": 143, "specimen_id": 145, "title": "", "type": "Sputtering", "date": "2022-01-18", "key_parameters": [{"name": "M2 Power", "value": 80, "s_value": "", "unit": "W"}], "files": []}),),
    )
    conn.execute(
        "INSERT INTO experiments(id, specimen_id, project_id, title, exp_type, exp_date, equipment_id, log, notes, raw_json) "
        "VALUES (144, 146, 5, '', 'Sputtering', '2022-01-20', 1, '', '', ?)",
        (json.dumps({"id": 144, "specimen_id": 146, "title": "", "type": "Sputtering", "date": "2022-01-20", "key_parameters": [{"name": "M2 Power", "value": 80, "s_value": "", "unit": "W"}], "files": []}),),
    )
    conn.execute(
        "INSERT INTO tests(id, experiment_id, specimen_id, project_id, test_type, test_date, file_ext, log, notes, raw_json) "
        "VALUES (131, 143, 145, 5, 'UNHT', '2022-01-18', '.mit', '', '', ?)",
        (json.dumps({"id": 131, "experiment_id": 143, "specimen_id": 145, "test_type": "UNHT", "date": "2022-01-18", "key_results": [{"name": "Hardness", "value": 9.43, "sd": 0.37, "unit": "GPa", "comment": ""}], "files": []}),),
    )
    conn.execute(
        "INSERT INTO tests(id, experiment_id, specimen_id, project_id, test_type, test_date, file_ext, log, notes, raw_json) "
        "VALUES (134, 144, 146, 5, 'UNHT', '2022-01-20', '.mit', '', '', ?)",
        (json.dumps({"id": 134, "experiment_id": 144, "specimen_id": 146, "test_type": "UNHT", "date": "2022-01-20", "key_results": [{"name": "Hardness", "value": 9.7, "sd": 0.45, "unit": "GPa", "comment": ""}], "files": []}),),
    )
    for sid, title, txt in (
        (145, "SiDLC(220118A)", "Substrate Glass 12 x 23 UNHT Hardness 9.43 GPa"),
        (146, "SiDLC(220120A)", "Substrate Quarz UNHT Hardness 9.7 GPa"),
    ):
        tf = tokenize_term_weights(f"{title}\n{txt}")
        for t in tf:
            conn.execute("INSERT OR IGNORE INTO idf(term, idf) VALUES (?, 1.0)", (t,))
        vec = l2_normalize(tf)
        cur = conn.execute(
            "INSERT INTO passages(specimen_id, project_id, source_kind, title, text, term_weights_json) VALUES (?, 5, 'specimen_bundle', ?, ?, ?)",
            (sid, title, txt, json.dumps(vec)),
        )
        conn.execute("INSERT INTO passages_fts(rowid, title, text) VALUES (?, ?, ?)", (cur.lastrowid, title, txt))
    conn.commit()
    conn.close()


def test_eln2_replay_gateway_proxy_and_arms(tmp_path: Path):
    db_path = tmp_path / "mini_eln2.sqlite"
    _build_mini_eln2_db(db_path)
    cmd = [sys.executable, "-u", "-m", "eln_agent_v2.snapshot.eln2_replay_mcp", "--snapshot-db", str(db_path)]

    with StdioMCP("eln2", cmd, CallLog(), allowed_writes=set(), timeout=30.0, env=_subproc_env()) as mcp:
        gw = ElnGateway(mcp)
        proj = gw.harvest_project(5)
        assert proj.project_id == 5
        assert {it["id"] for it in proj.items} == {145, 146}
        assert any(v["value_type"] == "Hardness" and v["value"] == 9.43 for v in proj.values_by_item[145])

    q = {
        "id": "C04",
        "project_id": 5,
        "question": "Compare UNHT hardness of item 145 (Glass) and item 146 (Quarz).",
    }
    res_b0 = run_qa_arm(
        arm="B0_semantic",
        question=q,
        holdout=HoldoutSpec(allowed_projects=frozenset({5}), excluded_item_ids=frozenset({146})),
        upstream_cmd=cmd,
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        seed=1,
    )
    assert 145 in res_b0["retrieved_item_ids"]
    assert 146 not in res_b0["retrieved_item_ids"]

    llm_v2 = ScriptedLLM(
        [
            {
                "direct_answer": "Items [eln:item/145] (9.43 GPa on Glass) and [eln:item/146] (9.7 GPa on Quarz) are not comparable due to different substrates.",
                "evidence_table_md": "",
                "scope_limitations_md": "",
            }
        ]
    )
    res_v2 = run_qa_arm(
        arm="V2_guarded",
        question=q,
        holdout=HoldoutSpec(allowed_projects=frozenset({5})),
        upstream_cmd=cmd,
        zotero_cmd=[],
        llm=llm_v2,
        seed=1,
        site_profile="strict_si",
    )
    assert res_v2["guard_report"]["ok"] is True
    payload = json.loads(llm_v2.calls[0]["prompt"])
    assert payload["site_profile"] == "strict_si"
    assert any(p["status"] == "not_comparable" and "substrate" in p["mismatch_factors"] for p in payload["pairs"])

    u = UsageRow("mock", 20, 10, 0.05, 0.0, 0)
    llm_sql = ScriptedLLM(
        [
            ToolResponse(
                text="",
                json_payload=None,
                tool_calls=[{"id": "c1", "name": "sql_query", "arguments": {"sql": "SELECT item_id, value_num FROM item_values WHERE value_type = 'Hardness' ORDER BY item_id"}}],
                usage=u,
            ),
            ToolResponse(
                text="Hardness is 9.43 GPa [eln:item/145] and 9.7 GPa [eln:item/146].",
                json_payload=None,
                tool_calls=[],
                usage=u,
            ),
        ]
    )
    res_sql = run_qa_arm(
        arm="B3_text_to_sql",
        question=q,
        holdout=HoldoutSpec(allowed_projects=frozenset({5})),
        upstream_cmd=cmd,
        zotero_cmd=[],
        llm=llm_sql,
        seed=1,
    )
    assert set(res_sql["retrieved_item_ids"]) == {145, 146}
    assert "9.43 GPa" in res_sql["answer_md"]
