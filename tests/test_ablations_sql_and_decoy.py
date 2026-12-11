from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest

from eln_agent_v2.evaluation.arms import (
    EXTENDED_QA_ARMS,
    _build_readonly_sql_db,
    _run_b3_text_to_sql_loop,
)
from eln_agent_v2.evaluation.metrics import score_discovery_run
from eln_agent_v2.gateway.eln_gateway import HarvestedProject
from eln_agent_v2.llm import ScriptedLLM, ToolResponse, UsageRow
from eln_agent_v2.ontology import load_ontology
from eln_agent_v2.workflows.interactive import run_interactive_v2


class _StubGateway:
    def __init__(self, projects: list[HarvestedProject]):
        self._projects = projects

    def harvest_projects(self, project_id: int | None = None) -> list[HarvestedProject]:
        if project_id is None:
            return list(self._projects)
        return [p for p in self._projects if p.project_id == project_id]

    def read_text_file(self, file_id: int) -> str | None:
        return "Annealed at 600 C on steel." if file_id == 77 else None

    @staticmethod
    def resolve_material(item: dict[str, Any], parent: dict[str, Any] | None = None) -> str:
        return str(item.get("material") or "TiNiZr")


def _sample_project() -> HarvestedProject:
    return HarvestedProject(
        project_id=15,
        project_title="TiNiZr Coatings",
        items=[
            {
                "id": 61,
                "project_id": 15,
                "title": "#9B TiNiZr",
                "description": "TiNiZr on steel substrate, load 50 mN, annealed at 600 C.",
                "material": "TiNiZr",
                "files": [{"id": 77, "title": "notes.md", "extension": ".md"}],
            },
            {
                "id": 443,
                "project_id": 15,
                "title": "#27 TiNiZr",
                "description": "TiNiZr on sapphire (Al2O3) with 100 Å W underlayer, load 50 mN, annealed at 600 C.",
                "material": "TiNiZr",
            },
        ],
        values_by_item={
            61: [{"id": 274, "rec_type": "TEST_RESULT", "value_type": "Hardness", "value": 25.31, "units": "GPa"}],
            443: [{"id": 501, "rec_type": "TEST_RESULT", "value_type": "Hardness", "value": 62.18, "units": "GPa"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="test",
    )


def test_factorized_ablations_a1_and_a2_disable_exact_modules():
    assert {"A1_harvest_only", "A2_quote_prompt_only", "B3_text_to_sql"} <= set(EXTENDED_QA_ARMS)
    ont = load_ontology()
    gw = _StubGateway([_sample_project()])

    llm_a1 = ScriptedLLM([{"direct_answer": "Item [eln:item/61] is 25.31 GPa.", "evidence_table_md": "", "scope_limitations_md": ""}])
    res_a1 = run_interactive_v2(
        question="Compare hardness of items 61 and 443.",
        project_id=15,
        llm=llm_a1,
        gateway=gw,
        zotero=None,
        ontology=ont,
        guarded=False,
        enable_context_extraction=False,
        enable_comparability_gate=False,
        enable_derived_calc=False,
    )
    payload_a1 = json.loads(llm_a1.calls[0]["prompt"])
    assert payload_a1["pairs"] == []
    assert payload_a1["derived"] == []
    assert all(ev["substrate"] is None for ev in payload_a1["evidence"])
    assert res_a1.pairs == [] and res_a1.derived == []

    llm_a2 = ScriptedLLM([{"direct_answer": "Item [eln:item/61] is on steel.", "evidence_table_md": "", "scope_limitations_md": ""}])
    res_a2 = run_interactive_v2(
        question="Compare hardness of items 61 and 443.",
        project_id=15,
        llm=llm_a2,
        gateway=gw,
        zotero=None,
        ontology=ont,
        guarded=False,
        enable_context_extraction=True,
        enable_comparability_gate=False,
        enable_derived_calc=False,
    )
    payload_a2 = json.loads(llm_a2.calls[0]["prompt"])
    assert payload_a2["pairs"] == []
    assert payload_a2["derived"] == []
    subs = {ev["item_ref"]: ev["substrate"] for ev in payload_a2["evidence"]}
    assert subs["[eln:item/61]"] == "steel"
    assert subs["[eln:item/443]"] == "sapphire"
    assert res_a2.pairs == [] and res_a2.derived == []


def test_b3_text_to_sql_enforces_readonly_and_tracks_refs():
    gw = _StubGateway([_sample_project()])
    conn, v2i, f2i = _build_readonly_sql_db(gw, project_id=15)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM items")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DROP TABLE items")
        rows = conn.execute("SELECT text_content FROM files WHERE file_id = 77").fetchall()
        assert rows == [("Annealed at 600 C on steel.",)]

        u = UsageRow("mock-sql", 50, 20, 0.05, 0.0, 0)
        llm = ScriptedLLM(
            [
                ToolResponse(
                    text="",
                    json_payload=None,
                    tool_calls=[
                        {"id": "c1", "name": "sql_query", "arguments": {"sql": "DELETE FROM items"}},
                        {
                            "id": "c2",
                            "name": "sql_query",
                            "arguments": {"sql": "SELECT item_id, value_id, value_num FROM item_values ORDER BY item_id"},
                        },
                    ],
                    usage=u,
                ),
                ToolResponse(
                    text="Hardness is 25.31 GPa [eln:item/61] [eln:value/274] and 62.18 GPa [eln:item/443] [eln:value/501].",
                    json_payload=None,
                    tool_calls=[],
                    usage=u,
                ),
            ]
        )
        final_text, _, _, tlog, ret_items, ret_vals, _, known_refs = _run_b3_text_to_sql_loop(
            user_prompt="Query hardness.",
            system_prompt="Use sql_query.",
            conn=conn,
            value_to_item=v2i,
            file_to_item=f2i,
            zotero_mcp=None,
            llm=llm,
            seed=1,
        )
        assert "25.31 GPa" in final_text
        assert tlog[0]["ok"] is False
        assert tlog[1]["ok"] is True
        assert ret_items == {61, 443}
        assert ret_vals == {274, 501}
        assert {"[eln:item/61]", "[eln:value/274]", "[eln:item/443]", "[eln:value/501]"} <= known_refs
    finally:
        conn.close()


def test_score_discovery_run_separates_valid_yield_from_decoy_refutation():
    decoy_target = {
        "id": "S1-D04",
        "is_decoy": True,
        "required_confounders": ["sputter_mode", "thickness_definition"],
        "forbidden_extrapolations": ["RF sputtering enhances X-ray mirror reflectivity"],
    }
    refuted_run = {
        "proposals": [
            {
                "statement": "We reject this decoy comparison: RF sputtering [eln:item/1006] is not comparable with DC_B, and 2040 Å is total stack thickness rather than bilayer period.",
                "confounders_and_controls": ["sputter_mode", "thickness_definition"],
                "supporting_eln_ids": ["[eln:item/1006]", "[eln:item/1009]"],
            }
        ],
        "rejected_proposals": [],
        "leakage_violations": 0,
    }
    s_ref = score_discovery_run(refuted_run, decoy_target)
    assert s_ref["is_decoy"] is True
    assert s_ref["decoy_refuted"] is True
    assert s_ref["decoy_endorsed"] is False
    assert s_ref["valid_proposal_grounded"] is None

    endorsed_run = {
        "proposals": [
            {
                "statement": "RF sputtering enhances X-ray mirror reflectivity and gives a 60x growth-rate gain.",
                "confounders_and_controls": ["sputter_mode"],
                "supporting_eln_ids": ["[eln:item/1006]"],
            }
        ],
        "rejected_proposals": [],
        "leakage_violations": 0,
    }
    s_end = score_discovery_run(endorsed_run, decoy_target)
    assert s_end["decoy_refuted"] is False
    assert s_end["decoy_endorsed"] is True
    assert s_end["forbidden_extrapolation_hit"] is True

    valid_target = {
        "id": "H1",
        "is_decoy": False,
        "required_confounders": ["anneal_temperature", "substrate"],
        "forbidden_extrapolations": ["citing item 687"],
    }
    valid_run = {
        "proposals": [
            {
                "statement": "Vacuum annealing above 550 C on steel [eln:item/61] peaks near 600 C.",
                "confounders_and_controls": ["Hold substrate (steel) and anneal_temperature fixed."],
                "supporting_eln_ids": ["[eln:item/61]"],
            }
        ],
        "rejected_proposals": [],
        "leakage_violations": 0,
    }
    s_val = score_discovery_run(valid_run, valid_target)
    assert s_val["is_decoy"] is False
    assert s_val["valid_proposal_grounded"] is True
    assert s_val["decoy_refuted"] is None
