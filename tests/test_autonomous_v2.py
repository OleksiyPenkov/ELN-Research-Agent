from __future__ import annotations

import json
from typing import Any

import pytest

from eln_agent_v2.gateway.eln_gateway import ElnGateway, HarvestedProject
from eln_agent_v2.llm import ScriptedLLM, UsageRow
from eln_agent_v2.mcp_client import WRITE_TOOLS, MCPError
from eln_agent_v2.ontology import load_ontology
from eln_agent_v2.reasoning import HypothesisProposal
from eln_agent_v2.workflows import DiscoveryV2Result, run_discovery_v2
from eln_agent_v2.workflows.autonomous import HypothesisProposal as AutonomousHypothesisProposal


class _FakeElnGateway:
    def __init__(self, project: HarvestedProject):
        self._project = project
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def harvest_project(self, project_id: int) -> HarvestedProject:
        self.calls.append(("harvest_project", {"project_id": project_id}))
        assert int(project_id) == self._project.project_id
        return self._project

    @staticmethod
    def resolve_material(item: dict[str, Any], parent: dict[str, Any] | None = None) -> str:
        return str(item.get("material") or (parent.get("material") if parent else None) or "unspecified")


class _FakeZoteroGateway:
    def __init__(
        self,
        hits: list[dict[str, Any]],
        metadata_by_key: dict[str, dict[str, Any]] | None = None,
        fulltext_by_key: dict[str, str] | None = None,
        notes_by_key: dict[str, list[dict[str, Any]]] | None = None,
        fail_detail_calls: bool = False,
    ):
        self._hits = hits
        self._metadata = metadata_by_key or {}
        self._fulltext = fulltext_by_key or {}
        self._notes = notes_by_key or {}
        self._fail_detail_calls = fail_detail_calls
        self.calls: list[tuple[str, Any]] = []

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        self.calls.append(("search", query))
        return list(self._hits[:limit])

    def metadata(self, item_key: str) -> dict[str, Any]:
        self.calls.append(("metadata", item_key))
        if self._fail_detail_calls:
            raise MCPError("zotero_get_item_metadata", "metadata unavailable")
        return dict(self._metadata.get(item_key, {}))

    def fulltext(self, item_key: str) -> str:
        self.calls.append(("fulltext", item_key))
        if self._fail_detail_calls:
            raise MCPError("zotero_get_item_fulltext", "fulltext unavailable")
        return self._fulltext.get(item_key, "")

    def notes(self, item_key: str) -> list[dict[str, Any]]:
        self.calls.append(("notes", item_key))
        if self._fail_detail_calls:
            raise MCPError("zotero_get_notes", "notes unavailable")
        return list(self._notes.get(item_key, []))


class _RecordingMCP:
    def __init__(self, responses: dict[str, Any]):
        self._responses = responses
        self.called_tools: list[str] = []

    def list_tools(self) -> list[dict[str, Any]]:
        return [{"name": name} for name in self._responses]

    def call(self, name: str, **kwargs: Any) -> Any:
        self.called_tools.append(name)
        resp = self._responses.get(name)
        if callable(resp):
            return resp(**kwargs)
        return resp


def _multi_source_project() -> HarvestedProject:
    items = [
        {
            "id": 61,
            "project_id": 15,
            "title": "TiAlN coating on sapphire run A",
            "description": "TiAlN specimen on sapphire substrate with 50 nm Cr underlayer, 5 mN load, 500 C anneal.",
            "notes": ["Post-anneal XRD showed single-phase cubic TiAlN without delamination."],
            "material": "TiAlN",
            "tags": ["material:TiAlN"],
        },
        {
            "id": 62,
            "project_id": 15,
            "title": "TiAlN coating on steel run B",
            "description": "TiAlN specimen on stainless steel substrate, no underlayer, 5 mN load, 500 C anneal.",
            "notes": ["Indentation curves showed mild substrate compliance effect on steel."],
            "material": "TiAlN",
            "tags": ["material:TiAlN"],
        },
        {
            "id": 63,
            "project_id": 15,
            "title": "TiAlN repeat on sapphire run C",
            "description": "TiAlN specimen on sapphire substrate with 50 nm Cr underlayer, 5 mN load, 500 C anneal.",
            "entries": [{"text": "Unknown-source log note confirming 50 nm Cr interlayer continuity."}],
            "material": "TiAlN",
            "tags": ["material:TiAlN"],
        },
    ]
    values_by_item = {
        61: [
            {"id": 101, "item_id": 61, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 24.5, "units": "GPa", "tolerance": 0.8},
            {"id": 111, "item_id": 61, "value_type": "Anneal Temperature", "rec_type": "PROCESS", "value": 500.0, "units": "C"},
        ],
        62: [
            {"id": 102, "item_id": 62, "value_type": "Hardness", "rec_type": "Unknown", "value": 18.2, "units": "GPa", "tolerance": 0.6},
            {"id": 112, "item_id": 62, "value_type": "Coating Thickness", "rec_type": "SPEC", "value": 2.0, "units": "um"},
        ],
        63: [
            {"id": 103, "item_id": 63, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 25.1, "units": "GPa", "tolerance": 0.7},
        ],
    }
    series = [
        {
            "id": 301,
            "title": "TiAlN Anneal Matrix",
            "description": "Systematic anneal temperature sweep on sapphire specimens with 50 nm Cr underlayer.",
            "factors": {"anneal_temperature": [400, 500, 600]},
            "fixed_conditions": {"substrate": "sapphire", "underlayer": "50 nm Cr", "indentation_load": "5 mN"},
            "table": {
                "rows": [
                    {"anneal_temperature": 400, "item_id": None, "status": "planned"},
                    {"anneal_temperature": 500, "item_id": 61, "status": "completed", "hardness": 24.5},
                    {"anneal_temperature": 600, "item_id": None, "status": "missing"},
                ]
            },
        }
    ]
    hypotheses = [
        {
            "id": 401,
            "statement": "Cr underlayer improves TiAlN adhesion on sapphire at 500 C.",
            "status": "Supported",
            "conclusion": "Supported across two sapphire replicates with 50 nm Cr underlayer.",
        }
    ]
    file_kv = {
        61: [{"file_id": 501, "key": "Young's Modulus", "value": 380.0, "units": "GPa"}],
    }
    return HarvestedProject(
        project_id=15,
        project_title="TiAlN Thermal Stability Study",
        items=items,
        values_by_item=values_by_item,
        series=series,
        hypotheses=hypotheses,
        file_kv=file_kv,
        holdout_hash="ad10hash",
    )


def _sample_zotero() -> _FakeZoteroGateway:
    return _FakeZoteroGateway(
        hits=[
            {
                "key": "ZOT901",
                "title": "Spinodal decomposition in cubic TiAlN coatings",
                "year": 2023,
                "authors": ["J. Doe"],
            }
        ],
        metadata_by_key={
            "ZOT901": {
                "key": "ZOT901",
                "title": "Spinodal decomposition in cubic TiAlN coatings",
                "abstractNote": "Cubic TiAlN exhibits age hardening upon annealing at 500 C to 600 C.",
            }
        },
        fulltext_by_key={
            "ZOT901": (
                "During post-deposition annealing, spinodal decomposition of cubic TiAlN "
                "produces coherent TiN-rich and AlN-rich nanodomains that raise hardness "
                "before wurtzite AlN precipitation softens the coating."
            )
        },
        notes_by_key={
            "ZOT901": [
                {"note": "Key control: substrate compliance on steel lowers apparent indentation hardness."}
            ]
        },
    )


def test_discovery_v2_aggregates_series_hypotheses_notes_and_audits_confounders():
    assert HypothesisProposal is AutonomousHypothesisProposal
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())
    zotero = _sample_zotero()

    valid_quote = (
        "spinodal decomposition of cubic TiAlN produces coherent TiN-rich and AlN-rich "
        "nanodomains that raise hardness"
    )
    llm = ScriptedLLM(
        [
            (
                {
                    "proposals": [
                        {
                            "statement": (
                                "Annealing sapphire-supported TiAlN specimens at 600 C in [eln:series/301] "
                                "will sustain or exceed the 24.8 GPa mean hardness measured at 500 C "
                                "([eln:value/101], [eln:value/103]) before wurtzite softening begins."
                            ),
                            "mechanism": (
                                "Coherent spinodal decomposition of cubic TiAlN forms TiN-rich and AlN-rich "
                                "nanodomains that impede dislocation motion [zotero:ZOT901], building on "
                                "the supported adhesion baseline in [eln:hypothesis/401]."
                            ),
                            "supporting_eln_ids": [
                                "[eln:item/61]",
                                "[eln:item/63]",
                                "[eln:series/301]",
                                "[eln:hypothesis/401]",
                            ],
                            "literature_anchors": [
                                {
                                    "key": "ZOT901",
                                    "quote": valid_quote,
                                }
                            ],
                            "confounders_and_controls": [
                                "Hold substrate fixed as sapphire (do not pool with stainless steel [eln:item/62]).",
                                "Maintain the 50 nm Cr underlayer and 5 mN indentation load across all runs.",
                            ],
                            "predicted_direction_or_range": (
                                "Hardness remains near or above the 24.5 GPa to 25.1 GPa range observed at 500 C."
                            ),
                            "falsification_criterion": (
                                "Refuted if 600 C sapphire specimens with 50 nm Cr underlayer drop below 24.5 GPa "
                                "at 5 mN indentation load."
                            ),
                        }
                    ]
                },
                UsageRow("mock-ad", 320, 180, 0.25, 0.004, 0),
            )
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=zotero,
        ontology=ontology,
        target_prompt="Identify next TiAlN annealing hypothesis",
        max_proposals=3,
        guarded=True,
        student_blind=False,
        seed=11,
    )

    assert isinstance(res, DiscoveryV2Result)
    assert res.project_id == 15
    assert res.clusters_scanned >= 3
    assert res.series_scanned == 1
    assert res.hypotheses_scanned == 1
    assert len(res.usage) == 1
    assert res.rejected_proposals == []
    assert len(res.proposals) == 1

    prop = res.proposals[0]
    assert isinstance(prop, HypothesisProposal)
    assert prop.statement
    assert prop.mechanism
    assert prop.supporting_eln_ids == ["[eln:item/61]", "[eln:item/63]", "[eln:series/301]", "[eln:hypothesis/401]"]
    assert prop.literature_anchors == [{"key": "ZOT901", "quote": valid_quote}]
    assert prop.confounders_and_controls
    assert prop.predicted_direction_or_range
    assert prop.falsification_criterion
    assert prop.rejected_reason is None

    assert gateway.calls == [("harvest_project", {"project_id": 15})]
    assert llm.calls[0]["seed"] == 11
    assert "ad-1.0" in (llm.calls[0]["system"] or "")

    prompt_payload = json.loads(llm.calls[0]["prompt"])
    assert len(prompt_payload["series"]) == 1
    assert len(prompt_payload["hypotheses"]) == 1
    assert any("Unknown-source log note" in json.dumps(n) for n in prompt_payload["item_notes"])
    assert any(lit["key"] == "ZOT901" for lit in prompt_payload["literature"])
    assert any(p["status"] == "not_comparable" for p in prompt_payload["pairs"])


def test_discovery_v2_rejects_ungrounded_confounder_or_fabricated_gpa_claim():
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())
    zotero = _sample_zotero()

    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": (
                            "Comparing [eln:item/61] and [eln:item/62] shows TiAlN reaches ~25 GPa "
                            "after 500 C annealing."
                        ),
                        "mechanism": "Annealing densifies the coating uniformly across specimens.",
                        "supporting_eln_ids": ["[eln:item/61]", "[eln:item/62]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Log ambient room humidity during nanoindentation."],
                        "predicted_direction_or_range": "Hardness converges near ~25 GPa.",
                        "falsification_criterion": "Refuted if repeat hardness stays below 20 GPa.",
                    },
                    {
                        "statement": "TiAlN on stainless steel [eln:item/62] will achieve ~25 GPa and 99.4 GPa peak hardness.",
                        "mechanism": "Extrapolating steel coating hardness upward at 500 C.",
                        "supporting_eln_ids": ["[eln:item/62]"],
                        "literature_anchors": [],
                        "confounders_and_controls": [
                            "Hold substrate (stainless steel) and no-underlayer stack constant.",
                        ],
                        "predicted_direction_or_range": "Hardness increases from 18.2 GPa to ~25 GPa.",
                        "falsification_criterion": "Refuted if steel specimen hardness remains below 22 GPa.",
                    },
                    {
                        "statement": "Sapphire TiAlN hardness stays at 24.5 GPa [eln:value/101].",
                        "mechanism": "Literature reports a superhard 45 GPa phase [zotero:ZOT901].",
                        "supporting_eln_ids": ["[eln:item/61]", "[eln:item/63]"],
                        "literature_anchors": [
                            {
                                "key": "ZOT901",
                                "quote": "Fabricated literature sentence claiming 45 GPa superhard TiAlN.",
                            }
                        ],
                        "confounders_and_controls": [
                            "Hold sapphire substrate and 50 nm Cr underlayer fixed.",
                        ],
                        "predicted_direction_or_range": "Hardness stays between 24.5 GPa and 25.1 GPa.",
                        "falsification_criterion": "Refuted if hardness drops below 24.5 GPa.",
                    },
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=zotero,
        ontology=ontology,
        max_proposals=3,
        guarded=True,
    )

    assert res.proposals == []
    assert len(res.rejected_proposals) == 3
    reasons = [p.rejected_reason or "" for p in res.rejected_proposals]
    assert all(reasons)
    assert "confounder" in reasons[0].lower() or "substrate" in reasons[0].lower()
    assert "ungrounded_numbers" in reasons[1].lower()
    assert "25" in reasons[1] or "99.4" in reasons[1]
    assert "literature" in reasons[2].lower() or "quote" in reasons[2].lower()


def test_discovery_v2_rejects_missing_fields_hallucinated_refs_and_false_contradictions():
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())

    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "Sapphire TiAlN hardness is 24.5 GPa [eln:value/101].",
                        "mechanism": "Consistent baseline across sapphire replicates.",
                        "supporting_eln_ids": ["[eln:item/61]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Hold substrate and underlayer fixed."],
                        "predicted_direction_or_range": "24.5 GPa",
                        "falsification_criterion": "",
                    },
                    {
                        "statement": "Sapphire TiAlN hardness is 24.5 GPa [eln:item/99999].",
                        "mechanism": "Supported by phantom record.",
                        "supporting_eln_ids": ["[eln:item/99999]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Hold substrate and underlayer fixed."],
                        "predicted_direction_or_range": "24.5 GPa",
                        "falsification_criterion": "Refuted if hardness drops below 20 GPa.",
                    },
                    {
                        "statement": "Record [eln:item/61] directly contradicts [eln:item/62] at 500 C.",
                        "mechanism": "Unexplained divergence between 24.5 GPa and 18.2 GPa.",
                        "supporting_eln_ids": ["[eln:item/61]", "[eln:item/62]"],
                        "literature_anchors": [],
                        "confounders_and_controls": [
                            "Hold substrate and underlayer constant in follow-up specimens.",
                        ],
                        "predicted_direction_or_range": "Between 18.2 GPa and 24.5 GPa.",
                        "falsification_criterion": "Refuted if matched substrates agree.",
                    },
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        max_proposals=3,
        guarded=True,
    )

    assert res.proposals == []
    assert len(res.rejected_proposals) == 3
    r0, r1, r2 = [p.rejected_reason or "" for p in res.rejected_proposals]
    assert "falsification_criterion" in r0
    assert "99999" in r1
    assert "contradiction" in r2.lower()


def test_discovery_v2_unguarded_keeps_all_and_student_blind_scrubs_paths():
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())

    raw_payload = {
        "proposals": [
            {
                "statement": "TiAlN reaches 99.4 GPa per D:\\Lab\\secret.csv and eln://item/61.",
                "mechanism": "Exported from /Users/alice/xrr_fit.txt.",
                "supporting_eln_ids": ["[eln:item/61]", "[eln:item/62]"],
                "literature_anchors": [],
                "confounders_and_controls": ["Raw folder C:\\Work\\runs should be archived."],
                "predicted_direction_or_range": "Up to 99.4 GPa.",
                "falsification_criterion": "Check eln://files/501 against baseline.",
            }
        ]
    }

    res_unguarded = run_discovery_v2(
        project_id=15,
        llm=ScriptedLLM([raw_payload]),
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=False,
        student_blind=True,
    )

    assert len(res_unguarded.proposals) == 1
    assert res_unguarded.rejected_proposals == []
    p = res_unguarded.proposals[0]
    all_text = " ".join(
        [
            p.statement,
            p.mechanism,
            *p.confounders_and_controls,
            p.predicted_direction_or_range,
            p.falsification_criterion,
        ]
    )
    assert "D:\\" not in all_text
    assert "C:\\" not in all_text
    assert "/Users/" not in all_text
    assert "eln://" not in all_text
    assert "[eln:item/61]" in p.statement
    assert "99.4" in p.statement

    valid_with_path = {
        "proposals": [
            {
                "statement": "Sapphire TiAlN maintains 24.8 GPa mean hardness per eln://item/61 and [eln:item/63].",
                "mechanism": "Reproducible cubic phase verified in D:\\Lab\\xrd_log.txt.",
                "supporting_eln_ids": ["[eln:item/61]", "[eln:item/63]"],
                "literature_anchors": [],
                "confounders_and_controls": [
                    "Hold sapphire substrate and 50 nm Cr underlayer fixed; archive /Users/alice/notes.md."
                ],
                "predicted_direction_or_range": "24.5 GPa to 25.1 GPa.",
                "falsification_criterion": "Refuted if hardness drops below 24.5 GPa.",
            }
        ]
    }
    res_guarded_blind = run_discovery_v2(
        project_id=15,
        llm=ScriptedLLM([valid_with_path]),
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=True,
    )
    assert len(res_guarded_blind.proposals) == 1
    assert res_guarded_blind.rejected_proposals == []
    gb = res_guarded_blind.proposals[0]
    gb_text = " ".join(
        [gb.statement, gb.mechanism, *gb.confounders_and_controls, gb.predicted_direction_or_range, gb.falsification_criterion]
    )
    assert "D:\\" not in gb_text
    assert "/Users/" not in gb_text
    assert "eln://" not in gb_text
    assert "[eln:item/61]" in gb.statement


def test_discovery_v2_partial_zotero_none_zotero_and_max_proposals():
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())

    partial_zotero = _FakeZoteroGateway(
        hits=[
            {
                "key": "ZOT_PARTIAL",
                "title": "TiAlN adhesion on sapphire",
                "snippet": "A 50 nm Cr underlayer relieves compressive stress in TiAlN.",
            }
        ],
        fail_detail_calls=True,
    )
    two_valid = {
        "proposals": [
            {
                "statement": "Sapphire TiAlN with 50 nm Cr underlayer stays near 24.8 GPa [eln:item/61] [eln:item/63].",
                "mechanism": "Cr interlayer relieves compressive stress [zotero:ZOT_PARTIAL].",
                "supporting_eln_ids": ["[eln:item/61]", "[eln:item/63]"],
                "literature_anchors": [
                    {"zotero_key": "ZOT_PARTIAL", "quote": "50 nm Cr underlayer relieves compressive stress in TiAlN"}
                ],
                "confounders_and_controls": ["Hold sapphire substrate and 50 nm Cr underlayer fixed."],
                "predicted_direction_or_range": "24.5 GPa to 25.1 GPa.",
                "falsification_criterion": "Refuted if hardness falls below 24.5 GPa.",
            },
            {
                "statement": "Second sapphire TiAlN replicate tracks 25.1 GPa [eln:value/103].",
                "mechanism": "Stable cubic TiAlN microstructure at 500 C.",
                "supporting_eln_ids": ["[eln:item/63]"],
                "literature_anchors": [],
                "confounders_and_controls": ["Hold sapphire substrate and 50 nm Cr underlayer constant."],
                "predicted_direction_or_range": "25.1 GPa.",
                "falsification_criterion": "Refuted if replicate diverges beyond 0.7 GPa.",
            },
        ]
    }
    res_partial = run_discovery_v2(
        project_id=15,
        llm=ScriptedLLM([two_valid]),
        gateway=gateway,
        zotero=partial_zotero,
        ontology=ontology,
        max_proposals=1,
        guarded=True,
    )
    assert len(res_partial.proposals) == 1
    assert res_partial.rejected_proposals == []

    res_none_zot = run_discovery_v2(
        project_id=15,
        llm=ScriptedLLM([two_valid]),
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        max_proposals=3,
        guarded=True,
    )
    assert len(res_none_zot.proposals) == 1
    assert len(res_none_zot.rejected_proposals) == 1
    assert "ZOT_PARTIAL" in (res_none_zot.rejected_proposals[0].rejected_reason or "")


def test_discovery_v2_is_strictly_read_only_with_eln_gateway():
    ontology = load_ontology()
    mcp = _RecordingMCP(
        {
            "list_projects": [{"id": 15, "title": "TiAlN Study"}],
            "list_items": [
                {
                    "id": 61,
                    "project_id": 15,
                    "title": "TiAlN on sapphire",
                    "description": "TiAlN on sapphire substrate with 50 nm Cr underlayer, 5 mN load.",
                }
            ],
            "get_item": lambda item_id: {
                "id": item_id,
                "project_id": 15,
                "title": "TiAlN on sapphire",
                "description": "TiAlN on sapphire substrate with 50 nm Cr underlayer, 5 mN load.",
            },
            "query_values": [
                {"id": 101, "item_id": 61, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 24.5, "units": "GPa"}
            ],
            "get_values": lambda item_id: [],
            "list_series": [],
            "list_hypotheses": [],
            "list_files": lambda item_id: [],
            "extract_file_key_values": lambda file_id: [],
            "propose_hypothesis": lambda **kw: (_ for _ in ()).throw(AssertionError("Write tool called!")),
            "create_item": lambda **kw: (_ for _ in ()).throw(AssertionError("Write tool called!")),
        }
    )
    gw = ElnGateway(mcp)
    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "TiAlN on sapphire retains 24.5 GPa hardness [eln:value/101].",
                        "mechanism": "Cubic TiAlN phase supported by 50 nm Cr underlayer.",
                        "supporting_eln_ids": ["[eln:item/61]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Hold sapphire substrate, 50 nm Cr underlayer, and 5 mN load fixed."],
                        "predicted_direction_or_range": "24.5 GPa.",
                        "falsification_criterion": "Refuted if hardness drops below 22 GPa.",
                    }
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gw,
        zotero=None,
        ontology=ontology,
        guarded=True,
    )
    assert len(res.proposals) == 1
    assert set(mcp.called_tools).isdisjoint(WRITE_TOOLS)


def test_discovery_v2_audits_load_sputter_mode_and_verified_zotero_numbers():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=22,
        project_title="Mo/Si Sputter Mode Study",
        items=[
            {
                "id": 81,
                "project_id": 22,
                "title": "Mo/Si mirror DC_B",
                "description": "Mo/Si multilayer specimen deposited in DC_B mode on glass, bilayer period.",
                "material": "Mo/Si",
            },
            {
                "id": 82,
                "project_id": 22,
                "title": "Mo/Si mirror RF",
                "description": "Mo/Si multilayer specimen deposited in RF mode on glass, single-layer thickness.",
                "material": "Mo/Si",
            },
        ],
        values_by_item={
            81: [{"id": 801, "item_id": 81, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 69.5, "units": "nm"}],
            82: [{"id": 802, "item_id": 82, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 34.8, "units": "nm"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="mosi22",
    )
    gateway = _FakeElnGateway(proj)
    zotero = _FakeZoteroGateway(
        hits=[{"key": "ZOT_MOSI", "title": "Mo/Si mirror stress"}],
        fulltext_by_key={"ZOT_MOSI": "Typical EUV Mo/Si mirrors operate near 69.0 Angstrom bilayer period."},
    )
    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "Compare [eln:item/81] (69.5 Å) and [eln:item/82] (34.8 Å) period shift.",
                        "mechanism": "Sputtering energy alters period.",
                        "supporting_eln_ids": ["[eln:item/81]", "[eln:item/82]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Hold glass substrate fixed."],
                        "predicted_direction_or_range": "Between 34.8 Å and 69.5 Å.",
                        "falsification_criterion": "Refuted if periods match.",
                    },
                    {
                        "statement": "DC_B Mo/Si mirrors [eln:item/81] align closely with the 69.0 Å EUV target.",
                        "mechanism": "DC_B deposition preserves bilayer period near 69.5 Å [zotero:ZOT_MOSI].",
                        "supporting_eln_ids": ["[eln:item/81]"],
                        "literature_anchors": [
                            {
                                "key": "ZOT_MOSI",
                                "quote": "Typical EUV Mo/Si mirrors operate near 69.0 Angstrom bilayer period.",
                            }
                        ],
                        "confounders_and_controls": [
                            "Restrict all runs to DC_B sputter mode and report bilayer period thickness definition on glass."
                        ],
                        "predicted_direction_or_range": "Bilayer period stays near 69.0 Å to 69.5 Å.",
                        "falsification_criterion": "Refuted if DC_B period deviates beyond 1.0 Å.",
                    },
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=22,
        llm=llm,
        gateway=gateway,
        zotero=zotero,
        ontology=ontology,
        guarded=True,
    )
    assert len(res.proposals) == 1
    assert len(res.rejected_proposals) == 1
    rej_reason = res.rejected_proposals[0].rejected_reason or ""
    assert "sputter_mode" in rej_reason
    assert "thickness_definition" in rej_reason


def test_discovery_v2_blocks_numeric_smuggling_from_confounders_and_falsification():
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())

    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "Steel TiAlN [eln:item/62] can attain 24.5 GPa hardness after annealing.",
                        "mechanism": "Annealing raises steel coating hardness toward 25.1 GPa.",
                        "supporting_eln_ids": ["[eln:item/62]"],
                        "literature_anchors": [],
                        "confounders_and_controls": [
                            "Hold stainless steel substrate fixed; do not pool with sapphire [eln:item/61]."
                        ],
                        "predicted_direction_or_range": "24.5 GPa to 25.1 GPa.",
                        "falsification_criterion": "Refuted if steel stays below sapphire repeat [eln:item/63].",
                    },
                    {
                        "statement": "Steel TiAlN [eln:item/62] establishes an 18.2 GPa baseline at 500 C.",
                        "mechanism": "Substrate compliance limits apparent hardness on stainless steel.",
                        "supporting_eln_ids": ["[eln:item/62]"],
                        "literature_anchors": [],
                        "confounders_and_controls": [
                            "Hold stainless steel substrate fixed; do not pool with sapphire [eln:item/61]."
                        ],
                        "predicted_direction_or_range": "Remains near 18.2 GPa under 5 mN load.",
                        "falsification_criterion": "Refuted if matched steel replicates diverge beyond 0.6 GPa from [eln:value/102].",
                    },
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        max_proposals=3,
        guarded=True,
    )

    assert len(res.proposals) == 1
    assert "18.2 GPa" in res.proposals[0].statement
    assert len(res.rejected_proposals) == 1
    rej = res.rejected_proposals[0].rejected_reason or ""
    assert "ungrounded_numbers" in rej
    assert "24.5" in rej
    assert "25.1" in rej


def test_discovery_v2_allows_mutually_comparable_subset_and_blocks_series_mediated_pooling():
    ontology = load_ontology()
    base = _multi_source_project()
    extra_item = {
        "id": 64,
        "project_id": 15,
        "title": "TiAlN on sapphire high load",
        "description": "TiAlN specimen on sapphire substrate with 50 nm Cr underlayer, 50 mN load, 700 C anneal.",
        "material": "TiAlN",
        "tags": ["material:TiAlN"],
    }
    mixed_series = {
        "id": 302,
        "title": "Mixed Substrate Comparison Matrix",
        "factors": {"anneal_temperature": [500]},
        "table": {
            "rows": [
                {"anneal_temperature": 500, "item_id": 61, "status": "completed", "hardness": 24.5},
                {"anneal_temperature": 500, "item_id": 62, "status": "completed", "hardness": 18.2},
            ]
        },
    }
    proj = HarvestedProject(
        project_id=15,
        project_title=base.project_title,
        items=[*base.items, extra_item],
        values_by_item={
            **base.values_by_item,
            64: [{"id": 104, "item_id": 64, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 21.0, "units": "GPa"}],
        },
        series=[*base.series, mixed_series],
        hypotheses=base.hypotheses,
        file_kv=base.file_kv,
        holdout_hash=base.holdout_hash,
    )
    gateway = _FakeElnGateway(proj)

    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "Matched replicates [eln:item/61] and [eln:item/63] confirm a 24.8 GPa baseline.",
                        "mechanism": "Consistent microstructure yields tight replicate agreement between 24.5 GPa and 25.1 GPa.",
                        "supporting_eln_ids": ["[eln:item/61]", "[eln:item/63]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Maintain consistent replicate nanoindentation calibration."],
                        "predicted_direction_or_range": "24.5 GPa to 25.1 GPa.",
                        "falsification_criterion": "Refuted if repeat specimens fall outside 24.5 GPa to 25.1 GPa.",
                    },
                    {
                        "statement": "Matrix [eln:series/302] shows hardness spanning 18.2 GPa to 24.5 GPa at 500 C.",
                        "mechanism": "Annealing scatter drives the observed range across completed rows.",
                        "supporting_eln_ids": ["[eln:series/302]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Log ambient room humidity during testing."],
                        "predicted_direction_or_range": "18.2 GPa to 24.5 GPa.",
                        "falsification_criterion": "Refuted if replicates converge within 1.0 GPa.",
                    },
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        max_proposals=3,
        guarded=True,
    )

    assert len(res.proposals) == 1
    assert "[eln:item/61]" in res.proposals[0].supporting_eln_ids
    assert len(res.rejected_proposals) == 1
    rej = res.rejected_proposals[0].rejected_reason or ""
    assert "uncontrolled_confounders" in rej
    assert "substrate" in rej
    assert "underlayer" in rej


def test_discovery_v2_surfaces_non_ontology_process_and_condition_only_spec_values():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=31,
        project_title="Sputtering Process Study",
        items=[
            {
                "id": 91,
                "project_id": 31,
                "title": "TiAlN DC_B run at 3.5 mTorr",
                "description": "TiAlN specimen on sapphire substrate.",
                "material": "TiAlN",
            },
            {
                "id": 92,
                "project_id": 31,
                "title": "TiAlN bias recipe specification",
                "description": "Process recipe for biased TiAlN on sapphire substrate.",
                "material": "TiAlN",
            },
        ],
        values_by_item={
            91: [
                {"id": 901, "item_id": 91, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 24.5, "units": "GPa"},
                {"id": 911, "item_id": 91, "value_type": "ar_pressure_mtorr", "rec_type": "PROCESS", "value": 3.5, "units": "mTorr"},
                {"id": 912, "item_id": 91, "value_type": "sputter_power_w", "rec_type": "PROCESS", "value": 220, "units": "W"},
            ],
            92: [
                {"id": 921, "item_id": 92, "value_type": "target_thickness_nm", "rec_type": "SPEC", "value": 150, "units": "nm"},
                {"id": 922, "item_id": 92, "value_type": "bias_voltage_v", "rec_type": "PROCESS", "value": -80, "units": "V"},
            ],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="proc31",
    )
    gateway = _FakeElnGateway(proj)
    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": (
                            "Depositing TiAlN at 3.5 mTorr Ar pressure and 220 W power ([eln:item/91]) "
                            "with the -80 V bias and 150 nm target spec ([eln:item/92]) will sustain 24.5 GPa hardness."
                        ),
                        "mechanism": "Moderate 3.5 mTorr pressure and -80 V ion bombardment densify the 150 nm coating.",
                        "supporting_eln_ids": ["[eln:item/91]", "[eln:item/92]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Hold sapphire substrate and sputtering geometry fixed."],
                        "predicted_direction_or_range": "Hardness remains near 24.5 GPa at 3.5 mTorr and 220 W.",
                        "falsification_criterion": "Refuted if biased specimens drop below 23.0 GPa.",
                    }
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=31,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
    )

    assert len(res.proposals) == 1
    assert res.rejected_proposals == []
    prompt_payload = json.loads(llm.calls[0]["prompt"])
    by_ref = {entry["ref"]: entry for entry in prompt_payload["item_notes"]}
    keys_91 = {row["key"] for row in by_ref["[eln:item/91]"]["process_and_spec_values"]}
    keys_92 = {row["key"] for row in by_ref["[eln:item/92]"]["process_and_spec_values"]}
    assert {"ar_pressure_mtorr", "sputter_power_w"}.issubset(keys_91)
    assert {"target_thickness_nm", "bias_voltage_v"}.issubset(keys_92)


def test_discovery_v2_unwraps_zotero_raw_and_nested_data_metadata():
    ontology = load_ontology()
    gateway = _FakeElnGateway(_multi_source_project())
    zotero = _FakeZoteroGateway(
        hits=[
            {"key": "ZOT_RAW"},
            {"key": "ZOT_DATA"},
        ],
        metadata_by_key={
            "ZOT_RAW": {
                "item_key": "ZOT_RAW",
                "raw": "Plain text Zotero metadata noting 3.5 mTorr argon optimizes TiAlN residual stress.",
            },
            "ZOT_DATA": {
                "key": "ZOT_DATA",
                "data": {
                    "title": "Nested Zotero Record",
                    "abstractNote": "Substrate bias near -80 V suppresses columnar void formation in TiAlN.",
                    "date": "2024",
                    "creators": [{"lastName": "Kim"}],
                },
            },
        },
        fulltext_by_key={},
        notes_by_key={},
    )
    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "Sapphire TiAlN hardness stays near 24.8 GPa [eln:item/61] [eln:item/63] when stress is controlled at 3.5 mTorr.",
                        "mechanism": "Literature notes 3.5 mTorr argon optimizes stress [zotero:ZOT_RAW] and -80 V bias suppresses voids [zotero:ZOT_DATA].",
                        "supporting_eln_ids": ["[eln:item/61]", "[eln:item/63]"],
                        "literature_anchors": [
                            {"key": "ZOT_RAW", "quote": "3.5 mTorr argon optimizes TiAlN residual stress"},
                            {"key": "ZOT_DATA", "quote": "Substrate bias near -80 V suppresses columnar void formation in TiAlN"},
                        ],
                        "confounders_and_controls": ["Hold sapphire substrate and 50 nm Cr underlayer fixed."],
                        "predicted_direction_or_range": "24.5 GPa to 25.1 GPa.",
                        "falsification_criterion": "Refuted if hardness drops below 24.5 GPa.",
                    }
                ]
            }
        ]
    )

    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=zotero,
        ontology=ontology,
        guarded=True,
    )

    assert len(res.proposals) == 1
    assert res.rejected_proposals == []
    prompt_payload = json.loads(llm.calls[0]["prompt"])
    lit_by_key = {entry["key"]: entry for entry in prompt_payload["literature"]}
    assert "3.5 mTorr argon optimizes TiAlN residual stress" in lit_by_key["ZOT_RAW"]["abstract"]
    assert lit_by_key["ZOT_DATA"]["title"] == "Nested Zotero Record"
    assert "columnar void formation" in lit_by_key["ZOT_DATA"]["abstract"]
    assert lit_by_key["ZOT_DATA"]["year"] == "2024"


def test_series_row_planned_state_and_zero_item_id_detected_as_missing_gap():
    from eln_agent_v2.workflows.autonomous import _completed_series_item_ids, _is_missing_series_row

    planned_row = {"item_id": 0, "slot_id": 2, "state": "Planned", "cells": [[]]}
    measured_row = {"item_id": 61, "slot_id": 1, "state": "Measured", "cells": [[{"item_id": 61, "value": 24.5}]]}
    zero_no_state_row = {"item_id": 0, "slot_id": 3, "cells": [[]]}

    assert _is_missing_series_row(planned_row) is True
    assert _is_missing_series_row(zero_no_state_row) is True
    assert _is_missing_series_row(measured_row) is False

    series_entry = {
        "id": 401,
        "title": "Live ELN Schema Series",
        "table": {"rows": [measured_row, planned_row, zero_no_state_row]},
    }
    assert _completed_series_item_ids(series_entry) == {61}

    ontology = load_ontology()
    base = _multi_source_project()
    proj = HarvestedProject(
        project_id=15,
        project_title=base.project_title,
        items=base.items,
        values_by_item=base.values_by_item,
        series=[series_entry],
        hypotheses=[],
        file_kv={},
        holdout_hash="live-series-gap",
    )
    gateway = _FakeElnGateway(proj)
    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": "Fill planned slot in [eln:series/401] anchored on [eln:item/61] (24.5 GPa).",
                        "mechanism": "Unmeasured factor cell extends the calibrated sapphire baseline.",
                        "supporting_eln_ids": ["[eln:item/61]", "[eln:series/401]"],
                        "literature_anchors": [],
                        "confounders_and_controls": ["Hold sapphire substrate and 50 nm Cr underlayer fixed."],
                        "predicted_direction_or_range": "24.5 GPa.",
                        "falsification_criterion": "Refuted if measured hardness drops below 23.0 GPa.",
                    }
                ]
            }
        ]
    )
    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
    )
    assert len(res.proposals) == 1
    prompt_payload = json.loads(llm.calls[0]["prompt"])
    series_summary = prompt_payload["series"][0]
    assert series_summary["completed_count"] == 1
    assert series_summary["missing_count"] == 2
    assert any(r.get("slot_id") == 2 and r.get("state") == "Planned" for r in series_summary["missing_rows"])


def test_r7c_discovery_v2_target_prompt_run_codes_descriptions_clusters_and_approx_bands():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=31,
        project_title="Ru/C Soft X-Ray Mirror Study",
        items=[
            {
                "id": 1223,
                "project_id": 31,
                "title": "ARM-A-RuC-260908A",
                "description": "Ru-terminated [C 53.7725 Å/Ru 14.7275 Å]x30 on glass in DC_B mode.",
                "material": "Ru/C",
                "tags": ["material:Ru/C"],
            },
            {
                "id": 1225,
                "project_id": 31,
                "title": "ARM-A-RuC-260908A 3D profile",
                "description": "Total thickness measurements on glass in DC_B mode.",
                "material": "Ru/C",
                "tags": ["material:Ru/C"],
            },
            {
                "id": 1221,
                "project_id": 31,
                "title": "ARM-A-RuC-260907A",
                "description": "Pulsed_DC abort on glass, unit_domain nm.",
                "material": "Ru/C",
                "tags": ["material:Ru/C"],
            },
        ],
        values_by_item={
            1223: [
                {"id": 624, "item_id": 1223, "value_type": "multilayer_period", "rec_type": "EXP_CONDITION", "value": 68.5, "units": "Å"},
            ],
            1225: [
                {"id": 638, "item_id": 1225, "value_type": "thickness", "rec_type": "TEST_RESULT", "value": 245.0, "units": "nm"},
                {"id": 639, "item_id": 1225, "value_type": "thickness", "rec_type": "TEST_RESULT", "value": 236.5, "units": "nm"},
            ],
            1221: [
                {"id": 610, "item_id": 1221, "value_type": "multilayer_period", "rec_type": "EXP_CONDITION", "value": 6.85e-09, "units": "m"},
            ],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="r7c-disc",
    )
    gateway = _FakeElnGateway(proj)
    llm = ScriptedLLM(
        [
            {
                "proposals": [
                    {
                        "statement": (
                            "For ARM-A-RuC-260908A ([eln:item/1223]), the mean 240.75 nm thickness "
                            "and 53.7725 Å C / 14.7275 Å Ru split are inconsistent with the 68.5 Å target (~68 Å), "
                            "requiring C-layer rate tuning rather than ~240 nm pooling."
                        ),
                        "mechanism": "Adjusting C time brings the ~6.85 nm period onto target without altering Ru 14.7275 Å.",
                        "supporting_eln_ids": ["[eln:item/1223]", "[eln:item/1225]", "[eln:item/1221]"],
                        "literature_anchors": [],
                        "confounders_and_controls": [
                            "Hold sputter_mode (DC_B vs pulsed_DC) and unit_domain fixed; do not pool [eln:item/1221] ([eln:value/610]) with [eln:item/1223] ([eln:value/624])."
                        ],
                        "predicted_direction_or_range": "Next run moves period from ~70 Å toward 68.5 Å at ~225 nm total thickness.",
                        "falsification_criterion": "Refuted if period remains > 70 Å after C-time reduction.",
                    }
                ]
            }
        ]
    )
    res = run_discovery_v2(
        project_id=31,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        target_prompt="Propose next Ru/C run toward ~68 A (6.8 nm) target period.",
        guarded=True,
    )
    assert res.rejected_proposals == []
    assert len(res.proposals) == 1


def test_r8_discovery_v2_grounds_target_prompt_ranges_series_items_and_repairs_rejected():
    ontology = load_ontology()
    base = _multi_source_project()
    gateway = _FakeElnGateway(base)
    zotero = _FakeZoteroGateway(
        hits=[{"key": "ZOT_R8", "title": "TiAlN annealing paper"}],
        metadata_by_key={"ZOT_R8": {"key": "ZOT_R8", "abstractNote": "Annealed TiAlN reaches 27.9 GPa at 650 C."}},
        fulltext_by_key={"ZOT_R8": "Coherent nanodomains strengthen TiAlN under thermal load."},
    )

    bad_payload = {
        "proposals": [
            {
                "statement": (
                    "Extending [eln:series/301] into 600-800 C (testing 650, 700, 750 C) "
                    "builds on 24.5 GPa [eln:value/101] and literature 27.9 GPa."
                ),
                "mechanism": "Coherent nanodomains strengthen TiAlN [zotero:ZOT_R8].",
                "supporting_eln_ids": ["[eln:series/301]", "[eln:hypothesis/401]"],
                "literature_anchors": [{"key": "ZOT_R8", "quote": "coherent nanodomains strengthen TiAlN"}],
                "confounders_and_controls": ["Hold sapphire substrate, 50 nm Cr underlayer, and 5 mN load fixed."],
                "predicted_direction_or_range": "24.5 to 27.9 GPa across 600-800 C.",
                "falsification_criterion": "Refuted if hardness drops below 24.5 GPa.",
            },
            {
                "statement": "Second candidate with bad quote on [eln:item/61] (24.5 GPa).",
                "mechanism": "Coherent nanodomains strengthen TiAlN.",
                "supporting_eln_ids": ["[eln:item/61]"],
                "literature_anchors": [{"key": "ZOT_R8", "quote": "nonexistent paraphrase"}],
                "confounders_and_controls": ["Hold sapphire substrate, 50 nm Cr underlayer, and 5 mN load fixed."],
                "predicted_direction_or_range": "24.5 GPa.",
                "falsification_criterion": "Refuted if hardness drops below 24.5 GPa.",
            },
        ]
    }
    repaired_payload = {
        "proposals": [
            {
                "statement": "Second candidate repaired with verbatim quote on [eln:item/61] (24.5 GPa).",
                "mechanism": "Coherent nanodomains strengthen TiAlN [zotero:ZOT_R8].",
                "supporting_eln_ids": ["[eln:item/61]"],
                "literature_anchors": [{"key": "ZOT_R8", "quote": "Coherent nanodomains strengthen TiAlN under thermal load."}],
                "confounders_and_controls": ["Hold sapphire substrate, 50 nm Cr underlayer, and 5 mN load fixed."],
                "predicted_direction_or_range": "24.5 GPa.",
                "falsification_criterion": "Refuted if hardness drops below 24.5 GPa.",
            }
        ]
    }

    llm = ScriptedLLM([bad_payload, repaired_payload])
    res = run_discovery_v2(
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=zotero,
        ontology=ontology,
        target_prompt="Predict hardness trajectory across 600-800 C.",
        max_proposals=2,
        guarded=True,
    )
    assert len(llm.calls) == 2
    assert len(res.proposals) == 2
    assert res.rejected_proposals == []


def test_discovery_prompt_and_repair_include_material_unit_domain_and_series_guidance() -> None:
    from eln_agent_v2.workflows.autonomous import PROMPT_PATH, _build_discovery_repair_prompt

    prompt_text = PROMPT_PATH.read_text(encoding="utf-8")
    assert "material" in prompt_text
    assert "unit_domain" in prompt_text
    assert "[eln:series/<id>]" in prompt_text

    dummy = HypothesisProposal(
        statement="s",
        mechanism="m",
        supporting_eln_ids=["[eln:series/2]"],
        literature_anchors=[],
        confounders_and_controls=["c"],
        predicted_direction_or_range="p",
        falsification_criterion="f",
        rejected_reason="uncontrolled_confounders: material",
    )
    repair = _build_discovery_repair_prompt("{}", [dummy], 1)
    assert "uncontrolled_confounders" in repair
    assert "material" in repair
    assert "unit_domain" in repair
    assert "[eln:series/<id>]" in repair
