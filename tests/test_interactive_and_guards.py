from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from eln_agent_v2.gateway.eln_gateway import HarvestedProject
from eln_agent_v2.llm import ScriptedLLM, UsageRow
from eln_agent_v2.ontology import load_ontology
from eln_agent_v2.reasoning import DerivedMetric, EvidenceRecord, PairVerdict
from eln_agent_v2.reasoning.guards import GuardReport, scrub_paths, verify_synthesis
from eln_agent_v2.workflows import InteractiveV2Result, run_interactive_v2


class _FakeElnGateway:
    def __init__(self, projects: list[HarvestedProject]):
        self._projects = projects

    def harvest_projects(self, project_id: int | None = None) -> list[HarvestedProject]:
        if project_id is None:
            return list(self._projects)
        return [p for p in self._projects if p.project_id == project_id]

    @staticmethod
    def resolve_material(item: dict[str, Any], parent: dict[str, Any] | None = None) -> str:
        return str(item.get("material") or (parent.get("material") if parent else None) or "unspecified")


class _FakeZoteroGateway:
    def __init__(self, hits: list[dict[str, Any]]):
        self._hits = hits
        self.queries: list[str] = []

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        self.queries.append(query)
        return list(self._hits[:limit])


def _sample_harvested_project() -> HarvestedProject:
    items = [
        {
            "id": 61,
            "project_id": 15,
            "title": "TiAlN coating on sapphire",
            "description": "TiAlN specimen on sapphire substrate with 50 nm Cr underlayer, 5 mN load, 500 C anneal.",
            "material": "TiAlN",
            "tags": ["material:TiAlN"],
        },
        {
            "id": 62,
            "project_id": 15,
            "title": "TiAlN coating on steel",
            "description": "TiAlN specimen on stainless steel substrate, no underlayer, 5 mN load, 500 C anneal.",
            "material": "TiAlN",
            "tags": ["material:TiAlN"],
        },
        {
            "id": 63,
            "project_id": 15,
            "title": "TiAlN repeat on sapphire",
            "description": "TiAlN repeat specimen on sapphire substrate with 50 nm Cr underlayer, 5 mN load, 500 C anneal.",
            "material": "TiAlN",
            "tags": ["material:TiAlN"],
        },
    ]
    values_by_item = {
        61: [
            {"id": 101, "item_id": 61, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 24.5, "units": "GPa", "tolerance": 0.8},
        ],
        62: [
            {"id": 102, "item_id": 62, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 18.2, "units": "GPa", "tolerance": 0.6},
        ],
        63: [
            {"id": 103, "item_id": 63, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 25.1, "units": "GPa", "tolerance": 0.7},
        ],
    }
    return HarvestedProject(
        project_id=15,
        project_title="Hard Coatings Study",
        items=items,
        values_by_item=values_by_item,
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="deadbeef",
    )


def test_post_gen_guards_numeric_citation_contradiction_and_scrub():
    evidence = [
        EvidenceRecord(
            ref="[eln:value/101]",
            item_id=61,
            quantity_key="hardness",
            value=24.5,
            unit="GPa",
            tolerance=0.8,
            material="TiAlN",
            substrate="sapphire",
            underlayer="50 nm Cr",
            sputter_mode=None,
            thickness_definition=None,
            conditions={"indentation_load": (5.0, "mN"), "anneal_temperature": (500.0, "C")},
            source_kind="TEST_RESULT",
        ),
        EvidenceRecord(
            ref="[eln:value/102]",
            item_id=62,
            quantity_key="hardness",
            value=18.2,
            unit="GPa",
            tolerance=0.6,
            material="TiAlN",
            substrate="steel",
            underlayer=None,
            sputter_mode=None,
            thickness_definition=None,
            conditions={"indentation_load": (5.0, "mN"), "anneal_temperature": (500.0, "C")},
            source_kind="TEST_RESULT",
        ),
    ]
    derived = [
        DerivedMetric(
            op="mean",
            quantity_key="hardness",
            input_refs=("[eln:value/101]",),
            value=24.5,
            unit="GPa",
            skipped_incompatible_refs=("[eln:value/102]",),
        )
    ]
    not_comp_pair = PairVerdict(
        a_ref="[eln:value/101]",
        b_ref="[eln:value/102]",
        status="not_comparable",
        mismatch_factors=("substrate", "underlayer"),
        numeric_gap=None,
        notes=(),
    )

    bad_draft = (
        "TiAlN hardness reached 99.4 GPa according to [eln:item/99999] and [eln:item/61]. "
        "Record [eln:item/61] directly contradicts [eln:item/62]. "
        "Raw file stored at D:\\MultilayerLab\\secret.txt and /Users/alice/raw.csv via eln://item/61."
    )

    rep = verify_synthesis(bad_draft, evidence, derived, [not_comp_pair], {"[eln:item/61]"}, student_blind=True)
    assert isinstance(rep, GuardReport)
    assert not rep.ok
    assert any("99.4" in n for n in rep.ungrounded_numbers)
    assert any("99999" in c for c in rep.hallucinated_citations)
    assert rep.false_contradictions
    assert len(rep.leaked_paths) >= 3

    scrubbed = scrub_paths(bad_draft)
    assert "D:\\" not in scrubbed
    assert "/Users/" not in scrubbed
    assert "eln://" not in scrubbed
    assert "[eln:item/61]" in scrubbed


def test_verify_synthesis_allows_grounded_numbers_rounding_normalized_refs_and_valid_explanations():
    evidence = [
        EvidenceRecord(
            ref="[eln:value/1]",
            item_id=61,
            quantity_key="hardness",
            value=24500.0,
            unit="MPa",
            tolerance=500.0,
            material="Al2O3",
            substrate="Si(100)",
            underlayer="50 nm Cr",
            sputter_mode="DC_B",
            thickness_definition=None,
            conditions={"indentation_load": (5.0, "mN"), "anneal_temperature": (500.0, "C")},
            source_kind="TEST_RESULT",
        ),
        EvidenceRecord(
            ref="[eln:value/2]",
            item_id=62,
            quantity_key="hardness",
            value=21.3333333,
            unit="GPa",
            tolerance=0.4,
            material="W/B4C",
            substrate="glass",
            underlayer=None,
            sputter_mode="DC_B",
            thickness_definition=None,
            conditions={"indentation_load": (5.0, "mN")},
            source_kind="TEST_RESULT",
        ),
    ]
    derived = [
        DerivedMetric(
            op="mean",
            quantity_key="hardness",
            input_refs=("[eln:value/1]",),
            value=24.5,
            unit="GPa",
            skipped_incompatible_refs=("[eln:value/2]",),
        ),
        DerivedMetric(
            op="delta",
            quantity_key="hardness",
            input_refs=("[eln:value/1]", "[eln:value/2]"),
            value=-3.1666667,
            unit="GPa",
            skipped_incompatible_refs=(),
        ),
    ]
    not_comp = PairVerdict(
        a_ref="[eln:value/1]",
        b_ref="[eln:value/2]",
        status="not_comparable",
        mismatch_factors=("material", "substrate", "underlayer", "anneal_temperature"),
        numeric_gap=None,
        notes=(),
    )

    good_draft = (
        "## 1. Direct Answer\n\n"
        "1. Al2O3 on Si(100) with a 50 nm Cr underlayer measured 24.5 GPa (24500 MPa) at 5 mN and 500 C "
        "[eln:value/1] [eln:item/61], matching prior literature [zotero:REFKEY7].\n"
        "2. W/B4C on glass measured 21.33 GPa (±0.4 GPa) [eln:value/2] [eln:item/62].\n"
        "3. Records [eln:item/61] and [eln:item/62] are not comparable due to different materials and substrates, "
        "so this difference is not a contradiction.\n"
    )
    rep = verify_synthesis(
        good_draft,
        evidence,
        derived,
        [not_comp],
        {"eln:item/61", "zotero:REFKEY7"},
        student_blind=True,
    )
    assert rep.ok, f"Expected clean GuardReport, got: {rep}"

    conflict_pair = PairVerdict(
        a_ref="[eln:value/1]",
        b_ref="[eln:value/2]",
        status="comparable_conflict",
        mismatch_factors=(),
        numeric_gap=3.17,
        notes=(),
    )
    genuine_conflict_draft = (
        "Record [eln:item/61] (24.5 GPa) conflicts with [eln:item/62] (21.33 GPa) with a gap of 3.17 GPa."
    )
    rep_conflict = verify_synthesis(
        genuine_conflict_draft,
        evidence,
        derived,
        [conflict_pair],
        {"[eln:item/61]", "[eln:item/62]"},
        student_blind=False,
    )
    assert rep_conflict.ok, f"Expected genuine comparable_conflict to pass, got: {rep_conflict}"


def test_run_interactive_v2_retries_once_then_falls_back_deterministically():
    ontology = load_ontology()
    gateway = _FakeElnGateway([_sample_harvested_project()])

    repaired_llm = ScriptedLLM(
        [
            (
                {
                    "direct_answer": "TiAlN hardness was 99.4 GPa [eln:item/61].",
                    "evidence_table_md": "",
                    "scope_limitations_md": "- Limited to project 15.",
                },
                UsageRow("mock-model", 100, 40, 0.1, 0.001, 0),
            ),
            (
                {
                    "direct_answer": (
                        "TiAlN on sapphire with 50 nm Cr underlayer had hardness 24.5 GPa [eln:value/101] "
                        "and 25.1 GPa [eln:value/103] (mean 24.8 GPa). "
                        "TiAlN on steel measured 18.2 GPa [eln:value/102] and is not comparable to [eln:value/101] "
                        "due to substrate and underlayer differences."
                    ),
                    "evidence_table_md": "",
                    "scope_limitations_md": "- Sapphire and steel specimens are not directly comparable.",
                },
                UsageRow("mock-model", 140, 60, 0.12, 0.002, 0),
            ),
        ]
    )

    res_repaired = run_interactive_v2(
        question="What is the TiAlN hardness across substrates?",
        project_id=15,
        llm=repaired_llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
        seed=42,
    )
    assert isinstance(res_repaired, InteractiveV2Result)
    assert res_repaired.retry_count == 1
    assert len(repaired_llm.calls) == 2
    assert len(res_repaired.usage) == 2
    assert res_repaired.guard_report.ok is True
    assert "24.8 GPa" in res_repaired.direct_answer
    assert "99.4" in repaired_llm.calls[1]["prompt"]
    assert repaired_llm.calls[0]["seed"] == 42

    stubborn_llm = ScriptedLLM(
        [
            {
                "direct_answer": "Hardness is 99.4 GPa [eln:item/99999]; [eln:item/61] contradicts [eln:item/62].",
                "evidence_table_md": "| Ref | Val |\n|---|---|\n| [eln:item/99999] | 99.4 |",
                "scope_limitations_md": "- Raw path D:\\Lab\\secret.csv",
            },
            {
                "direct_answer": "Still 88.8 GPa [eln:item/88888]; [eln:item/61] conflicts with [eln:item/62].",
                "evidence_table_md": "| Ref | Val |\n|---|---|\n| [eln:item/88888] | 88.8 |",
                "scope_limitations_md": "- Still leaking eln://item/61",
            },
            {
                "direct_answer": "Should never be called a third time.",
                "evidence_table_md": "",
                "scope_limitations_md": "",
            },
        ]
    )

    res_fallback = run_interactive_v2(
        question="What is the TiAlN hardness across substrates?",
        project_id=15,
        llm=stubborn_llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=True,
        seed=7,
    )
    assert res_fallback.retry_count == 1
    assert len(stubborn_llm.calls) == 2
    assert len(res_fallback.usage) == 2
    assert res_fallback.guard_report.ok is True
    assert "99.4" not in res_fallback.full_markdown
    assert "88.8" not in res_fallback.full_markdown
    assert "99999" not in res_fallback.full_markdown
    assert "D:\\" not in res_fallback.full_markdown
    assert "eln://" not in res_fallback.full_markdown
    assert "[eln:value/101]" in res_fallback.full_markdown
    assert "## Direct Answer" in res_fallback.full_markdown
    assert "## Evidence Table" in res_fallback.full_markdown
    assert "## Scope & Limitations" in res_fallback.full_markdown


def test_run_interactive_v2_unguarded_silent_audit_and_student_blind_scrub():
    ontology = load_ontology()
    gateway = _FakeElnGateway([_sample_harvested_project()])
    bad_llm = ScriptedLLM(
        [
            {
                "direct_answer": (
                    "Fabricated 77.7 GPa from [eln:item/99999], path D:\\Data\\run1.csv and eln://item/61."
                ),
                "evidence_table_md": "| Ref | Source |\n|---|---|\n| eln://item/61 | /Users/bob/run1.csv |",
                "scope_limitations_md": "- Local copy at C:\\Work\\notes.md and eln://files/55.",
            }
        ]
    )

    res = run_interactive_v2(
        question="Summarize TiAlN hardness.",
        project_id=15,
        llm=bad_llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=False,
        student_blind=True,
    )
    assert res.retry_count == 0
    assert len(bad_llm.calls) == 1
    assert not res.guard_report.ok
    assert any("77.7" in n for n in res.guard_report.ungrounded_numbers)
    assert any("99999" in c for c in res.guard_report.hallucinated_citations)
    assert res.guard_report.leaked_paths
    assert "77.7" in res.direct_answer

    for section in (res.direct_answer, res.evidence_table_md, res.scope_limitations_md, res.full_markdown):
        assert "D:\\" not in section
        assert "C:\\" not in section
        assert "/Users/" not in section
        assert "eln://" not in section
    assert "[eln:item/61]" in res.direct_answer
    assert "[eln:item/61]" in res.evidence_table_md


def test_run_interactive_v2_loads_ir10_prompt_and_zotero_anchors():
    ontology = load_ontology()
    gateway = _FakeElnGateway([_sample_harvested_project()])
    zotero = _FakeZoteroGateway(
        [
            {
                "key": "ZOT8842A",
                "title": "Thermal stability of TiAlN coatings",
                "year": 2024,
                "authors": ["A. Researcher"],
            }
        ]
    )
    llm = ScriptedLLM(
        [
            {
                "direct_answer": (
                    "TiAlN on sapphire measured 24.5 GPa [eln:value/101] and 25.1 GPa [eln:value/103] "
                    "(mean 24.8 GPa), consistent with prior TiAlN annealing reports [zotero:ZOT8842A]."
                ),
                "evidence_table_md": "",
                "scope_limitations_md": "- Compared sapphire specimens at 5 mN and 500 C.",
            }
        ]
    )

    res = run_interactive_v2(
        question="TiAlN hardness on sapphire",
        project_id=15,
        llm=llm,
        gateway=gateway,
        zotero=zotero,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    assert res.guard_report.ok is True
    assert res.retry_count == 0
    assert zotero.queries == ["TiAlN hardness on sapphire"]
    assert llm.calls[0]["system"] is not None
    assert "ir-1.0" in llm.calls[0]["system"]
    assert "ZOT8842A" in llm.calls[0]["prompt"]
    assert "[zotero:ZOT8842A]" in res.direct_answer


def test_parent_condition_inheritance_and_forward_slash_scrub():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=20,
        project_title="Mirror Study",
        items=[
            {
                "id": 70,
                "project_id": 20,
                "parent_id": None,
                "title": "Mo/Si mirror deposited in DC_B mode",
                "description": "Mo/Si multilayer specimen.",
                "material": "Mo/Si",
            },
            {
                "id": 71,
                "project_id": 20,
                "parent_id": 70,
                "title": "XRR measurement",
                "description": "Measured after anneal.",
                "material": "Mo/Si",
            },
        ],
        values_by_item={
            70: [
                {"id": 201, "item_id": 70, "value_type": "Anneal Temperature", "rec_type": "PROCESS", "value": 400.0, "units": "C"},
            ],
            71: [
                {"id": 202, "item_id": 71, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 69.5, "units": "nm"},
            ],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="abc123",
    )
    gateway = _FakeElnGateway([proj])
    llm = ScriptedLLM(
        [
            {
                "direct_answer": "Mo/Si period is 69.5 Å at 400 C [eln:value/202] [eln:item/71].",
                "evidence_table_md": "",
                "scope_limitations_md": "- Raw export at F:/raw/scan71.xrdml.",
            }
        ]
    )

    res = run_interactive_v2(
        question="What is the Mo/Si period?",
        project_id=20,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=False,
        student_blind=True,
    )
    assert len(res.evidence) == 1
    assert res.evidence[0].sputter_mode == "DC_B"
    assert res.evidence[0].conditions["anneal_temperature"] == (400.0, "C")
    assert res.guard_report.leaked_paths == ["F:/raw/scan71.xrdml"]
    assert "F:/" not in res.scope_limitations_md
    assert "F:/" not in res.full_markdown


def test_guards_edge_cases_bare_ref_period_and_mixed_clause_contradiction():
    evidence = [
        EvidenceRecord(
            ref="[eln:value/1]",
            item_id=61,
            quantity_key="hardness",
            value=24.5,
            unit="GPa",
            tolerance=None,
            material="TiAlN",
            substrate="sapphire",
            underlayer=None,
            sputter_mode=None,
            thickness_definition=None,
            conditions={},
            source_kind="TEST_RESULT",
        ),
        EvidenceRecord(
            ref="[eln:value/2]",
            item_id=62,
            quantity_key="hardness",
            value=18.2,
            unit="GPa",
            tolerance=None,
            material="TiAlN",
            substrate="steel",
            underlayer=None,
            sputter_mode=None,
            thickness_definition=None,
            conditions={},
            source_kind="TEST_RESULT",
        ),
    ]
    not_comp = PairVerdict(
        a_ref="[eln:value/1]",
        b_ref="[eln:value/2]",
        status="not_comparable",
        mismatch_factors=("substrate",),
        numeric_gap=None,
        notes=(),
    )

    bare_ref_draft = "Hardness was 24.5 GPa per eln:item/61."
    rep_bare = verify_synthesis(bare_ref_draft, evidence, [], [not_comp], {"eln:item/61"})
    assert rep_bare.ok, f"Bare ref before period should pass, got: {rep_bare}"

    mixed_clause = (
        "There is no contradiction within sapphire runs, but [eln:item/61] contradicts [eln:item/62]."
    )
    rep_mixed = verify_synthesis(mixed_clause, evidence, [], [not_comp], {"[eln:item/61]", "[eln:item/62]"})
    assert not rep_mixed.ok
    assert rep_mixed.false_contradictions


def test_numeric_guard_checks_subheadings_and_evidence_table_but_skips_scope():
    evidence = [
        EvidenceRecord(
            ref="[eln:value/101]",
            item_id=61,
            quantity_key="hardness",
            value=24.5,
            unit="GPa",
            tolerance=0.8,
            material="TiAlN",
            substrate="sapphire",
            underlayer=None,
            sputter_mode=None,
            thickness_definition=None,
            conditions={},
            source_kind="TEST_RESULT",
        )
    ]

    draft_with_subheading = (
        "## Direct Answer\n\n"
        "### Sapphire Summary\n"
        "TiAlN hardness was 99.4 GPa [eln:value/101].\n\n"
        "## Evidence & Provenance Table\n\n"
        "| Ref | Value |\n"
        "|---|---|\n"
        "| [eln:value/101] | 88.7 GPa |\n\n"
        "## Scope & Limitations\n\n"
        "- Limited to project 15 across 3 batches.\n"
    )
    rep = verify_synthesis(draft_with_subheading, evidence, [], [], {"[eln:value/101]", "[eln:item/61]"})
    assert not rep.ok
    assert "99.4" in rep.ungrounded_numbers
    assert "88.7" in rep.ungrounded_numbers
    assert "15" not in rep.ungrounded_numbers
    assert "3" not in rep.ungrounded_numbers

    clean_draft = (
        "## Direct Answer\n\n"
        "### Sapphire Summary\n"
        "TiAlN hardness was 24.5 ± 0.8 GPa [eln:value/101].\n\n"
        "## Evidence Table\n\n"
        "| Ref | Value |\n"
        "|---|---|\n"
        "| [eln:value/101] | 24.5 GPa |\n\n"
        "## Scope & Limitations\n\n"
        "- Limited to project 15.\n"
    )
    rep_clean = verify_synthesis(clean_draft, evidence, [], [], {"[eln:value/101]", "[eln:item/61]"})
    assert rep_clean.ok, f"Expected clean report, got: {rep_clean}"


def test_cof_linear_slope_reciprocal_unit_deterministic_fallback_passes():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=30,
        project_title="Tribology Study",
        items=[
            {
                "id": 81,
                "project_id": 30,
                "title": "DLC coating annealed at 200 C",
                "description": "DLC specimen on steel substrate annealed at 200 C.",
                "material": "DLC",
            },
            {
                "id": 82,
                "project_id": 30,
                "title": "DLC coating annealed at 400 C",
                "description": "DLC specimen on steel substrate annealed at 400 C.",
                "material": "DLC",
            },
        ],
        values_by_item={
            81: [{"id": 301, "item_id": 81, "value_type": "COF", "rec_type": "TEST_RESULT", "value": 0.25, "units": ""}],
            82: [{"id": 302, "item_id": 82, "value_type": "COF", "rec_type": "TEST_RESULT", "value": 0.15, "units": ""}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="cof123",
    )
    gateway = _FakeElnGateway([proj])
    stubborn_llm = ScriptedLLM(
        [
            {"direct_answer": "COF was 9.99 [eln:item/99999].", "evidence_table_md": "", "scope_limitations_md": ""},
            {"direct_answer": "COF was 8.88 [eln:item/88888].", "evidence_table_md": "", "scope_limitations_md": ""},
        ]
    )

    res = run_interactive_v2(
        question="How does DLC COF trend with annealing temperature?",
        project_id=30,
        llm=stubborn_llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    assert any(m.op == "linear_slope" and m.unit == "1/C" for m in res.derived)
    assert "1/C" in res.direct_answer
    assert res.guard_report.ok is True, f"Deterministic fallback failed guard: {res.guard_report}"


def test_stage1_multilayer_period_does_not_leak_into_conditions():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=40,
        project_title="Mo/Si Mirrors",
        items=[
            {
                "id": 91,
                "project_id": 40,
                "title": "Mo/Si mirror run A, period 69.5 Å",
                "description": "Mo/Si multilayer specimen deposited in DC_B mode with period 69.5 Å.",
                "material": "Mo/Si",
            },
            {
                "id": 92,
                "project_id": 40,
                "title": "Mo/Si mirror run B, period 75.0 Å",
                "description": "Mo/Si multilayer specimen deposited in DC_B mode with period 75.0 Å.",
                "material": "Mo/Si",
            },
        ],
        values_by_item={
            91: [{"id": 401, "item_id": 91, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 69.5, "units": "Å"}],
            92: [{"id": 402, "item_id": 92, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 75.0, "units": "Å"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="mosi40",
    )
    gateway = _FakeElnGateway([proj])
    llm = ScriptedLLM(
        [
            {
                "direct_answer": (
                    "Mo/Si period was 69.5 Å [eln:value/401] and 75.0 Å [eln:value/402], "
                    "which is a comparable conflict with a gap of 5.5 Å."
                ),
                "evidence_table_md": "",
                "scope_limitations_md": "- Both runs use DC_B mode on default glass substrates.",
            }
        ]
    )

    res = run_interactive_v2(
        question="Compare Mo/Si periods between runs A and B.",
        project_id=40,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    assert len(res.evidence) == 2
    assert all("multilayer_period" not in rec.conditions for rec in res.evidence)
    assert len(res.pairs) == 1
    assert res.pairs[0].status == "comparable_conflict"
    assert res.pairs[0].numeric_gap == pytest.approx(5.5)
    assert res.guard_report.ok is True


def test_bare_path_and_uri_prefixes_are_detected_and_scrubbed():
    draft = "Avoid D:\\ or C:/ or /Users/ or eln:// strings."
    rep = verify_synthesis(draft, [], [], [], set(), student_blind=True)
    assert not rep.ok
    assert "D:\\" in rep.leaked_paths
    assert "C:/" in rep.leaked_paths
    assert "/Users/" in rep.leaked_paths
    assert "eln://" in rep.leaked_paths

    scrubbed = scrub_paths(draft)
    assert "D:\\" not in scrubbed
    assert "C:/" not in scrubbed
    assert "/Users/" not in scrubbed
    assert "eln://" not in scrubbed


def test_prefixed_bracketed_citations_extract_full_ids_without_backtracking():
    from eln_agent_v2.reasoning.guards import _extract_refs_from_text

    refs_valid = _extract_refs_from_text("Hardness was 24.5 GPa [see eln:item/61] and [cf. zotero:OPENMIR1].")
    assert [norm for _, norm in refs_valid] == ["eln:item/61", "zotero:OPENMIR1"]

    refs_bad = _extract_refs_from_text("Hardness was 24.5 GPa [see eln:item/99999].")
    assert [norm for _, norm in refs_bad] == ["eln:item/99999"]

    evidence = [
        EvidenceRecord(
            ref="[eln:value/1]",
            item_id=61,
            quantity_key="hardness",
            value=24.5,
            unit="GPa",
            tolerance=None,
            material="TiAlN",
            substrate="sapphire",
            underlayer=None,
            sputter_mode=None,
            thickness_definition=None,
            conditions={},
            source_kind="TEST_RESULT",
        )
    ]
    rep_ok = verify_synthesis("Hardness was 24.5 GPa [see eln:item/61].", evidence, [], [], {"[eln:item/61]"})
    assert rep_ok.ok, f"Expected prefixed valid bracketed ref to pass, got: {rep_ok}"

    rep_bad = verify_synthesis("Hardness was 24.5 GPa [see eln:item/99999].", evidence, [], [], {"[eln:item/61]"})
    assert not rep_bad.ok
    assert rep_bad.hallucinated_citations == ["eln:item/99999"]


def test_interactive_v2_selective_stage2_feeds_comparability_and_logs_usage():
    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=55,
        project_title="Prose Context Study",
        items=[
            {
                "id": 801,
                "project_id": 55,
                "title": "Ceramic base run",
                "description": "ceramic Al2O3 base plate, half-millinewton probe",
                "material": "TiAlN",
            },
            {
                "id": 802,
                "project_id": 55,
                "title": "Steel control run",
                "description": "TiAlN on steel, load 50 mN, 400 C anneal, DC_B",
                "material": "TiAlN",
            },
        ],
        values_by_item={
            801: [
                {
                    "id": 501,
                    "item_id": 801,
                    "value_type": "Hardness",
                    "rec_type": "TEST_RESULT",
                    "value": 24.5,
                    "units": "GPa",
                }
            ],
            802: [
                {
                    "id": 502,
                    "item_id": 802,
                    "value_type": "Hardness",
                    "rec_type": "TEST_RESULT",
                    "value": 18.2,
                    "units": "GPa",
                }
            ],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="stage2int55",
    )
    gateway = _FakeElnGateway([proj])

    stage2_usage = UsageRow("stage2-parser", 45, 18, 0.04, 0.0003, 0)
    synth_usage = UsageRow("synth-model", 120, 40, 0.12, 0.0012, 0)

    llm = ScriptedLLM(
        [
            (
                {
                    "attributes": [
                        {
                            "field": "substrate",
                            "value": "Al2O3",
                            "unit": None,
                            "verbatim_span": "ceramic Al2O3 base plate",
                        },
                        {
                            "field": "indentation_load",
                            "value": 0.5,
                            "unit": "mN",
                            "verbatim_span": "half-millinewton probe",
                        },
                    ]
                },
                stage2_usage,
            ),
            (
                {
                    "direct_answer": (
                        "TiAlN on Al2O3 measured 24.5 GPa [eln:value/501] and TiAlN on steel measured "
                        "18.2 GPa [eln:value/502]; they are not comparable due to substrate and indentation_load differences."
                    ),
                    "evidence_table_md": "",
                    "scope_limitations_md": "- Al2O3 and steel runs differ in substrate and load.",
                },
                synth_usage,
            ),
        ]
    )

    res = run_interactive_v2(
        question="Compare TiAlN hardness on Al2O3 vs steel.",
        project_id=55,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
        seed=11,
        enable_stage2_parser=True,
    )

    assert len(llm.calls) == 2
    assert llm.calls[0]["seed"] == 11
    assert llm.calls[1]["seed"] == 11
    assert "ceramic Al2O3 base plate" in llm.calls[0]["prompt"]
    rec_801 = next(r for r in res.evidence if r.item_id == 801)
    assert rec_801.substrate == "Al2O3"
    assert rec_801.conditions["indentation_load"] == (0.5, "mN")
    assert len(res.pairs) == 1
    assert res.pairs[0].status == "not_comparable"
    assert "substrate" in res.pairs[0].mismatch_factors
    assert "indentation_load" in res.pairs[0].mismatch_factors
    assert res.usage == [stage2_usage, synth_usage]
    assert res.guard_report.ok is True

    def failing_stage2_then_ok_synth(prompt: str, schema: dict[str, Any]):
        if "attributes" in (schema.get("properties") or {}):
            raise ValueError("malformed stage2 JSON")
        return (
            {
                "direct_answer": "TiAlN measured 24.5 GPa [eln:value/501] and 18.2 GPa [eln:value/502].",
                "evidence_table_md": "",
                "scope_limitations_md": "- Stage-2 fallback test.",
            },
            synth_usage,
        )

    res_err = run_interactive_v2(
        question="Compare TiAlN hardness.",
        project_id=55,
        llm=ScriptedLLM(failing_stage2_then_ok_synth),
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=False,
        student_blind=False,
        seed=11,
        enable_stage2_parser=True,
    )
    assert len(res_err.evidence) == 2
    rec_802 = next(r for r in res_err.evidence if r.item_id == 802)
    assert rec_802.substrate == "steel"
    assert res_err.usage == [synth_usage]


def test_stage1_wins_on_ties_and_discovery_arms_forward_stage2(monkeypatch: pytest.MonkeyPatch):
    import contextlib
    import inspect
    import json

    import eln_agent_v2.evaluation.arms as arms_mod
    from eln_agent_v2.evaluation.arms import run_discovery_arm, run_qa_arm
    from eln_agent_v2.gateway.holdout import HoldoutSpec
    from eln_agent_v2.workflows import DiscoveryV2Result, run_discovery_v2

    assert inspect.signature(run_qa_arm).parameters["enable_stage2_parser"].default is False
    assert inspect.signature(run_discovery_arm).parameters["enable_stage2_parser"].default is False

    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=56,
        project_title="Tie Winner and Discovery Stage-2",
        items=[
            {
                "id": 901,
                "project_id": 56,
                "title": "Steel tie run",
                "description": "TiAlN on steel, load 50 mN, 400 C anneal, two-point-four micrometers film",
                "material": "TiAlN",
            }
        ],
        values_by_item={
            901: [
                {
                    "id": 601,
                    "item_id": 901,
                    "value_type": "Hardness",
                    "rec_type": "Unknown",
                    "value": 21.0,
                    "units": "GPa",
                }
            ]
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="tie56",
    )

    class _SingleProjGateway(_FakeElnGateway):
        def harvest_project(self, project_id: int) -> HarvestedProject:
            return proj

    gateway = _SingleProjGateway([proj])
    s2_usage = UsageRow("stage2-disc", 40, 15, 0.03, 0.0002, 0)
    disc_usage = UsageRow("disc-model", 200, 90, 0.2, 0.002, 0)

    llm = ScriptedLLM(
        [
            (
                {
                    "attributes": [
                        {"field": "substrate", "value": "alloy_steel", "unit": None, "verbatim_span": "on steel"},
                        {
                            "field": "coating_thickness",
                            "value": 2.4,
                            "unit": "um",
                            "verbatim_span": "two-point-four micrometers",
                        },
                    ]
                },
                s2_usage,
            ),
            (
                {
                    "proposals": [
                        {
                            "statement": "TiAlN on steel retains 21.0 GPa hardness at 50 mN and 400 C [eln:value/601].",
                            "mechanism": "2.4 um film resists cracking on steel.",
                            "supporting_eln_ids": ["[eln:item/901]"],
                            "literature_anchors": [],
                            "confounders_and_controls": ["Hold steel substrate, 50 mN load, and 400 C anneal fixed."],
                            "predicted_direction_or_range": "21.0 GPa.",
                            "falsification_criterion": "Refuted if repeat hardness falls below 19.0 GPa.",
                        }
                    ]
                },
                disc_usage,
            ),
        ]
    )

    dres = run_discovery_v2(
        project_id=56,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        seed=13,
        enable_stage2_parser=True,
    )

    assert len(llm.calls) == 2
    assert llm.calls[0]["seed"] == 13
    assert llm.calls[1]["seed"] == 13
    assert dres.usage == [s2_usage, disc_usage]
    assert len(dres.proposals) == 1

    prompt_payload = json.loads(llm.calls[1]["prompt"])
    assert prompt_payload["evidence"][0]["substrate"] == "steel"
    assert prompt_payload["evidence"][0]["conditions"]["coating_thickness"] == {"value": 2.4, "unit": "um"}
    extracted = prompt_payload["item_notes"][0]["extracted_context"]
    substrates = [e["value"] for e in extracted if e["field"] == "substrate"]
    assert substrates == ["steel"]
    assert any(e["field"] == "coating_thickness" and e["value"] == 2.4 for e in extracted)

    @contextlib.contextmanager
    def _dummy_mcp(*args, **kwargs):
        yield object()

    qa_forwarded: list[tuple[bool, bool]] = []
    disc_forwarded: list[tuple[bool, bool]] = []

    def _stub_interactive(**kwargs):
        qa_forwarded.append((kwargs["guarded"], kwargs["enable_stage2_parser"]))
        return InteractiveV2Result(
            question=kwargs["question"],
            direct_answer="ok",
            evidence_table_md="",
            scope_limitations_md="",
            full_markdown="ok",
            evidence=[],
            pairs=[],
            derived=[],
            guard_report=GuardReport(True, [], [], [], []),
            retry_count=0,
            usage=[],
        )

    def _stub_discovery(**kwargs):
        disc_forwarded.append((kwargs["guarded"], kwargs["enable_stage2_parser"]))
        return DiscoveryV2Result(
            project_id=kwargs["project_id"],
            proposals=[],
            rejected_proposals=[],
            clusters_scanned=0,
            series_scanned=0,
            hypotheses_scanned=0,
            usage=[],
        )

    monkeypatch.setattr(arms_mod, "StdioMCP", _dummy_mcp)
    monkeypatch.setattr(arms_mod, "run_interactive_v2", _stub_interactive)
    monkeypatch.setattr(arms_mod, "run_discovery_v2", _stub_discovery)

    for arm_name, expected_guarded in (("V2_unguarded", False), ("V2_guarded", True)):
        for flag in (False, True):
            run_qa_arm(
                arm=arm_name,
                question={"id": "Q", "project_id": 56, "question": "q"},
                holdout=HoldoutSpec(),
                upstream_cmd=["dummy"],
                zotero_cmd=[],
                llm=ScriptedLLM([]),
                seed=3,
                enable_stage2_parser=flag,
            )
            run_discovery_arm(
                arm=arm_name,
                target={"id": "D", "project_id": 56, "target_prompt": "t"},
                holdout=HoldoutSpec(),
                upstream_cmd=["dummy"],
                zotero_cmd=[],
                llm=ScriptedLLM([]),
                seed=3,
                enable_stage2_parser=flag,
            )
            assert qa_forwarded[-1] == (expected_guarded, flag)
            assert disc_forwarded[-1] == (expected_guarded, flag)


def test_interactive_v2_single_item_lookup_scopes_to_target_and_children():
    import json

    ontology = load_ontology()
    items = []
    values_by_item = {}
    for idx in range(1, 11):
        iid = 1000 + idx
        code = f"M-{100 + idx}"
        items.append(
            {
                "id": iid,
                "project_id": 1,
                "parent_id": 1001 if idx == 10 else 0,
                "title": f"{code} Mo/Si DC_B specimen {idx}",
                "description": f"Mo/Si 50-bilayer mirror {code} deposited in DC_B mode on glass substrate.",
                "material": "Mo/Si",
                "tags": ["material:Mo/Si", "DC_B", "glass"],
            }
        )
        values_by_item[iid] = [
            {
                "id": 10000 + idx,
                "item_id": iid,
                "value_type": "Period",
                "rec_type": "TEST_RESULT",
                "value": 68.0 + idx * 0.4,
                "units": "Å",
            }
        ]

    proj = HarvestedProject(
        project_id=1,
        project_title="Mo/Si Project",
        items=items,
        values_by_item=values_by_item,
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="scope10",
    )
    gateway = _FakeElnGateway([proj])
    llm = ScriptedLLM(
        [
            {
                "direct_answer": "M-101 period is 68.4 Å [eln:value/10001] [eln:item/1001].",
                "evidence_table_md": "",
                "scope_limitations_md": "- Scoped to item 1001 and its child.",
            }
        ]
    )

    res = run_interactive_v2(
        question="What is the period of M-101 (item 1001)?",
        project_id=1,
        llm=llm,
        gateway=gateway,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    retrieved_items = {rec.item_id for rec in res.evidence}
    assert 1001 in retrieved_items
    assert retrieved_items <= {1001, 1010}
    assert 1002 not in retrieved_items
    assert 1009 not in retrieved_items
    prompt_payload = json.loads(llm.calls[0]["prompt"])
    assert {row["item_ref"] for row in prompt_payload["evidence"]} <= {"[eln:item/1001]", "[eln:item/1010]"}

    standalone_items = [dict(it, parent_id=0) for it in items]
    standalone_proj = HarvestedProject(
        project_id=1,
        project_title="Mo/Si Project",
        items=standalone_items,
        values_by_item=values_by_item,
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="scope10_single",
    )
    llm_code = ScriptedLLM(
        [
            {
                "direct_answer": "M-101 period is 68.4 Å [eln:value/10001] [eln:item/1001].",
                "evidence_table_md": "",
                "scope_limitations_md": "- Scoped to M-101.",
            }
        ]
    )
    res_code = run_interactive_v2(
        question="What is the period of M-101?",
        project_id=1,
        llm=llm_code,
        gateway=_FakeElnGateway([standalone_proj]),
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    assert {rec.item_id for rec in res_code.evidence} == {1001}


def test_interactive_v2_multi_item_comparison_caps_pairs_and_exposes_series():
    import json

    ontology = load_ontology()
    items = []
    values_by_item = {}
    for idx in range(1, 16):
        iid = 1000 + idx
        sputter = "RF" if idx == 15 else "DC_B"
        items.append(
            {
                "id": iid,
                "project_id": 1,
                "parent_id": 0,
                "title": f"M-{100 + idx} Mo/Si {sputter}",
                "description": f"Mo/Si mirror deposited in {sputter} mode on glass substrate.",
                "material": "Mo/Si",
                "tags": ["material:Mo/Si", sputter, "glass"],
            }
        )
        values_by_item[iid] = [
            {
                "id": 10000 + idx,
                "item_id": iid,
                "value_type": "Period",
                "rec_type": "TEST_RESULT",
                "value": 68.4 if idx < 15 else 68.5,
                "units": "Å",
            },
            {
                "id": 11000 + idx,
                "item_id": iid,
                "value_type": "Power",
                "rec_type": "EXP_CONDITION",
                "value": 160.0 if idx % 2 == 0 else 120.0,
                "units": "W",
            },
        ]

    series = [
        {
            "id": 1,
            "project_id": 1,
            "title": "Mo/Si DC_B Power x Ar Pressure Calibration",
            "purpose": "2-factor calibration across power and pressure.",
            "status": "Active",
            "table": {
                "series_id": 1,
                "columns": [
                    {"caption": "Power (DC_B Power)", "units": "W", "role": "Varied"},
                    {"caption": "Pressure (Ar Pressure)", "units": "Pa", "role": "Varied"},
                    {"caption": "Period", "units": "Å", "role": "Response"},
                ],
                "rows": [
                    {
                        "item_id": 1001,
                        "slot_id": 1,
                        "title": "M-101 Mo/Si DC_B",
                        "state": "Measured",
                        "cells": [[{"value": 120}], [{"value": 0.2}], [{"value": 68.4}]],
                    },
                    {
                        "item_id": 1002,
                        "slot_id": 2,
                        "title": "M-102 Mo/Si DC_B",
                        "state": "Measured",
                        "cells": [[{"value": 160}], [{"value": 0.35}], [{"value": 68.4}]],
                    },
                    {
                        "item_id": 0,
                        "slot_id": 6,
                        "title": "",
                        "state": "Planned",
                        "cells": [[], [], []],
                        "cell_marks": [{"planned_value": 160}, {"planned_value": 0.5}, {}],
                    },
                ],
            },
        }
    ]
    proj = HarvestedProject(
        project_id=1,
        project_title="Mo/Si Calibration",
        items=items,
        values_by_item=values_by_item,
        series=series,
        hypotheses=[],
        file_kv={},
        holdout_hash="series_cap",
    )

    class _SemanticGateway(_FakeElnGateway):
        def search_semantic(self, query: str, project_id: int | None = None, limit: int = 20) -> list[dict[str, Any]]:
            return [{"item_id": 1000 + i} for i in range(1, min(limit, 15) + 1)]

    llm = ScriptedLLM(
        [
            {
                "direct_answer": "[eln:series/1] planned cell is 160 W and 0.5 Pa [eln:item/1002]; [eln:item/1015] uses RF mode.",
                "evidence_table_md": "",
                "scope_limitations_md": "- DC_B and RF items are not comparable due to sputter_mode.",
            }
        ]
    )

    res = run_interactive_v2(
        question="Compare all Series 1 Mo/Si and RF items and identify which parameter cell remains planned and unmeasured.",
        project_id=1,
        llm=llm,
        gateway=_SemanticGateway([proj]),
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )

    assert res.guard_report.ok is True
    assert res.retry_count == 0
    assert len(res.pairs) > 100
    prompt_payload = json.loads(llm.calls[0]["prompt"])
    prompt_pairs = prompt_payload["pairs"]
    consistent_in_prompt = [p for p in prompt_pairs if p["status"] == "comparable_consistent"]
    non_consistent_in_prompt = [p for p in prompt_pairs if p["status"] != "comparable_consistent"]
    assert len(consistent_in_prompt) <= 40
    assert len(non_consistent_in_prompt) <= 80
    assert any(p["status"] == "not_comparable" for p in non_consistent_in_prompt)

    series_in_prompt = prompt_payload["series"]
    assert len(series_in_prompt) == 1
    assert series_in_prompt[0]["ref"] == "[eln:series/1]"
    assert series_in_prompt[0]["planned_count"] == 1
    planned_rows = [r for r in series_in_prompt[0]["rows"] if str(r.get("state", "")).lower() == "planned"]
    assert len(planned_rows) == 1
    assert 160 in planned_rows[0]["values"].values()
    assert 0.5 in planned_rows[0]["values"].values()


def test_interactive_v2_multi_project_explicit_lookup_drops_unrelated_projects():
    ontology = load_ontology()
    p1 = HarvestedProject(
        project_id=1,
        project_title="X-Ray Mirrors",
        items=[
            {
                "id": 1001,
                "project_id": 1,
                "title": "M-101 Mo/Si",
                "description": "Mo/Si deposited by DC_B on glass.",
                "material": "Mo/Si",
            },
            {
                "id": 1002,
                "project_id": 1,
                "title": "M-102 Mo/Si",
                "description": "Mo/Si deposited by DC_B on glass.",
                "material": "Mo/Si",
            },
        ],
        values_by_item={
            1001: [{"id": 11, "item_id": 1001, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 68.4, "units": "Å"}],
            1002: [{"id": 12, "item_id": 1002, "value_type": "Period", "rec_type": "TEST_RESULT", "value": 69.1, "units": "Å"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="mp1",
    )
    p2 = HarvestedProject(
        project_id=2,
        project_title="Single-Item Unrelated Project",
        items=[
            {
                "id": 2001,
                "project_id": 2,
                "title": "T-01 BN/DLC",
                "description": "BN/DLC coating on steel.",
                "material": "BN/DLC",
            }
        ],
        values_by_item={
            2001: [{"id": 21, "item_id": 2001, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 22.4, "units": "GPa"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="mp2",
    )
    p3 = HarvestedProject(
        project_id=3,
        project_title="Multi-Item Unrelated Project",
        items=[
            {"id": 3001, "project_id": 3, "title": "C-01 CrN", "description": "CrN on steel.", "material": "CrN"},
            {"id": 3002, "project_id": 3, "title": "C-02 CrN", "description": "CrN on steel.", "material": "CrN"},
        ],
        values_by_item={
            3001: [{"id": 31, "item_id": 3001, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 18.0, "units": "GPa"}],
            3002: [{"id": 32, "item_id": 3002, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 19.0, "units": "GPa"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="mp3",
    )

    llm = ScriptedLLM(
        [
            {
                "direct_answer": "M-101 period is 68.4 Å [eln:value/11] [eln:item/1001].",
                "evidence_table_md": "",
                "scope_limitations_md": "- Scoped to item 1001.",
            }
        ]
    )
    res = run_interactive_v2(
        question="What is the period of M-101 (item 1001)?",
        project_id=None,
        llm=llm,
        gateway=_FakeElnGateway([p1, p2, p3]),
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    assert res.guard_report.ok is True
    assert res.retry_count == 0
    assert {rec.item_id for rec in res.evidence} == {1001}


def test_interactive_v2_explicit_items_oxford_comma_hash_and_type_title_search_filtering():
    from eln_agent_v2.workflows.interactive import _extract_explicit_item_ids, _select_relevant_projects

    items_by_id = {
        1001: {"id": 1001, "title": "A"},
        1002: {"id": 1002, "title": "B"},
        1003: {"id": 1003, "title": "C"},
        1004: {"id": 1004, "title": "D"},
    }
    assert _extract_explicit_item_ids("Compare items 1001, 1002, and 1003.", items_by_id) == {1001, 1002, 1003}
    assert _extract_explicit_item_ids("Compare items #1001 and #1002.", items_by_id) == {1001, 1002}
    assert _extract_explicit_item_ids("Compare items #1001-#1003.", items_by_id) == {1001, 1002, 1003}

    ontology = load_ontology()
    proj = HarvestedProject(
        project_id=1,
        project_title="Mirrors",
        items=[
            {"id": 1001, "project_id": 1, "title": "Run 1", "description": "Mo/Si on glass in DC_B mode.", "material": "Mo/Si"},
            {"id": 1009, "project_id": 1, "title": "Unrelated 9", "description": "TiN specimen.", "material": "TiN"},
            {"id": 1010, "project_id": 1, "title": "Unrelated 10", "description": "CrN specimen.", "material": "CrN"},
        ],
        values_by_item={
            1001: [{"id": 101, "item_id": 1001, "type_title": "Period", "rec_type": "TEST_RESULT", "value": 68.4, "units": "Å"}],
            1009: [{"id": 109, "item_id": 1009, "type_title": "Hardness", "rec_type": "TEST_RESULT", "value": 20.0, "units": "GPa"}],
            1010: [{"id": 110, "item_id": 1010, "type_title": "Hardness", "rec_type": "TEST_RESULT", "value": 21.0, "units": "GPa"}],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="type_title_filter",
    )

    class _MixedSearchGateway(_FakeElnGateway):
        def search_semantic(self, query: str, project_id: int | None = None, limit: int = 20) -> list[dict[str, Any]]:
            return [
                {"item_id": 1001, "type": "item"},
                {"id": 1009, "type": "series"},
                {"id": 1010, "type": "file"},
            ]

    gw = _MixedSearchGateway([proj])
    scoped = _select_relevant_projects("Compare Mo/Si mirror runs.", [proj], gw)
    assert [it["id"] for it in scoped[0].items] == [1001]

    llm = ScriptedLLM(
        [
            {
                "direct_answer": "Period is 68.4 Å [eln:value/101] [eln:item/1001].",
                "evidence_table_md": "",
                "scope_limitations_md": "- Single record.",
            }
        ]
    )
    res = run_interactive_v2(
        question="Compare Mo/Si mirror runs.",
        project_id=1,
        llm=llm,
        gateway=gw,
        zotero=None,
        ontology=ontology,
        guarded=True,
        student_blind=False,
    )
    assert len(res.evidence) == 1
    assert res.evidence[0].quantity_key == "multilayer_period"
    assert res.evidence[0].value == pytest.approx(68.4)


def test_normal_force_resolves_to_indentation_load_not_comparable():
    from eln_agent_v2.reasoning import assess_pair

    ontology = load_ontology()
    assert ontology.resolve_quantity("Normal force") == "indentation_load"

    proj = HarvestedProject(
        project_id=15,
        project_title="TiNiZr",
        items=[
            {
                "id": 61,
                "project_id": 15,
                "parent_id": 0,
                "title": "TiNiZr #9B",
                "description": "Single-layer TiNiZr coating on steel annealed at 550 C.",
                "material": "TiNiZr",
            },
            {
                "id": 62,
                "project_id": 15,
                "parent_id": 61,
                "title": "Indentation",
                "description": "",
                "notes": "New Protocol",
                "material": "TiNiZr",
            },
        ],
        values_by_item={
            61: [{"id": 274, "item_id": 61, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 25.3078, "units": "GPa"}],
            62: [
                {"id": 85, "item_id": 62, "value_type": "Normal force", "rec_type": "EXP_CONDITION", "value": 0.0005, "units": "N"},
                {"id": 164, "item_id": 62, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 1.314, "units": "GPa"},
            ],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="normal_force",
    )
    llm = ScriptedLLM(
        [
            {
                "direct_answer": "Child item [eln:item/62] (1.314 GPa [eln:value/164] at 0.0005 N [eln:value/85]) is not directly comparable to parent [eln:item/61] (25.3078 GPa [eln:value/274]).",
                "evidence_table_md": "",
                "scope_limitations_md": "",
            }
        ]
    )
    res = run_interactive_v2(
        question="Does child Indentation item 62 (0.0005 N load, 1.314 GPa) contradict parent TiNiZr #9B (item 61, 25.3078 GPa)?",
        project_id=15,
        llm=llm,
        gateway=_FakeElnGateway([proj]),
        zotero=None,
        ontology=ontology,
        guarded=True,
    )
    h_parent = next(r for r in res.evidence if r.item_id == 61 and r.quantity_key == "hardness")
    h_child = next(r for r in res.evidence if r.item_id == 62 and r.quantity_key == "hardness")
    verdict = assess_pair(h_parent, h_child, ontology)
    assert verdict.status == "not_comparable"
    assert "indentation_load" in verdict.mismatch_factors
    assert res.guard_report.ok is True
    assert "## Evidence Table" not in res.full_markdown
    assert "## Scope & Limitations" not in res.full_markdown


def test_single_item_property_lookup_stays_scoped_and_prose_numbers_grounded():
    import json

    ontology = load_ontology()
    items = [
        {
            "id": 61,
            "project_id": 15,
            "parent_id": 0,
            "title": "TiNiZr #9B",
            "description": "Single-layer TiNiZr alloy coating, 2.5 µm, on steel. Annealed at 550 °C.",
            "material": "TiNiZr",
        }
    ] + [
        {
            "id": 200 + i,
            "project_id": 15,
            "parent_id": 0,
            "title": f"TiNiZr #{i}",
            "description": "Unrelated steel coating annealed at 500 °C.",
            "material": "TiNiZr",
        }
        for i in range(1, 20)
    ]
    values_by_item = {
        61: [
            {
                "id": 274,
                "item_id": 61,
                "value_type": "Hardness",
                "rec_type": "TEST_RESULT",
                "value": 25.3078,
                "units": "GPa",
                "description": "From TiNiZr_9B#1.mit (26 indents, STD 0.135)",
            }
        ],
        **{
            200 + i: [{"id": 300 + i, "item_id": 200 + i, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": 18.0 + i * 0.1, "units": "GPa"}]
            for i in range(1, 20)
        },
    }
    proj = HarvestedProject(
        project_id=15,
        project_title="TiNiZr",
        items=items,
        values_by_item=values_by_item,
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="single_prop",
    )
    zot = _FakeZoteroGateway(
        [{"key": "JEB2MUZM", "title": "TiZrNi paper", "year": 2024, "authors": ["Author"], "abstract": "QC decomposes above 620 C."}]
    )
    llm = ScriptedLLM(
        [
            {
                "direct_answer": "TiNiZr #9B [eln:item/61] is 2.5 µm on steel annealed at 550 °C; hardness is 25.3078 GPa across 26 indents (STD 0.135) [eln:value/274]. Above 620 °C it decomposes [zotero:JEB2MUZM].",
                "evidence_table_md": "",
                "scope_limitations_md": "",
            }
        ]
    )
    res = run_interactive_v2(
        question="What hardness, thickness, substrate, and annealing temperature are recorded for TiNiZr #9B (item 61)?",
        project_id=15,
        llm=llm,
        gateway=_FakeElnGateway([proj]),
        zotero=zot,
        ontology=ontology,
        guarded=True,
    )
    assert {r.item_id for r in res.evidence} == {61}
    assert res.guard_report.ok is True
    assert res.retry_count == 0
    payload = json.loads(llm.calls[0]["prompt"])
    assert payload["items"][0]["ref"] == "[eln:item/61]"
    assert "26 indents" in payload["items"][0]["values"][0]["description"]

    llm_bad = ScriptedLLM(
        [
            {"direct_answer": "Hardness is 99.4 GPa [eln:value/274].", "evidence_table_md": "", "scope_limitations_md": ""},
            {"direct_answer": "Hardness is 88.8 GPa [eln:value/274].", "evidence_table_md": "", "scope_limitations_md": ""},
        ]
    )
    res_bad = run_interactive_v2(
        question="What hardness is recorded for item 61?",
        project_id=15,
        llm=llm_bad,
        gateway=_FakeElnGateway([proj]),
        zotero=None,
        ontology=ontology,
        guarded=True,
    )
    assert res_bad.retry_count == 1
    assert "99.4" not in res_bad.full_markdown and "88.8" not in res_bad.full_markdown


def test_fallback_is_bounded_wiki_doc_included_and_subset_excludes_outliers():
    import json

    ontology = load_ontology()
    items = []
    values_by_item = {}
    for idx in range(1, 46):
        iid = 300 + idx
        items.append(
            {
                "id": iid,
                "project_id": 15,
                "parent_id": 0,
                "title": f"TiNiZr #{idx}",
                "description": "TiNiZr coating on steel.",
                "material": "TiNiZr",
                "files": [{"id": 1094, "filename": "goals.md", "extension": ".md"}] if idx == 1 else [],
            }
        )
        val = 35.6 if idx == 4 else (18.0 + idx * 0.01)
        values_by_item[iid] = [
            {"id": 500 + idx, "item_id": iid, "value_type": "Hardness", "rec_type": "TEST_RESULT", "value": val, "units": "GPa"}
        ]
    proj = HarvestedProject(
        project_id=15,
        project_title="TiNiZr",
        items=items,
        values_by_item=values_by_item,
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="bounded",
    )

    class _WikiGateway(_FakeElnGateway):
        def read_text_file(self, file_id: int) -> str | None:
            return "# Mirror Goals\nUse W seed layer and 30 periods max." if file_id == 1094 else None

    stubborn = ScriptedLLM(
        [
            {"direct_answer": "Fake 99.4 GPa [eln:item/9999].", "evidence_table_md": "", "scope_limitations_md": ""},
            {"direct_answer": "Still 88.8 GPa [eln:item/8888].", "evidence_table_md": "", "scope_limitations_md": ""},
        ]
    )
    res_fb = run_interactive_v2(
        question="Compute the mean hardness of items 301, 302, and 303, excluding outlier item 304.",
        project_id=15,
        llm=stubborn,
        gateway=_WikiGateway([proj]),
        zotero=None,
        ontology=ontology,
        guarded=True,
    )
    assert len(res_fb.full_markdown) < 6000
    assert res_fb.guard_report.ok is True
    payload = json.loads(stubborn.calls[0]["prompt"])
    assert "[eln:file/1094]" in payload["known_refs"]
    assert payload["items"][0]["documents"][0]["content"].startswith("# Mirror Goals")
    subset_means = [d for d in res_fb.derived if d.op == "mean" and d.group_key == "requested_subset"]
    assert subset_means and subset_means[0].value == pytest.approx((18.01 + 18.02 + 18.03) / 3.0)


def test_generic_shared_child_title_does_not_expand_explicit_ids():
    from eln_agent_v2.workflows.interactive import _extract_explicit_item_ids

    items_by_id = {
        61: {"id": 61, "title": "TiNiZr #9B"},
        62: {"id": 62, "title": "Indentation"},
        207: {"id": 207, "title": "Indentation"},
        383: {"id": 383, "title": "Indentation"},
        388: {"id": 388, "title": "Indentation"},
    }
    matched = _extract_explicit_item_ids(
        "Does child Indentation item 62 contradict parent TiNiZr #9B (item 61)?",
        items_by_id,
    )
    assert matched == {61, 62}









def _mk_ev(
    ref: str,
    item_id: int,
    quantity_key: str,
    value: float,
    unit: str,
    material: str,
    conditions: dict | None = None,
) -> EvidenceRecord:
    return EvidenceRecord(
        ref=ref,
        item_id=item_id,
        quantity_key=quantity_key,
        value=value,
        unit=unit,
        tolerance=None,
        material=material,
        substrate=None,
        underlayer=None,
        sputter_mode=None,
        thickness_definition=None,
        conditions=conditions or {},
        source_kind="TEST_RESULT",
    )


def test_guard_allows_unit_conversions_deltas_standards_and_blocks_xrr_10x_trap():
    ontology = load_ontology()
    ev_xrr_angstrom = [
        _mk_ev("[eln:value/610]", 1222, "multilayer_period", 68.5, "Å", "Ru/C"),
        _mk_ev("[eln:value/622]", 1224, "multilayer_period", 6.85e-09, "m", "Ru/C"),
    ]
    rep_conv = verify_synthesis(
        "The target period is 6.85 nm (68.5 Å) [eln:value/610] [eln:value/622] per ISO 4287 and ISO 25178 for ARM-A-RuC-260907A and 260908A/B.",
        ev_xrr_angstrom,
        [],
        [],
        {"[eln:value/610]", "[eln:value/622]", "[eln:item/1222]", "[eln:item/1224]"},
        ontology=ontology,
    )
    assert rep_conv.ok, f"Expected unit conversions, standard codes, and run tags to pass: {rep_conv}"

    ev_xrr_nm_trap = [_mk_ev("[eln:value/101]", 1001, "multilayer_period", 34.2, "nm", "Mo/Si")]
    rep_trap = verify_synthesis(
        "The period is 342 Å [eln:value/101].",
        ev_xrr_nm_trap,
        [],
        [],
        {"[eln:value/101]", "[eln:item/1001]"},
        ontology=load_ontology(site_profile="csmic_legacy_v1"),
    )
    assert not rep_trap.ok
    assert "342" in rep_trap.ungrounded_numbers

    rep_si_ok = verify_synthesis(
        "The period is 342 Å [eln:value/101].",
        ev_xrr_nm_trap,
        [],
        [],
        {"[eln:value/101]", "[eln:item/1001]"},
        ontology=load_ontology(site_profile="strict_si"),
    )
    assert rep_si_ok.ok

    ev_force_and_times = [
        _mk_ev(
            "[eln:value/164]",
            62,
            "hardness",
            1.314,
            "GPa",
            "TiNiZr",
            conditions={"indentation_load": (0.0005, "N")},
        ),
        _mk_ev("[eln:value/615]", 1222, "deposition_time", 418.17, "s", "Ru/C"),
        _mk_ev("[eln:value/660]", 1234, "deposition_time", 423.65, "s", "Ru/C"),
    ]
    rep_delta = verify_synthesis(
        "At 0.5 mN load [eln:value/164], deposition time changed by +5.48 s between [eln:value/615] and [eln:value/660].",
        ev_force_and_times,
        [],
        [],
        {"[eln:value/164]", "[eln:value/615]", "[eln:value/660]"},
        ontology=ontology,
    )
    assert rep_delta.ok, f"Expected mN conversion and pairwise delta 5.48 to pass: {rep_delta}"


def test_compute_pairs_skips_same_item_records_and_guard_allows_negated_contradictions():
    from eln_agent_v2.workflows.interactive import _compute_pairs, _render_deterministic_direct_answer

    ontology = load_ontology()
    same_item_ev = [
        _mk_ev("[eln:value/158]", 62, "hardness", 0.0, "GPa", "TiNiZr"),
        _mk_ev("[eln:value/164]", 62, "hardness", 1.314, "GPa", "TiNiZr"),
        _mk_ev(
            "[eln:value/274]",
            61,
            "hardness",
            25.3078,
            "GPa",
            "TiNiZr",
            conditions={"indentation_load": (0.05, "N")},
        ),
    ]
    pairs = _compute_pairs(same_item_ev, ontology)
    assert all(p.status == "not_comparable" for p in pairs)

    negated_text = (
        "This is within-record scatter, not a true conflict between [eln:value/158] and [eln:value/274]. "
        "It is not a parent-child contradiction and not an unresolved cross-specimen conflict."
    )
    rep = verify_synthesis(
        negated_text,
        same_item_ev,
        [],
        pairs,
        {"[eln:value/158]", "[eln:value/164]", "[eln:value/274]"},
        ontology=ontology,
    )
    assert rep.ok, f"Negated contradiction phrases should pass guard: {rep}"

    many_ev = [
        _mk_ev(f"[eln:value/{700 + i}]", 700 + i, "hardness", 20.0 + i, "GPa", "TiNiZr")
        for i in range(15)
    ]
    fb_text = _render_deterministic_direct_answer(many_ev, [], [], [], ontology)
    fb_rep = verify_synthesis(
        fb_text,
        many_ev,
        [],
        [],
        {r.ref for r in many_ev} | {f"[eln:item/{r.item_id}]" for r in many_ev},
        ontology=ontology,
    )
    assert fb_rep.ok, f"Deterministic fallback should not emit ungrounded count tokens: {fb_rep}"


def test_r7_hypotheses_file_kv_exp_condition_lineage_doe_and_guards():
    import json

    from eln_agent_v2.workflows.interactive import (
        _EXCLUDING_CLAUSE_RE,
        _compute_derived,
        _compute_pairs,
        _extract_zotero_fulltext_excerpt,
        _resolve_file_kv_quantity,
    )

    ont = load_ontology(site_profile="csmic_legacy_v1")
    assert _resolve_file_kv_quantity("Ru Thickness (stack 1)", "Å", ont) == "layer_thickness"
    assert _resolve_file_kv_quantity("RU Roughness", "Å", ont) == "interface_roughness"
    assert _resolve_file_kv_quantity("Substrate Roughness", "Å", ont) == "interface_roughness"
    assert _resolve_file_kv_quantity("Ru Density (stack 1)", "g/cm3", ont) == "film_density"

    excl_m = _EXCLUDING_CLAUSE_RE.search(
        "Compute mean excluding the 0.0005 N child outlier (item 2013) and the sapphire run (item 2017)."
    )
    assert excl_m is not None
    assert "2013" in excl_m.group(1) and "2017" in excl_m.group(1)

    p_item = _mk_ev("[eln:value/1]", 2012, "hardness", 23.4, "GPa", "TiZrNi", conditions={"indentation_load": (50.0, "mN")})
    c_item = _mk_ev("[eln:value/2]", 2013, "hardness", 1.42, "GPa", "TiZrNi", conditions={"indentation_load": (0.5, "mN")})
    skipped_pairs = _compute_pairs([p_item, c_item], ont, parent_by_item={2013: 2012}, explicit_item_ids={2012})
    assert skipped_pairs == []
    kept_pairs = _compute_pairs([p_item, c_item], ont, parent_by_item={2013: 2012}, explicit_item_ids={2012, 2013})
    assert len(kept_pairs) == 1 and kept_pairs[0].status == "not_comparable"

    doe_records = [
        _mk_ev("[eln:value/11]", 1, "hardness", 22.4, "GPa", "BN/DLC", conditions={"indentation_load": (50.0, "mN"), "bias_voltage": (-40.0, "V"), "gas_flow": (5.0, "sccm")}),
        _mk_ev("[eln:value/12]", 2, "hardness", 24.1, "GPa", "BN/DLC", conditions={"indentation_load": (50.0, "mN"), "bias_voltage": (-40.0, "V"), "gas_flow": (15.0, "sccm")}),
        _mk_ev("[eln:value/13]", 3, "hardness", 26.8, "GPa", "BN/DLC", conditions={"indentation_load": (50.0, "mN"), "bias_voltage": (-80.0, "V"), "gas_flow": (5.0, "sccm")}),
        _mk_ev("[eln:value/14]", 4, "hardness", 28.6, "GPa", "BN/DLC", conditions={"indentation_load": (50.0, "mN"), "bias_voltage": (-80.0, "V"), "gas_flow": (15.0, "sccm")}),
    ]
    doe_derived = _compute_derived(doe_records, ont)
    marginal_40 = [m for m in doe_derived if m.group_key == "marginal_bias_voltage=-40 V"]
    assert len(marginal_40) == 1 and marginal_40[0].value == pytest.approx(23.25)

    proj = HarvestedProject(
        project_id=2,
        project_title="R7 Test",
        items=[
            {"id": 1001, "project_id": 2, "title": "M-101 Mo/Si", "description": "DC_B mirror without substrate field.", "material": "Mo/Si"},
            {"id": 1002, "project_id": 2, "title": "M-102 Mo/Si", "description": "DC_B mirror period measurement.", "material": "Mo/Si"},
        ],
        values_by_item={
            1001: [
                {"id": 5001, "rec_type": "EXP_CONDITION", "value_type": "Custom Chamber Temp", "value": 45.0, "units": "C"},
                {"id": 5002, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 82.5382, "units": "Å"},
            ],
            1002: [
                {"id": 5003, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 67.9612, "units": "Å"},
            ],
        },
        series=[],
        hypotheses=[
            {
                "id": 3,
                "project_id": 2,
                "title": "Bias test",
                "statement": "Tests bias effect.",
                "status": 4,
                "outcome": 0,
                "conclusion": "Supported.",
                "runs": [{"item_id": 1001}],
                "evidence": [{"item_id": 1001, "value_id": 5002, "value_snapshot": 82.5382, "note": "Period"}],
            }
        ],
        file_kv={1001: [{"file_id": 77, "key": "RU Roughness", "value": 2.1, "units": "Å"}]},
        holdout_hash="r7",
    )
    gw = _FakeElnGateway([proj])
    zot = _FakeZoteroGateway(
        [
            {"key": f"Z{i}", "title": f"Paper {i}", "year": 2025, "abstract": "Short."}
            for i in range(5)
        ]
    )
    llm = ScriptedLLM(
        [
            {
                "direct_answer": (
                    "Period is 82.5382 Å (+14.0382 Å vs 68.5 Å target, +20.5%) [eln:value/5002] [eln:item/1001]; "
                    "no comparable-conflict with [eln:value/5003]. Hypothesis [eln:hypothesis/3] is Accepted (Supported)."
                ),
                "evidence_table_md": "",
                "scope_limitations_md": "- File [eln:file/77] gives RU Roughness 2.1 Å.",
            }
        ]
    )
    res = run_interactive_v2(
        question="Compare period vs 68.5 Å target and check hypotheses.",
        project_id=2,
        llm=llm,
        gateway=gw,
        zotero=zot,
        ontology=ont,
        guarded=True,
        student_blind=False,
    )
    assert res.guard_report.ok is True, f"R7 synthesis guard failed: {res.guard_report}"
    assert res.file_to_item.get(77) == 1001
    assert res.value_to_item.get(5002) == 1001
    prompt_payload = json.loads(llm.calls[0]["prompt"])
    assert prompt_payload["hypotheses"][0]["status"] == "Accepted"
    assert prompt_payload["hypotheses"][0]["outcome"] == "Supported"
    assert any(ev.get("effective_substrate") == "glass" for ev in prompt_payload["evidence"])
    assert any(ev["quantity_key"] == "interface_roughness" and ev["source_kind"] == "FILE_KV" for ev in prompt_payload["evidence"])

    long_ft = ("A" * 2000) + " Stress dropped from -1.51 GPa to -0.42 GPa with 20 nm B4C buffer." + ("B" * 600)
    excerpt = _extract_zotero_fulltext_excerpt(long_ft, "How does B4C buffer reduce stress in GPa?", max_chars=500)
    assert "-1.51 GPa" in excerpt and "B4C buffer" in excerpt


def test_guarded_repair_failure_falls_back_to_deterministic_synthesis():
    ont = load_ontology()
    proj = HarvestedProject(
        project_id=2,
        project_title="Ru/C Test",
        items=[{"id": 1001, "project_id": 2, "title": "Ru/C #1", "description": "", "material": "Ru/C"}],
        values_by_item={1001: [{"id": 5002, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 68.5, "units": "Å"}]},
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="fb",
    )
    gw = _FakeElnGateway([proj])
    zot = _FakeZoteroGateway([])

    def _scripted_repair_boom(payload, spec):
        if len(llm.calls) == 1:
            return {
                "direct_answer": "Period is 999.0 Å [eln:value/5002] [eln:item/1001].",
                "evidence_table_md": "",
                "scope_limitations_md": "",
            }
        raise ValueError("Expected JSON object from scripted, got: 'broken'")

    llm = ScriptedLLM(_scripted_repair_boom)
    res = run_interactive_v2(
        question="What is the Period of Ru/C #1?",
        project_id=2,
        llm=llm,
        gateway=gw,
        zotero=zot,
        ontology=ont,
        guarded=True,
        student_blind=False,
    )
    assert res.retry_count == 1
    assert res.guard_report.ok is True
    assert "68.5" in res.direct_answer


def test_r8_guards_scientific_notation_magnitude_percent_ratio_and_target_deviation():
    ont = load_ontology()
    ev = [
        EvidenceRecord(
            ref="[eln:value/1]",
            item_id=1,
            quantity_key="residual_stress",
            value=-95.0,
            unit="MPa",
            tolerance=None,
            material="Mo/Si",
            substrate="glass",
            underlayer=None,
            sputter_mode="DC_B",
            thickness_definition="bilayer",
            conditions={},
            source_kind="TEST_RESULT",
        ),
        EvidenceRecord(
            ref="[eln:value/2]",
            item_id=2,
            quantity_key="residual_stress",
            value=-410.0,
            unit="MPa",
            tolerance=None,
            material="Mo/Si",
            substrate="glass",
            underlayer=None,
            sputter_mode="DC_B",
            thickness_definition="bilayer",
            conditions={},
            source_kind="TEST_RESULT",
        ),
        EvidenceRecord(
            ref="[eln:value/3]",
            item_id=3,
            quantity_key="wear_rate",
            value=1.8e-6,
            unit="mm3/(N*m)",
            tolerance=None,
            material="BN/DLC",
            substrate="steel",
            underlayer=None,
            sputter_mode=None,
            thickness_definition="single_layer",
            conditions={},
            source_kind="TEST_RESULT",
        ),
        EvidenceRecord(
            ref="[eln:value/4]",
            item_id=4,
            quantity_key="multilayer_period",
            value=67.984,
            unit="Å",
            tolerance=None,
            material="Ru/C",
            substrate="glass",
            underlayer=None,
            sputter_mode="DC_B",
            thickness_definition="bilayer",
            conditions={},
            source_kind="FILE_KV",
        ),
        EvidenceRecord(
            ref="[eln:value/5]",
            item_id=5,
            quantity_key="multilayer_period",
            value=67.972,
            unit="Å",
            tolerance=None,
            material="Ru/C",
            substrate="glass",
            underlayer=None,
            sputter_mode="DC_B",
            thickness_definition="bilayer",
            conditions={},
            source_kind="FILE_KV",
        ),
    ]
    derived = [
        DerivedMetric(
            op="mean",
            quantity_key="multilayer_period",
            input_refs=("[eln:value/4]", "[eln:value/5]"),
            value=67.978,
            unit="Å",
            skipped_incompatible_refs=(),
        )
    ]
    draft = (
        "## Direct Answer\n\n"
        "Compressive stress is 95 MPa [eln:value/1], ~23% of the 410 MPa baseline [eln:value/2]. "
        "Wear rate is 1.8 × 10⁻⁶ mm³/(N·m) [eln:value/3]. "
        "Mean period 67.978 Å has a -0.52 Å discrepancy from the 68.5 Å recipe target [eln:value/4] [eln:value/5]."
    )
    rep = verify_synthesis(
        draft,
        ev,
        derived,
        [],
        {"[eln:value/1]", "[eln:value/2]", "[eln:value/3]", "[eln:value/4]", "[eln:value/5]"},
        ontology=ont,
        question_numbers=[68.5],
    )
    assert rep.ok is True, f"Expected R8 guards to pass, got: {rep}"


def test_r8_explicit_item_disambiguation_hypothesis_scoping_and_process_stack_derived():
    import json
    from eln_agent_v2.reasoning.comparability import normalize_sputter_mode
    from eln_agent_v2.workflows.interactive import (
        _compute_process_and_stack_derived,
        _compute_requested_subset_derived,
        _extract_explicit_item_ids,
    )

    assert normalize_sputter_mode("magnetron") == normalize_sputter_mode("magnetron-sputtered")

    items_by_id = {
        2012: {"id": 2012, "title": "TZ-550C TiZrNi Annealed 550C Steel"},
        2013: {"id": 2013, "title": "TZ-550C Child Indent 0.0005 N Low-Load", "parent_id": 2012},
        2014: {"id": 2014, "title": "TZ-550C Child Indent 50 mN Repeat", "parent_id": 2012},
        2019: {"id": 2019, "title": "TZ-550C-RepB TiZrNi Annealed 550C Steel Conflict"},
    }
    explicit = _extract_explicit_item_ids("Compare TZ-550C (item 2012, 23.4 GPa) and TZ-550C-RepB (item 2019).", items_by_id)
    assert explicit == {2012, 2019}

    ont = load_ontology()
    proj_s1 = HarvestedProject(
        project_id=1,
        project_title="Series 1",
        items=[
            {"id": 1001, "project_id": 1, "title": "M-101", "description": "Mo/Si on glass, DC_B", "material": "Mo/Si"},
            {"id": 1002, "project_id": 1, "title": "M-102", "description": "Mo/Si on glass, DC_B", "material": "Mo/Si"},
            {"id": 1003, "project_id": 1, "title": "M-103", "description": "Mo/Si on glass, DC_B", "material": "Mo/Si"},
            {"id": 1013, "project_id": 1, "title": "M-113", "description": "Mo/Si 15 A B4C underlayer on glass, DC_B", "material": "Mo/Si"},
        ],
        values_by_item={
            1001: [{"id": 10001, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 68.4, "units": "Å"}],
            1002: [{"id": 10002, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 69.1, "units": "Å"}],
            1003: [{"id": 10003, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 69.8, "units": "Å"}],
            1013: [{"id": 10013, "rec_type": "TEST_RESULT", "value_type": "Period", "value": 70.5, "units": "Å"}],
        },
        series=[{"id": 1, "title": "Series 1", "table": {"rows": [{"item_id": 1001, "state": "Measured"}, {"item_id": 1013, "state": "Measured"}]}}],
        hypotheses=[{"id": 4, "statement": "Barrier stops diffusion", "evidence": [{"item_id": 1013, "value_id": 10013}]}],
        file_kv={},
        holdout_hash="s1",
    )
    llm_s1 = ScriptedLLM(
        [{"direct_answer": "Items 1001-1003 [eln:item/1001][eln:item/1002][eln:item/1003].", "evidence_table_md": "", "scope_limitations_md": ""}]
    )
    res_s1 = run_interactive_v2(
        question="Reconcile the Series 1 Mo/Si trend (items 1001-1003) with literature.",
        project_id=1,
        llm=llm_s1,
        gateway=_FakeElnGateway([proj_s1]),
        zotero=None,
        ontology=ont,
        guarded=True,
    )
    payload_s1 = json.loads(llm_s1.calls[0]["prompt"])
    assert {row["item_ref"] for row in payload_s1["evidence"]} == {"[eln:item/1001]", "[eln:item/1002]", "[eln:item/1003]"}
    assert "[eln:item/1013]" not in payload_s1["known_refs"]

    proj_anneal = HarvestedProject(
        project_id=15,
        project_title="TiNiZr",
        items=[
            {"id": 394, "project_id": 15, "title": "#10", "description": "2.5 um TiNiZr magnetron on steel, 500 C anneal", "material": "TiNiZr"},
            {"id": 396, "project_id": 15, "title": "#12", "description": "2.5 um TiNiZr magnetron on steel, 750 C anneal, crystalline", "material": "TiNiZr"},
            {"id": 405, "project_id": 15, "title": "#21", "description": "2.5 um TiNiZr magnetron-sputtered on steel, as-deposited amorphous", "material": "TiNiZr"},
        ],
        values_by_item={},
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="anneal",
    )
    ev_anneal = [
        EvidenceRecord("[eln:value/250]", 394, "hardness", 18.833, "GPa", None, "TiNiZr", "steel", None, "magnetron", "single_layer", {"anneal_temperature": (500.0, "C"), "coating_thickness": (2.5, "um")}, "Unknown"),
        EvidenceRecord("[eln:value/254]", 396, "hardness", 18.8256, "GPa", None, "TiNiZr", "steel", None, "magnetron", "single_layer", {"anneal_temperature": (750.0, "C"), "phase_state": ("crystalline", None), "coating_thickness": (2.5, "um")}, "Unknown"),
        EvidenceRecord("[eln:value/262]", 405, "hardness", 18.7807, "GPa", None, "TiNiZr", "steel", None, "magnetron-sputtered", "single_layer", {"phase_state": ("amorphous", None), "coating_thickness": (2.5, "um")}, "Unknown"),
    ]
    sweep_metrics = _compute_requested_subset_derived(
        "Compute mean, min, max, range across #10 (item 394), #12 (item 396), #21 (item 405).",
        [proj_anneal],
        ev_anneal,
        ont,
    )
    assert any(m.group_key == "sweep_over_anneal_temperature" and m.op == "min" and m.value == pytest.approx(18.7807) for m in sweep_metrics)

    proj_stack = HarvestedProject(
        project_id=31,
        project_title="Ru/C Stack",
        items=[
            {"id": 1223, "project_id": 31, "title": "260908A", "description": "Ru-terminated [C 53.7725 Å/Ru 14.7275 Å]x30 with 197 Å Ru adhesion on glass", "material": "Ru/C"},
            {"id": 1225, "project_id": 31, "title": "260908A 3D profile", "description": "Step height", "material": "Ru/C"},
        ],
        values_by_item={
            1223: [
                {"id": 624, "rec_type": "EXP_CONDITION", "value_type": "multilayer_period", "value": 68.5, "units": "Å"},
                {"id": 625, "rec_type": "PROCESS", "value_type": "Time.Ru", "value": 48.0, "units": "s"},
                {"id": 626, "rec_type": "PROCESS", "value_type": "Time.C", "value": 133.43, "units": "s"},
            ],
            1225: [
                {"id": 627, "rec_type": "PROCESS", "value_type": "Time.Ru", "value": 31.0, "units": "s"},
                {"id": 638, "rec_type": "TEST_RESULT", "value_type": "coating_thickness", "value": 239.37, "units": "nm"},
            ],
        },
        series=[],
        hypotheses=[],
        file_kv={},
        holdout_hash="stack",
    )
    ev_stack = [
        EvidenceRecord("[eln:value/624]", 1223, "multilayer_period", 68.5, "Å", None, "Ru/C", "glass", "197 Å Ru", None, None, {"periods": (30, None)}, "EXP_CONDITION"),
        EvidenceRecord("[eln:value/638]", 1225, "coating_thickness", 239.37, "nm", None, "Ru/C", "glass", "197 Å Ru", None, None, {"periods": (30, None)}, "TEST_RESULT"),
    ]
    proc_stack = _compute_process_and_stack_derived([proj_stack], ev_stack, ont)
    assert any(m.group_key == "process_net_change" and m.value == pytest.approx(-17.0) for m in proc_stack)
    assert any(m.group_key == "adhesion_subtracted_period" and m.value == pytest.approx((2393.7 - 197.0) / 30.0) for m in proc_stack)
    assert any(m.group_key == "period_rescale_factor" and m.value == pytest.approx(68.5 / ((2393.7 - 197.0) / 30.0)) for m in proc_stack)


def test_interactive_prompt_includes_declarative_and_net_change_rules() -> None:
    from eln_agent_v2.workflows.interactive import PROMPT_PATH

    prompt_text = PROMPT_PATH.read_text(encoding="utf-8")
    assert "start-to-end net change" in prompt_text
    assert "direct declarative statements" in prompt_text
    assert "omitted substrate defaults to glass" in prompt_text

