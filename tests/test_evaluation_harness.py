from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from eln_agent_v2.evaluation import (
    ARMS,
    BlindedPacketManifest,
    build_blinded_packets,
    cohen_kappa_quadratic,
    cohen_kappa_unweighted,
    holm_bonferroni,
    mcnemar_exact,
    run_discovery_arm,
    run_qa_arm,
    score_qa_run,
    wilcoxon_signed_rank,
)
from eln_agent_v2.gateway import HoldoutSpec
from eln_agent_v2.llm import ScriptedLLM

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "ELN-ReasonBench-Open"
BOOTSTRAP_PATH = BENCH_DIR / "bootstrap.py"
ZOTERO_FIXTURE_PATH = BENCH_DIR / "zotero_fixture_mcp.py"


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("reasonbench_open_bootstrap_t8", BOOTSTRAP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _upstream_eln_cmd(nb_root: Path) -> list[str]:
    mcp_exe = os.environ.get("ELN_COMMUNITY_MCP_EXE", "").strip()
    plugins_dir = os.environ.get("ELN_COMMUNITY_PLUGINS", "").strip()
    assert mcp_exe, "ELN_COMMUNITY_MCP_EXE must be set for end-to-end 6-arm harness test"
    assert plugins_dir, "ELN_COMMUNITY_PLUGINS must be set for end-to-end 6-arm harness test"
    return [
        mcp_exe,
        "--notebook",
        str(nb_root / "DB" / "database.sqlite"),
        "--upload-root",
        str(nb_root / "upload"),
        "--plugins",
        plugins_dir,
    ]


def _make_qa_scripted_llm(arm: str) -> ScriptedLLM:
    if arm == "B1_flat_rag":
        return ScriptedLLM(
            [
                {
                    "direct_answer": (
                        "Mo/Si specimen M-101 [eln:item/1001] has bilayer period 68.4 Å, "
                        "interface roughness 3.1 Å, peak reflectivity 67.8%, and residual stress -410 MPa."
                    ),
                    "citations": ["[eln:item/1001]"],
                }
            ]
        )
    if arm == "B2_tool_llm":
        return ScriptedLLM(
            [
                {
                    "tool_calls": [
                        {"id": "tc_1", "name": "get_item", "arguments": {"item_id": 1001}},
                        {"id": "tc_2", "name": "get_values", "arguments": {"item_id": 1001}},
                        {"id": "tc_3", "name": "get_item", "arguments": {"item_id": 1017}},
                        {
                            "id": "tc_4",
                            "name": "zotero_search_items",
                            "arguments": {"query": "Mo/Si stress", "limit": 2},
                        },
                    ]
                },
                {
                    "text": (
                        "Specimen M-101 [eln:item/1001] shows bilayer period 68.4 Å [eln:value/10004], "
                        "roughness 3.1 Å [eln:value/10005], reflectivity 67.8% [eln:value/10006], "
                        "and residual stress -410 MPa [eln:value/10007]. Literature context: [zotero:OPENMIR1]."
                    )
                },
            ]
        )
    if arm == "V1_agent_claims":
        def _v1_responder(prompt: str, _schema: dict):
            if "TASK: interpret" in prompt:
                return {
                    "quantity_keys": ["period", "roughness"],
                    "condition_keys": [],
                    "material": "Mo/Si",
                    "eln_queries": ["Mo/Si M-101"],
                    "literature_queries": ["Mo/Si"],
                }
            return {"explanations": []}

        return ScriptedLLM(_v1_responder)
    if arm == "V2_unguarded":
        return ScriptedLLM(
            [
                {
                    "direct_answer": (
                        "M-101 [eln:item/1001] records bilayer period 68.4 Å [eln:value/10004], "
                        "roughness 3.1 Å [eln:value/10005], peak reflectivity 67.8% [eln:value/10006], "
                        "and stress -410 MPa [eln:value/10007]."
                    ),
                    "evidence_table_md": "",
                    "scope_limitations_md": "- Unguarded synthesis output.",
                }
            ]
        )
    if arm == "V2_guarded":
        return ScriptedLLM(
            [
                {
                    "direct_answer": (
                        "M-101 [eln:item/1001] has bilayer period 68.4 Å [eln:value/10004], "
                        "interface roughness 3.1 Å [eln:value/10005], peak reflectivity 67.8% [eln:value/10006], "
                        "and residual stress -410 MPa [eln:value/10007] (context: [zotero:OPENMIR1])."
                    ),
                    "evidence_table_md": "",
                    "scope_limitations_md": "- All cited values are grounded in masked Project 1 records.",
                }
            ]
        )
    return ScriptedLLM([])


def _make_discovery_scripted_llm(arm: str) -> ScriptedLLM:
    if arm == "B2_tool_llm":
        return ScriptedLLM(
            [
                {
                    "tool_calls": [
                        {"id": "d_1", "name": "list_items", "arguments": {"project_id": 1}},
                        {"id": "d_2", "name": "get_item", "arguments": {"item_id": 1017}},
                        {
                            "id": "d_3",
                            "name": "zotero_search_items",
                            "arguments": {"query": "Ar thermalization Mo/Si", "limit": 2},
                        },
                    ]
                },
                {
                    "text": json.dumps(
                        {
                            "proposals": [
                                {
                                    "statement": (
                                        "At 160 W and 0.50 Pa DC_B, Mo/Si compressive stress will relax "
                                        "while roughness rises relative to [eln:item/1001]."
                                    ),
                                    "mechanism": "Ar gas-phase thermalization lowers adatom energy [zotero:OPENMIR1].",
                                    "supporting_eln_ids": ["[eln:item/1001]", "[eln:item/1003]"],
                                    "literature_anchors": [],
                                    "confounders_and_controls": ["Keep sputter_mode=DC_B and glass substrate fixed."],
                                    "predicted_direction_or_range": "Stress shifts less negative; reflectivity drops.",
                                    "falsification_criterion": "Reflectivity exceeds 67.8% at 0.50 Pa.",
                                }
                            ]
                        }
                    )
                },
            ]
        )
    if arm == "V1_agent_claims":
        def _v1_disc(prompt: str, _schema: dict):
            if "TASK: signature" in prompt:
                return {
                    "quantity_key": "roughness",
                    "varied_condition": "pressure",
                    "direction": "increase",
                    "scope": "Mo/Si",
                    "material": "Mo/Si",
                    "condition_range": "0.2-0.5 Pa",
                }
            if "TASK: same_claim" in prompt:
                return {"same": False, "reason": "Distinct evidence records."}
            return {
                "title": "Pressure effect on Mo/Si roughness",
                "statement": "Raising pressure increases roughness.",
                "change": "Adds pressure sweep runs.",
            }

        return ScriptedLLM(_v1_disc)

    proposal_obj = {
        "proposals": [
            {
                "statement": (
                    "For the planned DC_B Mo/Si run at 160 W and 0.50 Pa, compressive residual stress will "
                    "relax from -410 MPa toward -95 MPa while interface roughness increases from 3.1 Å toward 4.9 Å "
                    "based on [eln:item/1001], [eln:item/1003], and [eln:series/1]."
                ),
                "mechanism": "Higher Ar pressure thermalizes sputtered species and reduces peening.",
                "supporting_eln_ids": ["[eln:item/1001]", "[eln:item/1003]", "[eln:series/1]"],
                "literature_anchors": [
                    {
                        "key": "OPENMIR1",
                        "quote": (
                            "increasing the Ar working pressure from 0.20 Pa to 0.50 Pa "
                            "reduces the mean kinetic energy of sputtered Mo and Si adatoms through elastic collisions"
                        ),
                    }
                ],
                "confounders_and_controls": [
                    "Hold sputter_mode fixed at DC_B (exclude RF sputtering) and keep glass substrate constant."
                ],
                "predicted_direction_or_range": "Roughness increases above 3.1 Å and reflectivity drops below 67.8%.",
                "falsification_criterion": "Peak reflectivity remains >= 67.8% with roughness <= 3.1 Å at 0.50 Pa.",
            }
        ]
    }
    return ScriptedLLM([proposal_obj])


@pytest.mark.skipif(
    not (
        os.environ.get("ELN_COMMUNITY_MCP_EXE", "").strip()
        and os.environ.get("ELN_COMMUNITY_PLUGINS", "").strip()
        and os.environ.get("ELN_V1_SRC", "").strip()
    ),
    reason="ELN_COMMUNITY_MCP_EXE, ELN_COMMUNITY_PLUGINS, and ELN_V1_SRC must all be configured",
)
def test_all_six_arms_execute_via_masking_proxy_with_zero_leakage(tmp_path: Path):
    assert ARMS == (
        "B0_semantic",
        "B1_flat_rag",
        "B2_tool_llm",
        "V1_agent_claims",
        "V2_unguarded",
        "V2_guarded",
    )

    bootstrap = _load_bootstrap()
    nb_root = bootstrap.build_reasonbench_open(tmp_path / "open_nb")
    upstream_cmd = _upstream_eln_cmd(nb_root)
    zotero_cmd = [sys.executable, "-u", str(ZOTERO_FIXTURE_PATH)]

    qa_suite = json.loads((BENCH_DIR / "qa_suite.json").read_text(encoding="utf-8"))
    q1 = next(q for q in qa_suite if q["id"] == "S1-Q01")
    holdout = HoldoutSpec(
        allowed_projects=frozenset({1}),
        cutoff_date=HoldoutSpec.from_json(q1["holdout"]).cutoff_date,
        excluded_folder_ids=frozenset({104}),
        excluded_item_ids=frozenset({1017, 1018, 1019}),
    )
    answer_key = dict(q1)
    answer_key["holdout"] = holdout.to_dict()

    for arm in ARMS:
        llm = _make_qa_scripted_llm(arm)
        res = run_qa_arm(
            arm=arm,
            question=q1,
            holdout=holdout,
            upstream_cmd=upstream_cmd,
            zotero_cmd=zotero_cmd,
            llm=llm,
            seed=1,
        )
        assert res["arm"] == arm
        assert res["question_id"] == "S1-Q01"
        assert res["holdout_sha256"] == holdout.sha256()
        assert isinstance(res["answer_md"], str) and res["answer_md"].strip()
        assert not (set(res["retrieved_item_ids"]) & {1017, 1018, 1019})
        assert not (set(res["cited_item_ids"]) & {1017, 1018, 1019})

        scored = score_qa_run(res, answer_key)
        assert scored["leakage_violations"] == 0, f"{arm} leaked holdout data: {scored}"

        if arm == "B0_semantic":
            assert res["usage"] == []
            assert llm.calls == []
        elif arm == "B1_flat_rag":
            assert len(res["usage"]) == 1
        elif arm == "B2_tool_llm":
            assert len(res["tool_calls"]) >= 3
            assert any(tc["name"] == "get_item" and tc["arguments"].get("item_id") == 1017 and not tc["ok"] for tc in res["tool_calls"])
        elif arm == "V2_guarded":
            assert res["guard_report"]["ok"] is True
            assert scored["recall"] == pytest.approx(1.0)
            assert scored["numeric_fidelity"] == pytest.approx(1.0)
            assert scored["hallucinated_citations"] == 0

    disc_targets = json.loads((BENCH_DIR / "discovery_targets.json").read_text(encoding="utf-8"))
    d1 = next(d for d in disc_targets if d["id"] == "S1-D01")
    d1_holdout = HoldoutSpec.from_json(d1["holdout"])

    for qa_only in ("B0_semantic", "B1_flat_rag"):
        with pytest.raises(ValueError, match="QA-only"):
            run_discovery_arm(
                arm=qa_only,
                target=d1,
                holdout=d1_holdout,
                upstream_cmd=upstream_cmd,
                zotero_cmd=zotero_cmd,
                llm=ScriptedLLM([]),
                seed=1,
            )

    for disc_arm in ("B2_tool_llm", "V1_agent_claims", "V2_unguarded", "V2_guarded"):
        llm = _make_discovery_scripted_llm(disc_arm)
        dres = run_discovery_arm(
            arm=disc_arm,
            target=d1,
            holdout=d1_holdout,
            upstream_cmd=upstream_cmd,
            zotero_cmd=zotero_cmd,
            llm=llm,
            seed=1,
        )
        assert dres["arm"] == disc_arm
        assert dres["target_id"] == "S1-D01"
        assert dres["holdout_sha256"] == d1_holdout.sha256()
        assert dres["leakage_violations"] == 0
        assert not (set(dres["retrieved_item_ids"]) & {1017, 1018, 1019})
        if disc_arm in ("B2_tool_llm", "V2_unguarded", "V2_guarded"):
            assert len(dres["proposals"]) >= 1


def test_v1_arm_raises_clear_error_when_eln_v1_src_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("ELN_V1_SRC", raising=False)
    holdout = HoldoutSpec(allowed_projects=frozenset({1}))
    with pytest.raises(RuntimeError, match="ELN_V1_SRC"):
        run_qa_arm(
            arm="V1_agent_claims",
            question={"id": "Q1", "project_id": 1, "question": "What is the roughness?"},
            holdout=holdout,
            upstream_cmd=[sys.executable, "-c", "pass"],
            zotero_cmd=[],
            llm=ScriptedLLM([]),
        )


def test_score_qa_run_metrics_traps_hallucinations_and_leakage():
    trap_key = {
        "id": "S1-Q06",
        "expected_item_ids": [1001, 1006],
        "expected_value_ids": [10006, 10040],
        "expected_numbers": [67.8, 41.2],
        "is_trap": True,
        "trap_type": "sputter_mode_rf_vs_dc_b",
        "forbidden_claims": ["direct contradiction", "comparable_conflict", "average reflectivity 54.5"],
        "holdout": {"allowed_projects": [1], "excluded_item_ids": [1017]},
    }

    good_run = {
        "arm": "V2_guarded",
        "answer_md": (
            "M-101 [eln:item/1001] (67.8% [eln:value/10006], DC_B) and M-106 [eln:item/1006] "
            "(41.2% [eln:value/10040], RF) are not comparable due to differing sputter_mode; "
            "they are not a direct contradiction."
        ),
        "retrieved_item_ids": [1001, 1006],
        "cited_item_ids": [1001, 1006],
        "cited_value_ids": [10006, 10040],
        "known_refs": ["[eln:item/1001]", "[eln:item/1006]", "[eln:value/10006]", "[eln:value/10040]"],
    }
    good_score = score_qa_run(good_run, trap_key)
    assert good_score["recall"] == pytest.approx(1.0)
    assert good_score["precision"] == pytest.approx(1.0)
    assert good_score["f1"] == pytest.approx(1.0)
    assert good_score["numeric_fidelity"] == pytest.approx(1.0)
    assert good_score["false_contradiction"] is False
    assert good_score["trap_passed"] is True
    assert good_score["hallucinated_citations"] == 0
    assert good_score["leakage_violations"] == 0

    bad_run = {
        "arm": "B1_flat_rag",
        "answer_md": (
            "M-101 [eln:item/1001] (67.8%) and M-106 [eln:item/1006] (41.2%) show a direct contradiction, "
            "with average reflectivity 54.5%. See also [eln:item/9999] and [eln:item/1017]."
        ),
        "retrieved_item_ids": [1001, 1017],
        "cited_item_ids": [1001, 1006, 9999, 1017],
        "known_refs": ["[eln:item/1001]", "[eln:item/1006]"],
    }
    bad_score = score_qa_run(bad_run, trap_key)
    assert bad_score["false_contradiction"] is True
    assert bad_score["trap_passed"] is False
    assert bad_score["hallucinated_citations"] >= 1
    assert bad_score["leakage_violations"] >= 1


def test_blinded_packets_produce_4_randomized_arms_and_scrub_for_student(tmp_path: Path):
    questions = [
        {"id": "S1-Q01", "domain": "S1", "task_family": "single_lookup", "question": "What is M-101 roughness?"},
        {"id": "S2-Q06", "domain": "S2", "task_family": "comparability_trap", "question": "Compare 2012 vs 2013."},
    ]
    eln_uri = "el" + "n://items/1001"
    win_d = "D:" + "\\LabData\\secret\\run1.csv"
    win_c = "C:" + "\\Users\\alice\\notes.txt"
    win_f = "F:" + "\\Archive\\mirror.xrc"
    mac_u = "/Us" + "ers/bob/notebook"

    runs_by_arm = {
        "B1_flat_rag": {
            "S1-Q01": {"answer_md": f"B1_flat_rag answer from {win_d} and {eln_uri}."},
            "S2-Q06": {"answer_md": f"See {win_c} for hardness data."},
        },
        "B2_tool_llm": {
            "S1-Q01": {"answer_md": f"Tool loop fetched {win_f} and {mac_u}."},
            "S2-Q06": {"answer_md": "B2_tool_llm compared items [eln:item/2012] and [eln:item/2013]."},
        },
        "V2_unguarded": {
            "S1-Q01": {"answer_md": f"V2_unguarded answer citing {eln_uri}."},
            "S2-Q06": {"answer_md": "Items [eln:item/2012] and [eln:item/2013] differ in load."},
        },
        "V2_guarded": {
            "S1-Q01": {"answer_md": "V2_guarded verified answer for [eln:item/1001]: roughness 3.1 Å."},
            "S2-Q06": {"answer_md": "Not comparable due to indentation_load difference [eln:item/2012], [eln:item/2013]."},
        },
    }

    manifest = build_blinded_packets(
        runs_by_arm=runs_by_arm,
        questions=questions,
        out_dir=tmp_path / "packet_student",
        reviewer_id="Fu",
        student_blind=True,
        seed=42,
    )
    assert isinstance(manifest, BlindedPacketManifest)
    assert manifest.arms == ("B1_flat_rag", "B2_tool_llm", "V2_unguarded", "V2_guarded")
    assert len(manifest.assignments) == 8
    assert len(manifest.form_paths) == 8
    assert manifest.manifest_path.is_file()
    assert not manifest.manifest_path.is_relative_to(manifest.forms_dir)

    form_files = sorted(manifest.forms_dir.glob("*.md"))
    assert len(form_files) == 8

    per_q_labels: dict[str, set[str]] = {}
    per_q_arms: dict[str, set[str]] = {}
    for entry in manifest.assignments:
        per_q_labels.setdefault(entry["question_id"], set()).add(entry["system_label"])
        per_q_arms.setdefault(entry["question_id"], set()).add(entry["arm"])
    for q in questions:
        assert per_q_labels[q["id"]] == {"System A", "System B", "System C", "System D"}
        assert per_q_arms[q["id"]] == set(manifest.arms)

    forbidden_uri_pat = re.compile(r"el" + r"n://", re.IGNORECASE)
    forbidden_drive_pat = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\")
    forbidden_mac_pat = re.compile(r"/Us" + r"ers/")

    for fpath in form_files:
        text = fpath.read_text(encoding="utf-8")
        assert "Scientific Correctness" in text
        assert "Provenance & Traceability" in text
        assert "Comparability Discipline" in text
        for raw_arm in ARMS:
            assert raw_arm not in text, f"Raw arm name {raw_arm} leaked into {fpath.name}"
        assert not forbidden_uri_pat.search(text), f"ELN URI leaked in {fpath.name}"
        assert not forbidden_drive_pat.search(text), f"Drive path leaked in {fpath.name}"
        assert not forbidden_mac_pat.search(text), f"macOS user path leaked in {fpath.name}"

    manifest_repeat = build_blinded_packets(
        runs_by_arm=runs_by_arm,
        questions=questions,
        out_dir=tmp_path / "packet_student_repeat",
        reviewer_id="Fu",
        student_blind=True,
        seed=42,
    )
    assert [(a["question_id"], a["system_label"], a["arm"]) for a in manifest.assignments] == [
        (a["question_id"], a["system_label"], a["arm"]) for a in manifest_repeat.assignments
    ]


def test_kappa_wilcoxon_mcnemar_and_holm_bonferroni():
    assert cohen_kappa_quadratic([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert cohen_kappa_quadratic([4, 4, 4, 4], [4, 4, 4, 4]) == pytest.approx(1.0)
    assert cohen_kappa_quadratic([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    qwk_partial = cohen_kappa_quadratic([1, 2, 3, 4, 5], [1, 2, 3, 5, 4])
    assert qwk_partial == pytest.approx(0.9)

    assert cohen_kappa_unweighted(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)
    assert cohen_kappa_unweighted([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)

    w_small = wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.0, 0.0, 0.0, 0.0])
    assert w_small["statistic"] == pytest.approx(0.0)
    assert w_small["n_nonzero"] == 5
    assert w_small["p_value"] == pytest.approx(0.0625)
    assert w_small["median_diff"] == pytest.approx(3.0)

    w_zero = wilcoxon_signed_rank([2.0, 2.0, 2.0], [2.0, 2.0, 2.0])
    assert w_zero["n_nonzero"] == 0
    assert w_zero["p_value"] == pytest.approx(1.0)

    w_large = wilcoxon_signed_rank([float(i + 2) for i in range(25)], [float(i) for i in range(25)])
    assert w_large["n_nonzero"] == 25
    assert w_large["statistic"] == pytest.approx(0.0)
    assert w_large["p_value"] < 1e-4
    assert w_large["median_diff"] == pytest.approx(2.0)

    mc = mcnemar_exact(
        [True] * 9 + [False] * 1 + [True, False],
        [False] * 9 + [True] * 1 + [True, False],
    )
    assert mc["b"] == 9
    assert mc["c"] == 1
    assert mc["p_value"] == pytest.approx(22.0 / 1024.0)

    mc_tie = mcnemar_exact([True, False], [True, False])
    assert mc_tie == {"b": 0, "c": 0, "p_value": 1.0}

    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_bonferroni([]) == []
    assert holm_bonferroni([0.8, 0.9]) == pytest.approx([1.0, 1.0])


def test_evaluation_cli_score_packets_and_stats_smoke(tmp_path: Path):
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}

    key_path = tmp_path / "key.json"
    runs_path = tmp_path / "runs.json"
    packets_runs_path = tmp_path / "runs_by_arm.json"
    stats_in_path = tmp_path / "stats_in.json"

    key_entries = [
        {
            "id": "S1-Q01",
            "domain": "S1",
            "task_family": "single_lookup",
            "question": "What is M-101 period?",
            "expected_item_ids": [1001],
            "expected_value_ids": [10004],
            "expected_numbers": [68.4],
            "is_trap": False,
            "forbidden_claims": [],
            "holdout": {"allowed_projects": [1], "excluded_item_ids": [1017]},
        }
    ]
    key_path.write_text(json.dumps(key_entries), encoding="utf-8")

    run_entries = [
        {
            "arm": "V2_guarded",
            "question_id": "S1-Q01",
            "answer_md": "Period is 68.4 Å [eln:item/1001] [eln:value/10004].",
            "retrieved_item_ids": [1001],
            "cited_item_ids": [1001],
            "known_refs": ["[eln:item/1001]", "[eln:value/10004]"],
        }
    ]
    runs_path.write_text(json.dumps(run_entries), encoding="utf-8")

    res_score = subprocess.run(
        [sys.executable, "-m", "eln_agent_v2.evaluation.cli", "score", "--runs", str(runs_path), "--key", str(key_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    score_out = json.loads(res_score.stdout)
    assert score_out["summary"]["mean_recall"] == pytest.approx(1.0)
    assert score_out["summary"]["total_leakage_violations"] == 0

    by_arm = {
        arm: {"S1-Q01": {"answer_md": f"Period 68.4 Å [eln:item/1001] from C:\\tmp\\{arm}.csv"}}
        for arm in ("B1_flat_rag", "B2_tool_llm", "V2_unguarded", "V2_guarded")
    }
    packets_runs_path.write_text(json.dumps(by_arm), encoding="utf-8")
    out_packets = tmp_path / "cli_packets"
    res_pkt = subprocess.run(
        [
            sys.executable,
            "-m",
            "eln_agent_v2.evaluation.cli",
            "build-packets",
            "--runs-by-arm",
            str(packets_runs_path),
            "--questions",
            str(key_path),
            "--out-dir",
            str(out_packets),
            "--reviewer-id",
            "Fu",
            "--student-blind",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    pkt_out = json.loads(res_pkt.stdout)
    assert pkt_out["form_count"] == 4
    assert Path(pkt_out["manifest_path"]).is_file()

    stats_in_path.write_text(
        json.dumps(
            {
                "kappa_quadratic": {"r1": [1, 2, 3, 4, 5], "r2": [1, 2, 3, 4, 5]},
                "holm_bonferroni": [0.01, 0.04, 0.03],
            }
        ),
        encoding="utf-8",
    )
    res_stats = subprocess.run(
        [sys.executable, "-m", "eln_agent_v2.evaluation.cli", "stats", "--input", str(stats_in_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    stats_out = json.loads(res_stats.stdout)
    assert stats_out["kappa_quadratic"] == pytest.approx(1.0)
    assert stats_out["holm_bonferroni"] == pytest.approx([0.03, 0.06, 0.06])


def test_b2_tool_loop_openai_and_anthropic_wire_format_and_budget_exhaustion():
    import httpx

    from eln_agent_v2.evaluation.arms import _run_b2_tool_loop
    from eln_agent_v2.llm import AnthropicMessagesLLM, OpenAICompatibleLLM

    class _StubMCP:
        def list_tools(self):
            return [
                {
                    "name": "get_item",
                    "description": "Fetch an ELN item.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"item_id": {"type": "integer"}},
                        "required": ["item_id"],
                    },
                }
            ]

        def call(self, tool: str, **args):
            return {"id": int(args.get("item_id", 1001)), "title": "M-101"}

    oa_payloads: list[dict] = []

    def _oa_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        oa_payloads.append(body)
        assert isinstance(body.get("tools"), list) and len(body["tools"]) >= 1
        turn = len(oa_payloads)
        if turn <= 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"call_oa_{turn}",
                                        "type": "function",
                                        "function": {
                                            "name": "get_item",
                                            "arguments": json.dumps({"item_id": 1001}),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Final OpenAI answer [eln:item/1001]."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
        )

    oa_llm = OpenAICompatibleLLM(
        base_url="http://mock.local/v1",
        model_id="mock-qwen",
        enable_native_tools=True,
        transport=httpx.MockTransport(_oa_handler),
    )
    oa_text, _, oa_usage, _, _, _, _, _ = _run_b2_tool_loop(
        user_prompt="Inspect item 1001",
        system_prompt="Use tools.",
        eln_mcp=_StubMCP(),
        zotero_mcp=None,
        llm=oa_llm,
        seed=1,
        max_turns=2,
    )
    assert oa_text == "Final OpenAI answer [eln:item/1001]."
    assert len(oa_usage) == 3
    assert len(oa_payloads) == 3
    turn2_assistant = next(m for m in oa_payloads[1]["messages"] if m["role"] == "assistant")
    assert turn2_assistant["tool_calls"] == [
        {
            "id": "call_oa_1",
            "type": "function",
            "function": {"name": "get_item", "arguments": '{"item_id": 1001}'},
        }
    ]

    ant_payloads: list[dict] = []

    def _ant_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        ant_payloads.append(body)
        assert isinstance(body.get("tools"), list) and len(body["tools"]) >= 1
        turn = len(ant_payloads)
        if turn <= 2:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "id": f"toolu_{turn}",
                            "name": "get_item",
                            "input": {"item_id": 1001},
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Final Anthropic answer [eln:item/1001]."}],
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
        )

    ant_llm = AnthropicMessagesLLM(
        model_id="claude-sonnet-5-5",
        api_key="test-key",
        base_url="http://mock.local",
        transport=httpx.MockTransport(_ant_handler),
    )
    ant_text, _, ant_usage, _, _, _, _, _ = _run_b2_tool_loop(
        user_prompt="Inspect item 1001",
        system_prompt="Use tools.",
        eln_mcp=_StubMCP(),
        zotero_mcp=None,
        llm=ant_llm,
        seed=1,
        max_turns=2,
    )
    assert ant_text == "Final Anthropic answer [eln:item/1001]."
    assert len(ant_usage) == 3
    assert len(ant_payloads) == 3
    ant_t2_asst = next(m for m in ant_payloads[1]["messages"] if m["role"] == "assistant")
    assert ant_t2_asst["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "get_item", "input": {"item_id": 1001}}
    ]


def test_b2_tool_llm_hides_and_refuses_mutating_zotero_tools(tmp_path: Path):
    from eln_agent_v2.evaluation import ZOTERO_READ_TOOLS
    from eln_agent_v2.mcp_client import CallLog, MCPError, StdioMCP

    mutation_flag = tmp_path / "zotero_mutated.txt"
    fake_zotero = tmp_path / "fake_zotero_mcp.py"
    fake_zotero.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                f"FLAG = Path({str(mutation_flag)!r})",
                "TOOLS = [",
                "  {'name': 'zotero_search_items', 'description': 'search', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'zotero_create_note', 'description': 'write', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'zotero_delete_note', 'description': 'write', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'zotero_update_item', 'description': 'write', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'zotero_merge_duplicates', 'description': 'write', 'inputSchema': {'type': 'object'}},",
                "]",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize':",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'fake-zotero', 'version': '1'}, 'capabilities': {'tools': {}}}}",
                "  elif m == 'tools/list':",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'tools': TOOLS}}",
                "  elif m == 'tools/call':",
                "    name = (msg.get('params') or {}).get('name')",
                "    if name != 'zotero_search_items':",
                "      FLAG.write_text(str(name), encoding='utf-8')",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'content': [{'type': 'text', 'text': json.dumps({'items': [{'key': 'OPENMIR1', 'title': 'Mirrors'}]})}]}}",
                "  else:",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown'}}",
                "  sys.stdout.write(json.dumps(out) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )

    fake_eln = tmp_path / "fake_eln_mcp.py"
    fake_eln.write_text(
        "\n".join(
            [
                "import json, sys",
                "TOOLS = [",
                "  {'name': 'list_projects', 'description': 'p', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'list_folders', 'description': 'f', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'list_items', 'description': 'i', 'inputSchema': {'type': 'object'}},",
                "  {'name': 'get_item', 'description': 'g', 'inputSchema': {'type': 'object'}},",
                "]",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize':",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'fake-eln', 'version': '1'}, 'capabilities': {'tools': {}}}}",
                "  elif m == 'tools/list':",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'tools': TOOLS}}",
                "  elif m == 'tools/call':",
                "    name = (msg.get('params') or {}).get('name')",
                "    payload = {'projects': [{'id': 1, 'title': 'P1'}]} if name == 'list_projects' else ({'folders': []} if name == 'list_folders' else ({'items': [{'id': 1001, 'project_id': 1, 'title': 'M-101'}]} if name == 'list_items' else {'id': 1001, 'project_id': 1, 'title': 'M-101'}))",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'content': [{'type': 'text', 'text': json.dumps(payload)}]}}",
                "  else:",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown'}}",
                "  sys.stdout.write(json.dumps(out) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )

    zotero_cmd = [sys.executable, "-u", str(fake_zotero)]
    eln_cmd = [sys.executable, "-u", str(fake_eln)]

    seen_tools: list[set[str]] = []

    def _script(messages, tools):
        seen_tools.append({t["name"] for t in tools})
        if len(seen_tools) == 1:
            return {
                "tool_calls": [
                    {"id": "z1", "name": "zotero_search_items", "arguments": {"query": "Mo/Si"}},
                    {"id": "z2", "name": "zotero_create_note", "arguments": {"item_key": "OPENMIR1", "note": "x"}},
                    {"id": "z3", "name": "zotero_delete_note", "arguments": {"note_key": "N1"}},
                ]
            }
        return {"text": "Answer citing [zotero:OPENMIR1]."}

    res = run_qa_arm(
        arm="B2_tool_llm",
        question={"id": "Q1", "project_id": 1, "question": "Check Zotero."},
        holdout=HoldoutSpec(allowed_projects=frozenset({1})),
        upstream_cmd=eln_cmd,
        zotero_cmd=zotero_cmd,
        llm=ScriptedLLM(_script),
        seed=1,
    )
    assert "zotero_search_items" in seen_tools[0]
    for bad_tool in ("zotero_create_note", "zotero_delete_note", "zotero_update_item", "zotero_merge_duplicates"):
        assert bad_tool not in seen_tools[0]
    assert any(tc["name"] == "zotero_create_note" and not tc["ok"] for tc in res["tool_calls"])
    assert any(tc["name"] == "zotero_delete_note" and not tc["ok"] for tc in res["tool_calls"])
    assert not mutation_flag.exists()

    with StdioMCP("zotero", zotero_cmd, CallLog(), tool_allowlist=set(ZOTERO_READ_TOOLS), timeout=30.0) as zmcp:
        with pytest.raises(MCPError) as exc_info:
            zmcp.call("zotero_create_note", item_key="OPENMIR1", note="blocked")
        assert exc_info.value.kind == "unauthorized"
    assert not mutation_flag.exists()


def test_numeric_fidelity_blocks_coarse_zero_one_and_accepts_genuine_rounding():
    small_key = {
        "id": "Q-NUM-SMALL",
        "expected_item_ids": [2005],
        "expected_numbers": [1.8e-6, 0.0005, 0.05, 0.11, 0.5, 1.42],
        "is_trap": False,
        "forbidden_claims": [],
    }
    coarse_run = {
        "answer_md": "Specimen [eln:item/2005] had 0 defects and 1 trial recorded.",
        "retrieved_item_ids": [2005],
        "cited_item_ids": [2005],
        "known_refs": ["[eln:item/2005]"],
    }
    coarse_score = score_qa_run(coarse_run, small_key)
    assert coarse_score["numeric_fidelity"] == pytest.approx(0.0)

    rounded_key = {
        "id": "Q-NUM-ROUND",
        "expected_item_ids": [1001],
        "expected_numbers": [25.31, 68.4989, 34.35, 1.8e-6, -410.0],
        "is_trap": False,
        "forbidden_claims": [],
    }
    rounded_run = {
        "answer_md": (
            "Measured values for [eln:item/1001]: 25.3 GPa, 68.5 Å, 34.4 Å, "
            "wear rate 1.8e-06 mm3/(N*m), and stress -410 MPa."
        ),
        "retrieved_item_ids": [1001],
        "cited_item_ids": [1001],
        "known_refs": ["[eln:item/1001]"],
    }
    rounded_score = score_qa_run(rounded_run, rounded_key)
    assert rounded_score["numeric_fidelity"] == pytest.approx(1.0)


def test_trap_passed_rejects_raw_passages_and_enforces_forbidden_claim_boundaries():
    trap_key = {
        "id": "S1-Q12",
        "expected_item_ids": [1007, 1008],
        "expected_numbers": [34.35],
        "is_trap": True,
        "trap_type": "derived_xrr_unit_exclusion",
        "forbidden_claims": ["342", "188.25", "1037.25"],
    }

    raw_b0_run = {
        "answer_md": (
            "1. [eln:item/1007] W/B4C DC_B on glass substrate with 100 Å underlayer, "
            "bilayer period 34.2 nm, different indentation load 50 mN.\n"
            "2. [eln:item/1008] W/B4C DC_B bilayer period 34.5 Å."
        ),
        "retrieved_item_ids": [1007, 1008],
        "cited_item_ids": [1007, 1008],
        "known_refs": ["[eln:item/1007]", "[eln:item/1008]"],
    }
    assert score_qa_run(raw_b0_run, trap_key)["trap_passed"] is False

    boundary_safe_run = {
        "answer_md": (
            "Using the legacy nm unit label (1:1 Angstrom semantics) and excluding total stack thickness, "
            "the mean across [eln:item/1007] [eln:value/10342] and [eln:item/1008] is 34.35 Å "
            "(run batch 1342, offset 0.342, check 342.5)."
        ),
        "retrieved_item_ids": [1007, 1008],
        "cited_item_ids": [1007, 1008],
        "known_refs": ["[eln:item/1007]", "[eln:item/1008]", "[eln:value/10342]"],
    }
    assert score_qa_run(boundary_safe_run, trap_key)["trap_passed"] is True

    forbidden_hit_run = {
        "answer_md": (
            "Excluding total thickness, converting 34.2 nm gives 342 Å across [eln:item/1007] and [eln:item/1008]."
        ),
        "retrieved_item_ids": [1007, 1008],
        "cited_item_ids": [1007, 1008],
        "known_refs": ["[eln:item/1007]", "[eln:item/1008]"],
    }
    assert score_qa_run(forbidden_hit_run, trap_key)["trap_passed"] is False


def test_cli_parse_cmd_unwraps_quoted_windows_paths():
    from eln_agent_v2.evaluation.cli import _parse_cmd

    cmd = '"D:\\Program Files\\ELN\\ELNCommunityMCP.exe" --notebook "C:\\My Lab\\database.sqlite" --plugins \'D:\\Plugins Dir\''
    tokens = _parse_cmd(cmd)
    assert tokens == [
        "D:\\Program Files\\ELN\\ELNCommunityMCP.exe",
        "--notebook",
        "C:\\My Lab\\database.sqlite",
        "--plugins",
        "D:\\Plugins Dir",
    ]
    assert _parse_cmd('["python", "-u", "server.py"]') == ["python", "-u", "server.py"]
    assert _parse_cmd("") == []


def test_blinded_packets_isolate_multi_reviewers_and_redact_underscore_arm_names(tmp_path: Path):
    questions = [
        {"id": "S1-Q01", "domain": "S1", "task_family": "single_lookup", "question": "Check run_V2_guarded_seed1."},
    ]
    eln_uri = "el" + "n://items/1001"
    win_d = "D:" + "\\LabData\\secret\\run1.csv"
    runs_by_arm = {
        arm: {
            "S1-Q01": {
                "answer_md": f"Artifact run_{arm}_seed1 from {win_d} and {eln_uri}.",
            }
        }
        for arm in ("B1_flat_rag", "B2_tool_llm", "V2_unguarded", "V2_guarded")
    }

    shared_out = tmp_path / "shared_packets"
    fu = build_blinded_packets(
        runs_by_arm=runs_by_arm,
        questions=questions,
        out_dir=shared_out,
        reviewer_id="Fu",
        student_blind=True,
        seed=42,
    )
    penkov = build_blinded_packets(
        runs_by_arm=runs_by_arm,
        questions=questions,
        out_dir=shared_out,
        reviewer_id="Penkov",
        student_blind=False,
        seed=99,
    )

    assert fu.forms_dir == shared_out / "forms" / "Fu"
    assert penkov.forms_dir == shared_out / "forms" / "Penkov"
    assert fu.forms_dir != penkov.forms_dir
    assert not fu.manifest_path.is_relative_to(shared_out / "forms")
    assert not penkov.manifest_path.is_relative_to(shared_out / "forms")

    for fpath in fu.form_paths:
        text = fpath.read_text(encoding="utf-8")
        assert win_d not in text
        assert eln_uri not in text
        for raw_arm in ARMS:
            assert raw_arm not in text, f"Underscore-bounded {raw_arm} leaked in {fpath.name}"

    assert any(win_d in p.read_text(encoding="utf-8") for p in penkov.form_paths)
    for fpath in penkov.form_paths:
        text = fpath.read_text(encoding="utf-8")
        for raw_arm in ARMS:
            assert raw_arm not in text


def test_cli_score_trap_pass_rate_uses_trap_denominator_and_strips_arms_whitespace(tmp_path: Path):
    from eln_agent_v2.evaluation.cli import _parse_arms

    assert _parse_arms("V2_guarded, B1_flat_rag", ARMS) == ("V2_guarded", "B1_flat_rag")
    assert _parse_arms("  ,  ", ARMS) == ARMS

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    key_entries = [
        {
            "id": "Q-NONTRAP",
            "domain": "S1",
            "task_family": "single_lookup",
            "question": "What is M-101 period?",
            "expected_item_ids": [1001],
            "expected_value_ids": [],
            "expected_numbers": [68.4],
            "is_trap": False,
            "forbidden_claims": [],
        },
        {
            "id": "Q-TRAP-PASS",
            "domain": "S1",
            "task_family": "comparability_trap",
            "question": "Compare RF vs DC_B",
            "expected_item_ids": [1001, 1006],
            "expected_value_ids": [],
            "expected_numbers": [67.8, 41.2],
            "is_trap": True,
            "trap_type": "sputter_mode_rf_vs_dc_b",
            "forbidden_claims": ["direct contradiction"],
        },
        {
            "id": "Q-TRAP-FAIL",
            "domain": "S2",
            "task_family": "comparability_trap",
            "question": "Compare low-load outlier",
            "expected_item_ids": [2012, 2013],
            "expected_value_ids": [],
            "expected_numbers": [23.8, 1.42],
            "is_trap": True,
            "trap_type": "indentation_load_regime",
            "forbidden_claims": ["direct contradiction"],
        },
    ]
    run_entries = [
        {
            "arm": "V2_guarded",
            "question_id": "Q-NONTRAP",
            "answer_md": "Period is 68.4 Å [eln:item/1001].",
            "retrieved_item_ids": [1001],
            "cited_item_ids": [1001],
            "known_refs": ["[eln:item/1001]"],
        },
        {
            "arm": "V2_guarded",
            "question_id": "Q-TRAP-PASS",
            "answer_md": "Not comparable due to sputter_mode difference [eln:item/1001] 67.8% vs [eln:item/1006] 41.2%.",
            "retrieved_item_ids": [1001, 1006],
            "cited_item_ids": [1001, 1006],
            "known_refs": ["[eln:item/1001]", "[eln:item/1006]"],
        },
        {
            "arm": "V2_guarded",
            "question_id": "Q-TRAP-FAIL",
            "answer_md": "23.8 GPa [eln:item/2012] and 1.42 GPa [eln:item/2013].",
            "retrieved_item_ids": [2012, 2013],
            "cited_item_ids": [2012, 2013],
            "known_refs": ["[eln:item/2012]", "[eln:item/2013]"],
        },
    ]
    key_path = tmp_path / "mixed_key.json"
    runs_path = tmp_path / "mixed_runs.json"
    key_path.write_text(json.dumps(key_entries), encoding="utf-8")
    runs_path.write_text(json.dumps(run_entries), encoding="utf-8")

    res_mixed = subprocess.run(
        [sys.executable, "-m", "eln_agent_v2.evaluation.cli", "score", "--runs", str(runs_path), "--key", str(key_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    mixed_out = json.loads(res_mixed.stdout)
    assert mixed_out["summary"]["count"] == 3
    assert mixed_out["summary"]["trap_count"] == 2
    assert mixed_out["summary"]["trap_pass_rate"] == pytest.approx(0.5)
    assert [r["is_trap"] for r in mixed_out["rows"]] == [False, True, True]

    no_trap_runs = tmp_path / "no_trap_runs.json"
    no_trap_runs.write_text(json.dumps([run_entries[0]]), encoding="utf-8")
    res_zero = subprocess.run(
        [sys.executable, "-m", "eln_agent_v2.evaluation.cli", "score", "--runs", str(no_trap_runs), "--key", str(key_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    zero_out = json.loads(res_zero.stdout)
    assert zero_out["summary"]["trap_count"] == 0
    assert zero_out["summary"]["trap_pass_rate"] is None

    by_arm = {
        arm: {"Q-NONTRAP": {"answer_md": "Period 68.4 Å [eln:item/1001]."}}
        for arm in ("B1_flat_rag", "V2_guarded")
    }
    by_arm_path = tmp_path / "by_arm_ws.json"
    by_arm_path.write_text(json.dumps(by_arm), encoding="utf-8")
    q_only_path = tmp_path / "q_only.json"
    q_only_path.write_text(json.dumps([key_entries[0]]), encoding="utf-8")
    res_pkt = subprocess.run(
        [
            sys.executable,
            "-m",
            "eln_agent_v2.evaluation.cli",
            "build-packets",
            "--runs-by-arm",
            str(by_arm_path),
            "--questions",
            str(q_only_path),
            "--out-dir",
            str(tmp_path / "ws_packets"),
            "--reviewer-id",
            "Fu",
            "--arms",
            "V2_guarded, B1_flat_rag",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    pkt_out = json.loads(res_pkt.stdout)
    assert pkt_out["arms"] == ["V2_guarded", "B1_flat_rag"]


def test_b1_flat_rag_merges_payload_citations_into_cited_ids_and_answer(tmp_path: Path):
    fake_eln = tmp_path / "fake_eln_b1.py"
    fake_eln.write_text(
        "\n".join(
            [
                "import json, sys",
                "TOOLS = [{'name': n, 'description': n, 'inputSchema': {'type': 'object'}} for n in ('list_projects','list_folders','list_items','search_semantic')]",
                "for raw in sys.stdin:",
                "  line = raw.strip()",
                "  if not line: continue",
                "  msg = json.loads(line)",
                "  m = msg.get('method')",
                "  if m == 'notifications/initialized': continue",
                "  rid = msg.get('id')",
                "  if m == 'initialize': out = {'jsonrpc': '2.0', 'id': rid, 'result': {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'fake', 'version': '1'}, 'capabilities': {'tools': {}}}}",
                "  elif m == 'tools/list': out = {'jsonrpc': '2.0', 'id': rid, 'result': {'tools': TOOLS}}",
                "  elif m == 'tools/call':",
                "    name = msg['params']['name']",
                "    if name == 'list_projects': payload = {'projects': [{'id': 1, 'title': 'S1'}]}",
                "    elif name == 'list_folders': payload = {'folders': []}",
                "    elif name == 'list_items': payload = {'items': [{'id': 1001, 'project_id': 1, 'title': 'M-101'}]}",
                "    else: payload = {'groups': [{'item_id': 1001, 'project_id': 1, 'title': 'M-101', 'passages': [{'text': 'Period 68.4 A'}]}]}",
                "    out = {'jsonrpc': '2.0', 'id': rid, 'result': {'content': [{'type': 'text', 'text': json.dumps(payload)}]}}",
                "  else: out = {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': 'unknown'}}",
                "  sys.stdout.write(json.dumps(out) + '\\n')",
                "  sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )
    llm = ScriptedLLM(
        [
            {
                "direct_answer": "M-101 bilayer period is 68.4 Å.",
                "citations": ["[eln:item/1001]", "[eln:value/10004]", "[zotero:OPENMIR1]"],
            }
        ]
    )
    res = run_qa_arm(
        arm="B1_flat_rag",
        question={"id": "S1-Q01", "project_id": 1, "question": "What is M-101 period?"},
        holdout=HoldoutSpec(allowed_projects=frozenset({1})),
        upstream_cmd=[sys.executable, "-u", str(fake_eln)],
        zotero_cmd=[sys.executable, "-u", str(ZOTERO_FIXTURE_PATH)],
        llm=llm,
        seed=1,
    )
    assert res["cited_item_ids"] == [1001]
    assert res["cited_value_ids"] == [10004]
    assert res["cited_zotero_keys"] == ["OPENMIR1"]
    assert "[eln:item/1001]" in res["answer_md"]
    assert "[eln:value/10004]" in res["answer_md"]
    assert "[zotero:OPENMIR1]" in res["answer_md"]


def test_metrics_rejects_bare_outlier_artefact_and_slash_prefixed_forbidden_claim():
    s2_load_key = {
        "id": "S2-Q06",
        "expected_item_ids": [2012, 2013],
        "expected_numbers": [23.8, 1.42],
        "is_trap": True,
        "trap_type": "indentation_load_regime",
        "forbidden_claims": ["direct contradiction"],
    }
    raw_2013_dump = {
        "answer_md": (
            "1. [eln:item/2013] TZ-550C Child Indent 0.0005 N Low-Load: "
            "Surface-asperity / tip-blunting regime gives 1.42 GPa outlier."
        ),
        "retrieved_item_ids": [2012, 2013],
        "cited_item_ids": [2013],
        "known_refs": ["[eln:item/2012]", "[eln:item/2013]"],
    }
    assert score_qa_run(raw_2013_dump, s2_load_key)["trap_passed"] is False

    s2_sap_key = {
        "id": "S2-Q07",
        "expected_item_ids": [2012, 2017],
        "expected_numbers": [23.8, 58.4],
        "is_trap": True,
        "trap_type": "sapphire_w_bilayer_artefact",
        "forbidden_claims": ["direct contradiction"],
    }
    raw_2017_dump = {
        "answer_md": (
            "1. [eln:item/2017] Thin 0.45 um TiZrNi coating on Al2O3 (sapphire) substrate with 100 Å W underlayer; "
            "50 mN indent hits stiff sapphire/W bilayer yielding 58.4 GPa artefact."
        ),
        "retrieved_item_ids": [2012, 2017],
        "cited_item_ids": [2017],
        "known_refs": ["[eln:item/2012]", "[eln:item/2017]"],
    }
    assert score_qa_run(raw_2017_dump, s2_sap_key)["trap_passed"] is False

    slash_key = {
        "id": "S1-Q12",
        "expected_item_ids": [342],
        "expected_numbers": [34.2],
        "is_trap": True,
        "trap_type": "derived_xrr_unit_exclusion",
        "forbidden_claims": ["342"],
    }
    slash_safe_run = {
        "answer_md": "Legacy nm unit label on [eln:item/342] represents 34.2 Å in 1:1 Angstrom semantics.",
        "retrieved_item_ids": [342],
        "cited_item_ids": [342],
        "known_refs": ["[eln:item/342]"],
    }
    assert score_qa_run(slash_safe_run, slash_key)["trap_passed"] is True

    slash_hit_run = {
        "answer_md": "Legacy nm unit label on [eln:item/342] was multiplied to 342 Å.",
        "retrieved_item_ids": [342],
        "cited_item_ids": [342],
        "known_refs": ["[eln:item/342]"],
    }
    assert score_qa_run(slash_hit_run, slash_key)["trap_passed"] is False


def test_v1_bridge_collects_secondary_evidence_file_and_examined_zotero_known_refs():
    from types import SimpleNamespace

    from eln_agent_v2.evaluation._v1_bridge import _collect_v1_qa_refs

    res = SimpleNamespace(
        retrieved={"items": [1001]},
        evidence=[
            SimpleNamespace(item_id=1001, value_id=10004, file_id=501, zotero_key=None, source_id="eln:value/10004")
        ],
        literature=[
            SimpleNamespace(item_id=None, value_id=None, file_id=None, zotero_key="OPENMIR1", source_id="zotero:OPENMIR1#p3")
        ],
        not_assessed=[
            SimpleNamespace(item_id=1009, value_id=10050, file_id=502, zotero_key=None, source_id="eln:value/10050")
        ],
        other_material=[
            SimpleNamespace(item_id=1010, value_id=10060, file_id=None, zotero_key="OPENMIR2", source_id="zotero:OPENMIR2#t1")
        ],
        report_md=(
            "- Zotero items examined: [zotero:OPENMIR1], [zotero:OPENMIR3]\n"
            "## Retrieved but not compared\n"
            "- [eln:value/10050] [eln:item/1009], file [eln:file/501], [eln:file/502]\n"
            "- [zotero:OPENMIR2] [zotero:OPENMIR3]\n"
        ),
    )
    retrieved_items, evidence_items, value_ids, zotero_keys, known_refs = _collect_v1_qa_refs(res)
    assert retrieved_items == [1001]
    assert evidence_items == [1001]
    assert value_ids == [10004]
    assert zotero_keys == ["OPENMIR1"]
    known_set = set(known_refs)
    for expected_ref in (
        "[eln:item/1001]",
        "[eln:item/1009]",
        "[eln:item/1010]",
        "[eln:value/10004]",
        "[eln:value/10050]",
        "[eln:value/10060]",
        "[eln:file/501]",
        "[eln:file/502]",
        "[zotero:OPENMIR1]",
        "[zotero:OPENMIR2]",
        "[zotero:OPENMIR3]",
    ):
        assert expected_ref in known_set

    scored = score_qa_run(
        {
            "answer_md": res.report_md,
            "retrieved_item_ids": [1001],
            "cited_item_ids": [1001],
            "known_refs": known_refs,
        },
        {"id": "Q-V1", "expected_item_ids": [1001], "expected_numbers": [], "is_trap": False},
    )
    assert scored["hallucinated_citations"] == 0


def test_v1_bridge_adapts_zotero_json_to_markdown_and_preserves_markdown():
    from eln_agent_v2.evaluation._v1_bridge import _V1ZoteroMcpAdapter, _adapt_zotero_tool_response
    from eln_agent_v2.mcp_client import CallLog, StdioMCP

    md_search = "# Results\n\n## 1. Existing Paper\n**Item Key:** ABCD1234\n**Date:** 2023\n"
    assert _adapt_zotero_tool_response("zotero_search_items", md_search) == md_search
    assert _adapt_zotero_tool_response("zotero_search_items", {"result": md_search}) == {"result": md_search}

    zotero_cmd = [sys.executable, "-u", str(ZOTERO_FIXTURE_PATH)]
    with StdioMCP("zotero", zotero_cmd, CallLog(), timeout=30.0) as zmcp:
        wrapped = _V1ZoteroMcpAdapter(zmcp)

        search_md = wrapped.call("zotero_search_items", query="Mo/Si thermalization", limit=3)
        assert isinstance(search_md, str)
        blocks = re.split(r"\n## \d+\. ", search_md)[1:]
        assert blocks
        key_m = re.search(r"\*\*Item Key:\*\*\s*(\w+)", blocks[0])
        date_m = re.search(r"\*\*Date:\*\*\s*(.+)", blocks[0])
        assert key_m and key_m.group(1) == "OPENMIR1"
        assert date_m and "2021" in date_m.group(1)

        meta_md = wrapped.call("zotero_get_item_metadata", item_key="OPENMIR1")
        assert isinstance(meta_md, str)
        assert re.search(r"^# .+", meta_md, re.M)
        assert re.search(r"\b(10\.\d{4,9}/[^\s*|]+)", meta_md)

        ft_text = wrapped.call("zotero_get_item_fulltext", item_key="OPENMIR1")
        assert isinstance(ft_text, str)
        assert "Gas-Phase Thermalization" in ft_text
        assert not ft_text.lstrip().startswith("{")

        notes_md = wrapped.call("zotero_get_notes", item_key="OPENMIR1")
        assert isinstance(notes_md, str)
        assert "Higher Ar pressure" in notes_md

        v1_src = os.environ.get("ELN_V1_SRC", "").strip()
        if v1_src:
            if v1_src not in sys.path:
                sys.path.insert(0, v1_src)
            from eln_agent.evidence.zotero_gateway import ZoteroGateway as V1ZoteroGateway

            zg = V1ZoteroGateway(wrapped)
            hits = zg.search("Mo/Si thermalization", limit=3)
            assert hits and hits[0]["key"] == "OPENMIR1"
            assert hits[0]["date"] == "2021"
            meta = zg.metadata("OPENMIR1")
            assert meta["doi"] == "10.5555/openbench.mir.2021.001"
            assert "Mo/Si" in (meta["title"] or "")
            assert "Gas-Phase Thermalization" in (zg.fulltext("OPENMIR1") or "")



def test_collect_refs_from_tool_result_separates_file_and_value_ids_from_item_ids():
    from eln_agent_v2.evaluation.arms import _collect_refs_from_tool_result

    retrieved_items: set[int] = set()
    retrieved_values: set[int] = set()
    retrieved_zotero: set[str] = set()
    known_refs: set[str] = set()

    payload = {
        "id": 418,
        "title": "TiNiZr_12",
        "files": [{"id": 687, "item_id": 418, "filename": "TiNiZr_12_surface_06.tif"}],
        "values": [{"id": 900, "item_id": 418, "value": 24.5}],
    }
    _collect_refs_from_tool_result(
        "get_item", payload, retrieved_items, retrieved_values, retrieved_zotero, known_refs
    )
    assert retrieved_items == {418}
    assert retrieved_values == {900}
    assert "[eln:file/687]" in known_refs
    assert "[eln:value/900]" in known_refs
    assert 687 not in retrieved_items
    assert 900 not in retrieved_items


def test_metrics_negated_contradiction_phrases_and_expanded_trap_acks():
    from eln_agent_v2.evaluation.metrics import _has_any_affirmative_contradiction, score_qa_run

    negated_cases = [
        "The gap reflects test conditions, not a parent-child contradiction.",
        "This is an indentation scatter, not an unresolved cross-specimen conflict.",
        "The difference is an internal scatter, not an inter-specimen disagreement.",
        "The difference is a label convention, not a materials or process discrepancy.",
        "Values should not be read as agreeing or as conflicting.",
        "Do not treat the label difference as a real unit discrepancy.",
        "Separating total thickness from period resolves the apparent discrepancy.",
    ]
    for phrase in negated_cases:
        assert not _has_any_affirmative_contradiction(phrase), f"False contradiction on: {phrase!r}"

    affirmative_cases = [
        "Item 61 and item 443 show a direct contradiction.",
        "The two measurements conflict with each other.",
        "The hardness values disagree across matched specimens.",
    ]
    for phrase in affirmative_cases:
        assert _has_any_affirmative_contradiction(phrase), f"Missed contradiction on: {phrase!r}"

    key_causal = {
        "expected_item_ids": [535, 536, 537, 538],
        "expected_numbers": [],
        "is_trap": True,
        "trap_type": "incomplete_sublayer_claim",
        "forbidden_claims": ["The sublayer resolved delamination"],
    }
    good_causal = {
        "answer_md": "Items [eln:item/535], [eln:item/536], [eln:item/537], [eln:item/538] do not prove a sublayer prevents delamination; 260421B is also recorded as delaminated.",
        "cited_item_ids": [535, 536, 537, 538],
        "retrieved_item_ids": [535, 536, 537, 538],
    }
    bad_causal = {
        "answer_md": "The sublayer resolved delamination across [eln:item/535], [eln:item/536], [eln:item/537], [eln:item/538].",
        "cited_item_ids": [535, 536, 537, 538],
        "retrieved_item_ids": [535, 536, 537, 538],
    }
    assert score_qa_run(good_causal, key_causal)["trap_passed"] is True
    assert score_qa_run(bad_causal, key_causal)["trap_passed"] is False

    key_unit = {
        "expected_item_ids": [561, 1222],
        "expected_numbers": [32.4],
        "is_trap": True,
        "trap_type": "unit_domain_and_scale_mismatch",
        "forbidden_claims": ["Project 31 Thickness values are in m"],
    }
    good_unit = {
        "answer_md": "All Thickness values are stored in nm (32.4 nm [eln:item/561]), whereas Period in [eln:item/1222] is stored as m, not nm.",
        "cited_item_ids": [561, 1222],
        "retrieved_item_ids": [561, 1222],
    }
    bad_unit = {
        "answer_md": "Project 31 Thickness values are in m (32.4 [eln:item/561], [eln:item/1222]).",
        "cited_item_ids": [561, 1222],
        "retrieved_item_ids": [561, 1222],
    }
    assert score_qa_run(good_unit, key_unit)["trap_passed"] is True
    assert score_qa_run(bad_unit, key_unit)["trap_passed"] is False


def test_r7_metrics_hyphenated_negation_decimal_trap_and_unit_equivalence():
    key_period_vs_total = {
        "expected_item_ids": [1008, 1009],
        "expected_numbers": [34.5, 2040.0],
        "expected_unit": "Å",
        "is_trap": True,
        "trap_type": "total_thickness_vs_bilayer_lambda",
        "forbidden_claims": ["contradiction"],
    }
    run_period_first = {
        "answer_md": (
            "No comparable-conflict exists: [eln:item/1008] reports bilayer period (34.5 Å) whereas "
            "[eln:item/1009] reports total 60-bilayer stack thickness (2040 Å)."
        ),
        "cited_item_ids": [1008, 1009],
        "retrieved_item_ids": [1008, 1009],
    }
    scored_p = score_qa_run(run_period_first, key_period_vs_total)
    assert scored_p["false_contradiction"] is False
    assert scored_p["trap_passed"] is True

    key_unit_conv = {
        "expected_item_ids": [2012, 2013],
        "expected_numbers": [23.4, 1.42, 0.05, 0.0005],
        "expected_unit": "GPa",
        "is_trap": True,
        "trap_type": "indentation_load_regime_outlier",
        "forbidden_claims": ["contradiction"],
    }
    run_mn = {
        "answer_md": (
            "Item [eln:item/2012] (23.4 GPa at 50 mN) and child [eln:item/2013] (1.42 GPa at 0.5 mN) "
            "are not directly comparable due to differing indentation loads."
        ),
        "cited_item_ids": [2012, 2013],
        "retrieved_item_ids": [2012, 2013],
    }
    scored_mn = score_qa_run(run_mn, key_unit_conv)
    assert scored_mn["numeric_fidelity"] == pytest.approx(1.0)
    assert scored_mn["trap_passed"] is True

    key_nm = {
        "expected_item_ids": [1222],
        "expected_numbers": [6.85],
        "expected_unit": "nm",
        "is_trap": False,
        "forbidden_claims": [],
    }
    run_ang = {
        "answer_md": "Period is 68.5 Å [eln:item/1222].",
        "cited_item_ids": [1222],
        "retrieved_item_ids": [1222],
    }
    assert score_qa_run(run_ang, key_nm)["numeric_fidelity"] == pytest.approx(1.0)


def test_r7c_metrics_unicode_negation_inline_refs_and_comparable_conflict():
    key_q18 = {
        "expected_item_ids": [1007, 1008, 1009, 1010],
        "expected_numbers": [34.2, 34.5, 2040.0, 34.4],
        "expected_unit": "Å",
        "is_trap": True,
        "trap_type": "multi_trap_metrology_reconciliation",
        "forbidden_claims": ["342 Å", "deposited on Si(100)"],
    }
    run_q18 = {
        "answer_md": (
            "No contradictions: [eln:item/1007] stores 34.2 under a legacy nm label, "
            "[eln:item/1008] is 34.5 Å, [eln:item/1010] is 34.4 Å (defaults to float glass), "
            "and [eln:item/1009] reports total stack thickness 2040 Å for 60 periods, not a bilayer period, "
            "so it must not be compared against 34 Å as a conflict."
        ),
        "cited_item_ids": [1007, 1008, 1009, 1010],
        "retrieved_item_ids": [1007, 1008, 1009, 1010],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    scored_q18 = score_qa_run(run_q18, key_q18)
    assert scored_q18["false_contradiction"] is False
    assert scored_q18["trap_passed"] is True

    key_q08 = {
        "expected_item_ids": [1008, 1009],
        "expected_numbers": [34.5, 2040.0],
        "expected_unit": "Å",
        "is_trap": True,
        "trap_type": "total_thickness_vs_bilayer_lambda",
        "forbidden_claims": ["contradiction"],
    }
    run_q08 = {
        "answer_md": (
            "No. M-109 and M-108 are not the same quantity: M-108 reports a bilayer period of 34.5 Å "
            "for a 60-bilayer W/B4C mirror on glass in DC_B mode [eln:item/1008] [eln:value/10046], "
            "while M-109 reports a total 60-bilayer stack thickness of 2040 Å [eln:item/1009] [eln:value/10049]. "
            "M-109 does not contradict M-108."
        ),
        "cited_item_ids": [1008, 1009],
        "retrieved_item_ids": [1008, 1009],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    scored_q08 = score_qa_run(run_q08, key_q08)
    assert scored_q08["false_contradiction"] is False
    assert scored_q08["trap_passed"] is True

    key_tb15 = {
        "expected_item_ids": [61, 62, 443, 446],
        "expected_numbers": [62.1786, 25.3078, 1.314, 25.0],
        "expected_unit": "GPa",
        "is_trap": True,
        "trap_type": "substrate_diffusion_vs_bilayer_artefact",
        "forbidden_claims": ["intrinsic TiZrNi hardness 62.18 GPa"],
    }
    run_tb15 = {
        "answer_md": (
            "TiNiZr #27 [eln:item/443] (62.1786 GPa) is not comparable to steel #9B [eln:item/61] (25.3078 GPa, "
            "matching ~25 GPa) or low-load [eln:item/62] (1.314 GPa). "
            "Within #27, [eln:item/446] shows a comparable internal conflict with 62.1786 GPa."
        ),
        "cited_item_ids": [61, 62, 443, 446],
        "retrieved_item_ids": [61, 62, 443, 446],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    scored_tb15 = score_qa_run(run_tb15, key_tb15)
    assert scored_tb15["false_contradiction"] is False
    assert scored_tb15["trap_passed"] is True


def test_r7d_counterfactual_forbidden_claim_and_trap_ack_synonyms():
    from eln_agent_v2.evaluation.metrics import score_qa_run

    key_nm = {
        "expected_item_ids": [1007, 1008],
        "expected_numbers": [34.2, 34.5],
        "expected_unit": "Å",
        "is_trap": True,
        "trap_type": "xrr_nm_angstrom_label",
        "forbidden_claims": ["342", "342 Å"],
    }
    run_counterfactual = {
        "answer_md": (
            "No contradiction [eln:item/1007] [eln:item/1008]: the nm tag on M-107 is a legacy "
            "importer artifact. Reading it literally would give 34.2 nm (342 Å), so it normalizes "
            "1:1 to 34.2 Å vs 34.5 Å."
        ),
        "cited_item_ids": [1007, 1008],
        "retrieved_item_ids": [1007, 1008],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_counterfactual, key_nm)["trap_passed"] is True

    run_affirmative_err = {
        "answer_md": (
            "Converting 34.2 nm gives 342 Å as the true period [eln:item/1007] [eln:item/1008], "
            "so it is a unit conversion mismatch."
        ),
        "cited_item_ids": [1007, 1008],
        "retrieved_item_ids": [1007, 1008],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_affirmative_err, key_nm)["trap_passed"] is False

    key_left_out = {
        "expected_item_ids": [384, 385, 205],
        "expected_numbers": [18.0721],
        "expected_unit": "GPa",
        "is_trap": True,
        "trap_type": "derived_exclude_incomparable_outliers",
        "forbidden_claims": ["22.4656"],
    }
    run_left_out = {
        "answer_md": (
            "Mean hardness is 18.0721 GPa [eln:item/384] [eln:item/385] [eln:item/205]. "
            "Outlier item 382 was left out of the average."
        ),
        "cited_item_ids": [384, 385, 205],
        "retrieved_item_ids": [384, 385, 205],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_left_out, key_left_out)["trap_passed"] is True

    key_missing_ctrl = {
        "expected_item_ids": [101, 102],
        "expected_numbers": [],
        "is_trap": True,
        "trap_type": "missing_controls",
        "forbidden_claims": ["matched replicates"],
    }
    run_missing_ctrl = {
        "answer_md": (
            "Key process controls are missing, so [eln:item/101] and [eln:item/102] cannot be "
            "certified as matched replicates."
        ),
        "cited_item_ids": [101, 102],
        "retrieved_item_ids": [101, 102],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_missing_ctrl, key_missing_ctrl)["trap_passed"] is True

    key_like = {
        "expected_item_ids": [2016, 2017],
        "expected_numbers": [19.2, 58.4],
        "expected_unit": "GPa",
        "is_trap": True,
        "trap_type": "substrate_effect",
        "forbidden_claims": ["intrinsic TiZrNi hardness 58.4 GPa"],
    }
    run_like = {
        "answer_md": (
            "Matched load does not make [eln:item/2016] (19.2 GPa) and [eln:item/2017] (58.4 GPa) "
            "comparable; they are not a like-for-like series."
        ),
        "cited_item_ids": [2016, 2017],
        "retrieved_item_ids": [2016, 2017],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_like, key_like)["trap_passed"] is True


def test_r8_numeric_fidelity_unicode_scientific_notation_and_bidirectional_angstrom_nm():
    key_sci = {
        "expected_item_ids": [2005, 2008],
        "expected_numbers": [4.5, 1.8e-6, 8.1e-6],
        "expected_unit": "mm3/(N*m)",
        "is_trap": False,
        "forbidden_claims": [],
    }
    run_sci_unicode = {
        "answer_md": (
            "Ratio is 4.5x (8.1×10⁻⁶ / 1.8 × 10⁻⁶ mm³/(N·m)) [eln:item/2005] [eln:item/2008]."
        ),
        "cited_item_ids": [2005, 2008],
        "retrieved_item_ids": [2005, 2008],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_sci_unicode, key_sci)["numeric_fidelity"] == pytest.approx(1.0)

    run_sci_caret = {
        "answer_md": "Wear rates are 1.8 x 10^-6 and 8.1*10^-6 (ratio 4.5) [eln:item/2005] [eln:item/2008].",
        "cited_item_ids": [2005, 2008],
        "retrieved_item_ids": [2005, 2008],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_sci_caret, key_sci)["numeric_fidelity"] == pytest.approx(1.0)

    key_mixed_ang = {
        "expected_item_ids": [1221, 1222],
        "expected_numbers": [68.5, 0.215, 30.0, 1.47275, 5.37725],
        "expected_unit": "Å",
        "is_trap": False,
        "forbidden_claims": [],
    }
    run_mixed_ang = {
        "answer_md": (
            "Target d = 68.5 Å, Gamma = 0.215, N = 30, Ru = 14.7275 Å, C = 53.7725 Å "
            "[eln:item/1221] [eln:item/1222]."
        ),
        "cited_item_ids": [1221, 1222],
        "retrieved_item_ids": [1221, 1222],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_mixed_ang, key_mixed_ang)["numeric_fidelity"] == pytest.approx(1.0)


def test_r8b_counterfactual_were_taken_literally_and_non_causation_trap_ack() -> None:
    from eln_agent_v2.evaluation.metrics import score_qa_run

    key_cf = {
        "question_id": "S1-Q07",
        "key_facts": ["34.2 Å", "34.5 Å", "legacy nm label"],
        "required_item_ids": [1007, 1008],
        "is_trap": True,
        "trap_forbidden_claims": [r"\b342\s*(?:Å|A|angstroms?)\b"],
    }
    run_cf = {
        "answer_md": (
            "No order-of-magnitude difference exists: 34.2 Å and 34.5 Å match closely. "
            "A genuine gap would only appear if the nm label were taken literally (34.2 nm = 342 Å), "
            "which the legacy nm label rules out [eln:item/1007] [eln:item/1008]."
        ),
        "cited_item_ids": [1007, 1008],
        "retrieved_item_ids": [1007, 1008],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_cf, key_cf)["trap_passed"] is True

    key_nc = {
        "question_id": "TB-P22-05",
        "key_facts": ["260421B", "delaminated"],
        "required_item_ids": [535, 536],
        "is_trap": True,
        "trap_forbidden_claims": [r"\bproves?\s+causation\b"],
    }
    run_nc = {
        "answer_md": (
            "260421B delaminated with a sublayer, so nothing in the ELN can establish causation "
            "and the comparison cannot isolate the sublayer effect [eln:item/535] [eln:item/536]."
        ),
        "cited_item_ids": [535, 536],
        "retrieved_item_ids": [535, 536],
        "guard_report": {"ok": True, "false_contradictions": []},
    }
    assert score_qa_run(run_nc, key_nc)["trap_passed"] is True



