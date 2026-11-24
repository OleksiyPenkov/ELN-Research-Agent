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
