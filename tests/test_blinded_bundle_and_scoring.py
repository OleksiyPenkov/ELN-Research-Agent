from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import openpyxl
import pytest

from eln_agent_v2.evaluation import (
    DEFAULT_BLINDED_ARMS,
    DEFAULT_TRACK_A_SPOT_ARMS,
    DISCOVERY_ARMS,
    BlindedPacketManifest,
    analyze_dual_reviewer_scores,
    build_discovery_packets,
    build_review_bundle,
    cohen_kappa_quadratic,
    cohen_kappa_unweighted,
    holm_bonferroni,
    mcnemar_exact,
    parse_completed_scores,
    wilcoxon_signed_rank,
)
from eln_agent_v2.evaluation.arms import ARMS
from eln_agent_v2.evaluation.cli import main as cli_main

_CSV_COLUMNS = [
    "form_id",
    "section",
    "item_id",
    "system_label",
    "domain",
    "task_family",
    "form_file",
    "scientific_correctness",
    "provenance_traceability",
    "comparability_discipline",
    "novelty",
    "physical_plausibility",
    "testability",
    "holdout_hit_rate",
    "fatal_error",
    "notes",
]

_FORBIDDEN_ARM_RES = [
    re.compile(rf"(?<![A-Za-z0-9]){re.escape(arm)}(?![A-Za-z0-9])", re.IGNORECASE)
    for arm in ARMS
]
_FORBIDDEN_LEAK_RES = [
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\"),
    re.compile(r"/Us" + r"ers/"),
    re.compile(r"el" + r"n://", re.IGNORECASE),
]


def _assert_clean_text(text: str, *, check_paths: bool, context: str) -> None:
    for pat in _FORBIDDEN_ARM_RES:
        assert not pat.search(text), f"Raw arm leaked in {context}: {text!r}"
    if check_paths:
        for pat in _FORBIDDEN_LEAK_RES:
            assert not pat.search(text), f"Path/URI leaked in {context}: {text!r}"


def _make_synthetic_bundle_inputs() -> tuple[
    dict[str, dict[str, dict[str, object]]],
    list[dict[str, object]],
    dict[str, dict[str, dict[str, object]]],
    list[dict[str, object]],
    dict[str, dict[str, dict[str, object]]],
    list[dict[str, object]],
]:
    win_d = "D:" + "\\MultilayerLab\\secret.txt"
    win_c = "C:" + "\\Users\\Lab\\a.csv"
    win_f = "F:" + "\\Archive\\xrr_run.dat"
    mac_u = "/Us" + "ers/alice/notebook.md"
    eln_uri = "el" + "n://item/61"

    track_b_questions = [
        {
            "id": f"S{(idx // 12) + 1}-Q{(idx % 12) + 1:02d}",
            "domain": f"S{(idx // 12) + 1} {win_d} V2_guarded",
            "task_family": f"comparability_trap {eln_uri} B1_flat_rag",
            "question": (
                f"Question {idx + 1}: evaluate B1_flat_rag vs V2_guarded using {win_c} and {eln_uri}."
            ),
        }
        for idx in range(24)
    ]

    track_b_qa_runs: dict[str, dict[str, dict[str, object]]] = {}
    for arm in DEFAULT_BLINDED_ARMS:
        track_b_qa_runs[arm] = {}
        for idx, q in enumerate(track_b_questions):
            qid = str(q["id"])
            track_b_qa_runs[arm][qid] = {
                "answer_md": (
                    f"Response from {arm} (run_{arm}_seed1) for {qid}: "
                    f"source {win_d}, {win_c}, {win_f}, {mac_u}, and {eln_uri}; "
                    f"measured 68.4 Å [eln:item/{100 + idx}]."
                )
            }

    track_b_targets = [
        {
            "id": f"H{idx + 1}",
            "domain": f"S{(idx // 2) + 1} {win_c}",
            "target_prompt": (
                f"Discovery target H{idx + 1} comparing B2_tool_llm and V2_guarded near {win_d} and {eln_uri}."
            ),
            "is_decoy": idx == 3,
        }
        for idx in range(4)
    ]

    track_b_disc_runs: dict[str, dict[str, dict[str, object]]] = {}
    for arm in DISCOVERY_ARMS:
        track_b_disc_runs[arm] = {}
        for idx, target in enumerate(track_b_targets):
            tid = str(target["id"])
            if arm == "B2_tool_llm":
                track_b_disc_runs[arm][tid] = {
                    "answer_md": f"B2_tool_llm freeform report for {tid} referencing {win_f} and {eln_uri}.",
                    "proposals": [],
                }
            else:
                track_b_disc_runs[arm][tid] = {
                    "proposals": [
                        {
                            "statement": f"{arm} hypothesis for {tid} grounded in {win_d} and {eln_uri}.",
                            "mechanism": f"Diffusion barrier control noted in {mac_u} by {arm}.",
                            "supporting_eln_ids": [f"[eln:item/{200 + idx}]"],
                            "literature_anchors": [{"ref": "[zotero:OPENMIR2]"}],
                            "confounders_and_controls": ["substrate", "sputter_mode"],
                            "predicted_direction_or_range": "Roughness < 3.5 A",
                            "falsification_criterion": f"Refuted if > 5.0 A in {win_c}",
                        }
                    ]
                }

    track_a_questions = [
        {
            "id": f"S1-Q{idx + 1:02d}",
            "domain": f"TrackA_S1 {mac_u}",
            "task_family": "quant_trend",
            "question": f"Track A question {idx + 1} referencing {win_d} and V2_guarded.",
        }
        for idx in range(12)
    ]

    track_a_qa_runs: dict[str, dict[str, dict[str, object]]] = {}
    for arm in DEFAULT_TRACK_A_SPOT_ARMS:
        track_a_qa_runs[arm] = {}
        for idx, q in enumerate(track_a_questions):
            qid = str(q["id"])
            track_a_qa_runs[arm][qid] = {
                "answer_md": f"Track A {arm} answer for {qid} citing {win_d} and {eln_uri} [eln:item/{300 + idx}]."
            }

    return (
        track_b_qa_runs,
        track_b_questions,
        track_b_disc_runs,
        track_b_targets,
        track_a_qa_runs,
        track_a_questions,
    )


def _rating_profile(arm: str, idx: int, reviewer: int, kind: str) -> dict[str, object]:
    if kind == "qa":
        base_map = {
            "V2_guarded": (5, 5, 5, "No"),
            "V2_unguarded": (4, 4, 3, "No" if idx % 3 != 0 else "Yes"),
            "B2_tool_llm": (3, 3, 2, "Yes" if idx % 2 == 0 else "No"),
            "B1_flat_rag": (2, 2, 1, "Yes" if idx % 4 != 3 else "No"),
        }
        sc, pt, cd, fatal = base_map[arm]
        if reviewer == 2 and idx % 5 == 0:
            sc = max(1, min(5, sc - 1))
        if reviewer == 2 and idx % 6 == 0 and arm == "B2_tool_llm":
            cd = min(5, cd + 1)
        return {
            "scientific_correctness": sc,
            "provenance_traceability": pt,
            "comparability_discipline": cd,
            "fatal_error": fatal,
            "notes": f"qa note {idx}",
        }

    disc_map = {
        "V2_guarded": (5, 5, 5, "Confirmed", "No"),
        "V2_unguarded": (4, 4, 3, "Partially Confirmed", "No"),
        "V1_agent_claims": (3, 3, 3, "Not Confirmed", "Yes" if idx < 2 else "No"),
        "B2_tool_llm": (2, 2, 2, "Harmful Confounder" if idx % 2 == 0 else "Not Confirmed", "Yes"),
    }
    nov, phys, test, hit, fatal = disc_map[arm]
    if reviewer == 2 and idx == 1 and arm == "V2_unguarded":
        nov = 3
        hit = "Not Confirmed"
    return {
        "novelty": nov,
        "physical_plausibility": phys,
        "testability": test,
        "holdout_hit_rate": hit,
        "fatal_error": fatal,
        "notes": f"disc note {idx}",
    }


def test_blinded_136_packets_xlsx_scrubbing_and_dual_reviewer_stats(tmp_path: Path):
    (
        track_b_qa_runs,
        track_b_questions,
        track_b_disc_runs,
        track_b_targets,
        track_a_qa_runs,
        track_a_questions,
    ) = _make_synthetic_bundle_inputs()

    bundle_root = tmp_path / "review_bundle"
    penkov = build_review_bundle(
        track_b_qa_runs=track_b_qa_runs,
        track_b_questions=track_b_questions,
        track_b_disc_runs=track_b_disc_runs,
        track_b_targets=track_b_targets,
        track_a_qa_runs=track_a_qa_runs,
        track_a_questions=track_a_questions,
        out_dir=bundle_root,
        reviewer_id="Penkov",
        student_blind=False,
        seed=101,
    )
    fu = build_review_bundle(
        track_b_qa_runs=track_b_qa_runs,
        track_b_questions=track_b_questions,
        track_b_disc_runs=track_b_disc_runs,
        track_b_targets=track_b_targets,
        track_a_qa_runs=track_a_qa_runs,
        track_a_questions=track_a_questions,
        out_dir=bundle_root,
        reviewer_id="Fu",
        student_blind=True,
        seed=202,
    )

    for summary, expected_blind in ((penkov, False), (fu, True)):
        assert summary["student_blind"] is expected_blind
        assert summary["total_forms"] == 136
        assert summary["counts_by_section"] == {
            "track_b_qa": 96,
            "track_b_discovery": 16,
            "track_a_qa": 24,
        }
        forms_dir = Path(summary["forms_dir"])
        csv_path = Path(summary["csv_path"])
        xlsx_path = Path(summary["xlsx_path"])
        manifest_path = Path(summary["manifest_path"])
        assert forms_dir.is_dir()
        assert csv_path.is_file()
        assert xlsx_path.is_file()
        assert manifest_path.is_file()
        assert not manifest_path.is_relative_to(bundle_root / "forms")
        assert list(forms_dir.rglob("*manifest*.json")) == []
        md_files = sorted(forms_dir.rglob("*.md"))
        assert len(md_files) == 136

    fu_forms_dir = Path(fu["forms_dir"])
    for md_path in sorted(fu_forms_dir.rglob("*.md")):
        _assert_clean_text(md_path.read_text(encoding="utf-8"), check_paths=True, context=md_path.name)

    penkov_forms_dir = Path(penkov["forms_dir"])
    for md_path in sorted(penkov_forms_dir.rglob("*.md")):
        _assert_clean_text(md_path.read_text(encoding="utf-8"), check_paths=False, context=md_path.name)
    win_d = "D:" + "\\MultilayerLab\\secret.txt"
    assert any(win_d in p.read_text(encoding="utf-8") for p in penkov_forms_dir.rglob("*.md"))

    with Path(fu["csv_path"]).open("r", encoding="utf-8", newline="") as fh:
        fu_csv_reader = csv.reader(fh)
        fu_csv_rows = list(fu_csv_reader)
    assert fu_csv_rows[0] == _CSV_COLUMNS
    assert len(fu_csv_rows) == 137
    for r_idx, row in enumerate(fu_csv_rows):
        for c_idx, cell in enumerate(row):
            _assert_clean_text(cell, check_paths=True, context=f"Fu CSV row={r_idx} col={c_idx}")

    wb_fu = openpyxl.load_workbook(Path(fu["xlsx_path"]), read_only=True, data_only=True)
    try:
        assert wb_fu.sheetnames == ["QA_Scores", "Discovery_Scores"]
        qa_rows_fu = list(wb_fu["QA_Scores"].iter_rows(values_only=True))
        disc_rows_fu = list(wb_fu["Discovery_Scores"].iter_rows(values_only=True))
        assert len(qa_rows_fu) == 121
        assert len(disc_rows_fu) == 17
        for sheet_name, rows in (("QA_Scores", qa_rows_fu), ("Discovery_Scores", disc_rows_fu)):
            for r_idx, row in enumerate(rows):
                for c_idx, cell in enumerate(row):
                    if cell is not None:
                        _assert_clean_text(str(cell), check_paths=True, context=f"Fu XLSX {sheet_name} r={r_idx} c={c_idx}")
    finally:
        wb_fu.close()

    penkov_manifest = json.loads(Path(penkov["manifest_path"]).read_text(encoding="utf-8"))
    fu_manifest = json.loads(Path(fu["manifest_path"]).read_text(encoding="utf-8"))
    penkov_map = {
        (a["section"], a["item_id"], a["system_label"]): a["arm"]
        for a in penkov_manifest["assignments"]
    }
    fu_map = {
        (a["section"], a["item_id"], a["system_label"]): a["arm"]
        for a in fu_manifest["assignments"]
    }
    assert penkov_map != fu_map

    q_index_by_section = {
        "track_b_qa": {str(q["id"]): idx for idx, q in enumerate(track_b_questions)},
        "track_b_discovery": {str(t["id"]): idx for idx, t in enumerate(track_b_targets)},
        "track_a_qa": {str(q["id"]): idx for idx, q in enumerate(track_a_questions)},
    }

    r1_csv_completed = tmp_path / "penkov_completed.csv"
    with Path(penkov["csv_path"]).open("r", encoding="utf-8", newline="") as src_fh:
        rows = list(csv.DictReader(src_fh))
    for row in rows:
        sec = row["section"]
        item_id = row["item_id"]
        arm = penkov_map[(sec, item_id, row["system_label"])]
        idx = q_index_by_section[sec][item_id]
        kind = "discovery" if sec == "track_b_discovery" else "qa"
        prof = _rating_profile(arm, idx, reviewer=1, kind=kind)
        for k, v in prof.items():
            row[k] = str(v)
    with r1_csv_completed.open("w", encoding="utf-8", newline="") as dst_fh:
        writer = csv.DictWriter(dst_fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    r2_xlsx_completed = tmp_path / "fu_completed.xlsx"
    wb_edit = openpyxl.load_workbook(Path(fu["xlsx_path"]))
    for sheet_name, kind in (("QA_Scores", "qa"), ("Discovery_Scores", "discovery")):
        ws = wb_edit[sheet_name]
        headers = [ws.cell(1, col).value for col in range(1, ws.max_column + 1)]
        col_idx = {h: i + 1 for i, h in enumerate(headers)}
        for r in range(2, ws.max_row + 1):
            sec = str(ws.cell(r, col_idx["section"]).value)
            item_id = str(ws.cell(r, col_idx["item_id"]).value)
            label = str(ws.cell(r, col_idx["system_label"]).value)
            arm = fu_map[(sec, item_id, label)]
            idx = q_index_by_section[sec][item_id]
            prof = _rating_profile(arm, idx, reviewer=2, kind=kind)
            for k, v in prof.items():
                ws.cell(r, col_idx[k], value=v)
    wb_edit.save(r2_xlsx_completed)
    wb_edit.close()

    r1_parsed = parse_completed_scores(r1_csv_completed, Path(penkov["manifest_path"]))
    r2_parsed = parse_completed_scores(r2_xlsx_completed, Path(fu["manifest_path"]))
    assert len(r1_parsed) == 136
    assert len(r2_parsed) == 136

    analysis = analyze_dual_reviewer_scores(r1_parsed, r2_parsed, reference_arm="V2_guarded")

    r1_by_key = {(r["section"], r["item_id"], r["arm"]): r for r in r1_parsed}
    r2_by_key = {(r["section"], r["item_id"], r["arm"]): r for r in r2_parsed}
    all_keys = sorted(r1_by_key)
    qa_keys = [k for k in all_keys if r1_by_key[k]["kind"] == "qa"]
    disc_keys = [k for k in all_keys if r1_by_key[k]["kind"] == "discovery"]

    for crit in ("scientific_correctness", "provenance_traceability", "comparability_discipline"):
        expected_k = cohen_kappa_quadratic(
            [int(r1_by_key[k][crit]) for k in qa_keys],
            [int(r2_by_key[k][crit]) for k in qa_keys],
        )
        assert analysis["inter_rater_agreement"][crit] == pytest.approx(expected_k)

    for crit in ("novelty", "physical_plausibility", "testability"):
        expected_k = cohen_kappa_quadratic(
            [int(r1_by_key[k][crit]) for k in disc_keys],
            [int(r2_by_key[k][crit]) for k in disc_keys],
        )
        assert analysis["inter_rater_agreement"][crit] == pytest.approx(expected_k)

    expected_hit_k = cohen_kappa_unweighted(
        [str(r1_by_key[k]["holdout_hit_rate"]) for k in disc_keys],
        [str(r2_by_key[k]["holdout_hit_rate"]) for k in disc_keys],
    )
    assert analysis["inter_rater_agreement"]["holdout_hit_rate"] == pytest.approx(expected_hit_k)

    expected_fatal_k = cohen_kappa_unweighted(
        [str(r1_by_key[k]["fatal_error"]) for k in all_keys],
        [str(r2_by_key[k]["fatal_error"]) for k in all_keys],
    )
    assert analysis["inter_rater_agreement"]["fatal_error"] == pytest.approx(expected_fatal_k)

    tb_qa = analysis["sections"]["track_b_qa"]
    assert tb_qa["n_items"] == 24
    assert tb_qa["per_arm"]["V2_guarded"]["criteria"]["comparability_discipline"]["mean"] == pytest.approx(5.0)
    assert tb_qa["per_arm"]["B1_flat_rag"]["criteria"]["comparability_discipline"]["mean"] == pytest.approx(1.0)

    baseline_arms = ("B1_flat_rag", "B2_tool_llm", "V2_unguarded")
    raw_sc_pvals = []
    raw_mc_pvals = []
    for arm in baseline_arms:
        ref_sc = [
            0.5
            * (
                float(r1_by_key[("track_b_qa", str(q["id"]), "V2_guarded")]["scientific_correctness"])
                + float(r2_by_key[("track_b_qa", str(q["id"]), "V2_guarded")]["scientific_correctness"])
            )
            for q in track_b_questions
        ]
        other_sc = [
            0.5
            * (
                float(r1_by_key[("track_b_qa", str(q["id"]), arm)]["scientific_correctness"])
                + float(r2_by_key[("track_b_qa", str(q["id"]), arm)]["scientific_correctness"])
            )
            for q in track_b_questions
        ]
        expected_w = wilcoxon_signed_rank(ref_sc, other_sc)
        got_w = tb_qa["comparisons"][arm]["wilcoxon"]["scientific_correctness"]
        assert got_w["statistic"] == pytest.approx(expected_w["statistic"])
        assert got_w["p_value"] == pytest.approx(expected_w["p_value"])
        raw_sc_pvals.append(float(expected_w["p_value"]))

        ref_pass = [
            r1_by_key[("track_b_qa", str(q["id"]), "V2_guarded")]["fatal_error"] == "No"
            and r2_by_key[("track_b_qa", str(q["id"]), "V2_guarded")]["fatal_error"] == "No"
            for q in track_b_questions
        ]
        other_pass = [
            r1_by_key[("track_b_qa", str(q["id"]), arm)]["fatal_error"] == "No"
            and r2_by_key[("track_b_qa", str(q["id"]), arm)]["fatal_error"] == "No"
            for q in track_b_questions
        ]
        expected_mc = mcnemar_exact(ref_pass, other_pass)
        got_mc = tb_qa["comparisons"][arm]["mcnemar_fatal_error_free"]
        assert got_mc["b"] == expected_mc["b"]
        assert got_mc["c"] == expected_mc["c"]
        assert got_mc["p_value"] == pytest.approx(expected_mc["p_value"])
        raw_mc_pvals.append(float(expected_mc["p_value"]))

    expected_sc_adj = holm_bonferroni(raw_sc_pvals)
    expected_mc_adj = holm_bonferroni(raw_mc_pvals)
    for idx, arm in enumerate(baseline_arms):
        assert tb_qa["comparisons"][arm]["wilcoxon"]["scientific_correctness"]["p_adjusted"] == pytest.approx(
            expected_sc_adj[idx]
        )
        assert tb_qa["comparisons"][arm]["mcnemar_fatal_error_free"]["p_adjusted"] == pytest.approx(
            expected_mc_adj[idx]
        )

    tb_disc = analysis["sections"]["track_b_discovery"]
    assert tb_disc["n_items"] == 4
    assert set(tb_disc["comparisons"]) == {"B2_tool_llm", "V1_agent_claims", "V2_unguarded"}
    ta_qa = analysis["sections"]["track_a_qa"]
    assert ta_qa["n_items"] == 12
    assert set(ta_qa["comparisons"]) == {"B2_tool_llm"}

    cli_out_path = tmp_path / "human_analysis.json"
    rc = cli_main(
        [
            "score-human",
            "--r1-sheet",
            str(r1_csv_completed),
            "--r1-manifest",
            str(penkov["manifest_path"]),
            "--r2-sheet",
            str(r2_xlsx_completed),
            "--r2-manifest",
            str(fu["manifest_path"]),
            "--reference-arm",
            "V2_guarded",
            "--out",
            str(cli_out_path),
        ]
    )
    assert rc == 0
    cli_analysis = json.loads(cli_out_path.read_text(encoding="utf-8"))
    assert cli_analysis == analysis

    cli_bundle_dir = tmp_path / "cli_bundle"
    inputs_dir = tmp_path / "cli_inputs"
    inputs_dir.mkdir()
    (inputs_dir / "tb_qa_runs.json").write_text(json.dumps(track_b_qa_runs), encoding="utf-8")
    (inputs_dir / "tb_questions.json").write_text(json.dumps(track_b_questions), encoding="utf-8")
    (inputs_dir / "tb_disc_runs.json").write_text(json.dumps(track_b_disc_runs), encoding="utf-8")
    (inputs_dir / "tb_targets.json").write_text(json.dumps(track_b_targets), encoding="utf-8")
    ta_runs_list = [
        {**entry, "arm": arm, "question_id": qid, "seed": 1}
        for arm, qmap in track_a_qa_runs.items()
        for qid, entry in qmap.items()
    ]
    (inputs_dir / "ta_qa_runs.json").write_text(json.dumps(ta_runs_list), encoding="utf-8")
    (inputs_dir / "ta_questions.json").write_text(json.dumps(track_a_questions), encoding="utf-8")
    rc_bundle = cli_main(
        [
            "build-review-bundle",
            "--track-b-qa-runs",
            str(inputs_dir / "tb_qa_runs.json"),
            "--track-b-questions",
            str(inputs_dir / "tb_questions.json"),
            "--track-b-disc-runs",
            str(inputs_dir / "tb_disc_runs.json"),
            "--track-b-targets",
            str(inputs_dir / "tb_targets.json"),
            "--track-a-qa-runs",
            str(inputs_dir / "ta_qa_runs.json"),
            "--track-a-questions",
            str(inputs_dir / "ta_questions.json"),
            "--out-dir",
            str(cli_bundle_dir),
            "--reviewer-id",
            "Fu",
            "--student-blind",
            "--seed",
            "202",
        ]
    )
    assert rc_bundle == 0
    assert len(list((cli_bundle_dir / "forms" / "Fu").rglob("*.md"))) == 136


def test_build_discovery_packets_rubric_and_validation(tmp_path: Path):
    win_d = "D:" + "\\Secret\\V2_guarded\\arm_dir.csv"
    eln_uri = "el" + "n://item/99"
    targets = [
        {"id": "H1", "domain": "S1", "target_prompt": f"Check V2_guarded vs B2_tool_llm near {win_d} and {eln_uri}."},
    ]
    runs_by_arm = {
        arm: {
            "H1": {
                "proposals": [{"statement": f"{arm} proposal at {win_d} ({eln_uri}).", "supporting_eln_ids": ["[eln:item/101]"]}],
                "answer_md": f"Extra {arm} notes at {win_d}.",
            }
        }
        for arm in DISCOVERY_ARMS
    }
    manifest = build_discovery_packets(
        runs_by_arm=runs_by_arm,
        targets=targets,
        out_dir=tmp_path / "disc_only",
        reviewer_id="Fu",
        student_blind=True,
        seed=77,
    )
    assert isinstance(manifest, BlindedPacketManifest)
    assert len(manifest.form_paths) == 4
    for p in manifest.form_paths:
        txt = p.read_text(encoding="utf-8")
        assert "arm_dir.csv" not in txt
        assert "Novelty" in txt
        assert "Physical Plausibility" in txt
        assert "Testability" in txt
        assert "Holdout Hit Rate" in txt
        assert "Confirmed" in txt
        assert "Partially Confirmed" in txt
        assert "Not Confirmed" in txt
        assert "Harmful Confounder" in txt
        assert "Fatal Error" in txt
        assert "Notes" in txt
        _assert_clean_text(txt, check_paths=True, context=p.name)


def test_parse_completed_scores_rejects_invalid_ratings(tmp_path: Path):
    (
        track_b_qa_runs,
        track_b_questions,
        track_b_disc_runs,
        track_b_targets,
        track_a_qa_runs,
        track_a_questions,
    ) = _make_synthetic_bundle_inputs()
    summary = build_review_bundle(
        track_b_qa_runs=track_b_qa_runs,
        track_b_questions=track_b_questions[:1],
        track_b_disc_runs=track_b_disc_runs,
        track_b_targets=track_b_targets[:1],
        track_a_qa_runs=track_a_qa_runs,
        track_a_questions=track_a_questions[:1],
        out_dir=tmp_path / "val_bundle",
        reviewer_id="Fu",
        student_blind=True,
        seed=11,
    )
    bad_csv = tmp_path / "bad.csv"
    with Path(summary["csv_path"]).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["section"] == "track_b_discovery":
            r["novelty"] = "4"
            r["physical_plausibility"] = "4"
            r["testability"] = "4"
            r["holdout_hit_rate"] = "Confirmed"
        else:
            r["scientific_correctness"] = "6"
            r["provenance_traceability"] = "4"
            r["comparability_discipline"] = "4"
        r["fatal_error"] = "No"
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(ValueError):
        parse_completed_scores(bad_csv, Path(summary["manifest_path"]))

    for r in rows:
        if r["section"] != "track_b_discovery":
            r["scientific_correctness"] = "4"
        else:
            r["holdout_hit_rate"] = "Maybe Confirmed"
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(ValueError):
        parse_completed_scores(bad_csv, Path(summary["manifest_path"]))

    for r in rows:
        if r["section"] == "track_b_discovery":
            r["holdout_hit_rate"] = "Confirmed"
        r["fatal_error"] = "Unsure"
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    with pytest.raises(ValueError):
        parse_completed_scores(bad_csv, Path(summary["manifest_path"]))


def test_blinded_safe_token_scrubbing_alignment_xlsx_width_and_missing_rows(tmp_path: Path):
    from eln_agent_v2.evaluation.blinded_forms import _safe_token

    assert _safe_token(".", "reviewer") == "reviewer"
    assert _safe_token("..", "reviewer") == "reviewer"
    assert _safe_token("._.", "reviewer") == "reviewer"
    assert _safe_token("../escape", "reviewer") == "escape"
    assert _safe_token(".Fu.", "reviewer") == "Fu"

    long_win_path = "D:" + "\\VeryLongConfidentialWorkstationDirectoryName\\SubFolder\\secret_V2_guarded.csv"
    bad_qid = f"Q_{long_win_path}_V2_guarded"
    bad_tid = f"T_{long_win_path}_B2_tool_llm"
    qa_runs = {
        arm: {bad_qid: {"answer_md": f"{arm} answer [eln:item/101]."}}
        for arm in DEFAULT_BLINDED_ARMS
    }
    disc_runs = {
        arm: {bad_tid: {"proposals": [{"statement": f"{arm} prop [eln:item/201]."}]}}
        for arm in DISCOVERY_ARMS
    }
    ta_runs = {
        arm: {bad_qid: {"answer_md": f"{arm} ta answer [eln:item/301]."}}
        for arm in DEFAULT_TRACK_A_SPOT_ARMS
    }

    out_dir = tmp_path / "hardened_bundle"
    summary = build_review_bundle(
        track_b_qa_runs=qa_runs,
        track_b_questions=[
            {"id": bad_qid, "domain": long_win_path, "task_family": "V2_guarded", "question": "Check"}
        ],
        track_b_disc_runs=disc_runs,
        track_b_targets=[
            {"id": bad_tid, "domain": long_win_path, "target_prompt": "Check"}
        ],
        track_a_qa_runs=ta_runs,
        track_a_questions=[
            {"id": bad_qid, "domain": long_win_path, "task_family": "B1_flat_rag", "question": "Check"}
        ],
        out_dir=out_dir,
        reviewer_id="..",
        student_blind=True,
        seed=5,
    )
    forms_dir = Path(summary["forms_dir"])
    assert forms_dir == out_dir / "forms" / "reviewer"
    manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
    for entry in manifest["assignments"]:
        _assert_clean_text(entry["item_id"], check_paths=True, context="manifest item_id")
        _assert_clean_text(entry["form_file"], check_paths=True, context="manifest form_file")
        disk_path = forms_dir / entry["form_file"]
        assert disk_path.is_file(), f"Missing form_file on disk: {disk_path}"
        _assert_clean_text(disk_path.name, check_paths=True, context="disk filename")
        _assert_clean_text(disk_path.read_text(encoding="utf-8"), check_paths=True, context=disk_path.name)

    wb = openpyxl.load_workbook(Path(summary["xlsx_path"]))
    try:
        ws_qa = wb["QA_Scores"]
        domain_width = ws_qa.column_dimensions["E"].width
        assert domain_width == pytest.approx(18.0)
    finally:
        wb.close()

    with Path(summary["csv_path"]).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        if r["section"] == "track_b_discovery":
            r["novelty"] = "4"
            r["physical_plausibility"] = "4"
            r["testability"] = "4"
            r["holdout_hit_rate"] = "Confirmed"
        else:
            r["scientific_correctness"] = "4"
            r["provenance_traceability"] = "4"
            r["comparability_discipline"] = "4"
        r["fatal_error"] = "No"

    partial_csv = tmp_path / "partial.csv"
    with partial_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows[:-1])

    with pytest.raises(ValueError, match="Missing"):
        parse_completed_scores(partial_csv, Path(summary["manifest_path"]))

    partial_parsed = parse_completed_scores(partial_csv, Path(summary["manifest_path"]), allow_incomplete=True)
    assert len(partial_parsed) == len(rows) - 1
