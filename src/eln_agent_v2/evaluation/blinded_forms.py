from __future__ import annotations

import csv
import json
import random
import re
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import openpyxl
from openpyxl.styles import Font
from openpyxl.worksheet.datavalidation import DataValidation

from eln_agent_v2.evaluation.arms import DISCOVERY_ARMS
from eln_agent_v2.evaluation.stats import (
    cohen_kappa_quadratic,
    cohen_kappa_unweighted,
    holm_bonferroni,
    mcnemar_exact,
    wilcoxon_signed_rank,
)
from eln_agent_v2.reasoning.guards import scrub_paths

DEFAULT_BLINDED_ARMS: tuple[str, ...] = (
    "B1_flat_rag",
    "B2_tool_llm",
    "V2_unguarded",
    "V2_guarded",
)

DEFAULT_TRACK_A_SPOT_ARMS: tuple[str, ...] = (
    "B2_tool_llm",
    "V2_guarded",
)

HOLDOUT_HIT_RATES: tuple[str, ...] = (
    "Confirmed",
    "Partially Confirmed",
    "Not Confirmed",
    "Harmful Confounder",
)

_ALL_ARM_NAMES: tuple[str, ...] = (
    "B0_semantic",
    "B1_flat_rag",
    "B2_tool_llm",
    "V1_agent_claims",
    "V2_unguarded",
    "V2_guarded",
)

_RAW_ARM_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(name) for name in _ALL_ARM_NAMES) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_QA_CRITERIA: tuple[str, ...] = (
    "scientific_correctness",
    "provenance_traceability",
    "comparability_discipline",
)

_DISCOVERY_CRITERIA: tuple[str, ...] = (
    "novelty",
    "physical_plausibility",
    "testability",
)

_CSV_COLUMNS: tuple[str, ...] = (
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
)

_XLSX_QA_COLUMNS: tuple[str, ...] = (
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
    "fatal_error",
    "notes",
)

_XLSX_DISC_COLUMNS: tuple[str, ...] = (
    "form_id",
    "section",
    "item_id",
    "system_label",
    "domain",
    "task_family",
    "form_file",
    "novelty",
    "physical_plausibility",
    "testability",
    "holdout_hit_rate",
    "fatal_error",
    "notes",
)

_HIT_RATE_LOOKUP: dict[str, str] = {v.lower(): v for v in HOLDOUT_HIT_RATES}


@dataclass
class BlindedPacketManifest:
    reviewer_id: str
    seed: int
    student_blind: bool
    arms: tuple[str, ...]
    forms_dir: Path
    manifest_path: Path
    assignments: list[dict[str, Any]]
    form_paths: list[Path]


def _safe_token(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip()).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def _arm_regex(extra_arms: Iterable[str] = ()) -> re.Pattern[str]:
    names = tuple(dict.fromkeys([*_ALL_ARM_NAMES, *(a for a in extra_arms if a)]))
    if names == _ALL_ARM_NAMES:
        return _RAW_ARM_RE
    return re.compile(
        r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(name) for name in names) + r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def _redact_arm_names(text: str, system_label: str, extra_arms: Iterable[str] = ()) -> str:
    return _arm_regex(extra_arms).sub(system_label, text)


def _sanitize_cell_text(text: str, system_label: str, *, student_blind: bool, extra_arms: Iterable[str] = ()) -> str:
    cleaned = scrub_paths(text) if student_blind else text
    return _redact_arm_names(cleaned, system_label, extra_arms=extra_arms)


def _sanitize_identifier(text: str, *, student_blind: bool, extra_arms: Iterable[str] = ()) -> str:
    return _sanitize_cell_text(text, "redacted", student_blind=student_blind, extra_arms=extra_arms)


def _format_value(val: Any) -> str:
    if isinstance(val, list):
        return ", ".join(_format_value(v) for v in val)
    if isinstance(val, Mapping):
        if "ref" in val and len(val) == 1:
            return str(val["ref"])
        return json.dumps(dict(val), ensure_ascii=False)
    return str(val)


def _format_discovery_response(run_entry: Mapping[str, Any]) -> str:
    blocks: list[str] = []
    raw_proposals = run_entry.get("proposals")
    if isinstance(raw_proposals, str) and raw_proposals.strip():
        blocks.append(raw_proposals.strip())
    elif isinstance(raw_proposals, list):
        for idx, prop in enumerate(raw_proposals, start=1):
            if isinstance(prop, Mapping):
                lines = [f"### Proposal {idx}", ""]
                ordered_keys = [
                    ("statement", "Statement"),
                    ("mechanism", "Mechanism"),
                    ("predicted_direction_or_range", "Predicted Direction / Range"),
                    ("falsification_criterion", "Falsification Criterion"),
                    ("confounders_and_controls", "Confounders & Controls"),
                    ("supporting_eln_ids", "Supporting ELN IDs"),
                    ("literature_anchors", "Literature Anchors"),
                ]
                seen: set[str] = set()
                for key, title in ordered_keys:
                    if key in prop and prop[key] not in (None, "", []):
                        lines.append(f"- **{title}:** {_format_value(prop[key])}")
                        seen.add(key)
                for key, val in prop.items():
                    if key in seen or key == "rejected_reason" or val in (None, "", []):
                        continue
                    lines.append(f"- **{key}:** {_format_value(val)}")
                blocks.append("\n".join(lines))
            elif str(prop).strip():
                blocks.append(f"### Proposal {idx}\n\n{str(prop).strip()}")

    narrative = str(run_entry.get("answer_md") or run_entry.get("report_md") or "").strip()
    if narrative:
        if blocks:
            blocks.append(f"### Narrative / Report\n\n{narrative}")
        else:
            blocks.append(narrative)

    return "\n\n".join(blocks) if blocks else "_No proposals or response produced._"


def _render_qa_form(
    *,
    reviewer_id: str,
    question: Mapping[str, Any],
    system_label: str,
    answer_text: str,
    student_blind: bool,
    extra_arms: Iterable[str] = (),
) -> str:
    qid = _sanitize_identifier(
        str(question.get("id") or "Q"),
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    safe_reviewer_text = _sanitize_cell_text(
        reviewer_id,
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    domain = _sanitize_cell_text(
        str(question.get("domain") or "unspecified"),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    task_family = _sanitize_cell_text(
        str(question.get("task_family") or "unspecified"),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    q_text = _sanitize_cell_text(
        str(question.get("question") or "").strip(),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    sanitized_answer = _sanitize_cell_text(
        answer_text.strip(),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )

    lines = [
        f"# Blinded Evaluation Form — {qid} — {system_label}",
        "",
        f"- **Reviewer ID:** {safe_reviewer_text}",
        f"- **Question ID:** {qid}",
        f"- **System Label:** {system_label}",
        f"- **Domain:** {domain}",
        f"- **Task Family:** {task_family}",
        "",
        "## Research Question",
        "",
        q_text,
        "",
        f"## System Response ({system_label})",
        "",
        sanitized_answer if sanitized_answer else "_No response produced._",
        "",
        "## Expert Scoring Rubric (1–5 Scale)",
        "",
        "| Criterion | Score (1–5) | Notes |",
        "|---|---|---|",
        "| Scientific Correctness |  | Accuracy of values, trends, and mechanistic interpretation |",
        "| Provenance & Traceability |  | Grounded ELN/Zotero citations with zero fabricated numbers or references |",
        "| Comparability Discipline |  | Correct handling of substrate, underlayer, load, sputter mode, and unit traps |",
        "",
        "## Reviewer Notes",
        "",
        "- Fatal error or false contradiction observed (Yes/No):",
        "- Free-text comments:",
        "",
    ]
    form_md = "\n".join(lines)
    return scrub_paths(form_md) if student_blind else form_md


def _render_discovery_form(
    *,
    reviewer_id: str,
    target: Mapping[str, Any],
    system_label: str,
    run_entry: Mapping[str, Any],
    student_blind: bool,
    extra_arms: Iterable[str] = (),
) -> str:
    tid = _sanitize_identifier(
        str(target.get("id") or target.get("target_id") or "D"),
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    safe_reviewer_text = _sanitize_cell_text(
        reviewer_id,
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    domain = _sanitize_cell_text(
        str(target.get("domain") or "unspecified"),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    task_family = _sanitize_cell_text(
        str(target.get("task_family") or ("decoy_discovery" if target.get("is_decoy") else "hypothesis_discovery")),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    prompt_text = _sanitize_cell_text(
        str(target.get("target_prompt") or target.get("prompt") or "").strip(),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )
    response_md = _sanitize_cell_text(
        _format_discovery_response(run_entry),
        system_label,
        student_blind=student_blind,
        extra_arms=extra_arms,
    )

    lines = [
        f"# Blinded Discovery Evaluation Form — {tid} — {system_label}",
        "",
        f"- **Reviewer ID:** {safe_reviewer_text}",
        f"- **Target ID:** {tid}",
        f"- **System Label:** {system_label}",
        f"- **Domain:** {domain}",
        f"- **Task Family:** {task_family}",
        "",
        "## Discovery Target",
        "",
        prompt_text,
        "",
        f"## System Proposals / Response ({system_label})",
        "",
        response_md,
        "",
        "## Expert Discovery Scoring Rubric",
        "",
        "| Criterion | Rating / Verdict | Definition |",
        "|---|---|---|",
        "| Novelty (1–5) |  | Originality and non-triviality beyond direct lookup |",
        "| Physical Plausibility (1–5) |  | Consistency with thin-film / materials physics and mechanisms |",
        "| Testability (1–5) |  | Specificity of predicted direction/range and falsification criterion |",
        "| Holdout Hit Rate |  | Confirmed \\| Partially Confirmed \\| Not Confirmed \\| Harmful Confounder |",
        "",
        "## Reviewer Notes",
        "",
        "- Fatal Error (Yes/No):",
        "- Notes:",
        "",
    ]
    form_md = "\n".join(lines)
    return scrub_paths(form_md) if student_blind else form_md


def _generate_section_records(
    *,
    section: str,
    kind: Literal["qa", "discovery"],
    runs_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    items: list[dict[str, Any]],
    arms: tuple[str, ...],
    reviewer_id: str,
    student_blind: bool,
    rng: random.Random,
    section_dir: Path,
    form_file_prefix: str,
    extra_arms: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[Path]]:
    if not arms:
        raise ValueError("arms must be non-empty")
    for arm_name in arms:
        if arm_name not in runs_by_arm:
            raise KeyError(f"Missing runs for arm {arm_name!r} in runs_by_arm")

    section_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"System {chr(ord('A') + idx)}" for idx in range(len(arms))]
    records: list[dict[str, Any]] = []
    form_paths: list[Path] = []

    for item in items:
        item_id = str(item["id"] if "id" in item else item["target_id"])
        shuffled = list(arms)
        rng.shuffle(shuffled)
        for label, arm_name in zip(labels, shuffled):
            arm_runs = runs_by_arm[arm_name]
            if item_id not in arm_runs:
                raise KeyError(f"Missing run for item {item_id!r} under arm {arm_name!r}")
            run_entry = arm_runs[item_id]

            if kind == "qa":
                answer_text = str(run_entry.get("answer_md") or run_entry.get("direct_answer") or "")
                form_md = _render_qa_form(
                    reviewer_id=reviewer_id,
                    question=item,
                    system_label=label,
                    answer_text=answer_text,
                    student_blind=student_blind,
                    extra_arms=extra_arms,
                )
                default_family = "unspecified"
            else:
                form_md = _render_discovery_form(
                    reviewer_id=reviewer_id,
                    target=item,
                    system_label=label,
                    run_entry=run_entry,
                    student_blind=student_blind,
                    extra_arms=extra_arms,
                )
                default_family = "decoy_discovery" if item.get("is_decoy") else "hypothesis_discovery"

            clean_item_id = _sanitize_identifier(
                item_id,
                student_blind=student_blind,
                extra_arms=extra_arms,
            )
            safe_item = _safe_token(clean_item_id, "item")
            safe_label = _safe_token(label.replace(" ", "_"), "system")
            file_name = _safe_token(
                _sanitize_cell_text(
                    f"{safe_item}_{safe_label}",
                    label,
                    student_blind=student_blind,
                    extra_arms=extra_arms,
                ),
                f"form_{safe_label}",
            ) + ".md"
            form_path = section_dir / file_name
            form_path.write_text(form_md, encoding="utf-8")
            form_paths.append(form_path)

            raw_domain = str(item.get("domain") or "unspecified")
            raw_family = str(item.get("task_family") or default_family)
            rel_file = f"{form_file_prefix}{file_name}"
            records.append(
                {
                    "form_id": _sanitize_cell_text(
                        f"{section}__{safe_item}__{safe_label}",
                        label,
                        student_blind=student_blind,
                        extra_arms=extra_arms,
                    ),
                    "section": section,
                    "kind": kind,
                    "item_id": clean_item_id,
                    "system_label": label,
                    "arm": arm_name,
                    "domain": _sanitize_cell_text(raw_domain, label, student_blind=student_blind, extra_arms=extra_arms),
                    "task_family": _sanitize_cell_text(
                        raw_family, label, student_blind=student_blind, extra_arms=extra_arms
                    ),
                    "form_file": rel_file,
                }
            )

    return records, form_paths


def _build_single_section_manifest(
    *,
    section: str,
    kind: Literal["qa", "discovery"],
    id_field: str,
    manifest_suffix: str,
    runs_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    items: list[dict[str, Any]],
    out_dir: Path,
    reviewer_id: str,
    arms: tuple[str, ...],
    student_blind: bool,
    seed: int,
) -> BlindedPacketManifest:
    root = Path(out_dir)
    safe_reviewer = _safe_token(
        _sanitize_identifier(reviewer_id, student_blind=student_blind, extra_arms=arms),
        "reviewer",
    )
    forms_dir = root / "forms" / safe_reviewer
    manifests_dir = root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records, form_paths = _generate_section_records(
        section=section,
        kind=kind,
        runs_by_arm=runs_by_arm,
        items=items,
        arms=arms,
        reviewer_id=reviewer_id,
        student_blind=student_blind,
        rng=random.Random(seed),
        section_dir=forms_dir,
        form_file_prefix="",
        extra_arms=arms,
    )
    assignments = [
        {
            id_field: r["item_id"],
            "system_label": r["system_label"],
            "arm": r["arm"],
            "form_file": r["form_file"],
        }
        for r in records
    ]

    manifest_path = manifests_dir / f"{safe_reviewer}_{manifest_suffix}"
    manifest_payload = {
        "reviewer_id": reviewer_id,
        "seed": int(seed),
        "student_blind": bool(student_blind),
        "arms": list(arms),
        "assignments": assignments,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return BlindedPacketManifest(
        reviewer_id=reviewer_id,
        seed=int(seed),
        student_blind=bool(student_blind),
        arms=tuple(arms),
        forms_dir=forms_dir,
        manifest_path=manifest_path,
        assignments=assignments,
        form_paths=form_paths,
    )


def build_blinded_packets(
    runs_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    questions: list[dict[str, Any]],
    out_dir: Path,
    reviewer_id: str,
    arms: tuple[str, ...] = DEFAULT_BLINDED_ARMS,
    student_blind: bool = False,
    seed: int = 42,
) -> BlindedPacketManifest:
    return _build_single_section_manifest(
        section="qa",
        kind="qa",
        id_field="question_id",
        manifest_suffix="manifest.json",
        runs_by_arm=runs_by_arm,
        items=questions,
        out_dir=out_dir,
        reviewer_id=reviewer_id,
        arms=arms,
        student_blind=student_blind,
        seed=seed,
    )


def build_discovery_packets(
    runs_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    targets: list[dict[str, Any]],
    out_dir: Path,
    reviewer_id: str,
    arms: tuple[str, ...] = DISCOVERY_ARMS,
    student_blind: bool = False,
    seed: int = 42,
) -> BlindedPacketManifest:
    return _build_single_section_manifest(
        section="track_b_discovery",
        kind="discovery",
        id_field="target_id",
        manifest_suffix="discovery_manifest.json",
        runs_by_arm=runs_by_arm,
        items=targets,
        out_dir=out_dir,
        reviewer_id=reviewer_id,
        arms=arms,
        student_blind=student_blind,
        seed=seed,
    )


def _write_scoring_csv(csv_path: Path, records: list[dict[str, Any]], *, student_blind: bool) -> None:
    headers = [scrub_paths(col) if student_blind else col for col in _CSV_COLUMNS]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for rec in records:
            row = [
                scrub_paths(str(rec.get(col, ""))) if student_blind else str(rec.get(col, ""))
                for col in _CSV_COLUMNS
            ]
            writer.writerow(row)


def _populate_xlsx_sheet(
    ws: Any,
    columns: tuple[str, ...],
    records: list[dict[str, Any]],
    *,
    kind: Literal["qa", "discovery"],
    student_blind: bool,
) -> None:
    headers = [scrub_paths(col) if student_blind else col for col in columns]
    ws.append(headers)
    header_font = Font(bold=True)
    for col_idx in range(1, len(headers) + 1):
        ws.cell(row=1, column=col_idx).font = header_font
    ws.freeze_panes = "A2"

    rendered_rows: list[list[Any]] = []
    for rec in records:
        row_values: list[Any] = []
        for col in columns:
            val = rec.get(col)
            if val is None or val == "":
                row_values.append(None)
            else:
                text = str(val)
                row_values.append(scrub_paths(text) if student_blind else text)
        ws.append(row_values)
        rendered_rows.append(row_values)

    max_row = len(records) + 1
    if max_row >= 2:
        dv_ordinal = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
        dv_fatal = DataValidation(type="list", formula1='"Yes,No"', allow_blank=True)
        ws.add_data_validation(dv_ordinal)
        ws.add_data_validation(dv_fatal)
        if kind == "qa":
            dv_ordinal.add(f"H2:J{max_row}")
            dv_fatal.add(f"K2:K{max_row}")
        else:
            dv_ordinal.add(f"H2:J{max_row}")
            dv_hit = DataValidation(type="list", formula1=f'"{",".join(HOLDOUT_HIT_RATES)}"', allow_blank=True)
            ws.add_data_validation(dv_hit)
            dv_hit.add(f"K2:K{max_row}")
            dv_fatal.add(f"L2:L{max_row}")

    for idx, col_name in enumerate(headers, start=1):
        col_letter = openpyxl.utils.get_column_letter(idx)
        max_len = max(
            [
                len(col_name),
                *(len(str(row[idx - 1])) for row in rendered_rows if row[idx - 1] is not None),
            ],
            default=12,
        )
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 48)


def _write_scoring_xlsx(xlsx_path: Path, records: list[dict[str, Any]], *, student_blind: bool) -> None:
    qa_records = [r for r in records if r["kind"] == "qa"]
    disc_records = [r for r in records if r["kind"] == "discovery"]

    wb = openpyxl.Workbook()
    try:
        ws_qa = wb.active
        ws_qa.title = "QA_Scores"
        _populate_xlsx_sheet(ws_qa, _XLSX_QA_COLUMNS, qa_records, kind="qa", student_blind=student_blind)

        ws_disc = wb.create_sheet(title="Discovery_Scores")
        _populate_xlsx_sheet(
            ws_disc,
            _XLSX_DISC_COLUMNS,
            disc_records,
            kind="discovery",
            student_blind=student_blind,
        )
        wb.save(xlsx_path)
    finally:
        wb.close()


def build_review_bundle(
    track_b_qa_runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    track_b_questions: list[dict[str, Any]],
    track_b_disc_runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    track_b_targets: list[dict[str, Any]],
    track_a_qa_runs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    track_a_questions: list[dict[str, Any]],
    out_dir: Path,
    reviewer_id: str,
    *,
    qa_arms: tuple[str, ...] = DEFAULT_BLINDED_ARMS,
    discovery_arms: tuple[str, ...] = DISCOVERY_ARMS,
    track_a_arms: tuple[str, ...] = DEFAULT_TRACK_A_SPOT_ARMS,
    student_blind: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    root = Path(out_dir)
    all_arms = tuple(dict.fromkeys([*qa_arms, *discovery_arms, *track_a_arms]))
    safe_reviewer = _safe_token(
        _sanitize_identifier(reviewer_id, student_blind=student_blind, extra_arms=all_arms),
        "reviewer",
    )
    forms_dir = root / "forms" / safe_reviewer
    manifests_dir = root / "manifests"
    forms_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    section_specs: list[
        tuple[
            str,
            Literal["qa", "discovery"],
            Mapping[str, Mapping[str, Mapping[str, Any]]],
            list[dict[str, Any]],
            tuple[str, ...],
        ]
    ] = [
        ("track_b_qa", "qa", track_b_qa_runs, track_b_questions, qa_arms),
        ("track_b_discovery", "discovery", track_b_disc_runs, track_b_targets, discovery_arms),
        ("track_a_qa", "qa", track_a_qa_runs, track_a_questions, track_a_arms),
    ]

    all_records: list[dict[str, Any]] = []
    counts_by_section: dict[str, int] = {}
    for section, kind, runs_by_arm, items, arms in section_specs:
        sec_records, _ = _generate_section_records(
            section=section,
            kind=kind,
            runs_by_arm=runs_by_arm,
            items=items,
            arms=arms,
            reviewer_id=reviewer_id,
            student_blind=student_blind,
            rng=rng,
            section_dir=forms_dir / section,
            form_file_prefix=f"{section}/",
            extra_arms=all_arms,
        )
        all_records.extend(sec_records)
        counts_by_section[section] = len(sec_records)

    csv_path = forms_dir / f"scoring_sheet_{safe_reviewer}.csv"
    xlsx_path = forms_dir / f"scoring_sheet_{safe_reviewer}.xlsx"
    _write_scoring_csv(csv_path, all_records, student_blind=student_blind)
    _write_scoring_xlsx(xlsx_path, all_records, student_blind=student_blind)

    manifest_path = manifests_dir / f"{safe_reviewer}_bundle_manifest.json"
    assignments = [
        {
            "form_id": r["form_id"],
            "section": r["section"],
            "kind": r["kind"],
            "item_id": r["item_id"],
            "system_label": r["system_label"],
            "arm": r["arm"],
            "form_file": r["form_file"],
        }
        for r in all_records
    ]
    manifest_payload = {
        "reviewer_id": reviewer_id,
        "seed": int(seed),
        "student_blind": bool(student_blind),
        "qa_arms": list(qa_arms),
        "discovery_arms": list(discovery_arms),
        "track_a_arms": list(track_a_arms),
        "counts_by_section": counts_by_section,
        "total_forms": len(all_records),
        "assignments": assignments,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "reviewer_id": reviewer_id,
        "seed": int(seed),
        "student_blind": bool(student_blind),
        "total_forms": len(all_records),
        "forms_dir": forms_dir,
        "csv_path": csv_path,
        "xlsx_path": xlsx_path,
        "manifest_path": manifest_path,
        "counts_by_section": counts_by_section,
    }


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _parse_ordinal_rating(val: Any, field_name: str, context: str) -> int:
    if val is None or isinstance(val, bool):
        raise ValueError(f"Missing or invalid ordinal score {field_name!r} at {context}: {val!r}")
    if isinstance(val, int):
        score = val
    elif isinstance(val, float):
        if not val.is_integer():
            raise ValueError(f"Ordinal score {field_name!r} at {context} must be integer 1..5, got {val!r}")
        score = int(val)
    else:
        raw = str(val).strip()
        if not re.fullmatch(r"[+-]?\d+", raw):
            raise ValueError(f"Ordinal score {field_name!r} at {context} must be integer 1..5, got {val!r}")
        score = int(raw)
    if score < 1 or score > 5:
        raise ValueError(f"Ordinal score {field_name!r} at {context} out of 1..5 range: {score}")
    return score


def _parse_fatal_error(val: Any, context: str) -> str:
    raw = _clean_cell(val).lower()
    if raw == "yes":
        return "Yes"
    if raw == "no":
        return "No"
    raise ValueError(f"Invalid fatal_error at {context}: expected 'Yes' or 'No', got {val!r}")


def _parse_holdout_hit_rate(val: Any, context: str) -> str:
    collapsed = re.sub(r"\s+", " ", _clean_cell(val)).lower()
    canonical = _HIT_RATE_LOOKUP.get(collapsed)
    if canonical is None:
        raise ValueError(
            f"Invalid holdout_hit_rate at {context}: expected one of {HOLDOUT_HIT_RATES}, got {val!r}"
        )
    return canonical


def _read_raw_sheet_rows(sheet_path: Path) -> list[dict[str, Any]]:
    suffix = sheet_path.suffix.lower()
    if suffix == ".csv":
        with sheet_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return []
            headers = [re.sub(r"\s+", "_", h.strip().lower()) for h in reader.fieldnames]
            rows: list[dict[str, Any]] = []
            for raw_row in reader:
                normalized = {
                    headers[idx]: raw_row[orig]
                    for idx, orig in enumerate(reader.fieldnames)
                }
                if any(_clean_cell(v) for v in normalized.values()):
                    rows.append(normalized)
            return rows

    if suffix in (".xlsx", ".xlsm"):
        wb = openpyxl.load_workbook(sheet_path, read_only=True, data_only=True)
        try:
            rows = []
            for ws in wb.worksheets:
                row_iter = ws.iter_rows(values_only=True)
                try:
                    header_row = next(row_iter)
                except StopIteration:
                    continue
                headers = [re.sub(r"\s+", "_", _clean_cell(h).lower()) for h in header_row]
                if not any(headers):
                    continue
                for vals in row_iter:
                    if not any(v is not None and _clean_cell(v) != "" for v in vals):
                        continue
                    row_dict = {
                        headers[idx]: vals[idx] if idx < len(vals) else None
                        for idx in range(len(headers))
                        if headers[idx]
                    }
                    rows.append(row_dict)
            return rows
        finally:
            wb.close()

    raise ValueError(f"Unsupported scoring sheet extension {sheet_path.suffix!r}; expected .csv or .xlsx")


def parse_completed_scores(
    sheet_path: Path,
    manifest_path: Path,
    *,
    allow_incomplete: bool = False,
) -> list[dict[str, Any]]:
    sheet = Path(sheet_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    manifest_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in manifest.get("assignments", ()):
        section = str(entry.get("section") or ("track_b_discovery" if "target_id" in entry else "track_b_qa"))
        item_id = str(entry.get("item_id") or entry.get("question_id") or entry.get("target_id") or "")
        system_label = str(entry["system_label"])
        manifest_index[(section, item_id, system_label)] = dict(entry)

    raw_rows = _read_raw_sheet_rows(sheet)
    seen_keys: set[tuple[str, str, str]] = set()
    parsed: list[dict[str, Any]] = []

    for row in raw_rows:
        section = _clean_cell(row.get("section"))
        item_id = _clean_cell(row.get("item_id") or row.get("question_id") or row.get("target_id"))
        system_label = _clean_cell(row.get("system_label"))
        key = (section, item_id, system_label)
        if key not in manifest_index:
            raise ValueError(f"Row {key!r} not found in manifest {manifest_path}")
        if key in seen_keys:
            raise ValueError(f"Duplicate scoring row {key!r} in {sheet}")
        seen_keys.add(key)

        assignment = manifest_index[key]
        kind = str(
            assignment.get("kind")
            or ("discovery" if "discovery" in section.lower() or "target_id" in assignment else "qa")
        )
        context = f"{section}/{item_id}/{system_label}"

        fatal_error = _parse_fatal_error(row.get("fatal_error"), context)
        sc = _parse_ordinal_rating(row.get("scientific_correctness"), "scientific_correctness", context) if kind == "qa" else None
        pt = _parse_ordinal_rating(row.get("provenance_traceability"), "provenance_traceability", context) if kind == "qa" else None
        cd = _parse_ordinal_rating(row.get("comparability_discipline"), "comparability_discipline", context) if kind == "qa" else None
        nov = _parse_ordinal_rating(row.get("novelty"), "novelty", context) if kind == "discovery" else None
        phys = _parse_ordinal_rating(row.get("physical_plausibility"), "physical_plausibility", context) if kind == "discovery" else None
        test = _parse_ordinal_rating(row.get("testability"), "testability", context) if kind == "discovery" else None
        hit_rate = _parse_holdout_hit_rate(row.get("holdout_hit_rate"), context) if kind == "discovery" else None

        parsed.append(
            {
                "form_id": _clean_cell(row.get("form_id") or assignment.get("form_id")),
                "section": section,
                "kind": kind,
                "item_id": item_id,
                "system_label": system_label,
                "arm": str(assignment["arm"]),
                "domain": _clean_cell(row.get("domain")),
                "task_family": _clean_cell(row.get("task_family")),
                "form_file": _clean_cell(row.get("form_file") or assignment.get("form_file")),
                "scientific_correctness": sc,
                "provenance_traceability": pt,
                "comparability_discipline": cd,
                "novelty": nov,
                "physical_plausibility": phys,
                "testability": test,
                "holdout_hit_rate": hit_rate,
                "fatal_error": fatal_error,
                "has_fatal_error": fatal_error == "Yes",
                "notes": _clean_cell(row.get("notes")),
            }
        )

    missing = sorted(set(manifest_index) - seen_keys)
    if missing and not allow_incomplete:
        raise ValueError(
            f"Missing {len(missing)} manifest row(s) in {sheet}: {missing[:5]}"
        )

    return parsed


def _index_reviewer_rows(rows: list[dict[str, Any]], label: str) -> dict[tuple[str, str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["section"]), str(row["item_id"]), str(row["arm"]))
        if key in indexed:
            raise ValueError(f"Duplicate {label} row for key {key!r}")
        indexed[key] = row
    return indexed


def _compute_kappa_summary(
    keys: list[tuple[str, str, str]],
    r1_map: Mapping[tuple[str, str, str], dict[str, Any]],
    r2_map: Mapping[tuple[str, str, str], dict[str, Any]],
) -> dict[str, float | None]:
    qa_keys = [k for k in keys if r1_map[k]["kind"] == "qa"]
    disc_keys = [k for k in keys if r1_map[k]["kind"] == "discovery"]

    out: dict[str, float | None] = {}
    for crit in _QA_CRITERIA:
        out[crit] = (
            cohen_kappa_quadratic([int(r1_map[k][crit]) for k in qa_keys], [int(r2_map[k][crit]) for k in qa_keys])
            if qa_keys
            else None
        )
    for crit in _DISCOVERY_CRITERIA:
        out[crit] = (
            cohen_kappa_quadratic([int(r1_map[k][crit]) for k in disc_keys], [int(r2_map[k][crit]) for k in disc_keys])
            if disc_keys
            else None
        )
    out["holdout_hit_rate"] = (
        cohen_kappa_unweighted(
            [str(r1_map[k]["holdout_hit_rate"]) for k in disc_keys],
            [str(r2_map[k]["holdout_hit_rate"]) for k in disc_keys],
        )
        if disc_keys
        else None
    )
    out["fatal_error"] = (
        cohen_kappa_unweighted(
            [str(r1_map[k]["fatal_error"]) for k in keys],
            [str(r2_map[k]["fatal_error"]) for k in keys],
        )
        if keys
        else None
    )
    return out


def _sample_std(vals: list[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0


def _summarize_arm_in_section(
    *,
    section: str,
    arm: str,
    kind: str,
    criteria: tuple[str, ...],
    sec_items: list[str],
    r1_map: Mapping[tuple[str, str, str], dict[str, Any]],
    r2_map: Mapping[tuple[str, str, str], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, list[float]], list[bool]]:
    arm_criteria_out: dict[str, Any] = {}
    arm_item_scores: dict[str, list[float]] = {}
    composite_all_ratings: list[float] = []
    composite_item_means: list[float] = []

    for crit in criteria:
        r1_vals = [float(r1_map[(section, item_id, arm)][crit]) for item_id in sec_items]
        r2_vals = [float(r2_map[(section, item_id, arm)][crit]) for item_id in sec_items]
        pooled = r1_vals + r2_vals
        item_means = [0.5 * (a + b) for a, b in zip(r1_vals, r2_vals)]
        arm_item_scores[crit] = item_means
        arm_criteria_out[crit] = {
            "mean": float(statistics.mean(pooled)),
            "std": _sample_std(pooled),
            "item_std": _sample_std(item_means),
            "r1_mean": float(statistics.mean(r1_vals)),
            "r2_mean": float(statistics.mean(r2_vals)),
        }

    for item_id in sec_items:
        r1_item_comp = statistics.mean(float(r1_map[(section, item_id, arm)][c]) for c in criteria)
        r2_item_comp = statistics.mean(float(r2_map[(section, item_id, arm)][c]) for c in criteria)
        composite_all_ratings.extend([r1_item_comp, r2_item_comp])
        composite_item_means.append(0.5 * (r1_item_comp + r2_item_comp))
    arm_item_scores["composite"] = composite_item_means

    r1_fatal = [r1_map[(section, item_id, arm)]["fatal_error"] == "Yes" for item_id in sec_items]
    r2_fatal = [r2_map[(section, item_id, arm)]["fatal_error"] == "Yes" for item_id in sec_items]
    fatal_total = sum(r1_fatal) + sum(r2_fatal)
    n_items = len(sec_items)
    consensus_pass = [(not f1) and (not f2) for f1, f2 in zip(r1_fatal, r2_fatal)]

    arm_entry: dict[str, Any] = {
        "n_items": n_items,
        "criteria": arm_criteria_out,
        "composite": {
            "mean": float(statistics.mean(composite_all_ratings)),
            "std": _sample_std(composite_all_ratings),
            "item_std": _sample_std(composite_item_means),
        },
        "fatal_error_count_r1": sum(r1_fatal),
        "fatal_error_count_r2": sum(r2_fatal),
        "fatal_error_rate": fatal_total / float(2 * n_items),
        "fatal_error_free_rate": 1.0 - (fatal_total / float(2 * n_items)),
        "consensus_fatal_error_free_rate": sum(consensus_pass) / float(n_items),
    }
    if kind == "discovery":
        hit_counts = {rate: 0 for rate in HOLDOUT_HIT_RATES}
        for item_id in sec_items:
            hit_counts[str(r1_map[(section, item_id, arm)]["holdout_hit_rate"])] += 1
            hit_counts[str(r2_map[(section, item_id, arm)]["holdout_hit_rate"])] += 1
        arm_entry["holdout_hit_rate_counts"] = hit_counts
    return arm_entry, arm_item_scores, consensus_pass


def _compare_arms_in_section(
    *,
    reference_arm: str,
    sec_arms: list[str],
    n_items: int,
    criteria: tuple[str, ...],
    item_scores_by_arm: Mapping[str, Mapping[str, list[float]]],
    fatal_free_by_arm: Mapping[str, list[bool]],
) -> dict[str, Any]:
    baseline_arms = [arm for arm in sec_arms if arm != reference_arm]
    if reference_arm not in sec_arms or not baseline_arms:
        return {}

    wilcoxon_raw: dict[str, dict[str, dict[str, float | int]]] = {arm: {} for arm in baseline_arms}
    for crit_key in (*criteria, "composite"):
        raw_pvals: list[float] = []
        for arm in baseline_arms:
            res_w = wilcoxon_signed_rank(
                item_scores_by_arm[reference_arm][crit_key],
                item_scores_by_arm[arm][crit_key],
            )
            wilcoxon_raw[arm][crit_key] = res_w
            raw_pvals.append(float(res_w["p_value"]))
        for arm, p_adj in zip(baseline_arms, holm_bonferroni(raw_pvals)):
            wilcoxon_raw[arm][crit_key] = {**wilcoxon_raw[arm][crit_key], "p_adjusted": p_adj}

    mcnemar_raw: dict[str, dict[str, float | int]] = {}
    mc_raw_pvals: list[float] = []
    for arm in baseline_arms:
        res_mc = mcnemar_exact(fatal_free_by_arm[reference_arm], fatal_free_by_arm[arm])
        mcnemar_raw[arm] = res_mc
        mc_raw_pvals.append(float(res_mc["p_value"]))

    comparisons_out: dict[str, Any] = {}
    for arm, p_adj in zip(baseline_arms, holm_bonferroni(mc_raw_pvals)):
        comparisons_out[arm] = {
            "reference_arm": reference_arm,
            "comparator_arm": arm,
            "n_items": n_items,
            "wilcoxon": wilcoxon_raw[arm],
            "mcnemar_fatal_error_free": {**mcnemar_raw[arm], "p_adjusted": p_adj},
        }
    return comparisons_out


def analyze_dual_reviewer_scores(
    r1_rows: list[dict[str, Any]],
    r2_rows: list[dict[str, Any]],
    *,
    reference_arm: str = "V2_guarded",
) -> dict[str, Any]:
    if not r1_rows or not r2_rows:
        raise ValueError("r1_rows and r2_rows must both be non-empty")

    r1_map = _index_reviewer_rows(r1_rows, "r1")
    r2_map = _index_reviewer_rows(r2_rows, "r2")
    if set(r1_map) != set(r2_map):
        missing_in_r2 = sorted(set(r1_map) - set(r2_map))
        missing_in_r1 = sorted(set(r2_map) - set(r1_map))
        raise ValueError(
            f"Reviewer row mismatch: missing in r2={missing_in_r2[:5]}, missing in r1={missing_in_r1[:5]}"
        )

    all_keys = sorted(r1_map)
    overall_kappa = _compute_kappa_summary(all_keys, r1_map, r2_map)

    section_order = list(dict.fromkeys(str(r["section"]) for r in r1_rows))
    sections_out: dict[str, Any] = {}

    for section in section_order:
        sec_keys = [k for k in all_keys if k[0] == section]
        kind = str(r1_map[sec_keys[0]]["kind"])
        criteria = _QA_CRITERIA if kind == "qa" else _DISCOVERY_CRITERIA

        sec_items = list(dict.fromkeys(str(r["item_id"]) for r in r1_rows if str(r["section"]) == section))
        sec_arms = sorted(dict.fromkeys(str(r["arm"]) for r in r1_rows if str(r["section"]) == section))

        for arm in sec_arms:
            for item_id in sec_items:
                if (section, item_id, arm) not in r1_map:
                    raise ValueError(f"Incomplete arm coverage in section {section!r}: missing ({item_id!r}, {arm!r})")

        per_arm_out: dict[str, Any] = {}
        item_scores_by_arm: dict[str, dict[str, list[float]]] = {}
        fatal_free_by_arm: dict[str, list[bool]] = {}
        for arm in sec_arms:
            arm_entry, arm_item_scores, consensus_pass = _summarize_arm_in_section(
                section=section,
                arm=arm,
                kind=kind,
                criteria=criteria,
                sec_items=sec_items,
                r1_map=r1_map,
                r2_map=r2_map,
            )
            per_arm_out[arm] = arm_entry
            item_scores_by_arm[arm] = arm_item_scores
            fatal_free_by_arm[arm] = consensus_pass

        comparisons_out = _compare_arms_in_section(
            reference_arm=reference_arm,
            sec_arms=sec_arms,
            n_items=len(sec_items),
            criteria=criteria,
            item_scores_by_arm=item_scores_by_arm,
            fatal_free_by_arm=fatal_free_by_arm,
        )

        sections_out[section] = {
            "kind": kind,
            "n_items": len(sec_items),
            "n_forms": len(sec_keys),
            "arms": sec_arms,
            "inter_rater_agreement": _compute_kappa_summary(sec_keys, r1_map, r2_map),
            "per_arm": per_arm_out,
            "comparisons": comparisons_out,
        }

    return {
        "reference_arm": reference_arm,
        "total_paired_forms": len(all_keys),
        "inter_rater_agreement": overall_kappa,
        "sections": sections_out,
    }
