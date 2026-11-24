from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eln_agent_v2.reasoning.guards import scrub_paths

DEFAULT_BLINDED_ARMS: tuple[str, ...] = (
    "B1_flat_rag",
    "B2_tool_llm",
    "V2_unguarded",
    "V2_guarded",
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


def _redact_arm_names(text: str, system_label: str) -> str:
    return _RAW_ARM_RE.sub(system_label, text)


def _render_blinded_form(
    *,
    reviewer_id: str,
    question: Mapping[str, Any],
    system_label: str,
    answer_text: str,
    student_blind: bool,
) -> str:
    qid = str(question.get("id") or "Q")
    domain = str(question.get("domain") or "unspecified")
    task_family = str(question.get("task_family") or "unspecified")
    q_text = str(question.get("question") or "").strip()

    sanitized_answer = _redact_arm_names(answer_text.strip(), system_label)
    sanitized_question = _redact_arm_names(q_text, system_label)

    lines = [
        f"# Blinded Evaluation Form — {qid} — {system_label}",
        "",
        f"- **Reviewer ID:** {reviewer_id}",
        f"- **Question ID:** {qid}",
        f"- **System Label:** {system_label}",
        f"- **Domain:** {domain}",
        f"- **Task Family:** {task_family}",
        "",
        "## Research Question",
        "",
        sanitized_question,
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
    if student_blind:
        form_md = scrub_paths(form_md)
    return form_md


def build_blinded_packets(
    runs_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    questions: list[dict[str, Any]],
    out_dir: Path,
    reviewer_id: str,
    arms: tuple[str, ...] = DEFAULT_BLINDED_ARMS,
    student_blind: bool = False,
    seed: int = 42,
) -> BlindedPacketManifest:
    if not arms:
        raise ValueError("arms must be non-empty")
    for arm_name in arms:
        if arm_name not in runs_by_arm:
            raise KeyError(f"Missing runs for arm {arm_name!r} in runs_by_arm")

    root = Path(out_dir)
    safe_reviewer = re.sub(r"[^A-Za-z0-9_.-]+", "_", reviewer_id.strip() or "reviewer")
    forms_dir = root / "forms" / safe_reviewer
    manifests_dir = root / "manifests"
    forms_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    labels = [f"System {chr(ord('A') + idx)}" for idx in range(len(arms))]

    assignments: list[dict[str, Any]] = []
    form_paths: list[Path] = []

    for question in questions:
        qid = str(question["id"])
        shuffled = list(arms)
        rng.shuffle(shuffled)
        for label, arm_name in zip(labels, shuffled):
            arm_runs = runs_by_arm[arm_name]
            if qid not in arm_runs:
                raise KeyError(f"Missing run for question {qid!r} under arm {arm_name!r}")
            run_entry = arm_runs[qid]
            answer_text = str(run_entry.get("answer_md") or run_entry.get("direct_answer") or "")
            form_md = _render_blinded_form(
                reviewer_id=reviewer_id,
                question=question,
                system_label=label,
                answer_text=answer_text,
                student_blind=student_blind,
            )
            safe_qid = re.sub(r"[^A-Za-z0-9_.-]+", "_", qid)
            safe_label = label.replace(" ", "_")
            form_path = forms_dir / f"{safe_qid}_{safe_label}.md"
            form_path.write_text(form_md, encoding="utf-8")
            form_paths.append(form_path)
            assignments.append(
                {
                    "question_id": qid,
                    "system_label": label,
                    "arm": arm_name,
                    "form_file": form_path.name,
                }
            )

    manifest_path = manifests_dir / f"{safe_reviewer}_manifest.json"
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
