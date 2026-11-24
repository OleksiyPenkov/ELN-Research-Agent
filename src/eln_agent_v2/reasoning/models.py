from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class EvidenceRecord:
    ref: str
    item_id: int
    quantity_key: str
    value: float
    unit: str
    tolerance: float | None
    material: str
    substrate: str | None
    underlayer: str | None
    sputter_mode: str | None
    thickness_definition: str | None
    conditions: dict[str, tuple[float | str, str | None]]
    source_kind: str
    description: str = ""


@dataclass(frozen=True)
class PairVerdict:
    a_ref: str
    b_ref: str
    status: Literal["comparable_consistent", "comparable_conflict", "not_comparable"]
    mismatch_factors: tuple[str, ...]
    numeric_gap: float | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class DerivedMetric:
    op: str
    quantity_key: str
    input_refs: tuple[str, ...]
    value: float
    unit: str
    skipped_incompatible_refs: tuple[str, ...]
    group_key: str | None = None


@dataclass(frozen=True)
class GuardReport:
    ok: bool
    ungrounded_numbers: list[str]
    hallucinated_citations: list[str]
    false_contradictions: list[str]
    leaked_paths: list[str]


@dataclass(frozen=True)
class HypothesisProposal:
    statement: str
    mechanism: str
    supporting_eln_ids: list[str]
    literature_anchors: list[dict[str, Any]]
    confounders_and_controls: list[str]
    predicted_direction_or_range: str
    falsification_criterion: str
    rejected_reason: str | None = None
