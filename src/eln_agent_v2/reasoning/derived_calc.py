from __future__ import annotations

import math
import statistics
from typing import Literal

from eln_agent_v2.ontology.loader import Ontology
from eln_agent_v2.reasoning.comparability import (
    _assess_pair,
    extract_condition_numeric,
    extract_group_key,
    normalize_key,
)
from eln_agent_v2.reasoning.models import DerivedMetric, EvidenceRecord

DerivedOp = Literal[
    "mean",
    "std",
    "min",
    "max",
    "delta",
    "ratio",
    "pearson_r",
    "linear_slope",
    "group_by",
]

ALLOWED_OPS: frozenset[str] = frozenset(
    {
        "mean",
        "std",
        "min",
        "max",
        "delta",
        "ratio",
        "pearson_r",
        "linear_slope",
        "group_by",
    }
)


def _normalize_record_value(record: EvidenceRecord, ontology: Ontology) -> tuple[str, float, str]:
    resolved = ontology.resolve_quantity(record.quantity_key)
    if resolved is not None:
        val, unit = ontology.normalize_value(resolved, record.value, record.unit)
        return resolved, val, unit
    if isinstance(record.value, bool) or not isinstance(record.value, (int, float)):
        raise ValueError(f"Non-numeric value for {record.ref!r}: {record.value!r}")
    num = float(record.value)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite value for {record.ref!r}: {record.value!r}")
    return record.quantity_key.strip(), num, record.unit.strip()


def _cluster_comparable(
    indexed_records: list[tuple[int, EvidenceRecord]],
    ontology: Ontology,
    *,
    ignore_factors: frozenset[str] = frozenset(),
    x_values: dict[int, tuple[float, str]] | None = None,
) -> list[list[tuple[int, EvidenceRecord]]]:
    clusters: list[list[tuple[int, EvidenceRecord]]] = []
    for idx, rec in indexed_records:
        placed = False
        for cluster in clusters:
            if x_values is not None and any(x_values[idx][1] != x_values[member_idx][1] for member_idx, _ in cluster):
                continue
            if all(
                _assess_pair(rec, member, ontology, ignore_factors=ignore_factors).status != "not_comparable"
                for _, member in cluster
            ):
                cluster.append((idx, rec))
                placed = True
                break
        if not placed:
            clusters.append([(idx, rec)])
    return clusters


def _select_primary_cluster(
    clusters: list[list[tuple[int, EvidenceRecord]]],
) -> list[tuple[int, EvidenceRecord]]:
    return min(clusters, key=lambda c: (-len(c), c[0][0]))


def _cluster_label(cluster: list[tuple[int, EvidenceRecord]], ontology: Ontology) -> str:
    rep = cluster[0][1]
    canonical_q = ontology.resolve_quantity(rep.quantity_key) or normalize_key(rep.quantity_key)
    sub = extract_group_key(rep, "substrate", ontology)
    ul = extract_group_key(rep, "underlayer", ontology)
    sm = extract_group_key(rep, "sputter_mode", ontology)
    td = extract_group_key(rep, "thickness_definition", ontology)
    parts = [
        canonical_q,
        rep.material.strip() or "unspecified_material",
        f"substrate={sub or 'unspecified'}",
        f"underlayer={ul or 'none'}",
    ]
    if sm:
        parts.append(f"mode={sm}")
    if td:
        parts.append(f"tdef={td}")
    cond_parts: list[str] = []
    for raw_key in sorted(rep.conditions):
        ck = ontology.resolve_quantity(raw_key) or normalize_key(raw_key)
        if ck in {"substrate", "underlayer", "sputter_mode", "thickness_definition"}:
            continue
        resolved = ontology.resolve_quantity(ck)
        if resolved is not None and ontology.quantities[resolved].role == "metadata":
            continue
        formatted = extract_group_key(rep, ck, ontology)
        if formatted is not None:
            cond_parts.append(f"{ck}={formatted}")
    parts.extend(sorted(set(cond_parts)))
    return "|".join(parts)


def _evaluate_cluster(
    math_op: str,
    reported_op: str,
    cluster: list[tuple[int, EvidenceRecord]],
    skipped_items: list[tuple[int, EvidenceRecord]],
    ontology: Ontology,
    *,
    x_values: dict[int, tuple[float, str]] | None = None,
    group_key: str | None = None,
) -> DerivedMetric:
    ordered = cluster
    if x_values is not None and math_op in {"delta", "ratio"}:
        ordered = sorted(cluster, key=lambda item: (x_values[item[0]][0], item[0]))

    normalized = [_normalize_record_value(rec, ontology) for _, rec in ordered]
    q_key = normalized[0][0]
    y_unit = normalized[0][2]
    ys = [val for _, val, _ in normalized]
    input_refs = tuple(rec.ref for _, rec in ordered)
    skipped_refs = tuple(rec.ref for _, rec in sorted(skipped_items, key=lambda item: item[0]))

    if math_op == "mean":
        result = sum(ys) / len(ys)
        out_unit = y_unit
    elif math_op == "std":
        if len(ys) < 2:
            raise ValueError("Operation 'std' requires at least 2 comparable records")
        result = statistics.stdev(ys)
        out_unit = y_unit
    elif math_op == "min":
        result = min(ys)
        out_unit = y_unit
    elif math_op == "max":
        result = max(ys)
        out_unit = y_unit
    elif math_op == "delta":
        if len(ys) < 2:
            raise ValueError("Operation 'delta' requires at least 2 comparable records")
        result = ys[-1] - ys[0]
        out_unit = y_unit
    elif math_op == "ratio":
        if len(ys) < 2:
            raise ValueError("Operation 'ratio' requires at least 2 comparable records")
        if ys[0] == 0.0:
            raise ValueError("Operation 'ratio' cannot divide by zero")
        result = ys[-1] / ys[0]
        out_unit = ""
    elif math_op in {"pearson_r", "linear_slope"}:
        if x_values is None:
            raise ValueError(f"Operation {math_op!r} requires 'x_condition'")
        if len(ys) < 2:
            raise ValueError(f"Operation {math_op!r} requires at least 2 comparable records with numeric x_condition")
        xs = [x_values[idx][0] for idx, _ in ordered]
        x_unit = x_values[ordered[0][0]][1]
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        dx = [x - mean_x for x in xs]
        dy = [y - mean_y for y in ys]
        ss_x = sum(d * d for d in dx)
        if ss_x == 0.0:
            raise ValueError(f"Operation {math_op!r} requires non-zero variance in x_condition")
        cov_xy = sum(a * b for a, b in zip(dx, dy))
        if math_op == "linear_slope":
            result = cov_xy / ss_x
            if y_unit and x_unit:
                out_unit = f"{y_unit}/{x_unit}"
            elif y_unit:
                out_unit = y_unit
            elif x_unit:
                out_unit = f"1/{x_unit}"
            else:
                out_unit = ""
        else:
            ss_y = sum(d * d for d in dy)
            if ss_y == 0.0:
                raise ValueError("Operation 'pearson_r' requires non-zero variance in both x and y")
            result = max(-1.0, min(1.0, cov_xy / math.sqrt(ss_x * ss_y)))
            out_unit = ""
    else:
        raise ValueError(f"Unsupported DerivedCalc operation: {math_op!r}")

    return DerivedMetric(
        op=reported_op,
        quantity_key=q_key,
        input_refs=input_refs,
        value=result,
        unit=out_unit,
        skipped_incompatible_refs=skipped_refs,
        group_key=group_key,
    )


def _filter_eligible(
    indexed_records: list[tuple[int, EvidenceRecord]],
    ontology: Ontology,
    *,
    canonical_x: str | None,
) -> tuple[list[tuple[int, EvidenceRecord]], list[tuple[int, EvidenceRecord]], dict[int, tuple[float, str]] | None]:
    eligible: list[tuple[int, EvidenceRecord]] = []
    ineligible: list[tuple[int, EvidenceRecord]] = []
    x_values: dict[int, tuple[float, str]] | None = {} if canonical_x is not None else None

    for idx, rec in indexed_records:
        try:
            _normalize_record_value(rec, ontology)
        except ValueError:
            ineligible.append((idx, rec))
            continue

        if canonical_x is not None and x_values is not None:
            extracted = extract_condition_numeric(rec, canonical_x, ontology)
            if extracted is None:
                ineligible.append((idx, rec))
                continue
            x_values[idx] = extracted

        eligible.append((idx, rec))

    return eligible, ineligible, x_values


class DerivedCalc:
    @staticmethod
    def compute(
        op: DerivedOp,
        records: list[EvidenceRecord],
        ontology: Ontology,
        x_condition: str | None = None,
        group_by: str | None = None,
    ) -> list[DerivedMetric]:
        if op not in ALLOWED_OPS:
            raise ValueError(f"Unsupported DerivedCalc operation: {op!r}")

        if op in {"pearson_r", "linear_slope"}:
            if not isinstance(x_condition, str) or not x_condition.strip():
                raise ValueError(f"Operation {op!r} requires a non-empty 'x_condition'")

        if not records:
            return []

        use_x = (
            op in {"pearson_r", "linear_slope"}
            or (op in {"delta", "ratio"} and isinstance(x_condition, str) and bool(x_condition.strip()))
        )
        canonical_x: str | None = None
        ignore_factors: frozenset[str] = frozenset()
        if use_x and x_condition is not None:
            canonical_x = ontology.resolve_quantity(x_condition) or normalize_key(x_condition)
            ignore_factors = frozenset({canonical_x})

        indexed = list(enumerate(records))
        math_op = "mean" if op == "group_by" else op

        if op == "group_by" and group_by is None:
            eligible, ineligible, _ = _filter_eligible(indexed, ontology, canonical_x=None)
            if not eligible:
                raise ValueError("No valid records available for 'group_by'")
            clusters = _cluster_comparable(eligible, ontology)
            return [
                _evaluate_cluster(
                    "mean",
                    "group_by",
                    cluster,
                    ineligible,
                    ontology,
                    group_key=_cluster_label(cluster, ontology),
                )
                for cluster in clusters
            ]

        if group_by is not None:
            grouped: dict[str, list[tuple[int, EvidenceRecord]]] = {}
            missing_group: list[tuple[int, EvidenceRecord]] = []
            for idx, rec in indexed:
                g_key = extract_group_key(rec, group_by, ontology)
                if g_key is None:
                    missing_group.append((idx, rec))
                else:
                    grouped.setdefault(g_key, []).append((idx, rec))

            results: list[DerivedMetric] = []
            last_error: ValueError | None = None
            for g_key, g_items in grouped.items():
                eligible, ineligible, x_values = _filter_eligible(g_items, ontology, canonical_x=canonical_x)
                if not eligible:
                    last_error = ValueError(f"No eligible comparable records in group {g_key!r}")
                    continue
                clusters = _cluster_comparable(
                    eligible,
                    ontology,
                    ignore_factors=ignore_factors,
                    x_values=x_values,
                )
                primary = _select_primary_cluster(clusters)
                primary_indices = {idx for idx, _ in primary}
                skipped = [item for item in g_items if item[0] not in primary_indices] + missing_group
                try:
                    metric = _evaluate_cluster(
                        math_op,
                        op,
                        primary,
                        skipped,
                        ontology,
                        x_values=x_values,
                        group_key=g_key,
                    )
                except ValueError as exc:
                    last_error = exc
                    continue
                results.append(metric)

            if not results and last_error is not None:
                raise last_error
            return results

        eligible, ineligible, x_values = _filter_eligible(indexed, ontology, canonical_x=canonical_x)
        if not eligible:
            raise ValueError(f"Operation {op!r} has no eligible numeric records")

        clusters = _cluster_comparable(
            eligible,
            ontology,
            ignore_factors=ignore_factors,
            x_values=x_values,
        )
        primary = _select_primary_cluster(clusters)
        primary_indices = {idx for idx, _ in primary}
        skipped = [item for item in indexed if item[0] not in primary_indices]
        return [
            _evaluate_cluster(
                math_op,
                op,
                primary,
                skipped,
                ontology,
                x_values=x_values,
                group_key=None,
            )
        ]
