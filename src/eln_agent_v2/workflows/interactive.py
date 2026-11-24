from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from eln_agent_v2.gateway.eln_gateway import ElnGateway, HarvestedProject
from eln_agent_v2.gateway.zotero_gateway import ZoteroGateway
from eln_agent_v2.llm import LLMProtocol, UsageRow
from eln_agent_v2.mcp_client import MCPError
from eln_agent_v2.ontology import ExtractedAttribute, Ontology, parse_item_context_with_usage
from eln_agent_v2.reasoning import (
    DerivedCalc,
    DerivedMetric,
    EvidenceRecord,
    GuardReport,
    PairVerdict,
    assess_pair,
    scrub_paths,
    verify_synthesis,
)
from eln_agent_v2.reasoning.comparability import normalize_key

PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "interactive-research-v1.0.md"

_SYNTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "direct_answer": {"type": "string"},
        "evidence_table_md": {"type": "string"},
        "scope_limitations_md": {"type": "string"},
    },
    "required": ["direct_answer", "evidence_table_md", "scope_limitations_md"],
}

_THICKNESS_KEYS = frozenset({"layer_thickness", "multilayer_period", "coating_thickness"})
_X_TREND_CANDIDATES = ("anneal_temperature", "indentation_load", "coating_thickness")


@dataclass
class InteractiveV2Result:
    question: str
    direct_answer: str
    evidence_table_md: str
    scope_limitations_md: str
    full_markdown: str
    evidence: list[EvidenceRecord]
    pairs: list[PairVerdict]
    derived: list[DerivedMetric]
    guard_report: GuardReport
    retry_count: int
    usage: list[UsageRow]


def _load_prompt_template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def _coerce_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str) and val.strip():
        try:
            f = float(val.strip())
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _extract_item_context(
    item: dict[str, Any],
    ontology: Ontology,
    *,
    llm: LLMProtocol | None = None,
    selective: bool = True,
    item_values: list[dict[str, Any]] | None = None,
    seed: int | None = None,
) -> tuple[
    dict[str, str | None],
    dict[str, tuple[float | str, str | None]],
    float | None,
    list[ExtractedAttribute],
    UsageRow | None,
]:
    if llm is not None:
        try:
            attrs, _, usage = parse_item_context_with_usage(
                item,
                llm=llm,
                ontology=ontology,
                selective=selective,
                item_values=item_values,
                seed=seed,
            )
        except (ValueError, RuntimeError, TimeoutError, OSError, httpx.HTTPError):
            attrs, _, usage = parse_item_context_with_usage(
                item,
                llm=None,
                ontology=ontology,
                selective=False,
            )
    else:
        attrs, _, usage = parse_item_context_with_usage(
            item,
            llm=None,
            ontology=ontology,
            selective=False,
        )

    top: dict[str, str | None] = {
        "substrate": None,
        "underlayer": None,
        "sputter_mode": None,
        "thickness_definition": None,
    }
    conds: dict[str, tuple[float | str, str | None]] = {}
    std_dev: float | None = None
    for attr in attrs:
        resolved = ontology.resolve_quantity(attr.field)
        if resolved is None:
            continue
        spec = ontology.quantities[resolved]
        if spec.role not in {"condition", "metadata"}:
            continue
        if resolved in top:
            if top[resolved] is None:
                top[resolved] = str(attr.value)
        elif resolved == "std_dev":
            if std_dev is None:
                num = _coerce_float(attr.value)
                if num is not None:
                    std_dev = num
        else:
            conds.setdefault(resolved, (attr.value, attr.unit))
    return top, conds, std_dev, attrs, usage


def _harvest_evidence_and_context(
    projects: list[HarvestedProject],
    gateway: ElnGateway,
    ontology: Ontology,
    *,
    llm: LLMProtocol | None = None,
    seed: int | None = None,
) -> tuple[list[EvidenceRecord], set[str], dict[int, list[ExtractedAttribute]], list[UsageRow]]:
    evidence: list[EvidenceRecord] = []
    known_refs: set[str] = set()
    attrs_by_item: dict[int, list[ExtractedAttribute]] = {}
    stage2_usage: list[UsageRow] = []

    for proj in projects:
        items_by_id: dict[int, dict[str, Any]] = {}
        for item in proj.items:
            raw_id = item.get("id") if "id" in item else item.get("item_id")
            if raw_id is None:
                continue
            iid = int(raw_id)
            items_by_id[iid] = item
            known_refs.add(f"[eln:item/{iid}]")

        for s in proj.series:
            sid = s.get("id") if "id" in s else s.get("series_id")
            if sid is not None:
                known_refs.add(f"[eln:series/{int(sid)}]")

        for h in proj.hypotheses:
            hid = h.get("id") if "id" in h else h.get("hypothesis_id")
            if hid is not None:
                known_refs.add(f"[eln:hypothesis/{int(hid)}]")

        context_by_item: dict[int, tuple[dict[str, str | None], dict[str, tuple[float | str, str | None]], float | None]] = {}
        measurement_rows_by_item: dict[int, list[tuple[dict[str, Any], str, float, str, str]]] = {}

        for iid, item in items_by_id.items():
            item_values = proj.values_by_item.get(iid, [])
            top, conds, item_std, item_attrs, s2_usage = _extract_item_context(
                item,
                ontology,
                llm=llm,
                selective=True,
                item_values=item_values,
                seed=seed,
            )
            attrs_by_item[iid] = item_attrs
            if s2_usage is not None:
                stage2_usage.append(s2_usage)
            measurement_rows: list[tuple[dict[str, Any], str, float, str, str]] = []
            for v in item_values:
                val_id = v.get("id") if "id" in v else v.get("value_id")
                if val_id is not None:
                    known_refs.add(f"[eln:value/{int(val_id)}]")

                raw_q = str(v.get("value_type") or v.get("type_name") or v.get("key") or v.get("name") or "").strip()
                if not raw_q:
                    continue
                q_canon = ontology.resolve_quantity(raw_q)
                raw_unit = str(v.get("units") or v.get("unit") or "").strip()
                rec_type = str(v.get("rec_type") or "Unknown").strip()
                raw_val = v.get("value")
                num_val = _coerce_float(raw_val)

                if q_canon is not None:
                    spec = ontology.quantities[q_canon]
                    if spec.role in {"condition", "metadata"}:
                        if q_canon in top and raw_val is not None:
                            top[q_canon] = str(raw_val).strip() or top[q_canon]
                        elif q_canon == "std_dev" and num_val is not None:
                            item_std = num_val
                        elif num_val is not None:
                            conds[q_canon] = (num_val, raw_unit or spec.canonical_unit or None)
                        elif isinstance(raw_val, str) and raw_val.strip():
                            conds[q_canon] = (raw_val.strip(), raw_unit or None)
                        continue
                    if num_val is not None:
                        unit = raw_unit or spec.canonical_unit
                        measurement_rows.append((v, q_canon, num_val, unit, rec_type))
                else:
                    if num_val is not None and rec_type.upper() != "PROCESS":
                        measurement_rows.append((v, normalize_key(raw_q), num_val, raw_unit, rec_type))

            context_by_item[iid] = (top, conds, item_std)
            measurement_rows_by_item[iid] = measurement_rows

        for iid, item in items_by_id.items():
            parent_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            parent_id = int(parent_raw) if parent_raw is not None else None
            parent_item = items_by_id.get(parent_id) if parent_id is not None else None

            top, conds, item_std = context_by_item[iid]
            merged_top = dict(top)
            merged_conds = dict(conds)
            if parent_id is not None and parent_id in context_by_item:
                p_top, p_conds, _ = context_by_item[parent_id]
                for k, v in p_top.items():
                    if merged_top[k] is None and v is not None:
                        merged_top[k] = v
                for k, v in p_conds.items():
                    merged_conds.setdefault(k, v)

            measurement_rows = measurement_rows_by_item[iid]
            material = str(item.get("material") or gateway.resolve_material(item, parent_item))
            desc = str(item.get("title") or item.get("description") or "").strip()

            for v, q_key, num_val, unit, rec_type in measurement_rows:
                val_id = v.get("id") if "id" in v else v.get("value_id")
                ref = f"[eln:value/{int(val_id)}]" if val_id is not None else f"[eln:item/{iid}]"
                known_refs.add(ref)
                tol = _coerce_float(v.get("tolerance"))
                if tol is None:
                    tol = _coerce_float(v.get("std_dev"))
                if tol is None and len(measurement_rows) == 1:
                    tol = item_std
                evidence.append(
                    EvidenceRecord(
                        ref=ref,
                        item_id=iid,
                        quantity_key=q_key,
                        value=num_val,
                        unit=unit,
                        tolerance=tol,
                        material=material,
                        substrate=merged_top["substrate"],
                        underlayer=merged_top["underlayer"],
                        sputter_mode=merged_top["sputter_mode"],
                        thickness_definition=merged_top["thickness_definition"],
                        conditions={k: val for k, val in merged_conds.items() if k != q_key},
                        source_kind=rec_type,
                        description=desc,
                    )
                )

            for frow in proj.file_kv.get(iid, []):
                fid = frow.get("file_id")
                if fid is not None:
                    known_refs.add(f"[eln:file/{int(fid)}]")
                raw_k = str(frow.get("key") or frow.get("name") or "").strip()
                q_canon = ontology.resolve_quantity(raw_k) if raw_k else None
                if q_canon is None or ontology.quantities[q_canon].role != "measurement":
                    continue
                num_val = _coerce_float(frow.get("value"))
                if num_val is None:
                    continue
                unit = str(frow.get("units") or frow.get("unit") or ontology.canonical_unit(q_canon)).strip()
                ref = f"[eln:file/{int(fid)}]" if fid is not None else f"[eln:item/{iid}]"
                known_refs.add(ref)
                evidence.append(
                    EvidenceRecord(
                        ref=ref,
                        item_id=iid,
                        quantity_key=q_canon,
                        value=num_val,
                        unit=unit,
                        tolerance=None,
                        material=material,
                        substrate=merged_top["substrate"],
                        underlayer=merged_top["underlayer"],
                        sputter_mode=merged_top["sputter_mode"],
                        thickness_definition=merged_top["thickness_definition"],
                        conditions={k: val for k, val in merged_conds.items() if k != q_canon},
                        source_kind="FILE_KV",
                        description=desc,
                    )
                )

    return evidence, known_refs, attrs_by_item, stage2_usage


def _build_evidence_and_refs(
    projects: list[HarvestedProject],
    gateway: ElnGateway,
    ontology: Ontology,
) -> tuple[list[EvidenceRecord], set[str]]:
    evidence, known_refs, _, _ = _harvest_evidence_and_context(projects, gateway, ontology)
    return evidence, known_refs


def _compute_pairs(evidence: list[EvidenceRecord], ontology: Ontology) -> list[PairVerdict]:
    pairs: list[PairVerdict] = []
    n = len(evidence)
    for i in range(n):
        qa = ontology.resolve_quantity(evidence[i].quantity_key) or normalize_key(evidence[i].quantity_key)
        for j in range(i + 1, n):
            qb = ontology.resolve_quantity(evidence[j].quantity_key) or normalize_key(evidence[j].quantity_key)
            if qa == qb or (qa in _THICKNESS_KEYS and qb in _THICKNESS_KEYS):
                pairs.append(assess_pair(evidence[i], evidence[j], ontology))
    return pairs


def _compute_derived(evidence: list[EvidenceRecord], ontology: Ontology) -> list[DerivedMetric]:
    by_quantity: dict[str, list[EvidenceRecord]] = {}
    for rec in evidence:
        q_key = ontology.resolve_quantity(rec.quantity_key) or normalize_key(rec.quantity_key)
        by_quantity.setdefault(q_key, []).append(rec)

    derived: list[DerivedMetric] = []
    for recs in by_quantity.values():
        for op in ("mean", "min", "max", "std", "delta"):
            try:
                derived.extend(DerivedCalc.compute(op, recs, ontology))
            except ValueError:
                continue

        try:
            grouped = DerivedCalc.compute("group_by", recs, ontology)
        except ValueError:
            grouped = []
        if len(grouped) > 1:
            derived.extend(grouped)

        for x_key in _X_TREND_CANDIDATES:
            for op in ("linear_slope", "pearson_r"):
                try:
                    derived.extend(DerivedCalc.compute(op, recs, ontology, x_condition=x_key))
                except ValueError:
                    continue

    return derived


def _fetch_zotero_anchors(
    question: str,
    zotero: ZoteroGateway | None,
    known_refs: set[str],
) -> list[dict[str, Any]]:
    if zotero is None:
        return []
    try:
        hits = zotero.search(question, limit=5)
    except (MCPError, RuntimeError, OSError):
        return []

    anchors: list[dict[str, Any]] = []
    for hit in hits:
        key = hit.get("key") or hit.get("item_key") or hit.get("id")
        if not key:
            continue
        key_str = str(key).strip()
        if not key_str:
            continue
        ref = f"[zotero:{key_str}]"
        known_refs.add(ref)
        anchors.append(
            {
                "ref": ref,
                "title": str(hit.get("title") or "").strip(),
                "year": hit.get("year") or hit.get("date"),
                "authors": hit.get("authors") or hit.get("creators") or [],
            }
        )
    return anchors


def _format_conditions(rec: EvidenceRecord) -> str:
    parts: list[str] = []
    if rec.substrate:
        parts.append(f"substrate={rec.substrate}")
    if rec.underlayer:
        parts.append(f"underlayer={rec.underlayer}")
    if rec.sputter_mode:
        parts.append(f"mode={rec.sputter_mode}")
    if rec.thickness_definition:
        parts.append(f"thickness_def={rec.thickness_definition}")
    for k in sorted(rec.conditions):
        v, u = rec.conditions[k]
        parts.append(f"{k}={v} {u}".strip() if u else f"{k}={v}")
    return ", ".join(parts) if parts else "none"


def _render_evidence_table(evidence: list[EvidenceRecord], ontology: Ontology) -> str:
    if not evidence:
        return "No quantitative ELN evidence records were retrieved."
    lines = [
        "| Ref | Item | Material | Quantity | Value | Unit | Conditions | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rec in evidence:
        val_str = f"{rec.value:g}"
        if rec.tolerance is not None:
            val_str = f"{val_str} ± {rec.tolerance:g}"
        unit_str = rec.unit
        resolved = ontology.resolve_quantity(rec.quantity_key)
        if resolved is not None:
            try:
                norm_v, norm_u = ontology.normalize_value(resolved, rec.value, rec.unit)
                if norm_u != rec.unit or not math.isclose(norm_v, rec.value, rel_tol=1e-9, abs_tol=1e-12):
                    val_str = f"{val_str} ({norm_v:g} {norm_u})"
            except ValueError:
                pass
        lines.append(
            f"| {rec.ref} | [eln:item/{rec.item_id}] | {rec.material} | {rec.quantity_key} "
            f"| {val_str} | {unit_str} | {_format_conditions(rec)} | {rec.source_kind} |"
        )
    return "\n".join(lines)


def _render_scope_limitations(
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
    derived: list[DerivedMetric],
    zotero_anchors: list[dict[str, Any]],
) -> str:
    bullets: list[str] = []
    if not evidence:
        bullets.append("- No numeric ELN measurement records matched the selected scope.")
    not_comp = [p for p in pairs if p.status == "not_comparable"]
    for p in not_comp:
        factors = ", ".join(p.mismatch_factors) if p.mismatch_factors else "unspecified factors"
        bullets.append(
            f"- {p.a_ref} and {p.b_ref} are not comparable due to differing {factors}; "
            "they are not treated as a contradiction."
        )
    skipped_any = sorted({r for m in derived for r in m.skipped_incompatible_refs})
    if skipped_any:
        bullets.append(
            f"- Sandboxed derived calculations excluded incompatible records: {', '.join(skipped_any)}."
        )
    if not zotero_anchors:
        bullets.append("- No external Zotero literature anchors were attached to this synthesis.")
    if not bullets:
        bullets.append("- All retrieved records were comparable within ontology tolerances.")
    return "\n".join(bullets)


def _render_deterministic_direct_answer(
    evidence: list[EvidenceRecord],
    derived: list[DerivedMetric],
    pairs: list[PairVerdict],
    zotero_anchors: list[dict[str, Any]],
    ontology: Ontology,
) -> str:
    if not evidence:
        return "No quantitative ELN evidence records were found for the requested scope."

    sentences: list[str] = []
    for rec in evidence:
        val_txt = f"{rec.value:g} {rec.unit}".strip()
        if rec.tolerance is not None:
            val_txt = f"{rec.value:g} ± {rec.tolerance:g} {rec.unit}".strip()
        cond_txt = _format_conditions(rec)
        sentences.append(
            f"{rec.material} {rec.quantity_key} is {val_txt} ({cond_txt}) {rec.ref} [eln:item/{rec.item_id}]."
        )

    summary_ops = [m for m in derived if m.op in {"mean", "min", "max", "delta", "linear_slope", "pearson_r"}]
    for metric in summary_ops:
        refs = ", ".join(metric.input_refs)
        val_txt = f"{metric.value:.4g} {metric.unit}".strip() if metric.unit else f"{metric.value:.4g}"
        sentences.append(
            f"Verified {metric.op} for {metric.quantity_key} across {refs} is {val_txt}."
        )

    for pair in pairs:
        if pair.status == "comparable_consistent" and pair.numeric_gap is not None:
            sentences.append(
                f"{pair.a_ref} and {pair.b_ref} are comparable and consistent (gap {pair.numeric_gap:.4g})."
            )
        elif pair.status == "comparable_conflict" and pair.numeric_gap is not None:
            sentences.append(
                f"{pair.a_ref} and {pair.b_ref} show a comparable conflict (gap {pair.numeric_gap:.4g})."
            )
        elif pair.status == "not_comparable":
            factors = ", ".join(pair.mismatch_factors) if pair.mismatch_factors else "context differences"
            sentences.append(
                f"{pair.a_ref} and {pair.b_ref} are not comparable due to {factors}."
            )

    if zotero_anchors:
        z_refs = ", ".join(a["ref"] for a in zotero_anchors)
        sentences.append(f"Related literature anchors: {z_refs}.")

    return " ".join(sentences)


def _assemble_full_markdown(
    direct_answer: str,
    evidence_table_md: str,
    scope_limitations_md: str,
) -> str:
    return (
        f"## Direct Answer\n\n{direct_answer.strip()}\n\n"
        f"## Evidence Table\n\n{evidence_table_md.strip()}\n\n"
        f"## Scope & Limitations\n\n{scope_limitations_md.strip()}"
    )


def _build_synthesis_payload(
    question: str,
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
    derived: list[DerivedMetric],
    zotero_anchors: list[dict[str, Any]],
    known_refs: set[str],
    student_blind: bool,
    ontology: Ontology,
) -> str:
    ev_rows: list[dict[str, Any]] = []
    for rec in evidence:
        row: dict[str, Any] = {
            "ref": rec.ref,
            "item_ref": f"[eln:item/{rec.item_id}]",
            "quantity_key": rec.quantity_key,
            "value": rec.value,
            "unit": rec.unit,
            "tolerance": rec.tolerance,
            "material": rec.material,
            "substrate": rec.substrate,
            "underlayer": rec.underlayer,
            "sputter_mode": rec.sputter_mode,
            "thickness_definition": rec.thickness_definition,
            "conditions": {k: {"value": v, "unit": u} for k, (v, u) in rec.conditions.items()},
            "source_kind": rec.source_kind,
        }
        resolved = ontology.resolve_quantity(rec.quantity_key)
        if resolved is not None:
            try:
                nv, nu = ontology.normalize_value(resolved, rec.value, rec.unit)
                row["normalized_value"] = nv
                row["normalized_unit"] = nu
            except ValueError:
                pass
        ev_rows.append(row)

    payload = {
        "question": question,
        "student_blind": student_blind,
        "known_refs": sorted(known_refs),
        "evidence": ev_rows,
        "pairs": [
            {
                "a_ref": p.a_ref,
                "b_ref": p.b_ref,
                "status": p.status,
                "mismatch_factors": list(p.mismatch_factors),
                "numeric_gap": p.numeric_gap,
                "notes": list(p.notes),
            }
            for p in pairs
        ],
        "derived": [
            {
                "op": m.op,
                "quantity_key": m.quantity_key,
                "input_refs": list(m.input_refs),
                "value": m.value,
                "unit": m.unit,
                "skipped_incompatible_refs": list(m.skipped_incompatible_refs),
                "group_key": m.group_key,
            }
            for m in derived
        ],
        "literature": zotero_anchors,
    }
    return json.dumps(payload, ensure_ascii=False)


def _extract_sections(
    payload: dict[str, Any],
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
    derived: list[DerivedMetric],
    zotero_anchors: list[dict[str, Any]],
    ontology: Ontology,
) -> tuple[str, str, str]:
    direct = str(payload.get("direct_answer") or "").strip()
    table = str(payload.get("evidence_table_md") or "").strip()
    scope = str(payload.get("scope_limitations_md") or "").strip()
    if not table:
        table = _render_evidence_table(evidence, ontology)
    if not scope:
        scope = _render_scope_limitations(evidence, pairs, derived, zotero_anchors)
    return direct, table, scope


def _build_repair_prompt(base_prompt: str, previous_draft: str, report: GuardReport) -> str:
    violations = {
        "ungrounded_numbers": report.ungrounded_numbers,
        "hallucinated_citations": report.hallucinated_citations,
        "false_contradictions": report.false_contradictions,
        "leaked_paths": report.leaked_paths,
    }
    return (
        f"{base_prompt}\n\n"
        "REPAIR REQUIRED: Your previous synthesis failed post-generation verification.\n"
        f"Violations detected:\n{json.dumps(violations, ensure_ascii=False)}\n\n"
        f"Previous draft:\n{previous_draft}\n\n"
        "Rewrite the JSON response so every number, citation, comparability statement, and path strictly passes verification."
    )


def run_interactive_v2(
    question: str,
    project_id: int | None,
    llm: LLMProtocol,
    gateway: ElnGateway,
    zotero: ZoteroGateway | None,
    ontology: Ontology,
    guarded: bool = True,
    student_blind: bool = False,
    seed: int | None = None,
    enable_stage2_parser: bool = False,
) -> InteractiveV2Result:
    projects = gateway.harvest_projects(project_id=project_id)
    evidence, known_refs, _, stage2_usage = _harvest_evidence_and_context(
        projects,
        gateway,
        ontology,
        llm=llm if enable_stage2_parser else None,
        seed=seed,
    )
    zotero_anchors = _fetch_zotero_anchors(question, zotero, known_refs)
    pairs = _compute_pairs(evidence, ontology)
    derived = _compute_derived(evidence, ontology)

    system_prompt = _load_prompt_template()
    base_prompt = _build_synthesis_payload(
        question=question,
        evidence=evidence,
        pairs=pairs,
        derived=derived,
        zotero_anchors=zotero_anchors,
        known_refs=known_refs,
        student_blind=student_blind,
        ontology=ontology,
    )

    usage: list[UsageRow] = list(stage2_usage)
    payload, u1 = llm.complete_json(
        prompt=base_prompt,
        schema=_SYNTHESIS_SCHEMA,
        system=system_prompt,
        seed=seed,
    )
    usage.append(u1)

    direct_answer, evidence_table_md, scope_limitations_md = _extract_sections(
        payload, evidence, pairs, derived, zotero_anchors, ontology
    )
    full_markdown = _assemble_full_markdown(direct_answer, evidence_table_md, scope_limitations_md)
    guard_report = verify_synthesis(
        full_markdown,
        evidence,
        derived,
        pairs,
        known_refs,
        student_blind=student_blind,
        ontology=ontology,
    )
    retry_count = 0

    if not guarded:
        if student_blind:
            direct_answer = scrub_paths(direct_answer)
            evidence_table_md = scrub_paths(evidence_table_md)
            scope_limitations_md = scrub_paths(scope_limitations_md)
            full_markdown = _assemble_full_markdown(direct_answer, evidence_table_md, scope_limitations_md)
        return InteractiveV2Result(
            question=question,
            direct_answer=direct_answer,
            evidence_table_md=evidence_table_md,
            scope_limitations_md=scope_limitations_md,
            full_markdown=full_markdown,
            evidence=evidence,
            pairs=pairs,
            derived=derived,
            guard_report=guard_report,
            retry_count=retry_count,
            usage=usage,
        )

    if not guard_report.ok:
        retry_count = 1
        repair_prompt = _build_repair_prompt(base_prompt, full_markdown, guard_report)
        payload2, u2 = llm.complete_json(
            prompt=repair_prompt,
            schema=_SYNTHESIS_SCHEMA,
            system=system_prompt,
            seed=seed,
        )
        usage.append(u2)
        direct_answer, evidence_table_md, scope_limitations_md = _extract_sections(
            payload2, evidence, pairs, derived, zotero_anchors, ontology
        )
        full_markdown = _assemble_full_markdown(direct_answer, evidence_table_md, scope_limitations_md)
        guard_report = verify_synthesis(
            full_markdown,
            evidence,
            derived,
            pairs,
            known_refs,
            student_blind=student_blind,
            ontology=ontology,
        )

    if not guard_report.ok or not direct_answer.strip():
        direct_answer = _render_deterministic_direct_answer(
            evidence, derived, pairs, zotero_anchors, ontology
        )
        evidence_table_md = _render_evidence_table(evidence, ontology)
        scope_limitations_md = _render_scope_limitations(evidence, pairs, derived, zotero_anchors)

    if student_blind:
        direct_answer = scrub_paths(direct_answer)
        evidence_table_md = scrub_paths(evidence_table_md)
        scope_limitations_md = scrub_paths(scope_limitations_md)

    full_markdown = _assemble_full_markdown(direct_answer, evidence_table_md, scope_limitations_md)
    guard_report = verify_synthesis(
        full_markdown,
        evidence,
        derived,
        pairs,
        known_refs,
        student_blind=student_blind,
        ontology=ontology,
    )

    return InteractiveV2Result(
        question=question,
        direct_answer=direct_answer,
        evidence_table_md=evidence_table_md,
        scope_limitations_md=scope_limitations_md,
        full_markdown=full_markdown,
        evidence=evidence,
        pairs=pairs,
        derived=derived,
        guard_report=guard_report,
        retry_count=retry_count,
        usage=usage,
    )
