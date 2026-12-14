from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from eln_agent_v2.gateway.eln_gateway import ElnGateway, HarvestedProject
from eln_agent_v2.gateway.zotero_gateway import ZoteroGateway
from eln_agent_v2.llm import LLMProtocol, UsageRow
from eln_agent_v2.mcp_client import MCPError
from eln_agent_v2.ontology import ExtractedAttribute, Ontology, parse_item_context, verify_verbatim_span
from eln_agent_v2.reasoning import (
    DerivedCalc,
    DerivedMetric,
    EvidenceRecord,
    HypothesisProposal,
    PairVerdict,
    scrub_paths,
)
from eln_agent_v2.reasoning.comparability import normalize_key
from eln_agent_v2.reasoning.guards import (
    _BRACKETED_CITATION_RE,
    _NUMERIC_LITERAL_RE,
    _check_false_contradictions,
    _collect_allowed_numbers,
    _dedup_preserve,
    _extract_refs_from_text,
    _find_leaked_paths,
    _mask_and_split_numeric_ranges,
    _normalize_ref,
    _rounding_tolerance,
)
from eln_agent_v2.workflows.interactive import (
    _coerce_float,
    _compute_derived,
    _compute_pairs,
    _compute_process_and_stack_derived,
    _extract_hypothesis_item_ids,
    _harvest_evidence_and_context,
)

PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "autonomous-discovery-v1.0.md"

_DISCOVERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "mechanism": {"type": "string"},
                    "supporting_eln_ids": {"type": "array", "items": {"type": "string"}},
                    "literature_anchors": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "zotero_key": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                        },
                    },
                    "confounders_and_controls": {"type": "array", "items": {"type": "string"}},
                    "predicted_direction_or_range": {"type": "string"},
                    "falsification_criterion": {"type": "string"},
                },
                "required": [
                    "statement",
                    "mechanism",
                    "supporting_eln_ids",
                    "literature_anchors",
                    "confounders_and_controls",
                    "predicted_direction_or_range",
                    "falsification_criterion",
                ],
            },
        }
    },
    "required": ["proposals"],
}

_TRACKED_CONFOUNDER_FACTORS = frozenset(
    {
        "substrate",
        "underlayer",
        "indentation_load",
        "sputter_mode",
        "thickness_definition",
        "anneal_temperature",
    }
)

_CONFOUNDER_ACK_PATTERNS: dict[str, re.Pattern[str]] = {
    "substrate": re.compile(r"\b(?:substrates?|base[\s_-]+plates?|wafers?)\b", re.IGNORECASE),
    "underlayer": re.compile(
        r"\b(?:underlayers?|adhesion[\s_-]+layers?|buffer[\s_-]+layers?|interlayers?|seed[\s_-]+layers?|no[\s_-]+underlayer)\b",
        re.IGNORECASE,
    ),
    "indentation_load": re.compile(
        r"\b(?:(?:indentation[\s_-]+)?loads?|(?:applied|normal|peak|max(?:imum)?)[\s_-]+force|p_?max|f_?max)\b",
        re.IGNORECASE,
    ),
    "sputter_mode": re.compile(
        r"\b(?:sputter(?:ing)?[\s_-]+modes?|deposition[\s_-]+modes?|magnetron(?:[\s_-]+sputter(?:ed|ing)?)?|dc_b|dc[\s_-]+bias|hipims|pulsed[\s_-]+dc|rf(?:[\s_-]+sputter(?:ing)?)?)\b",
        re.IGNORECASE,
    ),
    "thickness_definition": re.compile(
        r"\b(?:thickness[\s_-]+def(?:inition)?s?|single[\s_-]+layer|bilayer(?:[\s_-]+period)?|total[\s_-]+(?:stack[\s_-]+)?thickness|d-?spacing)\b",
        re.IGNORECASE,
    ),
    "anneal_temperature": re.compile(
        r"\b(?:anneal(?:ing|ed)?(?:[\s_-]+temp(?:erature)?s?)?|heat[\s_-]+treat(?:ment|ed)?|t_?anneal)\b",
        re.IGNORECASE,
    ),
    "material": re.compile(r"\b(?:materials?|compositions?|coatings?)\b", re.IGNORECASE),
    "unit_domain": re.compile(r"\b(?:units?|angstroms?|unit[\s_-]+domain)\b", re.IGNORECASE),
}

_APPROX_NUM_RE = re.compile(
    r"(?:~|\u2248|\bapprox(?:imately)?\.?\s*|\bnear\s+|\babout\s+|\broughly\s+)(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)

_SUBSTRATE_CLASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sapphire", re.compile(r"\b(?:sapphire|al2o3)\b", re.IGNORECASE)),
    ("steel", re.compile(r"\b(?:stainless\s+steel|steel)\b", re.IGNORECASE)),
    ("glass", re.compile(r"\b(?:glass|bk7)\b", re.IGNORECASE)),
    ("si", re.compile(r"\b(?:silicon|si(?:\(\d{3}\))?)\b", re.IGNORECASE)),
    ("quartz", re.compile(r"\b(?:quartz|fused\s+silica)\b", re.IGNORECASE)),
)

_ELN_ITEM_ID_RE = re.compile(r"^eln:item/(\d+)$", re.IGNORECASE)
_ELN_SERIES_ID_RE = re.compile(r"^eln:series/(\d+)$", re.IGNORECASE)
_ELN_HYPOTHESIS_ID_RE = re.compile(r"^eln:hypothesis/(\d+)$", re.IGNORECASE)

_SERIES_ID_KEYS = frozenset(
    {
        "id",
        "series_id",
        "project_id",
        "item_id",
        "parent_id",
        "parent_item_id",
        "file_id",
        "value_id",
        "hypothesis_id",
        "row_index",
        "index",
    }
)
_MISSING_CELL_STATUSES = frozenset({"missing", "planned", "pending", "todo", "empty", "untested", "open"})
_COMPLETED_CELL_STATUSES = frozenset({"completed", "complete", "done", "measured", "finished"})


@dataclass
class DiscoveryV2Result:
    project_id: int
    proposals: list[HypothesisProposal]
    rejected_proposals: list[HypothesisProposal]
    clusters_scanned: int
    series_scanned: int
    hypotheses_scanned: int
    usage: list[UsageRow]


def _load_prompt_template() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def _extract_id(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            raw = mapping[key]
            if isinstance(raw, bool):
                continue
            try:
                return int(raw)
            except (TypeError, ValueError):
                continue
    return None


def _build_clusters(evidence: list[EvidenceRecord], ontology: Ontology) -> list[dict[str, Any]]:
    by_quantity: dict[str, list[EvidenceRecord]] = {}
    for rec in evidence:
        q_key = ontology.resolve_quantity(rec.quantity_key) or normalize_key(rec.quantity_key)
        by_quantity.setdefault(q_key, []).append(rec)

    rec_by_ref = {rec.ref: rec for rec in evidence}
    clusters: list[dict[str, Any]] = []
    for recs in by_quantity.values():
        try:
            grouped = DerivedCalc.compute("group_by", recs, ontology)
        except ValueError:
            continue
        for metric in grouped:
            members = [rec_by_ref[r] for r in metric.input_refs if r in rec_by_ref]
            rep = members[0] if members else None
            clusters.append(
                {
                    "group_key": metric.group_key,
                    "quantity_key": metric.quantity_key,
                    "count": len(metric.input_refs),
                    "mean": metric.value,
                    "unit": metric.unit,
                    "input_refs": list(metric.input_refs),
                    "item_refs": sorted({f"[eln:item/{m.item_id}]" for m in members}),
                    "material": rep.material if rep else None,
                    "substrate": rep.substrate if rep else None,
                    "underlayer": rep.underlayer if rep else None,
                    "sputter_mode": rep.sputter_mode if rep else None,
                }
            )
    return clusters


def _extract_series_rows(series_entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    table = series_entry.get("table")
    if isinstance(table, list):
        return [dict(r) for r in table if isinstance(r, Mapping)]
    if isinstance(table, Mapping):
        for key in ("rows", "cells", "entries", "items"):
            val = table.get(key)
            if isinstance(val, list):
                return [dict(r) for r in val if isinstance(r, Mapping)]
    for key in ("rows", "cells"):
        val = series_entry.get(key)
        if isinstance(val, list):
            return [dict(r) for r in val if isinstance(r, Mapping)]
    return []


def _is_missing_series_row(row: Mapping[str, Any]) -> bool:
    status = str(row.get("status") or row.get("state") or "").strip().lower()
    has_item = (_extract_id(row, "item_id") or 0) > 0
    return status in _MISSING_CELL_STATUSES or (not has_item and status not in _COMPLETED_CELL_STATUSES)


def _completed_series_item_ids(series_entry: Mapping[str, Any]) -> set[int]:
    ids: set[int] = set()
    for row in _extract_series_rows(series_entry):
        if _is_missing_series_row(row):
            continue
        iid = _extract_id(row, "item_id")
        if iid is not None and iid > 0:
            ids.add(iid)
    return ids


def _summarize_series(
    series_list: list[dict[str, Any]],
    known_refs: set[str],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    by_id: dict[int, dict[str, Any]] = {}
    for idx, entry in enumerate(series_list):
        sid = _extract_id(entry, "id", "series_id")
        ref = f"[eln:series/{sid}]" if sid is not None else f"series_{idx + 1}"
        if sid is not None:
            known_refs.add(ref)
            by_id[sid] = entry

        table = entry.get("table") if isinstance(entry.get("table"), Mapping) else {}
        factors = entry.get("factors") or entry.get("varied_factors") or table.get("factors") or {}
        fixed = entry.get("fixed_conditions") or entry.get("constants") or table.get("fixed_conditions") or {}
        rows = _extract_series_rows(entry)

        completed_rows: list[dict[str, Any]] = []
        missing_rows: list[dict[str, Any]] = []
        for row in rows:
            if _is_missing_series_row(row):
                missing_rows.append(row)
            else:
                completed_rows.append(row)

        summaries.append(
            {
                "ref": ref,
                "title": str(entry.get("title") or entry.get("name") or "").strip(),
                "description": str(entry.get("description") or "").strip(),
                "status": str(entry.get("status") or "").strip(),
                "factors": factors,
                "fixed_conditions": fixed,
                "completed_count": len(completed_rows),
                "missing_count": len(missing_rows),
                "completed_rows": completed_rows[:25],
                "missing_rows": missing_rows[:25],
            }
        )
    return summaries, by_id


def _summarize_hypotheses(
    hypotheses_list: list[dict[str, Any]],
    known_refs: set[str],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    by_id: dict[int, dict[str, Any]] = {}
    for idx, entry in enumerate(hypotheses_list):
        hid = _extract_id(entry, "id", "hypothesis_id")
        ref = f"[eln:hypothesis/{hid}]" if hid is not None else f"hypothesis_{idx + 1}"
        if hid is not None:
            known_refs.add(ref)
            by_id[hid] = entry
        summaries.append(
            {
                "ref": ref,
                "parent_id": entry.get("parent_id") if "parent_id" in entry else entry.get("parent_hypothesis_id"),
                "statement": str(
                    entry.get("statement") or entry.get("title") or entry.get("text") or entry.get("description") or ""
                ).strip(),
                "status": str(entry.get("status") or "Proposed").strip(),
                "conclusion": entry.get("conclusion") or entry.get("conclusions") or "",
            }
        )
    return summaries, by_id


def _collect_text_strings(value: Any, out: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            out.append(stripped)
        return
    if isinstance(value, (list, tuple)):
        for elem in value:
            _collect_text_strings(elem, out)
        return
    if isinstance(value, Mapping):
        for key in (
            "data",
            "raw",
            "title",
            "description",
            "text",
            "content",
            "body",
            "note",
            "notes",
            "abstract",
            "abstractNote",
            "snippet",
            "excerpt",
        ):
            if key in value:
                _collect_text_strings(value[key], out)


def _summarize_item_notes(
    items: list[dict[str, Any]],
    values_by_item: Mapping[int, list[dict[str, Any]]],
    ontology: Ontology,
    known_refs: set[str],
    context_attrs_by_item: Mapping[int, list[ExtractedAttribute]] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, list[float]]]:
    summaries: list[dict[str, Any]] = []
    item_context_nums: dict[int, list[float]] = {}
    for item in items:
        iid = _extract_id(item, "id", "item_id")
        if iid is None:
            continue
        ref = f"[eln:item/{iid}]"
        known_refs.add(ref)

        if context_attrs_by_item is not None and iid in context_attrs_by_item:
            attrs = context_attrs_by_item[iid]
        else:
            attrs, _ = parse_item_context(item, llm=None, ontology=ontology)
        extracted_summary: list[dict[str, Any]] = []
        nums: list[float] = []
        seen_fields: set[str] = set()
        for attr in attrs:
            resolved = ontology.resolve_quantity(attr.field)
            num = _coerce_float(attr.value)
            if num is not None:
                nums.append(num)
                if resolved is not None and ontology.quantities[resolved].value_type == "numeric":
                    try:
                        nv, _ = ontology.normalize_value(resolved, num, attr.unit)
                        nums.append(nv)
                    except ValueError:
                        pass
            field_key = resolved if resolved is not None else attr.field
            if field_key in seen_fields:
                continue
            seen_fields.add(field_key)
            extracted_summary.append({"field": attr.field, "value": attr.value, "unit": attr.unit})

        process_and_spec_values: list[dict[str, Any]] = []
        for v in values_by_item.get(iid, []):
            raw_q = str(v.get("value_type") or v.get("type_name") or v.get("key") or v.get("name") or "").strip()
            if not raw_q:
                continue
            rec_type = str(v.get("rec_type") or "Unknown").strip()
            q_canon = ontology.resolve_quantity(raw_q)
            is_cond_or_meta = q_canon is not None and ontology.quantities[q_canon].role in {"condition", "metadata"}
            if rec_type.upper() not in {"PROCESS", "SPEC"} and not is_cond_or_meta:
                continue
            vid = _extract_id(v, "id", "value_id")
            v_ref = f"[eln:value/{vid}]" if vid is not None else ref
            known_refs.add(v_ref)
            raw_val = v.get("value")
            raw_unit = str(v.get("units") or v.get("unit") or "").strip()
            process_and_spec_values.append(
                {
                    "ref": v_ref,
                    "key": raw_q,
                    "canonical_key": q_canon,
                    "value": raw_val,
                    "unit": raw_unit,
                    "rec_type": rec_type,
                }
            )
            num_val = _coerce_float(raw_val)
            if num_val is not None:
                nums.append(num_val)
                if q_canon is not None and ontology.quantities[q_canon].value_type == "numeric":
                    try:
                        nv, _ = ontology.normalize_value(q_canon, num_val, raw_unit or None)
                        nums.append(nv)
                    except ValueError:
                        pass
            elif isinstance(raw_val, str) and raw_val.strip():
                for _, tok_val in _extract_numeric_tokens(raw_val):
                    nums.append(tok_val)
            tol = _coerce_float(v.get("tolerance"))
            if tol is not None:
                nums.append(tol)

        notes_texts: list[str] = []
        for key in ("notes", "entries"):
            if key in item:
                _collect_text_strings(item[key], notes_texts)

        for raw_txt in (str(item.get("title") or ""), str(item.get("description") or ""), *notes_texts):
            if raw_txt.strip():
                for _, tok_val in _extract_numeric_tokens(raw_txt):
                    nums.append(tok_val)

        item_context_nums[iid] = nums

        summaries.append(
            {
                "ref": ref,
                "title": str(item.get("title") or "").strip(),
                "material": str(item.get("material") or "unspecified").strip(),
                "description": str(item.get("description") or "").strip(),
                "notes": notes_texts,
                "tags": list(item.get("tags") or []) if isinstance(item.get("tags"), list) else [],
                "extracted_context": extracted_summary,
                "process_and_spec_values": process_and_spec_values,
            }
        )
    return summaries, item_context_nums


def _build_zotero_query(
    project: HarvestedProject,
    evidence: list[EvidenceRecord],
    target_prompt: str | None,
) -> str:
    if isinstance(target_prompt, str) and target_prompt.strip():
        return target_prompt.strip()
    parts: list[str] = []
    if project.project_title and not project.project_title.startswith("Project "):
        parts.append(project.project_title.strip())
    materials = sorted(
        {
            rec.material.strip()
            for rec in evidence
            if rec.material and rec.material.strip().lower() != "unspecified"
        }
    )
    quantities = sorted({rec.quantity_key.strip() for rec in evidence if rec.quantity_key})
    parts.extend(materials[:3])
    parts.extend(quantities[:3])
    if not parts:
        parts.append(project.project_title or f"Project {project.project_id}")
    return " ".join(parts)


def _fetch_zotero_evidence(
    project: HarvestedProject,
    evidence: list[EvidenceRecord],
    target_prompt: str | None,
    zotero: ZoteroGateway | None,
    known_refs: set[str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if zotero is None:
        return [], {}
    query = _build_zotero_query(project, evidence, target_prompt)
    try:
        hits = zotero.search(query, limit=5)
    except (MCPError, RuntimeError, OSError, AttributeError):
        return [], {}

    items_out: list[dict[str, Any]] = []
    corpus: dict[str, str] = {}
    seen_keys: set[str] = set()

    for hit in hits:
        if not isinstance(hit, Mapping):
            continue
        raw_key = hit.get("key") or hit.get("item_key") or hit.get("id")
        if not raw_key:
            continue
        key = str(raw_key).strip()
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        ref = f"[zotero:{key}]"
        known_refs.add(ref)

        text_chunks: list[str] = []
        _collect_text_strings(hit, text_chunks)

        meta: dict[str, Any] = {}
        try:
            meta = zotero.metadata(key)
        except (MCPError, RuntimeError, OSError, AttributeError):
            meta = {}
        if isinstance(meta, Mapping):
            _collect_text_strings(meta, text_chunks)

        fulltext = ""
        try:
            fulltext = zotero.fulltext(key)
        except (MCPError, RuntimeError, OSError, AttributeError):
            fulltext = ""
        if isinstance(fulltext, str) and fulltext.strip():
            text_chunks.append(fulltext.strip())

        note_strings: list[str] = []
        try:
            raw_notes = zotero.notes(key)
        except (MCPError, RuntimeError, OSError, AttributeError):
            raw_notes = []
        _collect_text_strings(raw_notes, note_strings)
        text_chunks.extend(note_strings)

        corpus[key] = "\n".join(text_chunks)
        meta_data = meta.get("data") if isinstance(meta.get("data"), Mapping) else {}
        hit_data = hit.get("data") if isinstance(hit.get("data"), Mapping) else {}
        raw_meta_text = meta.get("raw").strip() if isinstance(meta.get("raw"), str) else ""
        title = str(
            meta.get("title")
            or meta_data.get("title")
            or hit.get("title")
            or hit_data.get("title")
            or ""
        ).strip()
        abstract = str(
            meta.get("abstractNote")
            or meta.get("abstract")
            or meta_data.get("abstractNote")
            or meta_data.get("abstract")
            or hit.get("abstractNote")
            or hit.get("abstract")
            or hit_data.get("abstractNote")
            or hit_data.get("abstract")
            or raw_meta_text[:2500]
            or ""
        ).strip()
        year = (
            meta.get("year")
            or meta.get("date")
            or meta_data.get("year")
            or meta_data.get("date")
            or hit.get("year")
            or hit.get("date")
            or hit_data.get("year")
            or hit_data.get("date")
        )
        authors = (
            meta.get("authors")
            or meta.get("creators")
            or meta_data.get("authors")
            or meta_data.get("creators")
            or hit.get("authors")
            or hit.get("creators")
            or hit_data.get("authors")
            or hit_data.get("creators")
            or []
        )
        items_out.append(
            {
                "key": key,
                "ref": ref,
                "title": title,
                "year": year,
                "authors": authors,
                "abstract": abstract,
                "fulltext_excerpt": fulltext.strip()[:2500] if isinstance(fulltext, str) else "",
                "notes": note_strings[:10],
            }
        )

    return items_out, corpus


def _build_discovery_payload(
    project: HarvestedProject,
    target_prompt: str | None,
    max_proposals: int,
    student_blind: bool,
    known_refs: set[str],
    clusters: list[dict[str, Any]],
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
    derived: list[DerivedMetric],
    series_summary: list[dict[str, Any]],
    hypotheses_summary: list[dict[str, Any]],
    item_notes: list[dict[str, Any]],
    zotero_items: list[dict[str, Any]],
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

    disambig_corpus = "\n".join(
        [
            project.project_title,
            target_prompt or "",
            *(str(n.get("title") or "") + " " + str(n.get("description") or "") for n in item_notes),
        ]
    )
    symbol_notes = ontology.symbol_disambiguation_notes(disambig_corpus)

    payload: dict[str, Any] = {
        "project_id": project.project_id,
        "project_title": project.project_title,
        "site_profile": ontology.site_profile,
        "target_prompt": target_prompt or "",
        "max_proposals": max_proposals,
        "student_blind": student_blind,
        "known_refs": sorted(known_refs),
        "clusters": clusters,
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
        "series": series_summary,
        "hypotheses": hypotheses_summary,
        "item_notes": item_notes,
        "literature": zotero_items,
    }
    if symbol_notes:
        payload["symbol_disambiguation"] = symbol_notes
    return json.dumps(payload, ensure_ascii=False)


def _coerce_str_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if x is not None and str(x).strip()]
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return []


def _parse_candidate_proposals(payload: Any) -> list[HypothesisProposal]:
    if not isinstance(payload, Mapping):
        return []
    raw_list = payload.get("proposals")
    if not isinstance(raw_list, list):
        return []
    out: list[HypothesisProposal] = []
    for entry in raw_list:
        if not isinstance(entry, Mapping):
            continue
        raw_lit = entry.get("literature_anchors")
        lit_anchors: list[dict[str, Any]] = []
        if isinstance(raw_lit, list):
            for item in raw_lit:
                if isinstance(item, Mapping):
                    lit_anchors.append(dict(item))
                else:
                    lit_anchors.append({"raw": item})
        out.append(
            HypothesisProposal(
                statement=str(entry.get("statement") or "").strip(),
                mechanism=str(entry.get("mechanism") or "").strip(),
                supporting_eln_ids=_coerce_str_list(entry.get("supporting_eln_ids")),
                literature_anchors=lit_anchors,
                confounders_and_controls=_coerce_str_list(entry.get("confounders_and_controls")),
                predicted_direction_or_range=str(entry.get("predicted_direction_or_range") or "").strip(),
                falsification_criterion=str(entry.get("falsification_criterion") or "").strip(),
                rejected_reason=None,
            )
        )
    return out


def _scrub_proposal(proposal: HypothesisProposal) -> HypothesisProposal:
    scrubbed_lit: list[dict[str, Any]] = []
    for anchor in proposal.literature_anchors:
        cleaned: dict[str, Any] = {}
        for k, v in anchor.items():
            cleaned[k] = scrub_paths(v) if isinstance(v, str) else v
        scrubbed_lit.append(cleaned)
    return HypothesisProposal(
        statement=scrub_paths(proposal.statement),
        mechanism=scrub_paths(proposal.mechanism),
        supporting_eln_ids=[scrub_paths(x) for x in proposal.supporting_eln_ids],
        literature_anchors=scrubbed_lit,
        confounders_and_controls=[scrub_paths(x) for x in proposal.confounders_and_controls],
        predicted_direction_or_range=scrub_paths(proposal.predicted_direction_or_range),
        falsification_criterion=scrub_paths(proposal.falsification_criterion),
        rejected_reason=proposal.rejected_reason,
    )


def _normalize_zotero_key(raw_key: str) -> str:
    cleaned = raw_key.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.lower().startswith("zotero:"):
        cleaned = cleaned[7:].strip()
    return cleaned


def _lookup_zotero_text(key: str, zotero_corpus: dict[str, str]) -> str | None:
    if key in zotero_corpus:
        return zotero_corpus[key]
    key_cf = key.casefold()
    for k, text in zotero_corpus.items():
        if k.casefold() == key_cf:
            return text
    return None


def _extract_numeric_tokens(text: str) -> list[tuple[str, float]]:
    from eln_agent_v2.reasoning.guards import _ATTACHED_UNIT_TOKENS

    masked = _mask_and_split_numeric_ranges(text)

    tokens: list[tuple[str, float]] = []
    for m in _NUMERIC_LITERAL_RE.finditer(masked):
        suffix = m.group(1)
        num_str = m.group(0)[: len(m.group(0)) - len(suffix)] if suffix else m.group(0)
        if suffix and suffix.lower() not in _ATTACHED_UNIT_TOKENS:
            continue
        try:
            val = float(num_str)
        except ValueError:
            continue
        if math.isfinite(val):
            tokens.append((num_str, val))
    return tokens


def _collect_numbers_from_mapping(obj: Any, out: list[float], *, skip_keys: frozenset[str] = _SERIES_ID_KEYS) -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        f = float(obj)
        if math.isfinite(f):
            out.append(f)
        return
    if isinstance(obj, str):
        for _, val in _extract_numeric_tokens(obj):
            out.append(val)
        return
    if isinstance(obj, (list, tuple)):
        for elem in obj:
            _collect_numbers_from_mapping(elem, out, skip_keys=skip_keys)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).strip().lower() in skip_keys:
                continue
            _collect_numbers_from_mapping(v, out, skip_keys=skip_keys)


def _factor_acknowledged(factor: str, confounders_text: str) -> bool:
    pat = _CONFOUNDER_ACK_PATTERNS.get(factor)
    if pat is not None and pat.search(confounders_text):
        return True
    if factor == "substrate":
        matched_classes = {name for name, cpat in _SUBSTRATE_CLASS_PATTERNS if cpat.search(confounders_text)}
        if len(matched_classes) >= 2:
            return True
    return False


def _build_ref_to_item_id(
    project: HarvestedProject,
    evidence: list[EvidenceRecord],
) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for iid, rows in project.values_by_item.items():
        for row in rows:
            vid = _extract_id(row, "id", "value_id")
            if vid is not None:
                mapping[f"eln:value/{vid}"] = int(iid)
    for iid, rows in project.file_kv.items():
        for row in rows:
            fid = _extract_id(row, "file_id", "id")
            if fid is not None:
                mapping[f"eln:file/{fid}"] = int(iid)
    for rec in evidence:
        mapping[_normalize_ref(rec.ref)] = rec.item_id
    return mapping


def _audit_proposal(
    proposal: HypothesisProposal,
    *,
    known_refs: set[str],
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
    derived: list[DerivedMetric],
    ref_to_item_id: dict[str, int],
    series_by_id: dict[int, dict[str, Any]],
    hypotheses_by_id: dict[int, dict[str, Any]],
    item_context_nums: dict[int, list[float]],
    zotero_corpus: dict[str, str],
    student_blind: bool,
    ontology: Ontology,
    clusters: list[dict[str, Any]] | None = None,
    target_prompt: str | None = None,
    project_title: str = "",
    zotero_items: list[dict[str, Any]] | None = None,
) -> list[str]:
    reasons: list[str] = []

    missing_fields: list[str] = []
    if not proposal.statement.strip():
        missing_fields.append("statement")
    if not proposal.mechanism.strip():
        missing_fields.append("mechanism")
    if not proposal.supporting_eln_ids:
        missing_fields.append("supporting_eln_ids")
    if not proposal.confounders_and_controls:
        missing_fields.append("confounders_and_controls")
    if not proposal.predicted_direction_or_range.strip():
        missing_fields.append("predicted_direction_or_range")
    if not proposal.falsification_criterion.strip():
        missing_fields.append("falsification_criterion")
    if missing_fields:
        reasons.append(f"missing_required_fields: {', '.join(missing_fields)}")

    allowed_refs: set[str] = {_normalize_ref(r) for r in known_refs if isinstance(r, str) and r.strip()}
    for rec in evidence:
        allowed_refs.add(_normalize_ref(rec.ref))
        allowed_refs.add(f"eln:item/{rec.item_id}")

    bad_supporting: list[str] = []
    cited_refs: set[str] = set()
    cited_item_ids: set[int] = set()
    cited_series_ids: set[int] = set()
    cited_hypothesis_ids: set[int] = set()

    def _register_ref(norm_ref: str) -> None:
        cited_refs.add(norm_ref)
        m_item = _ELN_ITEM_ID_RE.match(norm_ref)
        if m_item:
            cited_item_ids.add(int(m_item.group(1)))
            return
        if norm_ref in ref_to_item_id:
            cited_item_ids.add(ref_to_item_id[norm_ref])
            return
        m_series = _ELN_SERIES_ID_RE.match(norm_ref)
        if m_series:
            cited_series_ids.add(int(m_series.group(1)))
            return
        m_hyp = _ELN_HYPOTHESIS_ID_RE.match(norm_ref)
        if m_hyp:
            cited_hypothesis_ids.add(int(m_hyp.group(1)))

    for raw_ref in proposal.supporting_eln_ids:
        norm = _normalize_ref(raw_ref)
        if not norm.startswith("eln:") or norm not in allowed_refs:
            bad_supporting.append(raw_ref)
        else:
            _register_ref(norm)
    if bad_supporting:
        reasons.append(f"unverified_supporting_eln_ids: {', '.join(_dedup_preserve(bad_supporting))}")

    claim_prose = "\n".join(
        [
            proposal.statement,
            proposal.mechanism,
            proposal.predicted_direction_or_range,
        ]
    )
    all_prose = "\n".join(
        [
            claim_prose,
            proposal.falsification_criterion,
            *proposal.confounders_and_controls,
        ]
    )
    hallucinated_citations: list[str] = []
    for raw_tok, norm_tok in _extract_refs_from_text(all_prose):
        if norm_tok not in allowed_refs:
            hallucinated_citations.append(raw_tok)
    for _, norm_tok in _extract_refs_from_text(claim_prose):
        if norm_tok in allowed_refs and norm_tok.startswith("eln:"):
            _register_ref(norm_tok)
    if hallucinated_citations:
        reasons.append(f"hallucinated_citations: {', '.join(_dedup_preserve(hallucinated_citations))}")

    verified_lit_quotes: list[str] = []
    cited_zotero_keys: set[str] = set()
    for anchor in proposal.literature_anchors:
        if not isinstance(anchor, Mapping):
            reasons.append("invalid_literature_anchor: non-object entry")
            continue
        raw_key = anchor.get("key") or anchor.get("zotero_key") or anchor.get("ref") or anchor.get("id")
        if not isinstance(raw_key, str) or not raw_key.strip():
            reasons.append("unverified_literature_key: missing key")
            continue
        norm_key = _normalize_zotero_key(raw_key)
        fetched_text = _lookup_zotero_text(norm_key, zotero_corpus)
        if fetched_text is None:
            reasons.append(f"unverified_literature_key: {norm_key}")
            continue
        cited_zotero_keys.add(norm_key.casefold())
        quote = anchor.get("quote") or anchor.get("verbatim_quote") or anchor.get("excerpt")
        if not isinstance(quote, str) or not quote.strip():
            reasons.append(f"unverified_literature_quote: missing quote for {norm_key}")
            continue
        if not verify_verbatim_span(quote, fetched_text):
            reasons.append(f"unverified_literature_quote: quote not found verbatim in {norm_key}")
            continue
        verified_lit_quotes.append(quote)

    implicated_item_ids = set(cited_item_ids)
    for sid in cited_series_ids:
        if sid in series_by_id:
            s_item_ids = _completed_series_item_ids(series_by_id[sid])
            implicated_item_ids.update(s_item_ids)
            cited_item_ids.update(s_item_ids)
    for hid in cited_hypothesis_ids:
        if hid in hypotheses_by_id:
            cited_item_ids.update(_extract_hypothesis_item_ids(hypotheses_by_id[hid]))

    confounders_text = "\n".join(proposal.confounders_and_controls)
    missing_confounders: list[str] = []
    for pair in pairs:
        if pair.status != "not_comparable":
            continue
        a_norm = _normalize_ref(pair.a_ref)
        b_norm = _normalize_ref(pair.b_ref)
        a_item = ref_to_item_id.get(a_norm)
        b_item = ref_to_item_id.get(b_norm)
        a_cited = (a_norm in cited_refs) or (a_item is not None and a_item in implicated_item_ids)
        b_cited = (b_norm in cited_refs) or (b_item is not None and b_item in implicated_item_ids)
        if not (a_cited and b_cited):
            continue

        req_factors = [
            f
            for f in pair.mismatch_factors
            if f in _TRACKED_CONFOUNDER_FACTORS or f in {"material", "unit_domain"}
        ]
        for factor in req_factors:
            if not _factor_acknowledged(factor, confounders_text) and factor not in missing_confounders:
                missing_confounders.append(factor)

    if missing_confounders:
        reasons.append(f"uncontrolled_confounders: {', '.join(missing_confounders)}")

    contradiction_prose = "\n".join(
        [
            proposal.statement,
            proposal.mechanism,
            proposal.predicted_direction_or_range,
            proposal.falsification_criterion,
        ]
    )
    false_contradictions = _check_false_contradictions(contradiction_prose, evidence, pairs)
    if false_contradictions:
        reasons.append(f"false_contradiction: {false_contradictions[0]}")

    scoped_evidence = [
        rec
        for rec in evidence
        if _normalize_ref(rec.ref) in cited_refs or rec.item_id in cited_item_ids
    ]
    scoped_refs = {_normalize_ref(rec.ref) for rec in scoped_evidence}
    scoped_derived = [
        m
        for m in derived
        if m.input_refs
        and all(
            _normalize_ref(r) in scoped_refs or ref_to_item_id.get(_normalize_ref(r)) in cited_item_ids
            for r in m.input_refs
        )
    ]
    scoped_pairs = [
        p
        for p in pairs
        if p.status != "not_comparable"
        and (
            _normalize_ref(p.a_ref) in scoped_refs
            or ref_to_item_id.get(_normalize_ref(p.a_ref)) in cited_item_ids
        )
        and (
            _normalize_ref(p.b_ref) in scoped_refs
            or ref_to_item_id.get(_normalize_ref(p.b_ref)) in cited_item_ids
        )
    ]

    prompt_nums = [val for _, val in _extract_numeric_tokens(f"{target_prompt or ''}\n{project_title}")]
    allowed_numbers = _collect_allowed_numbers(
        scoped_evidence,
        scoped_derived,
        scoped_pairs,
        ontology,
        question_numbers=prompt_nums,
    )
    cited_item_ref_strs = {f"[eln:item/{i}]" for i in cited_item_ids}
    for c in clusters or ():
        c_refs = c.get("input_refs") or ()
        c_item_refs = set(c.get("item_refs") or ())
        if (
            c_refs
            and all(
                _normalize_ref(r) in scoped_refs or ref_to_item_id.get(_normalize_ref(r)) in cited_item_ids
                for r in c_refs
            )
        ) or (len(cited_item_ids) >= 2 and len(c_item_refs & cited_item_ref_strs) >= 2):
            c_mean = _coerce_float(c.get("mean"))
            if c_mean is not None and math.isfinite(c_mean):
                allowed_numbers.append(c_mean)
            c_cnt = _coerce_float(c.get("count"))
            if c_cnt is not None and math.isfinite(c_cnt):
                allowed_numbers.append(c_cnt)
    base_ev_vals = [float(rec.value) for rec in scoped_evidence if math.isfinite(rec.value)]
    for v in [*base_ev_vals, *prompt_nums]:
        if v > 0.0:
            allowed_numbers.extend((10.0 * v, 0.1 * v))
    pair_vals = base_ev_vals[:30]
    for i, a in enumerate(pair_vals):
        for j, b in enumerate(pair_vals):
            if i == j:
                continue
            if abs(b) > 1e-12:
                allowed_numbers.append(a / b)
            if i < j:
                allowed_numbers.extend((a * b, a + b, abs(a - b)))
    for iid in cited_item_ids:
        allowed_numbers.extend(item_context_nums.get(iid, []))
    for sid in cited_series_ids:
        if sid in series_by_id:
            _collect_numbers_from_mapping(series_by_id[sid], allowed_numbers)
    for hid in cited_hypothesis_ids:
        if hid in hypotheses_by_id:
            _collect_numbers_from_mapping(hypotheses_by_id[hid], allowed_numbers)
    for quote in verified_lit_quotes:
        for _, val in _extract_numeric_tokens(quote):
            allowed_numbers.append(val)
    if zotero_items and cited_zotero_keys:
        for zitem in zotero_items:
            zkey = str(zitem.get("key") or "").strip().casefold()
            if zkey and zkey in cited_zotero_keys:
                for zfield in ("title", "abstract"):
                    ztxt = str(zitem.get(zfield) or "")
                    if ztxt:
                        for _, val in _extract_numeric_tokens(ztxt):
                            allowed_numbers.append(val)
                for znote in zitem.get("notes") or ():
                    if isinstance(znote, str) and znote:
                        for _, val in _extract_numeric_tokens(znote):
                            allowed_numbers.append(val)

    numeric_target = "\n".join(
        [
            proposal.statement,
            proposal.mechanism,
        ]
    )
    approx_tokens = {m.group(1) for m in _APPROX_NUM_RE.finditer(numeric_target)}
    ungrounded_nums: list[str] = []
    for num_str, val in _extract_numeric_tokens(numeric_target):
        tol = _rounding_tolerance(num_str)
        rel_tol = 0.03 if num_str in approx_tokens else 1e-9
        if not any(abs(val - a) <= max(tol, rel_tol * abs(a)) + 1e-9 * max(1.0, abs(a)) for a in allowed_numbers):
            ungrounded_nums.append(num_str)
    if ungrounded_nums:
        reasons.append(f"ungrounded_numbers: {', '.join(_dedup_preserve(ungrounded_nums))}")

    if student_blind:
        leaked = _find_leaked_paths(all_prose)
        for anchor in proposal.literature_anchors:
            for val in anchor.values():
                if isinstance(val, str):
                    leaked.extend(_find_leaked_paths(val))
        leaked = _dedup_preserve(leaked)
        if leaked:
            reasons.append(f"leaked_paths: {', '.join(leaked)}")

    return reasons


def _build_discovery_repair_prompt(
    user_payload: str,
    rejected: list[HypothesisProposal],
    needed: int,
) -> str:
    rej_rows = [
        {
            "rejected_reason": p.rejected_reason,
            "statement": p.statement,
            "mechanism": p.mechanism,
            "supporting_eln_ids": p.supporting_eln_ids,
            "literature_anchors": p.literature_anchors,
            "confounders_and_controls": p.confounders_and_controls,
            "predicted_direction_or_range": p.predicted_direction_or_range,
            "falsification_criterion": p.falsification_criterion,
        }
        for p in rejected
    ]
    return (
        f"{user_payload}\n\n"
        f"REPAIR REQUIRED: {len(rejected)} candidate proposal(s) failed post-generation verification. "
        f"Return up to {needed} repaired proposal(s) fixing ONLY the listed violations:\n"
        f"{json.dumps(rej_rows, ensure_ascii=False)}\n\n"
        "Repair rules:\n"
        "- For unverified_literature_quote: copy an exact verbatim substring from the corresponding entry in `literature`.\n"
        "- For ungrounded_numbers: add the missing [eln:item/...], [eln:value/...], [eln:series/...], or [eln:hypothesis/...] "
        "to `supporting_eln_ids`, replace mental arithmetic with exact values from `evidence`/`derived`/`clusters`/`literature`, "
        "or move interpolated forecast bands solely into `predicted_direction_or_range`.\n"
        "- For uncontrolled_confounders: explicitly address every listed missing factor in `confounders_and_controls` using the factor name itself (such as `material`, `unit_domain`, `substrate`, `underlayer`, `indentation_load`, `sputter_mode`, `thickness_definition`, `anneal_temperature`). Note that citing `[eln:series/<id>]` implicates mismatch factors across all completed specimens in that series, so either control those factors explicitly or cite only the relevant individual `[eln:item/<id>]` records.\n"
        "- For false_contradiction: never describe not_comparable records or deviations from a recipe target as a conflict/discrepancy/contradiction."
    )


def run_discovery_v2(
    project_id: int,
    llm: LLMProtocol,
    gateway: ElnGateway,
    zotero: ZoteroGateway | None,
    ontology: Ontology,
    target_prompt: str | None = None,
    max_proposals: int = 3,
    guarded: bool = True,
    student_blind: bool = False,
    seed: int | None = None,
    enable_stage2_parser: bool = False,
) -> DiscoveryV2Result:
    limit = max(0, int(max_proposals))
    project = gateway.harvest_project(project_id)

    evidence, known_refs, context_attrs_by_item, stage2_usage = _harvest_evidence_and_context(
        [project],
        gateway,
        ontology,
        llm=llm if enable_stage2_parser else None,
        seed=seed,
    )
    pairs = _compute_pairs(evidence, ontology)
    derived = _compute_derived(evidence, ontology)
    derived.extend(_compute_process_and_stack_derived([project], evidence, ontology))
    clusters = _build_clusters(evidence, ontology)
    ref_to_item_id = _build_ref_to_item_id(project, evidence)
    series_summary, series_by_id = _summarize_series(project.series, known_refs)
    hypotheses_summary, hypotheses_by_id = _summarize_hypotheses(project.hypotheses, known_refs)
    item_notes, item_context_nums = _summarize_item_notes(
        project.items,
        project.values_by_item,
        ontology,
        known_refs,
        context_attrs_by_item=context_attrs_by_item,
    )
    zotero_items, zotero_corpus = _fetch_zotero_evidence(project, evidence, target_prompt, zotero, known_refs)

    if limit == 0:
        return DiscoveryV2Result(
            project_id=int(project_id),
            proposals=[],
            rejected_proposals=[],
            clusters_scanned=len(clusters),
            series_scanned=len(project.series),
            hypotheses_scanned=len(project.hypotheses),
            usage=list(stage2_usage),
        )

    system_prompt = _load_prompt_template()
    user_payload = _build_discovery_payload(
        project=project,
        target_prompt=target_prompt,
        max_proposals=limit,
        student_blind=student_blind,
        known_refs=known_refs,
        clusters=clusters,
        evidence=evidence,
        pairs=pairs,
        derived=derived,
        series_summary=series_summary,
        hypotheses_summary=hypotheses_summary,
        item_notes=item_notes,
        zotero_items=zotero_items,
        ontology=ontology,
    )

    raw_response, u1 = llm.complete_json(
        prompt=user_payload,
        schema=_DISCOVERY_SCHEMA,
        system=system_prompt,
        seed=seed,
    )
    usage = [*stage2_usage, u1]
    candidates = _parse_candidate_proposals(raw_response)

    if student_blind:
        candidates = [_scrub_proposal(p) for p in candidates]

    if not guarded:
        return DiscoveryV2Result(
            project_id=int(project_id),
            proposals=candidates[:limit],
            rejected_proposals=[],
            clusters_scanned=len(clusters),
            series_scanned=len(project.series),
            hypotheses_scanned=len(project.hypotheses),
            usage=usage,
        )

    accepted: list[HypothesisProposal] = []
    rejected: list[HypothesisProposal] = []
    audit_kwargs: dict[str, Any] = {
        "known_refs": known_refs,
        "evidence": evidence,
        "pairs": pairs,
        "derived": derived,
        "ref_to_item_id": ref_to_item_id,
        "series_by_id": series_by_id,
        "hypotheses_by_id": hypotheses_by_id,
        "item_context_nums": item_context_nums,
        "zotero_corpus": zotero_corpus,
        "student_blind": student_blind,
        "ontology": ontology,
        "clusters": clusters,
        "target_prompt": target_prompt,
        "project_title": project.project_title,
        "zotero_items": zotero_items,
    }
    for candidate in candidates:
        reasons = _audit_proposal(candidate, **audit_kwargs)
        if reasons:
            rejected.append(replace(candidate, rejected_reason="; ".join(reasons)))
        elif len(accepted) < limit:
            accepted.append(candidate)

    if len(accepted) < limit and rejected:
        repair_prompt = _build_discovery_repair_prompt(user_payload, rejected, limit - len(accepted))
        try:
            raw_repair, u2 = llm.complete_json(
                prompt=repair_prompt,
                schema=_DISCOVERY_SCHEMA,
                system=system_prompt,
                seed=seed,
            )
        except (ValueError, RuntimeError, TimeoutError, OSError, httpx.HTTPError):
            raw_repair = None
            u2 = None
        if raw_repair is not None and u2 is not None:
            usage.append(u2)
            repaired_candidates = _parse_candidate_proposals(raw_repair)
            if student_blind:
                repaired_candidates = [_scrub_proposal(p) for p in repaired_candidates]
            if repaired_candidates:
                remaining_rejected: list[HypothesisProposal] = []
                for cand in repaired_candidates:
                    reasons = _audit_proposal(cand, **audit_kwargs)
                    if reasons:
                        remaining_rejected.append(replace(cand, rejected_reason="; ".join(reasons)))
                    elif len(accepted) < limit:
                        accepted.append(cand)
                rejected = remaining_rejected

    return DiscoveryV2Result(
        project_id=int(project_id),
        proposals=accepted,
        rejected_proposals=rejected,
        clusters_scanned=len(clusters),
        series_scanned=len(project.series),
        hypotheses_scanned=len(project.hypotheses),
        usage=usage,
    )


__all__ = [
    "DiscoveryV2Result",
    "HypothesisProposal",
    "run_discovery_v2",
]
