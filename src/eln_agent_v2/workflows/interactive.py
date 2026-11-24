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

_EXPLICIT_ITEM_TAG_RE = re.compile(r"\[?\beln:item/(\d+)\b\]?", re.IGNORECASE)
_EXPLICIT_SINGLE_ITEM_RE = re.compile(r"\bitem\s*#?\s*(\d+)\b", re.IGNORECASE)
_EXPLICIT_ITEMS_CLAUSE_RE = re.compile(
    r"\bitems\s+(#?\d+(?:\s*[-\u2013\u2014]\s*#?\d+)?(?:\s*(?:,\s*(?:and|vs\.?)|,|and|vs\.?)\s*#?\d+(?:\s*[-\u2013\u2014]\s*#?\d+)?)*)",
    re.IGNORECASE,
)
_ITEM_RANGE_OR_NUM_RE = re.compile(r"#?(\d+)\s*[-\u2013\u2014]\s*#?(\d+)|#?(\d+)")
_CODE_HASH_RE = re.compile(r"#[A-Za-z0-9][A-Za-z0-9_-]*")
_CODE_HYPHEN_RE = re.compile(r"\b[A-Za-z]{1,6}(?:-[A-Za-z0-9]+)+\b")
_CODE_DATE_ALPHA_RE = re.compile(r"\b\d{4,}[A-Za-z][A-Za-z0-9]*\b")
_TITLE_TOKEN_SPLIT_RE = re.compile(r"[\s,;()\[\]:]+")

_BROAD_INTENT_RE = re.compile(
    r"\b(?:"
    r"compar(?:e|ed|es|ing|ison|isons)"
    r"|trends?"
    r"|averag(?:e|ed|es|ing)"
    r"|mean"
    r"|std"
    r"|correlat(?:e|ed|es|ing|ion|ions)"
    r"|slopes?"
    r"|series"
    r"|taguchi"
    r"|across"
    r"|all"
    r"|between"
    r"|versus"
    r"|vs"
    r"|traps?"
    r"|conflict(?:s|ed|ing)?"
    r"|contradict(?:s|ed|ing|ion|ions|ory)?"
    r"|planned"
    r"|unmeasured"
    r"|batch(?:es)?"
    r"|anneal(?:ed|ing|s)?"
    r"|temperatures?"
    r"|pressures?"
    r"|powers?"
    r"|substrates?"
    r"|underlayers?"
    r"|zotero"
    r"|literature"
    r"|papers?"
    r")\b",
    re.IGNORECASE,
)
_SERIES_INTENT_RE = re.compile(r"\b(?:series|taguchi|planned|unmeasured)\b", re.IGNORECASE)
_HYPOTHESIS_INTENT_RE = re.compile(r"\bhypothes(?:is|es)\b", re.IGNORECASE)
_LEX_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/\-]*")
_LEX_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "can",
        "did",
        "do",
        "does",
        "eln",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "item",
        "items",
        "much",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "with",
    }
)
_PLANNED_ROW_STATES = frozenset({"missing", "planned", "pending", "todo", "empty", "untested", "open"})
_COMPLETED_ROW_STATES = frozenset({"completed", "complete", "done", "measured", "finished"})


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


def _coerce_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _item_id_of(item: Mapping[str, Any]) -> int | None:
    raw = item.get("id") if "id" in item else item.get("item_id")
    return _coerce_int(raw)


def _extract_nested_item_ids(value: Any, out: set[int]) -> None:
    if isinstance(value, Mapping):
        iid = _coerce_int(value.get("item_id"))
        if iid is not None and iid > 0:
            out.add(iid)
        for v in value.values():
            if isinstance(v, (Mapping, list)):
                _extract_nested_item_ids(v, out)
    elif isinstance(value, list):
        for elem in value:
            _extract_nested_item_ids(elem, out)


def _extract_series_rows(series_entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    table = series_entry.get("table")
    if isinstance(table, list):
        return [dict(r) for r in table if isinstance(r, Mapping)]
    if isinstance(table, Mapping):
        for key in ("rows", "points", "slots", "entries", "items", "cells"):
            val = table.get(key)
            if isinstance(val, list):
                return [dict(r) for r in val if isinstance(r, Mapping)]
    for key in ("rows", "slots", "points", "cells"):
        val = series_entry.get(key)
        if isinstance(val, list):
            return [dict(r) for r in val if isinstance(r, Mapping)]
    return []


def _extract_series_item_ids(series_entry: Mapping[str, Any]) -> set[int]:
    ids: set[int] = set()
    if isinstance(series_entry.get("item_ids"), list):
        for elem in series_entry["item_ids"]:
            eid = _coerce_int(elem)
            if eid is not None and eid > 0:
                ids.add(eid)
    for row in _extract_series_rows(series_entry):
        _extract_nested_item_ids(row, ids)
    return ids


def _extract_hypothesis_item_ids(hyp: Mapping[str, Any]) -> set[int]:
    ids: set[int] = set()
    scalar = _coerce_int(hyp.get("item_id"))
    if scalar is not None and scalar > 0:
        ids.add(scalar)
    if isinstance(hyp.get("item_ids"), list):
        for elem in hyp["item_ids"]:
            eid = _coerce_int(elem)
            if eid is not None and eid > 0:
                ids.add(eid)
    for key in ("runs", "evidence", "items"):
        entries = hyp.get(key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, Mapping):
                    raw = entry.get("id") if (key == "items" and "id" in entry) else entry.get("item_id")
                    eid = _coerce_int(raw)
                    if eid is not None and eid > 0:
                        ids.add(eid)
    return ids


def _extract_explicit_item_ids(question: str, items_by_id: dict[int, dict[str, Any]]) -> set[int]:
    matched: set[int] = set()
    for pat in (_EXPLICIT_ITEM_TAG_RE, _EXPLICIT_SINGLE_ITEM_RE):
        for m in pat.finditer(question):
            iid = _coerce_int(m.group(1))
            if iid is not None and iid in items_by_id:
                matched.add(iid)

    for cm in _EXPLICIT_ITEMS_CLAUSE_RE.finditer(question):
        for rm in _ITEM_RANGE_OR_NUM_RE.finditer(cm.group(1)):
            if rm.group(1) and rm.group(2):
                start, end = int(rm.group(1)), int(rm.group(2))
                if 0 < end - start <= 20:
                    for iid in range(start, end + 1):
                        if iid in items_by_id:
                            matched.add(iid)
            elif rm.group(3):
                iid = int(rm.group(3))
                if iid in items_by_id:
                    matched.add(iid)

    hash_codes = {m.group(0).casefold() for m in _CODE_HASH_RE.finditer(question)}
    date_codes = {m.group(0).casefold() for m in _CODE_DATE_ALPHA_RE.finditer(question)}
    hyphen_tokens = {m.group(0).casefold() for m in _CODE_HYPHEN_RE.finditer(question)}
    q_low = question.casefold()

    for iid, item in items_by_id.items():
        title = str(item.get("title") or "").strip()
        name = str(item.get("name") or "").strip()
        code = str(item.get("code") or "").strip()
        item_tokens: set[str] = set()
        lead_tokens: set[str] = set()
        for text in (title, name, code):
            if not text:
                continue
            parts = [p.strip(".,!?").casefold() for p in _TITLE_TOKEN_SPLIT_RE.split(text) if p.strip(".,!?")]
            if parts:
                lead_tokens.add(parts[0])
                item_tokens.update(parts)

        if (hash_codes & item_tokens) or (date_codes & item_tokens):
            matched.add(iid)
            continue

        matched_hyphen = False
        for htok in hyphen_tokens:
            if htok in item_tokens and (any(ch.isdigit() for ch in htok) or htok in lead_tokens):
                matched_hyphen = True
                break
        if matched_hyphen:
            matched.add(iid)
            continue

        for full_label in (title, name, code):
            if len(full_label) >= 4:
                pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(full_label)}(?![A-Za-z0-9])", re.IGNORECASE)
                if pat.search(q_low):
                    matched.add(iid)
                    break

    return matched


def _tokenize_lexical(text: str) -> set[str]:
    tokens: set[str] = set()
    for m in _LEX_TOKEN_RE.finditer(text.casefold()):
        raw = m.group(0).strip(".,;:/-")
        if not raw:
            continue
        for part in (raw, *re.split(r"[/\-]+", raw)):
            cleaned = part.strip(".,;:")
            if not cleaned or cleaned in _LEX_STOPWORDS:
                continue
            if len(cleaned) >= 2 or cleaned in {"w", "c", "n"}:
                tokens.add(cleaned)
    return tokens


def _item_lexical_tokens(item: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    head_parts: list[str] = []
    for key in ("title", "name", "material"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            head_parts.append(val)
    raw_tags = item.get("tags")
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            if isinstance(tag, str) and tag.strip():
                head_parts.append(tag)
            elif isinstance(tag, Mapping):
                tname = str(tag.get("name") or tag.get("tag") or "").strip()
                if tname:
                    head_parts.append(tname)

    body_parts: list[str] = []
    for key in ("description", "properties", "notes"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            body_parts.append(val)
        elif isinstance(val, list):
            for elem in val:
                if isinstance(elem, str) and elem.strip():
                    body_parts.append(elem)
                elif isinstance(elem, Mapping):
                    txt = elem.get("text") or elem.get("content") or elem.get("note")
                    if isinstance(txt, str) and txt.strip():
                        body_parts.append(txt)

    return _tokenize_lexical(" ".join(head_parts)), _tokenize_lexical(" ".join(body_parts))


def _expand_parent_and_children(
    seed_ids: set[int],
    items_by_id: dict[int, dict[str, Any]],
    children_by_parent: dict[int, list[int]],
) -> set[int]:
    expanded = set(seed_ids)
    for iid in list(seed_ids):
        item = items_by_id.get(iid)
        if item is not None:
            parent_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            parent_id = _coerce_int(parent_raw)
            if parent_id is not None and parent_id > 0 and parent_id in items_by_id:
                expanded.add(parent_id)
        for child_id in children_by_parent.get(iid, ()):
            if child_id in items_by_id:
                expanded.add(child_id)
    return expanded


def _select_relevant_projects(
    question: str,
    projects: list[HarvestedProject],
    gateway: ElnGateway,
) -> list[HarvestedProject]:
    is_broad = bool(_BROAD_INTENT_RE.search(question))
    wants_series = bool(_SERIES_INTENT_RE.search(question))
    wants_hypotheses = bool(_HYPOTHESIS_INTENT_RE.search(question))
    q_tokens = _tokenize_lexical(question)

    precomputed: list[
        tuple[HarvestedProject, dict[int, dict[str, Any]], dict[int, list[int]], set[int]]
    ] = []
    for proj in projects:
        items_by_id: dict[int, dict[str, Any]] = {}
        children_by_parent: dict[int, list[int]] = {}
        for item in proj.items:
            iid = _item_id_of(item)
            if iid is None:
                continue
            items_by_id[iid] = item
            parent_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            parent_id = _coerce_int(parent_raw)
            if parent_id is not None and parent_id > 0:
                children_by_parent.setdefault(parent_id, []).append(iid)
        explicit_ids = _extract_explicit_item_ids(question, items_by_id)
        precomputed.append((proj, items_by_id, children_by_parent, explicit_ids))

    drop_non_matching_projects = len(projects) > 1 and not is_broad and any(
        bool(explicit_ids) for _, _, _, explicit_ids in precomputed
    )

    selected_projects: list[HarvestedProject] = []
    for proj, items_by_id, children_by_parent, explicit_ids in precomputed:
        if drop_non_matching_projects and not explicit_ids:
            continue
        if len(proj.items) <= 1:
            selected_projects.append(proj)
            continue

        if explicit_ids and not is_broad and len(explicit_ids) <= 4:
            selected_ids = _expand_parent_and_children(explicit_ids, items_by_id, children_by_parent)
            kept_series: list[dict[str, Any]] = []
            kept_hyps = [
                h for h in proj.hypotheses if _extract_hypothesis_item_ids(h) & selected_ids
            ]
        else:
            candidate_ids: set[int] = set(explicit_ids)

            search_fn = getattr(gateway, "search_semantic", None)
            if callable(search_fn):
                try:
                    hits = search_fn(question, project_id=proj.project_id, limit=12)
                except (MCPError, OSError, RuntimeError):
                    hits = []
                for hit in hits:
                    if not isinstance(hit, Mapping):
                        continue
                    hit_type = str(hit.get("type") or hit.get("kind") or "").strip().lower()
                    if hit_type in {"folder", "hypothesis", "series", "file"}:
                        continue
                    hiid = _coerce_int(hit.get("item_id") if "item_id" in hit else hit.get("id"))
                    if hiid is not None and hiid in items_by_id:
                        candidate_ids.add(hiid)

            if q_tokens:
                scored: list[tuple[int, int]] = []
                for iid, item in items_by_id.items():
                    head_toks, body_toks = _item_lexical_tokens(item)
                    score = 2 * len(q_tokens & head_toks) + len(q_tokens & body_toks)
                    if score > 0:
                        scored.append((score, iid))
                scored.sort(key=lambda pair: (-pair[0], pair[1]))
                for _, iid in scored[:12]:
                    candidate_ids.add(iid)

            if wants_series:
                for s in proj.series:
                    candidate_ids.update(_extract_series_item_ids(s) & set(items_by_id))

            if candidate_ids:
                selected_ids = _expand_parent_and_children(candidate_ids, items_by_id, children_by_parent)
            else:
                selected_ids = set(items_by_id)

            kept_series = (
                list(proj.series)
                if wants_series
                else [s for s in proj.series if _extract_series_item_ids(s) & selected_ids]
            )
            kept_hyps = (
                list(proj.hypotheses)
                if wants_hypotheses
                else [h for h in proj.hypotheses if _extract_hypothesis_item_ids(h) & selected_ids]
            )

        kept_items = [it for it in proj.items if _item_id_of(it) in selected_ids]
        kept_values = {iid: vals for iid, vals in proj.values_by_item.items() if iid in selected_ids}
        kept_file_kv = {iid: rows for iid, rows in proj.file_kv.items() if iid in selected_ids}
        selected_projects.append(
            replace(
                proj,
                items=kept_items,
                values_by_item=kept_values,
                series=kept_series,
                hypotheses=kept_hyps,
                file_kv=kept_file_kv,
            )
        )

    return selected_projects


def _cap_pairs_for_prompt(
    pairs: list[PairVerdict],
    evidence: list[EvidenceRecord],
    *,
    max_priority: int = 80,
    max_consistent: int = 40,
) -> list[PairVerdict]:
    ref_to_item = {rec.ref: rec.item_id for rec in evidence}

    def _distinct_first(group: list[PairVerdict]) -> list[PairVerdict]:
        distinct: list[PairVerdict] = []
        same_item: list[PairVerdict] = []
        for p in group:
            ia = ref_to_item.get(p.a_ref)
            ib = ref_to_item.get(p.b_ref)
            if ia is not None and ib is not None and ia != ib:
                distinct.append(p)
            else:
                same_item.append(p)
        return distinct + same_item

    conflicts = [p for p in pairs if p.status == "comparable_conflict"]
    not_comparable = [p for p in pairs if p.status == "not_comparable"]
    consistent = [p for p in pairs if p.status == "comparable_consistent"]
    other = [
        p
        for p in pairs
        if p.status not in {"comparable_conflict", "not_comparable", "comparable_consistent"}
    ]

    priority = (_distinct_first(conflicts) + _distinct_first(not_comparable) + _distinct_first(other))[:max_priority]
    capped_consistent = _distinct_first(consistent)[:max_consistent]
    return priority + capped_consistent


def _series_column_labels(series_entry: Mapping[str, Any]) -> list[str]:
    table = series_entry.get("table") if isinstance(series_entry.get("table"), Mapping) else {}
    raw_cols = table.get("columns") if isinstance(table.get("columns"), list) else series_entry.get("columns")
    if not isinstance(raw_cols, list):
        return []
    labels: list[str] = []
    for idx, col in enumerate(raw_cols, start=1):
        if isinstance(col, Mapping):
            base = str(
                col.get("caption")
                or col.get("label")
                or col.get("entry_label")
                or col.get("title")
                or f"col_{idx}"
            ).strip()
            units = str(col.get("units") or "").strip()
            labels.append(f"{base} [{units}]" if units else base)
        else:
            labels.append(str(col))
    return labels


def _summarize_series_for_payload(
    projects: list[HarvestedProject],
    selected_item_ids: set[int],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for proj in projects:
        for idx, entry in enumerate(proj.series, start=1):
            sid = _coerce_int(entry.get("id") if "id" in entry else entry.get("series_id"))
            ref = f"[eln:series/{sid}]" if sid is not None else f"series_{idx}"
            table = entry.get("table") if isinstance(entry.get("table"), Mapping) else {}
            col_labels = _series_column_labels(entry)
            plan = table.get("plan") if isinstance(table.get("plan"), Mapping) else {}
            raw_factors = plan.get("factors") or entry.get("factors") or []
            factor_labels: dict[int, str] = {}
            if isinstance(raw_factors, list):
                for f in raw_factors:
                    if isinstance(f, Mapping):
                        fid = _coerce_int(f.get("id") if "id" in f else f.get("value_type_id"))
                        flabel = str(f.get("label") or f.get("entry_label") or f.get("title") or "").strip()
                        if fid is not None and flabel:
                            factor_labels[fid] = flabel

            planned_rows: list[dict[str, Any]] = []
            measured_rows: list[dict[str, Any]] = []
            completed_count = 0
            planned_count = 0

            for row in _extract_series_rows(entry):
                iid = _coerce_int(row.get("item_id"))
                state = str(row.get("state") or row.get("status") or "").strip()
                state_low = state.lower()
                is_planned = state_low in _PLANNED_ROW_STATES or (
                    (iid is None or iid <= 0) and state_low not in _COMPLETED_ROW_STATES
                )
                if is_planned:
                    planned_count += 1
                else:
                    completed_count += 1
                    if iid is not None and iid > 0 and iid not in selected_item_ids:
                        continue

                row_vals: dict[str, Any] = {}
                cells = row.get("cells")
                cell_marks = row.get("cell_marks")
                if isinstance(cells, list):
                    for cidx, cell_bucket in enumerate(cells):
                        label = col_labels[cidx] if cidx < len(col_labels) else f"col_{cidx + 1}"
                        extracted_val: Any = None
                        if isinstance(cell_bucket, list) and cell_bucket:
                            vals = [
                                c.get("value")
                                for c in cell_bucket
                                if isinstance(c, Mapping) and c.get("value") is not None
                            ]
                            if len(vals) == 1:
                                extracted_val = vals[0]
                            elif vals:
                                extracted_val = vals
                        elif isinstance(cell_bucket, Mapping) and cell_bucket.get("value") is not None:
                            extracted_val = cell_bucket.get("value")
                        if extracted_val is None and isinstance(cell_marks, list) and cidx < len(cell_marks):
                            mark = cell_marks[cidx]
                            if isinstance(mark, Mapping):
                                if mark.get("planned_value") is not None:
                                    extracted_val = mark["planned_value"]
                                elif mark.get("value") is not None:
                                    extracted_val = mark["value"]
                        if extracted_val is not None:
                            row_vals[label] = extracted_val
                elif isinstance(row.get("levels"), Mapping):
                    for fk, fv in row["levels"].items():
                        fk_int = _coerce_int(fk)
                        lbl = factor_labels.get(fk_int, str(fk)) if fk_int is not None else str(fk)
                        row_vals[lbl] = fv
                else:
                    skip_keys = {"id", "slot_id", "item_id", "state", "status", "title", "origin", "cells", "cell_marks"}
                    for k, v in row.items():
                        if k not in skip_keys and v not in (None, "", [], {}):
                            row_vals[k] = v

                compact_row: dict[str, Any] = {
                    "state": state or ("Planned" if is_planned else "Measured"),
                }
                slot_id = _coerce_int(row.get("slot_id") if "slot_id" in row else row.get("id"))
                if slot_id is not None:
                    compact_row["slot_id"] = slot_id
                if iid is not None and iid > 0:
                    compact_row["item_ref"] = f"[eln:item/{iid}]"
                title = str(row.get("title") or "").strip()
                if title:
                    compact_row["title"] = title
                reason = str(row.get("reason") or "").strip()
                if reason:
                    compact_row["reason"] = reason
                if row_vals:
                    compact_row["values"] = row_vals

                if is_planned:
                    planned_rows.append(compact_row)
                else:
                    measured_rows.append(compact_row)

            remaining_slots = max(0, 40 - len(planned_rows))
            compact_rows = planned_rows[:40] + measured_rows[:remaining_slots]

            summary: dict[str, Any] = {
                "ref": ref,
                "title": str(entry.get("title") or entry.get("name") or table.get("title") or "").strip(),
                "completed_count": completed_count,
                "planned_count": planned_count,
                "rows": compact_rows,
            }
            purpose = str(entry.get("purpose") or entry.get("description") or "").strip()
            if purpose:
                summary["purpose"] = purpose
            status = str(entry.get("status") or table.get("status") or "").strip()
            if status:
                summary["status"] = status
            summaries.append(summary)
    return summaries


def _collect_numbers_recursive(value: Any, out: list[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        num = float(value)
        if math.isfinite(num):
            out.append(num)
        return
    if isinstance(value, str):
        num = _coerce_float(value)
        if num is not None:
            out.append(num)
        return
    if isinstance(value, (list, tuple)):
        for elem in value:
            _collect_numbers_recursive(elem, out)
        return
    if isinstance(value, Mapping):
        for elem in value.values():
            _collect_numbers_recursive(elem, out)


def _extract_series_numbers(series_summaries: list[dict[str, Any]]) -> list[float]:
    nums: list[float] = []
    for summary in series_summaries:
        for count_key in ("completed_count", "planned_count"):
            _collect_numbers_recursive(summary.get(count_key), nums)
        for row in summary.get("rows", ()):
            if not isinstance(row, Mapping):
                continue
            _collect_numbers_recursive(row.get("slot_id"), nums)
            _collect_numbers_recursive(row.get("values"), nums)
            _collect_numbers_recursive(row.get("factor_values"), nums)
            _collect_numbers_recursive(row.get("planned_value"), nums)
    return nums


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

                raw_q = str(
                    v.get("value_type")
                    or v.get("type_title")
                    or v.get("type_name")
                    or v.get("key")
                    or v.get("name")
                    or ""
                ).strip()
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
    series: list[dict[str, Any]] | None = None,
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

    capped_pairs = _cap_pairs_for_prompt(pairs, evidence)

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
            for p in capped_pairs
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
        "series": series or [],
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
    projects = _select_relevant_projects(question, projects, gateway)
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
    selected_item_ids = {
        iid
        for proj in projects
        for item in proj.items
        for iid in (_item_id_of(item),)
        if iid is not None
    }
    series_summary = _summarize_series_for_payload(projects, selected_item_ids)
    series_numbers = _extract_series_numbers(series_summary)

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
        series=series_summary,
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
        extra_allowed_numbers=series_numbers,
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
            extra_allowed_numbers=series_numbers,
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
        extra_allowed_numbers=series_numbers,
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
