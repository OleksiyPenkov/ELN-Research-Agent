from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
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
from eln_agent_v2.reasoning.comparability import (
    _assess_pair,
    _is_xray_mirror_quantity,
    extract_group_key,
    normalize_key,
)
from eln_agent_v2.reasoning.derived_calc import _cluster_comparable, _normalize_record_value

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
_X_TREND_CANDIDATES = (
    "anneal_temperature",
    "indentation_load",
    "coating_thickness",
    "working_pressure",
    "deposition_power",
    "bias_voltage",
    "gas_flow",
)
_DOE_MARGINAL_FACTORS = ("bias_voltage", "gas_flow", "working_pressure", "deposition_power")
_CONDITION_REC_TYPES = frozenset({"PROCESS", "EXP_CONDITION", "CONDITION", "0"})
_HYP_STATUS_LABELS = {0: "Draft", 1: "Approved", 2: "Active", 3: "Submitted", 4: "Accepted", 5: "Abandoned"}
_HYP_OUTCOME_LABELS = {0: "Supported", 1: "Refuted", 2: "Inconclusive"}
_FILE_KV_STACK_SUFFIX_RE = re.compile(r"\s*\((?:stack|layer|sublayer|bilayer|fit|model)\s*#?\s*\d+\)\s*$", re.IGNORECASE)
_FILE_KV_ROUGHNESS_RE = re.compile(r"\broughness$", re.IGNORECASE)
_FILE_KV_DENSITY_RE = re.compile(r"\bdensity$", re.IGNORECASE)
_FILE_KV_PERIOD_RE = re.compile(r"\bperiod$", re.IGNORECASE)
_FILE_KV_THICKNESS_RE = re.compile(r"\bthickness$", re.IGNORECASE)
_REF_ID_RE = re.compile(r"\[(?:eln:(?:item|value|file|series|hypothesis))/(\d+)\]", re.IGNORECASE)
_EXPLICIT_POOL_WORDS_RE = re.compile(r"\b(?:mean|average|sum|total|range|min|max|std)\b", re.IGNORECASE)
_CHILD_INTENT_RE = re.compile(r"\b(?:child|children|sub-?items?|repeats?|linked)\b", re.IGNORECASE)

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
    r"|zotero"
    r"|literature"
    r"|papers?"
    r"|reconcil(?:e|ed|es|ing|iation)"
    r")\b",
    re.IGNORECASE,
)
_COLLECTION_WIDE_RE = re.compile(
    r"\b(?:all|other|remaining|whole\s+project|entire\s+project|planned|unmeasured)\b",
    re.IGNORECASE,
)
_BOUND_CODE_PAREN_RE = re.compile(
    r"([#A-Za-z0-9][A-Za-z0-9_/\-\u2013\u2014]*(?:\s+[A-Za-z0-9_/\-\u2013\u2014]+){0,3})\s*\(\s*(?:[^()]*?\b)?(?:eln:)?items?[/:]?\s*#?\d+[^()]*\)",
    re.IGNORECASE,
)
_BOUND_CODE_INLINE_RE = re.compile(
    r"([#A-Za-z0-9][A-Za-z0-9_/\-\u2013\u2014]*)\s+\[?(?:eln:)?items?[/:]?\s*#?\d+\]?",
    re.IGNORECASE,
)
_PERIOD_COUNT_KEY_RE = re.compile(r"\b(?:periods?|bilayers?|cycles|n_?bilayers?)\b", re.IGNORECASE)
_DESC_BILAYER_COUNT_RE = re.compile(r"(?:\]\s*[x×]\s*(\d{1,3})\b|\bN\s*=\s*(\d{1,3})\b)", re.IGNORECASE)
_ADHESION_KEY_RE = re.compile(r"(?:adhesion|bottom|underlayer)", re.IGNORECASE)
_SUBLAYER_DESC_RE = re.compile(r"\[\s*([A-Za-z0-9]+)\s+(\d+(?:\.\d+)?)\s*(?:Å|Å|A)\s*/\s*([A-Za-z0-9]+)\s+(\d+(?:\.\d+)?)\s*(?:Å|Å|A)\s*\]", re.IGNORECASE)
_TIME_LAYER_KEY_RE = re.compile(r"^time[._]([A-Za-z0-9]+)$", re.IGNORECASE)
_LIT_INTENT_RE = re.compile(r"\b(?:zotero|literature|papers?|published|reconcil(?:e|ed|es|ing|iation))\b", re.IGNORECASE)
_EXCLUDING_CLAUSE_RE = re.compile(r"\b(?:excluding|exclude|except)\b((?:\d\.\d|[^.?!])*)", re.IGNORECASE)
_PLAIN_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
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
    known_refs: set[str] = field(default_factory=set)
    value_to_item: dict[int, int] = field(default_factory=dict)
    file_to_item: dict[int, int] = field(default_factory=dict)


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

    q_unbound = _BOUND_CODE_PAREN_RE.sub(lambda m: " " * len(m.group(1)) + m.group(0)[len(m.group(1)):], question)
    q_unbound = _BOUND_CODE_INLINE_RE.sub(lambda m: " " * len(m.group(1)) + m.group(0)[len(m.group(1)):], q_unbound)
    hash_codes = {m.group(0).casefold() for m in _CODE_HASH_RE.finditer(q_unbound)}
    date_codes = {m.group(0).casefold() for m in _CODE_DATE_ALPHA_RE.finditer(q_unbound)}
    hyphen_tokens = {m.group(0).casefold() for m in _CODE_HYPHEN_RE.finditer(q_unbound)}
    q_low = q_unbound.casefold()

    label_counts: dict[str, int] = {}
    for item in items_by_id.values():
        for lbl_key in ("title", "name", "code"):
            lbl = str(item.get(lbl_key) or "").strip()
            if len(lbl) >= 4:
                k = lbl.casefold()
                label_counts[k] = label_counts.get(k, 0) + 1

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
            if len(full_label) >= 4 and label_counts.get(full_label.casefold(), 0) <= 2:
                pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(full_label)}(?![A-Za-z0-9])", re.IGNORECASE)
                if pat.search(q_low):
                    matched.add(iid)
                    break

    return matched


def _extract_excluded_item_ids(question: str, items_by_id: dict[int, dict[str, Any]]) -> set[int]:
    excluded: set[int] = set()
    for m in _EXCLUDING_CLAUSE_RE.finditer(question):
        excluded.update(_extract_explicit_item_ids(m.group(1), items_by_id))
    return excluded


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


def _item_has_direct_measurements(iid: int, proj: HarvestedProject) -> bool:
    if proj.file_kv.get(iid):
        return True
    for v in proj.values_by_item.get(iid, ()):
        if not isinstance(v, Mapping):
            continue
        rt = str(v.get("rec_type") or "").strip().upper()
        if rt not in _CONDITION_REC_TYPES:
            return True
    return False


def _has_descendant_in_set(
    iid: int,
    target_ids: set[int],
    children_by_parent: dict[int, list[int]],
) -> bool:
    stack = list(children_by_parent.get(iid, ()))
    visited: set[int] = set()
    while stack:
        cid = stack.pop()
        if cid in visited:
            continue
        visited.add(cid)
        if cid in target_ids:
            return True
        stack.extend(children_by_parent.get(cid, ()))
    return False


def _expand_parent_and_children(
    seed_ids: set[int],
    items_by_id: dict[int, dict[str, Any]],
    children_by_parent: dict[int, list[int]],
    *,
    expand_children_for: set[int] | None = None,
) -> set[int]:
    expanded = set(seed_ids)
    for iid in list(seed_ids):
        curr = iid
        visited_up: set[int] = {curr}
        while True:
            item = items_by_id.get(curr)
            if item is None:
                break
            parent_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            parent_id = _coerce_int(parent_raw)
            if parent_id is None or parent_id <= 0 or parent_id not in items_by_id or parent_id in visited_up:
                break
            expanded.add(parent_id)
            visited_up.add(parent_id)
            curr = parent_id

        if expand_children_for is None:
            for child_id in children_by_parent.get(iid, ()):
                if child_id in items_by_id:
                    expanded.add(child_id)
        elif iid in expand_children_for:
            stack = list(children_by_parent.get(iid, ()))
            visited_down: set[int] = set()
            while stack:
                cid = stack.pop()
                if cid in visited_down or cid not in items_by_id:
                    continue
                visited_down.add(cid)
                expanded.add(cid)
                stack.extend(children_by_parent.get(cid, ()))
    return expanded


def _select_relevant_projects(
    question: str,
    projects: list[HarvestedProject],
    gateway: ElnGateway,
) -> list[HarvestedProject]:
    is_broad = bool(_BROAD_INTENT_RE.search(question))
    is_collection_wide = bool(_COLLECTION_WIDE_RE.search(question))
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
        excluded_ids = _extract_excluded_item_ids(question, items_by_id)
        precomputed.append((proj, items_by_id, children_by_parent, explicit_ids - excluded_ids if (explicit_ids - excluded_ids) else explicit_ids))

    drop_non_matching_projects = len(projects) > 1 and (not is_broad or not is_collection_wide) and any(
        bool(explicit_ids) for _, _, _, explicit_ids in precomputed
    )
    wants_children = bool(_CHILD_INTENT_RE.search(question))

    selected_projects: list[HarvestedProject] = []
    for proj, items_by_id, children_by_parent, explicit_ids in precomputed:
        if drop_non_matching_projects and not explicit_ids:
            continue
        if len(proj.items) <= 1:
            selected_projects.append(proj)
            continue

        excluded_ids = _extract_excluded_item_ids(question, items_by_id)
        if explicit_ids and ((not is_broad and len(explicit_ids) <= 4) or (not is_collection_wide and len(explicit_ids) <= 12)):
            expand_children_for = {
                iid
                for iid in explicit_ids
                if (not _item_has_direct_measurements(iid, proj))
                or (wants_children and not _has_descendant_in_set(iid, explicit_ids, children_by_parent))
            }
            selected_ids = _expand_parent_and_children(
                explicit_ids,
                items_by_id,
                children_by_parent,
                expand_children_for=expand_children_for,
            )
            if excluded_ids:
                selected_ids -= excluded_ids
            kept_series: list[dict[str, Any]] = list(proj.series) if wants_series else []
            kept_hyps = (
                list(proj.hypotheses)
                if wants_hypotheses
                else [h for h in proj.hypotheses if _extract_hypothesis_item_ids(h) & selected_ids]
            )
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
                top_k = len(items_by_id) if (is_collection_wide and len(items_by_id) <= 30) else 12
                for _, iid in scored[:top_k]:
                    candidate_ids.add(iid)

            if wants_series:
                for s in proj.series:
                    candidate_ids.update(_extract_series_item_ids(s) & set(items_by_id))

            if wants_hypotheses:
                for h in proj.hypotheses:
                    candidate_ids.update(_extract_hypothesis_item_ids(h) & set(items_by_id))

            if candidate_ids:
                expand_children_for = {
                    iid
                    for iid in candidate_ids
                    if (not _item_has_direct_measurements(iid, proj))
                    or (wants_children and not _has_descendant_in_set(iid, candidate_ids, children_by_parent))
                }
                selected_ids = _expand_parent_and_children(
                    candidate_ids,
                    items_by_id,
                    children_by_parent,
                    expand_children_for=expand_children_for,
                )
            else:
                selected_ids = set(items_by_id)
            if excluded_ids and (selected_ids - excluded_ids):
                selected_ids -= excluded_ids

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

            for p_row in planned_rows:
                p_vals = p_row.get("values") if isinstance(p_row.get("values"), Mapping) else {}
                same_refs: list[str] = []
                if p_vals and measured_rows:
                    for m_row in measured_rows:
                        m_ref = m_row.get("item_ref")
                        m_vals = m_row.get("values") if isinstance(m_row.get("values"), Mapping) else {}
                        if not isinstance(m_ref, str) or not m_vals:
                            continue
                        if any(
                            k in m_vals and m_vals[k] is not None and m_vals[k] == v
                            for k, v in p_vals.items()
                            if v is not None
                        ):
                            if m_ref not in same_refs:
                                same_refs.append(m_ref)
                    if measured_rows[0].get("item_ref") and measured_rows[0]["item_ref"] not in same_refs:
                        same_refs.append(measured_rows[0]["item_ref"])
                if same_refs:
                    p_row["same_factor_item_refs"] = same_refs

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
    inherited_fields: frozenset[str] = frozenset(),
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
                inherited_fields=inherited_fields,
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


def _resolve_file_kv_quantity(raw_key: str, raw_unit: str, ontology: Ontology) -> str | None:
    resolved = ontology.resolve_quantity(raw_key)
    if resolved is not None:
        return resolved
    cleaned = _FILE_KV_STACK_SUFFIX_RE.sub("", raw_key.strip()).strip()
    if not cleaned:
        return None
    resolved = ontology.resolve_quantity(cleaned)
    if resolved is not None:
        return resolved
    if _FILE_KV_ROUGHNESS_RE.search(cleaned):
        return "interface_roughness"
    if _FILE_KV_DENSITY_RE.search(cleaned):
        return "film_density"
    if _FILE_KV_PERIOD_RE.search(cleaned):
        return "multilayer_period"
    if _FILE_KV_THICKNESS_RE.search(cleaned):
        if raw_unit.strip() in {"Å", "\u212b", "A", "angstrom", "angstroms"}:
            return "layer_thickness"
        return ontology.resolve_quantity("coating_thickness")
    return None


def _topological_item_order(items_by_id: dict[int, dict[str, Any]]) -> list[int]:
    depth_cache: dict[int, int] = {}

    def _depth(iid: int) -> int:
        if iid in depth_cache:
            return depth_cache[iid]
        seen: set[int] = set()
        curr: int | None = iid
        d = 0
        while curr is not None and curr in items_by_id and curr not in seen:
            seen.add(curr)
            item = items_by_id[curr]
            p_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            pid = _coerce_int(p_raw)
            if pid is None or pid <= 0 or pid not in items_by_id:
                break
            d += 1
            curr = pid
        depth_cache[iid] = d
        return d

    return sorted(items_by_id, key=lambda iid: (_depth(iid), iid))


def _harvest_evidence_and_context(
    projects: list[HarvestedProject],
    gateway: ElnGateway,
    ontology: Ontology,
    *,
    llm: LLMProtocol | None = None,
    seed: int | None = None,
    enable_context_extraction: bool = True,
) -> tuple[list[EvidenceRecord], set[str], dict[int, list[ExtractedAttribute]], list[UsageRow]]:
    evidence: list[EvidenceRecord] = []
    known_refs: set[str] = set()
    attrs_by_item: dict[int, list[ExtractedAttribute]] = {}
    stage2_usage: list[UsageRow] = []

    for proj in projects:
        items_by_id: dict[int, dict[str, Any]] = {}
        parent_by_item: dict[int, int] = {}
        for item in proj.items:
            raw_id = item.get("id") if "id" in item else item.get("item_id")
            if raw_id is None:
                continue
            iid = int(raw_id)
            items_by_id[iid] = item
            known_refs.add(f"[eln:item/{iid}]")
            p_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            pid = _coerce_int(p_raw)
            if pid is not None and pid > 0:
                parent_by_item[iid] = pid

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

        ordered_iids = _topological_item_order(items_by_id)
        for iid in ordered_iids:
            item = items_by_id[iid]
            item_values = proj.values_by_item.get(iid, [])
            inherited_fields: set[str] = set()
            curr_p = parent_by_item.get(iid)
            visited_anc: set[int] = set()
            while curr_p is not None and curr_p in context_by_item and curr_p not in visited_anc:
                visited_anc.add(curr_p)
                p_top, p_conds, _ = context_by_item[curr_p]
                for tk, tv in p_top.items():
                    if tv is not None:
                        inherited_fields.add(tk)
                inherited_fields.update(p_conds)
                curr_p = parent_by_item.get(curr_p)

            if enable_context_extraction:
                top, conds, item_std, item_attrs, s2_usage = _extract_item_context(
                    item,
                    ontology,
                    llm=llm,
                    selective=True,
                    item_values=item_values,
                    seed=seed,
                    inherited_fields=frozenset(inherited_fields),
                )
            else:
                top = {
                    "substrate": None,
                    "underlayer": None,
                    "sputter_mode": None,
                    "thickness_definition": None,
                }
                conds = {}
                item_std = None
                item_attrs = []
                s2_usage = None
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
                    if num_val is not None:
                        if rec_type.upper() in _CONDITION_REC_TYPES:
                            conds[normalize_key(raw_q)] = (num_val, raw_unit or None)
                        else:
                            measurement_rows.append((v, normalize_key(raw_q), num_val, raw_unit, rec_type))

            context_by_item[iid] = (top, conds, item_std)
            measurement_rows_by_item[iid] = measurement_rows

        for iid in ordered_iids:
            item = items_by_id[iid]
            parent_id = parent_by_item.get(iid)
            parent_item = items_by_id.get(parent_id) if parent_id is not None else None

            top, conds, item_std = context_by_item[iid]
            merged_top = dict(top)
            merged_conds = dict(conds)
            curr_p = parent_id
            visited_merge: set[int] = set()
            while curr_p is not None and curr_p in context_by_item and curr_p not in visited_merge:
                visited_merge.add(curr_p)
                p_top, p_conds, _ = context_by_item[curr_p]
                for k, v in p_top.items():
                    if merged_top[k] is None and v is not None:
                        merged_top[k] = v
                for k, v in p_conds.items():
                    merged_conds.setdefault(k, v)
                curr_p = parent_by_item.get(curr_p)

            measurement_rows = measurement_rows_by_item[iid]
            material = str(item.get("material") or gateway.resolve_material(item, parent_item))
            if material in {"", "unspecified"} and parent_id is not None:
                curr_m = parent_by_item.get(parent_id)
                visited_m: set[int] = {parent_id}
                while curr_m is not None and curr_m not in visited_m:
                    visited_m.add(curr_m)
                    anc_item = items_by_id.get(curr_m)
                    if anc_item is None:
                        break
                    cand_m = str(anc_item.get("material") or gateway.resolve_material(anc_item, None))
                    if cand_m and cand_m != "unspecified":
                        material = cand_m
                        break
                    curr_m = parent_by_item.get(curr_m)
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
                raw_u = str(frow.get("units") or frow.get("unit") or "").strip()
                q_canon = _resolve_file_kv_quantity(raw_k, raw_u, ontology) if raw_k else None
                if q_canon is None or ontology.quantities[q_canon].role != "measurement":
                    continue
                num_val = _coerce_float(frow.get("value"))
                if num_val is None:
                    continue
                unit = raw_u or ontology.canonical_unit(q_canon)
                ref = f"[eln:file/{int(fid)}]" if fid is not None else f"[eln:item/{iid}]"
                known_refs.add(ref)
                file_desc = f"{desc} [{raw_k}]".strip() if raw_k else desc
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
                        description=file_desc,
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


def _share_lineage(ia: int, ib: int, parent_by_item: Mapping[int, int]) -> bool:
    for start, target in ((ia, ib), (ib, ia)):
        curr: int | None = start
        visited: set[int] = set()
        while curr is not None and curr not in visited:
            visited.add(curr)
            pid = parent_by_item.get(curr)
            if pid is None or pid <= 0:
                break
            if pid == target:
                return True
            curr = pid
    return False


def _compute_pairs(
    evidence: list[EvidenceRecord],
    ontology: Ontology,
    *,
    parent_by_item: Mapping[int, int] | None = None,
    explicit_item_ids: set[int] | None = None,
) -> list[PairVerdict]:
    pairs: list[PairVerdict] = []
    n = len(evidence)
    for i in range(n):
        qa = ontology.resolve_quantity(evidence[i].quantity_key) or normalize_key(evidence[i].quantity_key)
        for j in range(i + 1, n):
            if evidence[i].item_id == evidence[j].item_id:
                continue
            if parent_by_item and _share_lineage(evidence[i].item_id, evidence[j].item_id, parent_by_item):
                if not (
                    explicit_item_ids
                    and evidence[i].item_id in explicit_item_ids
                    and evidence[j].item_id in explicit_item_ids
                ):
                    continue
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
    for q_key, recs in by_quantity.items():
        min_m: DerivedMetric | None = None
        max_m: DerivedMetric | None = None
        for op in ("mean", "min", "max", "std", "delta", "ratio"):
            try:
                computed = DerivedCalc.compute(op, recs, ontology)
            except ValueError:
                continue
            derived.extend(computed)
            if op == "min" and computed:
                min_m = computed[0]
            elif op == "max" and computed:
                max_m = computed[0]
        if (
            min_m is not None
            and max_m is not None
            and len(min_m.input_refs) >= 2
            and min_m.input_refs == max_m.input_refs
        ):
            derived.append(
                DerivedMetric(
                    op="range",
                    quantity_key=min_m.quantity_key,
                    input_refs=min_m.input_refs,
                    value=max_m.value - min_m.value,
                    unit=min_m.unit,
                    skipped_incompatible_refs=min_m.skipped_incompatible_refs,
                    group_key=None,
                )
            )

        try:
            grouped = DerivedCalc.compute("group_by", recs, ontology)
        except ValueError:
            grouped = []
        if len(grouped) > 1:
            derived.extend(grouped)

        for x_key in _X_TREND_CANDIDATES:
            for op in ("linear_slope", "pearson_r", "delta", "ratio"):
                try:
                    derived.extend(DerivedCalc.compute(op, recs, ontology, x_condition=x_key))
                except ValueError:
                    continue
            if len(recs) >= 4:
                for g_key in _X_TREND_CANDIDATES:
                    if g_key == x_key:
                        continue
                    g_levels = {
                        extract_group_key(r, g_key, ontology)
                        for r in recs
                        if extract_group_key(r, g_key, ontology) is not None
                    }
                    if len(g_levels) >= 2:
                        try:
                            derived.extend(
                                DerivedCalc.compute("delta", recs, ontology, x_condition=x_key, group_by=g_key)
                            )
                        except ValueError:
                            continue

        if 2 <= len(recs) <= 12:
            ul_states = {extract_group_key(r, "underlayer", ontology) for r in recs}
            if len(ul_states) >= 2 and None in ul_states:
                indexed_ul = list(enumerate(recs))
                ul_clusters = _cluster_comparable(
                    indexed_ul,
                    ontology,
                    ignore_factors=frozenset({"underlayer"}),
                )
                for cluster in ul_clusters:
                    with_ul = [r for _, r in cluster if extract_group_key(r, "underlayer", ontology) is not None]
                    bare = [r for _, r in cluster if extract_group_key(r, "underlayer", ontology) is None]
                    if with_ul and bare:
                        try:
                            norm_w = [_normalize_record_value(r, ontology) for r in with_ul]
                            norm_b = [_normalize_record_value(r, ontology) for r in bare]
                        except ValueError:
                            continue
                        mean_w = sum(v for _, v, _ in norm_w) / len(norm_w)
                        mean_b = sum(v for _, v, _ in norm_b) / len(norm_b)
                        refs = tuple(r.ref for r in bare + with_ul)
                        y_unit = norm_w[0][2]
                        derived.append(
                            DerivedMetric(
                                op="delta",
                                quantity_key=q_key,
                                input_refs=refs,
                                value=mean_w - mean_b,
                                unit=y_unit,
                                skipped_incompatible_refs=(),
                                group_key="underlayer_comparison",
                            )
                        )
                        if mean_b != 0.0:
                            derived.append(
                                DerivedMetric(
                                    op="ratio",
                                    quantity_key=q_key,
                                    input_refs=refs,
                                    value=mean_w / mean_b,
                                    unit="",
                                    skipped_incompatible_refs=(),
                                    group_key="underlayer_comparison",
                                )
                            )

        by_item: dict[int, list[EvidenceRecord]] = {}
        for rec in recs:
            if rec.source_kind.upper() != "FILE_KV":
                by_item.setdefault(rec.item_id, []).append(rec)
        item_mean_recs: list[tuple[int, float, str, tuple[str, ...]]] = []
        for iid, irecs in sorted(by_item.items()):
            if len(irecs) >= 2:
                try:
                    imeans = DerivedCalc.compute("mean", irecs, ontology)
                except ValueError:
                    imeans = []
                for im in imeans:
                    derived.append(replace(im, group_key=f"item_{iid}"))
                    item_mean_recs.append((iid, im.value, im.unit, im.input_refs))
        if len(item_mean_recs) >= 2 and len(item_mean_recs) <= 6:
            for a_idx in range(len(item_mean_recs)):
                ia, va, ua, refsa = item_mean_recs[a_idx]
                for b_idx in range(a_idx + 1, len(item_mean_recs)):
                    ib, vb, ub, refsb = item_mean_recs[b_idx]
                    if ua == ub:
                        derived.append(
                            DerivedMetric(
                                op="delta",
                                quantity_key=q_key,
                                input_refs=refsa + refsb,
                                value=vb - va,
                                unit=ua,
                                skipped_incompatible_refs=(),
                                group_key=f"item_means_{ia}_vs_{ib}",
                            )
                        )

        if len(recs) >= 4:
            active_factors: list[str] = []
            for ck in _DOE_MARGINAL_FACTORS:
                lvls = {
                    extract_group_key(r, ck, ontology)
                    for r in recs
                    if extract_group_key(r, ck, ontology) is not None
                }
                if 2 <= len(lvls) <= 8:
                    active_factors.append(ck)
            if len(active_factors) >= 2:
                ignore_doe = frozenset(active_factors)
                for ck in active_factors:
                    by_lvl: dict[str, list[tuple[int, EvidenceRecord]]] = {}
                    for idx_r, r in enumerate(recs):
                        lvl = extract_group_key(r, ck, ontology)
                        if lvl is not None:
                            by_lvl.setdefault(lvl, []).append((idx_r, r))
                    for lvl, lvl_items in sorted(by_lvl.items()):
                        clusters = _cluster_comparable(lvl_items, ontology, ignore_factors=ignore_doe)
                        primary = min(clusters, key=lambda c: (-len(c), c[0][0]))
                        if len(primary) < 2:
                            continue
                        try:
                            norm_vals = [_normalize_record_value(r, ontology) for _, r in primary]
                        except ValueError:
                            continue
                        mean_val = sum(v for _, v, _ in norm_vals) / len(norm_vals)
                        p_indices = {idx_p for idx_p, _ in primary}
                        skipped = tuple(
                            r.ref for idx_s, r in enumerate(recs) if idx_s not in p_indices
                        )
                        derived.append(
                            DerivedMetric(
                                op="mean",
                                quantity_key=q_key,
                                input_refs=tuple(r.ref for _, r in primary),
                                value=mean_val,
                                unit=norm_vals[0][2],
                                skipped_incompatible_refs=skipped,
                                group_key=f"marginal_{ck}={lvl}",
                            )
                        )

    return derived


def _extract_zotero_fulltext_excerpt(fulltext: str, question: str, max_chars: int = 1500) -> str:
    text = fulltext.strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    q_tokens = sorted(t for t in _tokenize_lexical(question) if len(t) >= 3)
    formula_tokens = [
        t for t in q_tokens
        if "/" in t or (any(c.isalpha() for c in t) and any(c.isdigit() for c in t))
    ]
    slash_tokens = [t for t in formula_tokens if "/" in t]
    low = text.casefold()
    q_low = question.casefold()
    phys_markers = (
        "gpa",
        "mpa",
        "nm",
        "roughness",
        "stress",
        "adhesion",
        "delaminat",
        "buffer",
        "sublayer",
        "reflectivity",
    )
    active_markers = [m for m in phys_markers if m in q_low]
    unit_num_re = re.compile(r"\d+(?:\.\d+)?\s*(?:%|gpa|mpa|nm|å|a)\b", re.IGNORECASE)

    max_start = max(0, len(text) - max_chars)
    starts = list(range(0, max_start + 1, 250))
    if max_start not in starts:
        starts.append(max_start)

    best_score = -1
    best_start = 0
    for start in starts:
        win_raw = text[start : start + max_chars]
        win_low = low[start : start + max_chars]
        score = 0
        for tok in q_tokens:
            if tok in win_low:
                score += min(len(tok), 8)
        for ftok in formula_tokens:
            if ftok in win_low:
                score += 18
        for marker in active_markers:
            if marker in win_low:
                score += 3
        if unit_num_re.search(win_raw):
            score += 2
        if score > best_score:
            best_score = score
            best_start = start

    if best_score <= 0:
        return text[: max_chars - 3].rstrip() + "..."
    end = min(len(text), best_start + max_chars)
    prefix = "..." if best_start > 0 else ""
    suffix = "..." if end < len(text) else ""
    primary_excerpt = f"{prefix}{text[best_start:end].strip()}{suffix}"
    first_low = low[best_start:end]
    missing_slash = [st for st in slash_tokens if st not in first_low and st in low]
    if missing_slash:
        sec_len = min(900, max_chars)
        sec_max = max(0, len(text) - sec_len)
        sec_starts = list(range(0, sec_max + 1, 250))
        if sec_max not in sec_starts:
            sec_starts.append(sec_max)
        sec_best_score = -1
        sec_best_start = -1
        for s_start in sec_starts:
            if not (s_start + sec_len <= best_start or s_start >= end):
                continue
            s_low = low[s_start : s_start + sec_len]
            if not any(st in s_low for st in missing_slash):
                continue
            s_raw = text[s_start : s_start + sec_len]
            s_score = sum(18 for st in missing_slash if st in s_low) + sum(min(len(t), 8) for t in q_tokens if t in s_low) + (2 if unit_num_re.search(s_raw) else 0)
            if s_score > sec_best_score:
                sec_best_score = s_score
                sec_best_start = s_start
        if sec_best_start >= 0:
            sec_end = min(len(text), sec_best_start + sec_len)
            sec_excerpt = text[sec_best_start:sec_end].strip()
            return f"{primary_excerpt}\n...\n...{sec_excerpt}..."
    return primary_excerpt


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

    wants_lit_detail = bool(_LIT_INTENT_RE.search(question))
    anchors: list[dict[str, Any]] = []
    for idx, hit in enumerate(hits):
        key = hit.get("key") or hit.get("item_key") or hit.get("id")
        if not key:
            continue
        key_str = str(key).strip()
        if not key_str:
            continue
        ref = f"[zotero:{key_str}]"
        known_refs.add(ref)
        abstract = str(hit.get("abstract") or "").strip()
        if len(abstract) > 1200:
            abstract = abstract[:1197].rstrip() + "..."
        anchor: dict[str, Any] = {
            "ref": ref,
            "title": str(hit.get("title") or "").strip(),
            "year": hit.get("year") or hit.get("date"),
            "authors": hit.get("authors") or hit.get("creators") or [],
        }
        if abstract:
            anchor["abstract"] = abstract

        if idx < 5 and (wants_lit_detail or not abstract):
            notes_fn = getattr(zotero, "notes", None)
            if callable(notes_fn):
                try:
                    raw_notes = notes_fn(key_str)
                    note_texts: list[str] = []
                    for nr in raw_notes:
                        if isinstance(nr, Mapping):
                            nt = str(nr.get("note") or nr.get("text") or "").strip()
                        else:
                            nt = str(nr or "").strip()
                        if nt:
                            note_texts.append(nt)
                    if note_texts:
                        joined = " | ".join(note_texts)
                        anchor["notes"] = joined[:700] + ("..." if len(joined) > 700 else "")
                except (MCPError, AttributeError, RuntimeError, OSError):
                    pass
            ft_fn = getattr(zotero, "fulltext", None)
            if callable(ft_fn):
                try:
                    ft_raw = str(ft_fn(key_str) or "")
                    excerpt = _extract_zotero_fulltext_excerpt(ft_raw, question, max_chars=1500)
                    if excerpt:
                        anchor["fulltext_excerpt"] = excerpt
                except (MCPError, AttributeError, RuntimeError, OSError):
                    pass

        anchors.append(anchor)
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


def _render_evidence_table(
    evidence: list[EvidenceRecord],
    ontology: Ontology,
    *,
    max_rows: int = 12,
) -> str:
    if not evidence:
        return "No quantitative ELN evidence records were retrieved."
    lines = [
        "| Ref | Item | Material | Quantity | Value | Unit | Conditions | Source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    shown = evidence[:max_rows]
    for rec in shown:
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
    if len(evidence) > max_rows:
        lines.append("\n*(Additional retrieved records omitted for brevity.)*")
    return "\n".join(lines)


def _render_scope_limitations(
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
    derived: list[DerivedMetric],
    zotero_anchors: list[dict[str, Any]],
    *,
    max_pairs: int = 8,
) -> str:
    bullets: list[str] = []
    if not evidence:
        bullets.append("- No numeric ELN measurement records matched the selected scope.")
    not_comp = [p for p in pairs if p.status == "not_comparable"][:max_pairs]
    for p in not_comp:
        factors = ", ".join(p.mismatch_factors) if p.mismatch_factors else "unspecified factors"
        bullets.append(
            f"- {p.a_ref} and {p.b_ref} are not comparable due to differing {factors}; "
            "they are not treated as a contradiction."
        )
    skipped_any = sorted({r for m in derived for r in m.skipped_incompatible_refs})[:8]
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
    *,
    preferred_item_ids: set[int] | None = None,
    max_records: int = 12,
    max_derived: int = 8,
    max_pairs: int = 8,
) -> str:
    if not evidence:
        return "No quantitative ELN evidence records were found for the requested scope."

    ordered = list(evidence)
    if preferred_item_ids:
        ordered.sort(key=lambda r: (0 if r.item_id in preferred_item_ids else 1))
    shown_evidence = ordered[:max_records]

    sentences: list[str] = []
    for rec in shown_evidence:
        val_txt = f"{rec.value:g} {rec.unit}".strip()
        if rec.tolerance is not None:
            val_txt = f"{rec.value:g} ± {rec.tolerance:g} {rec.unit}".strip()
        cond_txt = _format_conditions(rec)
        sentences.append(
            f"{rec.material} {rec.quantity_key} is {val_txt} ({cond_txt}) {rec.ref} [eln:item/{rec.item_id}]."
        )
    if len(ordered) > max_records:
        sentences.append("(Additional retrieved records omitted for brevity.)")

    summary_ops = [
        m for m in derived if m.op in {"mean", "min", "max", "range", "delta", "linear_slope", "pearson_r"}
    ][:max_derived]
    for metric in summary_ops:
        refs = ", ".join(metric.input_refs[:6])
        if len(metric.input_refs) > 6:
            refs += f", ... ({len(metric.input_refs)} total)"
        val_txt = f"{metric.value:.4g} {metric.unit}".strip() if metric.unit else f"{metric.value:.4g}"
        sentences.append(
            f"Verified {metric.op} for {metric.quantity_key} across {refs} is {val_txt}."
        )

    shown_refs = {rec.ref for rec in shown_evidence}
    scoped_pairs = [p for p in pairs if p.a_ref in shown_refs and p.b_ref in shown_refs]
    if not scoped_pairs:
        scoped_pairs = pairs
    has_not_comparable = any(p.status == "not_comparable" for p in pairs)
    for pair in scoped_pairs[:max_pairs]:
        if pair.status == "comparable_consistent" and pair.numeric_gap is not None:
            sentences.append(
                f"{pair.a_ref} and {pair.b_ref} are comparable and consistent (gap {pair.numeric_gap:.4g})."
            )
        elif pair.status == "comparable_conflict" and pair.numeric_gap is not None:
            if has_not_comparable:
                sentences.append(
                    f"{pair.a_ref} and {pair.b_ref} differ by {pair.numeric_gap:.4g} under matched conditions."
                )
            else:
                sentences.append(
                    f"{pair.a_ref} and {pair.b_ref} show a comparable conflict (gap {pair.numeric_gap:.4g})."
                )
        elif pair.status == "not_comparable":
            factors = ", ".join(pair.mismatch_factors) if pair.mismatch_factors else "context differences"
            sentences.append(
                f"{pair.a_ref} and {pair.b_ref} are not comparable due to {factors}."
            )

    if zotero_anchors:
        z_refs = ", ".join(a["ref"] for a in zotero_anchors[:5])
        sentences.append(f"Related literature anchors: {z_refs}.")

    return " ".join(sentences)


def _assemble_full_markdown(
    direct_answer: str,
    evidence_table_md: str,
    scope_limitations_md: str,
) -> str:
    direct = direct_answer.strip()
    table = evidence_table_md.strip()
    scope = scope_limitations_md.strip()
    if not table and not scope:
        return direct
    parts = [f"## Direct Answer\n\n{direct}"]
    if table:
        parts.append(f"## Evidence Table\n\n{table}")
    if scope:
        parts.append(f"## Scope & Limitations\n\n{scope}")
    return "\n\n".join(parts)


def _build_item_context_rows(
    projects: list[HarvestedProject],
    gateway: Any,
    known_refs: set[str],
    *,
    preferred_item_ids: set[int] | None = None,
    max_items: int = 30,
    max_text_files: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    all_entries: list[tuple[HarvestedProject, dict[str, Any], int]] = []
    val_desc_by_ref: dict[str, str] = {}
    for proj in projects:
        for item in proj.items:
            iid = _item_id_of(item)
            if iid is not None:
                all_entries.append((proj, item, iid))

    if preferred_item_ids:
        all_entries.sort(key=lambda e: (0 if e[2] in preferred_item_ids else 1, e[2]))
    else:
        all_entries.sort(key=lambda e: e[2])

    item_rows: list[dict[str, Any]] = []
    text_files_read = 0
    read_fn = getattr(gateway, "read_text_file", None)

    for proj, item, iid in all_entries[:max_items]:
        entry: dict[str, Any] = {
            "ref": f"[eln:item/{iid}]",
            "title": str(item.get("title") or "").strip(),
            "type": str(item.get("item_type") or item.get("type") or "").strip(),
        }
        parent_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
        parent_id = _coerce_int(parent_raw)
        if parent_id is not None and parent_id > 0:
            entry["parent_ref"] = f"[eln:item/{parent_id}]"

        for key in ("description", "properties", "notes"):
            raw_val = item.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                txt = raw_val.strip()
                entry[key] = txt[:1000] + ("..." if len(txt) > 1000 else "")
            elif isinstance(raw_val, (dict, list)) and raw_val:
                txt = json.dumps(raw_val, ensure_ascii=False)
                entry[key] = txt[:800] + ("..." if len(txt) > 800 else "")

        tags_raw = item.get("tags")
        if isinstance(tags_raw, list) and tags_raw:
            tags_clean = [
                str(t.get("name") or t.get("tag") or "").strip() if isinstance(t, Mapping) else str(t).strip()
                for t in tags_raw
            ]
            tags_clean = [t for t in tags_clean if t]
            if tags_clean:
                entry["tags"] = tags_clean

        raw_vals = proj.values_by_item.get(iid, [])
        if raw_vals:
            val_entries: list[dict[str, Any]] = []
            for v in raw_vals:
                vid = _coerce_int(v.get("id") if "id" in v else v.get("value_id"))
                vref = f"[eln:value/{vid}]" if vid is not None else f"[eln:item/{iid}]"
                vdesc = str(v.get("description") or "").strip()
                if vdesc and vid is not None:
                    val_desc_by_ref[vref] = vdesc
                ve: dict[str, Any] = {
                    "ref": vref,
                    "value_type": str(v.get("type_title") or v.get("value_type") or v.get("key") or "").strip(),
                    "rec_type": str(v.get("rec_type") or "").strip(),
                    "value": v.get("value"),
                    "units": str(v.get("units") or v.get("unit") or "").strip(),
                }
                tol = v.get("tolerance")
                if tol not in (None, 0, 0.0, ""):
                    ve["tolerance"] = tol
                if vdesc:
                    ve["description"] = vdesc
                val_entries.append(ve)
            entry["values"] = val_entries

        raw_files = item.get("files")
        if isinstance(raw_files, list) and raw_files and callable(read_fn):
            docs: list[dict[str, Any]] = []
            for fmeta in raw_files:
                if not isinstance(fmeta, Mapping):
                    continue
                fid = _coerce_int(fmeta.get("id") if "id" in fmeta else fmeta.get("file_id"))
                if fid is None:
                    continue
                fname = str(fmeta.get("full_name") or fmeta.get("filename") or fmeta.get("file_name") or fmeta.get("title") or "").strip()
                ext = str(fmeta.get("extension") or "").strip().lower()
                is_text_doc = ext in {".md", ".txt"} or fname.lower().endswith((".md", ".txt"))
                if is_text_doc and text_files_read < max_text_files:
                    body = read_fn(fid)
                    if body:
                        text_files_read += 1
                        fref = f"[eln:file/{fid}]"
                        known_refs.add(fref)
                        docs.append(
                            {
                                "ref": fref,
                                "filename": fname,
                                "content": body[:2500] + ("..." if len(body) > 2500 else ""),
                            }
                        )
            if docs:
                entry["documents"] = docs

        raw_fkv = proj.file_kv.get(iid, [])
        if raw_fkv:
            fkv_rows: list[dict[str, Any]] = []
            for fr in raw_fkv[:30]:
                if not isinstance(fr, Mapping):
                    continue
                fid = _coerce_int(fr.get("file_id"))
                fref = f"[eln:file/{fid}]" if fid is not None else f"[eln:item/{iid}]"
                known_refs.add(fref)
                fkv_entry: dict[str, Any] = {
                    "ref": fref,
                    "key": str(fr.get("key") or fr.get("name") or "").strip(),
                    "value": fr.get("value"),
                    "units": str(fr.get("units") or fr.get("unit") or "").strip(),
                }
                ftitle = str(fr.get("file_title") or "").strip()
                if ftitle:
                    fkv_entry["file_title"] = ftitle
                fkv_rows.append(fkv_entry)
            if fkv_rows:
                entry["file_key_values"] = fkv_rows

        item_rows.append(entry)

    return item_rows, val_desc_by_ref


def _map_hypothesis_code(raw_val: Any, labels: Mapping[int, str]) -> str:
    if raw_val is None or isinstance(raw_val, bool):
        return ""
    if isinstance(raw_val, int):
        return labels.get(raw_val, str(raw_val))
    txt = str(raw_val).strip()
    if txt.lstrip("-").isdigit():
        return labels.get(int(txt), txt)
    return txt


def _summarize_hypotheses_for_payload(
    projects: list[HarvestedProject],
    known_refs: set[str],
    selected_item_ids: set[int] | None = None,
    *,
    wants_hypotheses: bool = False,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for proj in projects:
        for h in proj.hypotheses:
            hid = _coerce_int(h.get("id") if "id" in h else h.get("hypothesis_id"))
            if hid is None:
                continue
            href = f"[eln:hypothesis/{hid}]"
            known_refs.add(href)
            entry: dict[str, Any] = {
                "ref": href,
                "title": str(h.get("title") or "").strip(),
                "statement": str(h.get("statement") or "").strip(),
            }
            pid = _coerce_int(h.get("parent_id"))
            if pid is not None and pid > 0:
                pref = f"[eln:hypothesis/{pid}]"
                known_refs.add(pref)
                entry["parent_ref"] = pref
            change_txt = str(h.get("change_text") or "").strip()
            if change_txt:
                entry["change_text"] = change_txt
            status_lbl = _map_hypothesis_code(h.get("status"), _HYP_STATUS_LABELS)
            if status_lbl:
                entry["status"] = status_lbl
            outcome_lbl = _map_hypothesis_code(h.get("outcome"), _HYP_OUTCOME_LABELS)
            if outcome_lbl:
                entry["outcome"] = outcome_lbl
            conclusion = str(h.get("conclusion") or "").strip()
            if conclusion:
                entry["conclusion"] = conclusion

            item_refs: list[str] = []
            for iid in sorted(_extract_hypothesis_item_ids(h)):
                if not wants_hypotheses and selected_item_ids is not None and iid not in selected_item_ids:
                    continue
                iref = f"[eln:item/{iid}]"
                known_refs.add(iref)
                item_refs.append(iref)
            if item_refs:
                entry["item_refs"] = item_refs

            ev_rows: list[dict[str, Any]] = []
            raw_ev = h.get("evidence")
            if isinstance(raw_ev, list):
                for ev in raw_ev:
                    if not isinstance(ev, Mapping):
                        continue
                    ev_item: dict[str, Any] = {}
                    eiid = _coerce_int(ev.get("item_id"))
                    if not wants_hypotheses and selected_item_ids is not None and eiid is not None and eiid > 0 and eiid not in selected_item_ids:
                        continue
                    if eiid is not None and eiid > 0:
                        iref = f"[eln:item/{eiid}]"
                        known_refs.add(iref)
                        ev_item["item_ref"] = iref
                    evid = _coerce_int(ev.get("value_id"))
                    if evid is not None and evid > 0:
                        vref = f"[eln:value/{evid}]"
                        known_refs.add(vref)
                        ev_item["value_ref"] = vref
                    snap = ev.get("value_snapshot") if "value_snapshot" in ev else ev.get("snapshot")
                    if snap is not None:
                        ev_item["value_snapshot"] = snap
                    note = str(ev.get("note") or "").strip()
                    if note:
                        ev_item["note"] = note
                    if ev_item:
                        ev_rows.append(ev_item)
            if ev_rows:
                entry["evidence"] = ev_rows
            summaries.append(entry)
    return summaries


def _compute_requested_subset_derived(
    question: str,
    projects: list[HarvestedProject],
    evidence: list[EvidenceRecord],
    ontology: Ontology,
) -> list[DerivedMetric]:
    items_by_id: dict[int, dict[str, Any]] = {}
    for proj in projects:
        for item in proj.items:
            iid = _item_id_of(item)
            if iid is not None:
                items_by_id[iid] = item
    if not items_by_id:
        return []
    explicit_ids = _extract_explicit_item_ids(question, items_by_id)
    excluded_ids = _extract_excluded_item_ids(question, items_by_id)
    included_ids = explicit_ids - excluded_ids
    wants_pool = len(explicit_ids) >= 3 and bool(_EXPLICIT_POOL_WORDS_RE.search(question))
    if len(included_ids) < 2 or (not excluded_ids and not wants_pool):
        return []

    by_quantity: dict[str, list[EvidenceRecord]] = {}
    for rec in evidence:
        if rec.item_id not in included_ids or rec.source_kind.upper() == "FILE_KV":
            continue
        q_key = ontology.resolve_quantity(rec.quantity_key) or normalize_key(rec.quantity_key)
        by_quantity.setdefault(q_key, []).append(rec)

    extras: list[DerivedMetric] = []
    for recs in by_quantity.values():
        if len(recs) < 2:
            continue
        min_metric: DerivedMetric | None = None
        max_metric: DerivedMetric | None = None
        mean_metric: DerivedMetric | None = None
        for op in ("mean", "min", "max", "std", "delta", "ratio"):
            try:
                computed = DerivedCalc.compute(op, recs, ontology)
            except ValueError:
                continue
            for m in computed:
                tagged = replace(m, group_key="requested_subset")
                extras.append(tagged)
                if op == "min":
                    min_metric = tagged
                elif op == "max":
                    max_metric = tagged
                elif op == "mean":
                    mean_metric = tagged
        if min_metric is not None and max_metric is not None and min_metric.input_refs == max_metric.input_refs:
            extras.append(
                DerivedMetric(
                    op="range",
                    quantity_key=min_metric.quantity_key,
                    input_refs=min_metric.input_refs,
                    value=max_metric.value - min_metric.value,
                    unit=min_metric.unit,
                    skipped_incompatible_refs=min_metric.skipped_incompatible_refs,
                    group_key="requested_subset",
                )
            )
        if mean_metric is not None and len(mean_metric.input_refs) >= 2:
            extras.append(
                DerivedMetric(
                    op="sum",
                    quantity_key=mean_metric.quantity_key,
                    input_refs=mean_metric.input_refs,
                    value=mean_metric.value * len(mean_metric.input_refs),
                    unit=mean_metric.unit,
                    skipped_incompatible_refs=mean_metric.skipped_incompatible_refs,
                    group_key="requested_subset",
                )
            )

        if len(included_ids) >= 3 and wants_pool:
            base_n = len(mean_metric.input_refs) if mean_metric is not None else 1
            indexed = list(enumerate(recs))
            for x_key in _X_TREND_CANDIDATES:
                ignore_set = (
                    frozenset({"anneal_temperature", "phase_state"})
                    if x_key == "anneal_temperature"
                    else frozenset({x_key})
                )
                clusters = _cluster_comparable(indexed, ontology, ignore_factors=ignore_set)
                primary = min(clusters, key=lambda c: (-len(c), c[0][0]))
                if len(primary) > base_n and len(primary) >= 3:
                    try:
                        norm_vals = [_normalize_record_value(r, ontology) for _, r in primary]
                    except ValueError:
                        continue
                    ys = [v for _, v, _ in norm_vals]
                    q_k = norm_vals[0][0]
                    y_u = norm_vals[0][2]
                    refs = tuple(r.ref for _, r in primary)
                    p_idx = {idx_p for idx_p, _ in primary}
                    skipped = tuple(r.ref for idx_s, r in indexed if idx_s not in p_idx)
                    gk = f"sweep_over_{x_key}"
                    extras.extend(
                        [
                            DerivedMetric("mean", q_k, refs, sum(ys) / len(ys), y_u, skipped, gk),
                            DerivedMetric("min", q_k, refs, min(ys), y_u, skipped, gk),
                            DerivedMetric("max", q_k, refs, max(ys), y_u, skipped, gk),
                            DerivedMetric("range", q_k, refs, max(ys) - min(ys), y_u, skipped, gk),
                            DerivedMetric("sum", q_k, refs, sum(ys), y_u, skipped, gk),
                        ]
                    )
                    break
    return extras


def _to_angstroms_value(val: float, unit: str) -> float | None:
    u = unit.strip().casefold()
    if u in {"å", "\u212b", "a", "angstrom", "angstroms"} or unit.strip() in {"Å", "\u212b"}:
        return val
    if u in {"nm", "nanometer", "nanometers", "nanometre", "nanometres"}:
        return val * 10.0
    if u in {"um", "\u00b5m", "\u03bcm", "micrometer", "micrometers", "micron", "microns"}:
        return val * 10000.0
    if u in {"m", "meter", "meters", "metre", "metres"}:
        return val * 1e10
    return None


def _compute_process_and_stack_derived(
    projects: list[HarvestedProject],
    evidence: list[EvidenceRecord],
    ontology: Ontology,
) -> list[DerivedMetric]:
    extras: list[DerivedMetric] = []
    ev_by_project: dict[int, list[EvidenceRecord]] = {}
    for proj in projects:
        proj_iids = {_item_id_of(it) for it in proj.items if _item_id_of(it) is not None}
        ev_by_project[proj.project_id] = [rec for rec in evidence if rec.item_id in proj_iids]

    for proj in projects:
        if 2 <= len(proj.items) <= 20:
            proc_groups: dict[tuple[str, str], list[tuple[int, str, float]]] = {}
            for iid in sorted(proj.values_by_item):
                for v in proj.values_by_item[iid]:
                    rt = str(v.get("rec_type") or "").strip().upper()
                    if rt not in _CONDITION_REC_TYPES:
                        continue
                    num_val = _coerce_float(v.get("value"))
                    if num_val is None:
                        continue
                    raw_q = str(v.get("value_type") or v.get("type_title") or v.get("key") or v.get("name") or "").strip()
                    if not raw_q:
                        continue
                    raw_u = str(v.get("units") or v.get("unit") or "").strip()
                    vid = _coerce_int(v.get("id") if "id" in v else v.get("value_id"))
                    vref = f"[eln:value/{vid}]" if vid is not None else f"[eln:item/{iid}]"
                    proc_groups.setdefault((normalize_key(raw_q), raw_u), []).append((iid, vref, num_val))
            for (norm_q, raw_u), rows in proc_groups.items():
                distinct_iids = {r[0] for r in rows}
                if len(distinct_iids) >= 2 and rows[-1][2] != rows[0][2]:
                    extras.append(
                        DerivedMetric(
                            op="delta",
                            quantity_key=norm_q,
                            input_refs=tuple(r[1] for r in rows),
                            value=rows[-1][2] - rows[0][2],
                            unit=raw_u,
                            skipped_incompatible_refs=(),
                            group_key="process_net_change",
                        )
                    )

        proj_ev = ev_by_project.get(proj.project_id, [])
        if not proj_ev:
            continue

        n_candidates: list[int] = []
        n_by_item: dict[int, int] = {}
        adhesion_A_vals: list[float] = []
        target_period_vals: list[tuple[float, str]] = []
        layer_times: list[tuple[str, float, str]] = []
        sublayer_pairs: list[tuple[float, float]] = []

        for item in proj.items:
            iid = _item_id_of(item)
            desc = " ".join(str(item.get(k) or "") for k in ("title", "description", "properties"))
            dm = _DESC_BILAYER_COUNT_RE.search(desc)
            if dm and iid is not None:
                n_val = int(dm.group(1) or dm.group(2))
                if 2 <= n_val <= 500:
                    n_by_item[iid] = n_val
                    n_candidates.append(n_val)
            sm = _SUBLAYER_DESC_RE.search(desc)
            if sm:
                d1 = float(sm.group(2))
                d2 = float(sm.group(4))
                if d1 > 0 and d2 > 0:
                    sublayer_pairs.append((max(d1, d2), min(d1, d2)))

        for iid, vals in proj.values_by_item.items():
            for v in vals:
                raw_q = str(v.get("value_type") or v.get("type_title") or v.get("key") or v.get("name") or "").strip()
                raw_u = str(v.get("units") or v.get("unit") or "").strip()
                num_val = _coerce_float(v.get("value"))
                if num_val is None:
                    continue
                if _PERIOD_COUNT_KEY_RE.search(raw_q):
                    n_int = int(round(num_val))
                    if 2 <= n_int <= 500:
                        n_by_item[iid] = n_int
                        n_candidates.append(n_int)
                if _ADHESION_KEY_RE.search(raw_q) and "time" not in raw_q.casefold():
                    ang = _to_angstroms_value(num_val, raw_u)
                    if ang is not None and 10.0 <= ang <= 1000.0:
                        adhesion_A_vals.append(ang)
                tm = _TIME_LAYER_KEY_RE.match(raw_q)
                if tm and 5.0 <= num_val <= 300.0 and "bottom" not in raw_q.casefold():
                    vid = _coerce_int(v.get("id") if "id" in v else v.get("value_id"))
                    vref = f"[eln:value/{vid}]" if vid is not None else f"[eln:item/{iid}]"
                    layer_times.append((tm.group(1), num_val, vref))

        for rec in proj_ev:
            for ck, (cv, cu) in rec.conditions.items():
                if _PERIOD_COUNT_KEY_RE.search(ck) and isinstance(cv, (int, float)) and not isinstance(cv, bool):
                    n_int = int(round(float(cv)))
                    if 2 <= n_int <= 500:
                        n_by_item.setdefault(rec.item_id, n_int)
                        n_candidates.append(n_int)
            if rec.underlayer:
                ul_m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(Å|Å|A|angstroms?|nm|um|µm|μm)\b", rec.underlayer, re.IGNORECASE)
                if ul_m:
                    ang = _to_angstroms_value(float(ul_m.group(1)), ul_m.group(2))
                    if ang is not None and 10.0 <= ang <= 1000.0:
                        adhesion_A_vals.append(ang)

        default_n = n_candidates[0] if n_candidates else None
        for rec in proj_ev:
            q_canon = ontology.resolve_quantity(rec.quantity_key) or normalize_key(rec.quantity_key)
            if q_canon == "multilayer_period":
                n_val = n_by_item.get(rec.item_id) or default_n
                try:
                    p_ang, _ = ontology.normalize_value("multilayer_period", rec.value, rec.unit)
                except ValueError:
                    p_ang = _to_angstroms_value(rec.value, rec.unit)
                if p_ang is not None and 10.0 <= p_ang <= 300.0:
                    target_period_vals.append((p_ang, rec.ref))
                    if n_val is not None:
                        extras.append(
                            DerivedMetric(
                                op="product",
                                quantity_key="coating_thickness",
                                input_refs=(rec.ref,),
                                value=n_val * p_ang,
                                unit="Å",
                                skipped_incompatible_refs=(),
                                group_key="N_times_period",
                            )
                        )

        step_recs: list[tuple[EvidenceRecord, float]] = []
        for rec in proj_ev:
            q_canon = ontology.resolve_quantity(rec.quantity_key) or normalize_key(rec.quantity_key)
            if q_canon == "coating_thickness":
                ang = _to_angstroms_value(rec.value, rec.unit)
                if ang is not None and ang > 0.0:
                    step_recs.append((rec, ang))

        if step_recs and adhesion_A_vals and default_n is not None and default_n >= 5:
            d_ul_A = adhesion_A_vals[0]
            h_mean = sum(a for _, a in step_recs) / len(step_recs)
            if h_mean > d_ul_A and 10.0 <= (h_mean - d_ul_A) / default_n <= 300.0:
                corr_period = (h_mean - d_ul_A) / default_n
                refs = tuple(r.ref for r, _ in step_recs)
                extras.append(
                    DerivedMetric(
                        op="ratio",
                        quantity_key="multilayer_period",
                        input_refs=refs,
                        value=corr_period,
                        unit="Å",
                        skipped_incompatible_refs=(),
                        group_key="adhesion_subtracted_period",
                    )
                )
                for r_step, h_i in step_recs:
                    if h_i > d_ul_A:
                        extras.append(
                            DerivedMetric(
                                op="ratio",
                                quantity_key="multilayer_period",
                                input_refs=(r_step.ref,),
                                value=(h_i - d_ul_A) / default_n,
                                unit="Å",
                                skipped_incompatible_refs=(),
                                group_key="adhesion_subtracted_period",
                            )
                        )
                if target_period_vals and corr_period > 0.0:
                    t_ang, t_ref = target_period_vals[0]
                    rescale = t_ang / corr_period
                    extras.append(
                        DerivedMetric(
                            op="ratio",
                            quantity_key="multilayer_period",
                            input_refs=(*refs, t_ref),
                            value=rescale,
                            unit="",
                            skipped_incompatible_refs=(),
                            group_key="period_rescale_factor",
                        )
                    )
                    for _, t_val, t_vref in layer_times:
                        extras.append(
                            DerivedMetric(
                                op="product",
                                quantity_key="layer_time",
                                input_refs=(t_vref,),
                                value=t_val * rescale,
                                unit="s",
                                skipped_incompatible_refs=(),
                                group_key="uniform_rescaled_layer_time",
                            )
                        )
                    if sublayer_pairs:
                        d_major, d_minor = sublayer_pairs[0]
                        if abs((d_major + d_minor) - t_ang) <= 0.5 and corr_period > d_minor:
                            for _, t_val, t_vref in layer_times:
                                extras.append(
                                    DerivedMetric(
                                        op="product",
                                        quantity_key="layer_time",
                                        input_refs=(t_vref,),
                                        value=t_val * (t_ang - d_minor) / (corr_period - d_minor),
                                        unit="s",
                                        skipped_incompatible_refs=(),
                                        group_key="major_sublayer_adjusted_time",
                                    )
                                )
    return extras


def _collect_prose_numbers(
    question: str,
    item_rows: list[dict[str, Any]],
    projects: list[HarvestedProject],
    zotero_anchors: list[dict[str, Any]],
    series_numbers: list[float],
    *,
    hypotheses: list[dict[str, Any]] | None = None,
    known_refs: set[str] | None = None,
) -> list[float]:
    nums: list[float] = list(series_numbers)

    def _scan_text(text: Any) -> None:
        if isinstance(text, (int, float)) and not isinstance(text, bool):
            f = float(text)
            if math.isfinite(f):
                nums.append(f)
            return
        if not isinstance(text, str) or not text:
            return
        normalized = text.replace("\u2212", "-")
        for m in _PLAIN_NUM_RE.finditer(normalized):
            try:
                f = float(m.group(0))
            except ValueError:
                continue
            if math.isfinite(f):
                nums.append(f)
                if f < 0 and m.start() > 0 and normalized[m.start() - 1].isalnum():
                    nums.append(abs(f))

    _scan_text(question)
    if known_refs:
        for ref in known_refs:
            m = _REF_ID_RE.search(ref)
            if m:
                nums.append(float(int(m.group(1))))
    for h in hypotheses or ():
        for key in ("title", "statement", "change_text", "conclusion"):
            _scan_text(h.get(key))
        for ev in h.get("evidence") or ():
            if isinstance(ev, Mapping):
                _scan_text(ev.get("value_snapshot"))
                _scan_text(ev.get("note"))
    for row in item_rows:
        for key in ("title", "description", "properties", "notes"):
            _scan_text(row.get(key))
        for tag in row.get("tags") or ():
            _scan_text(tag)
        for v in row.get("values") or ():
            if isinstance(v, Mapping):
                _scan_text(v.get("value"))
                _scan_text(v.get("tolerance"))
                _scan_text(v.get("description"))
        for doc in row.get("documents") or ():
            if isinstance(doc, Mapping):
                _scan_text(doc.get("filename"))
                _scan_text(doc.get("content"))
        for fk in row.get("file_key_values") or ():
            if isinstance(fk, Mapping):
                _scan_text(fk.get("value"))

    for proj in projects:
        nums.append(float(proj.project_id))
        for item in proj.items:
            iid = _item_id_of(item)
            if iid is not None:
                nums.append(float(iid))
            for key in ("title", "description", "properties", "notes"):
                _scan_text(item.get(key))
            if iid is not None:
                for v in proj.values_by_item.get(iid, []):
                    if isinstance(v, Mapping):
                        _scan_text(v.get("value"))
                        _scan_text(v.get("tolerance"))
                        _scan_text(v.get("description"))
        for frows in proj.file_kv.values():
            for fr in frows:
                if isinstance(fr, Mapping):
                    _scan_text(fr.get("value"))
                    _scan_text(fr.get("tolerance"))
                    _scan_text(fr.get("description"))

    for anch in zotero_anchors:
        for key in ("title", "year", "abstract", "notes", "fulltext_excerpt"):
            _scan_text(anch.get(key))

    return nums


def _extract_question_numbers(question: str) -> list[float]:
    nums: list[float] = []
    q_norm = question.replace("\u2212", "-")
    has_ang = bool(re.search(r"(?:Å|\u212b|\bangstroms?\b|\b\d+(?:\.\d+)?\s*A\b)", question))
    has_nm = bool(re.search(r"\bnm\b|\bnanomet(?:er|re)s?\b", question, re.IGNORECASE))
    for m in _PLAIN_NUM_RE.finditer(q_norm):
        try:
            f = float(m.group(0))
        except ValueError:
            continue
        if not math.isfinite(f):
            continue
        nums.append(f)
        if has_ang:
            nums.append(f / 10.0)
        if has_nm:
            nums.append(f * 10.0)
    return nums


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
    items: list[dict[str, Any]] | None = None,
    val_desc_by_ref: dict[str, str] | None = None,
    hypotheses: list[dict[str, Any]] | None = None,
) -> str:
    ev_rows: list[dict[str, Any]] = []
    desc_map = val_desc_by_ref or {}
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
        vdesc = desc_map.get(rec.ref)
        if vdesc:
            row["value_description"] = vdesc
        resolved = ontology.resolve_quantity(rec.quantity_key)
        if resolved is not None:
            default_sub = ontology.default_substrate_for(resolved)
            if default_sub and not (rec.substrate or "").strip():
                row["effective_substrate"] = default_sub
                row["domain_note"] = (
                    f"Omitted substrate defaults to {default_sub!r} under active site profile {ontology.site_profile!r}; "
                    "simulation design-header placeholders do not override an omitted log substrate."
                )
            try:
                nv, nu = ontology.normalize_value(resolved, rec.value, rec.unit)
                row["normalized_value"] = nv
                row["normalized_unit"] = nu
            except ValueError:
                pass
        ev_rows.append(row)

    capped_pairs = _cap_pairs_for_prompt(pairs, evidence)

    disambig_corpus = "\n".join(
        [
            question,
            *(str(it.get("title") or "") + " " + str(it.get("description") or "") for it in (items or [])),
            *(str(rec.description or "") for rec in evidence),
        ]
    )
    symbol_notes = ontology.symbol_disambiguation_notes(disambig_corpus)

    payload: dict[str, Any] = {
        "question": question,
        "site_profile": ontology.site_profile,
        "student_blind": student_blind,
        "known_refs": sorted(known_refs),
        "items": items or [],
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
        "hypotheses": hypotheses or [],
        "literature": zotero_anchors,
    }
    if symbol_notes:
        payload["symbol_disambiguation"] = symbol_notes
    return json.dumps(payload, ensure_ascii=False)


def _extract_sections(payload: dict[str, Any]) -> tuple[str, str, str]:
    direct = str(payload.get("direct_answer") or "").strip()
    table = str(payload.get("evidence_table_md") or "").strip()
    scope = str(payload.get("scope_limitations_md") or "").strip()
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
        "Make a minimal targeted edit to the JSON response that fixes ONLY the listed violations "
        "while preserving all verified values, citations, and conclusions. "
        "If ungrounded_numbers is non-empty, remove those exact tokens or replace them only with exact values from evidence, items, or derived."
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
    enable_context_extraction: bool = True,
    enable_comparability_gate: bool = True,
    enable_derived_calc: bool = True,
) -> InteractiveV2Result:
    projects = gateway.harvest_projects(project_id=project_id)
    projects = _select_relevant_projects(question, projects, gateway)
    all_items_by_id = {
        iid: item
        for proj in projects
        for item in proj.items
        for iid in (_item_id_of(item),)
        if iid is not None
    }
    explicit_item_ids = _extract_explicit_item_ids(question, all_items_by_id)
    parent_by_item: dict[int, int] = {}
    for iid, item in all_items_by_id.items():
        p_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
        pid = _coerce_int(p_raw)
        if pid is not None and pid > 0:
            parent_by_item[iid] = pid

    evidence, known_refs, _, stage2_usage = _harvest_evidence_and_context(
        projects,
        gateway,
        ontology,
        llm=llm if (enable_context_extraction and enable_stage2_parser) else None,
        seed=seed,
        enable_context_extraction=enable_context_extraction,
    )
    zotero_anchors = _fetch_zotero_anchors(question, zotero, known_refs)
    if enable_comparability_gate:
        pairs = _compute_pairs(
            evidence,
            ontology,
            parent_by_item=parent_by_item,
            explicit_item_ids=explicit_item_ids,
        )
    else:
        pairs = []
    if enable_derived_calc:
        derived = _compute_derived(evidence, ontology)
        derived.extend(_compute_requested_subset_derived(question, projects, evidence, ontology))
        derived.extend(_compute_process_and_stack_derived(projects, evidence, ontology))
    else:
        derived = []
    selected_item_ids = set(all_items_by_id)
    series_summary = _summarize_series_for_payload(projects, selected_item_ids)
    series_numbers = _extract_series_numbers(series_summary)
    hypotheses_summary = _summarize_hypotheses_for_payload(
        projects,
        known_refs,
        selected_item_ids=selected_item_ids,
        wants_hypotheses=bool(_HYPOTHESIS_INTENT_RE.search(question)),
    )
    item_rows, val_desc_by_ref = _build_item_context_rows(
        projects,
        gateway,
        known_refs,
        preferred_item_ids=explicit_item_ids,
    )
    value_to_item: dict[int, int] = {}
    file_to_item: dict[int, int] = {}
    for proj in projects:
        for iid, vals in proj.values_by_item.items():
            for v in vals:
                vid = _coerce_int(v.get("id") if "id" in v else v.get("value_id"))
                if vid is not None:
                    value_to_item.setdefault(vid, iid)
        for iid, frows in proj.file_kv.items():
            for fr in frows:
                fid = _coerce_int(fr.get("file_id"))
                if fid is not None:
                    file_to_item.setdefault(fid, iid)
        for item in proj.items:
            iid = _item_id_of(item)
            if iid is None:
                continue
            for fmeta in item.get("files") or ():
                if isinstance(fmeta, Mapping):
                    fid = _coerce_int(fmeta.get("id") if "id" in fmeta else fmeta.get("file_id"))
                    if fid is not None:
                        file_to_item.setdefault(fid, iid)

    extra_allowed_numbers = _collect_prose_numbers(
        question,
        item_rows,
        projects,
        zotero_anchors,
        series_numbers,
        hypotheses=hypotheses_summary,
        known_refs=known_refs,
    )
    question_numbers = _extract_question_numbers(question)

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
        items=item_rows,
        val_desc_by_ref=val_desc_by_ref,
        hypotheses=hypotheses_summary,
    )

    usage: list[UsageRow] = list(stage2_usage)
    payload, u1 = llm.complete_json(
        prompt=base_prompt,
        schema=_SYNTHESIS_SCHEMA,
        system=system_prompt,
        seed=seed,
    )
    usage.append(u1)

    direct_answer, evidence_table_md, scope_limitations_md = _extract_sections(payload)
    full_markdown = _assemble_full_markdown(direct_answer, evidence_table_md, scope_limitations_md)
    guard_report = verify_synthesis(
        full_markdown,
        evidence,
        derived,
        pairs,
        known_refs,
        student_blind=student_blind,
        ontology=ontology,
        extra_allowed_numbers=extra_allowed_numbers,
        question_numbers=question_numbers,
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
            known_refs=set(known_refs),
            value_to_item=value_to_item,
            file_to_item=file_to_item,
        )

    if not guard_report.ok:
        retry_count = 1
        repair_prompt = _build_repair_prompt(base_prompt, full_markdown, guard_report)
        try:
            payload2, u2 = llm.complete_json(
                prompt=repair_prompt,
                schema=_SYNTHESIS_SCHEMA,
                system=system_prompt,
                seed=seed,
            )
        except (ValueError, httpx.HTTPError):
            payload2 = None
            u2 = None
        if payload2 is not None and u2 is not None:
            usage.append(u2)
            direct_answer, evidence_table_md, scope_limitations_md = _extract_sections(payload2)
            full_markdown = _assemble_full_markdown(direct_answer, evidence_table_md, scope_limitations_md)
            guard_report = verify_synthesis(
                full_markdown,
                evidence,
                derived,
                pairs,
                known_refs,
                student_blind=student_blind,
                ontology=ontology,
                extra_allowed_numbers=extra_allowed_numbers,
                question_numbers=question_numbers,
            )

    if not guard_report.ok or not direct_answer.strip():
        direct_answer = _render_deterministic_direct_answer(
            evidence,
            derived,
            pairs,
            zotero_anchors,
            ontology,
            preferred_item_ids=explicit_item_ids,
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
        extra_allowed_numbers=extra_allowed_numbers,
        question_numbers=question_numbers,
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
        known_refs=set(known_refs),
        value_to_item=value_to_item,
        file_to_item=file_to_item,
    )
