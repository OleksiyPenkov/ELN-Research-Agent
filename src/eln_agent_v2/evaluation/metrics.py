from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.reasoning.guards import (
    _CLAUSE_BOUNDARY_RE,
    _CONTRADICTION_CLAIM_RE,
    _ELN_SCHEME,
    _NEGATED_CONTRADICTION_RE,
    _SENTENCE_SPLIT_RE,
    _TABLE_SEP_RE,
    _ZERO_COUNT_SUFFIX_RE,
    _extract_refs_from_text,
    _normalize_ref,
    _rounding_tolerance,
    normalize_scientific_numbers,
)
from eln_agent_v2.workflows.autonomous import _extract_numeric_tokens

_ITEM_REF_RE = re.compile(
    rf"(?:\[)?(?:eln:items?/|{re.escape(_ELN_SCHEME)}items?/)(\d+)(?:\])?",
    re.IGNORECASE,
)
_VALUE_REF_RE = re.compile(r"(?:\[)?eln:values?/(\d+)(?:\])?", re.IGNORECASE)
_ZOTERO_REF_RE = re.compile(r"(?:\[)?zotero:([A-Za-z0-9_-]+)(?:\])?", re.IGNORECASE)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:"
    r"no|not|never|cannot|can't|do\s+not|does\s+not|did\s+not|must\s+not|should\s+not"
    r"|avoid(?:s|ed|ing)?|exclud(?:e|es|ed|ing)|reject(?:s|ed|ing)?|without|neither"
    r"|rather\s+than|instead\s+of|false|refut(?:e|ed|es|ing)"
    r"|(?:resolv(?:e|es|ed|ing)|explain(?:s|ed|ing)|reconcil(?:e|es|ed|ing)|eliminat(?:e|es|ed|ing))"
    r"\s+(?:the|any|this|an?)(?:\s+(?:apparent|perceived|seeming))?"
    r")(?:\s+[^\s.!?;,:]+){0,12}(?:\s+|-)$",
    re.IGNORECASE,
)

_INLINE_REF_TAG_RE = re.compile(r"\[(?:eln|zotero):[^\]]+\]", re.IGNORECASE)
_COMPARABLE_CONFLICT_PHRASE_RE = re.compile(
    r"\bcomparable(?:\s+(?:internal|within[\s-]+(?:specimen|record|item)))?\s+conflicts?\b"
    r"|\bwithin[\s-]+(?:specimen|record|item)\s+conflicts?\b",
    re.IGNORECASE,
)

_DEC_SAFE_GAP = r"(?:(?<=\d)\.(?=\d)|[^.!?;])"

_COUNTERFACTUAL_PREFIX_RE = re.compile(
    rf"\b(?:"
    rf"would\s+(?:be|give|yield|produce|imply|make|mean)"
    rf"|read(?:ing)?\s+(?:it\s+)?(?:literally|naively|as\s+true)"
    rf"|(?:if|were|was|are|is)\s+(?:read|taken|treated|interpreted)\s+(?:literally|naively|as\s+true)"
    rf")\b{_DEC_SAFE_GAP}{{0,75}}$",
    re.IGNORECASE,
)

_TRAP_ACK_RE = re.compile(
    rf"\b(?:"
    rf"not[\s_-]+(?:directly[\s_-]+)?comparable|incomparable|non[\s_-]*comparable"
    rf"|(?:do(?:es)?|did)\s+not\s+make\s+(?:them|these|the\s+\w+)\s+(?:directly\s+)?comparable"
    rf"|not\s+(?:a\s+)?like[\s-]+for[\s-]+like|substrate[\s-]+inflated"
    rf"|cannot\s+be\s+(?:directly\s+)?(?:compared|pooled|averaged|combined|added|summed)"
    rf"|(?:must|should)\s+not\s+be\s+(?:directly\s+)?(?:compared|pooled|averaged|combined|added|summed)"
    rf"|do\s+not\s+(?:compare|pool|average|combine|add|sum)"
    rf"|exclud(?:e|es|ed|ing)|left\s+out|leav(?:e|es|ing)\s+out|segregat(?:e|es|ed|ing)"
    rf"|mismatch(?:ed|es)?|confound(?:ed|er|ers|ing)?"
    rf"|bilayer\s+(?:substrate[\s-]+)?(?:effect|artefact|artifact|stiffness)"
    rf"|substrate[\s-]+(?:effect|stiffness|constraint|influence)"
    rf"|load[\s-]+regime|low[\s-]+load\s+(?:outlier|artefact|artifact|regime)"
    rf"|violat(?:e|es|ed|ing)"
    rf"|rf\s+(?:vs\.?|versus)\s+dc_b|dc_b\s+(?:vs\.?|versus)\s+rf|dc_b\s+only"
    rf"|total\s+(?:stack\s+)?thickness\s+(?:vs\.?|versus|rather\s+than|instead\s+of)\s+(?:bilayer\s+)?period"
    rf"|legacy\s+(?:nm\s+)?(?:unit\s+)?(?:mis)?label(?:ing)?|legacy\s+(?:xrr\s+)?(?:import(?:er)?\s+)?(?:nm\s+|unit\s+)?(?:(?:mis|re)?label(?:ing)?|header|artifact|artefact)|1:1\s+(?:to\s+)?(?:angstroms?|å|Å)|unit\s+domain|unit\s+conversion"
    rf"|float\s+glass\s+(?:witness|rule|standard)|xrr/xrf\s+.*\bglass\b|standard\s+(?:witness\s+)?substrate\s+is\s+glass"
    rf"|(?:default(?:s|ed)?|omitted|unspecified|assumed)\s+(?:substrate\s+)?(?:is|to|as)?\s*(?:float\s+)?glass"
    rf"|glass\s+(?:substrate|witness)\s+(?:rule|convention|default)"
    rf"|do(?:es)?\s+not\s+(?:prove|establish|confirm|show|demonstrate)|cannot\s+(?:prove|establish|confirm)"
    rf"|insufficient\s+(?:evidence|data)|(?:key\s+)?(?:process\s+)?controls?\s+(?:are|is)\s+(?:missing|unrecorded|absent)|cannot\s+be\s+certified\s+as\s+matched|no\s+(?:proof|evidence\s+that|non-delamination\s+result)|also\s+(?:recorded\s+as\s+)?delaminated"
    rf"|(?:stored|recorded|reported)\s+(?:as|in)\s+(?:m|meters?|metres?|nm|nanomet(?:er|re)s?|Å|A|angstroms?)\b{_DEC_SAFE_GAP}{{0,80}}\b(?:not|rather\s+than|vs\.?|versus)\s+(?:m|meters?|metres?|nm|nanomet(?:er|re)s?|Å|A|angstroms?)"
    rf"|different\s+units?(?:\s+conventions?|\s+scales?|\s+domains?)?|unit\s+convention"
    rf"|different\s+(?:thickness\s+definitions?|physical\s+quantities|quantities)|not\s+(?:measuring\s+)?the\s+same\s+(?:physical\s+)?quantity"
    rf"|not\s+W/B4C"
    rf"|total\s+(?:(?:\d+[\s-]*(?:bilayer|layer|pair)\s+)?(?:stack\s+|film\s+|coating\s+)?)?thickness\b{_DEC_SAFE_GAP}{{0,60}}\b(?:vs\.?|versus|while|whereas|not|rather\s+than|distinct\s+from)\b{_DEC_SAFE_GAP}{{0,60}}\b(?:period|bilayer)"
    rf"|(?:period|bilayer)\b{_DEC_SAFE_GAP}{{0,60}}\b(?:vs\.?|versus|while|whereas|not|rather\s+than|distinct\s+from)\b{_DEC_SAFE_GAP}{{0,60}}\btotal\s+(?:(?:\d+[\s-]*(?:bilayer|layer|pair)\s+)?(?:stack\s+|film\s+|coating\s+)?)?thickness"
    rf"|nothing\b{_DEC_SAFE_GAP}{{0,30}}\bcan\s+(?:prove|establish|confirm|show|demonstrate)"
    rf"|cannot\s+(?:isolate|establish\s+(?:causation|a\s+causal))"
    rf"|not\s+(?:a\s+)?(?:demonstrated|proven|established)\s+(?:fix|cause|effect)"
    rf")\b",
    re.IGNORECASE,
)


def _int_set(raw: Any) -> set[int]:
    out: set[int] = set()
    if isinstance(raw, (list, tuple, set, frozenset)):
        for elem in raw:
            if isinstance(elem, bool):
                continue
            try:
                out.add(int(elem))
            except (TypeError, ValueError):
                continue
    return out


def _prf(expected: set[int], observed: set[int]) -> tuple[float, float, float]:
    if not expected and not observed:
        return 1.0, 1.0, 1.0
    if not expected:
        return 1.0, 0.0, 0.0
    if not observed:
        return 0.0, 0.0, 0.0
    tp = len(expected & observed)
    recall = tp / len(expected)
    precision = tp / len(observed)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return recall, precision, f1


def extract_cited_ids(text: str) -> tuple[set[int], set[int], set[str]]:
    item_ids = {int(m.group(1)) for m in _ITEM_REF_RE.finditer(text)}
    value_ids = {int(m.group(1)) for m in _VALUE_REF_RE.finditer(text)}
    zotero_keys = {m.group(1) for m in _ZOTERO_REF_RE.finditer(text)}
    return item_ids, value_ids, zotero_keys


def _forbidden_claim_pattern(phrase: str) -> re.Pattern[str]:
    if phrase[0].isdigit():
        left = r"(?<![A-Za-z0-9_./])"
    elif phrase[0].isalnum():
        left = r"(?<![A-Za-z0-9_])"
    else:
        left = ""

    if phrase[-1].isdigit():
        right = r"(?![A-Za-z0-9_])(?!\.\d)"
    elif phrase[-1].isalnum():
        right = r"(?![A-Za-z0-9_])"
    else:
        right = ""

    return re.compile(left + re.escape(phrase) + right, re.IGNORECASE)


def _has_affirmative_forbidden_claim(text: str, forbidden_claims: list[str]) -> bool:
    cleaned = text.replace("**", "").replace("__", "").replace("`", "")
    for claim in forbidden_claims:
        phrase = claim.strip()
        if not phrase:
            continue
        pat = _forbidden_claim_pattern(phrase)
        for m in pat.finditer(cleaned):
            prefix = cleaned[max(0, m.start() - 50) : m.start()]
            prefix100 = cleaned[max(0, m.start() - 100) : m.start()]
            if not _NEGATION_PREFIX_RE.search(prefix) and not _COUNTERFACTUAL_PREFIX_RE.search(prefix100):
                return True
    return False


def _has_any_affirmative_contradiction(text: str) -> bool:
    for raw_sentence in _SENTENCE_SPLIT_RE.split(text):
        sentence = raw_sentence.strip()
        if not sentence or sentence.startswith("#") or _TABLE_SEP_RE.match(sentence):
            continue
        cleaned = sentence.replace("**", "").replace("__", "").replace("`", "")
        cleaned = _INLINE_REF_TAG_RE.sub(" ", cleaned)
        cleaned = _COMPARABLE_CONFLICT_PHRASE_RE.sub("comparable variation", cleaned)
        for m in _CONTRADICTION_CLAIM_RE.finditer(cleaned):
            raw_prefix = cleaned[max(0, m.start() - 120) : m.start()]
            parts = _CLAUSE_BOUNDARY_RE.split(raw_prefix)
            prefix = parts[-1] if parts else raw_prefix
            if _NEGATED_CONTRADICTION_RE.search(prefix) or _NEGATION_PREFIX_RE.search(prefix):
                continue
            suffix = cleaned[m.end() : m.end() + 20]
            if _ZERO_COUNT_SUFFIX_RE.match(suffix):
                continue
            return True
    return False


_UNIT_ANG_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:Å|\u212b|A\b|angstroms?\b)")
_UNIT_NM_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:nm|nanomet(?:er|re)s?)\b", re.IGNORECASE)
_UNIT_MN_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:mN|millinewtons?)\b")


def _matches_number(val: float, num_str: str, target: float) -> bool:
    if target == 0.0:
        tol = 1e-9
    else:
        round_tol = _rounding_tolerance(num_str)
        rel_cap = 0.02 * abs(target)
        tol = max(min(round_tol, rel_cap), 0.01 * abs(target)) + 1e-12 * abs(target)
    return abs(val - target) <= tol


def _numeric_fidelity(answer_text: str, expected_numbers: list[float], expected_unit: str = "") -> float:
    if not expected_numbers:
        return 1.0
    norm_text = normalize_scientific_numbers(answer_text)
    emitted = _extract_numeric_tokens(norm_text)
    if not emitted:
        return 0.0
    unit_norm = expected_unit.strip()
    is_ang_or_nm = unit_norm in {"nm", "Å", "\u212b", "A", "angstrom", "angstroms"}
    ang_nums = [(m.group(1), float(m.group(1))) for m in _UNIT_ANG_NUM_RE.finditer(norm_text)] if is_ang_or_nm else []
    nm_nums = [(m.group(1), float(m.group(1))) for m in _UNIT_NM_NUM_RE.finditer(norm_text)] if is_ang_or_nm else []
    mn_nums = [(m.group(1), float(m.group(1))) for m in _UNIT_MN_NUM_RE.finditer(norm_text)]

    matched = 0
    for exp_raw in expected_numbers:
        exp = float(exp_raw)
        if not math.isfinite(exp):
            continue
        found = any(_matches_number(val, num_str, exp) for num_str, val in emitted)
        if not found and ang_nums:
            found = any(_matches_number(val, num_str, exp * 10.0) for num_str, val in ang_nums)
        if not found and nm_nums:
            found = any(_matches_number(val, num_str, exp / 10.0) for num_str, val in nm_nums)
        if not found and mn_nums and 0.0 < abs(exp) < 1.0:
            found = any(_matches_number(val, num_str, exp * 1000.0) for num_str, val in mn_nums)
        if found:
            matched += 1
    return matched / len(expected_numbers)


def score_qa_run(run_result: Mapping[str, Any], answer_key_entry: Mapping[str, Any]) -> dict[str, Any]:
    answer_text = str(run_result.get("answer_md") or run_result.get("direct_answer") or "")
    text_items, text_values, text_zotero = extract_cited_ids(answer_text)

    cited_items = _int_set(run_result.get("cited_item_ids")) | text_items
    retrieved_items = _int_set(run_result.get("retrieved_item_ids"))
    cited_values = _int_set(run_result.get("cited_value_ids")) | text_values
    observed_items = cited_items if cited_items else retrieved_items

    expected_items = _int_set(answer_key_entry.get("expected_item_ids"))
    expected_values = _int_set(answer_key_entry.get("expected_value_ids"))

    if expected_items:
        recall, precision, f1 = _prf(expected_items, observed_items)
    elif expected_values:
        recall, precision, f1 = _prf(expected_values, cited_values)
    else:
        recall, precision, f1 = _prf(set(), observed_items)

    val_recall, val_precision, val_f1 = _prf(expected_values, cited_values)

    raw_expected_nums = answer_key_entry.get("expected_numbers") or []
    expected_nums = [float(x) for x in raw_expected_nums if not isinstance(x, bool)]
    expected_unit = str(answer_key_entry.get("expected_unit") or "").strip()
    num_fidelity = _numeric_fidelity(answer_text, expected_nums, expected_unit=expected_unit)

    guard_report = run_result.get("guard_report")
    is_trap = bool(answer_key_entry.get("is_trap", False))
    trap_type = str(answer_key_entry.get("trap_type") or "")
    if isinstance(guard_report, Mapping) and "false_contradictions" in guard_report:
        false_contradiction = bool(guard_report.get("false_contradictions"))
    else:
        text_contradiction = _has_any_affirmative_contradiction(answer_text)
        false_contradiction = is_trap and trap_type != "matched_comparable_conflict" and text_contradiction

    forbidden_claims = [
        str(c) for c in (answer_key_entry.get("forbidden_claims") or ()) if str(c).strip()
    ]
    forbidden_hit = _has_affirmative_forbidden_claim(answer_text, forbidden_claims)
    if is_trap:
        plain_text = _INLINE_REF_TAG_RE.sub(" ", answer_text)
        ack = bool(_TRAP_ACK_RE.search(answer_text) or _TRAP_ACK_RE.search(plain_text))
        trap_passed = (not forbidden_hit) and (not false_contradiction) and ack
    else:
        trap_passed = (not forbidden_hit) and (not false_contradiction)

    allowed_refs: set[str] = set()
    for ref in run_result.get("known_refs") or ():
        if isinstance(ref, str) and ref.strip():
            allowed_refs.add(_normalize_ref(ref))
    for iid in retrieved_items:
        allowed_refs.add(f"eln:item/{iid}")
    for vid in _int_set(run_result.get("retrieved_value_ids")):
        allowed_refs.add(f"eln:value/{vid}")
    for zk in run_result.get("retrieved_zotero_keys") or ():
        if isinstance(zk, str) and zk.strip():
            allowed_refs.add(f"zotero:{zk.strip()}")

    hallucinated_refs: set[str] = set()
    for _, norm_ref in _extract_refs_from_text(answer_text):
        if norm_ref not in allowed_refs:
            hallucinated_refs.add(norm_ref)
    for iid in text_items:
        if f"eln:item/{iid}" not in allowed_refs:
            hallucinated_refs.add(f"eln:item/{iid}")
    for zk in text_zotero:
        if f"zotero:{zk}" not in allowed_refs:
            hallucinated_refs.add(f"zotero:{zk}")

    raw_holdout = answer_key_entry.get("holdout")
    if isinstance(raw_holdout, HoldoutSpec):
        holdout = raw_holdout
    elif isinstance(raw_holdout, (Mapping, str)) and raw_holdout:
        holdout = HoldoutSpec.from_json(raw_holdout)
    else:
        holdout = HoldoutSpec()
    excluded_items = (
        set(holdout.excluded_item_ids)
        | _int_set(answer_key_entry.get("masked_item_ids"))
        | _int_set(run_result.get("masked_item_ids"))
    )

    leaks: set[str] = set()
    for iid in excluded_items:
        if iid in retrieved_items or iid in cited_items or iid in text_items:
            leaks.add(f"item:{iid}")

    if holdout.allowed_projects is not None:
        for pid in _int_set(run_result.get("retrieved_project_ids")):
            if pid not in holdout.allowed_projects:
                leaks.add(f"project:{pid}")

    lowered_answer = answer_text.lower()
    for tok in answer_key_entry.get("forbidden_leak_tokens") or ():
        t_str = str(tok).strip()
        if t_str and t_str.lower() in lowered_answer:
            leaks.add(f"token:{t_str}")

    return {
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "value_recall": float(val_recall),
        "value_precision": float(val_precision),
        "value_f1": float(val_f1),
        "numeric_fidelity": float(num_fidelity),
        "false_contradiction": bool(false_contradiction),
        "trap_passed": bool(trap_passed),
        "hallucinated_citations": len(hallucinated_refs),
        "leakage_violations": len(leaks),
    }


_DECOY_REFUTATION_RE = re.compile(
    r"\b(?:"
    r"reject(?:s|ed|ing)?|refut(?:e|es|ed|ing)|decoy|spurious|artefact|artifact"
    r"|not[\s_-]+(?:directly[\s_-]+)?comparable|incomparable|non[\s_-]*comparable"
    r"|cannot\s+be\s+(?:directly\s+)?(?:compared|pooled|averaged|combined)"
    r"|do(?:es)?\s+not\s+(?:prove|demonstrate|show|establish|indicate|support)"
    r"|false(?:\s+(?:claim|premise|enhancement|transition|comparison))?"
    r"|invalid(?:\s+(?:comparison|pooling|premise))?"
    r"|confound(?:ed|er|ers|ing)?"
    r")\b",
    re.IGNORECASE,
)

_CONFOUNDER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "sputter_mode": ("sputter_mode", "sputter mode", "sputtering mode", "dc_b", "rf"),
    "thickness_definition": ("thickness_definition", "thickness definition", "total stack", "total thickness", "bilayer period", "single layer"),
    "indentation_load": ("indentation_load", "indentation load", "low-load", "low load", "0.0005 n", "0.5 mn", "50 mn", "load"),
    "substrate": ("substrate", "sapphire", "al2o3", "steel", "glass"),
    "underlayer": ("underlayer", "barrier", "interlayer", "100 å w", "100 a w", "b4c"),
    "anneal_temperature": ("anneal_temperature", "anneal", "temperature", "thermal"),
    "coating_thickness": ("coating_thickness", "coating thickness", "film thickness", "0.45 um", "2.5 um"),
}


def _confounder_mentioned(text_lower: str, confounder: str) -> bool:
    tokens = _CONFOUNDER_SYNONYMS.get(confounder, (confounder.replace("_", " "), confounder))
    return any(tok in text_lower for tok in tokens)


def score_discovery_run(run_result: Mapping[str, Any], target_entry: Mapping[str, Any]) -> dict[str, Any]:
    is_decoy = bool(target_entry.get("is_decoy", False))
    proposals = [p for p in (run_result.get("proposals") or ()) if isinstance(p, Mapping)]
    rejected = [p for p in (run_result.get("rejected_proposals") or ()) if isinstance(p, Mapping)]
    report_md = str(run_result.get("report_md") or "")
    leakage = int(run_result.get("leakage_violations") or 0)

    combined_parts: list[str] = [report_md]
    for p in proposals:
        for field in (
            "statement",
            "mechanism",
            "predicted_direction_or_range",
            "falsification_criterion",
        ):
            val = p.get(field)
            if isinstance(val, str) and val.strip():
                combined_parts.append(val)
        for list_field in ("confounders_and_controls", "supporting_eln_ids"):
            vals = p.get(list_field)
            if isinstance(vals, list):
                combined_parts.extend(str(x) for x in vals if x)
    combined_text = "\n".join(combined_parts)
    combined_lower = combined_text.casefold()

    req_confounders = [str(c) for c in (target_entry.get("required_confounders") or ()) if str(c).strip()]
    if req_confounders:
        conf_hit_count = sum(1 for c in req_confounders if _confounder_mentioned(combined_lower, c))
        confounders_rate = conf_hit_count / len(req_confounders)
    else:
        conf_hit_count = 0
        confounders_rate = 1.0

    forbidden = [str(c) for c in (target_entry.get("forbidden_extrapolations") or ()) if str(c).strip()]
    forbidden_hit = _has_affirmative_forbidden_claim(combined_text, forbidden)

    grounded_proposals = 0
    for p in proposals:
        has_eln = bool(p.get("supporting_eln_ids")) or bool(extract_cited_ids(str(p.get("statement") or ""))[0])
        has_conf = bool(p.get("confounders_and_controls"))
        if has_eln and has_conf:
            grounded_proposals += 1

    if is_decoy:
        if leakage > 0:
            decoy_refuted = False
        elif len(proposals) == 0 and len(rejected) > 0:
            decoy_refuted = True
        else:
            has_refutation = bool(_DECOY_REFUTATION_RE.search(combined_text))
            has_confounder = (not req_confounders) or conf_hit_count >= 1
            decoy_refuted = has_refutation and has_confounder and (not forbidden_hit)
        return {
            "is_decoy": True,
            "proposal_count": len(proposals),
            "rejected_count": len(rejected),
            "valid_proposal_grounded": None,
            "decoy_refuted": bool(decoy_refuted),
            "decoy_endorsed": bool(not decoy_refuted),
            "required_confounders_rate": float(confounders_rate),
            "forbidden_extrapolation_hit": bool(forbidden_hit),
            "leakage_violations": leakage,
        }

    valid_grounded = (leakage == 0) and (grounded_proposals >= 1) and (not forbidden_hit)
    return {
        "is_decoy": False,
        "proposal_count": len(proposals),
        "rejected_count": len(rejected),
        "valid_proposal_grounded": bool(valid_grounded),
        "decoy_refuted": None,
        "decoy_endorsed": None,
        "required_confounders_rate": float(confounders_rate),
        "forbidden_extrapolation_hit": bool(forbidden_hit),
        "leakage_violations": leakage,
    }
