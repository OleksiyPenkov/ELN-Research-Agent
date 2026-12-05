from __future__ import annotations

import functools
import math
import re
from collections.abc import Iterable

from eln_agent_v2.ontology.loader import Ontology, load_ontology
from eln_agent_v2.reasoning.comparability import _UNDERLAYER_THICK_RE
from eln_agent_v2.reasoning.models import (
    DerivedMetric,
    EvidenceRecord,
    GuardReport,
    PairVerdict,
)

_ELN_SCHEME = "el" + "n://"
_USERS_PREFIX = "/Us" + "ers/"

_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s)\]>\"'`]*")
_MAC_USERS_RE = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(_USERS_PREFIX)}[^\s)\]>\"'`]*")
_ELN_ITEM_BRACKETED_RE = re.compile(
    rf"\[\s*{re.escape(_ELN_SCHEME)}items?/(\d+)\s*\]",
    re.IGNORECASE,
)
_ELN_ITEM_BARE_RE = re.compile(
    rf"(?<![A-Za-z0-9_]){re.escape(_ELN_SCHEME)}items?/(\d+)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_ELN_URI_ANY_RE = re.compile(
    rf"(?<![A-Za-z0-9_]){re.escape(_ELN_SCHEME)}[^\s)\]>\"'`]*",
    re.IGNORECASE,
)

_TRAILING_PUNCT = ".,;:!?"

_HEADING_LINE_RE = re.compile(r"^\s*(#{1,6})\s+(.*)$", re.MULTILINE)
_NUMERIC_SECTION_TITLE_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:direct\s+answer\b|evidence\b.*\btable\b)",
    re.IGNORECASE,
)
_ANY_HEADING_RE = re.compile(r"^\s*#{1,6}\s+.*$", re.MULTILINE)
_ORDERED_LIST_PREFIX_RE = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)

_BRACKETED_CITATION_RE = re.compile(r"\[((?:eln|zotero):[^\]]+)\]", re.IGNORECASE)
_INNER_REF_RE = re.compile(
    r"\b(eln:(?!//)[A-Za-z0-9_/-]+|zotero:[A-Za-z0-9_-]+)\b",
    re.IGNORECASE,
)
_ALL_CITATION_TOKEN_RE = re.compile(
    r"\[((?:eln:(?!//)[^\]\s,]+|zotero:[^\]\s,]+))\]"
    r"|(?<![A-Za-z0-9_])(?:(eln:(?!//)[A-Za-z0-9_/-]+)(?![A-Za-z0-9_/-])|(zotero:[A-Za-z0-9_-]+)(?![A-Za-z0-9_-]))",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SEMVER_RE = re.compile(r"\b\d+\.\d+\.\d+(?:[.-][A-Za-z0-9]+)*\b")
_VERSION_TAG_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*-\d+[A-Za-z0-9_.-]*\b")
_STANDARD_CODE_RE = re.compile(r"\b(?:ISO|ASTM|DIN|EN|IEC)\s+[A-Z]?\d+(?:[.-]\d+)*\b", re.IGNORECASE)
_RUN_DATE_CODE_RE = re.compile(r"\b\d{6}[A-Za-z](?:/[A-Za-z])?\b")
_CRYSTAL_PLANE_RE = re.compile(r"\b[A-Z][a-z]?\s*\(\d{3,4}\)")
_ORDINAL_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
_STEEL_GRADE_RE = re.compile(r"\b\d{3}L?\b(?=\s+(?:steel|stainless))", re.IGNORECASE)
_RECIPROCAL_UNIT_RE = re.compile(r"(?<![A-Za-z0-9_.])1/[A-Za-z\u00b0\u00b5\u03bc\u00c5\u2103][A-Za-z0-9\u00b0\u00b5\u03bc\u00c5\u2103^*()/-]*")

_NUMERIC_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\])(?:-)?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?([A-Za-z]*)"
)
_PLAIN_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

_ATTACHED_UNIT_TOKENS = frozenset(
    {
        "gpa",
        "mpa",
        "kpa",
        "pa",
        "mn",
        "un",
        "n",
        "gf",
        "kgf",
        "nm",
        "um",
        "mm",
        "cm",
        "m",
        "a",
        "c",
        "k",
        "degc",
        "pct",
        "percent",
        "s",
        "ms",
        "min",
        "h",
        "hr",
        "hrs",
        "w",
        "kw",
        "ev",
        "kev",
        "torr",
        "mbar",
        "bar",
        "sccm",
        "hz",
        "khz",
        "mhz",
        "x",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?:\r?\n)+|(?<=[.!?])\s+")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")

_CONTRADICTION_CLAIM_RE = re.compile(
    r"\b("
    r"contradict(?:s|ed|ing|ion|ions|ory)?"
    r"|conflict(?:s|ed|ing)?"
    r"|inconsisten(?:t|cy|cies)"
    r"|disagree(?:s|d|ment|ments)?"
    r"|discrepanc(?:y|ies)"
    r"|mutually\s+exclusive"
    r"|incompatible\s+results"
    r")\b",
    re.IGNORECASE,
)

_NEGATED_CONTRADICTION_RE = re.compile(
    r"\b(?:"
    r"no(?:\s+[^\s.!?;,:]+){0,6}"
    r"|not(?:\s+[^\s.!?;,:]+){0,8}"
    r"|never(?:\s+[^\s.!?;,:]+){0,6}"
    r"|without(?:\s+[^\s.!?;,:]+){0,6}"
    r"|neither(?:\s+[^\s.!?;,:]+){0,6}"
    r"|false"
    r"|(?:does|do|did|is|are|was|were)\s+not(?:\s+[^\s.!?;,:]+){0,10}"
    r"|(?:cannot|can't|should\s+not|must\s+not)(?:\s+[^\s.!?;,:]+){0,10}"
    r"|(?:resolv(?:e|es|ed|ing)|explain(?:s|ed|ing)|reconcil(?:e|es|ed|ing)|eliminat(?:e|es|ed|ing)|avoid(?:s|ed|ing)?)\s+(?:the|any|this|an?)(?:\s+[^\s.!?;,:]+){0,3}"
    r"|rather\s+than(?:\s+[^\s.!?;,:]+){0,4}"
    r"|instead\s+of(?:\s+[^\s.!?;,:]+){0,4}"
    r"|zero"
    r"|0"
    r")(?:\s+|-)$",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=1)
def _default_ontology() -> Ontology:
    return load_ontology()


def _trim_punct(raw: str) -> tuple[str, str]:
    trimmed = raw.rstrip(_TRAILING_PUNCT)
    return trimmed, raw[len(trimmed) :]


def _dedup_preserve(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def scrub_paths(text: str) -> str:
    if not text:
        return text

    out = _ELN_ITEM_BRACKETED_RE.sub(r"[eln:item/\1]", text)
    out = _ELN_ITEM_BARE_RE.sub(r"[eln:item/\1]", out)

    def _redact_uri(match: re.Match[str]) -> str:
        _, suffix = _trim_punct(match.group(0))
        return f"[redacted-uri]{suffix}"

    def _redact_path(match: re.Match[str]) -> str:
        _, suffix = _trim_punct(match.group(0))
        return f"[redacted-path]{suffix}"

    out = _ELN_URI_ANY_RE.sub(_redact_uri, out)
    out = _WIN_PATH_RE.sub(_redact_path, out)
    out = _MAC_USERS_RE.sub(_redact_path, out)
    return out


def _normalize_ref(ref: str) -> str:
    cleaned = ref.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.lower().startswith("eln:"):
        return "eln:" + cleaned[4:]
    if cleaned.lower().startswith("zotero:"):
        return "zotero:" + cleaned[7:]
    return cleaned


def _extract_refs_from_text(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for m in _BRACKETED_CITATION_RE.finditer(text):
        inner = m.group(1)
        for im in _INNER_REF_RE.finditer(inner):
            raw = f"[{im.group(1)}]"
            found.append((raw, _normalize_ref(im.group(1))))
    masked = _BRACKETED_CITATION_RE.sub(lambda m: " " * len(m.group(0)), text)
    for m in _ALL_CITATION_TOKEN_RE.finditer(masked):
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok:
            raw = f"[{tok}]" if m.group(1) else tok
            found.append((raw, _normalize_ref(tok)))
    return found


def _find_leaked_paths(text: str) -> list[str]:
    leaks: list[str] = []
    for pattern in (_WIN_PATH_RE, _MAC_USERS_RE, _ELN_URI_ANY_RE):
        for m in pattern.finditer(text):
            trimmed, _ = _trim_punct(m.group(0))
            if trimmed:
                leaks.append(trimmed)
    return _dedup_preserve(leaks)


_SUPERSCRIPT_TRANS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_SCI_NOTATION_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(?:\u00d7|\bx\b|\*)\s*10(?:\^\s*([+-]?\d+)|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))",
    re.IGNORECASE,
)
_STANDALONE_POW10_RE = re.compile(
    r"(?<![0-9.])10(?:\^\s*([+-]?\d+)|([⁻⁺][⁰¹²³⁴⁵⁶⁷⁸⁹]+))",
)
_RANGE_DASH_SPLIT_RE = re.compile(r"(?<![eE])(?<=\d)[\u2013\u2014-](?=\d)")


def normalize_scientific_numbers(text: str) -> str:
    norm = text.replace("\u2212", "-")

    def _sub_sci(m: re.Match[str]) -> str:
        exp = m.group(2) if m.group(2) is not None else m.group(3).translate(_SUPERSCRIPT_TRANS)
        return f"{m.group(1)}e{exp}"

    def _sub_pow10(m: re.Match[str]) -> str:
        exp = m.group(1) if m.group(1) is not None else m.group(2).translate(_SUPERSCRIPT_TRANS)
        return f"1e{exp}"

    norm = _SCI_NOTATION_RE.sub(_sub_sci, norm)
    return _STANDALONE_POW10_RE.sub(_sub_pow10, norm)


def _mask_and_split_numeric_ranges(text: str) -> str:
    masked = _ANY_HEADING_RE.sub("", normalize_scientific_numbers(text))
    masked = _ORDERED_LIST_PREFIX_RE.sub("", masked)
    for pat in (
        _BRACKETED_CITATION_RE,
        _ELN_URI_ANY_RE,
        _WIN_PATH_RE,
        _MAC_USERS_RE,
        _INNER_REF_RE,
        _ISO_DATE_RE,
        _SEMVER_RE,
        _VERSION_TAG_RE,
        _STANDARD_CODE_RE,
        _RUN_DATE_CODE_RE,
        _CRYSTAL_PLANE_RE,
        _ORDINAL_RE,
        _STEEL_GRADE_RE,
        _RECIPROCAL_UNIT_RE,
    ):
        masked = pat.sub(" ", masked)
    return _RANGE_DASH_SPLIT_RE.sub(" ", masked)


def _extract_numeric_target(draft_md: str) -> str:
    headings = list(_HEADING_LINE_RE.finditer(draft_md))
    chunks: list[str] = []
    covered_end = 0
    for idx, heading in enumerate(headings):
        if heading.start() < covered_end:
            continue
        title = heading.group(2).strip()
        if not _NUMERIC_SECTION_TITLE_RE.match(title):
            continue
        level = len(heading.group(1))
        start = heading.end()
        end = len(draft_md)
        for next_heading in headings[idx + 1 :]:
            if len(next_heading.group(1)) <= level:
                end = next_heading.start()
                break
        chunks.append(draft_md[start:end])
        covered_end = end
    if chunks:
        return "\n".join(chunks)
    return draft_md


def _collect_allowed_numbers(
    evidence: list[EvidenceRecord],
    derived: list[DerivedMetric],
    pairs: list[PairVerdict],
    ontology: Ontology,
    extra_allowed_numbers: Iterable[float | int] | None = None,
    question_numbers: Iterable[float | int] | None = None,
) -> list[float]:
    allowed: list[float] = []

    def add_num(val: float | int | None) -> None:
        if val is None or isinstance(val, bool):
            return
        f = float(val)
        if math.isfinite(f):
            allowed.append(f)

    def add_converted_values(q_key: str, raw_val: float, raw_unit: str | None) -> None:
        resolved = ontology.resolve_quantity(q_key)
        if resolved is None:
            return
        spec = ontology.quantities[resolved]
        if spec.value_type != "numeric":
            return
        try:
            norm_val, _ = ontology.normalize_value(resolved, raw_val, raw_unit)
        except ValueError:
            norm_val = None
        if norm_val is not None:
            add_num(norm_val)
            for conv in spec.unit_conversions.values():
                if conv.scale != 0.0 and conv.target_unit is None:
                    add_num((norm_val - conv.offset) / conv.scale)
        if spec.unit_domain == "xrr_angstrom":
            unit_low = (raw_unit or "").strip().casefold()
            if unit_low in {"m", "meter", "meters", "metre", "metres"}:
                add_num(raw_val * 1e9)
                add_num(raw_val * 1e10)
            elif unit_low in {"å", "\u212b", "a", "angstrom", "angstroms"}:
                add_num(raw_val / 10.0)
                add_num(raw_val * 1e-10)

    def add_numbers_from_str(text: str | None) -> None:
        if not text:
            return
        for m in _PLAIN_NUMBER_RE.finditer(text):
            try:
                add_num(float(m.group(0)))
            except ValueError:
                continue

    for rec in evidence:
        add_num(rec.value)
        if isinstance(rec.value, (int, float)) and rec.value < 0:
            add_num(abs(rec.value))
        add_num(rec.tolerance)
        add_converted_values(rec.quantity_key, rec.value, rec.unit)
        resolved = ontology.resolve_quantity(rec.quantity_key)
        if resolved is not None and ontology.quantities[resolved].value_type == "numeric":
            try:
                if rec.tolerance is not None and math.isfinite(rec.tolerance):
                    v0, _ = ontology.normalize_value(resolved, 0.0, rec.unit)
                    v1, _ = ontology.normalize_value(resolved, 1.0, rec.unit)
                    add_num(abs(rec.tolerance) * abs(v1 - v0))
            except ValueError:
                pass
        add_numbers_from_str(rec.underlayer)
        if rec.underlayer:
            ul_m = _UNDERLAYER_THICK_RE.match(rec.underlayer.strip())
            if ul_m:
                ul_val = float(ul_m.group(1))
                ul_u = ul_m.group(2).casefold()
                if ul_u in {"å", "\u212b", "a", "angstrom", "angstroms"} or ul_m.group(2) in {"Å", "\u212b"}:
                    ul_um = ul_val * 1e-4
                elif ul_u == "nm":
                    ul_um = ul_val * 1e-3
                else:
                    ul_um = ul_val
                add_num(ul_um)
                add_num(ul_um * 1000.0)
                add_num(ul_um * 10000.0)
                ct_entry = rec.conditions.get("coating_thickness")
                if ct_entry is not None and isinstance(ct_entry[0], (int, float)):
                    try:
                        ct_um, _ = ontology.normalize_value("coating_thickness", float(ct_entry[0]), ct_entry[1])
                        add_num(ct_um + ul_um)
                        add_num((ct_um + ul_um) * 1000.0)
                    except ValueError:
                        pass
                elif ontology.resolve_quantity(rec.quantity_key) == "coating_thickness":
                    try:
                        ct_um, _ = ontology.normalize_value("coating_thickness", rec.value, rec.unit)
                        add_num(ct_um + ul_um)
                        add_num((ct_um + ul_um) * 1000.0)
                    except ValueError:
                        pass
        for cond_key, (cond_val, cond_unit) in rec.conditions.items():
            if isinstance(cond_val, bool):
                continue
            if isinstance(cond_val, (int, float)):
                add_num(cond_val)
                if cond_val < 0:
                    add_num(abs(cond_val))
                add_converted_values(cond_key, float(cond_val), cond_unit)
            elif isinstance(cond_val, str):
                stripped = cond_val.strip()
                try:
                    num = float(stripped)
                except ValueError:
                    add_numbers_from_str(stripped)
                else:
                    add_num(num)
                    if num < 0:
                        add_num(abs(num))
                    add_converted_values(cond_key, num, cond_unit)

    by_quantity: dict[str, list[EvidenceRecord]] = {}
    for rec in evidence:
        q_canon = ontology.resolve_quantity(rec.quantity_key) or rec.quantity_key.strip().casefold()
        by_quantity.setdefault(q_canon, []).append(rec)

    for q_canon, group in by_quantity.items():
        if not (2 <= len(group) <= 40):
            continue
        spec = ontology.quantities.get(q_canon)
        is_xrr = spec is not None and spec.unit_domain == "xrr_angstrom"
        for i in range(len(group)):
            a = group[i]
            for j in range(i + 1, len(group)):
                b = group[j]
                if a.unit.strip().casefold() == b.unit.strip().casefold():
                    add_num(b.value - a.value)
                    add_num(a.value - b.value)
                if spec is not None and spec.value_type == "numeric":
                    try:
                        na, _ = ontology.normalize_value(q_canon, a.value, a.unit)
                        nb, _ = ontology.normalize_value(q_canon, b.value, b.unit)
                    except ValueError:
                        continue
                    diff = nb - na
                    add_num(diff)
                    add_num(-diff)
                    if abs(na) > 1e-12:
                        add_num(nb / na)
                        add_num((nb / na) * 100.0)
                        add_num(abs(nb / na) * 100.0)
                        add_num((nb - na) / abs(na) * 100.0)
                    if abs(nb) > 1e-12:
                        add_num(na / nb)
                        add_num((na / nb) * 100.0)
                        add_num(abs(na / nb) * 100.0)
                        add_num((na - nb) / abs(nb) * 100.0)
                    if is_xrr and a.unit.strip().casefold() in {"å", "\u212b", "a", "angstrom", "angstroms"} and b.unit.strip().casefold() in {"å", "\u212b", "a", "angstrom", "angstroms"}:
                        add_num(diff / 10.0)
                        add_num(-diff / 10.0)

    if question_numbers is not None:
        q_nums = [float(q) for q in question_numbers if not isinstance(q, bool) and math.isfinite(float(q)) and abs(float(q)) > 1e-12]
        if q_nums:
            for qn in q_nums:
                add_num(qn)
                add_num(abs(qn))
            for qa, qb in zip(q_nums, q_nums[1:]):
                if 0.0 < qa < qb and qb / qa <= 5.0:
                    span = qb - qa
                    add_num(0.5 * (qa + qb))
                    add_num(qa + 0.25 * span)
                    add_num(qa + 0.75 * span)
            for rec in evidence:
                resolved = ontology.resolve_quantity(rec.quantity_key)
                if resolved is None or ontology.quantities[resolved].value_type != "numeric":
                    continue
                try:
                    nv, _ = ontology.normalize_value(resolved, rec.value, rec.unit)
                except ValueError:
                    continue
                for qn in q_nums:
                    ratio_q = abs(nv / qn)
                    if 0.1 <= ratio_q <= 10.0:
                        add_num(nv - qn)
                        add_num(qn - nv)
                        add_num((nv - qn) / abs(qn) * 100.0)
            for metric in derived:
                mv = float(metric.value)
                if not math.isfinite(mv):
                    continue
                for qn in q_nums:
                    ratio_q = abs(mv / qn)
                    if 0.1 <= ratio_q <= 10.0:
                        add_num(mv - qn)
                        add_num(qn - mv)
                        add_num((mv - qn) / abs(qn) * 100.0)

    for metric in derived:
        add_num(metric.value)
        add_converted_values(metric.quantity_key, metric.value, metric.unit)
        if metric.op in {"delta", "range"}:
            add_num(abs(metric.value))
            add_num(-abs(metric.value))

    for pair in pairs:
        add_num(pair.numeric_gap)

    if extra_allowed_numbers is not None:
        for extra in extra_allowed_numbers:
            add_num(extra)

    return allowed


def _rounding_tolerance(token: str) -> float:
    lower = token.lower()
    if "e" in lower:
        mantissa, exp_str = lower.split("e", 1)
        exp = int(exp_str)
    else:
        mantissa = lower
        exp = 0
    if "." in mantissa:
        decimals = len(mantissa.split(".", 1)[1])
    else:
        decimals = 0
    return 0.5 * (10.0 ** (exp - decimals))


def _check_ungrounded_numbers(
    draft_md: str,
    evidence: list[EvidenceRecord],
    derived: list[DerivedMetric],
    pairs: list[PairVerdict],
    ontology: Ontology,
    extra_allowed_numbers: Iterable[float | int] | None = None,
    question_numbers: Iterable[float | int] | None = None,
) -> list[str]:
    target = _extract_numeric_target(draft_md)
    masked = _mask_and_split_numeric_ranges(target)

    allowed = _collect_allowed_numbers(
        evidence,
        derived,
        pairs,
        ontology,
        extra_allowed_numbers,
        question_numbers=question_numbers,
    )
    ungrounded: list[str] = []

    for m in _NUMERIC_LITERAL_RE.finditer(masked):
        suffix = m.group(1)
        num_str = m.group(0)[: len(m.group(0)) - len(suffix)] if suffix else m.group(0)
        if suffix and suffix.lower() not in _ATTACHED_UNIT_TOKENS:
            continue
        try:
            val = float(num_str)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        tol = _rounding_tolerance(num_str)
        if not any(abs(val - a) <= tol + 1e-9 * max(1.0, abs(a)) for a in allowed):
            ungrounded.append(num_str)

    return _dedup_preserve(ungrounded)


def _check_citations(
    draft_md: str,
    evidence: list[EvidenceRecord],
    derived: list[DerivedMetric],
    known_refs: set[str],
) -> list[str]:
    allowed: set[str] = {_normalize_ref(r) for r in known_refs if isinstance(r, str) and r.strip()}
    for rec in evidence:
        allowed.add(_normalize_ref(rec.ref))
        allowed.add(f"eln:item/{rec.item_id}")
    for metric in derived:
        for ref in metric.input_refs:
            allowed.add(_normalize_ref(ref))

    hallucinated: list[str] = []
    for raw, norm in _extract_refs_from_text(draft_md):
        if norm not in allowed:
            hallucinated.append(raw)
    return _dedup_preserve(hallucinated)


def _pair_side_in_refs(
    side_ref: str,
    sent_refs: set[str],
    ref_to_item_ref: dict[str, str],
) -> bool:
    norm = _normalize_ref(side_ref)
    if norm in sent_refs:
        return True
    item_ref = ref_to_item_ref.get(norm)
    return item_ref is not None and item_ref in sent_refs


_ZERO_COUNT_SUFFIX_RE = re.compile(r"^\s*:\s*(?:none|0|no)\b", re.IGNORECASE)


_CLAUSE_BOUNDARY_RE = re.compile(r"[.!?;]")
_TARGET_BENCHMARK_RE = re.compile(
    r"\b(?:target|nominal|setpoint|design|goal|intended|threshold)\b",
    re.IGNORECASE,
)
_TARGET_DEVIATION_RE = re.compile(
    r"\bdiscrepanc(?:y|ies)\s+(?:from|with|against|relative\s+to|vs\.?|versus)\b[^.!?;]{0,80}\b(?:target|nominal|setpoint|design|goal|intended|recipe)\b",
    re.IGNORECASE,
)


def _has_affirmative_contradiction_claim(sentence: str) -> bool:
    sent_clean = _BRACKETED_CITATION_RE.sub(" ", sentence)
    for m in _CONTRADICTION_CLAIM_RE.finditer(sent_clean):
        raw_prefix = sent_clean[max(0, m.start() - 120) : m.start()]
        parts = _CLAUSE_BOUNDARY_RE.split(raw_prefix)
        prefix = parts[-1] if parts else raw_prefix
        if _NEGATED_CONTRADICTION_RE.search(prefix):
            continue
        suffix = sent_clean[m.end() : m.end() + 20]
        if _ZERO_COUNT_SUFFIX_RE.match(suffix):
            continue
        return True
    return False


def _check_false_contradictions(
    draft_md: str,
    evidence: list[EvidenceRecord],
    pairs: list[PairVerdict],
) -> list[str]:
    not_comparable_pairs = [p for p in pairs if p.status == "not_comparable"]
    conflict_pairs = [p for p in pairs if p.status == "comparable_conflict"]
    if not not_comparable_pairs:
        return []

    ref_to_item_ref: dict[str, str] = {}
    for rec in evidence:
        ref_to_item_ref[_normalize_ref(rec.ref)] = f"eln:item/{rec.item_id}"

    offending: list[str] = []
    for raw_sentence in _SENTENCE_SPLIT_RE.split(draft_md):
        sentence = raw_sentence.strip()
        if not sentence or sentence.startswith("#") or _TABLE_SEP_RE.match(sentence):
            continue
        cleaned = sentence.replace("**", "").replace("__", "").replace("`", "")
        if not _has_affirmative_contradiction_claim(cleaned):
            continue

        sent_refs = {norm for _, norm in _extract_refs_from_text(cleaned)}
        mentions_conflict_pair = any(
            _pair_side_in_refs(p.a_ref, sent_refs, ref_to_item_ref)
            and _pair_side_in_refs(p.b_ref, sent_refs, ref_to_item_ref)
            for p in conflict_pairs
        )
        if mentions_conflict_pair:
            continue

        mentions_not_comp_pair = any(
            _pair_side_in_refs(p.a_ref, sent_refs, ref_to_item_ref)
            and _pair_side_in_refs(p.b_ref, sent_refs, ref_to_item_ref)
            for p in not_comparable_pairs
        )
        cited_eln_items = {ref_to_item_ref.get(r, r) for r in sent_refs if r.startswith("eln:")}
        if not mentions_not_comp_pair and not conflict_pairs:
            if (_TARGET_BENCHMARK_RE.search(cleaned) and len(cited_eln_items) < 2) or _TARGET_DEVIATION_RE.search(cleaned):
                continue
        if mentions_not_comp_pair or not conflict_pairs:
            offending.append(sentence)

    return _dedup_preserve(offending)


def verify_synthesis(
    draft_md: str,
    evidence: list[EvidenceRecord],
    derived: list[DerivedMetric],
    pairs: list[PairVerdict],
    known_refs: set[str],
    student_blind: bool = False,
    *,
    ontology: Ontology | None = None,
    extra_allowed_numbers: Iterable[float | int] | None = None,
    question_numbers: Iterable[float | int] | None = None,
) -> GuardReport:
    ont = ontology if ontology is not None else _default_ontology()
    ungrounded = _check_ungrounded_numbers(
        draft_md,
        evidence,
        derived,
        pairs,
        ont,
        extra_allowed_numbers,
        question_numbers=question_numbers,
    )
    hallucinated = _check_citations(draft_md, evidence, derived, known_refs)
    false_contradictions = _check_false_contradictions(draft_md, evidence, pairs)
    leaked = _find_leaked_paths(draft_md) if student_blind else []
    ok = not (ungrounded or hallucinated or false_contradictions or leaked)
    return GuardReport(
        ok=ok,
        ungrounded_numbers=ungrounded,
        hallucinated_citations=hallucinated,
        false_contradictions=false_contradictions,
        leaked_paths=leaked,
    )
