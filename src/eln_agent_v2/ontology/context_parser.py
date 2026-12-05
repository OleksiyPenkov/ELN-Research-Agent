from __future__ import annotations

import functools
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from eln_agent_v2.llm import LLMProtocol, UsageRow
from eln_agent_v2.ontology.loader import Ontology, load_ontology

STAGE2_REQUIRED_FIELDS: frozenset[str] = frozenset({"substrate", "indentation_load", "anneal_temperature"})

_WS_RE = re.compile(r"\s+")
_NUM = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"

_INDENT_COUNT_PATTERNS = (
    re.compile(r"\b(\d+)\s+indents?(?:ations?)?\b", re.IGNORECASE),
    re.compile(r"\bindents?\s*[:=]\s*(\d+)\b", re.IGNORECASE),
)

_STD_DEV_RE = re.compile(
    rf"\b(?:(?i:std(?:\s*dev)?|stdev|sd))(?:\s*[:=]\s*|\s+){_NUM}(?:\s*(GPa|MPa|um|µm|μm|nm|Å|%)(?![A-Za-z]))?"
)

_INDENT_LOAD_PATTERNS = (
    re.compile(
        rf"\b(?:(?i:(?:max(?:imum)?|applied|normal|indentation|peak)\s+)?(?:load|force|F_?max|P_?max))\s*(?:(?i:of)\s*|[:=]\s*)?{_NUM}\s*(mN|µN|μN|uN|gf|kgf|N)\b"
    ),
    re.compile(
        rf"\b{_NUM}\s*(mN|µN|μN|uN|gf|kgf|N)\s+(?i:load|indentation|force)\b"
    ),
)

_ANNEAL_TEMP_PATTERNS = (
    re.compile(
        rf"\b{_NUM}\s*(°\s*C|℃|deg\s*C|C|K)(?![A-Za-z])\s+(?i:anneal(?:ed|ing)?|heat[\s-]*treat(?:ed|ment)?)\b"
    ),
    re.compile(
        rf"\b(?i:(?:post[\s-]*)?anneal(?:ed|ing)?(?:\s+temp(?:erature)?)?|heat[\s-]*treat(?:ed|ment)?|T_?anneal)\s*(?:(?i:at)\s*|[:=]\s*)?{_NUM}\s*(°\s*C|℃|deg\s*C|C|K)(?![A-Za-z])"
    ),
)

_SPUTTER_MODE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDC_B\b"), "DC_B"),
    (re.compile(r"\bHiPIMS\b", re.IGNORECASE), "HiPIMS"),
    (re.compile(r"\bpulsed[\s_-]+DC\b", re.IGNORECASE), "pulsed_DC"),
    (re.compile(r"\bRF(?:\s+(?i:sputter(?:ing)?|mode|power|magnetron))?\b"), "RF"),
    (re.compile(r"\bDC\s+(?i:sputter(?:ing)?|mode|magnetron)\b"), "DC"),
)

_UNDERLAYER_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "as",
        "at",
        "be",
        "by",
        "do",
        "for",
        "from",
        "if",
        "in",
        "is",
        "it",
        "no",
        "none",
        "not",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "up",
        "we",
        "with",
        "without",
    }
)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|without(?:\s+(?:a|an|any))?|non-|lacking)\s*$",
    re.IGNORECASE,
)

_UNDERLAYER_PATTERNS = (
    re.compile(
        r"\b(?:(\d+(?:\.\d+)?)\s*(Å|Å|A|nm|um|µm|μm)\s+)?([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)\s+(?i:underlayer|adhesion\s+layer|buffer\s+layer|interlayer|seed\s+layer)\b"
    ),
    re.compile(
        r"\b(?i:underlayer|adhesion\s+layer|buffer\s+layer|interlayer|seed\s+layer)\s*(?:(?i:of)\s*|[:=]\s*)(?:(\d+(?:\.\d+)?)\s*(Å|Å|A|nm|um|µm|μm)\s+)?([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)\b"
    ),
)

_SUBSTRATE_MATERIAL = (
    r"sapphire(?:\s*\(\s*Al2O3\s*\))?"
    r"|Al2O3"
    r"|fused\s+silica"
    r"|borosilicate\s+glass"
    r"|float\s+glass"
    r"|stainless\s+steel"
    r"|(?:\d{3}L?\s+)?steel"
    r"|glass"
    r"|quartz"
    r"|silicon(?:\s+wafer)?"
    r"|Si(?:\(\d{3}\))?(?:\s+wafer)?"
    r"|WC-Co"
    r"|Ti6Al4V"
)

_SUBSTRATE_PATTERNS = (
    re.compile(rf"\bon\s+({_SUBSTRATE_MATERIAL})\b", re.IGNORECASE),
    re.compile(rf"\bsubstrate\s*[:=]?\s*({_SUBSTRATE_MATERIAL})\b", re.IGNORECASE),
    re.compile(rf"\b({_SUBSTRATE_MATERIAL})\s+substrate\b", re.IGNORECASE),
)

_COATING_THICKNESS_PATTERNS = (
    re.compile(
        rf"\b(?i:(?:coating|film|total|bulk)\s+thickness)\s*[:=]?\s*{_NUM}\s*(um|µm|μm|microns?|micrometers?|nm|mm)\b"
    ),
    re.compile(
        rf"\b{_NUM}\s*(um|µm|μm|microns?|micrometers?)\b"
    ),
)

_MULTILAYER_PERIOD_RE = re.compile(
    rf"\b(?:(?i:(?:bilayer\s+)?period|d-?spacing|lambda)|Λ)\s*[:=]?\s*{_NUM}\s*(Å|Å|A|nm)\b"
)

_THICKNESS_DEF_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsingle[\s-]+layer(?:\s+thickness)?\b", re.IGNORECASE), "single_layer"),
    (re.compile(r"\bindividual\s+layer(?:\s+thickness)?\b", re.IGNORECASE), "single_layer"),
    (re.compile(r"\btotal(?:\s+stack)?\s+thickness\b", re.IGNORECASE), "total"),
    (re.compile(r"\bbilayer(?:\s+period)?\b", re.IGNORECASE), "bilayer"),
    (re.compile(r"\bperiod\s*\(\s*(?:Lambda|Λ)\s*\)", re.IGNORECASE), "bilayer"),
)

_PHASE_STATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!-)\bpartially[\s-]+crystalline\b(?!-)", re.IGNORECASE), "partially_crystalline"),
    (re.compile(r"(?<!-)\bsemi[\s-]+crystalline\b(?!-)", re.IGNORECASE), "semi_crystalline"),
    (re.compile(r"(?<!-)\bnanocrystalline\b(?!-)", re.IGNORECASE), "nanocrystalline"),
    (re.compile(r"(?<!-)\bpolycrystalline\b(?!-)", re.IGNORECASE), "polycrystalline"),
    (re.compile(r"(?<!-)\bamorphous\b(?!-)", re.IGNORECASE), "amorphous"),
    (re.compile(r"(?<!-)\bcrystalline\b(?!-)", re.IGNORECASE), "crystalline"),
)

_STAGE2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "attributes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "value": {"type": ["number", "string"]},
                    "unit": {"type": ["string", "null"]},
                    "verbatim_span": {"type": "string"},
                },
                "required": ["field", "value", "verbatim_span"],
            },
        }
    },
    "required": ["attributes"],
}

_TEXT_DICT_KEYS = ("title", "description", "text", "content", "body", "note", "notes", "name", "label", "value")


@dataclass(frozen=True)
class ExtractedAttribute:
    field: str
    value: float | str
    unit: str | None
    source_item_id: int
    verbatim_span: str
    stage: Literal["regex", "llm"]


_TYPOGRAPHY_TRANS = str.maketrans(
    {
        "\u2212": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u212b": "\u00c5",
        "\u03bc": "\u00b5",
        "\u00a0": " ",
    }
)


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def verify_verbatim_span(span: str, text: str) -> bool:
    if not isinstance(span, str) or not isinstance(text, str):
        return False
    norm_span = _collapse_ws(span.translate(_TYPOGRAPHY_TRANS)).casefold()
    if not norm_span:
        return False
    norm_text = _collapse_ws(text.translate(_TYPOGRAPHY_TRANS)).casefold()
    return norm_span in norm_text


def _collect_text_fragments(value: Any, out: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            out.append(stripped)
        return
    if isinstance(value, (list, tuple)):
        for elem in value:
            _collect_text_fragments(elem, out)
        return
    if isinstance(value, dict):
        matched = False
        for key in _TEXT_DICT_KEYS:
            if key in value:
                matched = True
                _collect_text_fragments(value[key], out)
        if not matched:
            for elem in value.values():
                if isinstance(elem, (str, list, tuple, dict)):
                    _collect_text_fragments(elem, out)


def _build_item_text(raw_item: dict[str, Any]) -> str:
    fragments: list[str] = []
    for key in ("title", "name", "description", "properties", "notes", "comments", "entries", "tags"):
        if key in raw_item:
            _collect_text_fragments(raw_item[key], fragments)
    return "\n".join(fragments)


def _extract_item_id(raw_item: dict[str, Any]) -> int:
    raw_id = raw_item.get("id", raw_item.get("item_id", 0))
    if isinstance(raw_id, bool):
        return 0
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, str) and raw_id.strip().lstrip("-").isdigit():
        return int(raw_id.strip())
    return 0


def _normalize_temp_unit(raw_unit: str) -> str:
    compact = _WS_RE.sub("", raw_unit).strip()
    if compact in {"K", "k"}:
        return "K"
    return "C"


def _normalize_substrate_label(raw_label: str) -> str:
    cleaned = _collapse_ws(raw_label)
    lower = cleaned.casefold()
    if "sapphire" in lower or lower == "al2o3":
        return "sapphire"
    if "glass" in lower:
        return "glass"
    if "steel" in lower:
        return "steel"
    if lower.startswith("si(") or lower in {"si", "si wafer", "silicon", "silicon wafer"}:
        return "Si"
    if "fused silica" in lower:
        return "fused_silica"
    if "quartz" in lower:
        return "quartz"
    return cleaned


def _normalize_thickness_unit(raw_unit: str) -> str:
    cleaned = raw_unit.strip()
    lower = cleaned.casefold()
    if lower in {"micron", "microns", "micrometer", "micrometers"}:
        return "um"
    if cleaned == "μm":
        return "µm"
    return cleaned


def _extract_stage1(item_text: str, item_id: int) -> list[ExtractedAttribute]:
    attrs: list[ExtractedAttribute] = []
    if not item_text:
        return attrs

    def add(field_name: str, value: float | str, unit: str | None, span: str) -> None:
        attrs.append(
            ExtractedAttribute(
                field=field_name,
                value=value,
                unit=unit,
                source_item_id=item_id,
                verbatim_span=span,
                stage="regex",
            )
        )

    for pattern in _INDENT_COUNT_PATTERNS:
        m = pattern.search(item_text)
        if m:
            add("indent_count", int(m.group(1)), None, m.group(0))
            break

    reserved_spans: list[tuple[int, int]] = []

    def overlaps_reserved(span: tuple[int, int]) -> bool:
        return any(span[0] < end and start < span[1] for start, end in reserved_spans)

    m = _STD_DEV_RE.search(item_text)
    if m:
        unit = m.group(2) if m.group(2) else None
        add("std_dev", float(m.group(1)), unit, m.group(0))
        reserved_spans.append(m.span())

    for pattern in _INDENT_LOAD_PATTERNS:
        m = pattern.search(item_text)
        if m:
            unit = m.group(2).replace("\u03bc", "\u00b5")
            add("indentation_load", float(m.group(1)), unit, m.group(0))
            break

    for pattern in _ANNEAL_TEMP_PATTERNS:
        m = pattern.search(item_text)
        if m:
            add("anneal_temperature", float(m.group(1)), _normalize_temp_unit(m.group(2)), m.group(0))
            break

    for pattern, canonical in _SPUTTER_MODE_PATTERNS:
        m = pattern.search(item_text)
        if m:
            add("sputter_mode", canonical, None, m.group(0))
            break

    for pattern in _UNDERLAYER_PATTERNS:
        found_underlayer = False
        for m in pattern.finditer(item_text):
            thick, unit_tok, material = m.group(1), m.group(2), m.group(3)
            mat_lower = material.casefold()
            if mat_lower in _UNDERLAYER_STOP_WORDS and (not thick or mat_lower in {"no", "none", "without"}):
                continue
            prefix = item_text[max(0, m.start() - 25) : m.start()]
            if _NEGATION_PREFIX_RE.search(prefix):
                continue
            value = f"{thick} {unit_tok} {material}" if thick and unit_tok else material
            add("underlayer", value, None, m.group(0))
            reserved_spans.append(m.span())
            found_underlayer = True
            break
        if found_underlayer:
            break

    for pattern in _SUBSTRATE_PATTERNS:
        m = pattern.search(item_text)
        if m:
            add("substrate", _normalize_substrate_label(m.group(1)), None, m.group(0))
            break

    for idx, pattern in enumerate(_COATING_THICKNESS_PATTERNS):
        found = False
        for m in pattern.finditer(item_text):
            if idx == 1 and overlaps_reserved(m.span()):
                continue
            add("coating_thickness", float(m.group(1)), _normalize_thickness_unit(m.group(2)), m.group(0))
            found = True
            break
        if found:
            break

    m = _MULTILAYER_PERIOD_RE.search(item_text)
    if m:
        unit = m.group(2).replace("\u212b", "\u00c5")
        add("multilayer_period", float(m.group(1)), unit, m.group(0))

    for pattern, canonical in _THICKNESS_DEF_PATTERNS:
        m = pattern.search(item_text)
        if m:
            add("thickness_definition", canonical, None, m.group(0))
            break

    for pattern, canonical in _PHASE_STATE_PATTERNS:
        m = pattern.search(item_text)
        if m:
            add("phase_state", canonical, None, m.group(0))
            break

    return attrs


def _stage2_system_prompt(ontology: Ontology) -> str:
    allowed = ", ".join(sorted(ontology.quantities))
    return (
        "Extract structured experimental context attributes from the ELN item text. "
        f"Allowed canonical field names: {allowed}. "
        "Every extracted attribute MUST include a verbatim_span copied directly from the input text. "
        "Do not infer or fabricate values not explicitly present in the text."
    )


_STAGE2_SUBSTRATE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"glass|sapphire|leucosapphire|al2o3|silica|quartz|steel|stainless|sus\s*\d*|\d{3}l?\s*ss"
    r"|silicon|si(?:\s*\(\d{3}\))?|wc[\s-]*co|ti6al4v|bk7|mica|kapton|polymer|gaas|inp|sic|gan|mgo|srtio3"
    r"|copper|cu|titanium|ti|molybdenum|aluminum|aluminium"
    r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_DESIGN_HEADER_CONTEXT_RE = re.compile(
    r"design[\s_-]*(?:file[\s_-]*)?header|placeholder|omits\s+(?:the\s+|explicit\s+)?substrate",
    re.IGNORECASE,
)


def _span_in_design_header_context(span: str, item_text: str) -> bool:
    norm_span = _collapse_ws(span).casefold()
    norm_text = _collapse_ws(item_text).casefold()
    if not norm_span:
        return False
    pos = norm_text.find(norm_span)
    while pos >= 0:
        win = norm_text[max(0, pos - 60) : pos + len(norm_span) + 60]
        if _DESIGN_HEADER_CONTEXT_RE.search(win):
            return True
        pos = norm_text.find(norm_span, pos + 1)
    return False


def _validate_stage2_entry(
    entry: Any,
    item_text: str,
    item_id: int,
    ontology: Ontology,
) -> tuple[ExtractedAttribute | None, dict[str, Any] | None]:
    if not isinstance(entry, dict):
        return None, {"raw": entry, "reason": "invalid_attribute_entry"}

    raw_field = entry.get("field")
    if not isinstance(raw_field, str) or not raw_field.strip():
        return None, {**entry, "reason": "missing_or_invalid_field"}

    canonical_field = ontology.resolve_quantity(raw_field)
    if canonical_field is None:
        return None, {**entry, "reason": "unknown_field"}

    span = entry.get("verbatim_span")
    if not isinstance(span, str) or not _collapse_ws(span):
        return None, {**entry, "reason": "missing_verbatim_span"}
    if not verify_verbatim_span(span, item_text):
        return None, {**entry, "reason": "span_not_found_in_source"}

    raw_unit = entry.get("unit")
    if raw_unit is not None and not isinstance(raw_unit, str):
        return None, {**entry, "reason": "invalid_unit"}
    unit = raw_unit.strip() if isinstance(raw_unit, str) and raw_unit.strip() else None

    raw_val = entry.get("value")
    spec = ontology.quantities[canonical_field]
    parsed_val: float | str
    if spec.value_type == "numeric":
        if isinstance(raw_val, bool):
            return None, {**entry, "reason": "invalid_numeric_value"}
        if isinstance(raw_val, (int, float)):
            num = float(raw_val)
        elif isinstance(raw_val, str) and raw_val.strip():
            try:
                num = float(raw_val.strip())
            except ValueError:
                return None, {**entry, "reason": "invalid_numeric_value"}
        else:
            return None, {**entry, "reason": "invalid_numeric_value"}
        if not math.isfinite(num):
            return None, {**entry, "reason": "invalid_numeric_value"}
        if unit is not None:
            try:
                ontology.normalize_value(canonical_field, num, unit)
            except ValueError:
                return None, {**entry, "reason": "incompatible_unit"}
        parsed_val = int(num) if canonical_field == "indent_count" and num.is_integer() else num
    else:
        if unit is not None:
            return None, {**entry, "reason": "incompatible_unit"}
        if not isinstance(raw_val, str) or not raw_val.strip():
            return None, {**entry, "reason": "invalid_categorical_value"}
        parsed_val = raw_val.strip()
        if canonical_field == "substrate":
            if not _STAGE2_SUBSTRATE_TOKEN_RE.search(parsed_val):
                return None, {**entry, "reason": "invalid_substrate_material"}
            if _span_in_design_header_context(span, item_text):
                return None, {**entry, "reason": "design_header_placeholder"}

    return (
        ExtractedAttribute(
            field=canonical_field,
            value=parsed_val,
            unit=unit,
            source_item_id=item_id,
            verbatim_span=span,
            stage="llm",
        ),
        None,
    )


_HARD_COATING_CUE_RE = re.compile(
    r"(?<![A-Za-z])(?:hardness|microhardness|modulus|indent[a-z]*|wear|cof|loads?|tinizr|tizrni|dlc|bn)(?![A-Za-z])|\.mit\b",
    re.IGNORECASE,
)
_HARD_COATING_ANNEAL_CUE_RE = re.compile(
    r"(?<![A-Za-z])(?:anneal[a-z]*|heat[\s_-]*treat[a-z]*|t_?anneal|anneal_?temp|temperature)(?![A-Za-z])",
    re.IGNORECASE,
)
_MIRROR_ANNEAL_CUE_RE = re.compile(
    r"(?<![A-Za-z])(?:anneal[a-z]*|heat[\s_-]*treat[a-z]*|t_?anneal|anneal_?temp)(?![A-Za-z])",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=1)
def _default_ontology() -> Ontology:
    return load_ontology()


def _has_unknown_source_value(values: Any) -> bool:
    if not isinstance(values, (list, tuple)):
        return False
    for entry in values:
        if not isinstance(entry, Mapping):
            continue
        raw_rt = entry.get("rec_type")
        if raw_rt is None:
            return True
        rec_type = str(raw_rt).strip()
        if not rec_type or rec_type.casefold() == "unknown":
            return True
    return False


def _extract_typed_value_fields(values: Any, ontology: Ontology) -> tuple[set[str], list[str]]:
    fields: set[str] = set()
    labels: list[str] = []
    if not isinstance(values, (list, tuple)):
        return fields, labels
    for entry in values:
        if not isinstance(entry, Mapping):
            continue
        raw_key = str(
            entry.get("value_type")
            or entry.get("type_title")
            or entry.get("type_name")
            or entry.get("key")
            or entry.get("name")
            or ""
        ).strip()
        if not raw_key:
            continue
        labels.append(raw_key)
        val = entry.get("value")
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        resolved = ontology.resolve_quantity(raw_key)
        if resolved is not None:
            fields.add(resolved)
    return fields, labels


def needs_stage2_extraction(
    raw_item: dict[str, Any],
    stage1_attrs: list[ExtractedAttribute],
    item_values: list[dict[str, Any]] | None = None,
    *,
    inherited_fields: frozenset[str] = frozenset(),
) -> bool:
    item_text = _build_item_text(raw_item)
    if not item_text.strip():
        return False
    values = item_values if item_values is not None else raw_item.get("values")
    if _has_unknown_source_value(values):
        return True
    typed_fields, value_labels = _extract_typed_value_fields(values, _default_ontology())
    found_fields = {attr.field for attr in stage1_attrs} | typed_fields | set(inherited_fields)
    combined = f"{item_text}\n" + "\n".join(value_labels) if value_labels else item_text
    if _HARD_COATING_CUE_RE.search(combined):
        required = {"substrate", "indentation_load"}
        if _HARD_COATING_ANNEAL_CUE_RE.search(combined):
            required.add("anneal_temperature")
    else:
        required = {"substrate", "sputter_mode"}
        if _MIRROR_ANNEAL_CUE_RE.search(combined):
            required.add("anneal_temperature")
    return not required.issubset(found_fields)


def parse_item_context_with_usage(
    raw_item: dict[str, Any],
    llm: LLMProtocol | None,
    ontology: Ontology,
    *,
    selective: bool = False,
    item_values: list[dict[str, Any]] | None = None,
    seed: int | None = None,
    inherited_fields: frozenset[str] = frozenset(),
) -> tuple[list[ExtractedAttribute], list[dict[str, Any]], UsageRow | None]:
    item_id = _extract_item_id(raw_item)
    item_text = _build_item_text(raw_item)
    attrs = _extract_stage1(item_text, item_id)
    rejected: list[dict[str, Any]] = []

    if llm is None or not item_text.strip():
        return attrs, rejected, None
    if selective and not needs_stage2_extraction(
        raw_item,
        attrs,
        item_values=item_values,
        inherited_fields=inherited_fields,
    ):
        return attrs, rejected, None

    payload, usage = llm.complete_json(
        prompt=item_text,
        schema=_STAGE2_SCHEMA,
        system=_stage2_system_prompt(ontology),
        seed=seed,
    )

    if not isinstance(payload, dict) or not isinstance(payload.get("attributes"), list):
        rejected.append({"raw": payload, "reason": "invalid_payload_structure"})
        return attrs, rejected, usage

    for entry in payload["attributes"]:
        accepted, rej = _validate_stage2_entry(entry, item_text, item_id, ontology)
        if accepted is not None:
            attrs.append(accepted)
        elif rej is not None:
            rejected.append(rej)

    return attrs, rejected, usage


def parse_item_context(
    raw_item: dict[str, Any],
    llm: LLMProtocol | None,
    ontology: Ontology,
) -> tuple[list[ExtractedAttribute], list[dict[str, Any]]]:
    attrs, rejected, _ = parse_item_context_with_usage(
        raw_item,
        llm,
        ontology,
        selective=False,
    )
    return attrs, rejected
