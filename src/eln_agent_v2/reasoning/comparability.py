from __future__ import annotations

import math
import re
from collections.abc import Collection

from eln_agent_v2.ontology.loader import Ontology
from eln_agent_v2.reasoning.models import EvidenceRecord, PairVerdict

_WS_RE = re.compile(r"\s+")
_KEY_SPLIT_RE = re.compile(r"[\s\-_]+")
_SLASH_WS_RE = re.compile(r"\s*/\s*")
_SEP_STRIP_RE = re.compile(r"[\s\-_]+")
_ELEMENT_FORMULA_RE = re.compile(r"^(?:[A-Z][a-z]?){2,}$")
_ELEMENT_TOKEN_RE = re.compile(r"[A-Z][a-z]?")
_STEEL_CODE_RE = re.compile(r"^(?:\d{3}l?)(?:\s+substrate)?$")
_STEEL_ABBR_RE = re.compile(r"\b(?:sus(?:\d{3}l?)?|(?:\d{3}l?)?ss)\b")
_AL2O3_RE = re.compile(r"^al2o3(?:\s*\([^)]*\))?(?:\s+substrate)?$")
_SI_SUBSTRATE_RE = re.compile(r"^(?:si(?:\s*\(\d{3}\))?|silicon)(?:\s+(?:wafer|substrate))?$")
_UNDERLAYER_THICK_RE = re.compile(
    r"^([0-9]+(?:\.[0-9]+)?)\s*(Å|Å|A|angstroms?|nm|um|µm|μm)\s+(.+)$",
    re.IGNORECASE,
)

_NULL_STRINGS = frozenset({"", "none", "no", "null", "n/a", "unknown", "without", "no underlayer"})
_TOP_LEVEL_CONDITION_KEYS = frozenset({"substrate", "underlayer", "sputter_mode", "thickness_definition"})
_STRICT_ASYMMETRIC_CONDITIONS = ("indentation_load", "anneal_temperature")
_XRR_NM_TOKENS = frozenset({"nm", "nanometer", "nanometers"})

_SPUTTER_MODE_ALIASES = {
    "dc_b": "DC_B",
    "dcb": "DC_B",
    "dc_bias": "DC_B",
    "dc_b_sputtering": "DC_B",
    "rf": "RF",
    "rf_sputtering": "RF",
    "rf_mode": "RF",
    "rf_magnetron": "RF",
    "dc": "DC",
    "dc_sputtering": "DC",
    "dc_mode": "DC",
    "dc_magnetron": "DC",
    "pulsed_dc": "pulsed_DC",
    "pdc": "pulsed_DC",
    "hipims": "HiPIMS",
    "hppms": "HiPIMS",
    "magnetron": "magnetron",
    "magnetron_sputtered": "magnetron",
    "magnetron_sputtering": "magnetron",
}

_THICKNESS_DEF_ALIASES = {
    "single_layer": "single_layer",
    "single": "single_layer",
    "individual_layer": "single_layer",
    "sublayer": "single_layer",
    "single_layer_thickness": "single_layer",
    "bilayer": "bilayer",
    "bilayer_period": "bilayer",
    "period": "bilayer",
    "d_spacing": "bilayer",
    "lambda": "bilayer",
    "total": "total",
    "total_thickness": "total",
    "stack_total": "total",
    "bulk": "total",
    "coating_thickness": "total",
}


def normalize_key(text: str) -> str:
    return _KEY_SPLIT_RE.sub("_", text.strip()).casefold()


def _collapse_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip())


def _canonical_conditions(
    record: EvidenceRecord,
    ontology: Ontology,
) -> dict[str, tuple[float | str, str | None]]:
    out: dict[str, tuple[float | str, str | None]] = {}
    for raw_key, pair in record.conditions.items():
        resolved = ontology.resolve_quantity(raw_key)
        key = resolved if resolved is not None else normalize_key(raw_key)
        out[key] = pair
    return out


def _condition_string_fallback(
    canonical_conds: dict[str, tuple[float | str, str | None]],
    key: str,
) -> str | None:
    entry = canonical_conds.get(key)
    if entry is None:
        return None
    val, unit = entry
    if isinstance(val, str):
        return val
    if unit:
        return f"{val} {unit}"
    return str(val)


def _is_xray_mirror_quantity(canonical_q: str | None, ontology: Ontology) -> bool:
    if canonical_q is None:
        return False
    return ontology.profile_for(canonical_q) == "xray_multilayer"


def normalize_substrate(
    raw: str | None,
    *,
    default_glass: bool = False,
    default_substrate: str | None = None,
) -> tuple[str | None, bool]:
    fallback = default_substrate if default_substrate is not None else ("glass" if default_glass else None)
    if raw is None:
        return (fallback, True) if fallback is not None else (None, False)
    cleaned = _collapse_ws(raw)
    lower = cleaned.casefold()
    if lower in _NULL_STRINGS:
        return (fallback, True) if fallback is not None else (None, False)
    if "sapphire" in lower or "leucosapphire" in lower or _AL2O3_RE.match(lower):
        return "sapphire", False
    if "glass" in lower or lower in {"bk7", "slide", "microscope slide"}:
        return "glass", False
    if "steel" in lower or _STEEL_ABBR_RE.search(lower) or _STEEL_CODE_RE.match(lower):
        return "steel", False
    if _SI_SUBSTRATE_RE.match(lower):
        return "si", False
    if "fused silica" in lower or lower == "fused_silica":
        return "fused_silica", False
    if "quartz" in lower:
        return "quartz", False
    return normalize_key(cleaned), False


def normalize_underlayer(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = _collapse_ws(raw).replace("\u212b", "\u00c5").replace("\u03bc", "\u00b5")
    if cleaned.casefold() in _NULL_STRINGS:
        return None
    match = _UNDERLAYER_THICK_RE.match(cleaned)
    if match:
        thick_val = f"{float(match.group(1)):.6g}"
        raw_unit = match.group(2)
        unit_lower = raw_unit.casefold()
        if unit_lower in {"\u00e5", "a", "angstrom", "angstroms"} or raw_unit in {"\u00c5", "\u212b"}:
            unit = "\u00c5"
        elif unit_lower in {"um", "\u00b5m", "\u03bcm"}:
            unit = "um"
        else:
            unit = unit_lower
        material = _collapse_ws(match.group(3)).casefold()
        return f"{thick_val} {unit} {material}"
    return cleaned.casefold()


def normalize_sputter_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = _collapse_ws(raw)
    if cleaned.casefold() in _NULL_STRINGS:
        return None
    key = normalize_key(cleaned)
    return _SPUTTER_MODE_ALIASES.get(key, cleaned.upper())


def normalize_thickness_definition(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = _collapse_ws(raw)
    if cleaned.casefold() in _NULL_STRINGS:
        return None
    key = normalize_key(cleaned)
    return _THICKNESS_DEF_ALIASES.get(key, key)


def _normalize_material_basic(raw: str) -> str:
    compact = _SLASH_WS_RE.sub("/", _collapse_ws(raw))
    return _SEP_STRIP_RE.sub("", compact).casefold()


def _materials_match(a: str, b: str) -> bool:
    basic_a = _normalize_material_basic(a)
    basic_b = _normalize_material_basic(b)
    if basic_a == basic_b:
        return True
    if not basic_a or not basic_b:
        return False
    if "/" not in a and "/" not in b:
        compact_a = _SEP_STRIP_RE.sub("", a.strip())
        compact_b = _SEP_STRIP_RE.sub("", b.strip())
        if _ELEMENT_FORMULA_RE.match(compact_a) and _ELEMENT_FORMULA_RE.match(compact_b):
            return sorted(_ELEMENT_TOKEN_RE.findall(compact_a)) == sorted(_ELEMENT_TOKEN_RE.findall(compact_b))
    return False


def _unit_scale(ontology: Ontology, quantity_key: str, unit: str | None) -> float:
    v0, _ = ontology.normalize_value(quantity_key, 0.0, unit)
    v1, _ = ontology.normalize_value(quantity_key, 1.0, unit)
    return abs(v1 - v0)


def _coerce_finite_float(val: float | str) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, str) and val.strip():
        try:
            num = float(val.strip())
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def extract_condition_numeric(
    record: EvidenceRecord,
    condition_key: str,
    ontology: Ontology,
) -> tuple[float, str] | None:
    canonical_key = ontology.resolve_quantity(condition_key) or normalize_key(condition_key)
    conds = _canonical_conditions(record, ontology)
    entry = conds.get(canonical_key)
    if entry is None:
        return None
    raw_val, raw_unit = entry
    num = _coerce_finite_float(raw_val)
    if num is None:
        return None
    resolved = ontology.resolve_quantity(canonical_key)
    if resolved is not None:
        spec = ontology.quantities[resolved]
        if spec.value_type != "numeric":
            return None
        try:
            return ontology.normalize_value(resolved, num, raw_unit)
        except ValueError:
            return None
    return num, (raw_unit.strip() if isinstance(raw_unit, str) else "")


def extract_group_key(
    record: EvidenceRecord,
    group_by: str,
    ontology: Ontology,
) -> str | None:
    resolved = ontology.resolve_quantity(group_by)
    canonical_key = resolved if resolved is not None else normalize_key(group_by)
    conds = _canonical_conditions(record, ontology)
    canonical_q = ontology.resolve_quantity(record.quantity_key)

    if canonical_key == "material":
        val = _collapse_ws(record.material)
        return val if val else None
    if canonical_key == "quantity_key":
        return canonical_q or normalize_key(record.quantity_key)
    if canonical_key == "source_kind":
        val = _collapse_ws(record.source_kind)
        return val if val else None
    if canonical_key == "substrate":
        raw = record.substrate if record.substrate is not None else _condition_string_fallback(conds, "substrate")
        norm, _ = normalize_substrate(raw, default_substrate=ontology.default_substrate_for(canonical_q))
        return norm
    if canonical_key == "underlayer":
        raw = record.underlayer if record.underlayer is not None else _condition_string_fallback(conds, "underlayer")
        return normalize_underlayer(raw)
    if canonical_key == "sputter_mode":
        raw = record.sputter_mode if record.sputter_mode is not None else _condition_string_fallback(conds, "sputter_mode")
        return normalize_sputter_mode(raw)
    if canonical_key == "thickness_definition":
        raw = (
            record.thickness_definition
            if record.thickness_definition is not None
            else _condition_string_fallback(conds, "thickness_definition")
        )
        return normalize_thickness_definition(raw)

    entry = conds.get(canonical_key)
    if entry is None:
        return None
    raw_val, raw_unit = entry
    if resolved is not None and ontology.quantities[resolved].value_type == "numeric":
        num = _coerce_finite_float(raw_val)
        if num is None:
            return None
        try:
            norm_val, norm_unit = ontology.normalize_value(resolved, num, raw_unit)
        except ValueError:
            return None
        return f"{norm_val:.6g} {norm_unit}".strip()
    if isinstance(raw_val, str):
        cleaned = _collapse_ws(raw_val)
        return normalize_key(cleaned) if cleaned else None
    num = _coerce_finite_float(raw_val)
    if num is None:
        return None
    unit_suffix = f" {raw_unit.strip()}" if isinstance(raw_unit, str) and raw_unit.strip() else ""
    return f"{num:.6g}{unit_suffix}"


def _is_nonfinite_numeric(val: float | str) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return not math.isfinite(float(val))
    if isinstance(val, str) and val.strip():
        try:
            num = float(val.strip())
        except ValueError:
            return False
        return not math.isfinite(num)
    return False


def _compare_condition_entries(
    key: str,
    entry_a: tuple[float | str, str | None],
    entry_b: tuple[float | str, str | None],
    ontology: Ontology,
    notes: list[str],
) -> bool:
    val_a, unit_a = entry_a
    val_b, unit_b = entry_b
    if _is_nonfinite_numeric(val_a) or _is_nonfinite_numeric(val_b):
        notes.append(f"Condition {key!r} contains a non-finite numeric value.")
        return False

    resolved = ontology.resolve_quantity(key)
    is_numeric_ontology = resolved is not None and ontology.quantities[resolved].value_type == "numeric"

    if isinstance(val_a, bool) or isinstance(val_b, bool):
        if is_numeric_ontology:
            return False
        return isinstance(val_a, bool) and isinstance(val_b, bool) and val_a is val_b

    if is_numeric_ontology and resolved is not None:
        num_a = _coerce_finite_float(val_a)
        num_b = _coerce_finite_float(val_b)
        if num_a is None or num_b is None:
            if isinstance(val_a, str) and isinstance(val_b, str):
                return normalize_key(val_a) == normalize_key(val_b)
            return False
        try:
            norm_a, norm_ua = ontology.normalize_value(resolved, num_a, unit_a)
            norm_b, norm_ub = ontology.normalize_value(resolved, num_b, unit_b)
        except ValueError as exc:
            notes.append(f"Condition {key!r} unit normalization failed: {exc}")
            return False
        if norm_ua != norm_ub:
            return False
        abs_tol, rel_tol = ontology.comparability_tolerance(resolved)
        allowed = max(abs_tol, rel_tol * max(abs(norm_a), abs(norm_b)))
        return abs(norm_a - norm_b) <= allowed + 1e-12

    num_a = _coerce_finite_float(val_a)
    num_b = _coerce_finite_float(val_b)
    if num_a is not None and num_b is not None:
        ua = unit_a.strip() if isinstance(unit_a, str) else ""
        ub = unit_b.strip() if isinstance(unit_b, str) else ""
        if ua != ub:
            return False
        return math.isclose(num_a, num_b, rel_tol=1e-6, abs_tol=1e-9)
    if (num_a is None) != (num_b is None):
        return False

    return normalize_key(str(val_a)) == normalize_key(str(val_b))


def _assess_pair(
    a: EvidenceRecord,
    b: EvidenceRecord,
    ontology: Ontology,
    *,
    ignore_factors: Collection[str] = (),
) -> PairVerdict:
    ignored = frozenset(ontology.resolve_quantity(f) or normalize_key(f) for f in ignore_factors)
    mismatches: list[str] = []
    notes: list[str] = []

    def add_mismatch(factor: str) -> None:
        if factor not in ignored and factor not in mismatches:
            mismatches.append(factor)

    qa = ontology.resolve_quantity(a.quantity_key)
    qb = ontology.resolve_quantity(b.quantity_key)

    domain_a = ontology.unit_domain(qa) if qa is not None else None
    domain_b = ontology.unit_domain(qb) if qb is not None else None

    if qa is not None and qb is not None:
        if domain_a != domain_b:
            add_mismatch("unit_domain")
            notes.append(f"Unit domains differ: {domain_a!r} vs {domain_b!r}.")
        if qa != qb:
            add_mismatch("quantity_key")
    elif qa is None and qb is None:
        if normalize_key(a.quantity_key) != normalize_key(b.quantity_key):
            add_mismatch("quantity_key")
        if a.unit.strip() != b.unit.strip():
            add_mismatch("unit_domain")
    else:
        add_mismatch("quantity_key")
        if domain_a != domain_b:
            add_mismatch("unit_domain")

    norm_va: float | None = None
    norm_vb: float | None = None
    norm_ua: str | None = None
    norm_ub: str | None = None
    if qa is not None and qb is not None and qa == qb and domain_a == domain_b:
        try:
            norm_va, norm_ua = ontology.normalize_value(qa, a.value, a.unit)
            norm_vb, norm_ub = ontology.normalize_value(qb, b.value, b.unit)
        except ValueError as exc:
            add_mismatch("unit_domain")
            notes.append(f"Value normalization failed for {qa!r}: {exc}")
        else:
            if norm_ua != norm_ub:
                add_mismatch("unit_domain")
                notes.append(f"Normalized units differ for {qa!r}: {norm_ua!r} vs {norm_ub!r}.")
            elif domain_a == "xrr_angstrom":
                ua_low = a.unit.strip().casefold()
                ub_low = b.unit.strip().casefold()
                if ua_low in _XRR_NM_TOKENS or ub_low in _XRR_NM_TOKENS:
                    if ontology.uses_legacy_xrr_nm_1to1():
                        notes.append("XRR/XRF 'nm' label normalized 1:1 to '\u00c5' per xrr_angstrom domain rule.")
                    else:
                        notes.append("Converted 'nm' to '\u00c5' using strict SI scaling (1 nm = 10 \u00c5).")

    if not _materials_match(a.material, b.material):
        add_mismatch("material")

    conds_a = _canonical_conditions(a, ontology)
    conds_b = _canonical_conditions(b, ontology)

    raw_sub_a = a.substrate if a.substrate is not None else _condition_string_fallback(conds_a, "substrate")
    raw_sub_b = b.substrate if b.substrate is not None else _condition_string_fallback(conds_b, "substrate")
    def_sub_a = ontology.default_substrate_for(qa)
    def_sub_b = ontology.default_substrate_for(qb)
    sub_a, def_a = normalize_substrate(raw_sub_a, default_substrate=def_sub_a)
    sub_b, def_b = normalize_substrate(raw_sub_b, default_substrate=def_sub_b)
    if def_a or def_b:
        default_label = def_sub_a or def_sub_b or "glass"
        notes.append(f"Defaulted omitted XRR/XRF mirror substrate to {default_label!r}.")
    if sub_a != sub_b:
        add_mismatch("substrate")

    raw_ul_a = a.underlayer if a.underlayer is not None else _condition_string_fallback(conds_a, "underlayer")
    raw_ul_b = b.underlayer if b.underlayer is not None else _condition_string_fallback(conds_b, "underlayer")
    if normalize_underlayer(raw_ul_a) != normalize_underlayer(raw_ul_b):
        add_mismatch("underlayer")

    raw_sm_a = a.sputter_mode if a.sputter_mode is not None else _condition_string_fallback(conds_a, "sputter_mode")
    raw_sm_b = b.sputter_mode if b.sputter_mode is not None else _condition_string_fallback(conds_b, "sputter_mode")
    sm_a = normalize_sputter_mode(raw_sm_a)
    sm_b = normalize_sputter_mode(raw_sm_b)
    for q_side, sm_side in ((qa, sm_a), (qb, sm_b)):
        rule = ontology.required_condition_rule(q_side, "sputter_mode")
        if rule and sm_side is not None:
            disallowed = {normalize_sputter_mode(x) for x in rule.get("disallowed", ())}
            if sm_side in disallowed:
                note = str(rule.get("note") or "").strip()
                if note and note not in notes:
                    notes.append(note)
    if sm_a != sm_b:
        add_mismatch("sputter_mode")

    raw_td_a = (
        a.thickness_definition
        if a.thickness_definition is not None
        else _condition_string_fallback(conds_a, "thickness_definition")
    )
    raw_td_b = (
        b.thickness_definition
        if b.thickness_definition is not None
        else _condition_string_fallback(conds_b, "thickness_definition")
    )
    if normalize_thickness_definition(raw_td_a) != normalize_thickness_definition(raw_td_b):
        add_mismatch("thickness_definition")

    for strict_key in _STRICT_ASYMMETRIC_CONDITIONS:
        if strict_key in ignored:
            continue
        has_a = strict_key in conds_a
        has_b = strict_key in conds_b
        if has_a != has_b:
            add_mismatch(strict_key)
        elif has_a and has_b:
            if not _compare_condition_entries(strict_key, conds_a[strict_key], conds_b[strict_key], ontology, notes):
                add_mismatch(strict_key)

    other_keys = sorted((set(conds_a) & set(conds_b)) - _TOP_LEVEL_CONDITION_KEYS - set(_STRICT_ASYMMETRIC_CONDITIONS))
    for cond_key in other_keys:
        if cond_key in ignored:
            continue
        resolved = ontology.resolve_quantity(cond_key)
        if resolved is not None and ontology.quantities[resolved].role == "metadata":
            continue
        if not _compare_condition_entries(cond_key, conds_a[cond_key], conds_b[cond_key], ontology, notes):
            add_mismatch(cond_key)

    if mismatches:
        return PairVerdict(
            a_ref=a.ref,
            b_ref=b.ref,
            status="not_comparable",
            mismatch_factors=tuple(mismatches),
            numeric_gap=None,
            notes=tuple(notes),
        )

    if qa is not None and norm_va is not None and norm_vb is not None:
        gap = abs(norm_va - norm_vb)
        abs_tol, rel_tol = ontology.comparability_tolerance(qa)
        ont_tol = max(abs_tol, rel_tol * max(abs(norm_va), abs(norm_vb)))
        rec_tol = 0.0
        if a.tolerance is not None and math.isfinite(a.tolerance):
            rec_tol += abs(a.tolerance) * _unit_scale(ontology, qa, a.unit)
        if b.tolerance is not None and math.isfinite(b.tolerance):
            rec_tol += abs(b.tolerance) * _unit_scale(ontology, qa, b.unit)
        allowed_tol = max(ont_tol, rec_tol)
    else:
        va = _coerce_finite_float(a.value)
        vb = _coerce_finite_float(b.value)
        if va is None or vb is None:
            return PairVerdict(
                a_ref=a.ref,
                b_ref=b.ref,
                status="not_comparable",
                mismatch_factors=("unit_domain",),
                numeric_gap=None,
                notes=(*notes, "Non-finite numeric value."),
            )
        gap = abs(va - vb)
        rec_tol = (abs(a.tolerance) if a.tolerance is not None and math.isfinite(a.tolerance) else 0.0) + (
            abs(b.tolerance) if b.tolerance is not None and math.isfinite(b.tolerance) else 0.0
        )
        allowed_tol = rec_tol

    status = "comparable_consistent" if gap <= allowed_tol + 1e-12 else "comparable_conflict"
    return PairVerdict(
        a_ref=a.ref,
        b_ref=b.ref,
        status=status,
        mismatch_factors=(),
        numeric_gap=gap,
        notes=tuple(notes),
    )


def assess_pair(a: EvidenceRecord, b: EvidenceRecord, ontology: Ontology) -> PairVerdict:
    return _assess_pair(a, b, ontology)
