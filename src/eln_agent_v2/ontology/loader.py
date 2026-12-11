from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

DEFAULT_ONTOLOGY_PATH = Path(__file__).resolve().parent / "ontology.json"
DEFAULT_SITE_PROFILE = "strict_si"
SITE_PROFILE_ENV_VAR = "ELN_AGENT_SITE_PROFILE"

_VALID_VALUE_TYPES = frozenset({"numeric", "categorical"})
_VALID_ROLES = frozenset({"measurement", "condition", "metadata"})
_NAME_SPLIT_RE = re.compile(r"[\s\-_]+")
_UNIT_WS_RE = re.compile(r"\s+")


class OntologyValidationError(ValueError):
    pass


def _normalize_name(text: str) -> str:
    return _NAME_SPLIT_RE.sub(" ", text.strip()).casefold()


def _normalize_unit_token(unit: str) -> str:
    cleaned = _UNIT_WS_RE.sub("", unit.strip())
    cleaned = cleaned.replace("\u03bc", "\u00b5")
    cleaned = cleaned.replace("\u212b", "\u00c5")
    cleaned = cleaned.replace("\u2103", "\u00b0C")
    return cleaned


def _require_finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OntologyValidationError(f"{label} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise OntologyValidationError(f"{label} must be finite, got {value!r}")
    return num


@dataclass(frozen=True)
class UnitConversion:
    scale: float
    offset: float = 0.0
    target_unit: str | None = None


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    description: str
    quantities: tuple[str, ...]


@dataclass(frozen=True)
class SiteProfileSpec:
    name: str
    description: str
    default_substrates: dict[str, str]
    required_conditions: dict[str, dict[str, dict[str, Any]]]


@dataclass(frozen=True)
class SymbolDisambiguationSpec:
    symbol: str
    context_cues: tuple[str, ...]
    standard: str
    meaning: str
    not_meaning: str
    related_2d_profile_symbols: tuple[str, ...] = ()
    related_3d_areal_standard: str = ""
    related_3d_areal_symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuantitySpec:
    name: str
    canonical_unit: str
    value_type: Literal["numeric", "categorical"]
    role: Literal["measurement", "condition", "metadata"]
    unit_domain: str | None
    profiles: tuple[str, ...]
    synonyms: tuple[str, ...]
    unit_conversions: dict[str, UnitConversion]
    abs_tolerance: float
    rel_tolerance: float
    notes: str = ""
    preserve_unit: bool = False


@dataclass(frozen=True)
class Ontology:
    version: str
    profiles: dict[str, ProfileSpec]
    quantities: dict[str, QuantitySpec]
    source_path: Path
    _synonym_index: dict[str, str] = field(repr=False)
    site_profile: str = DEFAULT_SITE_PROFILE
    site_profile_spec: SiteProfileSpec = field(
        default_factory=lambda: SiteProfileSpec(
            name=DEFAULT_SITE_PROFILE,
            description="",
            default_substrates={},
            required_conditions={},
        )
    )
    symbol_disambiguation: dict[str, SymbolDisambiguationSpec] = field(default_factory=dict)

    def default_substrate_for(self, quantity_key: str | None) -> str | None:
        if quantity_key is None:
            return None
        for prof in self.profiles_for(quantity_key):
            sub = self.site_profile_spec.default_substrates.get(prof)
            if sub:
                return sub
        return None

    def required_condition_rule(self, quantity_key: str | None, condition_key: str) -> dict[str, Any] | None:
        if quantity_key is None:
            return None
        for prof in self.profiles_for(quantity_key):
            rules = self.site_profile_spec.required_conditions.get(prof)
            if rules and condition_key in rules:
                return rules[condition_key]
        return None

    def uses_legacy_xrr_nm_1to1(self) -> bool:
        spec = self.quantities.get("multilayer_period")
        if spec is None:
            return False
        conv = spec.unit_conversions.get("nm")
        return conv is not None and math.isclose(conv.scale, 1.0, rel_tol=1e-9, abs_tol=1e-12)

    def symbol_disambiguation_notes(self, text: str) -> list[dict[str, Any]]:
        if not text or not self.symbol_disambiguation:
            return []
        lower = text.casefold()
        out: list[dict[str, Any]] = []
        for sym, spec in self.symbol_disambiguation.items():
            if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", text):
                continue
            if any(cue.casefold() in lower for cue in spec.context_cues):
                out.append(
                    {
                        "symbol": spec.symbol,
                        "standard": spec.standard,
                        "meaning": spec.meaning,
                        "not_meaning": spec.not_meaning,
                        "related_2d_profile_symbols": list(spec.related_2d_profile_symbols),
                        "related_3d_areal_standard": spec.related_3d_areal_standard,
                        "related_3d_areal_symbols": list(spec.related_3d_areal_symbols),
                    }
                )
        return out

    def resolve_quantity(self, name_or_synonym: str) -> str | None:
        if not isinstance(name_or_synonym, str):
            return None
        key = _normalize_name(name_or_synonym)
        if not key:
            return None
        return self._synonym_index.get(key)

    def get_quantity(self, quantity_key: str) -> QuantitySpec:
        resolved = self.resolve_quantity(quantity_key)
        if resolved is None:
            raise KeyError(f"Unknown ontology quantity: {quantity_key!r}")
        return self.quantities[resolved]

    def canonical_unit(self, quantity_key: str) -> str:
        return self.get_quantity(quantity_key).canonical_unit

    def unit_domain(self, quantity_key: str) -> str | None:
        resolved = self.resolve_quantity(quantity_key)
        if resolved is None:
            return None
        return self.quantities[resolved].unit_domain

    def profile_for(self, quantity_key: str) -> str | None:
        resolved = self.resolve_quantity(quantity_key)
        if resolved is None:
            return None
        profiles = self.quantities[resolved].profiles
        return profiles[0] if profiles else None

    def profiles_for(self, quantity_key: str) -> tuple[str, ...]:
        resolved = self.resolve_quantity(quantity_key)
        if resolved is None:
            return ()
        return self.quantities[resolved].profiles

    def comparability_tolerance(self, quantity_key: str) -> tuple[float, float]:
        spec = self.get_quantity(quantity_key)
        return (spec.abs_tolerance, spec.rel_tolerance)

    def normalize_value(
        self,
        quantity_key: str,
        value: float,
        unit: str | None,
    ) -> tuple[float, str]:
        spec = self.get_quantity(quantity_key)
        if spec.value_type != "numeric":
            raise ValueError(f"Quantity {spec.name!r} is categorical and cannot be numerically normalized")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Quantity {spec.name!r} requires a finite numeric value, got {value!r}")
        numeric = float(value)
        if unit is None or not unit.strip():
            return (numeric, spec.canonical_unit)
        token = _normalize_unit_token(unit)
        conv = spec.unit_conversions.get(token)
        if conv is None:
            raise ValueError(
                f"Unsupported unit {unit!r} for quantity {spec.name!r} (canonical unit: {spec.canonical_unit!r})"
            )
        out_unit = (
            conv.target_unit
            if conv.target_unit is not None
            else (token if spec.preserve_unit else spec.canonical_unit)
        )
        return (numeric * conv.scale + conv.offset, out_unit)

    def condition_fields(self, profile: str | None = None) -> tuple[str, ...]:
        if profile is not None:
            if profile not in self.profiles:
                raise KeyError(f"Unknown profile: {profile!r}")
            candidates = self.profiles[profile].quantities
        else:
            candidates = tuple(self.quantities)
        return tuple(name for name in candidates if self.quantities[name].role == "condition")

    def measurement_fields(self, profile: str | None = None) -> tuple[str, ...]:
        if profile is not None:
            if profile not in self.profiles:
                raise KeyError(f"Unknown profile: {profile!r}")
            candidates = self.profiles[profile].quantities
        else:
            candidates = tuple(self.quantities)
        return tuple(name for name in candidates if self.quantities[name].role == "measurement")


def _parse_unit_conversions(q_name: str, raw_conversions: Any) -> dict[str, UnitConversion]:
    if not isinstance(raw_conversions, dict):
        raise OntologyValidationError(f"Quantity {q_name!r} 'unit_conversions' must be an object")
    conversions: dict[str, UnitConversion] = {}
    for unit_key, spec_val in raw_conversions.items():
        if not isinstance(unit_key, str):
            raise OntologyValidationError(f"Quantity {q_name!r} has non-string unit key: {unit_key!r}")
        norm_unit = _normalize_unit_token(unit_key) if unit_key else ""
        target_unit: str | None = None
        if isinstance(spec_val, dict):
            scale = _require_finite_number(spec_val.get("scale"), f"{q_name}.unit_conversions[{unit_key!r}].scale")
            offset = _require_finite_number(
                spec_val.get("offset", 0.0),
                f"{q_name}.unit_conversions[{unit_key!r}].offset",
            )
            if "target_unit" in spec_val and spec_val["target_unit"] is not None:
                raw_target = spec_val["target_unit"]
                if not isinstance(raw_target, str):
                    raise OntologyValidationError(
                        f"{q_name}.unit_conversions[{unit_key!r}].target_unit must be a string"
                    )
                target_unit = _normalize_unit_token(raw_target) if raw_target else ""
        else:
            scale = _require_finite_number(spec_val, f"{q_name}.unit_conversions[{unit_key!r}]")
            offset = 0.0
        if scale <= 0.0:
            raise OntologyValidationError(
                f"Quantity {q_name!r} unit {unit_key!r} conversion scale must be positive, got {scale!r}"
            )
        conversions[norm_unit] = UnitConversion(scale=scale, offset=offset, target_unit=target_unit)
    return conversions


def load_ontology(path: Path | None = None, *, site_profile: str | None = None) -> Ontology:
    target = Path(path) if path is not None else DEFAULT_ONTOLOGY_PATH
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise OntologyValidationError(f"Invalid JSON in ontology {target}: {exc}") from exc

    if not isinstance(raw, dict):
        raise OntologyValidationError("Ontology root must be a JSON object")

    version = raw.get("version")
    if not isinstance(version, str) or not version.strip():
        raise OntologyValidationError("Ontology requires a non-empty string 'version'")

    raw_profiles = raw.get("profiles")
    raw_quantities = raw.get("quantities")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        raise OntologyValidationError("Ontology requires a non-empty 'profiles' mapping")
    if not isinstance(raw_quantities, dict) or not raw_quantities:
        raise OntologyValidationError("Ontology requires a non-empty 'quantities' mapping")

    raw_site_profiles = raw.get("site_profiles")
    default_sp = str(raw.get("default_site_profile") or DEFAULT_SITE_PROFILE).strip() or DEFAULT_SITE_PROFILE
    env_sp = os.environ.get(SITE_PROFILE_ENV_VAR, "").strip()
    chosen_sp = (site_profile.strip() if isinstance(site_profile, str) and site_profile.strip() else (env_sp or default_sp))

    unit_overrides: dict[str, dict[str, Any]] = {}
    default_substrates: dict[str, str] = {}
    required_conditions: dict[str, dict[str, dict[str, Any]]] = {}
    sp_desc = ""
    if isinstance(raw_site_profiles, dict) and raw_site_profiles:
        if chosen_sp not in raw_site_profiles:
            raise OntologyValidationError(
                f"Unknown site_profile {chosen_sp!r}; expected one of {sorted(raw_site_profiles)}"
            )
        sp_body = raw_site_profiles[chosen_sp]
        if not isinstance(sp_body, dict):
            raise OntologyValidationError(f"site_profile {chosen_sp!r} must be an object")
        sp_desc = str(sp_body.get("description") or "")
        raw_uo = sp_body.get("unit_overrides") or {}
        if not isinstance(raw_uo, dict):
            raise OntologyValidationError(f"site_profile {chosen_sp!r} 'unit_overrides' must be an object")
        unit_overrides = raw_uo
        raw_ds = sp_body.get("default_substrates") or {}
        if not isinstance(raw_ds, dict):
            raise OntologyValidationError(f"site_profile {chosen_sp!r} 'default_substrates' must be an object")
        default_substrates = {str(k): str(v) for k, v in raw_ds.items() if isinstance(v, str) and v.strip()}
        raw_rc = sp_body.get("required_conditions") or {}
        if not isinstance(raw_rc, dict):
            raise OntologyValidationError(f"site_profile {chosen_sp!r} 'required_conditions' must be an object")
        required_conditions = raw_rc

    site_profile_spec = SiteProfileSpec(
        name=chosen_sp,
        description=sp_desc,
        default_substrates=default_substrates,
        required_conditions=required_conditions,
    )

    symbol_disambiguation: dict[str, SymbolDisambiguationSpec] = {}
    raw_sd = raw.get("symbol_disambiguation") or {}
    if isinstance(raw_sd, dict):
        for sym, body in raw_sd.items():
            if not isinstance(sym, str) or not sym.strip() or not isinstance(body, dict):
                raise OntologyValidationError(f"Invalid symbol_disambiguation entry: {sym!r}")
            cues = body.get("context_cues") or []
            if not isinstance(cues, list) or not all(isinstance(c, str) and c.strip() for c in cues):
                raise OntologyValidationError(f"symbol_disambiguation[{sym!r}] requires string 'context_cues'")
            symbol_disambiguation[sym] = SymbolDisambiguationSpec(
                symbol=sym,
                context_cues=tuple(cues),
                standard=str(body.get("standard") or ""),
                meaning=str(body.get("meaning") or ""),
                not_meaning=str(body.get("not_meaning") or ""),
                related_2d_profile_symbols=tuple(str(x) for x in (body.get("related_2d_profile_symbols") or [])),
                related_3d_areal_standard=str(body.get("related_3d_areal_standard") or ""),
                related_3d_areal_symbols=tuple(str(x) for x in (body.get("related_3d_areal_symbols") or [])),
            )

    profiles: dict[str, ProfileSpec] = {}
    quantity_profiles: dict[str, list[str]] = {name: [] for name in raw_quantities}

    for profile_name, profile_body in raw_profiles.items():
        if not isinstance(profile_name, str) or not profile_name.strip():
            raise OntologyValidationError(f"Invalid profile name: {profile_name!r}")
        if not isinstance(profile_body, dict):
            raise OntologyValidationError(f"Profile {profile_name!r} must be an object")
        desc = profile_body.get("description", "")
        if not isinstance(desc, str):
            raise OntologyValidationError(f"Profile {profile_name!r} description must be a string")
        q_list = profile_body.get("quantities")
        if not isinstance(q_list, list) or not q_list or not all(isinstance(q, str) and q for q in q_list):
            raise OntologyValidationError(f"Profile {profile_name!r} must declare a non-empty list of quantity names")
        seen_in_profile: set[str] = set()
        for q_name in q_list:
            if q_name not in raw_quantities:
                raise OntologyValidationError(f"Profile {profile_name!r} references undefined quantity {q_name!r}")
            if q_name in seen_in_profile:
                raise OntologyValidationError(f"Profile {profile_name!r} lists quantity {q_name!r} more than once")
            seen_in_profile.add(q_name)
            quantity_profiles[q_name].append(profile_name)
        profiles[profile_name] = ProfileSpec(
            name=profile_name,
            description=desc,
            quantities=tuple(q_list),
        )

    quantities: dict[str, QuantitySpec] = {}
    synonym_index: dict[str, str] = {}

    for q_name, q_body in raw_quantities.items():
        if not isinstance(q_name, str) or not q_name.strip():
            raise OntologyValidationError(f"Invalid quantity name: {q_name!r}")
        if not isinstance(q_body, dict):
            raise OntologyValidationError(f"Quantity {q_name!r} must be an object")
        if not quantity_profiles[q_name]:
            raise OntologyValidationError(f"Quantity {q_name!r} is not assigned to any profile")

        canonical_unit = q_body.get("canonical_unit")
        if not isinstance(canonical_unit, str):
            raise OntologyValidationError(f"Quantity {q_name!r} requires string 'canonical_unit'")
        canonical_unit = _normalize_unit_token(canonical_unit) if canonical_unit else ""

        value_type = q_body.get("value_type")
        if value_type not in _VALID_VALUE_TYPES:
            raise OntologyValidationError(f"Quantity {q_name!r} has invalid value_type: {value_type!r}")

        role = q_body.get("role")
        if role not in _VALID_ROLES:
            raise OntologyValidationError(f"Quantity {q_name!r} has invalid role: {role!r}")

        unit_domain = q_body.get("unit_domain")
        if unit_domain is not None and (not isinstance(unit_domain, str) or not unit_domain.strip()):
            raise OntologyValidationError(f"Quantity {q_name!r} has invalid unit_domain: {unit_domain!r}")

        raw_synonyms = q_body.get("synonyms", [])
        if not isinstance(raw_synonyms, list) or not all(isinstance(s, str) and s.strip() for s in raw_synonyms):
            raise OntologyValidationError(f"Quantity {q_name!r} 'synonyms' must be a list of non-empty strings")

        preserve_unit = q_body.get("preserve_unit", False)
        if not isinstance(preserve_unit, bool):
            raise OntologyValidationError(f"Quantity {q_name!r} 'preserve_unit' must be a boolean")

        raw_conversions = q_body.get("unit_conversions", {})
        conversions = _parse_unit_conversions(q_name, raw_conversions)
        if q_name in unit_overrides:
            override_convs = _parse_unit_conversions(q_name, unit_overrides[q_name])
            conversions.update(override_convs)

        if value_type == "numeric" and canonical_unit:
            canonical_conv = conversions.get(canonical_unit)
            if canonical_conv is None or canonical_conv.scale != 1.0 or canonical_conv.offset != 0.0:
                raise OntologyValidationError(
                    f"Numeric quantity {q_name!r} must define identity conversion for canonical_unit {canonical_unit!r}"
                )

        raw_tol = q_body.get("tolerance", {"abs": 0.0, "rel": 0.0})
        if not isinstance(raw_tol, dict):
            raise OntologyValidationError(f"Quantity {q_name!r} 'tolerance' must be an object")
        abs_tol = _require_finite_number(raw_tol.get("abs", 0.0), f"{q_name}.tolerance.abs")
        rel_tol = _require_finite_number(raw_tol.get("rel", 0.0), f"{q_name}.tolerance.rel")
        if abs_tol < 0.0 or rel_tol < 0.0:
            raise OntologyValidationError(
                f"Quantity {q_name!r} tolerances must be non-negative, got abs={abs_tol}, rel={rel_tol}"
            )

        notes = q_body.get("notes", "")
        if not isinstance(notes, str):
            raise OntologyValidationError(f"Quantity {q_name!r} 'notes' must be a string")

        for alias in (q_name, *raw_synonyms):
            norm_alias = _normalize_name(alias)
            existing = synonym_index.get(norm_alias)
            if existing is not None and existing != q_name:
                raise OntologyValidationError(
                    f"Synonym {alias!r} collides between quantities {existing!r} and {q_name!r}"
                )
            synonym_index[norm_alias] = q_name

        quantities[q_name] = QuantitySpec(
            name=q_name,
            canonical_unit=canonical_unit,
            value_type=value_type,
            role=role,
            unit_domain=unit_domain,
            profiles=tuple(quantity_profiles[q_name]),
            synonyms=tuple(raw_synonyms),
            unit_conversions=conversions,
            abs_tolerance=abs_tol,
            rel_tolerance=rel_tol,
            notes=notes,
            preserve_unit=preserve_unit,
        )

    return Ontology(
        version=version,
        profiles=profiles,
        quantities=quantities,
        source_path=target,
        _synonym_index=synonym_index,
        site_profile=chosen_sp,
        site_profile_spec=site_profile_spec,
        symbol_disambiguation=symbol_disambiguation,
    )
