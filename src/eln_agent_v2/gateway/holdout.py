from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
_EXPLICIT_TEMP_C_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*(?:°\s*[Cc]|℃|deg\.?\s*[Cc]|degrees?\s*[Cc])(?![A-Za-z0-9])"
)
_BARE_TEMP_C_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*C(?![A-Za-z0-9])"
)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TEMP_SINGLE_TOKENS = frozenset({"temp", "temperature", "temperatures"})
_TEMP_COMPOUND_KEYS = frozenset(
    {
        "anneal_t",
        "t_anneal",
        "t_c",
        "t_k",
        "max_t",
        "min_t",
        "target_t",
        "setpoint_t",
        "substrate_t",
        "heater_t",
    }
)
_CELSIUS_UNITS = {"c", "°c", "degc", "deg c", "celsius", "℃"}
_KELVIN_UNITS = {"k", "kelvin"}
_TEXT_SCAN_KEYS = (
    "title",
    "name",
    "description",
    "notes",
    "statement",
    "purpose",
    "text",
    "body",
    "content",
    "snippet",
)


@dataclass(frozen=True)
class HoldoutSpec:
    allowed_projects: frozenset[int] | None = None
    cutoff_date: date | None = None
    excluded_folder_ids: frozenset[int] = frozenset()
    excluded_item_ids: frozenset[int] = frozenset()
    max_temperature_c: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed_projects": (
                sorted(int(x) for x in self.allowed_projects)
                if self.allowed_projects is not None
                else None
            ),
            "cutoff_date": self.cutoff_date.isoformat() if self.cutoff_date is not None else None,
            "excluded_folder_ids": sorted(int(x) for x in self.excluded_folder_ids),
            "excluded_item_ids": sorted(int(x) for x in self.excluded_item_ids),
            "max_temperature_c": float(self.max_temperature_c) if self.max_temperature_c is not None else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_json(cls, data: str | Mapping[str, Any]) -> HoldoutSpec:
        raw = json.loads(data) if isinstance(data, str) else dict(data)
        allowed_raw = raw.get("allowed_projects")
        cutoff_raw = raw.get("cutoff_date")
        max_temp_raw = raw.get("max_temperature_c")
        return cls(
            allowed_projects=(
                frozenset(int(x) for x in allowed_raw) if allowed_raw is not None else None
            ),
            cutoff_date=date.fromisoformat(cutoff_raw) if isinstance(cutoff_raw, str) and cutoff_raw else None,
            excluded_folder_ids=frozenset(int(x) for x in (raw.get("excluded_folder_ids") or ())),
            excluded_item_ids=frozenset(int(x) for x in (raw.get("excluded_item_ids") or ())),
            max_temperature_c=float(max_temp_raw) if max_temp_raw is not None else None,
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> HoldoutSpec:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def is_active(self) -> bool:
        return bool(
            self.allowed_projects is not None
            or self.cutoff_date is not None
            or self.excluded_folder_ids
            or self.excluded_item_ids
            or self.max_temperature_c is not None
        )

    def is_project_allowed(self, project_id: int | None) -> bool:
        if self.allowed_projects is None:
            return True
        if project_id is None:
            return False
        return int(project_id) in self.allowed_projects


def parse_date_value(raw: Any) -> date | None:
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if not isinstance(raw, str):
        return None
    m = _DATE_PREFIX_RE.match(raw.strip())
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


def parse_record_date(record: Mapping[str, Any]) -> date | None:
    for key in (
        "experiment_date",
        "date",
        "recorded_at",
        "created_at",
        "created_date",
        "timestamp",
        "updated_at",
        "modified_date",
    ):
        parsed = parse_date_value(record.get(key))
        if parsed is not None:
            return parsed
    return None


def _accept_celsius_value(val: float) -> float | None:
    if -273.15 <= val <= 4000.0:
        return val
    if val < -273.15 and abs(val) <= 4000.0:
        return abs(val)
    return None


def extract_temperatures_c_from_text(text: str) -> list[float]:
    temps: list[float] = []
    for pattern in (_EXPLICIT_TEMP_C_RE, _BARE_TEMP_C_RE):
        for m in pattern.finditer(text):
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            accepted = _accept_celsius_value(val)
            if accepted is not None:
                temps.append(accepted)
    return temps


def _key_tokens(key: str) -> list[str]:
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", key.strip())
    return _TOKEN_RE.findall(spaced.lower())


def _is_temp_key(key: str) -> bool:
    tokens = _key_tokens(key)
    if not tokens:
        return False
    if any(tok in _TEMP_SINGLE_TOKENS for tok in tokens):
        return True
    joined = "_".join(tokens)
    if joined in _TEMP_COMPOUND_KEYS:
        return True
    for i in range(len(tokens) - 1):
        if f"{tokens[i]}_{tokens[i + 1]}" in _TEMP_COMPOUND_KEYS:
            return True
    return False


def _is_kelvin_key(key: str) -> bool:
    tokens = _key_tokens(key)
    return bool(tokens and tokens[-1] in _KELVIN_UNITS)


def _extract_temps_from_mapping(mapping: Mapping[str, Any], out: list[float]) -> None:
    for k, v in mapping.items():
        ks = str(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if _is_temp_key(ks):
                val = float(v)
                if _is_kelvin_key(ks):
                    val -= 273.15
                if -273.15 <= val <= 4000.0:
                    out.append(val)
        elif isinstance(v, str):
            out.extend(extract_temperatures_c_from_text(v))
            if _is_temp_key(ks):
                try:
                    val = float(v.strip())
                    if _is_kelvin_key(ks):
                        val -= 273.15
                    if -273.15 <= val <= 4000.0:
                        out.append(val)
                except ValueError:
                    pass
        elif isinstance(v, Mapping):
            _extract_temps_from_mapping(v, out)


_VALUE_ROW_KEY_FIELDS = ("value_type", "type_name", "key", "key_name", "name", "label")


def _extract_temps_from_value_row(row: Mapping[str, Any], out: list[float]) -> None:
    key_strings = [str(row.get(k) or "") for k in _VALUE_ROW_KEY_FIELDS if row.get(k)]
    units = str(row.get("units") or row.get("unit") or "").strip().lower()
    for text_field in ("value", "label", "description"):
        tv = row.get(text_field)
        if isinstance(tv, str):
            out.extend(extract_temperatures_c_from_text(tv))
    if units and units not in (_CELSIUS_UNITS | _KELVIN_UNITS):
        return
    is_temp_label = any(_is_temp_key(ks) for ks in key_strings)
    if is_temp_label or units in _CELSIUS_UNITS:
        is_kelvin = units in _KELVIN_UNITS or (not units and any(_is_kelvin_key(ks) for ks in key_strings))
        for num_field in ("value", "range_min", "range_max"):
            raw_val = row.get(num_field)
            num: float | None = None
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                num = float(raw_val)
            elif isinstance(raw_val, str):
                try:
                    num = float(raw_val.strip())
                except ValueError:
                    num = None
            if num is not None:
                if is_kelvin:
                    num -= 273.15
                if -273.15 <= num <= 4000.0:
                    out.append(num)


def extract_max_temperature_c(
    record: Mapping[str, Any],
    values: Sequence[Mapping[str, Any]] | None = None,
) -> float | None:
    temps: list[float] = []
    for text_key in _TEXT_SCAN_KEYS:
        val = record.get(text_key)
        if isinstance(val, str) and val:
            temps.extend(extract_temperatures_c_from_text(val))

    tags = record.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str):
                temps.extend(extract_temperatures_c_from_text(tag))
            elif isinstance(tag, Mapping):
                for tk in ("name", "tag"):
                    tv = tag.get(tk)
                    if isinstance(tv, str):
                        temps.extend(extract_temperatures_c_from_text(tv))

    _extract_temps_from_mapping(record, temps)
    _extract_temps_from_value_row(record, temps)

    for nested_key in ("properties", "metadata", "specs", "factors", "fixed"):
        nested = record.get(nested_key)
        if isinstance(nested, Mapping):
            _extract_temps_from_mapping(nested, temps)
        elif isinstance(nested, list):
            for entry in nested:
                if isinstance(entry, str):
                    temps.extend(extract_temperatures_c_from_text(entry))
                elif isinstance(entry, Mapping):
                    _extract_temps_from_mapping(entry, temps)
                    _extract_temps_from_value_row(entry, temps)

    for list_key in ("entries", "passages"):
        entries = record.get(list_key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, str):
                    temps.extend(extract_temperatures_c_from_text(entry))
                elif isinstance(entry, Mapping):
                    _extract_temps_from_mapping(entry, temps)
                    _extract_temps_from_value_row(entry, temps)

    embedded_values = record.get("values")
    if isinstance(embedded_values, list):
        for row in embedded_values:
            if isinstance(row, Mapping):
                _extract_temps_from_value_row(row, temps)

    if values:
        for row in values:
            if isinstance(row, Mapping):
                _extract_temps_from_value_row(row, temps)

    return max(temps) if temps else None
