from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.mcp_client import MCPError, StdioMCP

_GENERIC_MATERIALS = frozenset({"", "unknown", "none", "n/a", "na", "null", "unspecified", "other"})
_MATERIAL_VALUE_KEYS = frozenset(
    {
        "material",
        "coating_material",
        "film_material",
        "layer_material",
        "multilayer",
        "multilayer_system",
        "composition",
        "alloy",
        "stack",
    }
)
_TAG_PREFIX_RE = re.compile(r"^(?:material|mat|coating|stack|composition)\s*[:=]\s*(.+)$", re.IGNORECASE)
_TEXT_LABELED_MATERIAL_RE = re.compile(
    r"\b(?:coating_material|film_material|layer_material|material|coating|composition|stack)\s*[:=]\s*([A-Za-z][A-Za-z0-9/.\-_+]{1,30})",
    re.IGNORECASE,
)
_MULTILAYER_PAIR_RE = re.compile(
    r"(?<![A-Za-z0-9/])((?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)/(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)(?:/(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*))*)(?![A-Za-z0-9/])"
)
_NON_MATERIAL_PAIRS = frozenset({"N/A", "I/O", "AC/DC", "DC/RF", "RF/DC", "UV/Vis", "Vis/NIR", "Pt/Ra", "Ra/Rq", "Sa/Sq"})
_SUBSTRATE_PHRASE_RE = re.compile(
    r"\b(?:on\s+(?:a\s+|an\s+|the\s+)?|substrate\s*[:=]?\s*)"
    r"(?:sapphire(?:\s*\(\s*Al2O3\s*\))?|Al2O3(?:\s*\(\s*sapphire\s*\))?|fused\s+silica|borosilicate(?:\s+glass)?|"
    r"float\s+glass|stainless\s+steel|(?:\d{3}L?\s+)?steel|SUS\s*\d{3}L?|\d{3}L?\s*SS|"
    r"silicon(?:\s+wafer)?|Si(?:\(\d{3}\))?(?:\s+wafer)?|glass|quartz)(?:\s+substrate)?(?![A-Za-z0-9_])"
    r"|\b(?:sapphire(?:\s*\(\s*Al2O3\s*\))?|Al2O3|fused\s+silica|borosilicate(?:\s+glass)?|"
    r"float\s+glass|stainless\s+steel|(?:\d{3}L?\s+)?steel|SUS\s*\d{3}L?|\d{3}L?\s*SS|"
    r"silicon(?:\s+wafer)?|Si(?:\(\d{3}\))?(?:\s+wafer)?|glass|quartz)\s+substrate\b",
    re.IGNORECASE,
)
_COATING_COMPOUND_RE = re.compile(
    r"\b("
    r"TiNiZr|TiZrNi|SiO2|Al2O3|B4C|SiC|Si3N4|TiN|CrN|TiAlN|ZrO2|HfO2|TiO2|MoSi2|WC|BN|DLC|graphene"
    r")\b",
    re.IGNORECASE,
)
_COMPOUND_OR_NAME_RE = re.compile(
    r"\b("
    r"TiNiZr|TiZrNi|SiO2|Al2O3|B4C|SiC|Si3N4|TiN|CrN|TiAlN|ZrO2|HfO2|TiO2|MoSi2|WC|BN|DLC|"
    r"fused silica|borosilicate|stainless steel|silicon|tungsten|molybdenum|"
    r"chromium|titanium|aluminum|aluminium|copper|nickel|sapphire|quartz|graphene"
    r")\b",
    re.IGNORECASE,
)
_KNOWN_MATERIAL_TAG_RE = re.compile(
    r"^(?:(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)/(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*)(?:/(?:[A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*)*))*|"
    r"TiNiZr|TiZrNi|SiO2|Al2O3|B4C|SiC|Si3N4|TiN|CrN|TiAlN|ZrO2|HfO2|TiO2|MoSi2|WC|BN|DLC)$"
)


@dataclass
class HarvestedProject:
    project_id: int
    project_title: str
    items: list[dict[str, Any]]
    values_by_item: dict[int, list[dict[str, Any]]]
    series: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    file_kv: dict[int, list[dict[str, Any]]]
    holdout_hash: str


def _unwrap_list(data: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [dict(x) for x in data if isinstance(x, Mapping)]
    if isinstance(data, Mapping):
        for key in keys:
            val = data.get(key)
            if isinstance(val, list):
                return [dict(x) for x in val if isinstance(x, Mapping)]
    return []


def _clean_material_candidate(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    if cleaned.lower() in _GENERIC_MATERIALS:
        return None
    return cleaned


def _extract_material_from_text(text: str) -> str | None:
    m = _TEXT_LABELED_MATERIAL_RE.search(text)
    if m:
        cand = _clean_material_candidate(m.group(1).rstrip(".,;)"))
        if cand:
            return cand
    for m in _MULTILAYER_PAIR_RE.finditer(text):
        cand = m.group(1)
        if cand not in _NON_MATERIAL_PAIRS:
            return cand
    without_substrate = _SUBSTRATE_PHRASE_RE.sub(" ", text)
    m = _COATING_COMPOUND_RE.search(without_substrate)
    if m:
        return m.group(1)
    m = _COMPOUND_OR_NAME_RE.search(without_substrate)
    if m:
        return m.group(1)
    return None


def _extract_material_from_item_self(item: Mapping[str, Any]) -> str | None:
    direct = _clean_material_candidate(item.get("material"))
    if direct:
        return direct

    for container_key in ("specs", "properties", "metadata"):
        container = item.get(container_key)
        if isinstance(container, Mapping):
            for key in ("material", "coating_material", "film_material", "composition", "multilayer"):
                cand = _clean_material_candidate(container.get(key))
                if cand:
                    return cand
        elif isinstance(container, str) and container.strip():
            m = _TEXT_LABELED_MATERIAL_RE.search(container)
            if m:
                cand = _clean_material_candidate(m.group(1).rstrip(".,;)"))
                if cand:
                    return cand

    raw_values = item.get("values")
    if isinstance(raw_values, list):
        for v in raw_values:
            if not isinstance(v, Mapping):
                continue
            vkey = str(v.get("value_type") or v.get("type_name") or v.get("key") or v.get("name") or "").strip().lower()
            if vkey in _MATERIAL_VALUE_KEYS:
                cand = _clean_material_candidate(str(v.get("value") or ""))
                if cand:
                    return cand

    raw_tags = item.get("tags")
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            tag_str = tag if isinstance(tag, str) else (str(tag.get("name") or tag.get("tag") or "") if isinstance(tag, Mapping) else "")
            tag_str = tag_str.strip()
            if not tag_str:
                continue
            m = _TAG_PREFIX_RE.match(tag_str)
            if m:
                cand = _clean_material_candidate(m.group(1))
                if cand:
                    return cand
            if _KNOWN_MATERIAL_TAG_RE.match(tag_str) and tag_str not in _NON_MATERIAL_PAIRS:
                return tag_str

    for text_key in ("title", "name", "description", "notes"):
        val = item.get(text_key)
        if isinstance(val, str) and val.strip():
            cand = _extract_material_from_text(val)
            if cand:
                return cand

    return None


def _normalize_file_kv(raw: Any, file_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    file_id = file_meta.get("id") if "id" in file_meta else file_meta.get("file_id")
    file_title = file_meta.get("title") or file_meta.get("filename") or ""
    rows: list[dict[str, Any]] = []

    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, Mapping):
                row = dict(entry)
                row.setdefault("file_id", file_id)
                if file_title:
                    row.setdefault("file_title", file_title)
                rows.append(row)
    elif isinstance(raw, Mapping):
        for list_key in ("key_values", "values", "entries", "rows", "items"):
            if isinstance(raw.get(list_key), list):
                for entry in raw[list_key]:
                    if isinstance(entry, Mapping):
                        row = dict(entry)
                        row.setdefault("file_id", file_id)
                        if file_title:
                            row.setdefault("file_title", file_title)
                        rows.append(row)
                return rows
        for dict_key in ("data", "key_values", "kv", "values"):
            if isinstance(raw.get(dict_key), Mapping):
                for k, v in raw[dict_key].items():
                    row = {"key": str(k), "value": v, "file_id": file_id}
                    if file_title:
                        row["file_title"] = file_title
                    rows.append(row)
                return rows
        skip = {"file_id", "item_id", "file_title", "filename", "status", "ok"}
        for k, v in raw.items():
            if k in skip:
                continue
            row = {"key": str(k), "value": v, "file_id": file_id}
            if file_title:
                row["file_title"] = file_title
            rows.append(row)

    return rows


def _flatten_eln2_xml_log(raw_log: str) -> str:
    text = (raw_log or "").strip()
    if not text:
        return ""
    if not text.startswith("<"):
        return text
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return text
    parts: list[str] = []
    for section in root:
        sec_tag = section.tag.replace("_", " ").strip()
        items: list[str] = []
        for child in section:
            if child.tag.lower() == "hr":
                continue
            val = (child.text or "").strip()
            if not val:
                continue
            unit = (child.attrib.get("unit") or "").strip()
            label = child.tag.replace("_", " ").strip()
            items.append(f"{label}: {val}{(' ' + unit) if unit else ''}")
        if items:
            parts.append(f"{sec_tag} ({', '.join(items)})")
    return "; ".join(parts)


_ELN2_OUTCOME_VAL_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)\s*(nm|µm|μm|um|GPa|MPa|%)\b",
    re.IGNORECASE,
)


def _eln2_outcome_quantity(unit: str) -> str:
    low = unit.casefold()
    if low in {"nm", "µm", "μm", "um"}:
        return "coating_thickness"
    if low in {"gpa", "mpa"}:
        return "hardness"
    if low == "%":
        return "peak_reflectivity"
    return "outcome_value"


class ElnGateway:
    def __init__(
        self,
        mcp: StdioMCP,
        holdout: HoldoutSpec | None = None,
        holdout_hash: str | None = None,
    ):
        self.mcp = mcp
        self.holdout = holdout
        self.holdout_hash = (
            holdout_hash
            if holdout_hash is not None
            else (holdout.sha256() if holdout is not None else HoldoutSpec().sha256())
        )
        self._available_tools: set[str] | None = None

    def _has_tool(self, name: str) -> bool:
        if self._available_tools is None:
            try:
                self._available_tools = {t["name"] for t in self.mcp.list_tools() if "name" in t}
            except MCPError:
                self._available_tools = set()
        return not self._available_tools or name in self._available_tools

    def list_projects(self, include_archived: bool = False) -> list[dict[str, Any]]:
        args: dict[str, Any] = {"include_archived": include_archived} if include_archived else {}
        try:
            res = self.mcp.call("list_projects", **args)
        except MCPError:
            if args:
                res = self.mcp.call("list_projects")
            else:
                raise
        return _unwrap_list(res, ("projects", "items", "results"))

    def search_semantic(
        self,
        query: str,
        project_id: int | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        args: dict[str, Any] = {"query": query, "top_k": limit}
        if project_id is not None:
            args["project_id"] = project_id
        res: Any = None
        if self._has_tool("search_semantic"):
            try:
                res = self.mcp.call("search_semantic", **args)
            except MCPError:
                res = None
        if res is None and self._has_tool("search"):
            s_args: dict[str, Any] = {"query": query}
            if project_id is not None:
                s_args["project_id"] = project_id
            res = self.mcp.call("search", **s_args)
        rows = _unwrap_list(res, ("groups", "results", "items", "hits"))
        return rows[:limit]

    def read_text_file(self, file_id: int) -> str | None:
        tool_name = (
            "extract_file_data"
            if self._has_tool("extract_file_data")
            else ("read_file_data" if self._has_tool("read_file_data") else None)
        )
        if tool_name is None:
            return None
        try:
            res = self.mcp.call(tool_name, file_id=int(file_id))
        except MCPError:
            return None
        if isinstance(res, str):
            text = res.strip()
            return text or None
        if isinstance(res, Mapping):
            data = res.get("data")
            if isinstance(data, Mapping):
                for key in ("body_md", "text", "content", "markdown"):
                    val = data.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            elif isinstance(data, str) and data.strip():
                return data.strip()
            for key in ("body_md", "text", "content", "markdown"):
                val = res.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None

    @staticmethod
    def resolve_material(item: dict[str, Any], parent: dict[str, Any] | None = None) -> str:
        cand = _extract_material_from_item_self(item)
        if cand:
            return cand
        if parent is not None:
            parent_cand = _extract_material_from_item_self(parent)
            if parent_cand:
                return parent_cand
        return "unspecified"

    def _harvest_eln2_project(self, project_id: int, project_title: str) -> HarvestedProject:
        folder_titles: dict[int, str] = {}
        if self._has_tool("list_folders"):
            try:
                raw_folders = self.mcp.call("list_folders", project_id=project_id)
                for f in _unwrap_list(raw_folders, ("folders", "items", "results")):
                    fid = f.get("id")
                    if fid is not None and not isinstance(fid, bool):
                        folder_titles[int(fid)] = str(f.get("title") or "").strip()
            except MCPError:
                pass

        raw_specs = self.mcp.call("list_specimens", project_id=project_id)
        spec_summaries = _unwrap_list(raw_specs, ("specimens", "items", "results"))
        items: list[dict[str, Any]] = []
        values_by_item: dict[int, list[dict[str, Any]]] = {}

        for summary in spec_summaries:
            sid_raw = summary.get("id") if "id" in summary else summary.get("specimen_id")
            if sid_raw is None or isinstance(sid_raw, bool):
                continue
            sid = int(sid_raw)
            spec = dict(summary)
            if self._has_tool("get_specimen"):
                try:
                    det = self.mcp.call("get_specimen", id=sid)
                    if isinstance(det, Mapping):
                        spec.update(det)
                except MCPError:
                    pass

            name = str(spec.get("name") or f"Specimen {sid}").strip()
            substrate = str(spec.get("substrate") or "").strip()
            comment = str(spec.get("comment") or "").strip()
            outcome = str(spec.get("outcome") or "").strip()
            folder_id = spec.get("folder_id")
            folder_title = folder_titles.get(int(folder_id), "") if isinstance(folder_id, int) else ""

            desc_parts: list[str] = []
            if comment:
                desc_parts.append(comment)
            if outcome:
                desc_parts.append(f"Outcome: {outcome}")

            vals: list[dict[str, Any]] = []
            files_list: list[dict[str, Any]] = []
            created_dates: list[str] = []
            seen_test_units: set[str] = set()

            if self._has_tool("list_experiments"):
                try:
                    exps = _unwrap_list(self.mcp.call("list_experiments", specimen_id=sid), ("experiments", "items", "results"))
                except MCPError:
                    exps = []
                for exp_s in exps:
                    eid_raw = exp_s.get("id")
                    if eid_raw is None or isinstance(eid_raw, bool):
                        continue
                    eid = int(eid_raw)
                    exp = dict(exp_s)
                    if self._has_tool("get_experiment"):
                        try:
                            edet = self.mcp.call("get_experiment", id=eid)
                            if isinstance(edet, Mapping):
                                exp.update(edet)
                        except MCPError:
                            pass
                    edate = str(exp.get("date") or "").strip()
                    if edate:
                        created_dates.append(edate)
                    enotes = str(exp.get("notes") or "").strip()
                    elog_flat = _flatten_eln2_xml_log(str(exp.get("log") or ""))
                    if enotes:
                        desc_parts.append(f"Experiment {eid} notes: {enotes}")
                    if elog_flat:
                        desc_parts.append(f"Experiment {eid} log: {elog_flat[:1000]}")
                    for idx, kp in enumerate(exp.get("key_parameters") or ()):
                        if not isinstance(kp, Mapping):
                            continue
                        pname = str(kp.get("name") or "").strip()
                        if not pname:
                            continue
                        pval = kp.get("value")
                        psval = str(kp.get("s_value") or "").strip()
                        punit = str(kp.get("unit") or "").strip()
                        vals.append(
                            {
                                "id": 10_000_000 + eid * 100 + idx,
                                "item_id": sid,
                                "rec_type": "EXP_CONDITION",
                                "value_type": pname,
                                "value": psval if psval else pval,
                                "units": punit,
                                "description": f"Experiment {eid} ({exp.get('type') or ''})".strip(),
                            }
                        )
                    for ef in exp.get("files") or ():
                        if isinstance(ef, Mapping) and ef.get("id") is not None:
                            files_list.append(
                                {
                                    "id": int(ef["id"]),
                                    "title": str(ef.get("file_name") or ""),
                                    "file_name": str(ef.get("file_name") or ""),
                                    "type": str(ef.get("type") or ""),
                                }
                            )

                    if self._has_tool("list_tests"):
                        try:
                            tests = _unwrap_list(
                                self.mcp.call("list_tests", experiment_id=eid, specimen_id=sid),
                                ("tests", "items", "results"),
                            )
                        except MCPError:
                            tests = []
                        for test_s in tests:
                            tid_raw = test_s.get("id")
                            if tid_raw is None or isinstance(tid_raw, bool):
                                continue
                            tid = int(tid_raw)
                            test = dict(test_s)
                            if self._has_tool("get_test"):
                                try:
                                    tdet = self.mcp.call("get_test", id=tid)
                                    if isinstance(tdet, Mapping):
                                        test.update(tdet)
                                except MCPError:
                                    pass
                            ttype = str(test.get("test_type") or "").strip()
                            tnotes = str(test.get("notes") or "").strip()
                            if tnotes:
                                desc_parts.append(f"Test {tid} ({ttype}) notes: {tnotes}")
                            for idx, kr in enumerate(test.get("key_results") or ()):
                                if not isinstance(kr, Mapping):
                                    continue
                                rname = str(kr.get("name") or "").strip()
                                if not rname:
                                    continue
                                rval = kr.get("value")
                                rsd = kr.get("sd")
                                runit = str(kr.get("unit") or "").strip()
                                rcomment = str(kr.get("comment") or "").strip()
                                tol = float(rsd) if isinstance(rsd, (int, float)) and float(rsd) > 0.0 else None
                                seen_test_units.add(runit.casefold())
                                r_vtype = rname
                                if rname.casefold() == "thickness" and "profil" in ttype.casefold():
                                    r_vtype = "coating_thickness"
                                elif rname.casefold() == "d" and "xrd" in ttype.casefold():
                                    r_vtype = "multilayer_period"
                                vals.append(
                                    {
                                        "id": 20_000_000 + tid * 100 + idx,
                                        "item_id": sid,
                                        "rec_type": "TEST_RESULT",
                                        "value_type": r_vtype,
                                        "value": rval,
                                        "units": runit,
                                        "tolerance": tol,
                                        "description": f"{ttype} {rname}" + (f" ({rcomment})" if rcomment else ""),
                                    }
                                )
                            for tf in test.get("files") or ():
                                if isinstance(tf, Mapping) and tf.get("id") is not None:
                                    files_list.append(
                                        {
                                            "id": int(tf["id"]),
                                            "title": str(tf.get("file_name") or ""),
                                            "file_name": str(tf.get("file_name") or ""),
                                            "type": str(tf.get("type") or ""),
                                        }
                                    )

            if outcome:
                for idx, m in enumerate(_ELN2_OUTCOME_VAL_RE.finditer(outcome)):
                    u_tok = m.group(2)
                    if u_tok.casefold() in seen_test_units:
                        continue
                    vals.append(
                        {
                            "id": 30_000_000 + sid * 10 + idx,
                            "item_id": sid,
                            "rec_type": "TEST_RESULT",
                            "value_type": _eln2_outcome_quantity(u_tok),
                            "value": float(m.group(1)),
                            "units": u_tok,
                            "description": f"Specimen outcome ({outcome})",
                        }
                    )

            prop_parts: list[str] = []
            if substrate:
                prop_parts.append(f"substrate: {substrate}")
            if folder_title:
                prop_parts.append(f"folder: {folder_title}")
            if outcome:
                prop_parts.append(f"outcome: {outcome}")

            item_dict: dict[str, Any] = {
                "id": sid,
                "project_id": int(project_id),
                "folder_id": folder_id,
                "item_type": "Specimen",
                "title": name,
                "description": "\n".join(desc_parts),
                "properties": "; ".join(prop_parts),
                "created_date": min(created_dates) if created_dates else "",
                "files": files_list,
                "values": vals,
            }
            mat = self.resolve_material(item_dict, None)
            if mat == "unspecified":
                proj_mat = _extract_material_from_text(project_title)
                if proj_mat:
                    mat = proj_mat
            item_dict["material"] = mat
            items.append(item_dict)
            values_by_item[sid] = vals

        return HarvestedProject(
            project_id=int(project_id),
            project_title=project_title,
            items=items,
            values_by_item=values_by_item,
            series=[],
            hypotheses=[],
            file_kv={},
            holdout_hash=self.holdout_hash,
        )

    def harvest_project(self, project_id: int) -> HarvestedProject:
        project_title = f"Project {project_id}"
        try:
            for proj in self.list_projects():
                pid = proj.get("id") if "id" in proj else proj.get("project_id")
                if pid is not None and int(pid) == int(project_id):
                    project_title = str(proj.get("title") or proj.get("name") or project_title)
                    break
        except MCPError:
            pass

        if self._has_tool("list_specimens") and not self._has_tool("list_items"):
            return self._harvest_eln2_project(int(project_id), project_title)

        try:
            raw_items = self.mcp.call("list_items", project_id=project_id, include_tags=True)
        except MCPError:
            raw_items = self.mcp.call("list_items", project_id=project_id)
        summary_items = _unwrap_list(raw_items, ("items", "results"))

        items: list[dict[str, Any]] = []
        items_by_id: dict[int, dict[str, Any]] = {}
        values_by_item: dict[int, list[dict[str, Any]]] = {}
        seen_values: dict[int, dict[tuple[Any, ...], dict[str, Any]]] = {}

        def _add_value(iid: int, row: Mapping[str, Any]) -> None:
            val_id = row.get("id") if "id" in row else row.get("value_id")
            if isinstance(val_id, str) and val_id.strip().lstrip("-").isdigit():
                val_id = int(val_id.strip())
            dedup_key = (
                ("id", int(val_id))
                if isinstance(val_id, int) and not isinstance(val_id, bool)
                else (
                    ("id", val_id)
                    if val_id is not None and not isinstance(val_id, bool)
                    else (
                        "sig",
                        row.get("value_type") or row.get("type_name") or row.get("type_title") or row.get("key"),
                        row.get("rec_type"),
                        str(row.get("value")),
                        row.get("units") or row.get("unit"),
                    )
                )
            )
            bucket = seen_values.setdefault(iid, {})
            existing = bucket.get(dedup_key)
            if existing is not None:
                for k, v in row.items():
                    if v is not None and (k not in existing or existing[k] is None or existing[k] == ""):
                        existing[k] = v
                return
            entry = dict(row)
            bucket[dedup_key] = entry
            values_by_item.setdefault(iid, []).append(entry)

        for summary in summary_items:
            iid_raw = summary.get("id") if "id" in summary else summary.get("item_id")
            if iid_raw is None:
                continue
            iid = int(iid_raw)
            merged = dict(summary)
            if self._has_tool("get_item"):
                try:
                    detail = self.mcp.call("get_item", item_id=iid)
                    if isinstance(detail, Mapping):
                        summary_tags = merged.get("tags")
                        merged.update(detail)
                        if not merged.get("tags") and summary_tags:
                            merged["tags"] = summary_tags
                except MCPError:
                    pass
            items.append(merged)
            items_by_id[iid] = merged
            values_by_item.setdefault(iid, [])
            if isinstance(merged.get("values"), list):
                for v in merged["values"]:
                    if isinstance(v, Mapping):
                        _add_value(iid, v)

        if self._has_tool("query_values"):
            try:
                raw_qv = self.mcp.call("query_values", project_id=project_id)
                for row in _unwrap_list(raw_qv, ("values", "results", "items")):
                    viid = row.get("item_id")
                    if viid is not None and int(viid) in items_by_id:
                        _add_value(int(viid), row)
            except MCPError:
                pass

        if self._has_tool("get_values"):
            for iid in items_by_id:
                try:
                    raw_gv = self.mcp.call("get_values", item_id=iid)
                    if isinstance(raw_gv, Mapping):
                        for list_key in ("values", "conditions", "results", "items"):
                            rows = raw_gv.get(list_key)
                            if isinstance(rows, list):
                                for row in rows:
                                    if isinstance(row, Mapping):
                                        _add_value(iid, row)
                    elif isinstance(raw_gv, list):
                        for row in raw_gv:
                            if isinstance(row, Mapping):
                                _add_value(iid, row)
                except MCPError:
                    continue

        for iid, item in items_by_id.items():
            parent_raw = item.get("parent_id") if "parent_id" in item else item.get("parent_item_id")
            parent_item = items_by_id.get(int(parent_raw)) if parent_raw is not None else None
            enriched_for_resolve = dict(item)
            if values_by_item.get(iid) and not enriched_for_resolve.get("values"):
                enriched_for_resolve["values"] = values_by_item[iid]
            parent_for_resolve: dict[str, Any] | None = None
            if parent_item is not None:
                parent_for_resolve = dict(parent_item)
                p_iid = int(parent_raw)
                if values_by_item.get(p_iid) and not parent_for_resolve.get("values"):
                    parent_for_resolve["values"] = values_by_item[p_iid]
            item["material"] = self.resolve_material(enriched_for_resolve, parent_for_resolve)

        series_list: list[dict[str, Any]] = []
        if self._has_tool("list_series"):
            try:
                raw_series = self.mcp.call("list_series", project_id=project_id)
                for s in _unwrap_list(raw_series, ("series", "items", "results")):
                    entry = dict(s)
                    sid = entry.get("id") if "id" in entry else entry.get("series_id")
                    if sid is not None and self._has_tool("get_series_table"):
                        try:
                            entry["table"] = self.mcp.call("get_series_table", series_id=int(sid))
                        except MCPError:
                            pass
                    series_list.append(entry)
            except MCPError:
                pass

        hypotheses_list: list[dict[str, Any]] = []
        if self._has_tool("list_hypotheses"):
            try:
                raw_hyps = self.mcp.call("list_hypotheses", project_id=project_id)
                for h in _unwrap_list(raw_hyps, ("hypotheses", "items", "results")):
                    entry = dict(h)
                    hid = entry.get("id") if "id" in entry else entry.get("hypothesis_id")
                    if hid is not None and self._has_tool("get_hypothesis"):
                        try:
                            detail = self.mcp.call("get_hypothesis", hypothesis_id=int(hid))
                            if isinstance(detail, Mapping):
                                entry.update(detail)
                        except MCPError:
                            pass
                    hypotheses_list.append(entry)
            except MCPError:
                pass

        file_kv: dict[int, list[dict[str, Any]]] = {}
        if self._has_tool("list_files") and self._has_tool("extract_file_key_values"):
            for iid in items_by_id:
                try:
                    raw_files = self.mcp.call("list_files", item_id=iid)
                except MCPError:
                    continue
                files = _unwrap_list(raw_files, ("files", "items", "results"))
                extracted_rows: list[dict[str, Any]] = []
                for fmeta in files:
                    fid = fmeta.get("id") if "id" in fmeta else fmeta.get("file_id")
                    if fid is None:
                        continue
                    try:
                        raw_kv = self.mcp.call("extract_file_key_values", file_id=int(fid))
                    except MCPError:
                        continue
                    extracted_rows.extend(_normalize_file_kv(raw_kv, fmeta))
                if extracted_rows:
                    file_kv[iid] = extracted_rows

        return HarvestedProject(
            project_id=int(project_id),
            project_title=project_title,
            items=items,
            values_by_item=values_by_item,
            series=series_list,
            hypotheses=hypotheses_list,
            file_kv=file_kv,
            holdout_hash=self.holdout_hash,
        )

    def harvest_projects(self, project_id: int | None = None) -> list[HarvestedProject]:
        if project_id is not None:
            return [self.harvest_project(project_id)]
        harvested: list[HarvestedProject] = []
        for proj in self.list_projects():
            pid = proj.get("id") if "id" in proj else proj.get("project_id")
            if pid is not None:
                harvested.append(self.harvest_project(int(pid)))
        return harvested
