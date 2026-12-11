from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eln_agent_v2.gateway.eln_gateway import _unwrap_list
from eln_agent_v2.mcp_client import CallLog, MCPError, StdioMCP
from eln_agent_v2.snapshot.exporter import l2_normalize, tokenize_term_weights

_SCHEMA_SQL = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE projects (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    owner TEXT NOT NULL,
    state INTEGER,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    folder TEXT NOT NULL,
    description TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE TABLE folders (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    specimen_count INTEGER,
    raw_json TEXT NOT NULL
);
CREATE TABLE specimens (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL,
    folder_id INTEGER,
    name TEXT NOT NULL,
    substrate TEXT NOT NULL,
    comment TEXT NOT NULL,
    outcome TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE TABLE experiments (
    id INTEGER PRIMARY KEY,
    specimen_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    exp_type TEXT NOT NULL,
    exp_date TEXT NOT NULL,
    equipment_id INTEGER,
    log TEXT NOT NULL,
    notes TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE TABLE experiment_parameters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL,
    specimen_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    value REAL,
    s_value TEXT NOT NULL,
    unit TEXT NOT NULL
);
CREATE TABLE tests (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL,
    specimen_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    test_type TEXT NOT NULL,
    test_date TEXT NOT NULL,
    file_ext TEXT NOT NULL,
    log TEXT NOT NULL,
    notes TEXT NOT NULL,
    raw_json TEXT NOT NULL
);
CREATE TABLE test_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    test_id INTEGER NOT NULL,
    experiment_id INTEGER NOT NULL,
    specimen_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    value REAL,
    sd REAL,
    unit TEXT NOT NULL,
    comment TEXT NOT NULL
);
CREATE TABLE files (
    id INTEGER NOT NULL,
    owner_kind TEXT NOT NULL,
    owner_id INTEGER NOT NULL,
    specimen_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    file_name TEXT NOT NULL,
    comment TEXT NOT NULL,
    file_type TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    PRIMARY KEY (owner_kind, id)
);
CREATE TABLE passages (
    passage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    specimen_id INTEGER NOT NULL,
    project_id INTEGER NOT NULL,
    source_kind TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    term_weights_json TEXT NOT NULL
);
CREATE VIRTUAL TABLE passages_fts USING fts5(
    title,
    text,
    content='passages',
    content_rowid='passage_id'
);
CREATE TABLE idf (
    term TEXT PRIMARY KEY,
    idf REAL NOT NULL
);
"""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def flatten_xml_log(raw_log: str) -> str:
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
            items.append(f"{label}={val}{(' ' + unit) if unit else ''}")
        if items:
            parts.append(f"{sec_tag}: {', '.join(items)}")
    return "; ".join(parts)


def export_eln2_snapshot(
    eln2_cmd: list[str],
    project_ids: list[int],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "eln2_snapshot.sqlite"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.executescript(_SCHEMA_SQL)

    counts: dict[str, int] = {
        "projects": 0,
        "folders": 0,
        "specimens": 0,
        "experiments": 0,
        "experiment_parameters": 0,
        "tests": 0,
        "test_results": 0,
        "files": 0,
        "passages": 0,
    }
    raw_passages: list[tuple[int, int, str, str, str]] = []
    target_set = {int(pid) for pid in project_ids}

    with StdioMCP("eln2", eln2_cmd, CallLog(), allowed_writes=set(), timeout=120.0) as mcp:
        all_projects = _unwrap_list(mcp.call("list_projects"), ("projects", "items", "results"))
        selected_projects = [
            p for p in all_projects if _as_int(p.get("id")) in target_set
        ]
        for proj in selected_projects:
            pid = int(proj["id"])
            conn.execute(
                "INSERT INTO projects(id, title, owner, state, start_date, end_date, folder, description, raw_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    pid,
                    str(proj.get("title") or ""),
                    str(proj.get("owner") or ""),
                    _as_int(proj.get("state")),
                    str(proj.get("start") or ""),
                    str(proj.get("end") or ""),
                    str(proj.get("folder") or ""),
                    str(proj.get("description") or ""),
                    json.dumps(proj, ensure_ascii=False),
                ),
            )
            counts["projects"] += 1

            try:
                raw_folders = mcp.call("list_folders", project_id=pid)
                folders = _unwrap_list(raw_folders, ("folders", "items", "results"))
            except MCPError:
                folders = []
            folder_titles: dict[int, str] = {}
            for fld in folders:
                fid = _as_int(fld.get("id"))
                if fid is None:
                    continue
                ftitle = str(fld.get("title") or "")
                folder_titles[fid] = ftitle
                conn.execute(
                    "INSERT OR REPLACE INTO folders(id, project_id, title, description, specimen_count, raw_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        fid,
                        pid,
                        ftitle,
                        str(fld.get("description") or ""),
                        _as_int(fld.get("specimen_count")),
                        json.dumps(fld, ensure_ascii=False),
                    ),
                )
                counts["folders"] += 1

            specimens = _unwrap_list(mcp.call("list_specimens", project_id=pid), ("specimens", "items", "results"))
            for spec_summary in specimens:
                sid = _as_int(spec_summary.get("id"))
                if sid is None:
                    continue
                detail = dict(spec_summary)
                try:
                    full_spec = mcp.call("get_specimen", id=sid)
                    if isinstance(full_spec, Mapping):
                        detail.update(full_spec)
                except MCPError:
                    pass
                detail["project_id"] = pid
                name = str(detail.get("name") or "")
                substrate = str(detail.get("substrate") or "")
                comment = str(detail.get("comment") or "")
                outcome = str(detail.get("outcome") or "")
                folder_id = _as_int(detail.get("folder_id")) or 0
                conn.execute(
                    "INSERT OR REPLACE INTO specimens(id, project_id, folder_id, name, substrate, comment, outcome, raw_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        sid,
                        pid,
                        folder_id,
                        name,
                        substrate,
                        comment,
                        outcome,
                        json.dumps(detail, ensure_ascii=False),
                    ),
                )
                counts["specimens"] += 1

                spec_lines: list[str] = [f"Specimen {name} (id={sid})"]
                if folder_id in folder_titles:
                    spec_lines.append(f"Folder: {folder_titles[folder_id]}")
                if substrate:
                    spec_lines.append(f"Substrate: {substrate}")
                if comment:
                    spec_lines.append(f"Comment: {comment}")
                if outcome:
                    spec_lines.append(f"Outcome: {outcome}")

                try:
                    exps = _unwrap_list(mcp.call("list_experiments", specimen_id=sid), ("experiments", "items", "results"))
                except MCPError:
                    exps = []
                for exp_summary in exps:
                    eid = _as_int(exp_summary.get("id"))
                    if eid is None:
                        continue
                    exp_full = dict(exp_summary)
                    try:
                        det = mcp.call("get_experiment", id=eid)
                        if isinstance(det, Mapping):
                            exp_full.update(det)
                    except MCPError:
                        pass
                    exp_title = str(exp_full.get("title") or "")
                    exp_type = str(exp_full.get("type") or "")
                    exp_date = str(exp_full.get("date") or "")
                    exp_log = str(exp_full.get("log") or "")
                    exp_notes = str(exp_full.get("notes") or "")
                    conn.execute(
                        "INSERT OR REPLACE INTO experiments("
                        "id, specimen_id, project_id, title, exp_type, exp_date, equipment_id, log, notes, raw_json"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            eid,
                            sid,
                            pid,
                            exp_title,
                            exp_type,
                            exp_date,
                            _as_int(exp_full.get("equipment_id")),
                            exp_log,
                            exp_notes,
                            json.dumps(exp_full, ensure_ascii=False),
                        ),
                    )
                    counts["experiments"] += 1

                    param_parts: list[str] = []
                    for kp in exp_full.get("key_parameters") or ():
                        if not isinstance(kp, Mapping):
                            continue
                        pname = str(kp.get("name") or "").strip()
                        pval = _as_float(kp.get("value"))
                        psval = str(kp.get("s_value") or "").strip()
                        punit = str(kp.get("unit") or "").strip()
                        conn.execute(
                            "INSERT INTO experiment_parameters("
                            "experiment_id, specimen_id, project_id, name, value, s_value, unit"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (eid, sid, pid, pname, pval, psval, punit),
                        )
                        counts["experiment_parameters"] += 1
                        disp = psval if psval else ("" if pval is None else f"{pval:g}")
                        param_parts.append(f"{pname}={disp}{(' ' + punit) if punit else ''}")

                    for ef in exp_full.get("files") or ():
                        if not isinstance(ef, Mapping):
                            continue
                        efid = _as_int(ef.get("id"))
                        if efid is None:
                            continue
                        conn.execute(
                            "INSERT OR REPLACE INTO files("
                            "id, owner_kind, owner_id, specimen_id, project_id, file_name, comment, file_type, raw_json"
                            ") VALUES (?, 'experiment', ?, ?, ?, ?, ?, ?, ?)",
                            (
                                efid,
                                eid,
                                sid,
                                pid,
                                str(ef.get("file_name") or ""),
                                str(ef.get("comment") or ""),
                                str(ef.get("type") or ""),
                                json.dumps(ef, ensure_ascii=False),
                            ),
                        )
                        counts["files"] += 1

                    flat_log = flatten_xml_log(exp_log)
                    exp_txt = " | ".join(
                        p
                        for p in (
                            f"Experiment {eid} ({exp_type} {exp_title})".strip(),
                            f"Date: {exp_date}" if exp_date else "",
                            f"Parameters: {', '.join(param_parts)}" if param_parts else "",
                            f"Notes: {exp_notes}" if exp_notes else "",
                            flat_log[:1200] if flat_log else "",
                        )
                        if p
                    )
                    spec_lines.append(exp_txt)

                    try:
                        tests = _unwrap_list(
                            mcp.call("list_tests", experiment_id=eid, specimen_id=sid),
                            ("tests", "items", "results"),
                        )
                    except MCPError:
                        tests = []
                    for test_summary in tests:
                        tid = _as_int(test_summary.get("id"))
                        if tid is None:
                            continue
                        test_full = dict(test_summary)
                        try:
                            tdet = mcp.call("get_test", id=tid)
                            if isinstance(tdet, Mapping):
                                test_full.update(tdet)
                        except MCPError:
                            pass
                        ttype = str(test_full.get("test_type") or "")
                        tdate = str(test_full.get("date") or "")
                        tlog = str(test_full.get("log") or "")
                        tnotes = str(test_full.get("notes") or "")
                        conn.execute(
                            "INSERT OR REPLACE INTO tests("
                            "id, experiment_id, specimen_id, project_id, test_type, test_date, file_ext, log, notes, raw_json"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                tid,
                                eid,
                                sid,
                                pid,
                                ttype,
                                tdate,
                                str(test_full.get("file_ext") or ""),
                                tlog,
                                tnotes,
                                json.dumps(test_full, ensure_ascii=False),
                            ),
                        )
                        counts["tests"] += 1

                        res_parts: list[str] = []
                        for kr in test_full.get("key_results") or ():
                            if not isinstance(kr, Mapping):
                                continue
                            rname = str(kr.get("name") or "").strip()
                            rval = _as_float(kr.get("value"))
                            rsd = _as_float(kr.get("sd"))
                            runit = str(kr.get("unit") or "").strip()
                            rcomment = str(kr.get("comment") or "").strip()
                            conn.execute(
                                "INSERT INTO test_results("
                                "test_id, experiment_id, specimen_id, project_id, name, value, sd, unit, comment"
                                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (tid, eid, sid, pid, rname, rval, rsd, runit, rcomment),
                            )
                            counts["test_results"] += 1
                            sd_str = f" +/- {rsd:g}" if rsd is not None and rsd > 0 else ""
                            v_str = "" if rval is None else f"{rval:g}"
                            res_parts.append(f"{rname}={v_str}{sd_str}{(' ' + runit) if runit else ''}")

                        for tf in test_full.get("files") or ():
                            if not isinstance(tf, Mapping):
                                continue
                            tfid = _as_int(tf.get("id"))
                            if tfid is None:
                                continue
                            conn.execute(
                                "INSERT OR REPLACE INTO files("
                                "id, owner_kind, owner_id, specimen_id, project_id, file_name, comment, file_type, raw_json"
                                ") VALUES (?, 'test', ?, ?, ?, ?, ?, ?, ?)",
                                (
                                    tfid,
                                    tid,
                                    sid,
                                    pid,
                                    str(tf.get("file_name") or ""),
                                    str(tf.get("comment") or ""),
                                    str(tf.get("type") or ""),
                                    json.dumps(tf, ensure_ascii=False),
                                ),
                            )
                            counts["files"] += 1

                        test_txt = " | ".join(
                            p
                            for p in (
                                f"Test {tid} ({ttype})",
                                f"Date: {tdate}" if tdate else "",
                                f"Results: {', '.join(res_parts)}" if res_parts else "",
                                f"Notes: {tnotes}" if tnotes else "",
                                flatten_xml_log(tlog)[:800] if tlog else "",
                            )
                            if p
                        )
                        spec_lines.append(test_txt)

                raw_passages.append((sid, pid, "specimen_bundle", name, "\n".join(spec_lines)))

    doc_tf: list[dict[str, float]] = []
    df_counter: Counter[str] = Counter()
    for _, _, _, title, text in raw_passages:
        tf = tokenize_term_weights(f"{title}\n{text}")
        doc_tf.append(tf)
        for term in tf:
            df_counter[term] += 1

    n_docs = max(1, len(raw_passages))
    idf_map = {term: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for term, df in df_counter.items()}
    for term, idf_val in idf_map.items():
        conn.execute("INSERT INTO idf(term, idf) VALUES (?, ?)", (term, idf_val))

    for (sid, pid, skind, title, text), tf in zip(raw_passages, doc_tf):
        tfidf = l2_normalize({t: w * idf_map[t] for t, w in tf.items() if t in idf_map})
        cur = conn.execute(
            "INSERT INTO passages(specimen_id, project_id, source_kind, title, text, term_weights_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (sid, pid, skind, title, text, json.dumps(tfidf, ensure_ascii=False)),
        )
        conn.execute(
            "INSERT INTO passages_fts(rowid, title, text) VALUES (?, ?, ?)",
            (cur.lastrowid, title, text),
        )
        counts["passages"] += 1

    exported_at = datetime.now(UTC).isoformat()
    conn.execute("INSERT INTO meta(key, value) VALUES ('schema', 'ELN2')")
    conn.execute("INSERT INTO meta(key, value) VALUES ('exported_at', ?)", (exported_at,))
    conn.execute("INSERT INTO meta(key, value) VALUES ('project_ids', ?)", (json.dumps(sorted(target_set)),))
    conn.commit()
    conn.close()

    manifest = {
        "schema": "ELN2",
        "exported_at": exported_at,
        "project_ids": sorted(target_set),
        "sqlite_path": str(db_path),
        "sqlite_sha256": _sha256_file(db_path),
        "counts": counts,
    }
    (out_dir / "eln2_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    import os

    parser = argparse.ArgumentParser(prog="eln_agent_v2.snapshot.eln2_exporter")
    parser.add_argument("--eln2-exe", default=os.environ.get("ELN2_MCP_EXE", ""))
    parser.add_argument("--projects", default="5,6,10")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    if not args.eln2_exe:
        raise SystemExit("--eln2-exe (or ELN2_MCP_EXE env var) is required")
    pids = [int(x.strip()) for x in args.projects.split(",") if x.strip()]
    manifest = export_eln2_snapshot([args.eln2_exe], pids, Path(args.out_dir))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
