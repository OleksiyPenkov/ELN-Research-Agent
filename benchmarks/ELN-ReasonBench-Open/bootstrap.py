from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = BENCH_DIR / "schema_format6.sql"
CATALOG_PATH = BENCH_DIR / "literature_catalog.json"
QA_SUITE_PATH = BENCH_DIR / "qa_suite.json"
DISCOVERY_TARGETS_PATH = BENCH_DIR / "discovery_targets.json"

LOCAL_PASSWORD_PLACEHOLDER = "$2b$10$OpenBenchmarkLocalSigningHashPlaceholder0000000000000"
DEFAULT_TS = "2026-06-01 00:00:00"


def _load_sibling_module(filename: str, mod_name: str):
    path = BENCH_DIR / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_filename(name: str) -> str:
    out = []
    for ch in name:
        if ord(ch) < 32 or ch in '"*/:<>?\\|':
            out.append("-")
        else:
            out.append(ch)
    return "".join(out)


def _seed_dictionaries(conn: sqlite3.Connection) -> None:
    conn.executemany(
        "INSERT INTO DBSettings (SettingKey, SettingValue) VALUES (?, ?)",
        [
            ("COMMUNITY_FORMAT_VERSION", "6"),
            ("COMMUNITY_ATTACHMENT_DIR", "..\\Files"),
        ],
    )

    conn.execute(
        """
        INSERT INTO Users (
            Id, Username, Password, FirstName, LastName, Email, Role,
            CreatedDate, IsArchived, SortOrder, TreeExpanded
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (1, "local", LOCAL_PASSWORD_PLACEHOLDER, "Open", "Benchmark", "open@example.org", 1, DEFAULT_TS, "F", 0, "T"),
    )

    conn.executemany(
        "INSERT INTO EquipmentTypes (Id, Type, Description, CreatedDate) VALUES (?, ?, ?, ?)",
        [
            (1, "Magnetron Sputtering", "PVD thin-film magnetron deposition system", DEFAULT_TS),
            (2, "X-Ray Reflectometer", "Cu Ka specular XRR metrology system", DEFAULT_TS),
            (3, "Nanoindenter", "Depth-sensing Berkovich nanoindentation tester", DEFAULT_TS),
            (4, "Tribometer", "Pin-on-disk wear and friction tester", DEFAULT_TS),
            (5, "Vacuum Furnace", "High-vacuum post-deposition annealing furnace", DEFAULT_TS),
        ],
    )

    conn.executemany(
        """
        INSERT INTO Equipments (
            Id, Model, Manufacturer, Location, BookingURL, InfoURL, Description, CreatedDate, EquipmentTypeId
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "MS-Dual-DC", "OpenVac", "Lab A", "", "", "DC_B magnetron coater for mirrors and coatings", DEFAULT_TS, 1),
            (2, "MS-RF-Bench", "OpenVac", "Lab A", "", "", "RF sputtering test bench", DEFAULT_TS, 1),
            (3, "XRR-CuKa-200", "OpenXRay", "Lab B", "", "", "High-resolution XRR diffractometer", DEFAULT_TS, 2),
            (4, "NanoInd-500", "OpenMech", "Lab C", "", "", "Berkovich nanoindenter", DEFAULT_TS, 3),
            (5, "TriboPin-300", "OpenMech", "Lab C", "", "", "Reciprocating/rotary tribometer", DEFAULT_TS, 4),
            (6, "VacAnneal-900", "OpenTherm", "Lab A", "", "", "High-vacuum annealing furnace", DEFAULT_TS, 5),
        ],
    )

    conn.executemany(
        """
        INSERT INTO ActionTypes (
            Id, Kind, ItemType, Title, Description, CreatedDate, EquipmentTypeId, EquipmentId
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, 0, 0, "Deposition", "Thin-film magnetron sputtering deposition", DEFAULT_TS, 1, 1),
            (2, 2, 2, "XRR Measurement", "X-ray reflectivity scan and fit", DEFAULT_TS, 2, 3),
            (3, 2, 2, "Stress Measurement", "Wafer curvature residual stress check", DEFAULT_TS, 2, 3),
            (4, 1, 3, "Nanoindentation", "Oliver-Pharr depth-sensing indentation", DEFAULT_TS, 3, 4),
            (5, 1, 3, "Tribology Test", "Pin-on-disk COF and wear rate test", DEFAULT_TS, 4, 5),
            (6, 0, 1, "Vacuum Annealing", "Isothermal vacuum heat treatment", DEFAULT_TS, 5, 6),
            (7, 5, 6, "Specimen Record", "Coated specimen tracking node", DEFAULT_TS, None, None),
            (8, 3, 9, "Summary Note", "Project-level synthesis wiki note", DEFAULT_TS, None, None),
        ],
    )

    conn.executemany(
        "INSERT INTO FileTypes (Id, Ext, Description, CreatedDate) VALUES (?, ?, ?, ?)",
        [
            (1, ".csv", "Comma-separated data table", DEFAULT_TS),
            (2, ".json", "Structured JSON measurement report", DEFAULT_TS),
            (3, ".txt", "Plain text process log", DEFAULT_TS),
        ],
    )

    conn.executemany(
        """
        INSERT INTO ValueTypes (
            Id, Symbol, Title, Units, Description, CatID, CreatedDate, RangeMin, RangeMax
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "Λ", "Period", "Å", "Multilayer bilayer period in Angstroms", 0, DEFAULT_TS, 5.0, 500.0),
            (2, "Λ", "Period", "nm", "Legacy nm-labeled XRR period storing Angstrom values 1:1", 0, DEFAULT_TS, 5.0, 500.0),
            (3, "d", "Thickness", "Å", "XRR single-layer or total stack thickness in Angstroms", 0, DEFAULT_TS, 1.0, 10000.0),
            (4, "σ", "Roughness", "Å", "XRR interfacial RMS roughness in Angstroms", 0, DEFAULT_TS, 0.0, 50.0),
            (5, "R", "Peak reflectivity", "%", "First-order Bragg peak reflectivity in percent", 0, DEFAULT_TS, 0.0, 100.0),
            (6, "S", "Residual stress", "MPa", "Signed thin-film residual stress in MPa", 0, DEFAULT_TS, -5000.0, 5000.0),
            (7, "W", "Power", "W", "Magnetron sputtering power", 0, DEFAULT_TS, 0.0, 2000.0),
            (8, "P", "Pressure", "Pa", "Working gas pressure in Pa", 0, DEFAULT_TS, 0.0, 100.0),
            (9, "t", "Time", "s", "Deposition or anneal duration", 0, DEFAULT_TS, 0.0, 100000.0),
            (10, "H", "Hardness", "GPa", "Nanoindentation hardness in GPa", 0, DEFAULT_TS, 0.0, 120.0),
            (11, "E", "Modulus", "GPa", "Elastic or reduced indentation modulus in GPa", 0, DEFAULT_TS, 0.0, 1000.0),
            (12, "F", "Indentation load", "N", "Maximum applied nanoindentation load in N", 0, DEFAULT_TS, 0.0, 10.0),
            (13, "h", "Coating thickness", "um", "Micro-scale total coating thickness in um", 0, DEFAULT_TS, 0.0, 100.0),
            (14, "T", "Anneal temperature", "C", "Post-deposition vacuum anneal temperature in C", 0, DEFAULT_TS, 0.0, 1500.0),
            (15, "μ", "COF", "", "Dimensionless steady-state coefficient of friction", 0, DEFAULT_TS, 0.0, 2.0),
            (16, "WR", "Wear rate", "mm3/(N*m)", "Specific wear rate in mm3/(N*m)", 0, DEFAULT_TS, 0.0, 1.0),
            (17, "V", "Bias voltage", "V", "DC negative substrate bias voltage", 0, DEFAULT_TS, -500.0, 0.0),
            (18, "F", "N2 flow", "sccm", "Reactive nitrogen gas flow rate", 0, DEFAULT_TS, 0.0, 200.0),
            (19, "N", "Periods", "", "Number of multilayer bilayer periods", 0, DEFAULT_TS, 1.0, 1000.0),
            (20, "χ²", "Chi2", "", "XRR fit goodness metric", 0, DEFAULT_TS, 0.0, 1000.0),
        ],
    )

    conn.executemany(
        """
        INSERT INTO ReaderValueMappings (
            Id, ReaderId, KeyPattern, ReaderUnits, ValueTypeId, Factor, Label
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "aps.xrcx", "Period", "A", 1, 1.0, "XRR Period"),
            (2, "aps.xrcx", "<Material> Roughness", "A", 4, 1.0, "XRR Roughness"),
            (3, "aps.mit", "Hardness", "GPa", 10, 1.0, "Hardness"),
            (4, "aps.mit", "Modulus", "GPa", 11, 1.0, "Modulus"),
            (5, "aps.zrw", "COF", "", 15, 1.0, "COF"),
        ],
    )

    conn.executemany(
        """
        INSERT INTO LinkTypes (Id, ForwardText, ReverseText, Description, SortOrder, CreatedDate)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "derived from", "source of", "Derived measurement or follow-up specimen", 1, DEFAULT_TS),
            (2, "replicate of", "replicated by", "Matched-condition experimental replicate", 2, DEFAULT_TS),
        ],
    )


def _insert_domain_spec(
    conn: sqlite3.Connection,
    spec: dict[str, Any],
    files_root: Path,
    tag_ids: dict[str, int],
) -> None:
    proj = spec["project"]
    conn.execute(
        """
        INSERT INTO Projects (
            Id, Title, FileFolder, Description, CreatedDate, CreatedBy,
            Expanded, IsArchived, SortOrder, Version, OwnerId
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            proj["id"],
            proj["title"],
            proj["file_folder"],
            proj["description"],
            proj["created_date"],
            1,
            "T",
            "F",
            proj["id"],
            1,
            1,
        ),
    )

    for folder in spec["folders"]:
        conn.execute(
            """
            INSERT INTO Folders (
                Id, ProjectID, ParentFolderID, Title, Description, CreatedDate,
                CreatedBy, Expanded, SortOrder, Version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                folder["id"],
                folder["project_id"],
                folder["parent_folder_id"],
                folder["title"],
                folder["description"],
                folder["created_date"],
                1,
                "T",
                folder["id"],
                1,
            ),
        )

    items_by_id: dict[int, dict[str, Any]] = {}
    for sort_idx, item in enumerate(spec["items"], start=1):
        items_by_id[item["id"]] = item
        conn.execute(
            """
            INSERT INTO Items (
                ID, ProjectID, FolderID, Level, Type, Title, Description, Properties,
                ParentID, ActionType, EquipmentId, CreatedDate, CreatedBy,
                Expanded, SortOrder, IsDeleted, Version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["id"],
                item["project_id"],
                item["folder_id"],
                item["level"],
                item["type"],
                item["title"],
                item["description"],
                item["properties"],
                item["parent_id"],
                item["action_type"],
                item["equipment_id"],
                item["created_date"],
                1,
                "T",
                sort_idx * 10,
                "F",
                1,
            ),
        )

        for tag_name in item.get("tags", []):
            if tag_name not in tag_ids:
                tid = len(tag_ids) + 1
                tag_ids[tag_name] = tid
                conn.execute(
                    "INSERT INTO Tags (Id, Name, Color, CreatedBy, CreatedDate) VALUES (?, ?, ?, ?, ?)",
                    (tid, tag_name, "#336699", 1, DEFAULT_TS),
                )
            conn.execute(
                "INSERT INTO ItemTags (ItemId, TagId, CreatedDate) VALUES (?, ?, ?)",
                (item["id"], tag_ids[tag_name], item["created_date"]),
            )

    for vid, item_id, type_id, rec_type, val, tol, desc, cdate, src_kind in spec["values"]:
        conn.execute(
            """
            INSERT INTO DataValues (
                Id, ItemID, TypeID, RecType, Value, Tolerance, Description,
                CreatedDate, CreatedBy, Version, SourceKind
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (vid, item_id, type_id, rec_type, val, tol, desc, cdate, 1, 1, src_kind),
        )

    ext_by_type = {1: ".csv", 2: ".json", 3: ".txt"}
    for fspec in spec["files"]:
        item = items_by_id[fspec["item_id"]]
        ext = ext_by_type[fspec["type_id"]]
        raw_bytes = fspec["content"].encode("utf-8")
        md5_hex = hashlib.md5(raw_bytes).hexdigest()

        item_folder_name = _clean_filename(f"[{item['id']:04d}]{item['title']}")
        file_full_name = f"[{fspec['id']:04d}]{fspec['title']}{ext}"
        rel_dir = files_root / "Projects" / _clean_filename(proj["file_folder"]) / item_folder_name
        rel_dir.mkdir(parents=True, exist_ok=True)
        (rel_dir / file_full_name).write_bytes(raw_bytes)

        conn.execute(
            """
            INSERT INTO Files (
                Id, Description, Title, Hash, CreatedDate, CreatedBy, TypeID, ItemID, Version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fspec["id"],
                fspec["description"],
                fspec["title"],
                md5_hex,
                fspec["created_date"],
                1,
                fspec["type_id"],
                fspec["item_id"],
                1,
            ),
        )

    for s in spec["series"]:
        conn.execute(
            """
            INSERT INTO Series (
                Id, ProjectId, Title, Purpose, Status, TargetFolderId,
                CreatedBy, CreatedDate, CreatedVia, Version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                s["id"],
                s["project_id"],
                s["title"],
                s["purpose"],
                s["status"],
                s["target_folder_id"],
                1,
                s["created_date"],
                0,
                1,
            ),
        )
        for fac in s["factors"]:
            conn.execute(
                """
                INSERT INTO SeriesFactors (
                    Id, SeriesId, ValueTypeId, RangeMin, RangeMax, SortOrder, EntryLabel
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fac["id"],
                    s["id"],
                    fac["value_type_id"],
                    fac["range_min"],
                    fac["range_max"],
                    fac["sort_order"],
                    fac["entry_label"],
                ),
            )
        for fx in s["fixed"]:
            conn.execute(
                """
                INSERT INTO SeriesFixedConditions (
                    Id, SeriesId, ValueTypeId, FixedValue, Tol, EntryLabel
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (fx["id"], s["id"], fx["value_type_id"], fx["fixed_value"], fx["tol"], fx["entry_label"]),
            )
        for col in s["columns"]:
            conn.execute(
                """
                INSERT INTO SeriesColumns (
                    SeriesId, RecType, ValueTypeId, SourceKey, ColumnRole, SortOrder, EntryLabel
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    s["id"],
                    col["rec_type"],
                    col["value_type_id"],
                    col["source_key"],
                    col["role"],
                    col["sort_order"],
                    col["entry_label"],
                ),
            )
        for slot in s["slots"]:
            conn.execute(
                """
                INSERT INTO SeriesSlots (Id, SeriesId, Origin, AddedBy, AddedDate, Reason)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (slot["id"], s["id"], slot["origin"], 1, s["created_date"], slot["reason"]),
            )
            for fac_id, lvl_val in slot["levels"].items():
                conn.execute(
                    """
                    INSERT INTO SeriesSlotLevels (SlotId, FactorId, LevelValue)
                    VALUES (?, ?, ?)
                    """,
                    (slot["id"], fac_id, lvl_val),
                )
            if slot["item_id"] is not None:
                conn.execute(
                    """
                    INSERT INTO SeriesMembers (
                        SeriesId, ItemId, SlotId, AttemptState, FailReason, AddedBy, AddedDate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (s["id"], slot["item_id"], slot["id"], 0, "", 1, s["created_date"]),
                )

    for hyp in spec["hypotheses"]:
        conn.execute(
            """
            INSERT INTO Hypotheses (
                Id, ProjectId, ParentId, Title, Statement, ChangeText, Status,
                Outcome, Conclusion, KeyValueTypeId, CreatedBy, CreatedDate,
                ContentHash, ModifiedDate, Version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                hyp["id"],
                hyp["project_id"],
                hyp["parent_id"],
                hyp["title"],
                hyp["statement"],
                hyp["change_text"],
                hyp["status"],
                hyp["outcome"],
                hyp["conclusion"],
                hyp["key_value_type_id"],
                1,
                hyp["created_date"],
                "",
                hyp["modified_date"],
                1,
            ),
        )
        for run_item_id, role in hyp["runs"]:
            conn.execute(
                """
                INSERT INTO HypothesisRuns (HypothesisId, ItemId, RunRole, AddedBy, AddedDate)
                VALUES (?, ?, ?, ?, ?)
                """,
                (hyp["id"], run_item_id, role, 1, hyp["created_date"]),
            )
        for ev in hyp["evidence"]:
            conn.execute(
                """
                INSERT INTO HypothesisEvidence (
                    HypothesisId, ItemId, ValueId, Note, ValueSnapshot, AddedBy, AddedDate
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hyp["id"],
                    ev["item_id"],
                    ev["value_id"],
                    ev["note"],
                    ev["snapshot"],
                    1,
                    hyp["modified_date"],
                ),
            )
        for old_st, new_st, ch_date, comment in hyp["history"]:
            conn.execute(
                """
                INSERT INTO HypothesisStatusHistory (
                    HypothesisId, OldStatus, NewStatus, ChangedBy, ChangedDate, Comment
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (hyp["id"], old_st, new_st, 1, ch_date, comment),
            )


def build_reasonbench_open(out_dir: Path, seed: int = 20261123) -> Path:
    root = Path(out_dir).resolve()
    db_dir = root / "DB"
    files_dir = root / "Files"
    upload_dir = root / "upload"

    db_dir.mkdir(parents=True, exist_ok=True)
    files_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)

    db_path = db_dir / "database.sqlite"
    for candidate in (
        db_path,
        Path(str(db_path) + "-wal"),
        Path(str(db_path) + "-shm"),
        Path(str(db_path) + "-journal"),
    ):
        if candidate.exists():
            candidate.unlink()

    s1_mod = _load_sibling_module("s1_mirrors_spec.py", "reasonbench_open_s1")
    s2_mod = _load_sibling_module("s2_coatings_spec.py", "reasonbench_open_s2")
    s1_spec = s1_mod.build_s1_spec()
    s2_spec = s2_mod.build_s2_spec()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")
        _seed_dictionaries(conn)
        tag_ids: dict[str, int] = {}
        _insert_domain_spec(conn, s1_spec, files_dir, tag_ids)
        _insert_domain_spec(conn, s2_spec, files_dir, tag_ids)
        conn.commit()
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("VACUUM;")
    finally:
        conn.close()

    qa_suite = json.loads(QA_SUITE_PATH.read_text(encoding="utf-8"))
    discovery_targets = json.loads(DISCOVERY_TARGETS_PATH.read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    manifest = {
        "benchmark": "ELN-ReasonBench-Open",
        "format_version": "6",
        "seed": int(seed),
        "paths": {
            "database": "DB/database.sqlite",
            "files": "Files",
            "upload": "upload",
        },
        "counts": {
            "projects": 2,
            "s1_items": len(s1_spec["items"]),
            "s2_items": len(s2_spec["items"]),
            "s1_values": len(s1_spec["values"]),
            "s2_values": len(s2_spec["values"]),
            "files": len(s1_spec["files"]) + len(s2_spec["files"]),
            "series": len(s1_spec["series"]) + len(s2_spec["series"]),
            "hypotheses": len(s1_spec["hypotheses"]) + len(s2_spec["hypotheses"]),
            "qa_questions": len(qa_suite),
            "discovery_targets": len(discovery_targets),
            "literature_items": len(catalog["items"]),
        },
        "hashes": {
            "schema_sha256": hashlib.sha256(schema_sql.encode("utf-8")).hexdigest(),
            "qa_suite_sha256": hashlib.sha256(QA_SUITE_PATH.read_bytes()).hexdigest(),
            "discovery_targets_sha256": hashlib.sha256(DISCOVERY_TARGETS_PATH.read_bytes()).hexdigest(),
            "literature_catalog_sha256": hashlib.sha256(CATALOG_PATH.read_bytes()).hexdigest(),
        },
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ELN-ReasonBench-Open format-6 SQLite notebook.")
    parser.add_argument("--out", required=True, help="Output notebook root directory.")
    parser.add_argument("--seed", type=int, default=20261123, help="Deterministic build seed.")
    args = parser.parse_args(argv)
    nb_root = build_reasonbench_open(Path(args.out), seed=args.seed)
    print(str(nb_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
