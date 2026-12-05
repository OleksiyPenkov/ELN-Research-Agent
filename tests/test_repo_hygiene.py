from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "prompts", "benchmarks", "leaderboard", "docs")

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("windows_drive_path", re.compile(r"(?<![A-Za-z])[A-Za-z]:\\[^\s\"'`]+")),
    ("macos_users_path", re.compile(r"/Us" + r"ers/")),
    ("eln_uri", re.compile(r"el" + r"n://[A-Za-z0-9_/\-]+")),
    ("internal_ip_10", re.compile(r"10\." + r"109\.")),
    ("internal_ip_192", re.compile(r"192\." + r"168\.")),
    ("spe_demo_id_b", re.compile(r"261014" + r"B")),
    ("spe_demo_id_a", re.compile(r"261015" + r"A")),
    ("banned_specimen_synonym", re.compile(r"\bcou" + r"pons?\b", re.IGNORECASE)),
]


def scan_directories(root: Path, dirs: tuple[str, ...] = SCAN_DIRS) -> list[str]:
    hits: list[str] = []
    for rel_dir in dirs:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            rel = path.relative_to(root).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                for label, pattern in FORBIDDEN_PATTERNS:
                    m = pattern.search(line)
                    if m:
                        hits.append(f"{rel}:{lineno}: [{label}] {m.group(0)}")
    return hits


def test_repo_has_no_workstation_paths_or_forbidden_terms():
    hits = scan_directories(REPO_ROOT)
    assert hits == []


def test_hygiene_scanner_flags_all_forbidden_patterns(tmp_path: Path):
    sample_dir = tmp_path / "src"
    sample_dir.mkdir()
    bad_file = sample_dir / "bad.py"
    bad_file.write_text(
        "\n".join(
            [
                'p1 = "C:\\\\Data\\\\file.txt"',
                'p2 = "/Us' + 'ers/alice/project"',
                'p3 = "el' + 'n://items/42"',
                'p4 = "http://10.' + '109.1.5:8000"',
                'p5 = "http://192.' + '168.1.10:8000"',
                'p6 = "261014' + 'B"',
                'p7 = "261015' + 'A"',
                'p8 = "coated cou' + 'pon specimen"',
            ]
        ),
        encoding="utf-8",
    )
    hits = scan_directories(tmp_path)
    labels = {h.split("[", 1)[1].split("]", 1)[0] for h in hits}
    assert labels == {label for label, _ in FORBIDDEN_PATTERNS}
