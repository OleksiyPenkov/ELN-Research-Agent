from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SITE_PY = REPO_ROOT / "leaderboard" / "build_site.py"
LEADERBOARD_MD = REPO_ROOT / "LEADERBOARD.md"
DOCS_JSON = REPO_ROOT / "docs" / "leaderboard.json"
DOCS_HTML = REPO_ROOT / "docs" / "index.html"

RAW_INTERNAL_KEYS = (
    "B0_semantic",
    "B1_flat_rag",
    "B2_tool_llm",
    "V1_agent_claims",
    "V2_unguarded",
    "V2_guarded",
)

BANNED_TERMS = (
    re.compile(r"\bcoupons?\b", re.IGNORECASE),
    re.compile(r"\bneuro-symbolic\b", re.IGNORECASE),
    re.compile(r"\bsymbolic\b", re.IGNORECASE),
)


def test_build_site_generates_valid_outputs():
    proc = subprocess.run(
        [sys.executable, str(BUILD_SITE_PY)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert LEADERBOARD_MD.is_file()
    assert DOCS_JSON.is_file()
    assert DOCS_HTML.is_file()


def test_no_raw_internal_arm_keys_or_banned_terms_in_outputs():
    for path in (
        LEADERBOARD_MD,
        DOCS_JSON,
        DOCS_HTML,
        REPO_ROOT / "leaderboard" / "CONTRIBUTING.md",
        REPO_ROOT / "leaderboard" / "ROADMAP_V2_HARD.md",
    ):
        text = path.read_text(encoding="utf-8")
        for raw in RAW_INTERNAL_KEYS:
            assert raw not in text, f"{path.name} contains raw internal key {raw}"
        for pat in BANNED_TERMS:
            assert not pat.search(text), f"{path.name} contains banned term matching {pat.pattern}"


def test_docs_leaderboard_json_structure():
    payload = json.loads(DOCS_JSON.read_text(encoding="utf-8"))
    assert payload["benchmark_name"] == "ELN-ReasonBench-Open"
    assert len(payload["configs"]) == 6
    assert len(payload["entries"]) >= 3
    assert len(payload["temperature_sweep"]["rows"]) == 15


def test_embedded_js_passes_node_check(tmp_path: Path):
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")
    html_text = DOCS_HTML.read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html_text, flags=re.DOTALL)
    assert len(scripts) >= 1
    js_file = tmp_path / "embedded.js"
    js_file.write_text("\n".join(scripts), encoding="utf-8")
    proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_overall_score_calculation_and_rendering():
    sys.path.insert(0, str(REPO_ROOT / "leaderboard"))
    import build_site

    perfect = {
        "count": 36,
        "mean_f1": 0.95,
        "mean_numeric_fidelity": 0.95,
        "trap_pass_rate": 1.0,
        "total_false_contradictions": 0,
        "total_hallucinated_citations": 0,
        "first_pass_clean_rate": 0.90,
        "mean_elapsed_seconds": 30.0,
    }
    disc = {
        "count": 4,
        "mean_accepted": 1.5,
        "mean_rejected": 1.5,
        "total_leakage_violations": 0,
        "mean_elapsed_seconds": 150.0,
    }
    assert build_site.compute_integrity(perfect) == pytest.approx(1.0)
    assert build_site.compute_speed_score(0.0, 15.0) == pytest.approx(1.0)
    assert build_site.compute_speed_score(30.0, 15.0) == pytest.approx(0.5)
    assert build_site.compute_total_speed_score(perfect, disc, "track_a") == pytest.approx(0.5)
    assert build_site.compute_discovery_yield(disc) == pytest.approx(0.5)
    assert build_site.compute_qa_score(perfect, "track_a") == pytest.approx(92.0)
    assert build_site.compute_total_track_score(perfect, disc, "track_a") == pytest.approx(82.5)

    hallucinating = {
        "count": 36,
        "mean_f1": 0.80,
        "mean_numeric_fidelity": 0.90,
        "trap_pass_rate": 0.30,
        "total_false_contradictions": 10,
        "total_hallucinated_citations": 50,
    }
    assert build_site.compute_integrity(hallucinating) == pytest.approx(0.0)
    assert build_site.compute_qa_score(hallucinating) == pytest.approx(40.0 / 0.90)

    md_text = LEADERBOARD_MD.read_text(encoding="utf-8")
    assert "Overall Leaderboard" in md_text
    assert "First-Pass Clean" in md_text
    assert "Guarded Discovery" in md_text
    assert "Time / task" in md_text
    assert "Quantization Naming Decoder" in md_text
    assert "UD-Q4_K_XL" in md_text

    html_text = DOCS_HTML.read_text(encoding="utf-8")
    assert 'data-tab="overview"' in html_text
    assert 'data-tab="specs"' in html_text
    assert 'id="overview-chart"' in html_text
    assert 'id="overview-paired-chart"' in html_text
    assert "First-Pass Clean" in html_text
    assert "Guarded Discovery" in html_text
    assert "Time / task" in html_text
    assert "Quantization Naming Decoder" in html_text
    assert "UD-Q4_K_XL" in html_text

