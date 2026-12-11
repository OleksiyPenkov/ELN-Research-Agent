from __future__ import annotations

import datetime
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEADERBOARD_DIR = REPO_ROOT / "leaderboard"
ENTRIES_DIR = LEADERBOARD_DIR / "entries"
SCHEMA_PATH = LEADERBOARD_DIR / "schema.json"
TEMP_SWEEP_PATH = LEADERBOARD_DIR / "temperature_sweep.json"
QUANT_REF_PATH = LEADERBOARD_DIR / "quant_reference.json"
DOCS_DIR = REPO_ROOT / "docs"

FUNCTIONAL_CONFIGS = (
    "Search-only",
    "Standard RAG",
    "ReAct tool agent",
    "Typed-table filter",
    "Prompt-only agent",
    "Rule-guarded agent",
)

RAW_INTERNAL_KEYS = (
    "B0_semantic",
    "B1_flat_rag",
    "B2_tool_llm",
    "B3_text_to_sql",
    "A1_harvest_only",
    "A2_quote_prompt_only",
    "V1_agent_claims",
    "V2_unguarded",
    "V2_guarded",
)

QA_REQUIRED_FIELDS = (
    "count",
    "mean_recall",
    "mean_precision",
    "mean_f1",
    "mean_numeric_fidelity",
    "trap_pass_rate",
    "total_false_contradictions",
    "total_hallucinated_citations",
    "total_leakage_violations",
)

DISCOVERY_REQUIRED_FIELDS = (
    "count",
    "mean_accepted",
    "mean_rejected",
    "total_leakage_violations",
)


def validate_no_raw_keys(text: str, label: str) -> None:
    for raw in RAW_INTERNAL_KEYS:
        if raw in text:
            raise ValueError(f"{label} contains forbidden raw configuration key: {raw}")


def validate_qa_arm(arm_name: str, metrics: dict[str, Any], ctx: str) -> None:
    if arm_name not in FUNCTIONAL_CONFIGS:
        raise ValueError(f"{ctx}: unknown functional config {arm_name!r}")
    for key in QA_REQUIRED_FIELDS:
        if key not in metrics:
            raise ValueError(f"{ctx}.{arm_name}: missing {key}")
        val = metrics[key]
        if key in ("count", "total_false_contradictions", "total_hallucinated_citations", "total_leakage_violations"):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"{ctx}.{arm_name}.{key}: expected non-negative int")
        else:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{ctx}.{arm_name}.{key}: expected number in [0, 1]")
    if "first_pass_clean_rate" in metrics and metrics["first_pass_clean_rate"] is not None:
        fp_val = metrics["first_pass_clean_rate"]
        if not isinstance(fp_val, (int, float)) or isinstance(fp_val, bool) or not (0.0 <= float(fp_val) <= 1.0):
            raise ValueError(f"{ctx}.{arm_name}.first_pass_clean_rate: expected number in [0, 1]")


def validate_discovery_arm(arm_name: str, metrics: dict[str, Any], ctx: str) -> None:
    if arm_name not in FUNCTIONAL_CONFIGS:
        raise ValueError(f"{ctx}: unknown functional config {arm_name!r}")
    for key in DISCOVERY_REQUIRED_FIELDS:
        if key not in metrics:
            raise ValueError(f"{ctx}.{arm_name}: missing {key}")
        val = metrics[key]
        if key in ("count", "total_leakage_violations"):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(f"{ctx}.{arm_name}.{key}: expected non-negative int")
        else:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or float(val) < 0.0:
                raise ValueError(f"{ctx}.{arm_name}.{key}: expected non-negative number")


def validate_entry(entry: dict[str, Any], path: Path) -> None:
    ctx = path.name
    required = (
        "entry_id",
        "model_name",
        "model_family",
        "model_type",
        "status",
        "commit",
        "temperature",
        "seed",
        "submitted_at",
        "provenance",
        "tracks",
    )
    for key in required:
        if key not in entry:
            raise ValueError(f"{ctx}: missing required field {key!r}")
    if not re.match(r"^[a-z0-9][a-z0-9\-]*$", str(entry["entry_id"])):
        raise ValueError(f"{ctx}: invalid entry_id {entry['entry_id']!r}")
    if entry["model_type"] not in ("local-quantized", "proprietary-api", "open-weights-api"):
        raise ValueError(f"{ctx}: invalid model_type {entry['model_type']!r}")
    if entry["status"] not in ("complete", "running"):
        raise ValueError(f"{ctx}: invalid status {entry['status']!r}")
    if not re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", str(entry["submitted_at"])):
        raise ValueError(f"{ctx}: invalid submitted_at {entry['submitted_at']!r}")
    prov = entry["provenance"]
    for pkey in (
        "track_a_qa_sha256",
        "track_a_discovery_sha256",
        "track_b_qa_sha256",
        "track_b_discovery_sha256",
    ):
        if pkey not in prov:
            raise ValueError(f"{ctx}.provenance: missing {pkey!r}")
    tracks = entry["tracks"]
    for tname in ("track_a", "track_b"):
        if tname not in tracks:
            raise ValueError(f"{ctx}.tracks: missing {tname!r}")
        tr = tracks[tname]
        qa = tr.get("qa")
        disc = tr.get("discovery")
        if not isinstance(qa, dict) or not isinstance(disc, dict):
            raise ValueError(f"{ctx}.tracks.{tname}: missing qa or discovery object")
        if qa.get("status") not in ("complete", "running"):
            raise ValueError(f"{ctx}.tracks.{tname}.qa: invalid status")
        if qa.get("arms") is not None:
            for arm_name, metrics in qa["arms"].items():
                validate_qa_arm(arm_name, metrics, f"{ctx}.{tname}.qa.arms")
        if qa.get("full_arms") is not None:
            for arm_name, metrics in qa["full_arms"].items():
                validate_qa_arm(arm_name, metrics, f"{ctx}.{tname}.qa.full_arms")
        if disc.get("status") not in ("complete", "running"):
            raise ValueError(f"{ctx}.tracks.{tname}.discovery: invalid status")
        if disc.get("arms") is not None:
            for arm_name, metrics in disc["arms"].items():
                validate_discovery_arm(arm_name, metrics, f"{ctx}.{tname}.discovery.arms")


def validate_temp_sweep(data: dict[str, Any]) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("temperature_sweep.json must contain a 'rows' list")
    for idx, row in enumerate(data["rows"]):
        cfg = row.get("config")
        if cfg not in FUNCTIONAL_CONFIGS:
            raise ValueError(f"temperature_sweep.json row {idx}: invalid config {cfg!r}")
        for key in ("temperature", "n", "f1_mean", "num_fidelity_mean", "trap_pass_mean"):
            if key not in row:
                raise ValueError(f"temperature_sweep.json row {idx}: missing {key!r}")


def compute_integrity(metrics: dict[str, Any]) -> float:
    n = int(metrics.get("count", 0) or 0)
    if n <= 0:
        return 0.0
    fc = int(metrics.get("total_false_contradictions", 0) or 0)
    hc = int(metrics.get("total_hallucinated_citations", 0) or 0)
    return max(0.0, 1.0 - (fc + hc) / n)


def compute_first_pass_clean(metrics: dict[str, Any]) -> float:
    fp = metrics.get("first_pass_clean_rate")
    if fp is not None and not isinstance(fp, bool):
        return max(0.0, min(1.0, float(fp)))
    return float(metrics["mean_numeric_fidelity"]) * float(metrics["trap_pass_rate"]) * compute_integrity(metrics)


def compute_speed_score(mean_elapsed_seconds: float | int | None, ref_seconds: float = 15.0) -> float | None:
    if mean_elapsed_seconds is None or isinstance(mean_elapsed_seconds, bool):
        return None
    t = max(0.0, float(mean_elapsed_seconds))
    if t <= 0.0:
        return 1.0
    return min(1.0, float(ref_seconds) / t)


SPEED_REF_SECONDS: dict[tuple[str, str], float] = {
    ("track_a", "qa"): 15.0,
    ("track_b", "qa"): 45.0,
    ("track_a", "discovery"): 75.0,
    ("track_b", "discovery"): 155.0,
}


def compute_total_speed_score(
    qa_metrics: dict[str, Any] | None,
    disc_metrics: dict[str, Any] | None,
    track_key: str = "track_a",
) -> float | None:
    qa_spd = compute_speed_score(
        qa_metrics.get("mean_elapsed_seconds") if qa_metrics else None,
        SPEED_REF_SECONDS[(track_key, "qa")],
    )
    disc_spd = compute_speed_score(
        disc_metrics.get("mean_elapsed_seconds") if disc_metrics else None,
        SPEED_REF_SECONDS[(track_key, "discovery")],
    )
    if qa_spd is not None and disc_spd is not None:
        return 0.75 * qa_spd + 0.25 * disc_spd
    return qa_spd if qa_spd is not None else disc_spd


def compute_discovery_yield(disc_metrics: dict[str, Any] | None) -> float | None:
    if not disc_metrics:
        return None
    return min(1.0, max(0.0, float(disc_metrics["mean_accepted"]) / 3.0))


def compute_quality_score(metrics: dict[str, Any]) -> float:
    integrity = compute_integrity(metrics)
    return (
        float(metrics["mean_f1"])
        + float(metrics["mean_numeric_fidelity"])
        + float(metrics["trap_pass_rate"])
        + integrity
    ) / 4.0


def compute_qa_score(metrics: dict[str, Any] | None, track_key: str = "track_a") -> float | None:
    if not metrics:
        return None
    integrity = compute_integrity(metrics)
    fp = compute_first_pass_clean(metrics)
    base90 = (
        20.0 * float(metrics["mean_f1"])
        + 20.0 * float(metrics["mean_numeric_fidelity"])
        + 20.0 * float(metrics["trap_pass_rate"])
        + 20.0 * integrity
        + 10.0 * fp
    )
    speed = compute_speed_score(metrics.get("mean_elapsed_seconds"), SPEED_REF_SECONDS[(track_key, "qa")])
    if speed is None:
        return base90 / 0.90
    return base90 + 10.0 * speed


def compute_track_score(metrics: dict[str, Any] | None, track_key: str = "track_a") -> float | None:
    return compute_qa_score(metrics, track_key)


def compute_total_track_score(
    qa_metrics: dict[str, Any] | None,
    disc_metrics: dict[str, Any] | None,
    track_key: str = "track_a",
) -> float | None:
    if not qa_metrics or not disc_metrics:
        return None
    integrity = compute_integrity(qa_metrics)
    fp = compute_first_pass_clean(qa_metrics)
    disc_yield = compute_discovery_yield(disc_metrics)
    if disc_yield is None:
        return None
    base90 = (
        15.0 * float(qa_metrics["mean_f1"])
        + 15.0 * float(qa_metrics["mean_numeric_fidelity"])
        + 15.0 * float(qa_metrics["trap_pass_rate"])
        + 15.0 * integrity
        + 10.0 * fp
        + 20.0 * disc_yield
    )
    speed = compute_total_speed_score(qa_metrics, disc_metrics, track_key)
    if speed is None:
        return base90 / 0.90
    return base90 + 10.0 * speed


def compute_entry_overall_score(entry: dict[str, Any]) -> float | None:
    ta_rg_qa = (entry["tracks"]["track_a"]["qa"].get("arms") or {}).get("Rule-guarded agent")
    ta_rg_disc = (entry["tracks"]["track_a"]["discovery"].get("arms") or {}).get("Rule-guarded agent")
    tb_rg_qa = (entry["tracks"]["track_b"]["qa"].get("arms") or {}).get("Rule-guarded agent")
    tb_rg_disc = (entry["tracks"]["track_b"]["discovery"].get("arms") or {}).get("Rule-guarded agent")
    ta_s = compute_total_track_score(ta_rg_qa, ta_rg_disc, "track_a")
    tb_s = compute_total_track_score(tb_rg_qa, tb_rg_disc, "track_b")
    if ta_s is not None and tb_s is not None:
        return (ta_s + tb_s) / 2.0
    return tb_s if tb_s is not None else ta_s


def sort_key_entry(entry: dict[str, Any]) -> tuple[int, float, float, float, str]:
    is_complete = 0 if entry["status"] == "complete" else 1
    ov = compute_entry_overall_score(entry)
    tb_qa = entry["tracks"]["track_b"]["qa"].get("arms") or {}
    tb_disc = entry["tracks"]["track_b"]["discovery"].get("arms") or {}
    ta_qa = entry["tracks"]["track_a"]["qa"].get("arms") or {}
    ta_disc = entry["tracks"]["track_a"]["discovery"].get("arms") or {}
    tb_s = compute_total_track_score(tb_qa.get("Rule-guarded agent"), tb_disc.get("Rule-guarded agent"), "track_b")
    ta_s = compute_total_track_score(ta_qa.get("Rule-guarded agent"), ta_disc.get("Rule-guarded agent"), "track_a")
    return (
        is_complete,
        -(ov if ov is not None else -1.0),
        -(tb_s if tb_s is not None else -1.0),
        -(ta_s if ta_s is not None else -1.0),
        entry["model_name"],
    )


def fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def fmt_dec(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def fmt_int(val: int | None) -> str:
    if val is None:
        return "—"
    return str(val)


def fmt_sec(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.1f} s"


def build_track_markdown(entries: list[dict[str, Any]], track_key: str, title: str) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| Model | Status | Total Score | QA Score | First-Pass Clean | Trap Pass | QA F1 | Time / task | Discovery Accepted | Discovery Rejected | Leaks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sorted_entries = sorted(
        entries,
        key=lambda e: (
            0 if e["tracks"][track_key]["qa"].get("status") == "complete" else 1,
            -(
                compute_total_track_score(
                    (e["tracks"][track_key]["qa"].get("arms") or {}).get("Rule-guarded agent"),
                    (e["tracks"][track_key]["discovery"].get("arms") or {}).get("Rule-guarded agent"),
                    track_key,
                )
                or -1.0
            ),
            e["model_name"],
        ),
    )
    for entry in sorted_entries:
        tr = entry["tracks"][track_key]
        qa = tr["qa"]
        disc = tr["discovery"]
        qa_arms = qa.get("arms") or {}
        disc_arms = disc.get("arms") or {}
        rg_qa = qa_arms.get("Rule-guarded agent")
        rg_disc = disc_arms.get("Rule-guarded agent")
        status_label = "Complete" if entry["status"] == "complete" else "Running"
        tot_str = fmt_dec(compute_total_track_score(rg_qa, rg_disc, track_key), 1)
        qa_str = fmt_dec(compute_qa_score(rg_qa, track_key), 1)
        fp_str = fmt_pct(compute_first_pass_clean(rg_qa)) if rg_qa else "—"
        trap = fmt_pct(rg_qa["trap_pass_rate"]) if rg_qa else "—"
        f1 = fmt_dec(rg_qa["mean_f1"]) if rg_qa else "—"
        t_str = fmt_sec(rg_qa.get("mean_elapsed_seconds")) if rg_qa else "—"
        acc = fmt_dec(rg_disc["mean_accepted"], 2) if rg_disc else "—"
        rej = fmt_dec(rg_disc["mean_rejected"], 2) if rg_disc else "—"
        leaks_qa = rg_qa["total_leakage_violations"] if rg_qa else None
        leaks_disc = rg_disc["total_leakage_violations"] if rg_disc else None
        if leaks_qa is not None and leaks_disc is not None:
            leaks = str(leaks_qa + leaks_disc)
        elif leaks_qa is not None:
            leaks = str(leaks_qa)
        else:
            leaks = "—"
        lines.append(
            f"| {entry['model_name']} | {status_label} | {tot_str} | {qa_str} | {fp_str} | {trap} | {f1} | {t_str} | {acc} | {rej} | {leaks} |"
        )
    lines.append("")
    return lines


def _format_commit_badge(entries: list[dict[str, Any]]) -> str:
    commits = sorted({str(e.get("commit") or "").strip() for e in entries if e.get("commit")})
    if not commits:
        return "unknown"
    return " / ".join(commits)


def render_markdown(
    entries: list[dict[str, Any]],
    temp_sweep: dict[str, Any],
    quant_ref: dict[str, Any],
    generated_at: str,
) -> str:
    commits_text = _format_commit_badge(entries)
    lines = [
        "# ELN-ReasonBench-Open Leaderboard",
        "",
        f"Deterministic benchmark results (`T = 0.0`, `seed = 1`, commit `{commits_text}`), generated `{generated_at}`.",
        "",
        "## Overall Leaderboard (Rule-Guarded System, 0–100)",
        "",
        "- **Total Score (7-pillar, 0–100):** `15*F1 + 15*Num. Fidelity + 15*Trap Pass + 15*Integrity + 10*First-Pass Clean + 20*Guarded Discovery + 10*Speed`, where `Integrity = max(0, 1 - (FC + Halluc. Cit.) / n)`, `Guarded Discovery = min(1, mean_accepted / 3.0)`, and `Speed = 0.75*min(1, ref_qa / t_qa) + 0.25*min(1, ref_disc / t_disc)` (`ref_qa = 15 s` TA / `45 s` TB, `ref_disc = 75 s` TA / `155 s` TB). Combined Overall Score averages Track A and Track B when both are complete.",
        "- **QA Score (6-pillar, 0–100):** `20*F1 + 20*Num. Fidelity + 20*Trap Pass + 20*Integrity + 10*First-Pass Clean + 10*Speed_QA` (used for cross-configuration `ReAct tool agent` vs. `Rule-guarded agent` comparison).",
        "",
        "| Rank | Model | Params (Tot / Act) | Quant & Size | Status | Overall Score | Track A Score | Track B Score | ReAct -> Guarded QA | First-Pass Clean (TA / TB) | Disc. Acc. (TA / TB) | Time / task (TA / TB) |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, entry in enumerate(entries, start=1):
        status_label = "Complete" if entry["status"] == "complete" else "Running"
        sp = entry.get("specs") or {}
        params_str = f"{sp.get('params_total', '—')} / {sp.get('params_active', '—')}" if sp else "—"
        q_str = f"{entry.get('quantization') or '—'} ({sp.get('weights_gb', '—')})" if sp else (entry.get("quantization") or "—")
        ta_rg = (entry["tracks"]["track_a"]["qa"].get("arms") or {}).get("Rule-guarded agent")
        tb_rg = (entry["tracks"]["track_b"]["qa"].get("arms") or {}).get("Rule-guarded agent")
        ta_d = (entry["tracks"]["track_a"]["discovery"].get("arms") or {}).get("Rule-guarded agent")
        tb_d = (entry["tracks"]["track_b"]["discovery"].get("arms") or {}).get("Rule-guarded agent")
        ta_s = compute_total_track_score(ta_rg, ta_d, "track_a")
        tb_s = compute_total_track_score(tb_rg, tb_d, "track_b")
        ov_s = compute_entry_overall_score(entry)
        re_qa = entry.get("react_qa_score")
        rg_qa_s = entry.get("guarded_qa_score")
        qa_pair = f"{fmt_dec(re_qa, 1)} -> {fmt_dec(rg_qa_s, 1)}" if (re_qa is not None and rg_qa_s is not None) else fmt_dec(rg_qa_s, 1)
        fp_ta = fmt_pct(compute_first_pass_clean(ta_rg)) if ta_rg else "—"
        fp_tb = fmt_pct(compute_first_pass_clean(tb_rg)) if tb_rg else "—"
        da_ta = fmt_dec(ta_d["mean_accepted"], 2) if ta_d else "—"
        da_tb = fmt_dec(tb_d["mean_accepted"], 2) if tb_d else "—"
        ta_t = fmt_sec(ta_rg.get("mean_elapsed_seconds")) if ta_rg else "—"
        tb_t = fmt_sec(tb_rg.get("mean_elapsed_seconds")) if tb_rg else "—"
        lines.append(
            f"| {rank} | {entry['model_name']} | {params_str} | {q_str} | {status_label} | "
            f"{fmt_dec(ov_s, 1)} | {fmt_dec(ta_s, 1)} | {fmt_dec(tb_s, 1)} | "
            f"{qa_pair} | {fp_ta} / {fp_tb} | {da_ta} / {da_tb} | {ta_t} / {tb_t} |"
        )
    lines.append("")
    lines.extend(build_track_markdown(entries, "track_b", "Track B — Held-out Real-Lab ELN (24-Question Primary Subset & 4 Discovery Targets)"))
    lines.extend(build_track_markdown(entries, "track_a", "Track A — Open Synthetic ELN (36 Questions & 8 Discovery Targets)"))
    lines.extend([
        "## Configuration Ablation (Track B & Track A QA)",
        "",
        "| Model | Track | Config | n | Score | Integrity | Recall | Precision | F1 | Num. Fidelity | Trap Pass | FC | Halluc. Cit. | Time / task |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for entry in entries:
        for tkey, tlabel in (("track_b", "Track B"), ("track_a", "Track A")):
            qa_arms = entry["tracks"][tkey]["qa"].get("arms") or {}
            for cfg in FUNCTIONAL_CONFIGS:
                if cfg not in qa_arms:
                    continue
                m = qa_arms[cfg]
                lines.append(
                    f"| {entry['model_name']} | {tlabel} | {cfg} | {m['count']} | "
                    f"{fmt_dec(compute_track_score(m, tkey), 1)} | {fmt_pct(compute_integrity(m))} | "
                    f"{fmt_dec(m['mean_recall'])} | {fmt_dec(m['mean_precision'])} | {fmt_dec(m['mean_f1'])} | "
                    f"{fmt_dec(m['mean_numeric_fidelity'])} | {fmt_pct(m['trap_pass_rate'])} | "
                    f"{m['total_false_contradictions']} | {m['total_hallucinated_citations']} | "
                    f"{fmt_sec(m.get('mean_elapsed_seconds'))} |"
                )
    lines.extend([
        "",
        "## Temperature Sensitivity (Inkling 2 Mini SQ-10, Track A QA)",
        "",
        "| Temperature | Config | n | Score | F1 Mean | Num. Fidelity Mean | Trap Pass Mean | Guard Violation Rate | Guard Repair Rate |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in temp_sweep["rows"]:
        lines.append(
            f"| {row['temperature']} | {row['config']} | {row['n']} | "
            f"{fmt_dec(row.get('overall_score'), 1)} | {fmt_dec(row['f1_mean'])} | {fmt_dec(row['num_fidelity_mean'])} | "
            f"{fmt_pct(row['trap_pass_mean'])} | {fmt_pct(row.get('guard_violation_rate', 0.0))} | "
            f"{fmt_pct(row.get('guard_repair_rate', 0.0))} |"
        )
    lines.extend([
        "",
        "## Model & Quantization Specifications",
        "",
        "### Quantization Naming Decoder",
        "",
        "| Prefix / Tag | Scheme | What It Means |",
        "|---|---|---|",
    ])
    for item in quant_ref.get("naming_guide", []):
        lines.append(f"| `{item['prefix']}` | {item['scheme']} | {item['meaning']} |")
    lines.extend([
        "",
        "### Full Model, Size, & 16 GB Hardware Placement Matrix",
        "",
        "| Family | Build / Quant | Params (Tot / Act) | Architecture | Scheme | Runtime Size | Context | 16 GB GPU + 64 GB RAM Placement | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for item in quant_ref.get("catalog_tiers", []):
        lines.append(
            f"| {item['family']} | `{item['build']}` | {item['params']} | {item['architecture']} | "
            f"{item['scheme']} | {item['runtime_size']} | {item['context']} | {item['placement_16gb']} | {item['status']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_html(payload: dict[str, Any]) -> str:
    payload_json = json.dumps(payload, indent=2).replace("</", "<\\/")
    generated_at = html.escape(payload["generated_at"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ELN-ReasonBench-Open Leaderboard</title>
<style>
  :root{{
    --bg0:#0a1018;
    --bg1:#0e1726;
    --panel:rgba(148,197,255,.045);
    --panel-hi:rgba(148,197,255,.08);
    --border:rgba(86,160,255,.16);
    --border-hi:rgba(86,160,255,.55);
    --text:#dbe7f5;
    --muted:#8aa0bd;
    --accent:#39b6ff;
    --accent-soft:#7cd4ff;
    --glow:rgba(57,182,255,.35);
    --ok:#42d782;
    --warn:#f5b749;
    --bad:#ff6b7a;
  }}
  *{{box-sizing:border-box}}
  html,body{{margin:0;padding:0}}
  body{{
    min-height:100vh;
    font-family:"Segoe UI",system-ui,-apple-system,Arial,sans-serif;
    color:var(--text);
    background:
      radial-gradient(900px 600px at 12% -10%, rgba(57,182,255,.16), transparent 60%),
      radial-gradient(1100px 700px at 110% 10%, rgba(0,209,178,.10), transparent 55%),
      linear-gradient(160deg, var(--bg1) 0%, var(--bg0) 100%);
    background-attachment:fixed;
    padding:28px 20px 56px;
  }}
  .wrap{{max-width:1180px;margin:0 auto}}
  .topbar{{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px;flex-wrap:wrap}}
  .back-link{{
    display:inline-flex;align-items:center;gap:8px;
    padding:8px 14px;border-radius:10px;border:1px solid var(--border);
    background:var(--panel);color:var(--accent-soft);text-decoration:none;font-size:13.5px;font-weight:600;
    transition:border-color .15s ease, background .15s ease;
  }}
  .back-link:hover{{border-color:var(--border-hi);background:var(--panel-hi)}}
  .meta-pill{{
    font-size:12.5px;color:var(--muted);padding:7px 12px;border-radius:999px;
    border:1px solid var(--border);background:var(--panel);
  }}
  header{{
    padding:8px 4px 24px;border-bottom:1px solid var(--border);margin-bottom:24px;
  }}
  header h1{{margin:0;font-size:30px;letter-spacing:.3px;font-weight:700}}
  header .sub{{margin:6px 0 0;color:var(--accent-soft);font-size:15px;font-weight:600}}
  header .tag{{margin:8px 0 0;color:var(--muted);font-size:13.5px;max-width:780px;line-height:1.55}}
  .tabs{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:20px}}
  .tab-btn{{
    appearance:none;cursor:pointer;padding:10px 16px;border-radius:10px;
    border:1px solid var(--border);background:var(--panel);color:var(--muted);
    font:inherit;font-size:14px;font-weight:600;
    transition:all .15s ease;
  }}
  .tab-btn:hover{{border-color:var(--border-hi);color:var(--text)}}
  .tab-btn.active{{
    background:rgba(57,182,255,.15);border-color:var(--accent);color:var(--accent-soft);
    box-shadow:0 0 18px -6px var(--glow);
  }}
  .panel{{
    display:none;padding:20px;border:1px solid var(--border);border-radius:14px;
    background:var(--panel);
  }}
  .panel.active{{display:block}}
  .panel h2{{margin:0 0 6px;font-size:18px;font-weight:700}}
  .panel .desc{{margin:0 0 18px;color:var(--muted);font-size:13.5px;line-height:1.5}}
  .table-wrap{{overflow-x:auto}}
  table{{width:100%;border-collapse:collapse;font-size:13.5px}}
  th,td{{padding:11px 10px;text-align:left;border-bottom:1px solid var(--border);white-space:nowrap}}
  th{{color:var(--muted);font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.7px}}
  th.num,td.num{{text-align:right;font-variant-numeric:tabular-nums}}
  tr.main-row{{cursor:pointer;transition:background .12s ease}}
  tr.main-row:hover{{background:var(--panel-hi)}}
  tr.drawer-row{{display:none;background:rgba(10,16,24,.55)}}
  tr.drawer-row.open{{display:table-row}}
  .drawer-box{{padding:16px 14px;white-space:normal}}
  .drawer-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}}
  .subcard{{
    padding:14px;border:1px solid var(--border);border-radius:10px;
    background:rgba(14,23,38,.7);
  }}
  .subcard h4{{margin:0 0 10px;font-size:13.5px;color:var(--accent-soft)}}
  .badge{{
    display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:999px;
    font-size:12px;font-weight:600;border:1px solid transparent;
  }}
  .badge.complete{{color:var(--ok);background:rgba(66,215,130,.12);border-color:rgba(66,215,130,.35)}}
  .badge.running{{color:var(--warn);background:rgba(245,183,73,.12);border-color:rgba(245,183,73,.35)}}
  .score-pill{{
    display:inline-block;padding:3px 9px;border-radius:8px;font-weight:700;
    color:var(--accent-soft);background:rgba(57,182,255,.14);border:1px solid rgba(57,182,255,.35);
    font-variant-numeric:tabular-nums;
  }}
  .formula-box{{
    padding:12px 14px;border-radius:10px;border:1px solid var(--border);
    background:rgba(10,16,24,.55);color:var(--muted);font-size:13px;line-height:1.5;margin-bottom:16px;
  }}
  .formula-box code{{color:var(--accent-soft)}}
  .mono{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;color:var(--muted)}}
  .notes-list{{margin:10px 0 0;padding-left:18px;color:var(--muted);font-size:12.5px;line-height:1.5}}
  .controls{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:16px}}
  select{{
    padding:8px 12px;border-radius:8px;border:1px solid var(--border);
    background:var(--bg1);color:var(--text);font:inherit;font-size:13.5px;
  }}
  .svg-card{{
    padding:16px;border:1px solid var(--border);border-radius:12px;
    background:rgba(10,16,24,.45);margin-bottom:18px;overflow-x:auto;
  }}
  .legend{{display:flex;gap:16px;flex-wrap:wrap;margin-top:10px;font-size:12.5px;color:var(--muted)}}
  .legend span{{display:inline-flex;align-items:center;gap:6px}}
  .swatch{{width:12px;height:12px;border-radius:3px;display:inline-block}}
  pre{{
    padding:14px;border-radius:10px;border:1px solid var(--border);
    background:rgba(10,16,24,.75);color:var(--accent-soft);
    overflow-x:auto;font-size:12.5px;line-height:1.5;
  }}
  footer{{margin-top:28px;text-align:center;color:var(--muted);font-size:12.5px}}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <a class="back-link" href="../">&#8592; CSMIC Server</a>
    <span class="meta-pill">Protocol: T = 0.0 &middot; Seed = 1 &middot; Commit {html.escape(_format_commit_badge(payload["entries"]))} &middot; Updated {generated_at}</span>
  </div>

  <header>
    <h1>ELN-ReasonBench-Open</h1>
    <p class="sub">Electronic Lab Notebook reasoning, trap resistance, and grounded discovery benchmark</p>
    <p class="tag">Evaluating autonomous research agents across synthetic materials-science ELN records (Track A) and held-out real-lab thin-film specimen and substrate notebooks (Track B).</p>
  </header>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="overview">Overview</button>
    <button class="tab-btn" data-tab="track-a">Track A</button>
    <button class="tab-btn" data-tab="track-b">Track B</button>
    <button class="tab-btn" data-tab="ablation">Configuration ablation</button>
    <button class="tab-btn" data-tab="temperature">Temperature sensitivity</button>
    <button class="tab-btn" data-tab="specs">Model &amp; quant specs</button>
    <button class="tab-btn" data-tab="reproduce">Reproduce &amp; submit</button>
  </nav>

  <section id="tab-overview" class="panel active">
    <h2>Overall leaderboard</h2>
    <p class="desc">Combined 0–100 total score ranking under the Rule-guarded system across Track A (open synthetic ELN) and Track B (held-out real-lab ELN), paired with unassisted ReAct tool agent comparison. Click any row to inspect per-track metrics and SHA-256 provenance.</p>
    <div class="formula-box">
      <strong>Total Score (7-pillar, 0–100):</strong> <code>Total Score = 15&middot;F1 + 15&middot;Numeric Fidelity + 15&middot;Trap Pass + 15&middot;Integrity + 10&middot;First-Pass Clean + 20&middot;Guarded Discovery + 10&middot;Speed</code>, where <code>Integrity = max(0, 1 &minus; (FC + Hallucinations) / n)</code>, <code>Guarded Discovery = min(1, mean_accepted / 3.0)</code>, and <code>Speed = 0.75&middot;min(1, ref_qa / t_qa) + 0.25&middot;min(1, ref_disc / t_disc)</code> (<code>15 s / 75 s</code> TA, <code>45 s / 155 s</code> TB).<br>
      <strong>QA Score (6-pillar, 0–100):</strong> <code>QA Score = 20&middot;F1 + 20&middot;Numeric Fidelity + 20&middot;Trap Pass + 20&middot;Integrity + 10&middot;First-Pass Clean + 10&middot;Speed_QA</code> (cross-configuration comparison).
    </div>
    <div class="controls">
      <label for="overview-scope">Scope:</label>
      <select id="overview-scope">
        <option value="combined">Combined (Track A + Track B)</option>
        <option value="track_a">Track A (Open synthetic)</option>
        <option value="track_b">Track B (Held-out real-lab)</option>
      </select>
      <label for="overview-chart-mode">Diagram:</label>
      <select id="overview-chart-mode">
        <option value="stacked">Stacked 7-pillar breakdown</option>
        <option value="scatter">System Quality vs. Time / task</option>
      </select>
    </div>
    <div id="overview-chart" class="svg-card"></div>
    <div id="overview-paired-chart" class="svg-card"></div>
    <div id="overview-table" class="table-wrap"></div>
  </section>

  <section id="tab-track-a" class="panel">
    <h2>Track A — Open synthetic ELN</h2>
    <p class="desc">36 QA items (including 14 comparability, unit, and missing-data traps) and 8 discovery targets. Click any model row to inspect all evaluated configurations and SHA-256 suite provenance.</p>
    <div id="track-a-table" class="table-wrap"></div>
  </section>

  <section id="tab-track-b" class="panel">
    <h2>Track B — Held-out real-lab ELN</h2>
    <p class="desc">24-question primary QA subset (8 traps) and 4 discovery targets over masked real-lab records. Click any model row to inspect all configurations, 48-question notes, and SHA-256 provenance.</p>
    <div id="track-b-table" class="table-wrap"></div>
  </section>

  <section id="tab-ablation" class="panel">
    <h2>Configuration ablation</h2>
    <p class="desc">Comparison across the six functional configurations on 6-pillar QA Score (0–100) and QA F1.</p>
    <div class="controls">
      <label for="ablation-track">Track:</label>
      <select id="ablation-track">
        <option value="track_b">Track B (Held-out real-lab)</option>
        <option value="track_a">Track A (Open synthetic)</option>
      </select>
      <label for="ablation-metric">Metric:</label>
      <select id="ablation-metric">
        <option value="overall_score">Overall Score (0–100)</option>
        <option value="mean_f1">QA F1 (0–1)</option>
        <option value="mean_elapsed_seconds">Time / task (s)</option>
      </select>
    </div>
    <div id="ablation-chart" class="svg-card"></div>
    <div id="ablation-table" class="table-wrap"></div>
  </section>

  <section id="tab-temperature" class="panel">
    <h2>Temperature sensitivity</h2>
    <p class="desc">Inkling 2 Mini SQ-10 on Track A QA across T = 0.0 (seed 1) and T = 0.2, 0.4, 0.6, 0.8 (seeds 1–3, n = 108 per point).</p>
    <div class="controls">
      <label for="temp-metric">Metric:</label>
      <select id="temp-metric">
        <option value="overall_score">6-pillar QA Score (0–100)</option>
        <option value="trap_pass_mean">Trap Pass (0–1)</option>
        <option value="f1_mean">QA F1 (0–1)</option>
      </select>
    </div>
    <div id="temp-chart" class="svg-card"></div>
    <div id="temp-table" class="table-wrap"></div>
  </section>

  <section id="tab-specs" class="panel">
    <h2>Model &amp; quantization specifications</h2>
    <p class="desc">Exact parameter counts, architecture details, runtime weight sizes, quantization naming conventions, and 16 GB GPU + 64 GB RAM placement profiles.</p>
    <div id="specs-naming-table" class="table-wrap"></div>
    <div id="specs-matrix-table" class="table-wrap" style="margin-top:22px"></div>
  </section>

  <section id="tab-reproduce" class="panel">
    <h2>Reproduce &amp; submit</h2>
    <p class="desc">Run the open benchmark deterministically at temperature 0.0 and seed 1, validate against the leaderboard schema, and rebuild the static site.</p>
    <pre>pip install -e ".[dev]"
python -m eln_agent_v2.evaluation.cli --help
python leaderboard/build_site.py
python -m pytest tests/test_repo_hygiene.py tests/test_leaderboard.py -q</pre>
    <p class="desc">Add new model results under <code>leaderboard/entries/&lt;model-slug&gt;.json</code> matching <code>leaderboard/schema.json</code>. Incomplete campaigns must set <code>"status": "running"</code> with <code>null</code> metrics for unfinished stages.</p>
  </section>

  <footer>
    ELN-ReasonBench-Open &middot; ZJU&ndash;UIUC Institute CSMIC Lab &middot; <a href="./leaderboard.json" style="color:var(--accent-soft);text-decoration:none">leaderboard.json</a>
  </footer>
</div>

<script id="leaderboard-data" type="application/json">{payload_json}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("leaderboard-data").textContent);
  const CONFIGS = DATA.configs;
  const COLORS = ["#8aa0bd", "#5c7cfa", "#f5b749", "#ff7b72", "#7cd4ff", "#42d782"];

  function esc(s) {{
    return String(s).replace(/[&<>"']/g, function(ch) {{
      return {{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[ch];
    }});
  }}

  function fmtDec(v, d) {{
    return v === null || v === undefined ? "\u2014" : Number(v).toFixed(d === undefined ? 3 : d);
  }}

  function fmtPct(v) {{
    return v === null || v === undefined ? "\u2014" : (Number(v) * 100).toFixed(1) + "%";
  }}

  function fmtInt(v) {{
    return v === null || v === undefined ? "\u2014" : String(v);
  }}

  function fmtSec(v) {{
    return v === null || v === undefined ? "\u2014" : Number(v).toFixed(1) + " s";
  }}

  function statusBadge(st) {{
    const cls = st === "complete" ? "complete" : "running";
    const lbl = st === "complete" ? "Complete" : "Running";
    return '<span class="badge ' + cls + '">' + lbl + "</span>";
  }}

  function renderOverviewChart(scope, mode) {{
    const chartEl = document.getElementById("overview-chart");
    const pairedEl = document.getElementById("overview-paired-chart");
    const items = [];
    const pairedItems = [];
    DATA.entries.forEach(function(entry) {{
      const taQa = (entry.tracks.track_a.qa.arms || {{}})["Rule-guarded agent"] || null;
      const tbQa = (entry.tracks.track_b.qa.arms || {{}})["Rule-guarded agent"] || null;
      const taDisc = (entry.tracks.track_a.discovery.arms || {{}})["Rule-guarded agent"] || null;
      const tbDisc = (entry.tracks.track_b.discovery.arms || {{}})["Rule-guarded agent"] || null;
      const taRe = (entry.tracks.track_a.qa.arms || {{}})["ReAct tool agent"] || null;
      const tbRe = (entry.tracks.track_b.qa.arms || {{}})["ReAct tool agent"] || null;

      if (scope === "track_a" && taQa && taDisc) {{
        const f1Pts = 15.0 * Number(taQa.mean_f1 || 0);
        const numPts = 15.0 * Number(taQa.mean_numeric_fidelity || 0);
        const trapPts = 15.0 * Number(taQa.trap_pass_rate || 0);
        const intPts = 15.0 * Number(taQa.integrity_rate || 0);
        const fpPts = 10.0 * Number(taQa.first_pass_clean_rate || 0);
        const discPts = 20.0 * Number(taDisc.discovery_yield || 0);
        const spdVal = entry.tracks.track_a.total_speed_score !== undefined && entry.tracks.track_a.total_speed_score !== null ? entry.tracks.track_a.total_speed_score : taQa.speed_score;
        const spdPts = 10.0 * Number(spdVal || 0);
        const total = f1Pts + numPts + trapPts + intPts + fpPts + discPts + spdPts;
        const qual = (f1Pts + numPts + trapPts + intPts + fpPts + discPts) / 0.90;
        items.push({{ entry: entry, f1Pts: f1Pts, numPts: numPts, trapPts: trapPts, intPts: intPts, fpPts: fpPts, discPts: discPts, spdPts: spdPts, total: total, qual: qual, timeS: Number(taQa.mean_elapsed_seconds || 0), discAcc: Number(taDisc.mean_accepted || 0) }});
      }} else if (scope === "track_b" && tbQa && tbDisc) {{
        const f1Pts = 15.0 * Number(tbQa.mean_f1 || 0);
        const numPts = 15.0 * Number(tbQa.mean_numeric_fidelity || 0);
        const trapPts = 15.0 * Number(tbQa.trap_pass_rate || 0);
        const intPts = 15.0 * Number(tbQa.integrity_rate || 0);
        const fpPts = 10.0 * Number(tbQa.first_pass_clean_rate || 0);
        const discPts = 20.0 * Number(tbDisc.discovery_yield || 0);
        const spdVal = entry.tracks.track_b.total_speed_score !== undefined && entry.tracks.track_b.total_speed_score !== null ? entry.tracks.track_b.total_speed_score : tbQa.speed_score;
        const spdPts = 10.0 * Number(spdVal || 0);
        const total = f1Pts + numPts + trapPts + intPts + fpPts + discPts + spdPts;
        const qual = (f1Pts + numPts + trapPts + intPts + fpPts + discPts) / 0.90;
        items.push({{ entry: entry, f1Pts: f1Pts, numPts: numPts, trapPts: trapPts, intPts: intPts, fpPts: fpPts, discPts: discPts, spdPts: spdPts, total: total, qual: qual, timeS: Number(tbQa.mean_elapsed_seconds || 0), discAcc: Number(tbDisc.mean_accepted || 0) }});
      }} else if (scope === "combined" && taQa && tbQa && taDisc && tbDisc) {{
        const f1Pts = 15.0 * 0.5 * (Number(taQa.mean_f1 || 0) + Number(tbQa.mean_f1 || 0));
        const numPts = 15.0 * 0.5 * (Number(taQa.mean_numeric_fidelity || 0) + Number(tbQa.mean_numeric_fidelity || 0));
        const trapPts = 15.0 * 0.5 * (Number(taQa.trap_pass_rate || 0) + Number(tbQa.trap_pass_rate || 0));
        const intPts = 15.0 * 0.5 * (Number(taQa.integrity_rate || 0) + Number(tbQa.integrity_rate || 0));
        const fpPts = 10.0 * 0.5 * (Number(taQa.first_pass_clean_rate || 0) + Number(tbQa.first_pass_clean_rate || 0));
        const discPts = 20.0 * 0.5 * (Number(taDisc.discovery_yield || 0) + Number(tbDisc.discovery_yield || 0));
        const taSpd = entry.tracks.track_a.total_speed_score !== undefined && entry.tracks.track_a.total_speed_score !== null ? entry.tracks.track_a.total_speed_score : taQa.speed_score;
        const tbSpd = entry.tracks.track_b.total_speed_score !== undefined && entry.tracks.track_b.total_speed_score !== null ? entry.tracks.track_b.total_speed_score : tbQa.speed_score;
        const spdPts = 10.0 * 0.5 * (Number(taSpd || 0) + Number(tbSpd || 0));
        const total = f1Pts + numPts + trapPts + intPts + fpPts + discPts + spdPts;
        const qual = (f1Pts + numPts + trapPts + intPts + fpPts + discPts) / 0.90;
        const timeS = 0.5 * (Number(taQa.mean_elapsed_seconds || 0) + Number(tbQa.mean_elapsed_seconds || 0));
        const discAcc = 0.5 * (Number(taDisc.mean_accepted || 0) + Number(tbDisc.mean_accepted || 0));
        items.push({{ entry: entry, f1Pts: f1Pts, numPts: numPts, trapPts: trapPts, intPts: intPts, fpPts: fpPts, discPts: discPts, spdPts: spdPts, total: total, qual: qual, timeS: timeS, discAcc: discAcc }});
      }}

      if (scope === "track_a" && taQa && taRe) {{
        pairedItems.push({{ entry: entry, react: Number(taRe.qa_score || 0), guarded: Number(taQa.qa_score || 0), reactInfo: taRe, guardedInfo: taQa }});
      }} else if (scope === "track_b" && tbQa && tbRe) {{
        pairedItems.push({{ entry: entry, react: Number(tbRe.qa_score || 0), guarded: Number(tbQa.qa_score || 0), reactInfo: tbRe, guardedInfo: tbQa }});
      }} else if (scope === "combined" && taQa && tbQa && taRe && tbRe) {{
        const reAvg = 0.5 * (Number(taRe.qa_score || 0) + Number(tbRe.qa_score || 0));
        const rgAvg = 0.5 * (Number(taQa.qa_score || 0) + Number(tbQa.qa_score || 0));
        pairedItems.push({{
          entry: entry,
          react: reAvg,
          guarded: rgAvg,
          reactInfo: {{ mean_f1: 0.5 * (taRe.mean_f1 + tbRe.mean_f1), trap_pass_rate: 0.5 * (taRe.trap_pass_rate + tbRe.trap_pass_rate), first_pass_clean_rate: 0.5 * (taRe.first_pass_clean_rate + tbRe.first_pass_clean_rate), total_hallucinated_citations: taRe.total_hallucinated_citations + tbRe.total_hallucinated_citations }},
          guardedInfo: {{ mean_f1: 0.5 * (taQa.mean_f1 + tbQa.mean_f1), trap_pass_rate: 0.5 * (taQa.trap_pass_rate + tbQa.trap_pass_rate), first_pass_clean_rate: 0.5 * (taQa.first_pass_clean_rate + tbQa.first_pass_clean_rate), total_hallucinated_citations: taQa.total_hallucinated_citations + tbQa.total_hallucinated_citations }}
        }});
      }}
    }});
    items.sort(function(a, b) {{ return b.total - a.total; }});
    pairedItems.sort(function(a, b) {{ return b.guarded - a.guarded; }});

    if (items.length === 0) {{
      chartEl.innerHTML = '<p class="desc">No completed models in this scope.</p>';
    }} else if (mode === "scatter") {{
      const w = 920;
      const h = 300;
      const padL = 68;
      const padR = 44;
      const padT = 28;
      const padB = 46;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      let maxT = 0;
      let minQ = 100;
      items.forEach(function(it) {{
        if (it.timeS > maxT) maxT = it.timeS;
        if (it.qual < minQ) minQ = it.qual;
      }});
      const xMax = Math.max(40, Math.ceil((maxT + 10) / 20) * 20);
      const yMin = Math.max(0, Math.floor((minQ - 3) / 5) * 5);
      const yMax = 100.0;
      let svg = '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" xmlns="http://www.w3.org/2000/svg">';
      for (let i = 0; i <= 4; i++) {{
        const yv = yMin + (i / 4) * (yMax - yMin);
        const y = padT + (1 - (yv - yMin) / (yMax - yMin)) * plotH;
        svg += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (w - padR) + '" y2="' + y.toFixed(1) + '" stroke="rgba(86,160,255,0.18)" stroke-dasharray="3,3"/>';
        svg += '<text x="' + (padL - 10) + '" y="' + (y + 4).toFixed(1) + '" fill="#8aa0bd" font-size="11" text-anchor="end">' + yv.toFixed(1) + "</text>";
      }}
      for (let i = 0; i <= 4; i++) {{
        const xv = (i / 4) * xMax;
        const x = padL + (xv / xMax) * plotW;
        svg += '<line x1="' + x.toFixed(1) + '" y1="' + padT + '" x2="' + x.toFixed(1) + '" y2="' + (h - padB) + '" stroke="rgba(86,160,255,0.12)" stroke-dasharray="3,3"/>';
        svg += '<text x="' + x.toFixed(1) + '" y="' + (h - 14) + '" fill="#8aa0bd" font-size="11" text-anchor="middle">' + xv.toFixed(0) + " s</text>";
      }}
      svg += '<text x="' + (padL + plotW / 2) + '" y="' + (h - 2) + '" fill="#8aa0bd" font-size="11" text-anchor="middle">Mean Time / task (s) &mdash; further left is faster</text>';
      items.forEach(function(it) {{
        const x = padL + (it.timeS / xMax) * plotW;
        const y = padT + (1 - (it.qual - yMin) / (yMax - yMin)) * plotH;
        const col = it.entry.model_type === "local-quantized" ? "#42d782" : "#7cd4ff";
        svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="7" fill="' + col + '" stroke="#0a1018" stroke-width="1.5"><title>' +
          esc(it.entry.model_name + ": Total " + it.total.toFixed(1) + " | System Quality " + it.qual.toFixed(1) + " | Time " + it.timeS.toFixed(1) + " s") + "</title></circle>";
        const anchor = x > w - 180 ? "end" : "start";
        const dx = anchor === "end" ? -11 : 11;
        svg += '<text x="' + (x + dx).toFixed(1) + '" y="' + (y + 4).toFixed(1) + '" fill="#dbe7f5" font-size="12" font-weight="600" text-anchor="' + anchor + '">' +
          esc(it.entry.model_name + " (" + it.total.toFixed(1) + ")") + "</text>";
      }});
      svg += "</svg>";
      svg += '<div class="legend"><span><i class="swatch" style="background:#42d782"></i>Self-hosted 16 GB GPU</span><span><i class="swatch" style="background:#7cd4ff"></i>Cloud reference</span></div>';
      chartEl.innerHTML = svg;
    }} else {{
      const w = 920;
      const rowH = 42;
      const padL = 190;
      const padR = 72;
      const padT = 30;
      const padB = 34;
      const h = padT + items.length * rowH + padB;
      const plotW = w - padL - padR;

      const segs = [
        {{ key: "f1Pts", label: "QA F1 (15)", color: "#39b6ff" }},
        {{ key: "numPts", label: "Num. Fidelity (15)", color: "#5c7cfa" }},
        {{ key: "trapPts", label: "Trap Pass (15)", color: "#42d782" }},
        {{ key: "intPts", label: "Integrity (15)", color: "#00d1b2" }},
        {{ key: "fpPts", label: "First-Pass Clean (10)", color: "#a78bfa" }},
        {{ key: "discPts", label: "Guarded Discovery (20)", color: "#ff7b72" }},
        {{ key: "spdPts", label: "Speed throughput (10)", color: "#f5b749" }}
      ];

      let svg = '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" xmlns="http://www.w3.org/2000/svg">';
      svg += '<text x="' + padL + '" y="16" fill="#dbe7f5" font-size="12.5" font-weight="700">Total Score Breakdown (Rule-Guarded System, 0–100)</text>';
      [0, 20, 40, 60, 80, 100].forEach(function(tick) {{
        const x = padL + (tick / 100.0) * plotW;
        svg += '<line x1="' + x.toFixed(1) + '" y1="' + padT + '" x2="' + x.toFixed(1) + '" y2="' + (h - padB) + '" stroke="rgba(86,160,255,0.18)" stroke-dasharray="3,3"/>';
        svg += '<text x="' + x.toFixed(1) + '" y="' + (h - 12) + '" fill="#8aa0bd" font-size="11" text-anchor="middle">' + tick + "</text>";
      }});

      items.forEach(function(it, idx) {{
        const y = padT + idx * rowH + 9;
        const barH = 22;
        svg += '<text x="' + (padL - 12) + '" y="' + (y + 15) + '" fill="#dbe7f5" font-size="12.5" font-weight="600" text-anchor="end">' + esc(it.entry.model_name) + "</text>";
        let curX = padL;
        segs.forEach(function(sg) {{
          const val = it[sg.key];
          const segW = (val / 100.0) * plotW;
          let extra = "";
          if (sg.key === "spdPts") extra = " (" + it.timeS.toFixed(1) + " s/task)";
          if (sg.key === "discPts") extra = " (" + it.discAcc.toFixed(2) + " / 3.00 accepted)";
          svg += '<rect x="' + curX.toFixed(1) + '" y="' + y + '" width="' + Math.max(0.5, segW).toFixed(1) + '" height="' + barH + '" fill="' + sg.color + '" rx="2"><title>' +
            esc(it.entry.model_name + " — " + sg.label + ": " + val.toFixed(2) + " pts" + extra) + "</title></rect>";
          curX += segW;
        }});
        svg += '<text x="' + (curX + 8).toFixed(1) + '" y="' + (y + 15) + '" fill="#7cd4ff" font-size="13" font-weight="700">' + it.total.toFixed(1) + "</text>";
      }});
      svg += "</svg>";

      let legend = '<div class="legend">';
      segs.forEach(function(sg) {{
        legend += '<span><i class="swatch" style="background:' + sg.color + '"></i>' + esc(sg.label) + "</span>";
      }});
      legend += "</div>";
      chartEl.innerHTML = svg + legend;
    }}

    if (pairedItems.length === 0) {{
      pairedEl.innerHTML = '<p class="desc">No paired ReAct vs. Rule-guarded QA results in this scope.</p>';
    }} else {{
      const w = 920;
      const rowH = 48;
      const padL = 190;
      const padR = 135;
      const padT = 30;
      const padB = 34;
      const h = padT + pairedItems.length * rowH + padB;
      const plotW = w - padL - padR;
      let svg = '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" xmlns="http://www.w3.org/2000/svg">';
      svg += '<text x="' + padL + '" y="16" fill="#dbe7f5" font-size="12.5" font-weight="700">Unassisted ReAct vs. Rule-Guarded QA Score (0–100)</text>';
      [0, 20, 40, 60, 80, 100].forEach(function(tick) {{
        const x = padL + (tick / 100.0) * plotW;
        svg += '<line x1="' + x.toFixed(1) + '" y1="' + padT + '" x2="' + x.toFixed(1) + '" y2="' + (h - padB) + '" stroke="rgba(86,160,255,0.18)" stroke-dasharray="3,3"/>';
        svg += '<text x="' + x.toFixed(1) + '" y="' + (h - 12) + '" fill="#8aa0bd" font-size="11" text-anchor="middle">' + tick + "</text>";
      }});
      pairedItems.forEach(function(it, idx) {{
        const y0 = padT + idx * rowH + 6;
        const barH = 14;
        const wRe = Math.max(2, (it.react / 100.0) * plotW);
        const wRg = Math.max(2, (it.guarded / 100.0) * plotW);
        const delta = it.guarded - it.react;
        svg += '<text x="' + (padL - 12) + '" y="' + (y0 + 21) + '" fill="#dbe7f5" font-size="12.5" font-weight="600" text-anchor="end">' + esc(it.entry.model_name) + "</text>";
        svg += '<rect x="' + padL + '" y="' + y0 + '" width="' + wRe.toFixed(1) + '" height="' + barH + '" fill="#f5b749" rx="2"><title>' +
          esc(it.entry.model_name + " ReAct tool agent: QA Score " + it.react.toFixed(1) + " | F1 " + it.reactInfo.mean_f1.toFixed(3) + " | Trap " + (it.reactInfo.trap_pass_rate * 100).toFixed(1) + "% | First-Pass Clean " + (it.reactInfo.first_pass_clean_rate * 100).toFixed(1) + "% | Halluc. Cit. " + it.reactInfo.total_hallucinated_citations) + "</title></rect>";
        svg += '<text x="' + (padL + wRe + 6).toFixed(1) + '" y="' + (y0 + 11) + '" fill="#f5b749" font-size="11.5" font-weight="600">' + it.react.toFixed(1) + "</text>";
        svg += '<rect x="' + padL + '" y="' + (y0 + barH + 4) + '" width="' + wRg.toFixed(1) + '" height="' + barH + '" fill="#42d782" rx="2"><title>' +
          esc(it.entry.model_name + " Rule-guarded agent: QA Score " + it.guarded.toFixed(1) + " | F1 " + it.guardedInfo.mean_f1.toFixed(3) + " | Trap " + (it.guardedInfo.trap_pass_rate * 100).toFixed(1) + "% | First-Pass Clean " + (it.guardedInfo.first_pass_clean_rate * 100).toFixed(1) + "% | Halluc. Cit. " + it.guardedInfo.total_hallucinated_citations) + "</title></rect>";
        svg += '<text x="' + (padL + wRg + 6).toFixed(1) + '" y="' + (y0 + barH + 15) + '" fill="#42d782" font-size="12" font-weight="700">' +
          it.guarded.toFixed(1) + " (+" + delta.toFixed(1) + " guard gain)</text>";
      }});
      svg += "</svg>";
      svg += '<div class="legend"><span><i class="swatch" style="background:#f5b749"></i>ReAct tool agent (unassisted QA Score)</span><span><i class="swatch" style="background:#42d782"></i>Rule-guarded agent (QA Score &amp; guard gain)</span></div>';
      pairedEl.innerHTML = svg;
    }}
  }}

  function renderOverview() {{
    const container = document.getElementById("overview-table");
    let htmlStr = "<table><thead><tr>" +
      '<th class="num">Rank</th><th>Model</th><th>Params (Tot / Act)</th><th>Quant &amp; Size</th><th>Status</th>' +
      '<th class="num">Overall Score</th><th class="num">Track A Score</th><th class="num">Track B Score</th>' +
      '<th class="num">ReAct &rarr; Guarded QA</th><th class="num">First-Pass Clean (TA / TB)</th>' +
      '<th class="num">Disc. Acc. (TA / TB)</th><th class="num">Time / task (TA / TB)</th>' +
      "</tr></thead><tbody>";

    DATA.entries.forEach(function(entry, idx) {{
      const sp = entry.specs || {{}};
      const paramsStr = sp.params_total ? (sp.params_total + " / " + sp.params_active) : "\u2014";
      const quantStr = sp.weights_gb ? ((entry.quantization || "\u2014") + " (" + sp.weights_gb + ")") : (entry.quantization || "\u2014");
      const taQa = (entry.tracks.track_a.qa.arms || {{}})["Rule-guarded agent"] || null;
      const tbQa = (entry.tracks.track_b.qa.arms || {{}})["Rule-guarded agent"] || null;
      const taDisc = (entry.tracks.track_a.discovery.arms || {{}})["Rule-guarded agent"] || null;
      const tbDisc = (entry.tracks.track_b.discovery.arms || {{}})["Rule-guarded agent"] || null;
      const rowId = "overview-drawer-" + idx;
      const fpStr = fmtPct(taQa ? taQa.first_pass_clean_rate : null) + " / " + fmtPct(tbQa ? tbQa.first_pass_clean_rate : null);
      const timeStr = fmtSec(taQa ? taQa.mean_elapsed_seconds : null) + " / " + fmtSec(tbQa ? tbQa.mean_elapsed_seconds : null);
      const discStr = fmtDec(taDisc ? taDisc.mean_accepted : null, 2) + " / " + fmtDec(tbDisc ? tbDisc.mean_accepted : null, 2);
      const qaPair = (entry.react_qa_score !== null && entry.react_qa_score !== undefined && entry.guarded_qa_score !== null && entry.guarded_qa_score !== undefined)
        ? (fmtDec(entry.react_qa_score, 1) + " \u2192 " + fmtDec(entry.guarded_qa_score, 1))
        : fmtDec(entry.guarded_qa_score, 1);
      const scoreBadge = entry.overall_score !== null && entry.overall_score !== undefined
        ? '<span class="score-pill">' + fmtDec(entry.overall_score, 1) + "</span>"
        : "\u2014";

      htmlStr += '<tr class="main-row" data-drawer="' + rowId + '">' +
        '<td class="num">' + (idx + 1) + "</td>" +
        "<td><strong>" + esc(entry.model_name) + "</strong></td>" +
        "<td>" + esc(paramsStr) + "</td>" +
        "<td>" + esc(quantStr) + "</td>" +
        "<td>" + statusBadge(entry.status) + "</td>" +
        '<td class="num">' + scoreBadge + "</td>" +
        '<td class="num">' + fmtDec(entry.track_a_score, 1) + "</td>" +
        '<td class="num">' + fmtDec(entry.track_b_score, 1) + "</td>" +
        '<td class="num">' + qaPair + "</td>" +
        '<td class="num">' + fpStr + "</td>" +
        '<td class="num">' + discStr + "</td>" +
        '<td class="num">' + timeStr + "</td>" +
        "</tr>";

      let sub = '<div class="subcard"><h4>Track A &amp; Track B summary</h4>' +
        "<table><thead><tr><th>Track</th><th class='num'>Total Score</th><th class='num'>QA Score</th><th class='num'>First-Pass Clean</th><th class='num'>Integrity</th><th class='num'>F1</th><th class='num'>Trap</th><th class='num'>Disc. Acc.</th><th class='num'>Time / task</th></tr></thead><tbody>" +
        "<tr><td>Track A</td><td class='num'>" + fmtDec(entry.track_a_score, 1) + "</td><td class='num'>" + fmtDec(taQa ? taQa.qa_score : null, 1) + "</td><td class='num'>" + fmtPct(taQa ? taQa.first_pass_clean_rate : null) + "</td><td class='num'>" + fmtPct(taQa ? taQa.integrity_rate : null) + "</td><td class='num'>" + fmtDec(taQa ? taQa.mean_f1 : null) + "</td><td class='num'>" + fmtPct(taQa ? taQa.trap_pass_rate : null) + "</td><td class='num'>" + fmtDec(taDisc ? taDisc.mean_accepted : null, 2) + "</td><td class='num'>" + fmtSec(taQa ? taQa.mean_elapsed_seconds : null) + "</td></tr>" +
        "<tr><td>Track B</td><td class='num'>" + fmtDec(entry.track_b_score, 1) + "</td><td class='num'>" + fmtDec(tbQa ? tbQa.qa_score : null, 1) + "</td><td class='num'>" + fmtPct(tbQa ? tbQa.first_pass_clean_rate : null) + "</td><td class='num'>" + fmtPct(tbQa ? tbQa.integrity_rate : null) + "</td><td class='num'>" + fmtDec(tbQa ? tbQa.mean_f1 : null) + "</td><td class='num'>" + fmtPct(tbQa ? tbQa.trap_pass_rate : null) + "</td><td class='num'>" + fmtDec(tbDisc ? tbDisc.mean_accepted : null, 2) + "</td><td class='num'>" + fmtSec(tbQa ? tbQa.mean_elapsed_seconds : null) + "</td></tr>" +
        "</tbody></table></div>";

      let prov = '<div class="subcard"><h4>Model specs &amp; provenance</h4>' +
        (sp.architecture ? '<div class="mono">Architecture: ' + esc(sp.architecture) + "</div>" : "") +
        (sp.quant_scheme ? '<div class="mono">Quant scheme: ' + esc(sp.quant_scheme) + "</div>" : "") +
        (sp.placement_16gb ? '<div class="mono">16 GB placement: ' + esc(sp.placement_16gb) + "</div>" : "") +
        '<div class="mono">Track A QA SHA-256: ' + esc(entry.provenance.track_a_qa_sha256 || "pending") + "</div>" +
        '<div class="mono">Track B QA SHA-256: ' + esc(entry.provenance.track_b_qa_sha256 || "pending") + "</div>" +
        "</div>";

      htmlStr += '<tr id="' + rowId + '" class="drawer-row"><td colspan="12"><div class="drawer-box"><div class="drawer-grid">' +
        sub + prov + "</div></div></td></tr>";
    }});

    htmlStr += "</tbody></table>";
    container.innerHTML = htmlStr;
    container.querySelectorAll("tr.main-row").forEach(function(row) {{
      row.addEventListener("click", function() {{
        const target = document.getElementById(row.getAttribute("data-drawer"));
        if (target) target.classList.toggle("open");
      }});
    }});
  }}

  function renderTrackTable(trackKey, containerId) {{
    const container = document.getElementById(containerId);
    const sorted = DATA.entries.slice().sort(function(a, b) {{
      const ac = a.tracks[trackKey].qa.status === "complete" ? 0 : 1;
      const bc = b.tracks[trackKey].qa.status === "complete" ? 0 : 1;
      if (ac !== bc) return ac - bc;
      const as = a.tracks[trackKey].total_score;
      const bs = b.tracks[trackKey].total_score;
      return (bs === undefined || bs === null ? -1 : bs) - (as === undefined || as === null ? -1 : as);
    }});

    let htmlStr = "<table><thead><tr>" +
      "<th>Model</th><th>Type</th><th>Status</th>" +
      '<th class="num">Total Score</th><th class="num">QA Score</th><th class="num">First-Pass Clean</th>' +
      '<th class="num">Trap Pass</th><th class="num">QA F1</th><th class="num">Time / task</th>' +
      '<th class="num">Disc. Accepted</th><th class="num">Disc. Rejected</th><th class="num">Leaks</th>' +
      "</tr></thead><tbody>";

    sorted.forEach(function(entry, idx) {{
      const tr = entry.tracks[trackKey];
      const qaArms = tr.qa.arms || {{}};
      const discArms = tr.discovery.arms || {{}};
      const rgQa = qaArms["Rule-guarded agent"] || null;
      const rgDisc = discArms["Rule-guarded agent"] || null;
      const leaks = (rgQa && rgDisc) ? (rgQa.total_leakage_violations + rgDisc.total_leakage_violations)
                  : (rgQa ? rgQa.total_leakage_violations : null);
      const rowId = trackKey + "-drawer-" + idx;
      const scoreBadge = tr.total_score !== null && tr.total_score !== undefined
        ? '<span class="score-pill">' + fmtDec(tr.total_score, 1) + "</span>"
        : "\u2014";

      htmlStr += '<tr class="main-row" data-drawer="' + rowId + '">' +
        "<td><strong>" + esc(entry.model_name) + "</strong></td>" +
        "<td>" + esc(entry.model_type) + "</td>" +
        "<td>" + statusBadge(entry.status) + "</td>" +
        '<td class="num">' + scoreBadge + "</td>" +
        '<td class="num">' + fmtDec(rgQa ? rgQa.qa_score : null, 1) + "</td>" +
        '<td class="num">' + fmtPct(rgQa ? rgQa.first_pass_clean_rate : null) + "</td>" +
        '<td class="num">' + fmtPct(rgQa ? rgQa.trap_pass_rate : null) + "</td>" +
        '<td class="num">' + fmtDec(rgQa ? rgQa.mean_f1 : null) + "</td>" +
        '<td class="num">' + fmtSec(rgQa ? rgQa.mean_elapsed_seconds : null) + "</td>" +
        '<td class="num">' + fmtDec(rgDisc ? rgDisc.mean_accepted : null, 2) + "</td>" +
        '<td class="num">' + fmtDec(rgDisc ? rgDisc.mean_rejected : null, 2) + "</td>" +
        '<td class="num">' + fmtInt(leaks) + "</td>" +
        "</tr>";

      let qaSub = '<div class="subcard"><h4>QA configurations (' + esc(tr.qa.status) + ")</h4>";
      if (Object.keys(qaArms).length === 0) {{
        qaSub += '<p class="desc">Pending completion.</p>';
      }} else {{
        qaSub += "<table><thead><tr><th>Config</th><th class='num'>Score</th><th class='num'>Integrity</th><th class='num'>F1</th><th class='num'>Num. Fid.</th><th class='num'>Trap</th><th class='num'>FC</th><th class='num'>HC</th><th class='num'>Time / task</th></tr></thead><tbody>";
        CONFIGS.forEach(function(cfg) {{
          const m = qaArms[cfg];
          if (!m) return;
          const lbl = m.source_label ? cfg + " (" + m.source_label + ")" : cfg;
          qaSub += "<tr><td>" + esc(lbl) + "</td><td class='num'>" + fmtDec(m.overall_score, 1) + "</td><td class='num'>" +
            fmtPct(m.integrity_rate) + "</td><td class='num'>" + fmtDec(m.mean_f1) + "</td><td class='num'>" +
            fmtDec(m.mean_numeric_fidelity) + "</td><td class='num'>" + fmtPct(m.trap_pass_rate) + "</td><td class='num'>" +
            fmtInt(m.total_false_contradictions) + "</td><td class='num'>" + fmtInt(m.total_hallucinated_citations) + "</td><td class='num'>" +
            fmtSec(m.mean_elapsed_seconds) + "</td></tr>";
        }});
        qaSub += "</tbody></table>";
      }}
      qaSub += "</div>";

      let discSub = '<div class="subcard"><h4>Discovery configurations (' + esc(tr.discovery.status) + ")</h4>";
      if (Object.keys(discArms).length === 0) {{
        discSub += '<p class="desc">Pending completion.</p>';
      }} else {{
        discSub += "<table><thead><tr><th>Config</th><th class='num'>Accepted</th><th class='num'>Rejected</th><th class='num'>Time / task</th><th class='num'>Leaks</th></tr></thead><tbody>";
        CONFIGS.forEach(function(cfg) {{
          const m = discArms[cfg];
          if (!m) return;
          discSub += "<tr><td>" + esc(cfg) + "</td><td class='num'>" + fmtDec(m.mean_accepted, 2) + "</td><td class='num'>" +
            fmtDec(m.mean_rejected, 2) + "</td><td class='num'>" + fmtSec(m.mean_elapsed_seconds) + "</td><td class='num'>" +
            fmtInt(m.total_leakage_violations) + "</td></tr>";
        }});
        discSub += "</tbody></table>";
      }}
      discSub += "</div>";

      const shaQa = trackKey === "track_a" ? entry.provenance.track_a_qa_sha256 : entry.provenance.track_b_qa_sha256;
      const shaDisc = trackKey === "track_a" ? entry.provenance.track_a_discovery_sha256 : entry.provenance.track_b_discovery_sha256;
      let provHtml = '<div class="subcard"><h4>Provenance &amp; notes</h4>' +
        '<div class="mono">QA SHA-256: ' + esc(shaQa || "pending") + "</div>" +
        '<div class="mono">Discovery SHA-256: ' + esc(shaDisc || "pending") + "</div>";
      if (entry.notes && entry.notes.length) {{
        provHtml += '<ul class="notes-list">' + entry.notes.map(function(n) {{ return "<li>" + esc(n) + "</li>"; }}).join("") + "</ul>";
      }}
      provHtml += "</div>";

      htmlStr += '<tr id="' + rowId + '" class="drawer-row"><td colspan="12"><div class="drawer-box"><div class="drawer-grid">' +
        qaSub + discSub + provHtml + "</div></div></td></tr>";
    }});

    htmlStr += "</tbody></table>";
    container.innerHTML = htmlStr;

    container.querySelectorAll("tr.main-row").forEach(function(row) {{
      row.addEventListener("click", function() {{
        const target = document.getElementById(row.getAttribute("data-drawer"));
        if (target) target.classList.toggle("open");
      }});
    }});
  }}

  function renderAblation(trackKey, metricKey) {{
    const activeEntries = DATA.entries.filter(function(e) {{
      const arms = e.tracks[trackKey].qa.arms;
      return arms && Object.keys(arms).length > 0;
    }});
    const isScore = metricKey === "overall_score";
    const isTime = metricKey === "mean_elapsed_seconds";
    let maxVal = isScore ? 100.0 : 1.0;
    if (isTime) {{
      let mx = 0;
      activeEntries.forEach(function(e) {{
        const arms = e.tracks[trackKey].qa.arms || {{}};
        CONFIGS.forEach(function(c) {{
          const m = arms[c];
          if (m && m.mean_elapsed_seconds) mx = Math.max(mx, Number(m.mean_elapsed_seconds));
        }});
      }});
      maxVal = Math.max(30, Math.ceil(mx / 20) * 20);
    }}
    const ticks = isScore ? [0, 25, 50, 75, 100]
      : (isTime ? [0, maxVal * 0.25, maxVal * 0.5, maxVal * 0.75, maxVal] : [0, 0.25, 0.5, 0.75, 1.0]);
    const w = 920;
    const h = 320;
    const padL = 170;
    const padR = 40;
    const padT = 30;
    const padB = 40;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    let svg = '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" xmlns="http://www.w3.org/2000/svg">';
    ticks.forEach(function(tick) {{
      const x = padL + (tick / maxVal) * plotW;
      svg += '<line x1="' + x + '" y1="' + padT + '" x2="' + x + '" y2="' + (h - padB) + '" stroke="rgba(86,160,255,0.18)" stroke-dasharray="3,3"/>';
      const tLbl = isScore ? tick.toFixed(0) : (isTime ? (tick.toFixed(0) + " s") : tick.toFixed(2));
      svg += '<text x="' + x + '" y="' + (h - 14) + '" fill="#8aa0bd" font-size="11" text-anchor="middle">' + tLbl + "</text>";
    }});

    const bandH = plotH / Math.max(activeEntries.length, 1);
    activeEntries.forEach(function(entry, mIdx) {{
      const cyBase = padT + mIdx * bandH + bandH * 0.5;
      svg += '<text x="' + (padL - 12) + '" y="' + (cyBase + 4) + '" fill="#dbe7f5" font-size="12.5" font-weight="600" text-anchor="end">' + esc(entry.model_name) + "</text>";
      const arms = entry.tracks[trackKey].qa.arms || {{}};
      CONFIGS.forEach(function(cfg, cIdx) {{
        const m = arms[cfg];
        if (!m || m[metricKey] === null || m[metricKey] === undefined) return;
        const v = Number(m[metricKey]);
        const x = padL + (v / maxVal) * plotW;
        const y = cyBase + (cIdx - 2.5) * 7;
        const lbl = isScore ? ("Score " + v.toFixed(1)) : (isTime ? (v.toFixed(1) + " s") : ("F1 " + v.toFixed(3)));
        svg += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="5" fill="' + COLORS[cIdx] + '" opacity="0.9"><title>' +
          esc(entry.model_name + " / " + cfg + ": " + lbl) + "</title></circle>";
      }});
    }});
    svg += "</svg>";

    let legend = '<div class="legend">';
    CONFIGS.forEach(function(cfg, idx) {{
      legend += '<span><i class="swatch" style="background:' + COLORS[idx] + '"></i>' + esc(cfg) + "</span>";
    }});
    legend += "</div>";
    document.getElementById("ablation-chart").innerHTML = svg + legend;

    let tbl = "<table><thead><tr><th>Model</th><th>Config</th><th class='num'>n</th><th class='num'>Score</th><th class='num'>Integrity</th><th class='num'>Recall</th><th class='num'>Precision</th><th class='num'>F1</th><th class='num'>Num. Fidelity</th><th class='num'>Trap Pass</th><th class='num'>Time / task</th></tr></thead><tbody>";
    activeEntries.forEach(function(entry) {{
      const arms = entry.tracks[trackKey].qa.arms || {{}};
      CONFIGS.forEach(function(cfg) {{
        const m = arms[cfg];
        if (!m) return;
        tbl += "<tr><td>" + esc(entry.model_name) + "</td><td>" + esc(cfg) + "</td><td class='num'>" + m.count +
          "</td><td class='num'>" + fmtDec(m.overall_score, 1) + "</td><td class='num'>" + fmtPct(m.integrity_rate) +
          "</td><td class='num'>" + fmtDec(m.mean_recall) + "</td><td class='num'>" + fmtDec(m.mean_precision) +
          "</td><td class='num'>" + fmtDec(m.mean_f1) + "</td><td class='num'>" + fmtDec(m.mean_numeric_fidelity) +
          "</td><td class='num'>" + fmtPct(m.trap_pass_rate) + "</td><td class='num'>" + fmtSec(m.mean_elapsed_seconds) + "</td></tr>";
      }});
    }});
    tbl += "</tbody></table>";
    document.getElementById("ablation-table").innerHTML = tbl;
  }}

  function renderTemperature(metricKey) {{
    const rows = DATA.temperature_sweep.rows;
    const temps = ["0.0", "0.2", "0.4", "0.6", "0.8"];
    const cfgs = ["Standard RAG", "Prompt-only agent", "Rule-guarded agent"];
    const cfgColors = {{"Standard RAG":"#5c7cfa", "Prompt-only agent":"#7cd4ff", "Rule-guarded agent":"#42d782"}};
    const isScore = metricKey === "overall_score";
    const w = 920;
    const h = 300;
    const padL = 64;
    const padR = 30;
    const padT = 26;
    const padB = 42;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const yMin = isScore ? 55.0 : 0.45;
    const yMax = isScore ? 102.0 : 1.02;
    const yTicks = isScore ? [60, 70, 80, 90, 100] : [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

    let svg = '<svg viewBox="0 0 ' + w + " " + h + '" width="' + w + '" height="' + h + '" xmlns="http://www.w3.org/2000/svg">';
    yTicks.forEach(function(val) {{
      const y = padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;
      svg += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (w - padR) + '" y2="' + y.toFixed(1) + '" stroke="rgba(86,160,255,0.18)" stroke-dasharray="3,3"/>';
      svg += '<text x="' + (padL - 10) + '" y="' + (y + 4).toFixed(1) + '" fill="#8aa0bd" font-size="11" text-anchor="end">' + (isScore ? val.toFixed(0) : val.toFixed(2)) + "</text>";
    }});
    temps.forEach(function(t, idx) {{
      const x = padL + (idx / (temps.length - 1)) * plotW;
      svg += '<text x="' + x.toFixed(1) + '" y="' + (h - 14) + '" fill="#8aa0bd" font-size="11.5" text-anchor="middle">T = ' + t + "</text>";
    }});

    cfgs.forEach(function(cfg) {{
      const pts = [];
      temps.forEach(function(t, idx) {{
        const match = rows.find(function(r) {{ return String(r.temperature) === t && r.config === cfg; }});
        if (!match) return;
        const val = Number(match[metricKey] || 0);
        const x = padL + (idx / (temps.length - 1)) * plotW;
        const y = padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;
        pts.push({{x: x, y: y, v: val, t: t}});
      }});
      if (pts.length > 1) {{
        const d = pts.map(function(p, i) {{ return (i === 0 ? "M" : "L") + p.x.toFixed(1) + " " + p.y.toFixed(1); }}).join(" ");
        svg += '<path d="' + d + '" fill="none" stroke="' + cfgColors[cfg] + '" stroke-width="2.5"/>';
      }}
      pts.forEach(function(p) {{
        const tip = isScore ? p.v.toFixed(1) : p.v.toFixed(3);
        svg += '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="4.5" fill="' + cfgColors[cfg] + '"><title>' +
          esc(cfg + " T=" + p.t + ": " + tip) + "</title></circle>";
      }});
    }});
    svg += "</svg>";

    const legendLbl = isScore ? " (6-pillar QA Score)" : (metricKey === "trap_pass_mean" ? " (Trap Pass)" : " (QA F1)");
    let legend = '<div class="legend">';
    cfgs.forEach(function(cfg) {{
      legend += '<span><i class="swatch" style="background:' + cfgColors[cfg] + '"></i>' + esc(cfg) + legendLbl + "</span>";
    }});
    legend += "</div>";
    document.getElementById("temp-chart").innerHTML = svg + legend;

    let tbl = "<table><thead><tr><th>Temp</th><th>Config</th><th class='num'>n</th><th class='num'>Score</th><th class='num'>F1</th><th class='num'>Num. Fidelity</th><th class='num'>Trap Pass</th><th class='num'>Guard Viol.</th><th class='num'>Guard Repair</th></tr></thead><tbody>";
    rows.forEach(function(r) {{
      tbl += "<tr><td>" + esc(r.temperature) + "</td><td>" + esc(r.config) + "</td><td class='num'>" + r.n +
        "</td><td class='num'>" + fmtDec(r.overall_score, 1) + "</td><td class='num'>" + fmtDec(r.f1_mean) +
        "</td><td class='num'>" + fmtDec(r.num_fidelity_mean) + "</td><td class='num'>" + fmtPct(r.trap_pass_mean) +
        "</td><td class='num'>" + fmtPct(r.guard_violation_rate || 0) + "</td><td class='num'>" + fmtPct(r.guard_repair_rate || 0) + "</td></tr>";
    }});
    tbl += "</tbody></table>";
    document.getElementById("temp-table").innerHTML = tbl;
  }}

  document.querySelectorAll(".tab-btn").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      document.querySelectorAll(".tab-btn").forEach(function(b) {{ b.classList.remove("active"); }});
      document.querySelectorAll(".panel").forEach(function(p) {{ p.classList.remove("active"); }});
      btn.classList.add("active");
      document.getElementById("tab-" + btn.getAttribute("data-tab")).classList.add("active");
    }});
  }});

  function refreshOverview() {{
    renderOverviewChart(document.getElementById("overview-scope").value, document.getElementById("overview-chart-mode").value);
  }}
  document.getElementById("overview-scope").addEventListener("change", refreshOverview);
  document.getElementById("overview-chart-mode").addEventListener("change", refreshOverview);

  function refreshAblation() {{
    renderAblation(document.getElementById("ablation-track").value, document.getElementById("ablation-metric").value);
  }}
  document.getElementById("ablation-track").addEventListener("change", refreshAblation);
  document.getElementById("ablation-metric").addEventListener("change", refreshAblation);
  document.getElementById("temp-metric").addEventListener("change", function(e) {{
    renderTemperature(e.target.value);
  }});

  function renderSpecs() {{
    const qr = DATA.quant_reference || {{}};
    const naming = qr.naming_guide || [];
    const tiers = qr.catalog_tiers || [];

    let nHtml = "<h3>Quantization Naming Decoder</h3><table><thead><tr><th>Prefix / Tag</th><th>Scheme</th><th>What It Means</th></tr></thead><tbody>";
    naming.forEach(function(item) {{
      nHtml += "<tr><td><strong>" + esc(item.prefix) + "</strong></td><td>" + esc(item.scheme) + "</td><td style='white-space:normal'>" + esc(item.meaning) + "</td></tr>";
    }});
    nHtml += "</tbody></table>";
    document.getElementById("specs-naming-table").innerHTML = nHtml;

    let mHtml = "<h3>Full Model, Size, &amp; 16 GB Hardware Placement Matrix</h3><table><thead><tr>" +
      "<th>Family</th><th>Build / Quant</th><th>Params (Tot / Act)</th><th>Architecture</th><th>Scheme</th><th>Runtime Size</th><th>Context</th><th>16 GB GPU + 64 GB RAM Placement</th><th>Status</th>" +
      "</tr></thead><tbody>";
    tiers.forEach(function(item) {{
      const stCls = item.status === "Evaluated" ? "complete" : (item.status === "Running" ? "running" : "");
      const stHtml = stCls ? '<span class="badge ' + stCls + '">' + esc(item.status) + "</span>" : esc(item.status);
      mHtml += "<tr><td><strong>" + esc(item.family) + "</strong></td><td>" + esc(item.build) + "</td><td>" + esc(item.params) + "</td>" +
        "<td style='white-space:normal'>" + esc(item.architecture) + "</td><td style='white-space:normal'>" + esc(item.scheme) + "</td>" +
        "<td>" + esc(item.runtime_size) + "</td><td>" + esc(item.context) + "</td><td style='white-space:normal'>" + esc(item.placement_16gb) + "</td>" +
        "<td>" + stHtml + "</td></tr>";
    }});
    mHtml += "</tbody></table>";
    document.getElementById("specs-matrix-table").innerHTML = mHtml;
  }}

  refreshOverview();
  renderOverview();
  renderTrackTable("track_a", "track-a-table");
  renderTrackTable("track_b", "track-b-table");
  refreshAblation();
  renderTemperature("overall_score");
  renderSpecs();
}})();
</script>
</body>
</html>
"""


def build_all() -> None:
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(f"Missing schema: {SCHEMA_PATH}")
    if not TEMP_SWEEP_PATH.is_file():
        raise FileNotFoundError(f"Missing temperature sweep file: {TEMP_SWEEP_PATH}")
    if not QUANT_REF_PATH.is_file():
        raise FileNotFoundError(f"Missing quant reference file: {QUANT_REF_PATH}")

    entries: list[dict[str, Any]] = []
    for path in sorted(ENTRIES_DIR.glob("*.json")):
        raw_text = path.read_text(encoding="utf-8")
        validate_no_raw_keys(raw_text, path.name)
        entry = json.loads(raw_text)
        validate_entry(entry, path)
        entries.append(entry)

    if not entries:
        raise ValueError(f"No leaderboard entries found in {ENTRIES_DIR}")

    for entry in entries:
        for tkey in ("track_a", "track_b"):
            qa = entry["tracks"][tkey]["qa"]
            for arm_key in ("arms", "full_arms"):
                arm_map = qa.get(arm_key)
                if isinstance(arm_map, dict):
                    for metrics in arm_map.values():
                        metrics["integrity_rate"] = compute_integrity(metrics)
                        metrics["first_pass_clean_rate"] = compute_first_pass_clean(metrics)
                        metrics["quality_score"] = compute_quality_score(metrics)
                        metrics["speed_score"] = compute_speed_score(metrics.get("mean_elapsed_seconds"), SPEED_REF_SECONDS[(tkey, "qa")])
                        qa_s = compute_qa_score(metrics, tkey)
                        metrics["qa_score"] = qa_s
                        metrics["overall_score"] = qa_s
            disc = entry["tracks"][tkey]["discovery"]
            disc_map = disc.get("arms")
            if isinstance(disc_map, dict):
                for d_metrics in disc_map.values():
                    d_metrics["discovery_yield"] = compute_discovery_yield(d_metrics)
            rg_qa = (qa.get("arms") or {}).get("Rule-guarded agent")
            rg_disc = (disc.get("arms") or {}).get("Rule-guarded agent")
            re_qa = (qa.get("arms") or {}).get("ReAct tool agent")
            entry["tracks"][tkey]["total_speed_score"] = compute_total_speed_score(rg_qa, rg_disc, tkey)
            entry["tracks"][tkey]["total_score"] = compute_total_track_score(rg_qa, rg_disc, tkey)
            entry["tracks"][tkey]["guarded_qa_score"] = compute_qa_score(rg_qa, tkey)
            entry["tracks"][tkey]["react_qa_score"] = compute_qa_score(re_qa, tkey)

        ta_tr = entry["tracks"]["track_a"]
        tb_tr = entry["tracks"]["track_b"]
        entry["track_a_score"] = ta_tr["total_score"]
        entry["track_b_score"] = tb_tr["total_score"]
        entry["overall_score"] = compute_entry_overall_score(entry)
        ta_rg_s = ta_tr["guarded_qa_score"]
        tb_rg_s = tb_tr["guarded_qa_score"]
        entry["guarded_qa_score"] = (
            (ta_rg_s + tb_rg_s) / 2.0
            if (ta_rg_s is not None and tb_rg_s is not None)
            else (tb_rg_s if tb_rg_s is not None else ta_rg_s)
        )
        ta_re_s = ta_tr["react_qa_score"]
        tb_re_s = tb_tr["react_qa_score"]
        entry["react_qa_score"] = (
            (ta_re_s + tb_re_s) / 2.0
            if (ta_re_s is not None and tb_re_s is not None)
            else (tb_re_s if tb_re_s is not None else ta_re_s)
        )

    entries.sort(key=sort_key_entry)

    temp_text = TEMP_SWEEP_PATH.read_text(encoding="utf-8")
    validate_no_raw_keys(temp_text, TEMP_SWEEP_PATH.name)
    temp_sweep = json.loads(temp_text)
    validate_temp_sweep(temp_sweep)
    for row in temp_sweep["rows"]:
        n = int(row.get("n", 0) or 0)
        fc = int(row.get("false_contradictions", 0) or 0)
        hc = int(row.get("hallucinated_citations", 0) or 0)
        integrity = max(0.0, 1.0 - (fc + hc) / n) if n > 0 else 0.0
        fp_raw = row.get("first_pass_clean_rate")
        fp = (
            max(0.0, min(1.0, float(fp_raw)))
            if fp_raw is not None and not isinstance(fp_raw, bool)
            else max(0.0, 1.0 - float(row.get("guard_violation_rate", 0.0)))
        )
        quality = (float(row["f1_mean"]) + float(row["num_fidelity_mean"]) + float(row["trap_pass_mean"]) + integrity) / 4.0
        speed = compute_speed_score(row.get("mean_elapsed_seconds"), SPEED_REF_SECONDS[("track_a", "qa")])
        base90 = (
            20.0 * float(row["f1_mean"])
            + 20.0 * float(row["num_fidelity_mean"])
            + 20.0 * float(row["trap_pass_mean"])
            + 20.0 * integrity
            + 10.0 * fp
        )
        row["integrity_rate"] = integrity
        row["first_pass_clean_rate"] = fp
        row["quality_score"] = quality
        row["speed_score"] = speed
        row["overall_score"] = (base90 / 0.90) if speed is None else (base90 + 10.0 * speed)

    quant_text = QUANT_REF_PATH.read_text(encoding="utf-8")
    validate_no_raw_keys(quant_text, QUANT_REF_PATH.name)
    quant_ref = json.loads(quant_text)

    generated_at = datetime.date.today().isoformat()
    payload: dict[str, Any] = {
        "benchmark_name": "ELN-ReasonBench-Open",
        "generated_at": generated_at,
        "configs": list(FUNCTIONAL_CONFIGS),
        "entries": entries,
        "temperature_sweep": temp_sweep,
        "quant_reference": quant_ref,
    }

    md_text = render_markdown(entries, temp_sweep, quant_ref, generated_at)
    validate_no_raw_keys(md_text, "LEADERBOARD.md")
    (REPO_ROOT / "LEADERBOARD.md").write_text(md_text, encoding="utf-8")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lb_json_text = json.dumps(payload, indent=2) + "\n"
    validate_no_raw_keys(lb_json_text, "docs/leaderboard.json")
    (DOCS_DIR / "leaderboard.json").write_text(lb_json_text, encoding="utf-8")

    html_text = render_html(payload)
    validate_no_raw_keys(html_text, "docs/index.html")
    (DOCS_DIR / "index.html").write_text(html_text, encoding="utf-8")


if __name__ == "__main__":
    build_all()
    sys.stdout.write("Built LEADERBOARD.md, docs/leaderboard.json, and docs/index.html\n")
