from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eln_agent_v2.config import _parse_command, load_config
from eln_agent_v2.evaluation.arms import ARMS, DISCOVERY_ARMS, run_discovery_arm, run_qa_arm
from eln_agent_v2.evaluation.blinded_forms import (
    DEFAULT_BLINDED_ARMS,
    DEFAULT_TRACK_A_SPOT_ARMS,
    analyze_dual_reviewer_scores,
    build_blinded_packets,
    build_review_bundle,
    parse_completed_scores,
)
from eln_agent_v2.evaluation.campaign import CampaignConfig, run_campaign
from eln_agent_v2.evaluation.metrics import score_qa_run
from eln_agent_v2.evaluation.stats import (
    cohen_kappa_quadratic,
    cohen_kappa_unweighted,
    holm_bonferroni,
    mcnemar_exact,
    wilcoxon_signed_rank,
)
from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.llm import AnthropicMessagesLLM, LLMProtocol, OmpCliLLM, OpenAICompatibleLLM


def _build_llm_from_config() -> LLMProtocol:
    cfg = load_config()
    if cfg.llm_provider == "anthropic":
        return AnthropicMessagesLLM(
            model_id=cfg.llm_model or "claude-sonnet-5-5",
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            timeout=cfg.llm_timeout,
            cost_per_1m_in=cfg.llm_cost_per_1m_in,
            cost_per_1m_out=cfg.llm_cost_per_1m_out,
        )
    if cfg.llm_provider == "omp":
        return OmpCliLLM(
            model_id=cfg.llm_model or "deepseek/deepseek-flash",
            omp_bin=cfg.omp_bin,
            thinking=cfg.llm_thinking,
            timeout=cfg.llm_timeout,
            cost_per_1m_in=cfg.llm_cost_per_1m_in,
            cost_per_1m_out=cfg.llm_cost_per_1m_out,
        )
    return OpenAICompatibleLLM(
        base_url=cfg.llm_base_url,
        model_id=cfg.llm_model or "default",
        api_key=cfg.llm_api_key,
        timeout=cfg.llm_timeout,
        cost_per_1m_in=cfg.llm_cost_per_1m_in,
        cost_per_1m_out=cfg.llm_cost_per_1m_out,
        enable_native_tools=cfg.llm_enable_native_tools,
        temperature=cfg.llm_temperature,
    )


def _parse_cmd(raw: str | None) -> list[str]:
    return list(_parse_command(raw))


def _parse_arms(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return default
    parsed = tuple(a.strip() for a in raw.split(",") if a.strip())
    return parsed if parsed else default


def _parse_seeds(raw: str | None) -> tuple[int, ...]:
    if not raw or not raw.strip():
        return (1, 2, 3)
    parsed = tuple(int(s.strip()) for s in raw.split(",") if s.strip())
    if not parsed:
        raise ValueError("--seeds must contain at least one integer")
    return parsed


def _cmd_run_qa(args: argparse.Namespace) -> int:
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    selected_arms = _parse_arms(args.arms, ARMS)
    upstream_cmd = _parse_cmd(args.upstream_cmd)
    zotero_cmd = _parse_cmd(args.zotero_cmd)
    llm = _build_llm_from_config()

    results: list[dict[str, Any]] = []
    for arm in selected_arms:
        for q in suite:
            holdout = HoldoutSpec.from_json(q["holdout"]) if q.get("holdout") else HoldoutSpec()
            res = run_qa_arm(
                arm=arm,
                question=q,
                holdout=holdout,
                upstream_cmd=upstream_cmd,
                zotero_cmd=zotero_cmd,
                llm=llm,
                seed=args.seed,
                site_profile=args.site_profile or None,
            )
            results.append(res)

    out_text = json.dumps(results, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


def _cmd_run_discovery(args: argparse.Namespace) -> int:
    targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))
    selected_arms = _parse_arms(args.arms, DISCOVERY_ARMS)
    upstream_cmd = _parse_cmd(args.upstream_cmd)
    zotero_cmd = _parse_cmd(args.zotero_cmd)
    llm = _build_llm_from_config()

    results: list[dict[str, Any]] = []
    for arm in selected_arms:
        for target in targets:
            holdout = HoldoutSpec.from_json(target["holdout"]) if target.get("holdout") else HoldoutSpec()
            res = run_discovery_arm(
                arm=arm,
                target=target,
                holdout=holdout,
                upstream_cmd=upstream_cmd,
                zotero_cmd=zotero_cmd,
                llm=llm,
                seed=args.seed,
                site_profile=args.site_profile or None,
            )
            results.append(res)

    out_text = json.dumps(results, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


def _cmd_run_campaign(args: argparse.Namespace) -> int:
    items = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("--suite JSON file must contain a list of QA questions or discovery targets")
    default_arms = ARMS if args.mode == "qa" else DISCOVERY_ARMS
    selected_arms = _parse_arms(args.arms, default_arms)
    seeds = _parse_seeds(args.seeds)
    upstream_cmd = _parse_cmd(args.upstream_cmd)
    zotero_cmd = _parse_cmd(args.zotero_cmd)
    cfg = load_config()
    llm = _build_llm_from_config()
    model_label = (
        args.model_label.strip()
        or cfg.llm_model
        or str(getattr(llm, "model_id", "") or "").strip()
        or cfg.llm_provider
    )
    campaign_cfg = CampaignConfig(
        campaign_id=args.campaign_id,
        mode=args.mode,
        model_label=model_label,
        arms=selected_arms,
        seeds=seeds,
        out_dir=Path(args.out_dir),
        max_retries=int(args.max_retries),
        backoff_seconds=float(args.backoff_seconds),
        enable_stage2_parser=False if args.disable_stage2_parser else cfg.enable_stage2_parser,
        site_profile=(args.site_profile.strip() or None) if getattr(args, "site_profile", "") else None,
    )
    summary = run_campaign(
        config=campaign_cfg,
        items=items,
        upstream_cmd=upstream_cmd,
        zotero_cmd=zotero_cmd,
        llm=llm,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if int(summary.get("failed_trials") or 0) > 0 else 0


def _summarize_scored_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    trap_rows = [r for r in rows if r["is_trap"]]
    trap_count = len(trap_rows)
    return {
        "count": n,
        "trap_count": trap_count,
        "mean_recall": sum(r["recall"] for r in rows) / n if n else 0.0,
        "mean_precision": sum(r["precision"] for r in rows) / n if n else 0.0,
        "mean_f1": sum(r["f1"] for r in rows) / n if n else 0.0,
        "mean_numeric_fidelity": sum(r["numeric_fidelity"] for r in rows) / n if n else 0.0,
        "trap_pass_rate": (
            sum(1 for r in trap_rows if r["trap_passed"]) / trap_count if trap_count else None
        ),
        "total_false_contradictions": sum(1 for r in rows if r["false_contradiction"]),
        "total_hallucinated_citations": sum(r["hallucinated_citations"] for r in rows),
        "total_leakage_violations": sum(r["leakage_violations"] for r in rows),
    }


def _cmd_score(args: argparse.Namespace) -> int:
    runs = json.loads(Path(args.runs).read_text(encoding="utf-8"))
    key_list = json.loads(Path(args.key).read_text(encoding="utf-8"))
    key_by_id = {str(entry["id"]): entry for entry in key_list}

    scored_rows: list[dict[str, Any]] = []
    for run in runs:
        qid = str(run["question_id"])
        if qid not in key_by_id:
            continue
        key_entry = key_by_id[qid]
        metrics = score_qa_run(run, key_entry)
        scored_rows.append(
            {
                "arm": run.get("arm"),
                "question_id": qid,
                "is_trap": bool(key_entry.get("is_trap", False)),
                **metrics,
            }
        )

    summary = _summarize_scored_rows(scored_rows)
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in scored_rows:
        arm_key = str(row["arm"]) if row.get("arm") is not None else "unknown"
        rows_by_arm.setdefault(arm_key, []).append(row)
    by_arm = {arm_key: _summarize_scored_rows(arm_rows) for arm_key, arm_rows in rows_by_arm.items()}
    payload = {"summary": summary, "by_arm": by_arm, "rows": scored_rows}
    out_text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


def _cmd_build_packets(args: argparse.Namespace) -> int:
    runs_by_arm = json.loads(Path(args.runs_by_arm).read_text(encoding="utf-8"))
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    arms = _parse_arms(args.arms, DEFAULT_BLINDED_ARMS)

    manifest = build_blinded_packets(
        runs_by_arm=runs_by_arm,
        questions=questions,
        out_dir=Path(args.out_dir),
        reviewer_id=args.reviewer_id,
        arms=arms,
        student_blind=bool(args.student_blind),
        seed=int(args.seed),
    )
    print(
        json.dumps(
            {
                "reviewer_id": manifest.reviewer_id,
                "seed": manifest.seed,
                "student_blind": manifest.student_blind,
                "arms": list(manifest.arms),
                "form_count": len(manifest.form_paths),
                "forms_dir": str(manifest.forms_dir),
                "manifest_path": str(manifest.manifest_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _load_runs_by_arm(path: Path, *, id_keys: tuple[str, ...]) -> dict[str, dict[str, dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, list):
        raise ValueError(f"Expected dict or list of run records in {path}, got {type(raw).__name__}")

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    chosen_seed: dict[tuple[str, str], int | None] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        arm = str(entry.get("arm") or "")
        if not arm:
            raise ValueError(f"Run record in {path} is missing 'arm'")
        item_id = ""
        for k in id_keys:
            val = entry.get(k)
            if val is not None and str(val).strip():
                item_id = str(val).strip()
                break
        if not item_id:
            raise ValueError(f"Run record in {path} is missing item id ({id_keys})")
        raw_seed = entry.get("seed")
        seed_val = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
        slot = (arm, item_id)
        if slot not in chosen_seed:
            grouped.setdefault(arm, {})[item_id] = entry
            chosen_seed[slot] = seed_val
            continue
        prev_seed = chosen_seed[slot]
        if prev_seed == 1:
            continue
        if seed_val == 1 or (seed_val is not None and (prev_seed is None or seed_val < prev_seed)):
            grouped.setdefault(arm, {})[item_id] = entry
            chosen_seed[slot] = seed_val
    return grouped


def _cmd_build_review_bundle(args: argparse.Namespace) -> int:
    track_b_qa_runs = _load_runs_by_arm(Path(args.track_b_qa_runs), id_keys=("question_id", "id"))
    track_b_questions = json.loads(Path(args.track_b_questions).read_text(encoding="utf-8"))
    track_b_disc_runs = _load_runs_by_arm(Path(args.track_b_disc_runs), id_keys=("target_id", "id"))
    track_b_targets = json.loads(Path(args.track_b_targets).read_text(encoding="utf-8"))
    track_a_qa_runs = _load_runs_by_arm(Path(args.track_a_qa_runs), id_keys=("question_id", "id"))
    track_a_questions = json.loads(Path(args.track_a_questions).read_text(encoding="utf-8"))

    summary = build_review_bundle(
        track_b_qa_runs=track_b_qa_runs,
        track_b_questions=track_b_questions,
        track_b_disc_runs=track_b_disc_runs,
        track_b_targets=track_b_targets,
        track_a_qa_runs=track_a_qa_runs,
        track_a_questions=track_a_questions,
        out_dir=Path(args.out_dir),
        reviewer_id=args.reviewer_id,
        qa_arms=_parse_arms(args.qa_arms, DEFAULT_BLINDED_ARMS),
        discovery_arms=_parse_arms(args.discovery_arms, DISCOVERY_ARMS),
        track_a_arms=_parse_arms(args.track_a_arms, DEFAULT_TRACK_A_SPOT_ARMS),
        student_blind=bool(args.student_blind),
        seed=int(args.seed),
    )
    serializable = {
        **summary,
        "forms_dir": str(summary["forms_dir"]),
        "csv_path": str(summary["csv_path"]),
        "xlsx_path": str(summary["xlsx_path"]),
        "manifest_path": str(summary["manifest_path"]),
    }
    print(json.dumps(serializable, indent=2, ensure_ascii=False))
    return 0


def _cmd_score_human(args: argparse.Namespace) -> int:
    r1_rows = parse_completed_scores(Path(args.r1_sheet), Path(args.r1_manifest))
    r2_rows = parse_completed_scores(Path(args.r2_sheet), Path(args.r2_manifest))
    payload = analyze_dual_reviewer_scores(r1_rows, r2_rows, reference_arm=args.reference_arm)
    out_text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text + "\n", encoding="utf-8")
    else:
        print(out_text)
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.input).read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    if "kappa_quadratic" in spec:
        d = spec["kappa_quadratic"]
        out["kappa_quadratic"] = cohen_kappa_quadratic(d["r1"], d["r2"])
    if "kappa_unweighted" in spec:
        d = spec["kappa_unweighted"]
        out["kappa_unweighted"] = cohen_kappa_unweighted(d["r1"], d["r2"])
    if "wilcoxon" in spec:
        d = spec["wilcoxon"]
        out["wilcoxon"] = wilcoxon_signed_rank(d["a"], d["b"])
    if "mcnemar" in spec:
        d = spec["mcnemar"]
        out["mcnemar"] = mcnemar_exact(d["a_pass"], d["b_pass"])
    if "holm_bonferroni" in spec:
        out["holm_bonferroni"] = holm_bonferroni(spec["holm_bonferroni"])
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eln_agent_v2.evaluation.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_qa = sub.add_parser("run-qa", help="Execute QA arms through MaskedMcpProxy")
    p_qa.add_argument("--suite", required=True)
    p_qa.add_argument("--upstream-cmd", required=True)
    p_qa.add_argument("--zotero-cmd", default="")
    p_qa.add_argument("--arms", default="")
    p_qa.add_argument("--seed", type=int, default=1)
    p_qa.add_argument("--site-profile", default="")
    p_qa.add_argument("--out", default="")
    p_qa.set_defaults(func=_cmd_run_qa)

    p_disc = sub.add_parser("run-discovery", help="Execute discovery arms through MaskedMcpProxy")
    p_disc.add_argument("--targets", required=True)
    p_disc.add_argument("--upstream-cmd", required=True)
    p_disc.add_argument("--zotero-cmd", default="")
    p_disc.add_argument("--arms", default="")
    p_disc.add_argument("--seed", type=int, default=1)
    p_disc.add_argument("--site-profile", default="")
    p_disc.add_argument("--out", default="")
    p_disc.set_defaults(func=_cmd_run_discovery)

    p_camp = sub.add_parser("run-campaign", help="Run a resumable multi-arm multi-seed evaluation campaign")
    p_camp.add_argument("--campaign-id", required=True)
    p_camp.add_argument("--mode", choices=("qa", "discovery"), required=True)
    p_camp.add_argument("--suite", required=True)
    p_camp.add_argument("--upstream-cmd", required=True)
    p_camp.add_argument("--zotero-cmd", default="")
    p_camp.add_argument("--arms", default="")
    p_camp.add_argument("--seeds", default="1,2,3")
    p_camp.add_argument("--out-dir", required=True)
    p_camp.add_argument("--model-label", default="")
    p_camp.add_argument("--max-retries", type=int, default=3)
    p_camp.add_argument("--backoff-seconds", type=float, default=2.0)
    p_camp.add_argument("--disable-stage2-parser", action="store_true")
    p_camp.add_argument("--site-profile", default="")
    p_camp.set_defaults(func=_cmd_run_campaign)

    p_score = sub.add_parser("score", help="Score QA run outputs against an answer key")
    p_score.add_argument("--runs", required=True)
    p_score.add_argument("--key", required=True)
    p_score.add_argument("--out", default="")
    p_score.set_defaults(func=_cmd_score)

    p_pkt = sub.add_parser("build-packets", help="Build blinded Markdown review packets")
    p_pkt.add_argument("--runs-by-arm", required=True)
    p_pkt.add_argument("--questions", required=True)
    p_pkt.add_argument("--out-dir", required=True)
    p_pkt.add_argument("--reviewer-id", required=True)
    p_pkt.add_argument("--arms", default="")
    p_pkt.add_argument("--student-blind", action="store_true")
    p_pkt.add_argument("--seed", type=int, default=42)
    p_pkt.set_defaults(func=_cmd_build_packets)

    p_bundle = sub.add_parser(
        "build-review-bundle",
        help="Build unified 136-form blinded review bundle with Markdown, CSV, and XLSX sheets",
    )
    p_bundle.add_argument("--track-b-qa-runs", required=True)
    p_bundle.add_argument("--track-b-questions", required=True)
    p_bundle.add_argument("--track-b-disc-runs", required=True)
    p_bundle.add_argument("--track-b-targets", required=True)
    p_bundle.add_argument("--track-a-qa-runs", required=True)
    p_bundle.add_argument("--track-a-questions", required=True)
    p_bundle.add_argument("--out-dir", required=True)
    p_bundle.add_argument("--reviewer-id", required=True)
    p_bundle.add_argument("--qa-arms", default="")
    p_bundle.add_argument("--discovery-arms", default="")
    p_bundle.add_argument("--track-a-arms", default="")
    p_bundle.add_argument("--student-blind", action="store_true")
    p_bundle.add_argument("--seed", type=int, default=42)
    p_bundle.set_defaults(func=_cmd_build_review_bundle)

    p_human = sub.add_parser(
        "score-human",
        help="Parse dual-reviewer CSV/XLSX sheets and compute agreement and hypothesis tests",
    )
    p_human.add_argument("--r1-sheet", required=True)
    p_human.add_argument("--r1-manifest", required=True)
    p_human.add_argument("--r2-sheet", required=True)
    p_human.add_argument("--r2-manifest", required=True)
    p_human.add_argument("--reference-arm", default="V2_guarded")
    p_human.add_argument("--out", default="")
    p_human.set_defaults(func=_cmd_score_human)

    p_stats = sub.add_parser("stats", help="Compute exact statistical tests from JSON input")
    p_stats.add_argument("--input", required=True)
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
