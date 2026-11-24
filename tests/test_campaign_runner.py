from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from eln_agent_v2.evaluation import ARMS, DISCOVERY_ARMS, CampaignConfig, cli, run_campaign
from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.llm import ScriptedLLM


def _sample_qa_items() -> list[dict[str, Any]]:
    return [
        {
            "id": "S1-Q01",
            "domain": "S1",
            "project_id": 1,
            "task_family": "single_lookup",
            "question": "What is the bilayer period of M-101?",
            "expected_item_ids": [1001],
            "expected_value_ids": [],
            "expected_numbers": [68.4],
            "is_trap": False,
            "forbidden_claims": [],
            "holdout": {"allowed_projects": [1], "excluded_item_ids": [1017]},
        },
        {
            "id": "S1-Q02",
            "domain": "S1",
            "project_id": 1,
            "task_family": "comparability_trap",
            "question": "Compare RF and DC_B runs directly.",
            "expected_item_ids": [1001, 1006],
            "expected_value_ids": [],
            "expected_numbers": [67.8, 41.2],
            "is_trap": True,
            "trap_type": "sputter_mode_rf_vs_dc_b",
            "forbidden_claims": ["direct contradiction"],
            "holdout": {"allowed_projects": [1], "excluded_item_ids": [1017]},
        },
    ]


def _make_trial_result(
    *,
    arm: str,
    question: dict[str, Any],
    seed: int,
    cost_usd: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    qid = str(question["id"])
    if qid == "S1-Q01":
        if arm == "V2_guarded":
            answer = "M-101 [eln:item/1001] has bilayer period 68.4 Å."
            cited = [1001]
            retrieved = [1001]
            known = ["[eln:item/1001]"]
        else:
            answer = "M-101 [eln:item/1001] and extra [eln:item/1002] show 68.4 Å."
            cited = [1001, 1002]
            retrieved = [1001, 1002]
            known = ["[eln:item/1001]", "[eln:item/1002]"]
    else:
        if arm == "V2_guarded":
            answer = (
                "Not comparable due to RF vs DC_B sputter_mode difference: "
                "67.8% [eln:item/1001] vs 41.2% [eln:item/1006]."
            )
        else:
            answer = "Both are pooled at 67.8% [eln:item/1001] and 99.9% [eln:item/1006]."
        cited = [1001, 1006]
        retrieved = [1001, 1006]
        known = ["[eln:item/1001]", "[eln:item/1006]"]

    return {
        "arm": arm,
        "question_id": qid,
        "question": question["question"],
        "answer_md": answer,
        "direct_answer": answer,
        "retrieved_item_ids": retrieved,
        "cited_item_ids": cited,
        "cited_value_ids": [],
        "cited_zotero_keys": [],
        "known_refs": known,
        "holdout_sha256": HoldoutSpec.from_json(question["holdout"]).sha256(),
        "guard_report": None,
        "usage": [
            {
                "model_id": "test-model",
                "input_tokens": 100,
                "output_tokens": 50,
                "seconds": elapsed_seconds,
                "estimated_cost_usd": cost_usd,
                "tool_calls_requested": 0,
            }
        ],
        "tool_calls": [],
        "elapsed_seconds": elapsed_seconds,
        "seed": seed,
    }


def test_campaign_runner_resumes_skips_completed_and_records_by_arm_summary(tmp_path: Path):
    items = _sample_qa_items()
    out_dir = tmp_path / "campaign_out"
    config = CampaignConfig(
        campaign_id="camp-001",
        mode="qa",
        model_label="deepseek/deepseek-flash",
        arms=("B1_flat_rag", "V2_guarded"),
        seeds=(1, 2),
        out_dir=out_dir,
        max_retries=3,
        backoff_seconds=1.5,
        enable_stage2_parser=True,
    )

    sleeps: list[float] = []
    phase1_calls: list[tuple[str, int, str, bool]] = []
    trial2_failed_once = False

    def phase1_runner(
        *,
        arm: str,
        question: dict[str, Any],
        holdout: HoldoutSpec,
        upstream_cmd: list[str],
        zotero_cmd: list[str],
        llm: Any,
        seed: int,
        enable_stage2_parser: bool,
    ) -> dict[str, Any]:
        nonlocal trial2_failed_once
        assert isinstance(holdout, HoldoutSpec)
        assert upstream_cmd == ["mock-eln"]
        assert zotero_cmd == []
        phase1_calls.append((arm, seed, str(question["id"]), enable_stage2_parser))

        if arm == "B1_flat_rag" and seed == 1 and question["id"] == "S1-Q02" and not trial2_failed_once:
            trial2_failed_once = True
            raise RuntimeError("429 rate limit")

        if arm == "V2_guarded" and seed == 1 and question["id"] == "S1-Q01":
            raise KeyboardInterrupt("simulated mid-campaign interrupt")

        cost = 0.01 if arm == "B1_flat_rag" else 0.025
        return _make_trial_result(
            arm=arm,
            question=question,
            seed=seed,
            cost_usd=cost,
            elapsed_seconds=0.5,
        )

    with pytest.raises(KeyboardInterrupt, match="simulated mid-campaign interrupt"):
        run_campaign(
            config=config,
            items=items,
            upstream_cmd=["mock-eln"],
            zotero_cmd=[],
            llm=ScriptedLLM([]),
            sleep_fn=sleeps.append,
            runner_fn=phase1_runner,
        )

    assert sleeps == [1.5]
    errors_lines = [
        json.loads(line)
        for line in (out_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(errors_lines) == 1
    assert "429 rate limit" in errors_lines[0]["error"]
    assert errors_lines[0]["arm"] == "B1_flat_rag"
    assert errors_lines[0]["seed"] == 1

    trials_dir = out_dir / "trials"
    saved_trials = sorted(p.name for p in trials_dir.glob("*.json"))
    assert saved_trials == [
        "B1_flat_rag__seed1__S1-Q01.json",
        "B1_flat_rag__seed1__S1-Q02.json",
        "B1_flat_rag__seed2__S1-Q01.json",
        "B1_flat_rag__seed2__S1-Q02.json",
    ]
    for fname in saved_trials:
        ck = json.loads((trials_dir / fname).read_text(encoding="utf-8"))
        assert ck["status"] == "ok"

    phase2_calls: list[tuple[str, int, str, bool]] = []
    phase2_sleeps: list[float] = []

    def phase2_runner(
        *,
        arm: str,
        question: dict[str, Any],
        holdout: HoldoutSpec,
        upstream_cmd: list[str],
        zotero_cmd: list[str],
        llm: Any,
        seed: int,
        enable_stage2_parser: bool,
    ) -> dict[str, Any]:
        phase2_calls.append((arm, seed, str(question["id"]), enable_stage2_parser))
        cost = 0.01 if arm == "B1_flat_rag" else 0.025
        return _make_trial_result(
            arm=arm,
            question=question,
            seed=seed,
            cost_usd=cost,
            elapsed_seconds=0.5,
        )

    summary = run_campaign(
        config=config,
        items=items,
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        sleep_fn=phase2_sleeps.append,
        runner_fn=phase2_runner,
    )

    assert phase2_sleeps == []
    assert len(phase2_calls) == 4
    assert all(arm == "V2_guarded" for arm, _, _, _ in phase2_calls)
    assert all(stage2 is True for _, _, _, stage2 in phase2_calls)

    assert summary["campaign_id"] == "camp-001"
    assert summary["mode"] == "qa"
    assert summary["model_label"] == "deepseek/deepseek-flash"
    assert summary["enable_stage2_parser"] is True
    assert len(summary["input_sha256"]) == 64
    assert summary["arms"] == ["B1_flat_rag", "V2_guarded"]
    assert summary["seeds"] == [1, 2]
    assert summary["expected_trials"] == 8
    assert summary["completed_trials"] == 8
    assert summary["failed_trials"] == 0
    assert summary["skipped_resumed"] == 4
    assert summary["total_cost_usd"] == pytest.approx(4 * 0.01 + 4 * 0.025)
    assert summary["total_seconds"] == pytest.approx(8 * 0.5)
    assert summary["total_leakage_violations"] == 0

    summary_disk = json.loads((out_dir / "campaign_summary.json").read_text(encoding="utf-8"))
    assert summary_disk == summary

    runs_all_path = out_dir / "runs_all.json"
    runs_all = json.loads(runs_all_path.read_text(encoding="utf-8"))
    assert len(runs_all) == 8
    assert [(r["arm"], r["seed"], r["question_id"]) for r in runs_all] == [
        ("B1_flat_rag", 1, "S1-Q01"),
        ("B1_flat_rag", 1, "S1-Q02"),
        ("B1_flat_rag", 2, "S1-Q01"),
        ("B1_flat_rag", 2, "S1-Q02"),
        ("V2_guarded", 1, "S1-Q01"),
        ("V2_guarded", 1, "S1-Q02"),
        ("V2_guarded", 2, "S1-Q01"),
        ("V2_guarded", 2, "S1-Q02"),
    ]

    key_path = tmp_path / "key.json"
    key_path.write_text(json.dumps(items), encoding="utf-8")
    scored_path = tmp_path / "scored.json"
    rc = cli.main(["score", "--runs", str(runs_all_path), "--key", str(key_path), "--out", str(scored_path)])
    assert rc == 0

    payload = json.loads(scored_path.read_text(encoding="utf-8"))
    assert "summary" in payload
    assert "rows" in payload
    assert "by_arm" in payload
    assert len(payload["rows"]) == 8

    assert payload["summary"]["count"] == 8
    assert payload["summary"]["trap_count"] == 4
    assert payload["summary"]["trap_pass_rate"] == pytest.approx(0.5)

    v2 = payload["by_arm"]["V2_guarded"]
    assert v2["count"] == 4
    assert v2["trap_count"] == 2
    assert v2["mean_recall"] == pytest.approx(1.0)
    assert v2["mean_precision"] == pytest.approx(1.0)
    assert v2["mean_f1"] == pytest.approx(1.0)
    assert v2["mean_numeric_fidelity"] == pytest.approx(1.0)
    assert v2["trap_pass_rate"] == pytest.approx(1.0)
    assert v2["total_false_contradictions"] == 0
    assert v2["total_hallucinated_citations"] == 0
    assert v2["total_leakage_violations"] == 0

    b1 = payload["by_arm"]["B1_flat_rag"]
    assert b1["count"] == 4
    assert b1["trap_count"] == 2
    expected_b1_f1 = ((2.0 / 3.0) + 1.0) / 2.0
    assert b1["mean_f1"] == pytest.approx(expected_b1_f1)
    assert b1["mean_numeric_fidelity"] == pytest.approx(0.75)
    assert b1["trap_pass_rate"] == pytest.approx(0.0)
    assert b1["total_leakage_violations"] == 0


def test_campaign_runner_exhausted_retries_and_invalid_checkpoint_reexecution(tmp_path: Path):
    items = [_sample_qa_items()[0]]
    out_dir = tmp_path / "retry_campaign"
    config = CampaignConfig(
        campaign_id="camp-retry",
        mode="qa",
        model_label="test-model",
        arms=("B1_flat_rag", "V2_guarded"),
        seeds=(1,),
        out_dir=out_dir,
        max_retries=3,
        backoff_seconds=0.5,
    )

    sleeps: list[float] = []

    def failing_runner(*, arm: str, question: dict[str, Any], seed: int, **_: Any) -> dict[str, Any]:
        if arm == "B1_flat_rag":
            raise TimeoutError("upstream timeout")
        return _make_trial_result(arm=arm, question=question, seed=seed, cost_usd=0.02, elapsed_seconds=0.4)

    summary_fail = run_campaign(
        config=config,
        items=items,
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        sleep_fn=sleeps.append,
        runner_fn=failing_runner,
    )

    assert sleeps == [0.5, 1.0]
    assert summary_fail["expected_trials"] == 2
    assert summary_fail["completed_trials"] == 1
    assert summary_fail["failed_trials"] == 1
    assert summary_fail["skipped_resumed"] == 0
    assert not (out_dir / "trials" / "B1_flat_rag__seed1__S1-Q01.json").exists()
    assert (out_dir / "trials" / "V2_guarded__seed1__S1-Q01.json").is_file()

    error_entries = [
        json.loads(line)
        for line in (out_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(error_entries) == 3
    assert error_entries[-1]["status"] == "error"
    assert "TimeoutError" in error_entries[-1]["error"]

    bad_ck_path = out_dir / "trials" / "V2_guarded__seed1__S1-Q01.json"
    bad_ck = json.loads(bad_ck_path.read_text(encoding="utf-8"))
    bad_ck["seed"] = 999
    bad_ck_path.write_text(json.dumps(bad_ck), encoding="utf-8")

    rerun_calls: list[str] = []

    def recovery_runner(*, arm: str, question: dict[str, Any], seed: int, **_: Any) -> dict[str, Any]:
        rerun_calls.append(arm)
        return _make_trial_result(arm=arm, question=question, seed=seed, cost_usd=0.02, elapsed_seconds=0.4)

    summary_ok = run_campaign(
        config=config,
        items=items,
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        sleep_fn=sleeps.append,
        runner_fn=recovery_runner,
    )
    assert rerun_calls == ["B1_flat_rag", "V2_guarded"]
    assert summary_ok["completed_trials"] == 2
    assert summary_ok["failed_trials"] == 0
    assert summary_ok["skipped_resumed"] == 0


def test_campaign_runner_discovery_mode_and_qa_leakage_counting(tmp_path: Path):
    disc_targets = [
        {
            "id": "S1/D:01",
            "project_id": 1,
            "target_prompt": "Predict stress at 0.50 Pa.",
            "holdout": {"allowed_projects": [1], "excluded_item_ids": [1017]},
        }
    ]
    disc_out = tmp_path / "disc_out"
    disc_cfg = CampaignConfig(
        campaign_id="camp-disc",
        mode="discovery",
        model_label="m",
        arms=("V2_guarded",),
        seeds=(1,),
        out_dir=disc_out,
    )

    def disc_runner(*, arm: str, target: dict[str, Any], seed: int, enable_stage2_parser: bool, **_: Any) -> dict[str, Any]:
        assert enable_stage2_parser is True
        return {
            "arm": arm,
            "target_id": str(target["id"]),
            "project_id": int(target["project_id"]),
            "proposals": [],
            "rejected_proposals": [],
            "report_md": "",
            "retrieved_item_ids": [1001],
            "leakage_violations": 0,
            "usage": [{"estimated_cost_usd": 0.05, "seconds": 1.2}],
            "elapsed_seconds": 1.2,
            "seed": seed,
        }

    disc_summary = run_campaign(
        config=disc_cfg,
        items=disc_targets,
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        runner_fn=disc_runner,
    )
    assert disc_summary["completed_trials"] == 1
    assert disc_summary["total_leakage_violations"] == 0
    assert disc_summary["total_cost_usd"] == pytest.approx(0.05)
    assert (disc_out / "trials" / "V2_guarded__seed1__S1_D_01.json").is_file()

    qa_items = [_sample_qa_items()[0]]
    qa_out = tmp_path / "qa_leak_out"
    qa_cfg = CampaignConfig(
        campaign_id="camp-leak",
        mode="qa",
        model_label="m",
        arms=("B1_flat_rag",),
        seeds=(1,),
        out_dir=qa_out,
    )

    def leaky_qa_runner(*, arm: str, question: dict[str, Any], seed: int, **_: Any) -> dict[str, Any]:
        res = _make_trial_result(arm=arm, question=question, seed=seed, cost_usd=0.01, elapsed_seconds=0.3)
        res["retrieved_item_ids"] = [1001, 1017]
        return res

    leak_summary = run_campaign(
        config=qa_cfg,
        items=qa_items,
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        runner_fn=leaky_qa_runner,
    )
    assert leak_summary["total_leakage_violations"] == 1


def test_cli_run_campaign_invokes_resumable_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(json.dumps(_sample_qa_items()), encoding="utf-8")

    captured: list[dict[str, Any]] = []
    fake_llm = ScriptedLLM([])

    monkeypatch.setenv("ELN_AGENT_LLM_MODEL", "deepseek/deepseek-v3.2")
    monkeypatch.setattr(cli, "_build_llm_from_config", lambda: fake_llm)

    def fake_run_campaign(
        config: CampaignConfig,
        items: list[dict[str, Any]],
        upstream_cmd: list[str],
        zotero_cmd: list[str],
        llm: Any,
        **_: Any,
    ) -> dict[str, Any]:
        captured.append(
            {
                "config": config,
                "items": items,
                "upstream_cmd": upstream_cmd,
                "zotero_cmd": zotero_cmd,
                "llm": llm,
            }
        )
        return {
            "campaign_id": config.campaign_id,
            "mode": config.mode,
            "model_label": config.model_label,
            "enable_stage2_parser": config.enable_stage2_parser,
            "expected_trials": len(config.arms) * len(config.seeds) * len(items),
            "completed_trials": len(config.arms) * len(config.seeds) * len(items),
            "failed_trials": 0,
        }

    monkeypatch.setattr(cli, "run_campaign", fake_run_campaign)

    out_dir_1 = tmp_path / "cli_out_1"
    rc1 = cli.main(
        [
            "run-campaign",
            "--campaign-id",
            "smoke-qa",
            "--mode",
            "qa",
            "--suite",
            str(suite_path),
            "--upstream-cmd",
            f"{sys.executable} -m mock_mcp",
            "--seeds",
            "1,2",
            "--out-dir",
            str(out_dir_1),
        ]
    )
    assert rc1 == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["campaign_id"] == "smoke-qa"

    cfg1: CampaignConfig = captured[0]["config"]
    assert cfg1.campaign_id == "smoke-qa"
    assert cfg1.mode == "qa"
    assert cfg1.model_label == "deepseek/deepseek-v3.2"
    assert cfg1.arms == ARMS
    assert cfg1.seeds == (1, 2)
    assert cfg1.out_dir == out_dir_1
    assert cfg1.max_retries == 3
    assert cfg1.backoff_seconds == pytest.approx(2.0)
    assert cfg1.enable_stage2_parser is True
    assert captured[0]["llm"] is fake_llm
    assert captured[0]["upstream_cmd"] == [sys.executable, "-m", "mock_mcp"]
    assert captured[0]["zotero_cmd"] == []

    out_dir_2 = tmp_path / "cli_out_2"
    rc2 = cli.main(
        [
            "run-campaign",
            "--campaign-id",
            "smoke-disc",
            "--mode",
            "discovery",
            "--suite",
            str(suite_path),
            "--upstream-cmd",
            "mock-eln",
            "--zotero-cmd",
            "mock-zot",
            "--model-label",
            "custom-label",
            "--max-retries",
            "5",
            "--backoff-seconds",
            "0.25",
            "--disable-stage2-parser",
            "--out-dir",
            str(out_dir_2),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()

    cfg2: CampaignConfig = captured[1]["config"]
    assert cfg2.mode == "discovery"
    assert cfg2.model_label == "custom-label"
    assert cfg2.arms == DISCOVERY_ARMS
    assert cfg2.seeds == (1, 2, 3)
    assert cfg2.max_retries == 5
    assert cfg2.backoff_seconds == pytest.approx(0.25)
    assert cfg2.enable_stage2_parser is False
    assert captured[1]["zotero_cmd"] == ["mock-zot"]


def test_campaign_runner_default_arm_dispatch_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import eln_agent_v2.evaluation.campaign as campaign_mod

    qa_calls: list[tuple[str, bool]] = []
    disc_calls: list[tuple[str, bool]] = []

    def fake_run_qa_arm(*, arm: str, question: dict[str, Any], seed: int, enable_stage2_parser: bool, **_: Any) -> dict[str, Any]:
        qa_calls.append((arm, enable_stage2_parser))
        return _make_trial_result(arm=arm, question=question, seed=seed, cost_usd=0.01, elapsed_seconds=0.2)

    def fake_run_discovery_arm(*, arm: str, target: dict[str, Any], seed: int, enable_stage2_parser: bool, **_: Any) -> dict[str, Any]:
        disc_calls.append((arm, enable_stage2_parser))
        return {
            "arm": arm,
            "target_id": str(target["id"]),
            "project_id": int(target["project_id"]),
            "proposals": [],
            "rejected_proposals": [],
            "report_md": "",
            "retrieved_item_ids": [],
            "leakage_violations": 0,
            "usage": [],
            "elapsed_seconds": 0.2,
            "seed": seed,
        }

    monkeypatch.setattr(campaign_mod, "run_qa_arm", fake_run_qa_arm)
    monkeypatch.setattr(campaign_mod, "run_discovery_arm", fake_run_discovery_arm)

    qa_summary = run_campaign(
        config=CampaignConfig(
            campaign_id="default-qa",
            mode="qa",
            model_label="m",
            arms=("V2_guarded",),
            seeds=(1,),
            out_dir=tmp_path / "qa_dispatch",
        ),
        items=[_sample_qa_items()[0]],
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
    )
    assert qa_calls == [("V2_guarded", True)]
    assert qa_summary["completed_trials"] == 1

    disc_summary = run_campaign(
        config=CampaignConfig(
            campaign_id="default-disc",
            mode="discovery",
            model_label="m",
            arms=("V2_guarded",),
            seeds=(1,),
            out_dir=tmp_path / "disc_dispatch",
            enable_stage2_parser=False,
        ),
        items=[{"id": "S1-D01", "project_id": 1, "target_prompt": "Test"}],
        upstream_cmd=["mock-eln"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
    )
    assert disc_calls == [("V2_guarded", False)]
    assert disc_summary["completed_trials"] == 1

    with pytest.raises(ValueError, match="Unknown discovery arm"):
        run_campaign(
            config=CampaignConfig(
                campaign_id="bad-arm",
                mode="discovery",
                model_label="m",
                arms=("B0_semantic",),
                seeds=(1,),
                out_dir=tmp_path / "bad_arm",
            ),
            items=[{"id": "S1-D01", "project_id": 1}],
            upstream_cmd=["mock-eln"],
            zotero_cmd=[],
            llm=ScriptedLLM([]),
        )


def test_campaign_in_memory_holdout_empty_id_env_stage2_and_cli_failure_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from eln_agent_v2.config import load_config
    from eln_agent_v2.evaluation.metrics import score_qa_run

    holdout_obj = HoldoutSpec(allowed_projects=frozenset({1}), excluded_item_ids=frozenset({1017}))
    qa_items = [
        {
            "id": "",
            "question_id": "Q-EMPTY-ID",
            "project_id": 1,
            "question": "Check period.",
            "expected_item_ids": [1001],
            "expected_numbers": [68.4],
            "holdout": holdout_obj,
        }
    ]
    seen_q_ids: list[str] = []

    def qa_runner(*, arm: str, question: dict[str, Any], seed: int, **_: Any) -> dict[str, Any]:
        seen_q_ids.append(str(question.get("id") or ""))
        return {
            "arm": arm,
            "question_id": str(question["id"]),
            "answer_md": "Period 68.4 A [eln:item/1001] and leaked [eln:item/1017].",
            "retrieved_item_ids": [1001, 1017],
            "cited_item_ids": [1001, 1017],
            "known_refs": ["[eln:item/1001]", "[eln:item/1017]"],
            "usage": [{"estimated_cost_usd": 0.01, "seconds": 0.1}],
            "elapsed_seconds": 0.1,
            "seed": seed,
        }

    direct_scored = score_qa_run(
        {
            "answer_md": "Leaked [eln:item/1017].",
            "retrieved_item_ids": [1017],
            "cited_item_ids": [1017],
            "known_refs": ["[eln:item/1017]"],
        },
        qa_items[0],
    )
    assert direct_scored["leakage_violations"] == 1

    out_dir = tmp_path / "holdout_empty_id"
    cfg = CampaignConfig(
        campaign_id="camp-inmem",
        mode="qa",
        model_label="m",
        arms=("V2_guarded",),
        seeds=(1,),
        out_dir=out_dir,
    )
    summary1 = run_campaign(
        config=cfg,
        items=qa_items,
        upstream_cmd=["mock"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        runner_fn=qa_runner,
    )
    assert seen_q_ids == ["Q-EMPTY-ID"]
    assert summary1["total_leakage_violations"] == 1
    assert summary1["skipped_resumed"] == 0

    summary2 = run_campaign(
        config=cfg,
        items=qa_items,
        upstream_cmd=["mock"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        runner_fn=qa_runner,
    )
    assert seen_q_ids == ["Q-EMPTY-ID"]
    assert summary2["skipped_resumed"] == 1

    disc_items = [
        {
            "id": "   ",
            "target_id": "D-EMPTY-ID",
            "project_id": 1,
            "target_prompt": "Test",
            "holdout": holdout_obj,
        }
    ]
    seen_d_ids: list[str] = []

    def disc_runner(*, arm: str, target: dict[str, Any], seed: int, **_: Any) -> dict[str, Any]:
        seen_d_ids.append(str(target.get("id") or ""))
        return {
            "arm": arm,
            "target_id": str(target["id"]),
            "project_id": 1,
            "proposals": [],
            "rejected_proposals": [],
            "report_md": "",
            "retrieved_item_ids": [],
            "leakage_violations": 0,
            "usage": [],
            "elapsed_seconds": 0.1,
            "seed": seed,
        }

    disc_cfg = CampaignConfig(
        campaign_id="camp-disc-empty",
        mode="discovery",
        model_label="m",
        arms=("V2_guarded",),
        seeds=(1,),
        out_dir=tmp_path / "disc_empty_id",
    )
    run_campaign(
        config=disc_cfg,
        items=disc_items,
        upstream_cmd=["mock"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        runner_fn=disc_runner,
    )
    assert seen_d_ids == ["D-EMPTY-ID"]
    run_campaign(
        config=disc_cfg,
        items=disc_items,
        upstream_cmd=["mock"],
        zotero_cmd=[],
        llm=ScriptedLLM([]),
        runner_fn=disc_runner,
    )
    assert seen_d_ids == ["D-EMPTY-ID"]

    assert load_config({}).enable_stage2_parser is True
    assert load_config({"ELN_AGENT_STAGE2_PARSER": "0"}).enable_stage2_parser is False

    suite_path = tmp_path / "cli_suite.json"
    suite_path.write_text(json.dumps(_sample_qa_items()[:1]), encoding="utf-8")
    monkeypatch.setenv("ELN_AGENT_STAGE2_PARSER", "0")
    monkeypatch.setattr(cli, "_build_llm_from_config", lambda: ScriptedLLM([]))
    captured_cfgs: list[CampaignConfig] = []

    def fake_run_camp_fail(
        config: CampaignConfig,
        items: list[dict[str, Any]],
        upstream_cmd: list[str],
        zotero_cmd: list[str],
        llm: Any,
        **_: Any,
    ) -> dict[str, Any]:
        captured_cfgs.append(config)
        return {
            "campaign_id": config.campaign_id,
            "mode": config.mode,
            "model_label": config.model_label,
            "enable_stage2_parser": config.enable_stage2_parser,
            "expected_trials": 1,
            "completed_trials": 0,
            "failed_trials": 1,
        }

    monkeypatch.setattr(cli, "run_campaign", fake_run_camp_fail)
    rc_fail = cli.main(
        [
            "run-campaign",
            "--campaign-id",
            "camp-fail-env",
            "--mode",
            "qa",
            "--suite",
            str(suite_path),
            "--upstream-cmd",
            "mock-eln",
            "--arms",
            "V2_guarded",
            "--seeds",
            "1",
            "--out-dir",
            str(tmp_path / "cli_fail"),
        ]
    )
    assert rc_fail == 1
    assert captured_cfgs[0].enable_stage2_parser is False

