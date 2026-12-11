from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from eln_agent_v2.evaluation.arms import ARMS, DISCOVERY_ARMS, EXTENDED_QA_ARMS, run_discovery_arm, run_qa_arm
from eln_agent_v2.evaluation.metrics import score_qa_run
from eln_agent_v2.gateway.holdout import HoldoutSpec
from eln_agent_v2.llm import LLMProtocol

_TRANSIENT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    httpx.HTTPError,
    TimeoutError,
    RuntimeError,
    OSError,
    ValueError,
)
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class CampaignConfig:
    campaign_id: str
    mode: Literal["qa", "discovery"]
    model_label: str
    arms: tuple[str, ...]
    seeds: tuple[int, ...]
    out_dir: Path
    max_retries: int = 3
    backoff_seconds: float = 2.0
    enable_stage2_parser: bool = True
    site_profile: str | None = None


def _sanitize_token(value: str, fallback: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", value.strip()).strip("._")
    return cleaned or fallback


def _item_id_field(mode: Literal["qa", "discovery"]) -> str:
    return "question_id" if mode == "qa" else "target_id"


def _resolve_item_id(item: Mapping[str, Any], mode: Literal["qa", "discovery"]) -> str:
    id_field = _item_id_field(mode)
    for key in ("id", id_field):
        val = item.get(key)
        if val is not None and not isinstance(val, bool) and str(val).strip():
            return str(val).strip()
    return "Q" if mode == "qa" else "D"


def _resolve_holdout(item: Mapping[str, Any]) -> HoldoutSpec:
    raw = item.get("holdout")
    if isinstance(raw, HoldoutSpec):
        return raw
    if raw:
        return HoldoutSpec.from_json(raw)
    return HoldoutSpec()


def _json_default(value: Any) -> Any:
    if isinstance(value, HoldoutSpec):
        return value.to_json()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _input_sha256(items: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        items,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _append_jsonl(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(entry), ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _load_valid_checkpoint(
    path: Path,
    *,
    arm: str,
    seed: int,
    id_field: str,
    expected_item_id: str,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("status") != "ok":
        return None
    if data.get("arm") != arm:
        return None
    seed_val = data.get("seed")
    if not isinstance(seed_val, int) or isinstance(seed_val, bool) or seed_val != int(seed):
        return None
    raw_item_id = data.get(id_field)
    if raw_item_id is None or str(raw_item_id) != expected_item_id:
        return None

    wrapped = data.get("result")
    if isinstance(wrapped, dict) and "answer_md" not in data and "proposals" not in data:
        res = dict(wrapped)
    else:
        res = {k: v for k, v in data.items() if k != "status"}
    res.setdefault("arm", arm)
    res.setdefault("seed", int(seed))
    res.setdefault(id_field, expected_item_id)
    return res


def _trial_cost_usd(result: Mapping[str, Any]) -> float:
    total = 0.0
    for row in result.get("usage") or ():
        if isinstance(row, Mapping):
            cost = row.get("estimated_cost_usd")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                total += float(cost)
    return total


def _trial_seconds(result: Mapping[str, Any]) -> float:
    elapsed = result.get("elapsed_seconds")
    if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
        return float(elapsed)
    total = 0.0
    for row in result.get("usage") or ():
        if isinstance(row, Mapping):
            secs = row.get("seconds")
            if isinstance(secs, (int, float)) and not isinstance(secs, bool):
                total += float(secs)
    return total


def _trial_leakage_violations(
    result: Mapping[str, Any],
    item: Mapping[str, Any],
    mode: Literal["qa", "discovery"],
) -> int:
    raw = result.get("leakage_violations")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw)
    if mode == "qa":
        return int(score_qa_run(result, item)["leakage_violations"])
    return 0


def _invoke_runner(
    runner: Callable[..., dict[str, Any]],
    *,
    mode: Literal["qa", "discovery"],
    arm: str,
    item: dict[str, Any],
    holdout: HoldoutSpec,
    upstream_cmd: list[str],
    zotero_cmd: list[str],
    llm: LLMProtocol,
    seed: int,
    enable_stage2_parser: bool,
    site_profile: str | None = None,
) -> dict[str, Any]:
    extra: dict[str, Any] = {"site_profile": site_profile} if site_profile is not None else {}
    if mode == "qa":
        return runner(
            arm=arm,
            question=item,
            holdout=holdout,
            upstream_cmd=upstream_cmd,
            zotero_cmd=zotero_cmd,
            llm=llm,
            seed=seed,
            enable_stage2_parser=enable_stage2_parser,
            **extra,
        )
    return runner(
        arm=arm,
        target=item,
        holdout=holdout,
        upstream_cmd=upstream_cmd,
        zotero_cmd=zotero_cmd,
        llm=llm,
        seed=seed,
        enable_stage2_parser=enable_stage2_parser,
        **extra,
    )


def _execute_trial_with_retries(
    *,
    config: CampaignConfig,
    runner: Callable[..., dict[str, Any]],
    arm: str,
    seed: int,
    item: dict[str, Any],
    item_id: str,
    id_field: str,
    holdout: HoldoutSpec,
    upstream_cmd: list[str],
    zotero_cmd: list[str],
    llm: LLMProtocol,
    trial_path: Path,
    errors_path: Path,
    sleep_fn: Callable[[float], None],
) -> dict[str, Any] | None:
    attempts = max(1, int(config.max_retries))
    raw_id = item.get("id")
    has_nonempty_id = (
        raw_id is not None
        and not isinstance(raw_id, bool)
        and bool(str(raw_id).strip())
    )
    payload_item = item if has_nonempty_id else {**item, "id": item_id}

    for attempt in range(attempts):
        try:
            raw_result = _invoke_runner(
                runner,
                mode=config.mode,
                arm=arm,
                item=payload_item,
                holdout=holdout,
                upstream_cmd=upstream_cmd,
                zotero_cmd=zotero_cmd,
                llm=llm,
                seed=seed,
                enable_stage2_parser=config.enable_stage2_parser,
                site_profile=config.site_profile,
            )
            if not isinstance(raw_result, Mapping):
                raise ValueError(f"Runner returned non-mapping result: {type(raw_result).__name__}")
            trial_result = dict(raw_result)
            trial_result.setdefault("arm", arm)
            trial_result.setdefault("seed", int(seed))
            trial_result.setdefault(id_field, item_id)
            checkpoint = dict(trial_result)
            checkpoint["status"] = "ok"
            _atomic_write_json(trial_path, checkpoint)
            return trial_result
        except _TRANSIENT_EXCEPTIONS as exc:
            is_last = attempt + 1 >= attempts
            _append_jsonl(
                errors_path,
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "campaign_id": config.campaign_id,
                    "mode": config.mode,
                    "arm": arm,
                    "seed": int(seed),
                    id_field: item_id,
                    "attempt": attempt + 1,
                    "max_retries": attempts,
                    "status": "error" if is_last else "retrying",
                    "error_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            if not is_last:
                sleep_fn(float(config.backoff_seconds) * (2**attempt))

    return None


def run_campaign(
    config: CampaignConfig,
    items: list[dict[str, Any]],
    upstream_cmd: list[str],
    zotero_cmd: list[str],
    llm: LLMProtocol,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    runner_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if config.mode not in ("qa", "discovery"):
        raise ValueError(f"Unknown campaign mode: {config.mode!r}. Expected 'qa' or 'discovery'.")
    if not config.arms:
        raise ValueError("CampaignConfig.arms must be non-empty.")
    if not config.seeds:
        raise ValueError("CampaignConfig.seeds must be non-empty.")

    if runner_fn is None:
        allowed_arms = EXTENDED_QA_ARMS if config.mode == "qa" else DISCOVERY_ARMS
        for arm in config.arms:
            if arm not in allowed_arms:
                raise ValueError(f"Unknown {config.mode} arm: {arm!r}. Expected one of {allowed_arms}")
        runner = run_qa_arm if config.mode == "qa" else run_discovery_arm
    else:
        runner = runner_fn

    out_dir = Path(config.out_dir)
    trials_dir = out_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    errors_path = out_dir / "errors.jsonl"
    id_field = _item_id_field(config.mode)

    completed_records: list[tuple[tuple[str, int, int], dict[str, Any], dict[str, Any]]] = []
    skipped_resumed = 0
    failed_trials = 0

    for arm in config.arms:
        safe_arm = _sanitize_token(arm, "arm")
        for seed in config.seeds:
            seed_int = int(seed)
            for item_index, item in enumerate(items):
                item_id = _resolve_item_id(item, config.mode)
                safe_item_id = _sanitize_token(item_id, f"item_{item_index}")
                trial_path = trials_dir / f"{safe_arm}__seed{seed_int}__{safe_item_id}.json"

                cached = _load_valid_checkpoint(
                    trial_path,
                    arm=arm,
                    seed=seed_int,
                    id_field=id_field,
                    expected_item_id=item_id,
                )
                if cached is not None:
                    skipped_resumed += 1
                    completed_records.append(((arm, seed_int, item_index), cached, item))
                    continue

                holdout = _resolve_holdout(item)
                result = _execute_trial_with_retries(
                    config=config,
                    runner=runner,
                    arm=arm,
                    seed=seed_int,
                    item=item,
                    item_id=item_id,
                    id_field=id_field,
                    holdout=holdout,
                    upstream_cmd=upstream_cmd,
                    zotero_cmd=zotero_cmd,
                    llm=llm,
                    trial_path=trial_path,
                    errors_path=errors_path,
                    sleep_fn=sleep_fn,
                )
                if result is None:
                    failed_trials += 1
                    continue
                completed_records.append(((arm, seed_int, item_index), result, item))

    completed_records.sort(key=lambda entry: entry[0])
    runs_all = [rec for _, rec, _ in completed_records]
    _atomic_write_json(out_dir / "runs_all.json", runs_all)

    expected_trials = len(config.arms) * len(config.seeds) * len(items)
    total_cost_usd = round(sum(_trial_cost_usd(rec) for rec in runs_all), 10)
    total_seconds = round(sum(_trial_seconds(rec) for rec in runs_all), 6)
    total_leakage = sum(
        _trial_leakage_violations(rec, item, config.mode) for _, rec, item in completed_records
    )

    summary = {
        "campaign_id": config.campaign_id,
        "mode": config.mode,
        "model_label": config.model_label,
        "enable_stage2_parser": bool(config.enable_stage2_parser),
        "input_sha256": _input_sha256(items),
        "arms": list(config.arms),
        "seeds": [int(s) for s in config.seeds],
        "expected_trials": expected_trials,
        "completed_trials": len(runs_all),
        "failed_trials": failed_trials,
        "skipped_resumed": skipped_resumed,
        "total_cost_usd": total_cost_usd,
        "total_seconds": total_seconds,
        "total_leakage_violations": total_leakage,
    }
    _atomic_write_json(out_dir / "campaign_summary.json", summary)
    return summary
