# Contributing to ELN-ReasonBench-Open Leaderboard

ELN-ReasonBench-Open evaluates autonomous research agents on Electronic Lab Notebook (ELN) reasoning, trap resistance, numeric fidelity, and grounded hypothesis discovery.

## Benchmark Tracks

- **Track A (Open Synthetic ELN):** 36 QA questions (14 comparability/unit/missing-data traps) and 8 discovery targets built from a clean synthetic materials-science ELN fixture (`benchmarks/ELN-ReasonBench-Open`).
- **Track B (Held-out Real-Lab ELN):** 24-question primary QA subset (8 traps) and 4 discovery targets over masked real-lab thin-film specimen and substrate records.

## Functional Configurations

All leaderboard submissions report metrics using functional configuration names:

1. **Search-only** — Single-pass semantic and keyword retrieval without synthesis.
2. **Standard RAG** — Flat retrieval-augmented generation over retrieved snippets.
3. **ReAct tool agent** — Multi-step tool-calling agent without typed-table or rule guards.
4. **Typed-table filter** — Structured typed-table extraction without iterative agent reasoning.
5. **Prompt-only agent** — Full agent workflow with prompt-level comparability and unit guidance.
6. **Rule-guarded agent** — Full agent workflow with deterministic comparability, unit, and provenance guards.

## Evaluation Protocol

- **Decoding:** `temperature = 0.0`, `seed = 1`.
- **Provenance:** Record the SHA-256 hash of each benchmark input suite from `campaign_summary.json`.
- **Completeness:** Mark `"status": "complete"` only when all 4 stages (Track A QA, Track A Discovery, Track B QA, Track B Discovery) have `completed_trials == expected_trials` and `failed_trials == 0`. Incomplete runs must use `"status": "running"` and `null` metrics for unfinished stages.

## Submitting a New Entry

1. Run the evaluation suite via `python -m eln_agent_v2.evaluation.cli` at `T = 0.0`, `seed = 1`.
2. Create `leaderboard/entries/<model-slug>.json` conforming to `leaderboard/schema.json`.
3. Rebuild the static site and Markdown table:

```bash
python leaderboard/build_site.py
```

4. Run the verification tests:

```bash
python -m pytest tests/test_repo_hygiene.py tests/test_leaderboard.py -q
```

5. Open a pull request containing your `leaderboard/entries/<model-slug>.json` and the regenerated `LEADERBOARD.md`, `docs/leaderboard.json`, and `docs/index.html`.

## Future Benchmark Extension (`v2.0`)

See [ROADMAP_V2_HARD.md](ROADMAP_V2_HARD.md) for the planned `ELN-ReasonBench-Hard` (`v2.0`) extension covering unguided multi-project causal chains, multi-constraint experiment design, noisy instrument logs, and adversarial literature synthesis.
