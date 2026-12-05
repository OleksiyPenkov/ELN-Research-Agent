# ELN-ReasonBench-Hard (v2.0) Roadmap

## 1. Scope and Baseline Findings (v1.0)

`ELN-ReasonBench-Open` (`v1.0`) separates unassisted agent configurations from rule-guarded configurations. On `v1.0`, the `ReAct tool agent` configuration scores `51.1–83.8` (`QA Score`, `0–100`) and produces up to `206` fabricated citations on Track A. The `Rule-guarded agent` configuration reaches `91.1–92.4` (`QA Score`, `0–100`) because deterministic harvesting, ontology comparability checks, and citation guards neutralize QA variance across compact local models and cloud models.

By contrast, autonomous `Guarded Discovery` (`0.25–1.75 / 3.00` accepted proposals on Track B) and `First-Pass Clean` rate (`66.7%–75.0%` on Track B QA) remain unsaturated on `v1.0`. `ELN-ReasonBench-Hard` (`v2.0`) extends the benchmark with harder unguided tasks so that stronger reasoning models can separate above the `v1.0` ceiling without changing frozen `v1.0` scores.

## 2. Tier H1 — Unguided Multi-Project Causal Chains

- Disable pre-harvested structured summary channels for `H1` tasks so every model selects MCP tools directly.
- Require synthesis across `3` or more linked projects, parent-child specimen lineages, and raw characterization curve files.
- Enforce a strict tool-call budget (`<= 12` calls per task) and embed cross-project process drift traps (chamber target wear, base pressure shift, and sputter-mode switches).

## 3. Tier H2 — Multi-Constraint Quantitative Experiment Design

- Provide incomplete factorial deposition series with competing engineering targets:
  - bilayer period tolerance (`+-1.5%`),
  - interface roughness upper bound,
  - film stress ceiling,
  - total deposition time budget.
- Require the agent to output a validated candidate parameter set and falsification plan.
- Grade candidate parameter sets with a deterministic forward physics oracle rather than lexical overlap alone.

## 4. Tier H3 — Noisy and Corrupted Instrument Logs

- Inject realistic laboratory file defects into raw measurement logs:
  - truncated or shifted CSV headers,
  - legacy unit mismatches (`nm` vs. `Å`, `mTorr` vs. `Pa`, `sccm` vs. `mL/min`),
  - sensor dropout spikes and `NaN` rows,
  - missing typed metadata fields that the agent must reconstruct from raw instrument headers and notes.

## 5. Tier H4 — Adversarial Literature and Negative-Result Synthesis

- Pair plausible external literature mechanisms with internal negative or refuted laboratory runs on the same material system.
- Require the agent to reject unsupported literature extrapolations, cite the refuting internal run, and state exact scope boundaries (`substrate` type, underlayer, deposition mode).

## 6. Suite Target and Schema Compatibility

- **Target suite size:** `40` `Track A-Hard` QA and tool-planning tasks plus `12` multi-constraint discovery targets, evaluated under `T = 0.0` and `seed = 1`.
- **Schema compatibility:** Add an optional `"track_a_hard"` object under `"tracks"` in `leaderboard/schema.json` (`v2.0`). Keep `"track_a"` and `"track_b"` (`v1.0`) unchanged so published `v1.0` results stay frozen and reproducible.
