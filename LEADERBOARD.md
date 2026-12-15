# ELN-ReasonBench-Open Leaderboard

Deterministic benchmark results (`T = 0.0`, `seed = 1`, commit `0a44785 / 27a8f5a / 479dfff / 64fe06e`), generated `2026-12-15`.

## Overall Leaderboard (Rule-Guarded System, 0–100)

- **Total Score (7-pillar, 0–100):** `15*F1 + 15*Num. Fidelity + 15*Trap Pass + 15*Integrity + 10*First-Pass Clean + 20*Guarded Discovery + 10*Speed`, where `Integrity = max(0, 1 - (FC + Halluc. Cit.) / n)`, `Guarded Discovery = min(1, mean_accepted / 3.0)`, and `Speed = 0.75*min(1, ref_qa / t_qa) + 0.25*min(1, ref_disc / t_disc)` (`ref_qa = 15 s` TA / `45 s` TB, `ref_disc = 75 s` TA / `155 s` TB). Combined Overall Score averages Track A and Track B when both are complete.
- **QA Score (6-pillar, 0–100):** `20*F1 + 20*Num. Fidelity + 20*Trap Pass + 20*Integrity + 10*First-Pass Clean + 10*Speed_QA` (used for cross-configuration `ReAct tool agent` vs. `Rule-guarded agent` comparison).

| Rank | Model | Params (Tot / Act) | Quant & Size | Status | Overall Score | Track A Score | Track B Score | ReAct -> Guarded QA | First-Pass Clean (TA / TB) | Disc. Acc. (TA / TB) | Time / task (TA / TB) |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Qwen 4 35B-A3B UD-Q4_K_XL | 35B / 3.0B | UD-Q4_K_XL (37.21 GB runtime (38.1 GB download)) | Complete | 97.8 | 98.8 | 96.7 | 73.3 -> 97.4 | 91.7% / 83.3% | 3.00 / 3.00 | 12.4 s / 43.0 s |
| 2 | Qwen 4 35B-A3B NVFP4 (Basalt) | 35B / 3.0B | NVFP4 (Basalt v0.7.3) (34.38 GB (32.02 GiB) self-contained .basalt) | Complete | 97.2 | 98.1 | 96.4 | 68.0 -> 96.9 | 86.1% / 79.2% | 3.00 / 3.00 | 10.1 s / 32.1 s |
| 3 | DeepSeek-V4.1-Flash (1214) | 552B MoE / 8B prefill / 16B decode (Cloud API) | High thinking (1214) (0 GB local (API)) | Complete | 95.1 | 96.4 | 93.8 | 67.8 -> 94.7 | 91.7% / 87.5% | 3.00 / 3.00 | 16.1 s / 65.3 s |
| 4 | DeepSeek-V4.1-Flash | Cloud MoE / Cloud API | High thinking (0 GB local (API)) | Complete | 94.6 | 96.9 | 92.4 | 49.2 -> 94.0 | 91.7% / 79.2% | 3.00 / 3.00 | 15.3 s / 72.4 s |
| 5 | Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | 35B / 3.0B (4.2B looped) | UD-Q4_K_XL + Loop (T=2) (36.39 GB runtime (MTP off)) | Complete | 90.8 | 92.1 | 89.6 | 73.8 -> 90.6 | 88.9% / 75.0% | 2.88 / 3.00 | 23.5 s / 87.2 s |
| 6 | Inkling 2 Mini SQ-15 | 26.4B / 3.4B (5.4B looped) | SQ-15 (14.35 GB (13.36 GiB)) | Complete | 90.1 | 93.5 | 86.7 | 84.2 -> 90.8 | 94.4% / 70.8% | 2.88 / 2.75 | 22.2 s / 93.4 s |
| 7 | Inkling 2 Mini SQ-10 | 26.4B / 3.4B (5.4B looped) | SQ-10 (10.47 GB (9.75 GiB)) | Complete | 88.9 | 94.5 | 83.3 | 85.1 -> 91.5 | 94.4% / 75.0% | 2.75 / 2.25 | 17.5 s / 76.7 s |
| 8 | Qwen 3.8 IQ3_XXS | 122B / 3.0B | IQ3_XXS (44.47 GB pack (75.84 GB GGUF)) | Complete | 84.8 | 88.3 | 81.2 | 56.9 -> 89.8 | 91.7% / 70.8% | 2.38 / 1.75 | 40.5 s / 100.4 s |

## Track B — Held-out Real-Lab ELN (24-Question Primary Subset & 4 Discovery Targets)

| Model | Status | Total Score | QA Score | First-Pass Clean | Trap Pass | QA F1 | Time / task | Discovery Accepted | Discovery Rejected | Leaks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 4 35B-A3B UD-Q4_K_XL | Complete | 96.7 | 96.2 | 83.3% | 100.0% | 0.926 | 43.0 s | 3.00 | 0.00 | 0 |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Complete | 96.4 | 95.8 | 79.2% | 100.0% | 0.928 | 32.1 s | 3.00 | 0.00 | 0 |
| DeepSeek-V4.1-Flash (1214) | Complete | 93.8 | 93.6 | 87.5% | 100.0% | 0.920 | 65.3 s | 3.00 | 0.00 | 0 |
| DeepSeek-V4.1-Flash | Complete | 92.4 | 91.8 | 79.2% | 100.0% | 0.935 | 72.4 s | 3.00 | 0.00 | 0 |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Complete | 89.6 | 88.5 | 75.0% | 87.5% | 0.940 | 87.2 s | 3.00 | 0.00 | 0 |
| Inkling 2 Mini SQ-15 | Complete | 86.7 | 87.0 | 70.8% | 87.5% | 0.951 | 93.4 s | 2.75 | 0.25 | 0 |
| Inkling 2 Mini SQ-10 | Complete | 83.3 | 86.4 | 75.0% | 75.0% | 0.951 | 76.7 s | 2.25 | 0.75 | 0 |
| Qwen 3.8 IQ3_XXS | Complete | 81.2 | 88.4 | 70.8% | 100.0% | 0.941 | 100.4 s | 1.75 | 1.25 | 0 |

## Track A — Open Synthetic ELN (36 Questions & 8 Discovery Targets)

| Model | Status | Total Score | QA Score | First-Pass Clean | Trap Pass | QA F1 | Time / task | Discovery Accepted | Discovery Rejected | Leaks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 4 35B-A3B UD-Q4_K_XL | Complete | 98.8 | 98.6 | 91.7% | 100.0% | 0.974 | 12.4 s | 3.00 | 0.00 | 0 |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Complete | 98.1 | 97.9 | 86.1% | 100.0% | 0.974 | 10.1 s | 3.00 | 0.00 | 0 |
| DeepSeek-V4.1-Flash | Complete | 96.9 | 96.2 | 91.7% | 92.9% | 0.951 | 15.3 s | 3.00 | 0.00 | 0 |
| DeepSeek-V4.1-Flash (1214) | Complete | 96.4 | 95.9 | 91.7% | 92.9% | 0.979 | 16.1 s | 3.00 | 0.00 | 0 |
| Inkling 2 Mini SQ-10 | Complete | 94.5 | 96.7 | 94.4% | 100.0% | 0.949 | 17.5 s | 2.75 | 0.25 | 0 |
| Inkling 2 Mini SQ-15 | Complete | 93.5 | 94.5 | 94.4% | 100.0% | 0.953 | 22.2 s | 2.88 | 0.12 | 0 |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Complete | 92.1 | 92.6 | 88.9% | 92.9% | 0.974 | 23.5 s | 2.88 | 0.12 | 0 |
| Qwen 3.8 IQ3_XXS | Complete | 88.3 | 91.2 | 91.7% | 100.0% | 0.959 | 40.5 s | 2.38 | 0.62 | 0 |

## Configuration Ablation (Track B & Track A QA)

| Model | Track | Config | n | Score | Integrity | Recall | Precision | F1 | Num. Fidelity | Trap Pass | FC | Halluc. Cit. | Time / task |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 4 35B-A3B UD-Q4_K_XL | Track B | Search-only | 24 | 56.5 | 100.0% | 0.803 | 0.306 | 0.412 | 0.788 | 0.0% | 0 | 0 | 0.8 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track B | Standard RAG | 24 | 68.0 | 91.7% | 0.789 | 0.504 | 0.578 | 0.821 | 37.5% | 2 | 0 | 9.8 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track B | ReAct tool agent | 24 | 72.4 | 54.2% | 0.965 | 0.738 | 0.791 | 0.972 | 50.0% | 2 | 9 | 26.0 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track B | Typed-table filter | 24 | 17.8 | 0.0% | 0.672 | 0.098 | 0.137 | 0.481 | 0.0% | 8 | 81 | 89.2 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track B | Prompt-only agent | 24 | 96.1 | 95.8% | 0.986 | 0.928 | 0.946 | 0.963 | 100.0% | 1 | 0 | 43.2 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track B | Rule-guarded agent | 24 | 96.2 | 100.0% | 0.972 | 0.916 | 0.926 | 0.968 | 100.0% | 0 | 0 | 43.0 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track A | Search-only | 36 | 50.8 | 86.1% | 0.944 | 0.255 | 0.382 | 0.600 | 7.1% | 5 | 0 | 2.6 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track A | Standard RAG | 36 | 62.4 | 75.0% | 0.944 | 0.510 | 0.619 | 0.642 | 42.9% | 7 | 2 | 8.4 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track A | ReAct tool agent | 36 | 74.3 | 50.0% | 0.991 | 0.769 | 0.838 | 1.000 | 50.0% | 5 | 13 | 13.8 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track A | Typed-table filter | 36 | 38.3 | 61.1% | 0.993 | 0.149 | 0.249 | 0.486 | 0.0% | 14 | 0 | 11.8 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track A | Prompt-only agent | 36 | 99.5 | 100.0% | 0.993 | 0.965 | 0.974 | 1.000 | 100.0% | 0 | 0 | 14.0 s |
| Qwen 4 35B-A3B UD-Q4_K_XL | Track A | Rule-guarded agent | 36 | 98.6 | 100.0% | 0.993 | 0.965 | 0.974 | 1.000 | 100.0% | 0 | 0 | 12.4 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track B | Standard RAG | 24 | 69.2 | 75.0% | 0.844 | 0.533 | 0.619 | 0.779 | 62.5% | 2 | 4 | 6.1 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track B | ReAct tool agent | 24 | 67.3 | 50.0% | 0.900 | 0.710 | 0.753 | 0.968 | 37.5% | 3 | 9 | 16.7 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track B | Prompt-only agent | 24 | 96.6 | 95.8% | 0.986 | 0.920 | 0.943 | 0.972 | 100.0% | 1 | 0 | 31.5 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track B | Rule-guarded agent | 24 | 95.8 | 100.0% | 0.972 | 0.919 | 0.928 | 0.968 | 100.0% | 0 | 0 | 32.1 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track A | Standard RAG | 36 | 63.6 | 80.6% | 0.944 | 0.527 | 0.644 | 0.633 | 42.9% | 6 | 1 | 5.7 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track A | ReAct tool agent | 36 | 68.7 | 30.6% | 0.972 | 0.780 | 0.831 | 0.991 | 50.0% | 5 | 20 | 9.1 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track A | Prompt-only agent | 36 | 94.5 | 100.0% | 0.993 | 0.972 | 0.979 | 1.000 | 78.6% | 0 | 0 | 9.4 s |
| Qwen 4 35B-A3B NVFP4 (Basalt) | Track A | Rule-guarded agent | 36 | 97.9 | 100.0% | 0.993 | 0.965 | 0.974 | 0.991 | 100.0% | 0 | 0 | 10.1 s |
| DeepSeek-V4.1-Flash (1214) | Track B | Search-only | 24 | 56.5 | 100.0% | 0.803 | 0.306 | 0.412 | 0.788 | 0.0% | 0 | 0 | 0.8 s |
| DeepSeek-V4.1-Flash (1214) | Track B | Standard RAG | 24 | 73.8 | 91.7% | 0.740 | 0.754 | 0.690 | 0.771 | 62.5% | 2 | 0 | 8.2 s |
| DeepSeek-V4.1-Flash (1214) | Track B | ReAct tool agent | 24 | 74.6 | 70.8% | 0.920 | 0.773 | 0.813 | 0.934 | 50.0% | 3 | 4 | 51.2 s |
| DeepSeek-V4.1-Flash (1214) | Track B | Prompt-only agent | 24 | 91.2 | 95.8% | 0.986 | 0.906 | 0.932 | 0.942 | 100.0% | 1 | 0 | 68.3 s |
| DeepSeek-V4.1-Flash (1214) | Track B | Rule-guarded agent | 24 | 93.6 | 100.0% | 0.962 | 0.913 | 0.920 | 0.977 | 100.0% | 0 | 0 | 65.3 s |
| DeepSeek-V4.1-Flash (1214) | Track A | Search-only | 36 | 50.8 | 86.1% | 0.944 | 0.255 | 0.382 | 0.600 | 7.1% | 5 | 0 | 2.0 s |
| DeepSeek-V4.1-Flash (1214) | Track A | Standard RAG | 36 | 65.5 | 86.1% | 0.935 | 0.711 | 0.771 | 0.603 | 35.7% | 4 | 1 | 6.8 s |
| DeepSeek-V4.1-Flash (1214) | Track A | ReAct tool agent | 36 | 60.9 | 2.8% | 0.975 | 0.829 | 0.862 | 0.963 | 57.1% | 6 | 29 | 27.2 s |
| DeepSeek-V4.1-Flash (1214) | Track A | Prompt-only agent | 36 | 95.5 | 100.0% | 0.993 | 0.972 | 0.979 | 0.963 | 92.9% | 0 | 0 | 16.7 s |
| DeepSeek-V4.1-Flash (1214) | Track A | Rule-guarded agent | 36 | 95.9 | 100.0% | 0.993 | 0.972 | 0.979 | 0.963 | 92.9% | 0 | 0 | 16.1 s |
| DeepSeek-V4.1-Flash | Track B | Search-only | 24 | 56.5 | 100.0% | 0.803 | 0.306 | 0.412 | 0.788 | 0.0% | 0 | 0 | 0.8 s |
| DeepSeek-V4.1-Flash | Track B | Standard RAG | 24 | 73.9 | 91.7% | 0.785 | 0.674 | 0.680 | 0.785 | 62.5% | 1 | 1 | 10.0 s |
| DeepSeek-V4.1-Flash | Track B | ReAct tool agent | 24 | 53.8 | 0.0% | 0.965 | 0.753 | 0.807 | 0.972 | 50.0% | 4 | 135 | 79.4 s |
| DeepSeek-V4.1-Flash | Track B | Typed-table filter | 24 | 15.0 | 0.0% | 0.737 | 0.106 | 0.154 | 0.442 | 0.0% | 8 | 47 | 166.5 s |
| DeepSeek-V4.1-Flash | Track B | Prompt-only agent | 24 | 94.4 | 100.0% | 0.972 | 0.943 | 0.943 | 0.980 | 100.0% | 0 | 0 | 66.9 s |
| DeepSeek-V4.1-Flash | Track B | Rule-guarded agent | 24 | 91.8 | 100.0% | 0.986 | 0.909 | 0.935 | 0.950 | 100.0% | 0 | 0 | 72.4 s |
| DeepSeek-V4.1-Flash | Track A | Search-only | 36 | 50.8 | 86.1% | 0.944 | 0.255 | 0.382 | 0.600 | 7.1% | 5 | 0 | 2.6 s |
| DeepSeek-V4.1-Flash | Track A | Standard RAG | 36 | 68.8 | 88.9% | 0.935 | 0.770 | 0.811 | 0.633 | 42.9% | 3 | 1 | 10.8 s |
| DeepSeek-V4.1-Flash | Track A | ReAct tool agent | 36 | 44.7 | 0.0% | 1.000 | 0.670 | 0.758 | 1.000 | 28.6% | 9 | 206 | 70.0 s |
| DeepSeek-V4.1-Flash | Track A | Typed-table filter | 36 | 34.2 | 61.1% | 0.993 | 0.148 | 0.249 | 0.468 | 0.0% | 14 | 0 | 22.8 s |
| DeepSeek-V4.1-Flash | Track A | Prompt-only agent | 36 | 95.7 | 100.0% | 0.984 | 0.953 | 0.957 | 1.000 | 85.7% | 0 | 0 | 14.4 s |
| DeepSeek-V4.1-Flash | Track A | Rule-guarded agent | 36 | 96.2 | 100.0% | 0.968 | 0.956 | 0.951 | 0.981 | 92.9% | 0 | 0 | 15.3 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track B | Standard RAG | 24 | 71.0 | 79.2% | 0.824 | 0.507 | 0.593 | 0.811 | 62.5% | 3 | 2 | 19.0 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track B | ReAct tool agent | 24 | 75.7 | 58.3% | 0.948 | 0.769 | 0.811 | 0.972 | 62.5% | 2 | 8 | 51.2 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track B | Prompt-only agent | 24 | 89.0 | 95.8% | 0.986 | 0.903 | 0.931 | 0.981 | 87.5% | 1 | 0 | 85.1 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track B | Rule-guarded agent | 24 | 88.5 | 100.0% | 0.986 | 0.919 | 0.940 | 0.977 | 87.5% | 0 | 0 | 87.2 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track A | Standard RAG | 36 | 54.0 | 61.1% | 0.944 | 0.472 | 0.592 | 0.642 | 21.4% | 10 | 4 | 14.8 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track A | ReAct tool agent | 36 | 71.9 | 66.7% | 0.972 | 0.726 | 0.795 | 0.972 | 50.0% | 5 | 7 | 24.1 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track A | Prompt-only agent | 36 | 93.0 | 100.0% | 0.984 | 0.972 | 0.972 | 0.991 | 92.9% | 0 | 0 | 26.0 s |
| Qwen 4 35B-A3B UD-Q4_K_XL (Looped) | Track A | Rule-guarded agent | 36 | 92.6 | 100.0% | 0.993 | 0.965 | 0.974 | 0.965 | 92.9% | 0 | 0 | 23.5 s |
| Inkling 2 Mini SQ-15 | Track B | Standard RAG | 24 | 65.5 | 91.7% | 0.772 | 0.804 | 0.739 | 0.642 | 37.5% | 2 | 0 | 13.5 s |
| Inkling 2 Mini SQ-15 | Track B | ReAct tool agent | 24 | 82.0 | 83.3% | 0.899 | 0.933 | 0.898 | 0.909 | 62.5% | 3 | 1 | 19.7 s |
| Inkling 2 Mini SQ-15 | Track B | Prompt-only agent | 24 | 92.8 | 100.0% | 0.979 | 0.973 | 0.973 | 0.962 | 100.0% | 0 | 0 | 91.4 s |
| Inkling 2 Mini SQ-15 | Track B | Rule-guarded agent | 24 | 87.0 | 100.0% | 0.951 | 0.976 | 0.951 | 0.929 | 87.5% | 0 | 0 | 93.4 s |
| Inkling 2 Mini SQ-15 | Track A | Standard RAG | 36 | 76.1 | 97.2% | 0.924 | 0.868 | 0.867 | 0.612 | 64.3% | 1 | 0 | 10.4 s |
| Inkling 2 Mini SQ-15 | Track A | ReAct tool agent | 36 | 86.5 | 83.3% | 0.947 | 0.825 | 0.854 | 0.963 | 78.6% | 1 | 5 | 15.9 s |
| Inkling 2 Mini SQ-15 | Track A | Prompt-only agent | 36 | 93.3 | 100.0% | 0.993 | 0.944 | 0.953 | 0.963 | 92.9% | 0 | 0 | 21.6 s |
| Inkling 2 Mini SQ-15 | Track A | Rule-guarded agent | 36 | 94.5 | 100.0% | 0.993 | 0.944 | 0.953 | 0.963 | 100.0% | 0 | 0 | 22.2 s |
| Inkling 2 Mini SQ-10 | Track B | Standard RAG | 24 | 65.8 | 83.3% | 0.789 | 0.731 | 0.708 | 0.646 | 50.0% | 1 | 3 | 12.3 s |
| Inkling 2 Mini SQ-10 | Track B | ReAct tool agent | 24 | 82.7 | 75.0% | 0.903 | 0.958 | 0.919 | 0.924 | 75.0% | 1 | 5 | 21.2 s |
| Inkling 2 Mini SQ-10 | Track B | Prompt-only agent | 24 | 86.9 | 100.0% | 0.976 | 0.949 | 0.956 | 0.920 | 75.0% | 0 | 0 | 74.7 s |
| Inkling 2 Mini SQ-10 | Track B | Rule-guarded agent | 24 | 86.4 | 100.0% | 0.976 | 0.942 | 0.951 | 0.953 | 75.0% | 0 | 0 | 76.7 s |
| Inkling 2 Mini SQ-10 | Track A | Standard RAG | 36 | 71.8 | 94.4% | 0.938 | 0.820 | 0.847 | 0.619 | 50.0% | 2 | 0 | 9.7 s |
| Inkling 2 Mini SQ-10 | Track A | ReAct tool agent | 36 | 87.5 | 83.3% | 0.965 | 0.836 | 0.875 | 0.963 | 78.6% | 1 | 5 | 13.6 s |
| Inkling 2 Mini SQ-10 | Track A | Prompt-only agent | 36 | 96.7 | 100.0% | 0.993 | 0.938 | 0.949 | 0.984 | 100.0% | 0 | 0 | 17.5 s |
| Inkling 2 Mini SQ-10 | Track A | Rule-guarded agent | 36 | 96.7 | 100.0% | 0.993 | 0.938 | 0.949 | 0.984 | 100.0% | 0 | 0 | 17.5 s |
| Qwen 3.8 IQ3_XXS | Track B | Standard RAG | 24 | 74.3 | 100.0% | 0.735 | 0.788 | 0.712 | 0.692 | 62.5% | 0 | 0 | 26.9 s |
| Qwen 3.8 IQ3_XXS | Track B | ReAct tool agent | 24 | 68.3 | 79.2% | 0.917 | 0.580 | 0.652 | 0.914 | 50.0% | 3 | 2 | 99.7 s |
| Qwen 3.8 IQ3_XXS | Track B | Prompt-only agent | 24 | 83.7 | 100.0% | 0.972 | 0.913 | 0.924 | 0.928 | 75.0% | 0 | 0 | 97.5 s |
| Qwen 3.8 IQ3_XXS | Track B | Rule-guarded agent | 24 | 88.4 | 100.0% | 0.947 | 0.959 | 0.941 | 0.901 | 100.0% | 0 | 0 | 100.4 s |
| Qwen 3.8 IQ3_XXS | Track A | Standard RAG | 36 | 70.8 | 97.2% | 0.944 | 0.826 | 0.860 | 0.550 | 64.3% | 1 | 0 | 23.4 s |
| Qwen 3.8 IQ3_XXS | Track A | ReAct tool agent | 36 | 45.5 | 0.0% | 0.965 | 0.612 | 0.707 | 1.000 | 21.4% | 10 | 28 | 64.5 s |
| Qwen 3.8 IQ3_XXS | Track A | Prompt-only agent | 36 | 91.0 | 100.0% | 0.984 | 0.950 | 0.959 | 0.956 | 100.0% | 0 | 0 | 42.0 s |
| Qwen 3.8 IQ3_XXS | Track A | Rule-guarded agent | 36 | 91.2 | 100.0% | 0.984 | 0.950 | 0.959 | 0.956 | 100.0% | 0 | 0 | 40.5 s |

## Temperature Sensitivity (Inkling 2 Mini SQ-10, Track A QA)

| Temperature | Config | n | Score | F1 Mean | Num. Fidelity Mean | Trap Pass Mean | Guard Violation Rate | Guard Repair Rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | Standard RAG | 36 | 71.8 | 0.847 | 0.619 | 50.0% | 0.0% | 0.0% |
| 0.0 | Prompt-only agent | 36 | 94.7 | 0.941 | 0.977 | 100.0% | 0.0% | 0.0% |
| 0.0 | Rule-guarded agent | 36 | 94.8 | 0.941 | 0.977 | 100.0% | 0.0% | 0.0% |
| 0.2 | Standard RAG | 108 | 76.5 | 0.854 | 0.619 | 66.7% | 0.0% | 0.0% |
| 0.2 | Prompt-only agent | 108 | 93.4 | 0.938 | 0.942 | 97.6% | 0.9% | 0.0% |
| 0.2 | Rule-guarded agent | 108 | 94.3 | 0.939 | 0.975 | 97.6% | 0.0% | 0.9% |
| 0.4 | Standard RAG | 108 | 74.7 | 0.844 | 0.605 | 61.9% | 0.0% | 0.0% |
| 0.4 | Prompt-only agent | 108 | 92.2 | 0.946 | 0.927 | 95.2% | 0.9% | 0.0% |
| 0.4 | Rule-guarded agent | 108 | 93.2 | 0.946 | 0.965 | 95.2% | 0.0% | 0.9% |
| 0.6 | Standard RAG | 108 | 73.9 | 0.850 | 0.607 | 59.5% | 0.0% | 0.0% |
| 0.6 | Prompt-only agent | 108 | 92.6 | 0.956 | 0.935 | 95.2% | 1.9% | 0.0% |
| 0.6 | Rule-guarded agent | 108 | 93.6 | 0.956 | 0.971 | 95.2% | 0.0% | 1.9% |
| 0.8 | Standard RAG | 108 | 72.3 | 0.868 | 0.594 | 54.8% | 0.0% | 0.0% |
| 0.8 | Prompt-only agent | 108 | 92.0 | 0.943 | 0.968 | 92.9% | 6.5% | 0.0% |
| 0.8 | Rule-guarded agent | 108 | 92.9 | 0.944 | 0.989 | 95.2% | 0.0% | 6.5% |

## Model & Quantization Specifications

### Quantization Naming Decoder

| Prefix / Tag | Scheme | What It Means |
|---|---|---|
| `SQ-10 / SQ-15 / SQ-20` | Strata native .strata v1.1 (SF4 + MX8) | Number denotes approximate weight file size in GB (10.47, 14.35, 19.37 GB), not bit-width. SQ-20 is bit-exact lossless (0.00000 KLD); SQ-15 and SQ-10 are mixed SF4/MX8 packs. |
| `Compact / Balanced / Ultra` | Strata native .strata v1.2 + PLE GGUF | VRAM-targeted tiers for Qwen 4 35B-A3B (11.49, 22.64, 28.08 GB model weights on GPU) paired with an 11.52 GB Q4 (or 21.76 GB Q8_0) PLE n-gram table in host RAM. |
| `UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS` | Unsloth Dynamic (UD) mixed-precision GGUF | Importance-matrix quantization (~4.5, ~4.0, ~3.0 bpw) that widens sensitive attention, gate, and down tensors to higher precision; converted to a Strata expert pack at install. |
| `IQ3_XXS / Q2_0 / IQ3_S (GSQ-RCO)` | ISTA-DASLab Group-wise Sensitivity Quantization + Residual Compensation | Calibration-compensated MoE GGUF (~3.0, ~2.0, ~3.5 bpw); two-shard GGUF download includes the PLE n-gram table, while the runtime Strata pack stores compacted expert bodies. |
| `Loop (T=2 / T=3)` | Zero-LoRA recurrent-depth adapter | Loops middle 16 layers L12..27 twice per token via 5 HyperConnection bridges (147 MB Strata dual-coda sidecar) with 0 modified base weights; disables MTP speculative drafting on CUDA. |

### Full Model, Size, & 16 GB Hardware Placement Matrix

| Family | Build / Quant | Params (Tot / Act) | Architecture | Scheme | Runtime Size | Context | 16 GB GPU + 64 GB RAM Placement | Status |
|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini | `SQ-10` | 26.4B / 3.4B (5.4B looped) | 24 physical -> 48 virtual looped visits + DFlash 2 | Strata .strata v1.1 (SF4 + MX8) | 10.47 GB (9.75 GiB) | 128K - 1M | 100% VRAM on 12-16 GB GPU (1.87 GB dense + 8.60 GB experts) | Evaluated |
| Inkling 2 Mini | `SQ-15` | 26.4B / 3.4B (5.4B looped) | 24 physical -> 48 virtual looped visits + DFlash 2 | Strata .strata v1.1 (SF4 + MX8) | 14.35 GB (13.36 GiB) | 128K - 1M | 100% VRAM on 16+ GB GPU (2.07 GB dense + 12.28 GB experts) | Evaluated |
| Inkling 2 Mini | `SQ-20` | 26.4B / 3.4B (5.4B looped) | 24 physical -> 48 virtual looped visits + DFlash 2 | Strata .strata v1.1 lossless (SF4 + MX8) | 19.37 GB (18.04 GiB) | 128K - 1M | 100% VRAM on 24+ GB GPU (hybrid spill on 16 GB) | Reference tier |
| Qwen 4 35B-A3B | `Compact` | 35B / 3.0B | 40 layers (10 full-attn + 30 GDN), 256 experts top-8 + PLE | Strata .strata v1.2 + PLE-Q4 | 23.39 GB (11.49 GB model + 11.52 GB PLE + 0.38 GB MTP) | 128K - 512K | 100% model in 16 GB VRAM; PLE table in host RAM | Reference tier |
| Qwen 4 35B-A3B | `Balanced` | 35B / 3.0B | 40 layers (10 full-attn + 30 GDN), 256 experts top-8 + PLE | Strata .strata v1.2 + PLE-Q4 | 34.54 GB (22.64 GB model + 11.52 GB PLE + 0.38 GB MTP) | 128K - 512K | 24 GB GPU tier (hybrid experts + PLE in RAM on 16 GB) | Reference tier |
| Qwen 4 35B-A3B | `Ultra` | 35B / 3.0B | 40 layers (10 full-attn + 30 GDN), 256 experts top-8 + PLE | Strata .strata v1.2 + PLE-Q4/Q8 | 39.98 GB (28.08 GB model + 11.52 GB PLE + 0.38 GB MTP) | 128K - 512K | 32+ GB GPU tier (hybrid on 16 GB) | Reference tier |
| Qwen 4 35B-A3B | `UD-Q4_K_XL` | 35B / 3.0B | 40 layers (10 full-attn + 30 GDN), 256 experts top-8 + PLE | Unsloth Dynamic GGUF (~4.5 bpw) + IQ4_NL PLE + MTP | 37.21 GB (24.72 GB trunk/experts + 11.52 GB PLE + 0.97 GB MTP) | 128K - 1M | Hybrid on 16 GB GPU (~5,800/10,240 expert slots in VRAM + 64 GB RAM) | Evaluated |
| Qwen 4 35B-A3B | `UD-Q4_K_XL + Loop (T=2)` | 35B / 3.0B (4.2B looped) | 40 layers (L12..27 looped 2x), 256 experts top-8 + PLE | Unsloth Dynamic GGUF (~4.5 bpw) + IQ4_NL PLE + 147 MB Loop | 36.39 GB (24.72 GB trunk/experts + 11.52 GB PLE + 0.15 GB Loop; MTP off) | 128K - 1M | Hybrid on 16 GB GPU (~5,800/10,240 expert slots in VRAM + 64 GB RAM) | Evaluated |
| Qwen 4 35B-A3B | `UD-IQ4_XS` | 35B / 3.0B | 40 layers (10 full-attn + 30 GDN), 256 experts top-8 + PLE | Unsloth Dynamic GGUF (~4.0 bpw) + IQ4_NL PLE + MTP | 33.01 GB (20.52 GB trunk/experts + 11.52 GB PLE + 0.97 GB MTP) | 128K - 1M | 20-24 GB GPU tier (hybrid on 16 GB + 64 GB RAM) | Reference tier |
| Qwen 4 35B-A3B | `UD-IQ3_XXS` | 35B / 3.0B | 40 layers (10 full-attn + 30 GDN), 256 experts top-8 + PLE | Unsloth Dynamic GGUF (~3.0 bpw) + IQ4_NL PLE + MTP | 29.70 GB (17.21 GB trunk/experts + 11.52 GB PLE + 0.97 GB MTP) | 128K - 1M | 16 GB GPU tier (hybrid PLE in RAM) | Reference tier |
| Qwen 3.8 Flash-Next | `Q2_0` | 122B / 3.0B | 48 layers, 512 experts/layer + PLE | GSQ-RCO GGUF (~2.0 bpw) + Strata pack | 35.48 GB pack (66.42 GB GGUF) | 128K | Hybrid 16 GB VRAM + 48+ GB RAM | Reference tier |
| Qwen 3.8 Flash-Next | `IQ3_XXS` | 122B / 3.0B | 48 layers, 512 experts/layer + PLE | GSQ-RCO GGUF (~3.0 bpw) + Strata pack | 44.47 GB pack (75.84 GB GGUF) | 128K | Hybrid 16 GB VRAM + 60+ GB RAM | Evaluated |
| Qwen 3.8 Flash-Next | `IQ3_S` | 122B / 3.0B | 48 layers, 512 experts/layer + PLE | GSQ-RCO GGUF (~3.5 bpw) + Strata pack | 51.85 GB pack (83.60 GB GGUF) | 128K | Hybrid 16 GB VRAM + 64 GB RAM | Reference tier |
| DeepSeek-V4.1-Flash | `High thinking` | Cloud MoE | Cloud reasoning endpoint | Server FP8/BF16 API | 0 GB local (Cloud API) | 128K+ | Remote API reference | Evaluated |
