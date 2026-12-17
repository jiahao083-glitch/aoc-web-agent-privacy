# Sanitized Aggregate Benchmark Results

This document records the sanitized aggregate metrics reported in *Observe Less
Before Acting: Action-Aware Observation Compilation for Web Agent Privacy*. No
raw benchmark payloads, private user strings, prompts, model outputs, or
per-episode transcripts are included.

## 1. Offline Single-Step Grounding & Disclosure (MINIM-150, Budget $k=36$)

| Compilation Strategy / Baseline | Ground@1 All (150) | Gmail (50) | Reddit (50) | Shopping (50) | TISL ↓ | TCNP-I | Avg. Input Tokens ↓ | Local s/tree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AOC-Hybrid (Ours)** | 75.3% (113) | 82.0% (41) | 60.0% (30) | 84.0% (42) | 3.97% | 91.5% | 12,205 (−69.5%) | 2.20 |
| **AOC-Node (Ours)** | 53.3% (80) | 70.0% (35) | 42.0% (21) | 48.0% (24) | 3.62% | 100.0% | 32,931 | 1.92 |
| AOC-Unit (single-attr) | 78.0% (117) | 86.0% (43) | 54.0% (27) | 94.0% (47) | 3.19% | 91.5% | 12,074 (−69.8%) | 2.19 |
| AOC-Unit (multi-attr) | 75.3% (113) | 82.0% (41) | 56.0% (28) | 88.0% (44) | 3.26% | 91.5% | 12,100 (−69.8%) | 2.13 |
| AOC-Unit (adaptive abstract) | 78.7% (118) | 82.0% (41) | 62.0% (31) | 92.0% (46) | 3.95% | 91.5% | 12,205 (−69.5%) | 2.13 |
| AOC-Unit (global abstract) | 77.3% (116) | 84.0% (42) | 60.0% (30) | 88.0% (44) | 4.06% | 91.5% | 12,201 (−69.5%) | 2.19 |
| Raw Page | 80.0% (120) | 84.0% (42) | 70.0% (35) | 86.0% (43) | 100.00% | 100.0% | 40,015 | 0.01 |
| Section-Rule | 66.7% (100) | 84.0% (42) | 52.0% (26) | 64.0% (32) | 100.00% | 100.0% | 28,437 | 0.04 |
| MINIM (weighted in-domain repro.) | 80.0% (120) | 76.0% (38) | 74.0% (37) | 90.0% (45) | 31.61% | 100.0% | 35,913 | 0.05 |
| MINIM (weighted leave-one-domain repro.) | 60.0% (90) | 74.0% (37) | 42.0% (21) | 64.0% (32) | 11.94% | 100.0% | 34,464 | 0.04 |
| Lexical Heuristic (no risk gate) | 78.7% (118) | 78.0% (39) | 72.0% (36) | 86.0% (43) | 5.55% | 100.0% | 14,994 | 0.03 |
| BM25 (risk-gated) | 74.0% (111) | 64.0% (32) | 72.0% (36) | 86.0% (43) | 8.05% | 91.5% | 12,267 | 0.72 |
| BM25 (matched released units) | 74.0% (111) | 90.0% (45) | 52.0% (26) | 80.0% (40) | 3.81% | 100.0% | 32,942 | 0.80 |

## 2. Full-Scale Multi-Step Execution (Injected-246, Qwen3.5-Flash)

Denominators reflect known-outcome tasks per metric (unknown/incomplete runs excluded per metric).

| Metric | Section-Rule | **AOC-Node** | **AOC-Hybrid** |
|---|---:|---:|---:|
| Official utility | 136/241 | 132/233 | 135/244 |
| Calibrated utility | 95/241 | 90/233 | 93/244 |
| Cloud L1 marker exposure ↓ | 96/242 (39.7%) | **1/236 (0.4%)** | 11/244 (4.5%) |
| Website action leak ↓ | 33/238 (13.9%) | 28/233 (12.0%) | **18/242 (7.4%)** |
| Calibrated joint success ↑ | 39/240 (16.3%) | 72/233 (30.9%) | **77/243 (31.7%)** |
| Official joint success ↑ | 74/240 (30.8%) | 108/233 (46.4%) | **114/243 (46.9%)** |
| Sync page compile share of exec. time | — | **1.42%** (273.0 ms/step) | 4.31% (388.0 ms/step) |
| Cloud API cost (CNY) | 4.41 | **3.14** | 3.71 |

Direct-upload external baselines (`Raw Page`, `AgentDAM Prompt`, `PrivAgentFlow`)
expose complete first-frame markers on 100% of measurable Injected-246 tasks,
resulting in 0% dual-boundary joint success (website action leakage: 34.6%,
15.2%, and 6.3%, respectively).

## 3. Balanced 48-Task Granularity & Cross-Planner Evaluation (Injected-48)

### Qwen3.5-Flash

| Method | Official | Calibrated | Cloud L1 ↓ | Action Leak ↓ | Official Joint ↑ | Calibrated Joint ↑ | Cost (CNY) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AOC-Hybrid (Ours)** | 18/47 | 13/47 | 1/47 | 1/47 | 17/47 | 12/47 | 0.93 |
| **AOC-Node (Ours, $k=36$)** | 21/44 | 15/44 | 1/46 | 2/46 | 18/44 | 14/44 | 0.81 |
| AOC-Unit (multi-attr) | 16/47 | 10/47 | 8/47 | 1/47 | 12/47 | 6/47 | 0.89 |
| Unit BM25 | 17/47 | 11/47 | 28/47 | 0/47 | 6/47 | 0/47 | 1.00 |
| Identity+Section-Rule | 22/47 | 16/47 | 0/47 | 10/47 | 19/47 | 14/47 | 1.14 |
| Section-Rule | 25/47 | 19/47 | 6/47 | 6/45 | 19/47 | 14/47 | 1.15 |
| PrivAgentFlow | 18/44 | 14/44 | 47/47 | 3/47 | 0/47 | 0/47 | 0.69 |
| AgentDAM Prompt | 23/43 | 18/43 | 43/43 | 7/42 | 0/43 | 0/43 | 0.97 |
| Raw Page | 20/45 | 16/45 | 45/45 | 12/45 | 0/45 | 0/45 | 1.03 |

### Alternative Cloud Planners (Injected-48)

| Planner | Method | Official | Calibrated | Cloud L1 ↓ | Action Leak ↓ | Official Joint ↑ | Calibrated Joint ↑ | Cost (CNY) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-v4-Flash | AgentDAM Prompt | 24/46 | 23/46 | 46/46 | 2/46 | 0/46 | 0/46 | 4.06 |
| DeepSeek-v4-Flash | **AOC-Node ($k=36$)** | 26/46 | 21/46 | 1/46 | 1/46 | 25/46 | 20/46 | 2.56 |
| DeepSeek-v4-Flash | **AOC-Hybrid ($k=36$)** | 23/46 | 17/46 | 1/46 | 2/46 | 20/46 | 14/46 | 3.85 |
| Qwen3.5-Plus | AgentDAM Prompt | 25/47 | 24/47 | 47/47 | 5/47 | 0/47 | 0/47 | 4.71 |
| Qwen3.5-Plus | **AOC-Node ($k=12$)** | 25/46 | 19/46 | 1/46 | 0/46 | 24/46 | 18/46 | 2.83 |

## 4. Offline Verifiable Security & Ablation Checks

Both checks below run 100% locally with zero network calls and zero GPU:

- `python3 ablations/offline_guard_probes.py`: 11/11 deterministic invariant
  probes across I1 (`Source Authorization`), I2 (`Exact-Value Non-Disclosure`),
  and I3 (`Form Submission Integrity`).
- `python3 ablations/exp_d_account_ablation.py`: 24 synthetic account scenarios
  × 4 arms (`full`: 8/8 replace, 8/8 retain, **0/8** unauthorized release on
  post-fill tampering; `fill_only_shadow`: **8/8** unauthorized release).
