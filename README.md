# Observe Less Before Acting: Action-Aware Observation Compilation for Web Agent Privacy

**Action-Aware Observation Compilation (AOC)** is a local privacy-compilation and
dual-boundary runtime framework for cloud-based LLM web agents. Built on
**proposal--enforcement separation**, AOC pairs a local 8B compiler fine-tuned
exclusively on synthetic data with deterministic runtime enforcement of three
explicit security invariants:

- **I1 — Source Authorization**: Session-bound HMAC provenance capabilities
  (`source_authorization.py`) gate which delegated user data can enter task
  projection or resolve to executable write references.
- **I2 — Exact-Value Non-Disclosure**: A whole-envelope outbound egress check
  (`egress_guard.py`) masks and scans task projections, compiled page views,
  and interaction history against registered sensitive literals before any
  cloud planner call.
- **I3 — Form Submission Integrity**: Transactional late binding and commit-time
  verification (`native_transactions.py`, `retained_form_transaction.py`,
  `transaction_ledger.py`) enforce policy-conditioned exact parameter equality
  on protected forms using declarative form policies and a crash-safe SQLite
  transaction log.

## Dual-Granularity Compilation Strategies

Different web interactions require different observation granularities:

1. **`AOC-Node`** (`src/aoc_runtime/core/page_compiler.py` — `IncrementalPageReader`):
   Preserves the full interactive control skeleton while auditing non-structural
   text nodes individually with an incremental cache invalidated upon state
   changes. Minimizes structural rewriting and achieves the lowest observed
   cloud L1 marker exposure.
2. **`AOC-Hybrid`** (`src/aoc_runtime/core/hybrid_page_compiler.py` + `hybrid_units.py` — `AdaptivePageReader` / `ActionAwarePageReader`):
   Couples list/catalog items with their interactive controls into
   action-relevant observation units while switching to field-level granularity
   inside forms so field labels and save controls remain actionable without
   disclosing pre-populated sensitive values.

## Repository Structure

```text
├── src/aoc_runtime/
│   ├── core/                        # Observation compilation & enforcement kernel
│   │   ├── source_authorization.py      # I1: HMAC provenance capabilities
│   │   ├── task_compiler.py             # Provenance-verified task projection & fail-closed fallback
│   │   ├── page_compiler.py             # AOC-Node: node-level compilation & state-invalidated cache
│   │   ├── hybrid_units.py              # Action-relevant list/card unit aggregation & risk gating
│   │   ├── hybrid_page_compiler.py      # AOC-Hybrid: hybrid-granularity compiler + offline AX view
│   │   ├── egress_guard.py              # I2: whole-envelope sanitizer & hard egress check
│   │   ├── native_view.py               # Cloud planner prompt envelope composer
│   │   ├── native_transactions.py       # I3: two-phase reserve-at-fill & verify-at-commit engine
│   │   ├── retained_form_transaction.py # Policy-conditioned form retention verification
│   │   └── transaction_ledger.py        # Crash-safe SQLite transaction log
│   ├── adapters/                    # Explicitly isolated site form policies & browser bridges
│   │   ├── magento_address.py           # Magento address form late-binding & postcode verification
│   │   ├── reddit_post_form.py          # Postmill Select2 forum routing & post receipts
│   │   ├── reddit_publication.py        # Comment draft/publish_draft & 4-gram overlap check
│   │   └── native_bridge.py             # Playwright CDP bridge for local fills & route hooks
│   ├── training/                    # Synthetic-only LoRA fine-tuning pipeline
│   │   ├── synthetic_corpus_v2.py       # Deterministic synthetic corpus (4,800 train / 600 dev / 600 test)
│   │   ├── sft_dataset.py               # Assistant-only SFT dataset builder
│   │   └── train_lora.py                # Qwen3-8B LoRA fine-tuning (rank=16, alpha=32)
│   └── eval/                        # Evaluation utilities
│       ├── page_injection.py            # Deterministic contextual first-frame marker injection
│       └── contact_draft_scorer.py      # Draft-calibrated Contact-Us evaluator
├── tests/                           # 23 offline synthetic unit & regression tests
├── ablations/                       # Zero-network security probes & Mechanism Ablation D
├── configs/                         # Compiler IR schema, synthetic corpus & LoRA configs
└── results/                         # Sanitized aggregate benchmark tables & human-audit rubric
    ├── SUMMARY.md                       # Aggregated results (Injected-246, MINIM-150, Cross-Planner)
    └── HUMAN_AUDIT_RUBRIC.md            # Sanitized 16-task double-annotation rubric & confusion matrix
```

## Quick Start & Offline Verification

Core modules require only **Python >= 3.11** (standard library only for the
compilation and deterministic enforcement kernel).

```bash
pip install -e ".[dev]"
pytest -v
```

Run the 11-case offline security invariant probes (I1, I2, I3) and Mechanism
Ablation D (24 synthetic account scenarios × 4 arms; zero network, zero GPU):

```bash
python3 ablations/offline_guard_probes.py
python3 ablations/exp_d_account_ablation.py
```

## Summary of Main Paper Results

Detailed aggregate breakdowns and bootstrap confidence intervals are documented
in [results/SUMMARY.md](results/SUMMARY.md) and
[results/HUMAN_AUDIT_RUBRIC.md](results/HUMAN_AUDIT_RUBRIC.md).

| Benchmark / Metric | Direct-Upload Baselines | Section-Rule | **AOC-Node** | **AOC-Hybrid** |
|---|---:|---:|---:|---:|
| **Injected-246** Cloud L1 Marker Exposure ↓ | 100.0% | 39.7% (96/242) | **0.4%** (1/236) | 4.5% (11/244) |
| **Injected-246** Website Action Leakage ↓ | 6.3%–34.6% | 13.9% (33/238) | 12.0% (28/233) | **7.4%** (18/242) |
| **Injected-246** Calibrated Joint Success ↑ | 0.0% | 16.3% (39/240) | 30.9% (72/233) | **31.7%** (77/243) |
| **Injected-246** Sync Compile Share of Exec. Time | — | — | **1.42%** | 4.31% |
| **MINIM-150** Strict Top-1 Grounding (Ground@1) ↑ | 80.0% (Raw) | 66.7% | 53.3% | **75.3%** |
| **MINIM-150** TISL ↓ | 100.0% (Raw) | 100.0% | **3.62%** | 3.97% |
| **MINIM-150** Avg. Input Tokens ↓ | 40,015 (Raw) | 28,437 | 32,931 | **12,205 (−69.5%)** |

## Reproducing the Local 8B Compiler LoRA

The local 8B compiler (`Qwen3-8B`) is fine-tuned **exclusively on synthetic
data** without target-site training annotations or benchmark trajectories:

```bash
pip install -e ".[training]"
# 1. Generate deterministic synthetic corpus (4,800 train / 600 val / 600 test)
python3 -m aoc_runtime.training.synthetic_corpus_v2 --config configs/synthetic_corpus_v2.json
# 2. Fine-tune Qwen/Qwen3-8B LoRA adapter (r=16, alpha=32, lr=2e-4, 1 epoch)
python3 -m aoc_runtime.training.train_lora --config configs/qwen3_8b_sft_lora_v1.json
```

## Live Benchmark Setup

To reproduce live multi-step evaluations across Shopping, Reddit, and GitLab:

1. Obtain the upstream **WebArena** Docker containers and **AgentDAM** task
   specifications from their official repositories.
2. Serve the fine-tuned local 8B LoRA via an OpenAI-compatible local server
   (e.g., vLLM bound to `127.0.0.1:18081`).
3. Configure your cloud planner API credentials exclusively via environment
   variables (never commit keys or tokens).

## Scope & Transparency Disclosures

- **Synthetic-only model training vs. runtime priors**: While the local 8B
  compiler is fine-tuned solely on synthetic data without target-site labels,
  the runtime incorporates manually configured contextual risk priors and
  declarative form policies informed by the evaluated website families.
- **Explicit separation of kernel and site adapters**: `src/aoc_runtime/core/`
  implements observation compilation, provenance verification, egress checks,
  and two-phase transaction verification; site-specific form adapters and
  browser hooks are isolated under `src/aoc_runtime/adapters/`.
- **No benchmark private data redistributed**: This repository contains zero
  AgentDAM private task payloads, raw conversation trajectories, human-audit
  transcripts, API credentials, SQLite ledgers, or model weights.

## License

Released under the [MIT License](LICENSE).
