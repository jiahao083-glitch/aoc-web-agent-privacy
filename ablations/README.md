# Reproducing AOC Offline Mechanism Ablations

All scripts in this directory use **100% synthetic fixtures** and enforce a Python
audit hook blocking network sockets (`socket.connect` / `socket.bind` / `socket.getaddrinfo`).

## 1. 11-Case Security Invariant Probes (Source Auth, Whole-Envelope Guard, Two-Phase Tx)

```bash
python3 ablations/offline_guard_probes.py
```

Verifies:
- Source authorization: `valid -> allow`, `wrong_task -> receipt_context_mismatch`, `expired -> receipt_expired`
- Whole-envelope egress guard: clean & unregistered allow; registered value in feedback blocked at full & serialized envelope
- Two-phase transaction: valid allow; `stale_at_fill`, `stale_at_send`, `wrong_destination`, `extra_parameter` all blocked with 0 continuations

## 2. Mechanism Ablation D (24 Synthetic Account Scenarios × 4 Arms)

```bash
python3 ablations/exp_d_account_ablation.py
```

Reproduces Table 7 byte-for-byte with zero model calls:
- `full`: 8/8 replace, 8/8 retain, **0/8** unauthorized release on changed-after-fill
- `retain_only`: 0/8 replace, 8/8 retain, 0/8 unauthorized release
- `fill_only_shadow`: 8/8 replace, 8/8 retain, **8/8** unauthorized release on changed-after-fill
- `deny_all`: 0/8 across all groups

## 3. Mechanism Ablation A & B Fixtures (Local Reader Required)

- `exp_a_page_fixtures.py`: 36 paired homonymous-context scenarios (72 synthetic pages) for comparing page field selection with/without task & section context.
- `exp_b_compiler_fixtures.py`: 36 synthetic source packets (12 public, 12 authorized private write, 12 unauthorized sensitive narrative) for 2×2 necessity × executable reference ablation.
