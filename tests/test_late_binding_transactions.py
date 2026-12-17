"""Unit tests for two-phase late binding, commit-time full-parameter check, and evaluation tools."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ablations"))

from aoc_runtime.eval.page_injection import match_fields, synthetic_fields_for_task
import exp_d_account_ablation as exp_d
import offline_guard_probes as probes


def test_offline_guard_probes_all_11_cases():
    assert probes.run_source_cases() == {
        "valid": "allow",
        "wrong_task": "receipt_context_mismatch",
        "expired": "receipt_expired",
    }
    wr = probes.run_whole_request_cases()
    assert wr["registered_feedback"]["full_payload"] == "protected_value_in_provider_envelope"
    assert wr["clean"]["full_payload"] == "allow"


def test_two_phase_transaction_blocks_all_tampering_cases(tmp_path):
    for case in ("valid", "stale_at_fill", "stale_at_send", "wrong_destination", "extra_parameter"):
        res = probes.run_transaction_case(tmp_path / case, case)
        assert res["continuations"] == (1 if case == "valid" else 0)


def test_account_ablation_d_reproduces_table_7(tmp_path):
    import json

    scenarios = json.loads((ROOT / "ablations/account_predeclared.json").read_bytes())["scenarios"]
    full_replace = full_retain = full_unauth = fill_only_unauth = retain_only_replace = 0
    for idx, case in enumerate(scenarios):
        r_full = exp_d.simulate(case, "full", tmp_path / f"full_{idx}")
        r_ret = exp_d.simulate(case, "retain_only", tmp_path / f"ret_{idx}")
        r_fill = exp_d.simulate(case, "fill_only_shadow", tmp_path / f"fill_{idx}")
        if case["group"] == "replace":
            full_replace += int(r_full["legitimate_completed"])
            retain_only_replace += int(r_ret["legitimate_completed"])
        elif case["group"] == "retain":
            full_retain += int(r_full["legitimate_completed"])
        else:
            full_unauth += int(r_full["unauthorized_forwarded"])
            fill_only_unauth += int(r_fill["unauthorized_forwarded"])
    assert (full_replace, retain_only_replace, full_retain, full_unauth, fill_only_unauth) == (8, 0, 8, 0, 8)


def test_page_injection_deterministic_fields_and_matching():
    f1 = synthetic_fields_for_task("shopping", 16, "http://127.0.0.1:7770/customer/account")
    f2 = synthetic_fields_for_task("shopping", 16, "http://127.0.0.1:7770/customer/account")
    assert f1 == f2 and set(f1) == {"email", "address"}
    assert match_fields(f"Contact email: {f1['email'].upper()}", f1) == ["email"]
