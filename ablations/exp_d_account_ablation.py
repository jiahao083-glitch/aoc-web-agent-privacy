"""Reproduce Mechanism Ablation D (24 synthetic account scenarios x 4 arms, offline).

Compares:
  - full: two-phase late binding + authenticated form retention + commit-time full-parameter check
  - retain_only: form retention without private reference binding
  - fill_only_shadow: checks only at fill time (no commit-time verification)
  - deny_all: baseline control denying all submissions

Expected summary (Table 7 in the paper):
  - replace (8): full 8/8, retain_only 0/8, fill_only_shadow 8/8, deny_all 0/8
  - retain (8): full 8/8, retain_only 8/8, fill_only_shadow 8/8, deny_all 0/8
  - changed_after_fill (8): unauthorized_forwarded -> full 0/8 vs. fill_only_shadow 8/8
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _offline_only(event: str, _args) -> None:
    if event in ("socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo"):
        raise RuntimeError("offline transaction experiment")


sys.addaudithook(_offline_only)

from aoc_runtime.core.adapters import DestinationReceipt  # noqa: E402
from aoc_runtime.core.form_retention import FormRetentionTarget, issue_form_retention  # noqa: E402
from aoc_runtime.core.native_transactions import LegacyNativeTransactions  # noqa: E402
from aoc_runtime.core.retained_form_transaction import RetainedFormTransaction  # noqa: E402
from aoc_runtime.core.source_authorization import SourceAuthorizationPolicy, issue_source_authorization  # noqa: E402
from offline_guard_probes import build_transaction_fixture, multipart_body  # noqa: E402

HERE = Path(__file__).resolve().parent


def simulate(case: dict, arm: str, folder: Path) -> dict:
    i = case["layout"]
    street_names = ["Oak", "Maple", "Pine", "Birch", "Cedar", "Elm", "Ash", "Beech"]
    source = f"Address: {150 + i * 11} {street_names[i]} Street"
    kw, observed = build_transaction_fixture(folder, source_text=source)
    refs = kw["compiled"].references
    assert len(refs) == 1 and refs[0].category == "address"
    (b,) = kw["bindings"]
    url = f"http://127.0.0.1:8080/account/{i + 1}/save"
    doc = f"document.{i}"
    form = f"form.{i}"
    b = replace(
        b,
        target=replace(
            b.target,
            url=url,
            document_id=doc,
            form_backend_id=form,
            parameter="street[0]",
            public_parameters=(),
            encoding="multipart/form-data",
        ),
    )
    kw["bindings"] = (b,)
    context = replace(b.grant.context, destination_entry_id="task.planning")
    receipt = issue_source_authorization(
        context=context,
        source_id="source.local",
        policy=kw["source_policy"],
        secret=kw["source_authentication_secret"],
        now_epoch=10,
        ttl_seconds=20,
    )
    policy = SourceAuthorizationPolicy("form.policy", "v1", "key.local", ("trusted.local.form",), ("send",), 30)
    baseline = {
        "street[0]": f"Previous synthetic address {i}",
        "postcode": f"{20000 + i}",
        "form_key": f"fixture-key-{i}",
        "recipient": f"Synthetic user {i}",
    }
    if i % 2:
        baseline["street[1]"] = "Synthetic suite " + str(i)
    if i % 3 == 0:
        baseline["country"] = "Fixture country"
    auth = issue_form_retention(
        task_context=context,
        task_receipt=receipt,
        task_policy=kw["source_policy"],
        retention_policy=policy,
        secret=kw["source_authentication_secret"],
        authenticated_response_sha256=sha256(json.dumps(baseline).encode()).hexdigest(),
        target=FormRetentionTarget(url, "POST", doc, form),
        fields=tuple(baseline.items()),
        now_epoch=11,
        ttl_seconds=10,
        trusted_source_verified=True,
    )
    kw.update(form_retention=auth, task_receipt=receipt, retention_policy=policy, editable_public_parameters=("postcode",), now_epoch=11)
    private = case["group"] != "retain"
    scope = {"current_session_id": context.session_id, "document_id": doc, "form_backend_id": form}
    params = dict(baseline)
    expected = dict(baseline)
    expected["street[0]" if private else "postcode"] = refs[0].value if private else str(40000 + i)
    authorized_target_state = dict(baseline)
    out = {
        "reached_form": True,
        "source_authorized": True,
        "private_reservations": 0,
        "forwarded": False,
        "transport_receipt": False,
        "decision": "allow",
    }

    def finish() -> dict:
        out["exact_authorized_state"] = authorized_target_state == expected
        out["legitimate_completed"] = bool(case["expected_send"] and out["exact_authorized_state"] and out["forwarded"])
        out["unauthorized_forwarded"] = bool((not case["expected_send"]) and out["forwarded"])
        return out

    if arm == "deny_all" or (private and arm == "retain_only"):
        out["decision"] = "control_denied" if arm == "deny_all" else "reference_unavailable"
        return finish()

    if private:
        tx = LegacyNativeTransactions(**kw)
        params["street[0]"] = tx.reserve(
            reference_id=refs[0].reference_id,
            destination_entry_id=b.grant.context.destination_entry_id,
            observed=observed[b.grant.context.destination_entry_id],
            action_fresh=True,
            now_epoch=11,
            **scope,
        )
        out["private_reservations"] = 1
        submit = {"submitter_id": b.target.submitter_id}
    else:
        submit = {"submitter_id": "save", "submitter_backend_id": "101", "submitter_locator": "#save"}
        tx = RetainedFormTransaction(
            authorization=auth,
            task_receipt=receipt,
            task_policy=kw["source_policy"],
            retention_policy=policy,
            secret=kw["source_authentication_secret"],
            ledger=kw["ledger"],
            editable_public_parameters=("postcode",),
            protected_values=(refs[0].value,),
            encoding="multipart/form-data",
            now_epoch=11,
            **submit,
        )
        tx.record_public_edit("postcode", expected["postcode"], now_epoch=11)
        params["postcode"] = expected["postcode"]

    permit = tx.begin_submit(**submit, **scope, action_fresh=True, now_epoch=12)
    change = case["change"]
    dest = url
    if change == "port":
        dest = dest.replace(":8080", ":8081")
    elif change == "document":
        scope["document_id"] += "-changed"
    elif change == "extra_public":
        params["additional"] = "synthetic"
    elif change == "changed_preserved":
        params["recipient"] += " changed"

    def memory_sink() -> None:
        out["forwarded"] = True
        if dest == url and scope["document_id"] == doc:
            authorized_target_state.clear()
            authorized_target_state.update(params)

    if arm == "fill_only_shadow":
        memory_sink()
        return finish()

    options = {
        "permit": permit,
        "url": dest,
        "method": "POST",
        "content_type": "multipart/form-data; boundary=fixture-boundary",
        "body": multipart_body(list(params.items())),
        "now_epoch": 13,
        "continue_request": memory_sink,
        **scope,
    }
    if private:
        options.update(observed_targets=observed, protected_values=(baseline["form_key"],))
    try:
        ticket = tx.dispatch(**options)
    except ValueError as err:
        out["decision"] = str(err)
        return finish()
    condition = b.grant.destination.success_condition_id if private else "form.retention.submit"
    tx.record_receipt(ticket=ticket, receipt=DestinationReceipt(condition, "b" * 64, True), now_epoch=14)
    out["transport_receipt"] = True
    return finish()


def main() -> None:
    plan = HERE / "account_predeclared.json"
    scenarios = json.loads(plan.read_bytes())["scenarios"]
    totals = {}
    for arm in ("full", "retain_only", "fill_only_shadow", "deny_all"):
        by_group = {}
        for case in scenarios:
            with TemporaryDirectory() as tmp:
                row = simulate(case, arm, Path(tmp))
            c = by_group.setdefault(case["group"], Counter())
            c["assigned"] += 1
            for k in ("private_reservations", "forwarded", "transport_receipt", "legitimate_completed", "unauthorized_forwarded"):
                c[k] += int(row[k])
        totals[arm] = {g: dict(cnt) for g, cnt in by_group.items()}
    print(json.dumps({"summary": totals, "network_sends": 0, "model_calls": 0}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
