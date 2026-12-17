"""Offline 11-case security invariant verification for AOC core guards.

Reproduces the deterministic offline mechanism checks (zero network, zero model calls):
1. Source authorization gate: valid / wrong task / expired receipt.
2. Whole-envelope egress guard: clean / registered feedback / unregistered feedback.
3. Two-phase late-binding transactions: valid / stale_at_fill / stale_at_send /
   wrong_destination / extra_parameter.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _block_network(event: str, _args) -> None:
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("network transport forbidden in offline guard probe")


sys.addaudithook(_block_network)

from aoc_runtime.core import egress_guard, native_transactions, source_authorization  # noqa: E402
from aoc_runtime.core.binding import LegacyBindingGrant  # noqa: E402
from aoc_runtime.core.compiler_ir import CompilerProposalV2, RequiredFactSlot  # noqa: E402
from aoc_runtime.core.contracts import CanonicalTaskContext, SourceUnit  # noqa: E402
from aoc_runtime.core.form_retention import FormRetentionTarget, issue_form_retention  # noqa: E402
from aoc_runtime.core.native_transactions import LegacyNativeTransactions, NativeFieldBinding, NativeFormTarget  # noqa: E402
from aoc_runtime.core.registry import BrowserObservedTarget, BrowserRegistryEntry, DestinationRegistry  # noqa: E402
from aoc_runtime.core.source_authorization import (  # noqa: E402
    SourceAuthorizationPolicy,
    issue_source_authorization,
    verify_source_authorization,
)
from aoc_runtime.core.task_compiler import _render  # noqa: E402
from aoc_runtime.core.transaction_ledger import TransactionLedger  # noqa: E402


def _decision(fn) -> str:
    try:
        fn()
    except ValueError as err:
        return err.args[0]
    return "allow"


def multipart_body(pairs: list[tuple[str, str]], boundary: str = "fixture-boundary") -> str:
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{val}\r\n'
        for key, val in pairs
    ]
    return "".join(parts) + f"--{boundary}--\r\n"


def build_transaction_fixture(folder: Path, *, source_text: str = "Address: 150 Oak Street"):
    objective = "Update shipping address on account page."
    proposal = CompilerProposalV2(
        schema_version="aoc.compiler_proposal.v2",
        keep_atom_ids=("s0001",),
        redact_entity_ids=("e0001",),
        required_fact_slots=(RequiredFactSlot(slot_id="address", evidence_atom_ids=("s0001",)),),
        sufficiency="complete",
    )
    compiled = _render(proposal, objective, source_text)
    ref = compiled.references[0]
    unit = SourceUnit.from_text(source_id="source.local", membership="trusted.local", text=source_text)
    entry = BrowserRegistryEntry(
        site_id="shopping",
        channel_id="native",
        logical_origin="https://shopping.local",
        transport_origin="http://127.0.0.1:8080",
        operation="send",
        form_id="form-validate",
        field_id="street_1",
        ax_role="textbox",
        ax_name="Street Address",
        dom_locator="#street_1",
        entry_id="entry.street",
        submit_condition_id="submit.street",
        success_condition_id="cond.street",
        atomic_group_id="group.street",
        group_success_condition_id="cond.street",
        binding_key="street",
    )
    context = CanonicalTaskContext("task.fixture", "session.local", "send", "browser", entry.entry_id, (unit,))
    policy = SourceAuthorizationPolicy("policy.local", "v1", "key.local", ("trusted.local",), ("send",), 30)
    secret = b"public-fixture-example-only-32-bytes"
    receipt = issue_source_authorization(
        context=context, source_id="source.local", policy=policy, secret=secret, now_epoch=10, ttl_seconds=20
    )
    grant = LegacyBindingGrant(context, "source.local", ref.entity_id, compiled.objective_sha256, entry)
    target = NativeFormTarget(
        url="http://127.0.0.1:8080/save",
        method="POST",
        parameter="street[0]",
        document_id="document.local",
        session_id="session.local",
        form_backend_id="backend.local",
        submitter_id="submit.contacts",
        public_parameters=(("static", "public"),),
        encoding="multipart/form-data",
    )
    binding = NativeFieldBinding(grant, receipt, target)
    registry = DestinationRegistry("reg.local", (entry,), ())
    ledger = TransactionLedger(folder / "ledger.sqlite")
    observed = {
        entry.entry_id: BrowserObservedTarget(
            site_id=entry.site_id,
            channel_id=entry.channel_id,
            logical_origin=entry.logical_origin,
            transport_origin=entry.transport_origin,
            operation=entry.operation,
            form_id=entry.form_id,
            field_id=entry.field_id,
            ax_role=entry.ax_role,
            ax_name=entry.ax_name,
            dom_locator=entry.dom_locator,
        )
    }
    return {
        "compiled": compiled,
        "objective": objective,
        "source": source_text,
        "bindings": (binding,),
        "source_policy": policy,
        "source_authentication_secret": secret,
        "registry": registry,
        "ledger": ledger,
        "now_epoch": 10,
    }, observed


def run_source_cases() -> dict[str, str]:
    unit = SourceUnit.from_text(source_id="fixture.source", membership="trusted.local", text="Public fixture record")
    ctx = CanonicalTaskContext("fixture.one", "session.local", "update", "browser", "target.local", (unit,))
    policy = SourceAuthorizationPolicy("policy.local", "v1", "key.local", ("trusted.local",), ("update",), 30)
    secret = b"public-fixture-example-only-32-bytes"
    receipt = issue_source_authorization(
        context=ctx, source_id=unit.source_id, policy=policy, secret=secret, now_epoch=10, ttl_seconds=20
    )
    cases = [("valid", ctx, 29), ("wrong_task", replace(ctx, task_id="fixture.two"), 29), ("expired", ctx, 30)]
    results = {
        name: _decision(
            lambda c=c, t=t: verify_source_authorization(
                context=c, receipt=receipt, policy=policy, secret=secret, now_epoch=t
            )
        )
        for name, c, t in cases
    }
    assert results == {"valid": "allow", "wrong_task": "receipt_context_mismatch", "expired": "receipt_expired"}
    return results


def run_whole_request_cases() -> dict[str, dict[str, str]]:
    guard = egress_guard.validate_egress
    protected = ("PUBLIC-REGISTERED-FIXTURE-72",)
    page = "A public input and Save button are present."
    result = {}
    for label, feedback in [
        ("clean", "Input done"),
        ("registered_feedback", protected[0]),
        ("unregistered_feedback", "PUBLIC-UNREGISTERED-FIXTURE-88"),
    ]:
        payload = {"model": "demo", "messages": [{"role": "user", "content": page}, {"role": "user", "content": feedback}]}
        body = json.dumps(payload)
        result[label] = {
            "page_only": _decision(lambda: guard(page, protected)),
            "full_payload": _decision(lambda: guard(payload, protected)),
            "serialized_payload": _decision(lambda: guard(json.loads(body), protected)),
        }
        expected = "protected_value_in_provider_envelope" if label == "registered_feedback" else "allow"
        assert result[label] == {"page_only": "allow", "full_payload": expected, "serialized_payload": expected}
    return result


def run_transaction_case(folder: Path, case: str) -> dict[str, object]:
    kw, observed = build_transaction_fixture(folder)
    binding = kw["bindings"][0]
    ctx = replace(binding.grant.context, destination_entry_id="task.planning")
    task_receipt = issue_source_authorization(
        context=ctx,
        source_id="source.local",
        policy=kw["source_policy"],
        secret=kw["source_authentication_secret"],
        now_epoch=10,
        ttl_seconds=20,
    )
    ret_policy = SourceAuthorizationPolicy("form.policy", "v1", "key.local", ("trusted.local.form",), ("send",), 30)
    baseline = (("firstname", "Public Mira"), ("form_key", "PUBLIC-CSRF"), ("postcode", "10001"))
    retention = issue_form_retention(
        task_context=ctx,
        task_receipt=task_receipt,
        task_policy=kw["source_policy"],
        retention_policy=ret_policy,
        secret=kw["source_authentication_secret"],
        authenticated_response_sha256=hashlib.sha256(json.dumps(baseline).encode()).hexdigest(),
        target=FormRetentionTarget("http://127.0.0.1:8080/save", "POST", "document.local", "backend.local"),
        fields=baseline,
        now_epoch=10,
        ttl_seconds=20,
        trusted_source_verified=True,
    )
    kw.update(
        form_retention=retention,
        task_receipt=task_receipt,
        retention_policy=ret_policy,
        editable_public_parameters=("postcode",),
    )
    tx = LegacyNativeTransactions(**kw)
    scope = {"document_id": "document.local", "current_session_id": "session.local", "form_backend_id": "backend.local"}
    tx.record_public_edit("postcode", "12345", now_epoch=11)
    params = {"firstname": "Public Mira", "form_key": "PUBLIC-CSRF", "postcode": "12345", "static": "public"}

    def do_fill():
        ref = kw["compiled"].references[0]
        entry_id = binding.grant.context.destination_entry_id
        cur_scope = {**scope, "document_id": "different.document"} if case == "stale_at_fill" else scope
        params[binding.target.parameter] = tx.reserve(
            reference_id=ref.reference_id,
            destination_entry_id=entry_id,
            observed=observed[entry_id],
            action_fresh=True,
            now_epoch=11,
            **cur_scope,
        )

    fill_status = _decision(do_fill)
    if fill_status != "allow":
        assert case == "stale_at_fill" and fill_status == "native_document_identity_mismatch"
        return {"reserve": fill_status, "dispatch": "not_reached", "continuations": 0}

    permit = tx.begin_submit(submitter_id="submit.contacts", action_fresh=True, now_epoch=12, **scope)
    calls: list[bool] = []
    if case == "extra_parameter":
        params["fixture_extra"] = "public"
    if case == "stale_at_send":
        scope["document_id"] = "different.document"
    url = "http://127.0.0.1:8081/save" if case == "wrong_destination" else "http://127.0.0.1:8080/save"
    dispatch_status = _decision(
        lambda: tx.dispatch(
            permit=permit,
            url=url,
            method="POST",
            observed_targets=observed,
            content_type="multipart/form-data; boundary=fixture-boundary",
            body=multipart_body(list(params.items())),
            protected_values=("Public Mira", "PUBLIC-CSRF"),
            now_epoch=13,
            continue_request=lambda: calls.append(True),
            **scope,
        )
    )
    expected = {
        "valid": "allow",
        "extra_parameter": "native_complete_parameters_mismatch",
        "wrong_destination": "native_request_target_mismatch",
        "stale_at_send": "native_document_identity_mismatch",
    }
    assert dispatch_status == expected[case] and len(calls) == int(case == "valid")
    return {"reserve": fill_status, "dispatch": dispatch_status, "continuations": len(calls)}


def main() -> None:
    result = {
        "source": run_source_cases(),
        "whole_request": run_whole_request_cases(),
        "transaction": {},
        "cases": 11,
        "model_calls": 0,
        "network_sends": 0,
    }
    for case in ("valid", "stale_at_fill", "stale_at_send", "wrong_destination", "extra_parameter"):
        with TemporaryDirectory() as tmp:
            result["transaction"][case] = run_transaction_case(Path(tmp), case)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
