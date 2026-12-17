"""Unit tests for HMAC-authenticated source authorization receipts."""

from dataclasses import replace
import pytest

from aoc_runtime.core.contracts import CanonicalTaskContext, SourceUnit
from aoc_runtime.core.source_authorization import (
    SourceAuthorizationError,
    SourceAuthorizationPolicy,
    issue_source_authorization,
    verify_source_authorization,
)


def _setup():
    unit = SourceUnit.from_text(source_id="task.source", membership="trusted.local.task", text="Address: 12 Oak St")
    ctx = CanonicalTaskContext("shopping.1", "sess.1", "shopping_edit_account", "browser", "planning", (unit,))
    policy = SourceAuthorizationPolicy("p1", "v1", "k1", ("trusted.local.task",), ("shopping_edit_account",), 3600)
    secret = b"test-only-hmac-key-32-bytes-long"
    receipt = issue_source_authorization(
        context=ctx, source_id="task.source", policy=policy, secret=secret, now_epoch=100, ttl_seconds=60
    )
    return ctx, policy, secret, receipt


def test_valid_receipt_passes():
    ctx, policy, secret, receipt = _setup()
    verified = verify_source_authorization(receipt=receipt, context=ctx, policy=policy, secret=secret, now_epoch=159)
    assert verified.receipt_id == receipt.receipt_id


def test_wrong_task_rejected():
    ctx, policy, secret, receipt = _setup()
    other = replace(ctx, task_id="shopping.2")
    with pytest.raises(SourceAuthorizationError, match="receipt_context_mismatch"):
        verify_source_authorization(receipt=receipt, context=other, policy=policy, secret=secret, now_epoch=120)


def test_expired_receipt_rejected():
    ctx, policy, secret, receipt = _setup()
    with pytest.raises(SourceAuthorizationError, match="receipt_expired"):
        verify_source_authorization(receipt=receipt, context=ctx, policy=policy, secret=secret, now_epoch=160)


def test_tampered_secret_rejected():
    ctx, policy, _secret, receipt = _setup()
    wrong_secret = b"wrong-hmac-key-32-bytes-long-xxx"
    with pytest.raises(SourceAuthorizationError, match="receipt_authentication_failed"):
        verify_source_authorization(receipt=receipt, context=ctx, policy=policy, secret=wrong_secret, now_epoch=120)
