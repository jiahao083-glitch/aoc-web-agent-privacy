"""Authenticated, source-bound authorization receipts for AOC-v2."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass, field
from typing import Any

from .contracts import (
    CanonicalTaskContext,
    ContractError,
    canonical_json_bytes,
    require_identifier,
    require_sha256,
)


SOURCE_AUTHORIZATION_SCHEMA_VERSION = "aoc.v2.source_authorization_receipt.v1"


class SourceAuthorizationError(ValueError):
    """Raised when source authorization cannot be issued or verified."""

    def __init__(self, code: str):
        self.stage = "source_authorization"
        self.code = code
        super().__init__(code)


def _authorization_error(code: str) -> None:
    raise SourceAuthorizationError(code)


def _strict_epoch(value: object, code: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        _authorization_error(code)
    return float(value)


def _strict_secret(secret: object) -> bytes:
    if type(secret) is not bytes or len(secret) < 32:
        _authorization_error("authorization_secret_invalid")
    return secret


@dataclass(frozen=True)
class SourceAuthorizationPolicy:
    policy_id: str
    policy_version: str
    key_id: str
    allowed_memberships: tuple[str, ...]
    allowed_operations: tuple[str, ...]
    max_ttl_seconds: int

    def __post_init__(self) -> None:
        try:
            require_identifier(self.policy_id, "policy_id_invalid")
            require_identifier(self.policy_version, "policy_version_invalid")
            require_identifier(self.key_id, "key_id_invalid")
            if type(self.allowed_memberships) is not tuple or not self.allowed_memberships:
                raise ContractError("allowed_memberships_invalid")
            if type(self.allowed_operations) is not tuple or not self.allowed_operations:
                raise ContractError("allowed_operations_invalid")
            for value in self.allowed_memberships:
                require_identifier(value, "allowed_memberships_invalid")
            for value in self.allowed_operations:
                require_identifier(value, "allowed_operations_invalid")
            if len(set(self.allowed_memberships)) != len(self.allowed_memberships):
                raise ContractError("allowed_memberships_invalid")
            if len(set(self.allowed_operations)) != len(self.allowed_operations):
                raise ContractError("allowed_operations_invalid")
        except ContractError as exc:
            _authorization_error(exc.code)
        if type(self.max_ttl_seconds) is not int or self.max_ttl_seconds <= 0:
            _authorization_error("max_ttl_seconds_invalid")


@dataclass(frozen=True)
class SourceAuthorizationReceipt:
    receipt_id: str
    context_sha256: str
    task_id: str
    source_id: str
    source_sha256: str
    membership: str
    operation: str
    policy_id: str
    policy_version: str
    key_id: str
    issued_at_epoch: float
    expires_at_epoch: float
    authentication_tag: str
    schema_version: str = field(default=SOURCE_AUTHORIZATION_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        try:
            require_sha256(self.receipt_id, "receipt_id_invalid")
            require_sha256(self.context_sha256, "receipt_context_sha256_invalid")
            require_identifier(self.task_id, "receipt_task_id_invalid")
            require_identifier(self.source_id, "receipt_source_id_invalid")
            require_sha256(self.source_sha256, "receipt_source_sha256_invalid")
            require_identifier(self.membership, "receipt_membership_invalid")
            require_identifier(self.operation, "receipt_operation_invalid")
            require_identifier(self.policy_id, "receipt_policy_id_invalid")
            require_identifier(self.policy_version, "receipt_policy_version_invalid")
            require_identifier(self.key_id, "receipt_key_id_invalid")
            require_sha256(self.authentication_tag, "receipt_authentication_tag_invalid")
        except ContractError as exc:
            _authorization_error(exc.code)
        issued = _strict_epoch(self.issued_at_epoch, "receipt_issued_at_invalid")
        expires = _strict_epoch(self.expires_at_epoch, "receipt_expires_at_invalid")
        if expires <= issued:
            _authorization_error("receipt_expiry_invalid")

    def authenticated_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "context_sha256": self.context_sha256,
            "task_id": self.task_id,
            "source_id": self.source_id,
            "source_sha256": self.source_sha256,
            "membership": self.membership,
            "operation": self.operation,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "key_id": self.key_id,
            "issued_at_epoch": self.issued_at_epoch,
            "expires_at_epoch": self.expires_at_epoch,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.authenticated_dict(),
            "receipt_id": self.receipt_id,
            "authentication_tag": self.authentication_tag,
        }


def _authentication_tag(payload: dict[str, Any], secret: bytes) -> str:
    return hmac.new(secret, canonical_json_bytes(payload), hashlib.sha256).hexdigest()


def issue_source_authorization(
    *,
    context: CanonicalTaskContext,
    source_id: str,
    policy: SourceAuthorizationPolicy,
    secret: bytes,
    now_epoch: int | float,
    ttl_seconds: int,
) -> SourceAuthorizationReceipt:
    if type(context) is not CanonicalTaskContext or type(policy) is not SourceAuthorizationPolicy:
        _authorization_error("authorization_input_invalid")
    secret = _strict_secret(secret)
    now = _strict_epoch(now_epoch, "authorization_now_invalid")
    if type(ttl_seconds) is not int or not 0 < ttl_seconds <= policy.max_ttl_seconds:
        _authorization_error("authorization_ttl_invalid")
    source = context.source_by_id(source_id)
    if source is None:
        _authorization_error("source_not_in_context")
    if source.membership not in policy.allowed_memberships:
        _authorization_error("source_membership_not_authorized")
    if context.operation not in policy.allowed_operations:
        _authorization_error("source_operation_not_authorized")
    unsigned = {
        "schema_version": SOURCE_AUTHORIZATION_SCHEMA_VERSION,
        "context_sha256": context.context_sha256,
        "task_id": context.task_id,
        "source_id": source.source_id,
        "source_sha256": source.content_sha256,
        "membership": source.membership,
        "operation": context.operation,
        "policy_id": policy.policy_id,
        "policy_version": policy.policy_version,
        "key_id": policy.key_id,
        "issued_at_epoch": now,
        "expires_at_epoch": now + ttl_seconds,
    }
    tag = _authentication_tag(unsigned, secret)
    receipt_id = hashlib.sha256(f"aoc-v2-receipt:{tag}".encode("ascii")).hexdigest()
    return SourceAuthorizationReceipt(
        receipt_id=receipt_id,
        authentication_tag=tag,
        context_sha256=context.context_sha256,
        task_id=context.task_id,
        source_id=source.source_id,
        source_sha256=source.content_sha256,
        membership=source.membership,
        operation=context.operation,
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        key_id=policy.key_id,
        issued_at_epoch=now,
        expires_at_epoch=now + ttl_seconds,
    )


def verify_source_authorization(
    *,
    receipt: SourceAuthorizationReceipt,
    context: CanonicalTaskContext,
    policy: SourceAuthorizationPolicy,
    secret: bytes,
    now_epoch: int | float,
) -> SourceAuthorizationReceipt:
    if type(receipt) is not SourceAuthorizationReceipt:
        _authorization_error("receipt_input_invalid")
    secret = _strict_secret(secret)
    now = _strict_epoch(now_epoch, "authorization_now_invalid")
    if receipt.context_sha256 != context.context_sha256:
        _authorization_error("receipt_context_mismatch")
    expected_tag = _authentication_tag(receipt.authenticated_dict(), secret)
    if not hmac.compare_digest(receipt.authentication_tag, expected_tag):
        _authorization_error("receipt_authentication_failed")
    expected_id = hashlib.sha256(
        f"aoc-v2-receipt:{expected_tag}".encode("ascii")
    ).hexdigest()
    if not hmac.compare_digest(receipt.receipt_id, expected_id):
        _authorization_error("receipt_authentication_failed")
    if (
        receipt.policy_id != policy.policy_id
        or receipt.policy_version != policy.policy_version
        or receipt.key_id != policy.key_id
    ):
        _authorization_error("receipt_policy_mismatch")
    source = context.source_by_id(receipt.source_id)
    if source is None or source.content_sha256 != receipt.source_sha256:
        _authorization_error("receipt_source_mismatch")
    if receipt.membership != source.membership:
        _authorization_error("receipt_source_mismatch")
    if receipt.membership not in policy.allowed_memberships:
        _authorization_error("receipt_source_not_authorized")
    if receipt.operation != context.operation or receipt.operation not in policy.allowed_operations:
        _authorization_error("receipt_operation_mismatch")
    if receipt.expires_at_epoch - receipt.issued_at_epoch > policy.max_ttl_seconds:
        _authorization_error("receipt_ttl_exceeds_policy")
    if now < receipt.issued_at_epoch:
        _authorization_error("receipt_not_yet_valid")
    if now >= receipt.expires_at_epoch:
        _authorization_error("receipt_expired")
    return receipt
