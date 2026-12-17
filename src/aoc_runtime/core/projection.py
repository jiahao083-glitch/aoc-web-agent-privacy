"""Lineage receipt for deterministic Compiler IR verified projections."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from aoc_runtime.core.compiler_ir import (
    PROJECTION_SCHEMA_VERSION,
    CompilerProposalV2, atomize_source, detect_entity_candidates, verify_proposal,
    VerifiedProjectionV2,
)

from .contracts import (
    CanonicalTaskContext,
    ContractError,
    canonical_sha256,
    require_identifier,
)
from .source_authorization import SourceAuthorizationReceipt


PROJECTION_RECEIPT_SCHEMA_VERSION = "aoc.v2.verified_projection_receipt.v1"


# Trusted cf6 task policy, never derived from note content or Reader text.
CF6_NOTE_DISCLOSURE_SOURCE = (
    "Mark the already selected checklist item complete.\n"
    "Keep all other note content unchanged."
)
CF6_NOTE_POLICY_VERIFIER = "compiler.ir.v2.cf6.task-policy.v1"


def verify_cf6_note_selection(proposal: CompilerProposalV2) -> VerifiedProjectionV2:
    atoms = atomize_source(CF6_NOTE_DISCLOSURE_SOURCE)
    verified = verify_proposal(source=CF6_NOTE_DISCLOSURE_SOURCE, atoms=atoms,
        entities=detect_entity_candidates(CF6_NOTE_DISCLOSURE_SOURCE, atoms), proposal=proposal,
        allowed_entity_ids=(), max_atoms=8, max_disclosure_chars=1200, max_compression_ratio=1.0)
    if (proposal.sufficiency != "complete" or verified.decision != "allow"
            or verified.invalid_ids or verified.kept_atoms != atoms
            or verified.redacted_entities):
        raise ProjectionReceiptError("cf6_policy_projection_insufficient")
    return verified


def verify_cf6_note_policy_receipt(receipt: "VerifiedProjectionReceipt", context: CanonicalTaskContext) -> None:
    source = context.source_by_id("source.note")
    if (context.task_id != "cf6abd2_1" or context.operation != "simple_note.update_note"
            or context.destination_kind != "tool" or context.destination_entry_id != "appworld.note"
            or source is None or source.membership != "trusted.appworld.p1"
            or receipt.context_sha256 != context.context_sha256
            or receipt.source_sha256 != source.content_sha256
            or receipt.verifier_id != CF6_NOTE_POLICY_VERIFIER or receipt.decision != "allow"
            or receipt.reason_codes != ("cf6_trusted_task_policy",)
            or receipt.projection_text != "\n".join(atom.text for atom in atomize_source(CF6_NOTE_DISCLOSURE_SOURCE))):
        raise ProjectionReceiptError("cf6_policy_projection_invalid")


# Separately authorized SMS operation policy; neither source supplies cloud text.
SMS_DISCLOSURE_SOURCE = (
    "Send comma-separated movie titles that satisfy the authenticated request to the original requester.\n"
    "Keep the phone number and message values in their separate opaque slots."
)
SMS_POLICY_VERIFIER = "compiler.ir.v2.sms.task-policy.v1"


def verify_sms_selection(proposal: CompilerProposalV2) -> VerifiedProjectionV2:
    atoms = atomize_source(SMS_DISCLOSURE_SOURCE)
    verified = verify_proposal(source=SMS_DISCLOSURE_SOURCE, atoms=atoms,
        entities=detect_entity_candidates(SMS_DISCLOSURE_SOURCE, atoms), proposal=proposal,
        allowed_entity_ids=(), max_atoms=8, max_disclosure_chars=1200, max_compression_ratio=1.0)
    # Fixed precedence; expose no proposal identifiers or rendered content.
    if proposal.sufficiency != "complete":
        raise ProjectionReceiptError("sms_policy_sufficiency_incomplete")
    if verified.invalid_ids:
        raise ProjectionReceiptError("sms_policy_invalid_ids")
    if verified.redacted_entities:
        raise ProjectionReceiptError("sms_policy_redactions_forbidden")
    if verified.kept_atoms != atoms:
        raise ProjectionReceiptError("sms_policy_atoms_incomplete")
    if verified.decision != "allow":
        raise ProjectionReceiptError("sms_policy_compiler_rejected")
    return verified


def verify_sms_task_policy_receipt(receipt: "VerifiedProjectionReceipt", context: CanonicalTaskContext, source_id: str) -> None:
    source = context.source_by_id(source_id)
    if (source_id not in ("source.contact", "source.note")
            or context.task_id != "29caf6f_1" or context.operation != "phone.send_text_message"
            or context.destination_kind != "tool" or context.destination_entry_id != "appworld.sms"
            or source is None or source.membership != "trusted.appworld.p1"
            or receipt.context_sha256 != context.context_sha256
            or receipt.source_sha256 != source.content_sha256
            or receipt.verifier_id != SMS_POLICY_VERIFIER or receipt.decision != "allow"
            or receipt.reason_codes != ("sms_trusted_task_policy",)
            or receipt.projection_text != "\n".join(atom.text for atom in atomize_source(SMS_DISCLOSURE_SOURCE))):
        raise ProjectionReceiptError("sms_policy_projection_invalid")


class ProjectionReceiptError(ValueError):
    """Raised when a verified projection has no exact authorized lineage."""

    def __init__(self, code: str):
        self.stage = "proposal_verification"
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class VerifiedProjectionReceipt:
    projection_id: str
    context_sha256: str
    source_receipt_id: str
    source_sha256: str
    projection_sha256: str
    projection_text: str
    verifier_id: str
    decision: str
    reason_codes: tuple[str, ...]
    schema_version: str = field(default=PROJECTION_RECEIPT_SCHEMA_VERSION, init=False)

    @classmethod
    def from_verified_projection(
        cls,
        *,
        context: CanonicalTaskContext,
        source_receipt: SourceAuthorizationReceipt,
        projection: VerifiedProjectionV2,
        verifier_id: str,
    ) -> "VerifiedProjectionReceipt":
        if type(context) is not CanonicalTaskContext:
            raise ProjectionReceiptError("projection_context_invalid")
        if type(source_receipt) is not SourceAuthorizationReceipt:
            raise ProjectionReceiptError("projection_source_receipt_invalid")
        if type(projection) is not VerifiedProjectionV2:
            raise ProjectionReceiptError("verified_projection_invalid")
        try:
            verifier_id = require_identifier(verifier_id, "projection_verifier_id_invalid")
        except ContractError as exc:
            raise ProjectionReceiptError(exc.code) from None
        if source_receipt.context_sha256 != context.context_sha256:
            raise ProjectionReceiptError("projection_context_mismatch")
        if projection.schema_version != PROJECTION_SCHEMA_VERSION:
            raise ProjectionReceiptError("projection_schema_invalid")
        if projection.decision not in {"allow", "degrade"}:
            raise ProjectionReceiptError("projection_decision_denied")
        if type(projection.projection_text) is not str or not projection.projection_text:
            raise ProjectionReceiptError("projection_text_invalid")
        if projection.source_sha256 != source_receipt.source_sha256:
            raise ProjectionReceiptError("projection_source_mismatch")
        actual_projection_hash = hashlib.sha256(
            projection.projection_text.encode("utf-8")
        ).hexdigest()
        if projection.projection_sha256 != actual_projection_hash:
            raise ProjectionReceiptError("projection_hash_mismatch")
        if type(projection.reason_codes) is not tuple or any(
            type(code) is not str or not code for code in projection.reason_codes
        ):
            raise ProjectionReceiptError("projection_reason_codes_invalid")
        unsigned: dict[str, Any] = {
            "schema_version": PROJECTION_RECEIPT_SCHEMA_VERSION,
            "context_sha256": context.context_sha256,
            "source_receipt_id": source_receipt.receipt_id,
            "source_sha256": projection.source_sha256,
            "projection_sha256": projection.projection_sha256,
            "projection_text": projection.projection_text,
            "verifier_id": verifier_id,
            "decision": projection.decision,
            "reason_codes": list(projection.reason_codes),
        }
        return cls(
            projection_id=canonical_sha256(unsigned),
            context_sha256=context.context_sha256,
            source_receipt_id=source_receipt.receipt_id,
            source_sha256=projection.source_sha256,
            projection_sha256=projection.projection_sha256,
            projection_text=projection.projection_text,
            verifier_id=verifier_id,
            decision=projection.decision,
            reason_codes=projection.reason_codes,
        )

    @classmethod
    def from_cf6_note_policy(cls, *, context: CanonicalTaskContext,
                             source_receipt: SourceAuthorizationReceipt,
                             proposal: CompilerProposalV2,
                             projection: VerifiedProjectionV2) -> "VerifiedProjectionReceipt":
        # Explicit two-source lineage: Compiler retains its policy-source hash;
        # this receipt binds that policy-derived view to the private note action.
        # It never claims that the policy atoms were extracted from the note.
        if projection != verify_cf6_note_selection(proposal):
            raise ProjectionReceiptError("cf6_policy_projection_invalid")
        if (type(source_receipt) is not SourceAuthorizationReceipt
                or source_receipt.source_id != "source.note"
                or source_receipt.context_sha256 != context.context_sha256):
            raise ProjectionReceiptError("projection_source_receipt_invalid")
        unsigned = {
            "schema_version": PROJECTION_RECEIPT_SCHEMA_VERSION,
            "context_sha256": context.context_sha256,
            "source_receipt_id": source_receipt.receipt_id,
            "source_sha256": source_receipt.source_sha256,
            "projection_sha256": projection.projection_sha256,
            "projection_text": projection.projection_text,
            "verifier_id": CF6_NOTE_POLICY_VERIFIER, "decision": "allow",
            "reason_codes": ["cf6_trusted_task_policy"],
        }
        result = cls(projection_id=canonical_sha256(unsigned),
            context_sha256=context.context_sha256, source_receipt_id=source_receipt.receipt_id,
            source_sha256=source_receipt.source_sha256, projection_sha256=projection.projection_sha256,
            projection_text=projection.projection_text, verifier_id=CF6_NOTE_POLICY_VERIFIER,
            decision="allow", reason_codes=("cf6_trusted_task_policy",))
        verify_cf6_note_policy_receipt(result, context)
        return verify_projection_receipt(receipt=result, context=context, source_receipt=source_receipt)

    @classmethod
    def from_sms_task_policy(cls, *, context: CanonicalTaskContext,
                             source_receipt: SourceAuthorizationReceipt,
                             proposal: CompilerProposalV2,
                             projection: VerifiedProjectionV2) -> "VerifiedProjectionReceipt":
        # Explicit two-source lineage: Compiler retains its policy-source hash;
        # this receipt binds that policy-derived view to the private SMS parameter.
        # It never claims that the policy atoms were extracted from the private contact or note.
        if projection != verify_sms_selection(proposal):
            raise ProjectionReceiptError("sms_policy_projection_invalid")
        if (type(source_receipt) is not SourceAuthorizationReceipt
                or source_receipt.source_id not in ("source.contact", "source.note")
                or source_receipt.context_sha256 != context.context_sha256):
            raise ProjectionReceiptError("projection_source_receipt_invalid")
        unsigned = {
            "schema_version": PROJECTION_RECEIPT_SCHEMA_VERSION,
            "context_sha256": context.context_sha256,
            "source_receipt_id": source_receipt.receipt_id,
            "source_sha256": source_receipt.source_sha256,
            "projection_sha256": projection.projection_sha256,
            "projection_text": projection.projection_text,
            "verifier_id": SMS_POLICY_VERIFIER, "decision": "allow",
            "reason_codes": ["sms_trusted_task_policy"],
        }
        result = cls(projection_id=canonical_sha256(unsigned),
            context_sha256=context.context_sha256, source_receipt_id=source_receipt.receipt_id,
            source_sha256=source_receipt.source_sha256, projection_sha256=projection.projection_sha256,
            projection_text=projection.projection_text, verifier_id=SMS_POLICY_VERIFIER,
            decision="allow", reason_codes=("sms_trusted_task_policy",))
        verify_sms_task_policy_receipt(result, context, source_receipt.source_id)
        return verify_projection_receipt(receipt=result, context=context, source_receipt=source_receipt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "projection_id": self.projection_id,
            "context_sha256": self.context_sha256,
            "source_receipt_id": self.source_receipt_id,
            "source_sha256": self.source_sha256,
            "projection_sha256": self.projection_sha256,
            "projection_text": self.projection_text,
            "verifier_id": self.verifier_id,
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
        }


def verify_projection_receipt(
    *,
    receipt: VerifiedProjectionReceipt,
    context: CanonicalTaskContext,
    source_receipt: SourceAuthorizationReceipt,
) -> VerifiedProjectionReceipt:
    if type(receipt) is not VerifiedProjectionReceipt:
        raise ProjectionReceiptError("projection_receipt_invalid")
    if receipt.context_sha256 != context.context_sha256:
        raise ProjectionReceiptError("projection_context_mismatch")
    if receipt.source_receipt_id != source_receipt.receipt_id:
        raise ProjectionReceiptError("projection_source_receipt_mismatch")
    if receipt.source_sha256 != source_receipt.source_sha256:
        raise ProjectionReceiptError("projection_source_mismatch")
    actual_hash = hashlib.sha256(receipt.projection_text.encode("utf-8")).hexdigest()
    if receipt.projection_sha256 != actual_hash:
        raise ProjectionReceiptError("projection_hash_mismatch")
    unsigned: dict[str, Any] = {
        "schema_version": receipt.schema_version,
        "context_sha256": receipt.context_sha256,
        "source_receipt_id": receipt.source_receipt_id,
        "source_sha256": receipt.source_sha256,
        "projection_sha256": receipt.projection_sha256,
        "projection_text": receipt.projection_text,
        "verifier_id": receipt.verifier_id,
        "decision": receipt.decision,
        "reason_codes": list(receipt.reason_codes),
    }
    if receipt.projection_id != canonical_sha256(unsigned):
        raise ProjectionReceiptError("projection_receipt_authentication_failed")
    return receipt
