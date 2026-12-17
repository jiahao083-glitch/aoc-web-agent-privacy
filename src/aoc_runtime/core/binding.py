"""Explicit trusted-local grants for the legacy hybrid compiler's references.

A compiled reference is a locator, never authority. Grants, source receipts and
registries must come from trusted local configuration, not Reader/planner text.
No implicit issue/refresh of source authorization or fallback is performed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .contracts import CanonicalTaskContext, canonical_sha256, require_identifier, require_sha256
from .coordinator import LocalWriteCoordinator, LocalWriteResult
from .task_compiler import CompiledTask, validate_compiled_task
from .projection import VerifiedProjectionReceipt, PROJECTION_RECEIPT_SCHEMA_VERSION
from .registry import (BrowserObservedTarget, ToolObservedTarget, DestinationRegistry,
                       BrowserRegistryEntry, ToolRegistryEntry)
from .source_authorization import SourceAuthorizationPolicy, SourceAuthorizationReceipt, verify_source_authorization
from .transaction_ledger import TransactionLedger


@dataclass(frozen=True)
class LegacyBindingGrant:
    """One entity, purpose and exact context, supplied by trusted local code."""
    context: CanonicalTaskContext
    source_id: str
    entity_id: str
    objective_sha256: str
    destination: BrowserRegistryEntry | ToolRegistryEntry

    def __post_init__(self) -> None:
        if type(self.context) is not CanonicalTaskContext:
            raise ValueError('legacy_grant_context_invalid')
        if (type(self.destination) not in {BrowserRegistryEntry, ToolRegistryEntry}
                or self.destination.entry_id != self.context.destination_entry_id
                or self.destination.operation != self.context.operation
                or (self.context.destination_kind == 'browser') != (type(self.destination) is BrowserRegistryEntry)):
            raise ValueError('legacy_grant_destination_invalid')
        require_identifier(self.source_id, 'legacy_grant_source_invalid')
        require_identifier(self.entity_id, 'legacy_grant_entity_invalid')
        require_sha256(self.objective_sha256, 'legacy_grant_purpose_invalid')
        if self.context.source_by_id(self.source_id) is None:
            raise ValueError('legacy_grant_source_absent')

    @property
    def binding_id(self) -> str:
        # Source-receipt renewal and recompilation must not reset consumption.
        return canonical_sha256(dict(context=self.context.context_sha256,
            source=self.source_id, entity=self.entity_id, purpose=self.objective_sha256))


class _ReferenceResolver:
    def __init__(self, *, value, context, receipt, policy, secret, now_epoch):
        self._value = value
        self._context = context
        self._receipt = receipt
        self._policy = policy
        self._secret = secret
        self._now = now_epoch

    def resolve(self, *, context, source_receipt):
        if context != self._context or source_receipt != self._receipt:
            raise ValueError('legacy_resolve_context_mismatch')
        verify_source_authorization(receipt=source_receipt, context=context,
            policy=self._policy, secret=self._secret, now_epoch=self._now)
        return self._value

    def clear(self):
        self._value = None
        self._secret = None


def validate_binding(*, compiled: CompiledTask, reference_id: str, objective: str,
                    source: str, grant: LegacyBindingGrant, context: CanonicalTaskContext,
                    source_receipt: SourceAuthorizationReceipt,
                    source_policy: SourceAuthorizationPolicy,
                    source_authentication_secret: bytes, registry: DestinationRegistry,
                    observed: BrowserObservedTarget | ToolObservedTarget,
                    current_session_id: str, action_fresh: bool,
                    now_epoch: int | float):
    """Validate source/reference/target lineage without issuing a transaction."""
    validate_compiled_task(compiled, objective, source)
    if (type(grant) is not LegacyBindingGrant or context != grant.context
            or compiled.objective_sha256 != grant.objective_sha256
            or current_session_id != context.session_id or action_fresh is not True):
        raise ValueError('legacy_binding_context_mismatch')
    verify_source_authorization(receipt=source_receipt, context=context,
        policy=source_policy, secret=source_authentication_secret, now_epoch=now_epoch)
    if (source_receipt.source_id != grant.source_id
            or source_receipt.source_sha256 != compiled.source_sha256):
        raise ValueError('legacy_binding_source_mismatch')
    matches = tuple(ref for ref in compiled.references if ref.reference_id == reference_id)
    if len(matches) != 1 or matches[0].entity_id != grant.entity_id:
        raise ValueError('legacy_reference_not_authorized')
    reference = matches[0]
    if type(observed) is BrowserObservedTarget:
        entry = registry.resolve_browser(context=context, observed=observed)
    elif type(observed) is ToolObservedTarget:
        entry = registry.resolve_tool(context=context, observed=observed)
    else:
        raise ValueError('legacy_destination_invalid')
    if entry != grant.destination:
        raise ValueError('legacy_grant_destination_mismatch')

    # This receipt records the hybrid validator's lineage; it does not pretend
    # the old Compiler IR verifier produced the hybrid alias projection.
    unsigned = dict(schema_version=PROJECTION_RECEIPT_SCHEMA_VERSION,
        context_sha256=context.context_sha256, source_receipt_id=source_receipt.receipt_id,
        source_sha256=compiled.source_sha256,
        projection_sha256=sha256(compiled.projection_text.encode('utf-8')).hexdigest(),
        projection_text=compiled.projection_text, verifier_id='legacy.hybrid.binding.v1',
        decision='allow', reason_codes=['legacy_source_reference_verified'])
    projection = VerifiedProjectionReceipt(projection_id=canonical_sha256(unsigned),
        **{key: value for key, value in unsigned.items() if key not in {'schema_version', 'reason_codes'}},
        reason_codes=tuple(unsigned['reason_codes']))
    return reference, projection


def execute_binding(*, compiled: CompiledTask, reference_id: str, objective: str,
                    source: str, grant: LegacyBindingGrant, context: CanonicalTaskContext,
                    source_receipt: SourceAuthorizationReceipt,
                    source_policy: SourceAuthorizationPolicy,
                    source_authentication_secret: bytes, registry: DestinationRegistry,
                    ledger: TransactionLedger,
                    observed: BrowserObservedTarget | ToolObservedTarget,
                    current_session_id: str, action_fresh: bool,
                    now_epoch: int | float, sink) -> LocalWriteResult:
    """Verify an explicit local grant and execute one durable local write.

    The result is a destination-write receipt, not a task utility score. Source
    text, reference values and the projection receipt remain in memory.
    """
    reference, projection = validate_binding(compiled=compiled, reference_id=reference_id,
        objective=objective, source=source, grant=grant, context=context,
        source_receipt=source_receipt, source_policy=source_policy,
        source_authentication_secret=source_authentication_secret, registry=registry,
        observed=observed, current_session_id=current_session_id,
        action_fresh=action_fresh, now_epoch=now_epoch)
    ledger.issue(binding_id=grant.binding_id, context_sha256=context.context_sha256,
        source_receipt_id=source_receipt.receipt_id, projection_id=projection.projection_id,
        registry_entry_id=context.destination_entry_id, now_epoch=now_epoch,
        budget_before=0, budget_delta=0, protected_values=compiled.protected_values)
    resolver = _ReferenceResolver(value=reference.value, context=context,
        receipt=source_receipt, policy=source_policy, secret=source_authentication_secret,
        now_epoch=now_epoch)
    return LocalWriteCoordinator(registry=registry, ledger=ledger,
        source_policy=source_policy, source_authentication_secret=source_authentication_secret).execute(
            binding_id=grant.binding_id, context=context, source_receipt=source_receipt,
            projection=projection, observed=observed, current_session_id=current_session_id,
            action_fresh=action_fresh, resolver=resolver, sink=sink, now_epoch=now_epoch)
