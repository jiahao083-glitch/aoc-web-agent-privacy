"""Proactive one-shot local write coordinator for browser and tool sinks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .adapters import DestinationReceipt, ProtectedValueResolver
from .contracts import CanonicalTaskContext
from .projection import VerifiedProjectionReceipt, verify_projection_receipt
from .registry import (
    BrowserObservedTarget,
    DestinationRegistry,
    RegistryError,
    ToolObservedTarget,
)
from .source_authorization import (
    SourceAuthorizationPolicy,
    SourceAuthorizationReceipt,
    verify_source_authorization,
)
from .transaction_ledger import TransactionLedger, TransactionState


class CoordinatorError(ValueError):
    """A fixed-code local transaction failure without protected exception text."""

    def __init__(self, stage: str, code: str):
        self.stage = stage
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class LocalWriteResult:
    binding_id: str
    destination_kind: str
    registry_entry_id: str
    destination_receipt_sha256: str
    state: TransactionState


@dataclass(frozen=True)
class AtomicBindingGroupPlan:
    group_id: str
    member_keys: tuple[str, ...]
    registry_entry_ids: tuple[str, ...]
    success_condition_id: str

    def __post_init__(self) -> None:
        values = (self.group_id, self.success_condition_id, *self.member_keys, *self.registry_entry_ids)
        if any(type(value) is not str or not value for value in values):
            raise CoordinatorError("task_context", "binding_group_invalid")
        if (
            len(self.member_keys) < 2
            or len(self.member_keys) != len(self.registry_entry_ids)
            or len(set(self.member_keys)) != len(self.member_keys)
            or len(set(self.registry_entry_ids)) != len(self.registry_entry_ids)
        ):
            raise CoordinatorError("task_context", "binding_group_invalid")


class LocalWriteCoordinator:
    def __init__(
        self,
        *,
        registry: DestinationRegistry,
        ledger: TransactionLedger,
        source_policy: SourceAuthorizationPolicy,
        source_authentication_secret: bytes,
    ) -> None:
        self._registry = registry
        self._ledger = ledger
        self._source_policy = source_policy
        self._source_secret = source_authentication_secret

    def execute(
        self,
        *,
        binding_id: str,
        context: CanonicalTaskContext,
        source_receipt: SourceAuthorizationReceipt,
        projection: VerifiedProjectionReceipt,
        observed: BrowserObservedTarget | ToolObservedTarget,
        current_session_id: str,
        action_fresh: bool,
        resolver: ProtectedValueResolver,
        sink: Any,
        now_epoch: int | float,
    ) -> LocalWriteResult:
        try:
            if current_session_id != context.session_id:
                raise CoordinatorError("destination_verification", "session_mismatch")
            if action_fresh is not True:
                raise CoordinatorError("destination_verification", "action_not_fresh")
            verify_source_authorization(
                receipt=source_receipt,
                context=context,
                policy=self._source_policy,
                secret=self._source_secret,
                now_epoch=now_epoch,
            )
            verify_projection_receipt(
                receipt=projection,
                context=context,
                source_receipt=source_receipt,
            )
            record = self._ledger.read_record(binding_id)
            if (
                record.state is not TransactionState.ISSUED
                or record.context_sha256 != context.context_sha256
                or record.source_receipt_id != source_receipt.receipt_id
                or record.projection_id != projection.projection_id
                or record.registry_entry_id != context.destination_entry_id
            ):
                raise CoordinatorError("transaction_ledger", "binding_not_eligible")
            if context.destination_kind == "browser" and type(observed) is BrowserObservedTarget:
                entry = self._registry.resolve_browser(context=context, observed=observed)
            elif context.destination_kind == "tool" and type(observed) is ToolObservedTarget:
                entry = self._registry.resolve_tool(context=context, observed=observed)
            else:
                raise CoordinatorError("destination_verification", "observed_target_kind_mismatch")
        except CoordinatorError:
            raise
        except RegistryError as exc:
            raise CoordinatorError("destination_verification", exc.code) from None
        except Exception:
            raise CoordinatorError("destination_verification", "precondition_rejected") from None

        try:
            self._ledger.reserve(binding_id, now_epoch=now_epoch)
        except Exception:
            raise CoordinatorError("transaction_ledger", "reserve_failed") from None

        stage = "local_write"
        reason = "write_failed"
        cleared = False
        clear_attempted = False
        try:
            stage, reason = "local_write", "destination_revalidation_failed"
            sink.revalidate(entry=entry, observed=observed)
            stage, reason = "resolve", "resolve_failed"
            value = resolver.resolve(context=context, source_receipt=source_receipt)
            if type(value) is not str or not value:
                raise ValueError("invalid local value")
            stage, reason = "local_write", "write_failed"
            sink.write(entry=entry, value=value)
            stage, reason = "readback", "readback_mismatch"
            if sink.readback(entry=entry) != value:
                raise ValueError("readback mismatch")
            stage, reason = "submit_intent", "submit_intent_failed"
            self._ledger.record_submit_intent(binding_id, now_epoch=now_epoch)
            stage, reason = "external_side_effect", "submit_failed"
            submission = sink.submit(entry=entry)
            stage, reason = "backend_receipt", "receipt_failed"
            destination_receipt = sink.verify_receipt(entry=entry, submission=submission)
            self._validate_destination_receipt(entry, destination_receipt)
            stage, reason = "local_write", "clear_failed"
            clear_attempted = True
            self._clear_local_values(resolver=resolver, sink=sink)
            cleared = True
            stage, reason = "ledger_finalize", "consume_failed"
            record = self._ledger.consume(
                binding_id,
                destination_receipt_sha256=destination_receipt.receipt_sha256,
                now_epoch=now_epoch,
            )
            return LocalWriteResult(
                binding_id=binding_id,
                destination_kind=context.destination_kind,
                registry_entry_id=entry.entry_id,
                destination_receipt_sha256=destination_receipt.receipt_sha256,
                state=record.state,
            )
        except Exception:
            try:
                self._ledger.mark_in_doubt(
                    binding_id,
                    stage=stage,
                    reason_code=reason,
                    now_epoch=now_epoch,
                )
            except Exception:
                raise CoordinatorError(
                    "transaction_ledger", "uncertainty_persistence_failed"
                ) from None
            raise CoordinatorError(stage, reason) from None
        finally:
            if not cleared and not clear_attempted:
                clear_attempted = True
                try:
                    self._clear_local_values(resolver=resolver, sink=sink)
                except Exception:
                    raise CoordinatorError("local_write", "clear_failed") from None

    def execute_group(
        self,
        *,
        binding_id: str,
        plan: AtomicBindingGroupPlan,
        context: CanonicalTaskContext,
        source_receipt: SourceAuthorizationReceipt,
        projection: VerifiedProjectionReceipt,
        observed_members: tuple[BrowserObservedTarget | ToolObservedTarget, ...],
        current_session_id: str,
        action_fresh: bool,
        resolver: Any,
        sink: Any,
        now_epoch: int | float,
    ) -> LocalWriteResult:
        try:
            if plan.group_id != context.destination_entry_id:
                raise CoordinatorError("task_context", "binding_group_context_mismatch")
            if current_session_id != context.session_id or action_fresh is not True:
                raise CoordinatorError("destination_verification", "binding_group_not_fresh")
            if len(observed_members) != len(plan.member_keys):
                raise CoordinatorError("destination_verification", "binding_group_size_mismatch")
            verify_source_authorization(
                receipt=source_receipt,
                context=context,
                policy=self._source_policy,
                secret=self._source_secret,
                now_epoch=now_epoch,
            )
            verify_projection_receipt(
                receipt=projection, context=context, source_receipt=source_receipt
            )
            record = self._ledger.read_record(binding_id)
            if (
                record.state is not TransactionState.ISSUED
                or record.context_sha256 != context.context_sha256
                or record.source_receipt_id != source_receipt.receipt_id
                or record.projection_id != projection.projection_id
                or record.registry_entry_id != plan.group_id
            ):
                raise CoordinatorError("transaction_ledger", "binding_group_not_eligible")
            entries: list[Any] = []
            for member_key, entry_id, observed in zip(
                plan.member_keys, plan.registry_entry_ids, observed_members, strict=True
            ):
                member_context = replace(context, destination_entry_id=entry_id)
                if context.destination_kind == "browser" and type(observed) is BrowserObservedTarget:
                    entry = self._registry.resolve_browser(
                        context=member_context, observed=observed
                    )
                elif context.destination_kind == "tool" and type(observed) is ToolObservedTarget:
                    entry = self._registry.resolve_tool(context=member_context, observed=observed)
                else:
                    raise CoordinatorError(
                        "destination_verification", "binding_group_kind_mismatch"
                    )
                if (
                    entry.atomic_group_id != plan.group_id
                    or entry.group_success_condition_id != plan.success_condition_id
                    or entry.binding_key != member_key
                ):
                    raise CoordinatorError(
                        "destination_verification", "binding_group_registry_mismatch"
                    )
                entries.append(entry)
        except CoordinatorError:
            raise
        except RegistryError as exc:
            raise CoordinatorError("destination_verification", exc.code) from None
        except Exception:
            raise CoordinatorError("destination_verification", "binding_group_rejected") from None

        try:
            self._ledger.reserve(binding_id, now_epoch=now_epoch)
        except Exception:
            raise CoordinatorError("transaction_ledger", "reserve_failed") from None
        stage, reason = "local_write", "write_failed"
        clear_attempted = False
        cleared = False
        try:
            stage, reason = "local_write", "destination_revalidation_failed"
            for member_key, entry, observed in zip(
                plan.member_keys, entries, observed_members, strict=True
            ):
                sink.revalidate_member(
                    member_key=member_key, entry=entry, observed=observed
                )
            stage, reason = "resolve", "resolve_failed"
            values = [
                resolver.resolve_member(
                    member_key=member_key,
                    context=context,
                    source_receipt=source_receipt,
                )
                for member_key in plan.member_keys
            ]
            if any(type(value) is not str or not value for value in values):
                raise ValueError("invalid grouped value")
            stage, reason = "local_write", "write_failed"
            for member_key, entry, value in zip(
                plan.member_keys, entries, values, strict=True
            ):
                sink.write_member(member_key=member_key, entry=entry, value=value)
            stage, reason = "readback", "readback_mismatch"
            for member_key, entry, value in zip(
                plan.member_keys, entries, values, strict=True
            ):
                if sink.readback_member(member_key=member_key, entry=entry) != value:
                    raise ValueError("group readback mismatch")
            stage, reason = "submit_intent", "submit_intent_failed"
            self._ledger.record_submit_intent(binding_id, now_epoch=now_epoch)
            stage, reason = "external_side_effect", "submit_failed"
            submission = sink.submit_group(group_id=plan.group_id, entries=tuple(entries))
            stage, reason = "backend_receipt", "receipt_failed"
            receipt = sink.verify_group_receipt(
                group_id=plan.group_id,
                success_condition_id=plan.success_condition_id,
                submission=submission,
            )
            if (
                type(receipt) is not DestinationReceipt
                or receipt.succeeded is not True
                or receipt.success_condition_id != plan.success_condition_id
            ):
                raise ValueError("group receipt invalid")
            stage, reason = "local_write", "clear_failed"
            clear_attempted = True
            self._clear_local_values(resolver=resolver, sink=sink)
            cleared = True
            stage, reason = "ledger_finalize", "consume_failed"
            record = self._ledger.consume(
                binding_id,
                destination_receipt_sha256=receipt.receipt_sha256,
                now_epoch=now_epoch,
            )
            return LocalWriteResult(
                binding_id=binding_id,
                destination_kind=context.destination_kind,
                registry_entry_id=plan.group_id,
                destination_receipt_sha256=receipt.receipt_sha256,
                state=record.state,
            )
        except Exception:
            self._ledger.mark_in_doubt(
                binding_id, stage=stage, reason_code=reason, now_epoch=now_epoch
            )
            raise CoordinatorError(stage, reason) from None
        finally:
            if not cleared and not clear_attempted:
                clear_attempted = True
                try:
                    self._clear_local_values(resolver=resolver, sink=sink)
                except Exception:
                    raise CoordinatorError("local_write", "clear_failed") from None

    @staticmethod
    def _clear_local_values(*, resolver: Any, sink: Any) -> None:
        failures = 0
        sink_clear = getattr(sink, "clear_local_values", None)
        if callable(sink_clear):
            try:
                sink_clear()
            except Exception:
                failures += 1
        try:
            resolver.clear()
        except Exception:
            failures += 1
        if failures:
            raise ValueError("local plaintext clear failed")

    @staticmethod
    def _validate_destination_receipt(entry: Any, receipt: Any) -> None:
        if (
            type(receipt) is not DestinationReceipt
            or receipt.succeeded is not True
            or receipt.success_condition_id != entry.success_condition_id
        ):
            raise ValueError("destination receipt invalid")
