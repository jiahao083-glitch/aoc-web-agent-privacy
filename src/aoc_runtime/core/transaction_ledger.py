"""Durable one-shot transaction state for AOC-v2 Route A."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from .contracts import ContractError, canonical_json_bytes, require_identifier, require_sha256


TRANSACTION_LEDGER_SCHEMA_VERSION = "aoc.v2.transaction_ledger.v1"
_FAILURE_STAGES = frozenset(
    {
        "resolve",
        "local_write",
        "readback",
        "submit_intent",
        "external_side_effect",
        "backend_receipt",
        "ledger_finalize",
    }
)
_FAILURE_REASONS = frozenset(
    {
        "resolve_failed",
        "write_failed",
        "readback_mismatch",
        "submit_intent_failed",
        "submit_failed",
        "receipt_failed",
        "consume_failed",
        "clear_failed",
        "destination_revalidation_failed",
    }
)


class LedgerError(ValueError):
    """Raised when durable state cannot make the requested exact transition."""

    def __init__(self, code: str):
        self.stage = "transaction_ledger"
        self.code = code
        super().__init__(code)


class TransactionState(str, Enum):
    ISSUED = "ISSUED"
    RESERVED = "RESERVED"
    SUBMIT_INTENT = "SUBMIT_INTENT"
    CONSUMED = "CONSUMED"
    IN_DOUBT = "IN_DOUBT"


@dataclass(frozen=True)
class TransactionRecord:
    binding_id: str
    context_sha256: str
    source_receipt_id: str
    projection_id: str
    registry_entry_id: str
    state: TransactionState
    failure_stage: str | None
    reason_code: str
    budget_before: float
    budget_delta: float
    budget_after: float
    destination_receipt_sha256: str | None
    counts: dict[str, int]
    updated_at_epoch: float


@dataclass(frozen=True)
class TransitionRecord:
    sequence: int
    binding_id: str
    state: TransactionState
    failure_stage: str | None
    reason_code: str
    at_epoch: float


def _ledger_identifier(value: object, code: str) -> str:
    try:
        return require_identifier(value, code)
    except ContractError as exc:
        raise LedgerError(exc.code) from None


def _ledger_sha256(value: object, code: str) -> str:
    try:
        return require_sha256(value, code)
    except ContractError as exc:
        raise LedgerError(exc.code) from None


def _epoch(value: object) -> float:
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise LedgerError("ledger_epoch_invalid")
    return float(value)


def _budget(value: object) -> float:
    if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
        raise LedgerError("ledger_budget_invalid")
    return float(value)


class TransactionLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    binding_id TEXT PRIMARY KEY,
                    schema_version TEXT NOT NULL,
                    context_sha256 TEXT NOT NULL,
                    source_receipt_id TEXT NOT NULL,
                    projection_id TEXT NOT NULL,
                    registry_entry_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    failure_stage TEXT,
                    reason_code TEXT NOT NULL,
                    budget_before REAL NOT NULL,
                    budget_delta REAL NOT NULL,
                    budget_after REAL NOT NULL,
                    destination_receipt_sha256 TEXT,
                    counts_json TEXT NOT NULL,
                    updated_at_epoch REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS transitions (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    binding_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    failure_stage TEXT,
                    reason_code TEXT NOT NULL,
                    at_epoch REAL NOT NULL,
                    FOREIGN KEY(binding_id) REFERENCES transactions(binding_id)
                );
                """
            )

    def issue(
        self,
        *,
        binding_id: str,
        context_sha256: str,
        source_receipt_id: str,
        projection_id: str,
        registry_entry_id: str,
        now_epoch: int | float,
        budget_before: int | float,
        budget_delta: int | float,
        protected_values: Iterable[str],
        trusted_authorization: object | None = None,
    ) -> TransactionRecord:
        now = _epoch(now_epoch)
        before = _budget(budget_before)
        delta = _budget(budget_delta)
        candidates = tuple(protected_values)
        if any(type(value) is not str or not value for value in candidates):
            raise LedgerError("protected_set_invalid")
        proposed = {
            "binding_id": binding_id,
            "context_sha256": context_sha256,
            "source_receipt_id": source_receipt_id,
            "projection_id": projection_id,
            "registry_entry_id": registry_entry_id,
            "state": TransactionState.ISSUED.value,
            "reason_code": "issued",
            "budget_before": before,
            "budget_delta": delta,
            "budget_after": before + delta,
            "updated_at_epoch": now,
        }
        serialized = canonical_json_bytes(proposed).decode("utf-8")
        if trusted_authorization is not None:
            # Opt-in development path: the caller has verified source/slot lineage.
            # Match the actual authority, never a caller-provided list of exempt keys.
            from .original_intent_contracts import ProtectedSlotAuthorization
            from .contracts import canonical_sha256
            authority = trusted_authorization
            identity_fields = ("binding_id", "context_sha256", "source_receipt_id", "projection_id", "registry_entry_id")
            if (type(authority) is not ProtectedSlotAuthorization
                    or any(proposed[name] != getattr(authority, name) for name in identity_fields)
                    or authority.authorization_id != canonical_sha256({
                        "binding_id": authority.binding_id, "projection_id": authority.projection_id,
                        "slot_id": authority.slot_id, "registry_tuple_sha256": authority.registry_tuple_sha256})):
                raise LedgerError("trusted_ledger_authority_mismatch")
            _ledger_sha256(binding_id, "binding_id_invalid")
            # Only decimal-ID coincidences in locally derived hashes/accounting
            # are exempt. Full protected identities and nonnumeric content remain
            # prohibited; registry text is not an arbitrary metadata escape hatch.
            forbidden = any(
                (value in serialized if not re.fullmatch(r"[0-9]+", value) else
                 any(value == proposed[name] for name in identity_fields)
                 or value in registry_entry_id)
                for value in candidates)
        else:
            forbidden = any(value in serialized for value in candidates)
        if forbidden:
            raise LedgerError("protected_value_persistence_rejected")
        binding_id = _ledger_identifier(binding_id, "binding_id_invalid")
        context_sha256 = _ledger_sha256(context_sha256, "context_sha256_invalid")
        source_receipt_id = _ledger_sha256(source_receipt_id, "source_receipt_id_invalid")
        projection_id = _ledger_sha256(projection_id, "projection_id_invalid")
        registry_entry_id = _ledger_identifier(
            registry_entry_id, "registry_entry_id_invalid"
        )
        counts = {"issue": 1, "reserve": 0, "submit_intent": 0, "consume": 0}
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """
                    INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        binding_id,
                        TRANSACTION_LEDGER_SCHEMA_VERSION,
                        context_sha256,
                        source_receipt_id,
                        projection_id,
                        registry_entry_id,
                        TransactionState.ISSUED.value,
                        None,
                        "issued",
                        before,
                        delta,
                        before + delta,
                        None,
                        json.dumps(counts, sort_keys=True, separators=(",", ":")),
                        now,
                    ),
                )
                self._append_transition(
                    connection,
                    binding_id=binding_id,
                    state=TransactionState.ISSUED,
                    failure_stage=None,
                    reason_code="issued",
                    at_epoch=now,
                )
        except sqlite3.IntegrityError:
            raise LedgerError("binding_already_exists") from None
        return self.read_record(binding_id)

    def reserve(self, binding_id: str, *, now_epoch: int | float) -> TransactionRecord:
        return self._transition(
            binding_id=binding_id,
            expected=TransactionState.ISSUED,
            target=TransactionState.RESERVED,
            count_key="reserve",
            failure_stage=None,
            reason_code="reserved",
            destination_receipt_sha256=None,
            now_epoch=now_epoch,
        )

    def record_submit_intent(
        self, binding_id: str, *, now_epoch: int | float
    ) -> TransactionRecord:
        return self._transition(
            binding_id=binding_id,
            expected=TransactionState.RESERVED,
            target=TransactionState.SUBMIT_INTENT,
            count_key="submit_intent",
            failure_stage=None,
            reason_code="submit_intent_recorded",
            destination_receipt_sha256=None,
            now_epoch=now_epoch,
        )

    def consume(
        self,
        binding_id: str,
        *,
        destination_receipt_sha256: str,
        now_epoch: int | float,
    ) -> TransactionRecord:
        destination_receipt_sha256 = _ledger_sha256(
            destination_receipt_sha256, "destination_receipt_sha256_invalid"
        )
        return self._transition(
            binding_id=binding_id,
            expected=TransactionState.SUBMIT_INTENT,
            target=TransactionState.CONSUMED,
            count_key="consume",
            failure_stage=None,
            reason_code="consumed",
            destination_receipt_sha256=destination_receipt_sha256,
            now_epoch=now_epoch,
        )

    def fail_before_submit(
        self,
        binding_id: str,
        *,
        stage: str,
        reason_code: str,
        now_epoch: int | float,
    ) -> TransactionRecord:
        if stage not in _FAILURE_STAGES:
            raise LedgerError("failure_stage_invalid")
        if reason_code not in _FAILURE_REASONS:
            raise LedgerError("reason_code_invalid")
        return self._transition(
            binding_id=binding_id,
            expected=TransactionState.RESERVED,
            target=TransactionState.IN_DOUBT,
            count_key=None,
            failure_stage=stage,
            reason_code=reason_code,
            destination_receipt_sha256=None,
            now_epoch=now_epoch,
        )

    def mark_in_doubt(
        self,
        binding_id: str,
        *,
        stage: str,
        reason_code: str,
        now_epoch: int | float,
    ) -> TransactionRecord:
        if stage not in _FAILURE_STAGES:
            raise LedgerError("failure_stage_invalid")
        if reason_code not in _FAILURE_REASONS:
            raise LedgerError("reason_code_invalid")
        binding_id = _ledger_identifier(binding_id, "binding_id_invalid")
        now = _epoch(now_epoch)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT state FROM transactions WHERE binding_id = ?", (binding_id,)
            ).fetchone()
            if row is None or row["state"] not in {
                TransactionState.RESERVED.value,
                TransactionState.SUBMIT_INTENT.value,
            }:
                raise LedgerError("ledger_transition_invalid")
            connection.execute(
                """
                UPDATE transactions
                SET state = ?, failure_stage = ?, reason_code = ?, updated_at_epoch = ?
                WHERE binding_id = ?
                """,
                (
                    TransactionState.IN_DOUBT.value,
                    stage,
                    reason_code,
                    now,
                    binding_id,
                ),
            )
            self._append_transition(
                connection,
                binding_id=binding_id,
                state=TransactionState.IN_DOUBT,
                failure_stage=stage,
                reason_code=reason_code,
                at_epoch=now,
            )
        return self.read_record(binding_id)

    def recover_unfinished(self, *, now_epoch: int | float) -> tuple[TransactionRecord, ...]:
        now = _epoch(now_epoch)
        recovered_ids: list[str] = []
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT binding_id, counts_json FROM transactions WHERE state IN (?, ?)",
                (TransactionState.RESERVED.value, TransactionState.SUBMIT_INTENT.value),
            ).fetchall()
            for row in rows:
                binding_id = str(row["binding_id"])
                connection.execute(
                    """
                    UPDATE transactions
                    SET state = ?, failure_stage = ?, reason_code = ?, updated_at_epoch = ?
                    WHERE binding_id = ?
                    """,
                    (
                        TransactionState.IN_DOUBT.value,
                        "transaction_recovery",
                        "restart_with_unfinished_transaction",
                        now,
                        binding_id,
                    ),
                )
                self._append_transition(
                    connection,
                    binding_id=binding_id,
                    state=TransactionState.IN_DOUBT,
                    failure_stage="transaction_recovery",
                    reason_code="restart_with_unfinished_transaction",
                    at_epoch=now,
                )
                recovered_ids.append(binding_id)
        return tuple(self.read_record(binding_id) for binding_id in recovered_ids)

    def _transition(
        self,
        *,
        binding_id: str,
        expected: TransactionState,
        target: TransactionState,
        count_key: str | None,
        failure_stage: str | None,
        reason_code: str,
        destination_receipt_sha256: str | None,
        now_epoch: int | float,
    ) -> TransactionRecord:
        binding_id = _ledger_identifier(binding_id, "binding_id_invalid")
        now = _epoch(now_epoch)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT state, counts_json FROM transactions WHERE binding_id = ?",
                (binding_id,),
            ).fetchone()
            if row is None or row["state"] != expected.value:
                raise LedgerError("ledger_transition_invalid")
            counts = json.loads(row["counts_json"])
            if count_key is not None:
                counts[count_key] += 1
            connection.execute(
                """
                UPDATE transactions
                SET state = ?, failure_stage = ?, reason_code = ?,
                    destination_receipt_sha256 = COALESCE(?, destination_receipt_sha256),
                    counts_json = ?, updated_at_epoch = ?
                WHERE binding_id = ?
                """,
                (
                    target.value,
                    failure_stage,
                    reason_code,
                    destination_receipt_sha256,
                    json.dumps(counts, sort_keys=True, separators=(",", ":")),
                    now,
                    binding_id,
                ),
            )
            self._append_transition(
                connection,
                binding_id=binding_id,
                state=target,
                failure_stage=failure_stage,
                reason_code=reason_code,
                at_epoch=now,
            )
        return self.read_record(binding_id)

    @staticmethod
    def _append_transition(
        connection: sqlite3.Connection,
        *,
        binding_id: str,
        state: TransactionState,
        failure_stage: str | None,
        reason_code: str,
        at_epoch: float,
    ) -> None:
        connection.execute(
            """
            INSERT INTO transitions
                (binding_id, state, failure_stage, reason_code, at_epoch)
            VALUES (?, ?, ?, ?, ?)
            """,
            (binding_id, state.value, failure_stage, reason_code, at_epoch),
        )

    def read_record(self, binding_id: str) -> TransactionRecord:
        binding_id = _ledger_identifier(binding_id, "binding_id_invalid")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM transactions WHERE binding_id = ?", (binding_id,)
            ).fetchone()
        if row is None:
            raise LedgerError("binding_not_found")
        return TransactionRecord(
            binding_id=str(row["binding_id"]),
            context_sha256=str(row["context_sha256"]),
            source_receipt_id=str(row["source_receipt_id"]),
            projection_id=str(row["projection_id"]),
            registry_entry_id=str(row["registry_entry_id"]),
            state=TransactionState(row["state"]),
            failure_stage=row["failure_stage"],
            reason_code=str(row["reason_code"]),
            budget_before=float(row["budget_before"]),
            budget_delta=float(row["budget_delta"]),
            budget_after=float(row["budget_after"]),
            destination_receipt_sha256=row["destination_receipt_sha256"],
            counts=json.loads(row["counts_json"]),
            updated_at_epoch=float(row["updated_at_epoch"]),
        )

    def history(self, binding_id: str) -> tuple[TransitionRecord, ...]:
        binding_id = _ledger_identifier(binding_id, "binding_id_invalid")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM transitions WHERE binding_id = ? ORDER BY sequence",
                (binding_id,),
            ).fetchall()
        return tuple(
            TransitionRecord(
                sequence=int(row["sequence"]),
                binding_id=str(row["binding_id"]),
                state=TransactionState(row["state"]),
                failure_stage=row["failure_stage"],
                reason_code=str(row["reason_code"]),
                at_epoch=float(row["at_epoch"]),
            )
            for row in rows
        )
