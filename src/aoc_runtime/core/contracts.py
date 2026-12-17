"""Canonical, secret-free contracts for AOC-v2 Route A."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping


CONTEXT_SCHEMA_VERSION = "aoc.v2.canonical_task_context.v1"
SOURCE_UNIT_SCHEMA_VERSION = "aoc.v2.source_unit.v1"
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ContractError(ValueError):
    """Raised when an AOC-v2 public contract is malformed."""

    def __init__(self, code: str):
        self.stage = "task_context"
        self.code = code
        super().__init__(code)


def require_identifier(value: object, code: str) -> str:
    if type(value) is not str or _IDENTIFIER_RE.fullmatch(value) is None:
        raise ContractError(code)
    return value


def require_sha256(value: object, code: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ContractError(code)
    return value


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True)
class SourceUnit:
    source_id: str
    membership: str
    content_sha256: str
    schema_version: str = field(default=SOURCE_UNIT_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        require_identifier(self.source_id, "source_id_invalid")
        require_identifier(self.membership, "source_membership_invalid")
        require_sha256(self.content_sha256, "source_sha256_invalid")

    @classmethod
    def from_text(cls, *, source_id: str, membership: str, text: str) -> "SourceUnit":
        if type(text) is not str or not text:
            raise ContractError("source_text_invalid")
        return cls(
            source_id=source_id,
            membership=membership,
            content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "schema_version": self.schema_version,
            "source_id": self.source_id,
            "membership": self.membership,
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class CanonicalTaskContext:
    task_id: str
    session_id: str
    operation: str
    destination_kind: Literal["browser", "tool"]
    destination_entry_id: str
    source_units: tuple[SourceUnit, ...]
    schema_version: str = field(default=CONTEXT_SCHEMA_VERSION, init=False)

    def __post_init__(self) -> None:
        require_identifier(self.task_id, "task_id_invalid")
        require_identifier(self.session_id, "session_id_invalid")
        require_identifier(self.operation, "operation_invalid")
        if self.destination_kind not in {"browser", "tool"}:
            raise ContractError("destination_kind_invalid")
        require_identifier(self.destination_entry_id, "destination_entry_id_invalid")
        if type(self.source_units) is not tuple or not self.source_units:
            raise ContractError("source_units_invalid")
        if any(type(unit) is not SourceUnit for unit in self.source_units):
            raise ContractError("source_units_invalid")
        source_ids = tuple(unit.source_id for unit in self.source_units)
        if len(source_ids) != len(set(source_ids)):
            raise ContractError("duplicate_source_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "operation": self.operation,
            "destination_kind": self.destination_kind,
            "destination_entry_id": self.destination_entry_id,
            "source_units": [unit.to_dict() for unit in self.source_units],
        }

    @property
    def context_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def source_by_id(self, source_id: str) -> SourceUnit | None:
        matches = tuple(unit for unit in self.source_units if unit.source_id == source_id)
        return matches[0] if len(matches) == 1 else None
