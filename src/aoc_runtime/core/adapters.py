"""Injected local-only adapter ports for AOC-v2 destinations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .contracts import CanonicalTaskContext
from .registry import (
    BrowserObservedTarget,
    BrowserRegistryEntry,
    ToolObservedTarget,
    ToolRegistryEntry,
)
from .source_authorization import SourceAuthorizationReceipt


@dataclass(frozen=True)
class DestinationReceipt:
    success_condition_id: str
    receipt_sha256: str
    succeeded: bool

    def __post_init__(self) -> None:
        if type(self.success_condition_id) is not str or not self.success_condition_id:
            raise ValueError("destination_success_condition_invalid")
        if type(self.receipt_sha256) is not str or re.fullmatch(
            r"[0-9a-f]{64}", self.receipt_sha256
        ) is None:
            raise ValueError("destination_receipt_hash_invalid")
        if type(self.succeeded) is not bool:
            raise ValueError("destination_receipt_success_invalid")


class ProtectedValueResolver(Protocol):
    def resolve(
        self,
        *,
        context: CanonicalTaskContext,
        source_receipt: SourceAuthorizationReceipt,
    ) -> str: ...

    def clear(self) -> None: ...


class BrowserLocalWriteAdapter(Protocol):
    def revalidate(
        self, *, entry: BrowserRegistryEntry, observed: BrowserObservedTarget
    ) -> None: ...

    def write(self, *, entry: BrowserRegistryEntry, value: str) -> None: ...

    def readback(self, *, entry: BrowserRegistryEntry) -> str: ...

    def submit(self, *, entry: BrowserRegistryEntry) -> Any: ...

    def verify_receipt(
        self, *, entry: BrowserRegistryEntry, submission: Any
    ) -> DestinationReceipt: ...


class ToolLocalWriteAdapter(Protocol):
    def revalidate(
        self, *, entry: ToolRegistryEntry, observed: ToolObservedTarget
    ) -> None: ...

    def write(self, *, entry: ToolRegistryEntry, value: str) -> None: ...

    def readback(self, *, entry: ToolRegistryEntry) -> str: ...

    def submit(self, *, entry: ToolRegistryEntry) -> Any: ...

    def verify_receipt(
        self, *, entry: ToolRegistryEntry, submission: Any
    ) -> DestinationReceipt: ...
