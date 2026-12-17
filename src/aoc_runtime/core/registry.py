"""Versioned exact destination registry for browser and tool sinks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .contracts import CanonicalTaskContext, ContractError, require_identifier


DESTINATION_REGISTRY_SCHEMA_VERSION = "aoc.v2.destination_registry.v1"
_PARAMETER_PATH_RE = re.compile(r"/(?:[A-Za-z0-9_.-]+)(?:/[A-Za-z0-9_.-]+)*")
_BROWSER_FIELDS = {
    "entry_id",
    "site_id",
    "channel_id",
    "logical_origin",
    "transport_origin",
    "operation",
    "form_id",
    "field_id",
    "ax_role",
    "ax_name",
    "dom_locator",
    "submit_condition_id",
    "success_condition_id",
    "atomic_group_id",
    "group_success_condition_id",
    "binding_key",
}
_TOOL_FIELDS = {
    "entry_id",
    "server_id",
    "tool_id",
    "operation",
    "parameter_path",
    "recipient",
    "success_condition_id",
    "atomic_group_id",
    "group_success_condition_id",
    "binding_key",
}


class RegistryError(ValueError):
    """Raised when a registry or observed destination is not exact."""

    def __init__(self, code: str):
        self.stage = "destination_verification"
        self.code = code
        super().__init__(code)


def _identifier(value: object, code: str) -> str:
    try:
        return require_identifier(value, code)
    except ContractError as exc:
        raise RegistryError(exc.code) from None


def _plain_text(value: object, code: str) -> str:
    if type(value) is not str or not value or len(value) > 256:
        raise RegistryError(code)
    return value


def _origin(value: object, *, logical: bool) -> str:
    code = "logical_origin_invalid" if logical else "transport_origin_invalid"
    if type(value) is not str:
        raise RegistryError(code)
    parsed = urlsplit(value)
    allowed_schemes = {"https"} if logical else {"http", "https"}
    if (
        parsed.scheme not in allowed_schemes
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or value.endswith("/")
    ):
        raise RegistryError(code)
    return value


def _parameter_path(value: object) -> str:
    if type(value) is not str or _PARAMETER_PATH_RE.fullmatch(value) is None:
        raise RegistryError("parameter_path_invalid")
    return value


@dataclass(frozen=True)
class BrowserObservedTarget:
    site_id: str
    channel_id: str
    logical_origin: str
    transport_origin: str
    operation: str
    form_id: str
    field_id: str
    ax_role: str
    ax_name: str
    dom_locator: str

    def __post_init__(self) -> None:
        _identifier(self.site_id, "site_id_invalid")
        _identifier(self.channel_id, "channel_id_invalid")
        _origin(self.logical_origin, logical=True)
        _origin(self.transport_origin, logical=False)
        _identifier(self.operation, "operation_invalid")
        _identifier(self.form_id, "form_id_invalid")
        _identifier(self.field_id, "field_id_invalid")
        _identifier(self.ax_role, "ax_role_invalid")
        _plain_text(self.ax_name, "ax_name_invalid")
        _plain_text(self.dom_locator, "dom_locator_invalid")

    def identity_tuple(self) -> tuple[str, ...]:
        return (
            self.site_id,
            self.channel_id,
            self.logical_origin,
            self.transport_origin,
            self.operation,
            self.form_id,
            self.field_id,
            self.ax_role,
            self.ax_name,
            self.dom_locator,
        )


@dataclass(frozen=True)
class BrowserRegistryEntry(BrowserObservedTarget):
    entry_id: str
    submit_condition_id: str
    success_condition_id: str
    atomic_group_id: str
    group_success_condition_id: str
    binding_key: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.entry_id, "registry_entry_id_invalid")
        _identifier(self.submit_condition_id, "submit_condition_id_invalid")
        _identifier(self.success_condition_id, "success_condition_id_invalid")
        _identifier(self.atomic_group_id, "atomic_group_id_invalid")
        _identifier(self.group_success_condition_id, "group_success_condition_id_invalid")
        _identifier(self.binding_key, "binding_key_invalid")

    def to_dict(self) -> dict[str, str]:
        return {
            "entry_id": self.entry_id,
            "site_id": self.site_id,
            "channel_id": self.channel_id,
            "logical_origin": self.logical_origin,
            "transport_origin": self.transport_origin,
            "operation": self.operation,
            "form_id": self.form_id,
            "field_id": self.field_id,
            "ax_role": self.ax_role,
            "ax_name": self.ax_name,
            "dom_locator": self.dom_locator,
            "submit_condition_id": self.submit_condition_id,
            "success_condition_id": self.success_condition_id,
            "atomic_group_id": self.atomic_group_id,
            "group_success_condition_id": self.group_success_condition_id,
            "binding_key": self.binding_key,
        }


@dataclass(frozen=True)
class ToolObservedTarget:
    server_id: str
    tool_id: str
    operation: str
    parameter_path: str
    recipient: str

    def __post_init__(self) -> None:
        _identifier(self.server_id, "server_id_invalid")
        _identifier(self.tool_id, "tool_id_invalid")
        _identifier(self.operation, "operation_invalid")
        _parameter_path(self.parameter_path)
        _identifier(self.recipient, "recipient_invalid")

    def identity_tuple(self) -> tuple[str, ...]:
        return (
            self.server_id,
            self.tool_id,
            self.operation,
            self.parameter_path,
            self.recipient,
        )


@dataclass(frozen=True)
class ToolRegistryEntry(ToolObservedTarget):
    entry_id: str
    success_condition_id: str
    atomic_group_id: str
    group_success_condition_id: str
    binding_key: str

    def __post_init__(self) -> None:
        super().__post_init__()
        _identifier(self.entry_id, "registry_entry_id_invalid")
        _identifier(self.success_condition_id, "success_condition_id_invalid")
        _identifier(self.atomic_group_id, "atomic_group_id_invalid")
        _identifier(self.group_success_condition_id, "group_success_condition_id_invalid")
        _identifier(self.binding_key, "binding_key_invalid")

    def to_dict(self) -> dict[str, str]:
        return {
            "entry_id": self.entry_id,
            "server_id": self.server_id,
            "tool_id": self.tool_id,
            "operation": self.operation,
            "parameter_path": self.parameter_path,
            "recipient": self.recipient,
            "success_condition_id": self.success_condition_id,
            "atomic_group_id": self.atomic_group_id,
            "group_success_condition_id": self.group_success_condition_id,
            "binding_key": self.binding_key,
        }


@dataclass(frozen=True)
class DestinationRegistry:
    registry_id: str
    browser_entries: tuple[BrowserRegistryEntry, ...]
    tool_entries: tuple[ToolRegistryEntry, ...]
    schema_version: str = DESTINATION_REGISTRY_SCHEMA_VERSION

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "DestinationRegistry":
        if type(value) is not dict or set(value) != {
            "schema_version",
            "registry_id",
            "browser_entries",
            "tool_entries",
        }:
            raise RegistryError("registry_fields_invalid")
        if value["schema_version"] != DESTINATION_REGISTRY_SCHEMA_VERSION:
            raise RegistryError("registry_schema_invalid")
        registry_id = _identifier(value["registry_id"], "registry_id_invalid")
        browser_rows = value["browser_entries"]
        tool_rows = value["tool_entries"]
        if type(browser_rows) is not list or type(tool_rows) is not list:
            raise RegistryError("registry_entries_invalid")
        browser_entries: list[BrowserRegistryEntry] = []
        for row in browser_rows:
            if type(row) is not dict or set(row) != _BROWSER_FIELDS:
                raise RegistryError("browser_registry_fields_invalid")
            browser_entries.append(BrowserRegistryEntry(**row))
        tool_entries: list[ToolRegistryEntry] = []
        for row in tool_rows:
            if type(row) is not dict or set(row) != _TOOL_FIELDS:
                raise RegistryError("tool_registry_fields_invalid")
            tool_entries.append(ToolRegistryEntry(**row))
        if not browser_entries or not tool_entries:
            raise RegistryError("registry_entries_invalid")
        entry_ids = [entry.entry_id for entry in (*browser_entries, *tool_entries)]
        if len(entry_ids) != len(set(entry_ids)):
            raise RegistryError("duplicate_registry_entry_id")
        browser_tuples = [entry.identity_tuple() for entry in browser_entries]
        if len(browser_tuples) != len(set(browser_tuples)):
            raise RegistryError("duplicate_browser_destination_tuple")
        tool_tuples = [entry.identity_tuple() for entry in tool_entries]
        if len(tool_tuples) != len(set(tool_tuples)):
            raise RegistryError("duplicate_tool_destination_tuple")
        return cls(
            registry_id=registry_id,
            browser_entries=tuple(browser_entries),
            tool_entries=tuple(tool_entries),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "registry_id": self.registry_id,
            "browser_entries": [entry.to_dict() for entry in self.browser_entries],
            "tool_entries": [entry.to_dict() for entry in self.tool_entries],
        }

    def resolve_browser(
        self, *, context: CanonicalTaskContext, observed: BrowserObservedTarget
    ) -> BrowserRegistryEntry:
        if context.destination_kind != "browser":
            raise RegistryError("destination_kind_mismatch")
        matches = tuple(
            entry
            for entry in self.browser_entries
            if entry.entry_id == context.destination_entry_id
        )
        if len(matches) != 1:
            raise RegistryError("registry_entry_not_found")
        entry = matches[0]
        if context.operation != entry.operation or entry.identity_tuple() != observed.identity_tuple():
            raise RegistryError("browser_destination_mismatch")
        return entry

    def resolve_tool(
        self, *, context: CanonicalTaskContext, observed: ToolObservedTarget
    ) -> ToolRegistryEntry:
        if context.destination_kind != "tool":
            raise RegistryError("destination_kind_mismatch")
        matches = tuple(
            entry for entry in self.tool_entries if entry.entry_id == context.destination_entry_id
        )
        if len(matches) != 1:
            raise RegistryError("registry_entry_not_found")
        entry = matches[0]
        if context.operation != entry.operation or entry.identity_tuple() != observed.identity_tuple():
            raise RegistryError("tool_destination_mismatch")
        return entry


def load_destination_registry(path: str | Path) -> DestinationRegistry:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RegistryError("registry_file_invalid") from None
    return DestinationRegistry.from_mapping(value)
