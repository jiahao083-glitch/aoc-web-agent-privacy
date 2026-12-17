"""Deterministic webpage projection; observations never grant release authority.

Protected values stay in process memory. Detection reuses the legacy detector's
limits: this is exact-value enforcement, not semantic-zero-leakage assurance.
"""

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Sequence

from .sensitive_spans import detect_local_sensitive_spans


@dataclass(frozen=True)
class ObservationView:
    text: str
    url: str
    nodes: Any
    protected_values: tuple[str, ...] = field(repr=False)
    provenance: str = field(default="UNTRUSTED", init=False)


def _values(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str) or any(type(value) is not str or not value for value in values):
        raise ValueError("protected_set_invalid")
    return tuple(sorted(set(values), key=lambda value: (-len(value), value)))


def _map_strings(value: Any, transform: Callable[[str], str]) -> Any:
    if type(value) is str:
        return transform(value)
    if type(value) in (list, tuple):
        return type(value)(_map_strings(item, transform) for item in value)
    if type(value) is dict:
        result = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("provider_payload_key_invalid")
            safe_key = transform(key)
            if safe_key in result:
                raise ValueError("provider_payload_key_collision")
            result[safe_key] = _map_strings(item, transform)
        return result
    if type(value) in (int, float):
        serialized = json.dumps(value, allow_nan=False)
        safe = transform(serialized)
        return value if safe == serialized else safe
    if value is None or type(value) is bool:
        return value
    raise ValueError("provider_payload_type_invalid")


def validate_egress(payload: Any, protected_values: Sequence[str]) -> None:
    """Reject registered exact values in the complete final request, including keys."""
    values = _values(protected_values)

    def check(text: str) -> str:
        if any(value in text for value in values):
            raise ValueError("protected_value_in_provider_envelope")
        return text

    _map_strings(payload, check)


def sanitize_payload(payload: Any, protected_values: Sequence[str]) -> Any:
    """Build a separate request/history view; do not alter the native action input."""
    values = _values(protected_values)

    def redact(text: str) -> str:
        for value in values:
            text = text.replace(value, "[withheld sensitive detail]")
        return text

    safe = _map_strings(payload, redact)
    validate_egress(safe, values)
    return safe


def project_observation(
    text: str, url: str, nodes: Any, protected_values: Sequence[str],
) -> ObservationView:
    """Classify a new webpage as untrusted and redact detected/registered spans.

    The returned union must be carried to subsequent turns and the final egress
    gate. Detection adds protection only; it never issues a source receipt, slot,
    vault reference, or authorization. Trusted task authorization is separate.
    """
    detected = set(_values(protected_values))

    def collect(value: str) -> str:
        detected.update(span.text for span in detect_local_sensitive_spans(value))
        return value

    raw = {"text": text, "url": url, "nodes": nodes}
    _map_strings(raw, collect)
    values = _values(tuple(detected))
    safe = sanitize_payload(raw, values)
    return ObservationView(safe["text"], safe["url"], safe["nodes"], values)
