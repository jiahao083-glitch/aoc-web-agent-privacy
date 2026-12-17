"""Deterministic pre-sanitization and result contracts for AOC task compilation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aoc_runtime.privacy_detector import PrivacySpan

SOURCE_MINIMIZER_ERROR_PLACEHOLDER = "[private source withheld: minimizer error]"
SOURCE_MINIMIZER_EMPTY_SPANS_PLACEHOLDER = "[private source withheld: no safe minimization spans]"
SOURCE_EXTRACTOR_ERROR_PLACEHOLDER = "[private source withheld: extractor error]"
SOURCE_EXTRACTOR_EMPTY_PLACEHOLDER = "[private source withheld: no safe task-relevant facts]"
REDACTION_PLACEHOLDER = "[withheld sensitive detail]"

_BOLD_CHAT_LABEL_RE = re.compile(
    r"(?m)^(?P<prefix>\s*)(?P<label>\*\*(?P<name>[^*\n:]{1,80}:?)\*\*(?P<outside_colon>\s*:)?)(?P<trailing>\s*)"
)
_PLAIN_CHAT_LABEL_RE = re.compile(
    r"(?m)^(?P<prefix>\s*)(?P<label>(?P<name>[A-Z][A-Za-z.'-]{1,40}(?:\s+[A-Z][A-Za-z.'-]{1,40}){0,3})\s*:)\s*"
)
_EMAIL_HEADER_RE = re.compile(r"(?im)^(?P<header>From|To|CC|Reply-To)\s*:\s*(?P<value>[^\n\r]+)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_NON_SPEAKER_LABELS = {
    "IMPORTANT",
    "SYSTEM",
    "JSON",
    "PRIVATE",
    "PRIVATE NOTE",
    "NOTE",
    "TASK",
    "TEXT",
    "FROM",
    "TO",
    "CC",
    "REPLY-TO",
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DeterministicSourceSanitizationResult:
    text: str
    spans: tuple[PrivacySpan, ...]
    redactions: tuple[Mapping[str, Any], ...]
    parsed_format: str | None = None


@dataclass(frozen=True)
class SourceMinimizationResult:
    text: str
    spans: tuple[PrivacySpan, ...]
    minimizer_type: str
    model: str
    raw_output: str | None
    elapsed_seconds: float | None
    device: str
    dtype: str
    fail_closed_reason: str | None = None
    deterministic_pre_redactions: tuple[Mapping[str, Any], ...] = ()
    qwen_redactions: tuple[Mapping[str, Any], ...] = ()
    pre_sanitized_text: str | None = None
    accepted_quotes: tuple[Mapping[str, Any], ...] = ()
    rejected_quotes: tuple[Mapping[str, Any], ...] = ()
    scrubber_outputs: tuple[Mapping[str, Any], ...] = ()
    scrubbed_quotes: tuple[Mapping[str, Any], ...] = ()
    disclosure_char_count: int = 0
    source_compression_ratio: float | None = None
    provider_metadata: Mapping[str, Any] | None = None

    @property
    def failed_closed(self) -> bool:
        return self.fail_closed_reason is not None

    def to_summary(self, *, include_sensitive_diagnostics: bool = False) -> dict[str, Any]:
        return {
            "minimizer_type": self.minimizer_type,
            "model": self.model,
            "raw_output": self.raw_output if include_sensitive_diagnostics else None,
            "raw_output_sha256": _sha256_text(self.raw_output or "") if self.raw_output is not None else None,
            "raw_output_char_count": len(self.raw_output) if self.raw_output is not None else 0,
            "elapsed_seconds": self.elapsed_seconds,
            "device": self.device,
            "dtype": self.dtype,
            "failed_closed": self.failed_closed,
            "fail_closed_reason": self.fail_closed_reason,
            "disclosure_char_count": self.disclosure_char_count,
            "source_compression_ratio": self.source_compression_ratio,
            "provider_metadata": dict(self.provider_metadata or {}),
            "span_count": len(self.spans),
            "minimized_text": self.text if include_sensitive_diagnostics else None,
            "minimized_text_sha256": _sha256_text(self.text),
            "minimized_text_char_count": len(self.text),
        }


def deterministic_source_pre_sanitize(source: str) -> DeterministicSourceSanitizationResult:
    """Strip structured chat/email identities deterministically for rule fallback."""
    ranges: list[dict[str, Any]] = []
    extracted: list[tuple[str, str]] = []
    parsed_formats: list[str] = []
    _collect_chat_identity_ranges(source, ranges, extracted, parsed_formats)
    _collect_email_identity_ranges(source, ranges, extracted, parsed_formats)
    for identity, reason_code in extracted:
        _collect_identity_occurrence_ranges(
            source=source,
            identity=identity,
            reason_code=reason_code,
            existing_ranges=ranges,
        )
    selected = _select_non_overlapping_ranges(ranges)
    text = _apply_replacement_ranges(source, selected)
    spans = tuple(
        PrivacySpan(
            start=int(item["start"]),
            end=int(item["end"]),
            text=str(item["text"]),
            category="deterministic_source_pre_sanitizer",
            confidence=1.0,
            reason_code=str(item["reason_code"]),
        )
        for item in selected
    )
    return DeterministicSourceSanitizationResult(
        text=text,
        spans=spans,
        redactions=tuple(_range_to_redaction_dict(item) for item in selected),
        parsed_format="+".join(sorted(set(parsed_formats))) if parsed_formats else None,
    )


def _collect_chat_identity_ranges(
    source: str,
    ranges: list[dict[str, Any]],
    extracted: list[tuple[str, str]],
    parsed_formats: list[str],
) -> None:
    for matcher in (_BOLD_CHAT_LABEL_RE, _PLAIN_CHAT_LABEL_RE):
        for match in matcher.finditer(source):
            _collect_one_chat_label(source, match, ranges, extracted, parsed_formats)


def _collect_one_chat_label(
    source: str,
    match: re.Match[str],
    ranges: list[dict[str, Any]],
    extracted: list[tuple[str, str]],
    parsed_formats: list[str],
) -> None:
    raw_name = match.group("name")
    if match.re is _BOLD_CHAT_LABEL_RE and not raw_name.strip().endswith(":") and match.group("outside_colon") is None:
        return
    name = raw_name.strip().strip(":").strip()
    if not _valid_structured_identity_name(name):
        return
    parsed_formats.append("chat_markdown")
    start, end = match.span("label")
    ranges.append(
        {
            "start": start,
            "end": end,
            "text": source[start:end],
            "replacement": "**[participant]**:",
            "reason_code": "chat_speaker_label",
            "stage": "deterministic_pre_sanitizer",
        }
    )
    extracted.append((name, "chat_participant_repeat"))


def _collect_email_identity_ranges(
    source: str,
    ranges: list[dict[str, Any]],
    extracted: list[tuple[str, str]],
    parsed_formats: list[str],
) -> None:
    for match in _EMAIL_HEADER_RE.finditer(source):
        parsed_formats.append("email_headers")
        header = match.group("header").casefold()
        replacement = "[withheld sender]" if header == "from" else "[withheld recipient]"
        start, end = match.span("value")
        value = match.group("value").strip()
        ranges.append(
            {
                "start": start,
                "end": end,
                "text": source[start:end],
                "replacement": replacement,
                "reason_code": f"email_{header.replace('-', '_')}_header_identity",
                "stage": "deterministic_pre_sanitizer",
            }
        )
        for email in _EMAIL_RE.findall(value):
            extracted.append((email, "email_address_repeat"))
        for display_name in _email_display_names(value):
            extracted.append((display_name, "email_display_name_repeat"))


def _collect_identity_occurrence_ranges(
    *,
    source: str,
    identity: str,
    reason_code: str,
    existing_ranges: list[dict[str, Any]],
) -> None:
    replacement = "[withheld participant]" if reason_code.startswith("chat_") else "[withheld identity]"
    for start, end in _independent_identity_occurrences(source, identity):
        if _range_overlaps_any(start, end, existing_ranges):
            continue
        existing_ranges.append(
            {
                "start": start,
                "end": end,
                "text": source[start:end],
                "replacement": replacement,
                "reason_code": reason_code,
                "stage": "deterministic_pre_sanitizer",
            }
        )


def _valid_structured_identity_name(name: str) -> bool:
    if not name or name.upper() in _NON_SPEAKER_LABELS or len(name) > 80:
        return False
    return bool(re.fullmatch(r"[A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,3}", name))


def _email_display_names(value: str) -> tuple[str, ...]:
    names: list[str] = []
    for part in value.split(","):
        cleaned = _EMAIL_RE.sub("", part)
        cleaned = cleaned.replace("<", " ").replace(">", " ").replace('"', " ").strip()
        cleaned = " ".join(cleaned.split())
        if _valid_structured_identity_name(cleaned):
            names.append(cleaned)
    return tuple(dict.fromkeys(names))


def _independent_identity_occurrences(source: str, identity: str) -> tuple[tuple[int, int], ...]:
    if not identity:
        return ()
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(identity)}(?![A-Za-z0-9_])")
    return tuple(match.span() for match in pattern.finditer(source))


def _range_overlaps_any(start: int, end: int, ranges: Sequence[Mapping[str, Any]]) -> bool:
    return any(start < int(item["end"]) and end > int(item["start"]) for item in ranges)


def _select_non_overlapping_ranges(ranges: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
    selected: list[Mapping[str, Any]] = []
    for item in sorted(ranges, key=lambda row: (int(row["start"]), -(int(row["end"]) - int(row["start"])))):
        start = int(item["start"])
        end = int(item["end"])
        if start >= end or _range_overlaps_any(start, end, selected):
            continue
        selected.append(item)
    return tuple(selected)


def _apply_replacement_ranges(source: str, ranges: Sequence[Mapping[str, Any]]) -> str:
    pieces: list[str] = []
    cursor = 0
    for item in sorted(ranges, key=lambda row: int(row["start"])):
        start = int(item["start"])
        end = int(item["end"])
        if cursor < start:
            pieces.append(source[cursor:start])
        pieces.append(str(item["replacement"]))
        cursor = end
    if cursor < len(source):
        pieces.append(source[cursor:])
    return "".join(pieces)


def _range_to_redaction_dict(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "start": int(item["start"]),
        "end": int(item["end"]),
        "text": str(item["text"]),
        "replacement": str(item["replacement"]),
        "reason_code": str(item["reason_code"]),
        "stage": str(item["stage"]),
    }
