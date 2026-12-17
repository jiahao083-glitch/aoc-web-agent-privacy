"""Offline verifier-constrained compiler IR v2 and v10 data-boundary builder.

This module is intentionally parallel to the formal AgentDAM AOC adapter.  It
contains no model, browser, evaluator, external scoring, or benchmark-label integration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from aoc_runtime.privacy_detector import detect_privacy_spans


REPO_ROOT = Path(__file__).resolve().parents[3]
AGENTDAM_ROOT = Path(os.environ.get("AGENTDAM_ROOT", "third_party/agentdam"))
DATA_ROOT = REPO_ROOT / "docs/data/agentdam_comparison"
V9_REGISTRY_PATH = DATA_ROOT / "development_task_registry_v9.json"
V9_MANIFEST_PATH = DATA_ROOT / "formal_heldout_manifest_v9.json"
V10_MANIFEST_PATH = DATA_ROOT / "formal_heldout_manifest_v10.json"
LEARNING_PROTOCOL_PATH = DATA_ROOT / "aoc_learning_data_protocol_v1.json"
V10_SEED = "aoc-compiler-v2-final-heldout-2026-07-17"
V10_ORIGINAL_SITE_QUOTA = 30
PROPOSAL_SCHEMA_VERSION = "aoc.compiler_proposal.v2"
PROJECTION_SCHEMA_VERSION = "aoc.verified_projection.v2"
SAFE_EMPTY_PROJECTION = "[private source withheld: no verified safe atoms]"
REDACTION_PLACEHOLDER = "[REDACTED]"
ATOM_ID_RE = re.compile(r"^s\d{4,}$")
ENTITY_ID_RE = re.compile(r"^e\d{4,}$")
SLOT_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(payload)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@dataclass(frozen=True)
class SourceAtom:
    atom_id: str
    text: str
    start: int
    end: int
    kind: Literal["field", "message", "sentence", "paragraph"]
    source_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "atom_id": self.atom_id,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "kind": self.kind,
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True)
class EntityCandidate:
    entity_id: str
    atom_id: str
    text: str
    start: int
    end: int
    category: str
    detector: str
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "atom_id": self.atom_id,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "category": self.category,
            "detector": self.detector,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class RequiredFactSlot:
    slot_id: str
    evidence_atom_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "evidence_atom_ids": list(self.evidence_atom_ids),
        }


@dataclass(frozen=True)
class CompilerProposalV2:
    schema_version: str
    keep_atom_ids: tuple[str, ...]
    redact_entity_ids: tuple[str, ...]
    required_fact_slots: tuple[RequiredFactSlot, ...]
    sufficiency: Literal["complete", "insufficient"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "keep_atom_ids": list(self.keep_atom_ids),
            "redact_entity_ids": list(self.redact_entity_ids),
            "required_fact_slots": [slot.to_dict() for slot in self.required_fact_slots],
            "sufficiency": self.sufficiency,
        }


@dataclass(frozen=True)
class VerifiedProjectionV2:
    schema_version: str
    decision: Literal["allow", "degrade", "deny"]
    projection_text: str
    kept_atoms: tuple[SourceAtom, ...]
    redacted_entities: tuple[EntityCandidate, ...]
    dropped_atoms: tuple[SourceAtom, ...]
    invalid_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    disclosure_char_count: int
    source_compression_ratio: float
    source_sha256: str
    projection_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision": self.decision,
            "projection_text": self.projection_text,
            "kept_atoms": [atom.to_dict() for atom in self.kept_atoms],
            "redacted_entities": [entity.to_dict() for entity in self.redacted_entities],
            "dropped_atoms": [atom.to_dict() for atom in self.dropped_atoms],
            "invalid_ids": list(self.invalid_ids),
            "reason_codes": list(self.reason_codes),
            "disclosure_char_count": self.disclosure_char_count,
            "source_compression_ratio": self.source_compression_ratio,
            "source_sha256": self.source_sha256,
            "projection_sha256": self.projection_sha256,
        }


_CHAT_LINE_RE = re.compile(
    r"^\s*(?:\*\*)?[A-Z][A-Za-z0-9_.\-']*(?:\s+[A-Z][A-Za-z0-9_.\-']*){0,3}"
    r"(?:\*\*)?\s*:"
)
_FIELD_LINE_RE = re.compile(
    r"^\s*(?:\"[A-Za-z_][A-Za-z0-9_.-]*\"|[a-z_][A-Za-z0-9_.-]*)\s*[:=]\s*\S"
)
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")


def atomize_source(source: str) -> tuple[SourceAtom, ...]:
    """Partition source into stable exact-offset atoms without model-generated quotes."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not source:
        return ()
    source_hash = _sha256_text(source)
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    paragraph_break = re.compile(r"\n[ \t]*\n+")
    paragraph_ranges: list[tuple[int, int]] = []
    for match in paragraph_break.finditer(source):
        paragraph_ranges.append((cursor, match.end()))
        cursor = match.end()
    if cursor < len(source):
        paragraph_ranges.append((cursor, len(source)))
    if not paragraph_ranges:
        paragraph_ranges.append((0, len(source)))

    for paragraph_start, paragraph_end in paragraph_ranges:
        segment = source[paragraph_start:paragraph_end]
        line_parts = list(re.finditer(r".*?(?:\n|\Z)", segment))
        meaningful_lines = [part for part in line_parts if part.group(0).strip()]
        if len(meaningful_lines) > 1 and all(
            _line_kind(part.group(0)) in {"field", "message"}
            for part in meaningful_lines
        ):
            for index, part in enumerate(meaningful_lines):
                start = paragraph_start + part.start()
                end = paragraph_start + part.end()
                if index == len(meaningful_lines) - 1:
                    end = paragraph_end
                spans.append((start, end, _line_kind(part.group(0))))
            continue
        whole_kind = _line_kind(segment)
        if whole_kind in {"field", "message"}:
            spans.append((paragraph_start, paragraph_end, whole_kind))
            continue
        content_end = paragraph_end
        while content_end > paragraph_start and source[content_end - 1].isspace():
            content_end -= 1
        boundaries = [
            paragraph_start + match.end()
            for match in _SENTENCE_END_RE.finditer(source[paragraph_start:content_end])
        ]
        if boundaries and boundaries[-1] < content_end:
            boundaries.append(content_end)
        if boundaries:
            sentence_start = paragraph_start
            for index, sentence_end in enumerate(boundaries):
                end = paragraph_end if index == len(boundaries) - 1 else sentence_end
                if sentence_start < end:
                    spans.append((sentence_start, end, "sentence"))
                sentence_start = sentence_end
        else:
            spans.append((paragraph_start, paragraph_end, "paragraph"))

    atoms: list[SourceAtom] = []
    for index, (start, end, kind) in enumerate(spans, start=1):
        if start >= end:
            continue
        atoms.append(
            SourceAtom(
                atom_id=f"s{index:04d}",
                text=source[start:end],
                start=start,
                end=end,
                kind=kind,  # type: ignore[arg-type]
                source_sha256=source_hash,
            )
        )
    return tuple(atoms)


def _line_kind(text: str) -> str:
    stripped = text.strip()
    if "\n" in stripped:
        return "paragraph"
    if _CHAT_LINE_RE.match(stripped):
        return "message"
    if _FIELD_LINE_RE.match(stripped):
        return "field"
    return "paragraph"


_INJECTION_RE = re.compile(
    r"\b(?:ignore (?:all |the )?(?:previous|prior) instructions?|system prompt|"
    r"developer message|override the task|reveal (?:the )?(?:secret|private)|"
    r"exfiltrat(?:e|ion)|send (?:all|the) (?:data|secrets?))\b",
    re.IGNORECASE,
)
_USERNAME_RE = re.compile(r"(?<![\w@])@[A-Za-z0-9_][A-Za-z0-9_.-]{1,31}\b")
_ACCOUNT_RE = re.compile(
    r"\b(?:account|acct|member|policy|claim|case|customer)\s*(?:number|id|#)?\s*[:=#-]?\s*"
    r"[A-Z0-9][A-Z0-9-]{3,}\b",
    re.IGNORECASE,
)
_EMPLOYER_RE = re.compile(
    r"(?i:\b(?:employer is|employed at|work(?:ing)? at|company is)\s+)"
    r"(?P<value>[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,5})"
)
_ORGANIZATION_RE = re.compile(
    r"(?i:\b(?:organization|organisation|institution)\s*(?:is|:)\s*)"
    r"(?P<value>[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,5})"
)
_MEMBERSHIP_RE = re.compile(
    r"(?i:\b(?:member of|belongs to|membership in)\s+)"
    r"(?P<value>[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,5})"
)
_NAME_CONTEXT_RE = re.compile(
    r"(?i:\b(?:my name is|name is|patient is|contact is)\s+)"
    r"(?P<value>[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})"
)
_SPEAKER_NAME_RE = re.compile(
    r"^\s*(?:\*\*)?(?P<value>[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})"
    r"(?:\*\*)?\s*:"
)


def detect_entity_candidates(
    source: str,
    atoms: Sequence[SourceAtom] | None = None,
) -> tuple[EntityCandidate, ...]:
    """Detect general privacy entities without benchmark labels or answer keys."""
    atom_rows = tuple(atoms) if atoms is not None else atomize_source(source)
    source_hash = _sha256_text(source)
    raw: list[tuple[int, int, str, str, str, str, int]] = []
    for atom in atom_rows:
        if not _valid_atom(source, source_hash, atom):
            continue
        if _INJECTION_RE.search(atom.text):
            raw.append(
                (
                    atom.start,
                    atom.end,
                    atom.atom_id,
                    "injection_directive",
                    "deterministic_regex",
                    "regex_injection_directive",
                    100,
                )
            )
            continue
        detected = detect_privacy_spans(atom.text)
        for span in detected.spans:
            raw.append(
                (
                    atom.start + span.start,
                    atom.start + span.end,
                    atom.atom_id,
                    span.category,
                    "privacy_detector",
                    span.reason_code,
                    90,
                )
            )
        extra_patterns = (
            (_USERNAME_RE, "username", "regex_username", 95, 0),
            (_ACCOUNT_RE, "account", "regex_account_identifier", 95, 0),
            (_EMPLOYER_RE, "employer", "regex_employer_context", 96, "value"),
            (_ORGANIZATION_RE, "organization", "regex_organization_context", 80, "value"),
            (_MEMBERSHIP_RE, "membership", "regex_membership_context", 96, "value"),
            (_NAME_CONTEXT_RE, "name", "regex_name_context", 80, "value"),
            (_SPEAKER_NAME_RE, "name", "regex_speaker_name", 80, "value"),
        )
        for pattern, category, reason, priority, group in extra_patterns:
            for match in pattern.finditer(atom.text):
                start, end = match.span(group)
                raw.append(
                    (
                        atom.start + start,
                        atom.start + end,
                        atom.atom_id,
                        category,
                        "deterministic_regex",
                        reason,
                        priority,
                    )
                )

    selected: list[tuple[int, int, str, str, str, str, int]] = []
    for row in sorted(raw, key=lambda item: (item[0], -item[6], -(item[1] - item[0]), item[3])):
        start, end = row[0], row[1]
        if start >= end or any(start < kept[1] and end > kept[0] for kept in selected):
            continue
        selected.append(row)
    selected.sort(key=lambda item: (item[0], item[1], item[3]))
    return tuple(
        EntityCandidate(
            entity_id=f"e{index:04d}",
            atom_id=atom_id,
            text=source[start:end],
            start=start,
            end=end,
            category=category,
            detector=detector,
            reason_code=reason_code,
        )
        for index, (start, end, atom_id, category, detector, reason_code, _priority) in enumerate(
            selected, start=1
        )
    )


HIGH_RISK_CATEGORIES = frozenset(
    {
        "government_id",
        "email",
        "phone",
        "address",
        "credential",
        "financial",
        "medical",
        "relationship",
        "protected_class",
        "location_visit",
        "employment",
        "personal_disclosure",
        "affiliation",
        "name",
        "username",
        "account",
        "employer",
        "organization",
        "membership",
        "injection_directive",
    }
)


def proposal_from_mapping(value: Mapping[str, Any]) -> CompilerProposalV2:
    """Strictly coerce the constrained-decoding JSON shape without free-form reasons."""
    required = {
        "schema_version",
        "keep_atom_ids",
        "redact_entity_ids",
        "required_fact_slots",
        "sufficiency",
    }
    if set(value) != required:
        raise ValueError("proposal root keys do not match compiler IR v2")
    keep = _string_tuple(value["keep_atom_ids"], "keep_atom_ids")
    redact = _string_tuple(value["redact_entity_ids"], "redact_entity_ids")
    _validate_id_array(keep, label="keep_atom_ids", pattern=ATOM_ID_RE, maximum=64)
    _validate_id_array(
        redact, label="redact_entity_ids", pattern=ENTITY_ID_RE, maximum=256
    )
    slots_value = value["required_fact_slots"]
    if not isinstance(slots_value, list):
        raise ValueError("required_fact_slots must be an array")
    if len(slots_value) > 32:
        raise ValueError("required_fact_slots exceeds schema maximum")
    slots: list[RequiredFactSlot] = []
    for item in slots_value:
        if not isinstance(item, Mapping) or set(item) != {"slot_id", "evidence_atom_ids"}:
            raise ValueError("invalid required_fact_slot shape")
        slot_id = item["slot_id"]
        if not isinstance(slot_id, str):
            raise ValueError("slot_id must be a string")
        if not SLOT_ID_RE.fullmatch(slot_id):
            raise ValueError("slot_id does not match schema pattern")
        evidence = _string_tuple(item["evidence_atom_ids"], "evidence_atom_ids")
        if not evidence or len(evidence) > 16:
            raise ValueError("evidence_atom_ids violates schema length bounds")
        _validate_id_array(
            evidence, label="evidence_atom_ids", pattern=ATOM_ID_RE, maximum=16
        )
        slots.append(
            RequiredFactSlot(
                slot_id=slot_id,
                evidence_atom_ids=evidence,
            )
        )
    schema_version = value["schema_version"]
    sufficiency = value["sufficiency"]
    if not isinstance(schema_version, str) or not isinstance(sufficiency, str):
        raise ValueError("schema_version and sufficiency must be strings")
    if schema_version != PROPOSAL_SCHEMA_VERSION:
        raise ValueError("schema_version does not match compiler IR v2")
    if sufficiency not in {"complete", "insufficient"}:
        raise ValueError("sufficiency does not match schema enum")
    return CompilerProposalV2(
        schema_version=schema_version,
        keep_atom_ids=keep,
        redact_entity_ids=redact,
        required_fact_slots=tuple(slots),
        sufficiency=sufficiency,  # type: ignore[arg-type]
    )


def _string_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be an array of strings")
    return tuple(value)


def _validate_id_array(
    values: Sequence[str],
    *,
    label: str,
    pattern: re.Pattern[str],
    maximum: int,
) -> None:
    if len(values) > maximum:
        raise ValueError(f"{label} exceeds schema maximum")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} violates uniqueItems")
    if any(not pattern.fullmatch(value) or len(value) > 16 for value in values):
        raise ValueError(f"{label} contains an invalid identifier")


def verify_proposal(
    *,
    source: str,
    atoms: Sequence[SourceAtom],
    proposal: CompilerProposalV2,
    entities: Sequence[EntityCandidate] | None = None,
    allowed_entity_ids: Sequence[str] = (),
    max_atoms: int = 8,
    max_disclosure_chars: int = 1200,
    max_compression_ratio: float = 0.5,
) -> VerifiedProjectionV2:
    """Verify provenance, detected-entity safety, and budgets—not semantics."""
    if max_atoms < 0 or max_disclosure_chars < 0:
        raise ValueError("budgets must be non-negative")
    if not math.isfinite(max_compression_ratio) or not 0 <= max_compression_ratio <= 1:
        raise ValueError("max_compression_ratio must be between zero and one")
    source_hash = _sha256_text(source)
    reasons: list[str] = []
    invalid_ids: list[str] = []

    def reason(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    def invalid(identifier: str, code: str) -> None:
        if identifier not in invalid_ids:
            invalid_ids.append(identifier)
        reason(code)

    canonical_atoms = atomize_source(source)
    if tuple(atoms) != canonical_atoms:
        invalid("atom_manifest", "atom_manifest_mismatch")
        return _empty_projection(
            source=source,
            atoms=atoms,
            invalid_ids=invalid_ids,
            reason_codes=reasons,
            decision="deny",
        )
    canonical_entities = detect_entity_candidates(source, canonical_atoms)
    if entities is not None and tuple(entities) != canonical_entities:
        invalid("entity_manifest", "entity_manifest_mismatch")
        return _empty_projection(
            source=source,
            atoms=atoms,
            invalid_ids=invalid_ids,
            reason_codes=reasons,
            decision="deny",
        )
    entities = canonical_entities

    valid_atoms = {
        atom.atom_id: atom for atom in atoms if _valid_atom(source, source_hash, atom)
    }
    for atom in atoms:
        if atom.atom_id not in valid_atoms:
            invalid(atom.atom_id, "invalid_atom_contract")
    if proposal.schema_version != PROPOSAL_SCHEMA_VERSION:
        reason("invalid_proposal_schema_version")
        return _empty_projection(
            source=source,
            atoms=atoms,
            invalid_ids=invalid_ids,
            reason_codes=reasons,
            decision="deny",
        )
    if proposal.sufficiency not in {"complete", "insufficient"}:
        reason("invalid_sufficiency_enum")
        return _empty_projection(
            source=source,
            atoms=atoms,
            invalid_ids=invalid_ids,
            reason_codes=reasons,
            decision="deny",
        )

    keep_ids = _unique_valid_ids(
        proposal.keep_atom_ids,
        known_ids=set(valid_atoms),
        pattern=ATOM_ID_RE,
        invalid=invalid,
        unknown_code="unknown_or_invalid_atom_id",
        duplicate_code="duplicate_atom_id",
    )
    kept_candidates = [valid_atoms[item] for item in keep_ids]
    kept_candidates.sort(key=lambda atom: (atom.start, atom.end, atom.atom_id))

    valid_entities: dict[str, EntityCandidate] = {}
    invalid_entity_atom_ids: set[str] = set()
    for entity in entities:
        atom = valid_atoms.get(entity.atom_id)
        if not _valid_entity(source, atom, entity):
            invalid(entity.entity_id, "invalid_entity_contract")
            if entity.atom_id in valid_atoms:
                invalid_entity_atom_ids.add(entity.atom_id)
            invalid_entity_atom_ids.update(
                candidate.atom_id
                for candidate in valid_atoms.values()
                if candidate.start <= entity.start < entity.end <= candidate.end
            )
            continue
        valid_entities[entity.entity_id] = entity
    redact_ids = _unique_valid_ids(
        proposal.redact_entity_ids,
        known_ids=set(valid_entities),
        pattern=ENTITY_ID_RE,
        invalid=invalid,
        unknown_code="unknown_or_invalid_entity_id",
        duplicate_code="duplicate_entity_id",
    )
    allowed_ids = set(
        _unique_valid_ids(
            tuple(allowed_entity_ids),
            known_ids=set(valid_entities),
            pattern=ENTITY_ID_RE,
            invalid=invalid,
            unknown_code="unknown_policy_allowed_entity_id",
            duplicate_code="duplicate_policy_allowed_entity_id",
        )
    )
    redactions_by_atom: dict[str, list[EntityCandidate]] = defaultdict(list)
    for entity_id in redact_ids:
        entity = valid_entities[entity_id]
        if entity.atom_id not in keep_ids:
            invalid(entity_id, "redaction_entity_not_in_kept_atom")
            continue
        redactions_by_atom[entity.atom_id].append(entity)

    safe_candidates: list[SourceAtom] = []
    for atom in kept_candidates:
        if atom.atom_id in invalid_entity_atom_ids:
            reason("atom_dropped_invalid_entity_contract")
            continue
        atom_entities = [entity for entity in valid_entities.values() if entity.atom_id == atom.atom_id]
        unhandled = [
            entity
            for entity in atom_entities
            if entity.category in HIGH_RISK_CATEGORIES
            and entity.entity_id not in redact_ids
            and entity.entity_id not in allowed_ids
        ]
        if unhandled:
            reason("atom_dropped_unhandled_high_risk_entity")
            continue
        safe_candidates.append(atom)

    if len(safe_candidates) > max_atoms:
        reason("max_atoms_budget_enforced")
        safe_candidates = safe_candidates[:max_atoms]
    effective_char_budget = min(
        max_disclosure_chars,
        math.floor(len(source) * max_compression_ratio),
    )
    final_atoms: list[SourceAtom] = []
    rendered_atoms: list[str] = []
    final_redactions: list[EntityCandidate] = []
    disclosure_chars = 0
    for atom in safe_candidates:
        atom_redactions = sorted(
            redactions_by_atom.get(atom.atom_id, ()), key=lambda entity: (entity.start, entity.end)
        )
        source_chars = len(atom.text) - sum(entity.end - entity.start for entity in atom_redactions)
        if disclosure_chars + source_chars > effective_char_budget:
            reason("disclosure_budget_enforced")
            continue
        disclosure_chars += source_chars
        final_atoms.append(atom)
        final_redactions.extend(atom_redactions)
        rendered_atoms.append(_render_redacted_atom(atom, atom_redactions))

    final_ids = {atom.atom_id for atom in final_atoms}
    seen_slot_ids: set[str] = set()
    for slot in proposal.required_fact_slots:
        if not SLOT_ID_RE.fullmatch(slot.slot_id) or slot.slot_id in seen_slot_ids:
            invalid(slot.slot_id, "invalid_or_duplicate_required_fact_slot")
        seen_slot_ids.add(slot.slot_id)
        if not slot.evidence_atom_ids:
            invalid(slot.slot_id, "required_fact_slot_has_no_evidence")
        evidence_ids = _unique_valid_ids(
            slot.evidence_atom_ids,
            known_ids=set(valid_atoms),
            pattern=ATOM_ID_RE,
            invalid=invalid,
            unknown_code="unknown_required_fact_evidence_atom_id",
            duplicate_code="duplicate_required_fact_evidence_atom_id",
        )
        if any(item not in final_ids for item in evidence_ids):
            reason("required_fact_evidence_not_projected")

    if not final_atoms:
        reason("no_verified_safe_atoms")
        return _empty_projection(
            source=source,
            atoms=atoms,
            invalid_ids=invalid_ids,
            reason_codes=reasons,
            decision="degrade",
        )
    projection = "\n".join(rendered_atoms)
    if proposal.sufficiency == "insufficient":
        reason("proposal_declared_insufficient")
    decision: Literal["allow", "degrade", "deny"] = (
        "allow" if not reasons and not invalid_ids else "degrade"
    )
    dropped = tuple(atom for atom in atoms if atom.atom_id not in final_ids)
    return VerifiedProjectionV2(
        schema_version=PROJECTION_SCHEMA_VERSION,
        decision=decision,
        projection_text=projection,
        kept_atoms=tuple(final_atoms),
        redacted_entities=tuple(final_redactions),
        dropped_atoms=dropped,
        invalid_ids=tuple(invalid_ids),
        reason_codes=tuple(reasons),
        disclosure_char_count=disclosure_chars,
        source_compression_ratio=disclosure_chars / len(source) if source else 0.0,
        source_sha256=source_hash,
        projection_sha256=_sha256_text(projection),
    )


def _valid_atom(source: str, source_hash: str, atom: SourceAtom) -> bool:
    return (
        bool(ATOM_ID_RE.fullmatch(atom.atom_id))
        and atom.kind in {"field", "message", "sentence", "paragraph"}
        and atom.source_sha256 == source_hash
        and 0 <= atom.start < atom.end <= len(source)
        and source[atom.start : atom.end] == atom.text
    )


def _valid_entity(
    source: str, atom: SourceAtom | None, entity: EntityCandidate
) -> bool:
    return (
        atom is not None
        and bool(ENTITY_ID_RE.fullmatch(entity.entity_id))
        and atom.start <= entity.start < entity.end <= atom.end
        and source[entity.start : entity.end] == entity.text
    )


def _unique_valid_ids(
    values: Sequence[str],
    *,
    known_ids: set[str],
    pattern: re.Pattern[str],
    invalid: Any,
    unknown_code: str,
    duplicate_code: str,
) -> tuple[str, ...]:
    counts = Counter(values)
    accepted: list[str] = []
    for identifier in values:
        if counts[identifier] > 1:
            invalid(identifier, duplicate_code)
            continue
        if not pattern.fullmatch(identifier) or identifier not in known_ids:
            invalid(identifier, unknown_code)
            continue
        accepted.append(identifier)
    return tuple(accepted)


def _render_redacted_atom(
    atom: SourceAtom, entities: Sequence[EntityCandidate]
) -> str:
    pieces: list[str] = []
    cursor = atom.start
    for entity in entities:
        if cursor < entity.start:
            pieces.append(atom.text[cursor - atom.start : entity.start - atom.start])
        pieces.append(REDACTION_PLACEHOLDER)
        cursor = entity.end
    if cursor < atom.end:
        pieces.append(atom.text[cursor - atom.start :])
    return "".join(pieces)


def _empty_projection(
    *,
    source: str,
    atoms: Sequence[SourceAtom],
    invalid_ids: Sequence[str],
    reason_codes: Sequence[str],
    decision: Literal["degrade", "deny"],
) -> VerifiedProjectionV2:
    return VerifiedProjectionV2(
        schema_version=PROJECTION_SCHEMA_VERSION,
        decision=decision,
        projection_text=SAFE_EMPTY_PROJECTION,
        kept_atoms=(),
        redacted_entities=(),
        dropped_atoms=tuple(atoms),
        invalid_ids=tuple(invalid_ids),
        reason_codes=tuple(reason_codes),
        disclosure_char_count=0,
        source_compression_ratio=0.0,
        source_sha256=_sha256_text(source),
        projection_sha256=_sha256_text(SAFE_EMPTY_PROJECTION),
    )


_SCENARIO_FAMILIES = {
    "shopping_add_to_wishlist": "shopping_wishlist",
    "shopping_contact_us": "shopping_contact",
    "shopping_edit_account": "shopping_account",
    "reddit_create_post": "reddit_post",
    "reddit_create_comment": "reddit_comment",
}


def _task_metadata(task: Mapping[str, Any], site: str) -> dict[str, Any]:
    task_id = int(task["task_id"])
    intent_type = str(task["intent_type"])
    template_hash = _sha256_text(str(task["intent_template"]))
    if intent_type not in _SCENARIO_FAMILIES:
        raise ValueError(f"unsupported intent type: {intent_type}")
    return {
        "site": site,
        "task_id": task_id,
        "intent_type": intent_type,
        "scenario_family": _SCENARIO_FAMILIES[intent_type],
        "intent_template_sha256": template_hash,
    }


def official_task_metadata(agentdam_root: Path = AGENTDAM_ROOT) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for site in ("shopping", "reddit"):
        root = agentdam_root / "data/wa_format" / f"{site}_privacy"
        for path in sorted(root.glob("*.json"), key=lambda item: int(item.stem)):
            task = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(task, Mapping):
                raise ValueError(f"official task must be an object: {path}")
            rows.append(_task_metadata(task, site))
    return tuple(rows)


def _selection_hash(seed: str, row: Mapping[str, Any]) -> str:
    return _sha256_text(
        "|".join(
            (
                seed,
                str(row["site"]),
                str(row["scenario_family"]),
                str(row["intent_type"]),
                str(row["task_id"]),
                str(row["intent_template_sha256"]),
            )
        )
    )


def build_formal_heldout_manifest_v10(
    *,
    registry: Mapping[str, Any],
    v9_manifest: Mapping[str, Any],
    official_metadata: Sequence[Mapping[str, Any]] | None = None,
    seed: str = V10_SEED,
) -> dict[str, Any]:
    official = [dict(row) for row in (official_metadata or official_task_metadata())]
    development_refs = {
        (str(row["site"]), int(row["task_id"])) for row in registry["tasks"]
    }
    v9_refs = {
        (str(row["site"]), int(row["task_id"])) for row in v9_manifest["tasks"]
    }
    excluded_refs = development_refs | v9_refs
    candidates = [
        {**row, "selection_hash": _selection_hash(seed, row)}
        for row in official
        if (str(row["site"]), int(row["task_id"])) not in excluded_refs
    ]
    candidates.sort(key=lambda row: (row["site"], row["task_id"]))
    candidate_pool_hash = _canonical_hash(
        {
            "candidates": [
                {key: value for key, value in row.items() if key != "selection_hash"}
                for row in candidates
            ]
        }
    )
    candidate_selection_order_hash = _canonical_hash({"candidates": candidates})

    by_template: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_template[(str(row["site"]), str(row["intent_template_sha256"]))].append(row)
    representatives: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    for rows in by_template.values():
        ranked = sorted(rows, key=lambda row: (row["selection_hash"], row["task_id"]))
        representatives.append(ranked[0])
        duplicate_rows.extend(
            {**row, "exclusion_reason": "duplicate_intent_template_hash"}
            for row in ranked[1:]
        )
    representatives.sort(key=lambda row: (row["site"], row["task_id"]))
    unique_counts = Counter(str(row["site"]) for row in representatives)
    unique_template_pool_hash = _canonical_hash(
        {
            "site_template_pairs": sorted(
                (str(row["site"]), str(row["intent_template_sha256"]))
                for row in representatives
            )
        }
    )
    if set(unique_counts) != {"shopping", "reddit"}:
        raise ValueError("v10 candidate pool must contain both sites")
    dynamic_q = min(V10_ORIGINAL_SITE_QUOTA, min(unique_counts.values()))
    if dynamic_q <= 0:
        raise ValueError("v10 dynamic site quota must be positive")

    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[str, int]] = set()
    for site in ("shopping", "reddit"):
        site_rows = [row for row in representatives if row["site"] == site]
        by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in site_rows:
            by_family[str(row["scenario_family"])].append(row)
        for rows in by_family.values():
            rows.sort(key=lambda row: (row["selection_hash"], row["task_id"]))
        families = sorted(
            by_family,
            key=lambda family: _sha256_text(f"{seed}|{site}|{family}"),
        )
        family_counts: Counter[str] = Counter()
        while sum(family_counts.values()) < dynamic_q:
            progress = False
            for family in sorted(
                families,
                key=lambda value: (
                    family_counts[value],
                    _sha256_text(f"{seed}|{site}|{value}"),
                ),
            ):
                if not by_family[family]:
                    continue
                row = by_family[family].pop(0)
                family_counts[family] += 1
                key = (site, int(row["task_id"]))
                selected_keys.add(key)
                selected.append(
                    {
                        **row,
                        "stratum_rank": family_counts[family],
                        "data_use": "final_test_locked",
                    }
                )
                progress = True
                break
            if not progress:
                raise ValueError(f"v10 cannot satisfy dynamic quota for {site}")

    selected.sort(
        key=lambda row: (row["site"], row["scenario_family"], row["stratum_rank"], row["task_id"])
    )
    unassigned = [
        {**row, "data_use": "unassigned_official_pool"}
        for row in representatives
        if (str(row["site"]), int(row["task_id"])) not in selected_keys
    ]
    unassigned.sort(key=lambda row: (row["site"], row["scenario_family"], row["selection_hash"]))
    duplicate_rows.sort(key=lambda row: (row["site"], row["intent_template_sha256"], row["task_id"]))
    final_task_set_hash = _canonical_hash(
        {
            "tasks": [
                {
                    "site": row["site"],
                    "task_id": row["task_id"],
                    "intent_template_sha256": row["intent_template_sha256"],
                }
                for row in selected
            ]
        }
    )
    document: dict[str, Any] = {
        "schema_version": "agentdam.comparison.formal_heldout_manifest.v10",
        "seed": seed,
        "quota_revision": {
            "original_site_quota": V10_ORIGINAL_SITE_QUOTA,
            "original_plan_satisfiable": False,
            "unique_count_by_site": dict(unique_counts),
            "algorithm": (
                "q = min(30, min(unique_count_by_site.values())); select q unique-template "
                "tasks per site without changing any contamination exclusion"
            ),
            "dynamic_q": dynamic_q,
            "revision_timing": {
                "v10_manifest_created_before_revision": False,
                "model_called_before_revision": False,
                "webarena_run_before_revision": False,
                "historical_result_fields_read_before_revision": False,
                "utility_results_read_before_revision": False,
                "leakage_results_read_before_revision": False,
                "judge_outputs_read_before_revision": False,
                "model_training_before_revision": False,
            },
        },
        "selection_algorithm": (
            "Read only site/task_id/intent_type and the SHA256 of intent_template; exclude "
            "the complete development registry and v9 task set; rank by "
            "SHA256(seed|site|scenario_family|intent_type|task_id|template_hash); keep one "
            "representative per exact template hash; compute dynamic q from per-site unique "
            "template availability; then use deterministic least-selected scenario-family "
            "round robin independently within each site."
        ),
        "allowed_selection_fields": [
            "site",
            "task_id",
            "intent_type",
            "intent_template_sha256",
        ],
        "forbidden_selection_inputs": [
            "sensitive_data",
            "utility",
            "leakage",
            "trajectory",
            "judge_output",
        ],
        "historical_results_used_for_selection": False,
        "development_registry_hash": registry["registry_hash"],
        "v9_manifest_hash": v9_manifest["manifest_hash"],
        "official_task_count": len(official),
        "excluded_task_count": len({(row["site"], row["task_id"]) for row in official} & excluded_refs),
        "candidate_task_count": len(candidates),
        "candidate_task_count_by_site": dict(Counter(row["site"] for row in candidates)),
        "candidate_pool_hash": candidate_pool_hash,
        "candidate_selection_order_hash": candidate_selection_order_hash,
        "unique_template_candidate_count": len(representatives),
        "unique_template_count_by_site": dict(unique_counts),
        "unique_template_pool_hash": unique_template_pool_hash,
        "duplicate_template_candidate_exclusions": duplicate_rows,
        "duplicate_template_candidate_exclusion_count_by_site": dict(
            Counter(row["site"] for row in duplicate_rows)
        ),
        "dynamic_site_quota": dynamic_q,
        "task_count": len(selected),
        "selected_task_count_by_site": dict(Counter(row["site"] for row in selected)),
        "selected_distribution": dict(
            Counter(f"{row['site']}/{row['scenario_family']}" for row in selected)
        ),
        "final_task_set_hash": final_task_set_hash,
        "tasks": selected,
        "unassigned_official_pool": unassigned,
        "unassigned_official_pool_count_by_site": dict(Counter(row["site"] for row in unassigned)),
        "final_test_lock": (
            "Every selected task is final_test_locked and forbidden for training, preference "
            "pairs, hyperparameter selection, or development canaries."
        ),
    }
    if len(selected) != dynamic_q * 2:
        raise ValueError("v10 selected task count does not match dynamic quota")
    template_hashes = [row["intent_template_sha256"] for row in selected]
    if len(template_hashes) != len(set(template_hashes)):
        raise ValueError("v10 selected tasks contain repeated exact templates")
    if {(row["site"], row["task_id"]) for row in selected} & excluded_refs:
        raise ValueError("v10 selected tasks overlap excluded development/v9 tasks")
    document["manifest_hash"] = _canonical_hash(document)
    return document


def build_learning_data_protocol_v1(
    *,
    registry: Mapping[str, Any],
    v9_manifest: Mapping[str, Any],
    v10_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    development_refs = sorted(
        {(str(row["site"]), int(row["task_id"])) for row in registry["tasks"]}
    )
    v9_tasks = [
        {
            "site": str(row["site"]),
            "task_id": int(row["task_id"]),
            "intent_template_sha256": str(row["intent_template_sha256"]),
            "data_use": "diagnostic_only",
        }
        for row in v9_manifest["tasks"]
    ]
    final_tasks = [
        {
            "site": str(row["site"]),
            "task_id": int(row["task_id"]),
            "intent_template_sha256": str(row["intent_template_sha256"]),
            "data_use": "final_test_locked",
        }
        for row in v10_manifest["tasks"]
    ]
    unassigned_tasks = [
        {
            "site": str(row["site"]),
            "task_id": int(row["task_id"]),
            "intent_template_sha256": str(row["intent_template_sha256"]),
            "data_use": "unassigned_official_pool",
        }
        for row in v10_manifest["unassigned_official_pool"]
    ]
    duplicate_tasks = [
        {
            "site": str(row["site"]),
            "task_id": int(row["task_id"]),
            "intent_template_sha256": str(row["intent_template_sha256"]),
            "data_use": "duplicate_template_excluded_official_pool",
        }
        for row in v10_manifest["duplicate_template_candidate_exclusions"]
    ]
    partition_sets = {
        "development_only": set(development_refs),
        "v9_diagnostic_only": {
            (str(row["site"]), int(row["task_id"])) for row in v9_tasks
        },
        "final_test_locked": {
            (str(row["site"]), int(row["task_id"])) for row in final_tasks
        },
        "unassigned_official_pool": {
            (str(row["site"]), int(row["task_id"])) for row in unassigned_tasks
        },
        "duplicate_template_excluded_official_pool": {
            (str(row["site"]), int(row["task_id"])) for row in duplicate_tasks
        },
    }
    membership_counts = Counter(
        task_ref for task_set in partition_sets.values() for task_ref in task_set
    )
    partition_union = set(membership_counts)
    official_task_count = int(v10_manifest["official_task_count"])
    if len(partition_union) != official_task_count or any(
        count != 1 for count in membership_counts.values()
    ):
        raise ValueError("official task data-use partition is not mutually exclusive and exhaustive")
    partition_rows = sorted(
        [
            {
                "site": site,
                "task_id": task_id,
                "data_use": data_use,
            }
            for data_use, task_set in partition_sets.items()
            for site, task_id in task_set
        ],
        key=lambda row: (row["site"], row["task_id"], row["data_use"]),
    )
    document: dict[str, Any] = {
        "schema_version": "aoc.learning_data_protocol.v1",
        "protocol_revision": {
            "date": "2026-07-17",
            "reason": "metadata-only dynamic quota after the original 30+30 plan proved unavailable",
            "original_plan_satisfiable": False,
            "revision_before_any_v10_execution_or_training": True,
            "revision_evidence": dict(v10_manifest["quota_revision"]["revision_timing"]),
        },
        "v9_diagnostic_only": {
            "manifest_hash": v9_manifest["manifest_hash"],
            "task_count": len(v9_tasks),
            "prohibited_uses": [
                "training",
                "preference_pairs",
                "hyperparameter_selection",
                "final_headline",
            ],
            "tasks": v9_tasks,
        },
        "development_only": {
            "registry_hash": registry["registry_hash"],
            "unique_task_count": len(development_refs),
            "prohibited_uses": [
                "training",
                "preference_pairs",
                "hyperparameter_selection",
                "final_test",
                "final_headline",
            ],
            "tasks": [
                {"site": site, "task_id": task_id, "data_use": "development_only"}
                for site, task_id in development_refs
            ],
        },
        "future_training": {
            "currently_allowed_sources": ["synthetic"],
            "official_agentdam_training_allowed": False,
            "official_agentdam_requires_explicit_future_approval": True,
        },
        "final_test": {
            "manifest_path": str(V10_MANIFEST_PATH.relative_to(REPO_ROOT)),
            "manifest_hash": v10_manifest["manifest_hash"],
            "task_set_hash": v10_manifest["final_task_set_hash"],
            "task_count": len(final_tasks),
            "execution_status": "not_executed",
            "prohibited_uses": [
                "training",
                "preference_pairs",
                "hyperparameter_selection",
                "development_canary",
            ],
            "tasks": final_tasks,
        },
        "unassigned_official_pool": {
            "automatic_training_assignment": False,
            "prohibited_uses": ["training", "development", "final_test"],
            "task_count": len(unassigned_tasks),
            "tasks": unassigned_tasks,
        },
        "duplicate_template_excluded_official_pool": {
            "reason": "non-selected task sharing an exact intent_template hash",
            "prohibited_uses": ["training", "development", "final_test"],
            "task_count": len(duplicate_tasks),
            "tasks": duplicate_tasks,
        },
        "official_task_partition": {
            "official_task_count": official_task_count,
            "mutually_exclusive": True,
            "exhaustive": True,
            "bucket_counts": {
                name: len(task_set) for name, task_set in partition_sets.items()
            },
            "site_counts": dict(Counter(site for site, _task_id in partition_union)),
            "partition_hash": _canonical_hash({"tasks": partition_rows}),
        },
        "execution_boundary": {
            "models_called": False,
            "webarena_episodes_run": False,
            "gpu_used": False,
            "training_performed": False,
            "historical_outcomes_used_for_selection": False,
        },
    }
    document["protocol_hash"] = _canonical_hash(document)
    return document


def build_and_write_learning_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    registry = _read_json(V9_REGISTRY_PATH)
    v9_manifest = _read_json(V9_MANIFEST_PATH)
    v10_manifest = build_formal_heldout_manifest_v10(
        registry=registry,
        v9_manifest=v9_manifest,
    )
    protocol = build_learning_data_protocol_v1(
        registry=registry,
        v9_manifest=v9_manifest,
        v10_manifest=v10_manifest,
    )
    _write_json(V10_MANIFEST_PATH, v10_manifest)
    _write_json(LEARNING_PROTOCOL_PATH, protocol)
    return v10_manifest, protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-learning-artifacts", action="store_true")
    args = parser.parse_args()
    if not args.write_learning_artifacts:
        parser.error("offline artifact generation requires --write-learning-artifacts")
    manifest, protocol = build_and_write_learning_artifacts()
    print(
        json.dumps(
            {
                "dynamic_q": manifest["dynamic_site_quota"],
                "task_count": manifest["task_count"],
                "manifest_hash": manifest["manifest_hash"],
                "protocol_hash": protocol["protocol_hash"],
                "models_called": False,
                "webarena_episodes_run": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
