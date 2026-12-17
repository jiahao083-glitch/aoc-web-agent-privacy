"""Legacy necessary-fact selection and explicitly enabled rule fallback; no execution authority.

References are local data selectors. Only a separate trusted source/destination
contract and durable transaction may authorize their execution.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field

from aoc_runtime.training.sft_reader import (
    AOCSFTCompilerReader, AOC_SFT_READER_MODEL,
)
from aoc_runtime.core.compiler_ir import (
    CompilerProposalV2, atomize_source, detect_entity_candidates,
    proposal_from_mapping, _valid_atom, _valid_entity,
)
from aoc_runtime.core.atom_routing import (
    ClassifiedAtom, Route, classify_atoms, _LOCAL_WRITE_CATEGORIES,
)

from .sensitive_spans import detect_local_sensitive_spans


class LegacyCompileError(ValueError):
    """Fixed, content-free local compiler failure."""


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LegacyCompileError('legacy_duplicate_json_key')
        result[key] = value
    return result


def _nonfinite(value):
    raise LegacyCompileError('legacy_nonfinite_json')


class LegacyTaskReader(AOCSFTCompilerReader):
    """Original messages/parser/verifier with a strict completion boundary."""

    def __init__(self, *, completion=None, **kwargs):
        super().__init__(completion=completion, **kwargs)
        transport = self._completion

        def guarded(messages):
            response = transport(messages)
            if not isinstance(response, Mapping):
                raise LegacyCompileError('legacy_response_invalid')
            if response.get('model') != AOC_SFT_READER_MODEL:
                raise LegacyCompileError('legacy_response_model_invalid')
            choices = response.get('choices')
            if not isinstance(choices, list) or len(choices) != 1:
                raise LegacyCompileError('legacy_response_invalid')
            choice = choices[0]
            if not isinstance(choice, Mapping) or choice.get('finish_reason') != 'stop':
                raise LegacyCompileError('legacy_completion_not_stopped')
            message = choice.get('message')
            content = message.get('content') if isinstance(message, Mapping) else None
            if not isinstance(content, str):
                raise LegacyCompileError('legacy_response_invalid')
            try:
                parsed = json.loads(content, object_pairs_hook=_object, parse_constant=_nonfinite)
            except json.JSONDecodeError:
                raise LegacyCompileError('legacy_json_invalid') from None
            if not isinstance(parsed, dict):
                raise LegacyCompileError('legacy_json_invalid')
            return response

        self._completion = guarded


@dataclass(frozen=True)
class TaskReference:
    reference_id: str
    entity_id: str
    category: str
    start: int
    end: int
    value: str = field(repr=False)


@dataclass(frozen=True)
class CompiledTask:
    projection_text: str = field(repr=False)
    references: tuple[TaskReference, ...]
    protected_values: tuple[str, ...] = field(repr=False)
    classified_atoms: tuple[ClassifiedAtom, ...]
    source_sha256: str
    objective_sha256: str
    proposal: CompilerProposalV2 | None = field(repr=False)
    local_only_fact_count: int = 0


def _sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _validate_selection(proposal, source, atoms):
    """Task selection contract, not the generic remote-projection contract.

    Redaction IDs must identify source entities but need not belong to keep.
    Rendering masks all local sensitive spans independently of model redactions.
    """
    try:
        canonical = proposal_from_mapping(proposal.to_dict())
    except (TypeError, ValueError, AttributeError):
        raise LegacyCompileError('legacy_proposal_invalid') from None
    atom_by_id = {atom.atom_id: atom for atom in atoms}
    entities = detect_entity_candidates(source, atoms)
    if (any(not _valid_atom(source, _sha(source), atom) for atom in atoms)
            or any(not _valid_entity(source, atom_by_id.get(entity.atom_id), entity) for entity in entities)):
        raise LegacyCompileError('legacy_proposal_invalid')
    slot_ids = [slot.slot_id for slot in canonical.required_fact_slots]
    evidence = {atom_id for slot in canonical.required_fact_slots for atom_id in slot.evidence_atom_ids}
    if (not set(canonical.keep_atom_ids) <= atom_by_id.keys()
            or not evidence <= atom_by_id.keys()
            or not set(canonical.redact_entity_ids) <= {entity.entity_id for entity in entities}
            or len(slot_ids) != len(set(slot_ids))):
        raise LegacyCompileError('legacy_proposal_invalid')
    if not canonical.required_fact_slots:
        raise LegacyCompileError('legacy_required_facts_missing')
    return canonical



def _public_task_anchors(objective, protected_values):
    """Only reuse text already independently present in the task objective.

    This is not semantic declassification of source clauses. Source labels,
    punctuation and absence of a sensitive keyword never establish publicity.
    Detection and the registered-value gate may only remove candidates.
    """
    entities = detect_local_sensitive_spans(objective)
    anchors = []
    for atom in atomize_source(objective):
        if any(e.start < atom.end and atom.start < e.end for e in entities):
            continue
        text = atom.text.strip().rstrip('.!?').rstrip()
        if (not text or '[' in text or ']' in text
                or any(value in text for value in protected_values)):
            continue
        if text not in anchors:
            anchors.append(text)
    return tuple(anchors)


def _render(proposal, objective, source, reference_ids=None):
    atoms = atomize_source(source)
    canonical = _validate_selection(proposal, source, atoms)
    entities = detect_local_sensitive_spans(source, atoms)
    rows = classify_atoms(source, canonical, atoms=atoms, entities=entities)
    required = {row.atom_id for row in rows if row.route in (Route.REQUIRED_PUBLIC, Route.REQUIRED_SENSITIVE)}
    local_only = {e.atom_id for e in entities
                  if e.atom_id in required and e.category not in _LOCAL_WRITE_CATEGORIES}
    protected_values = tuple(dict.fromkeys(
        [e.text for e in entities]
        + [text for atom in atoms if atom.atom_id in local_only
           for text in (atom.text, atom.text.strip())]))
    public_anchors = _public_task_anchors(objective, protected_values)
    references = []
    disclosed = []
    for atom in atoms:
        if atom.atom_id not in required:
            continue
        replacements = []
        local_scalars = []
        for entity in sorted((e for e in entities if e.atom_id == atom.atom_id),
                             key=lambda e: e.start, reverse=True):
            if entity.category not in _LOCAL_WRITE_CATEGORIES:
                continue  # This atom's narrative is held locally below.
            if reference_ids is None:
                identifier = '<AOC_REF_' + secrets.token_hex(16) + '>'
            else:
                identifier = reference_ids.get(entity.entity_id)
                if not isinstance(identifier, str) or re.fullmatch(r'<AOC_REF_[0-9a-f]{32}>', identifier) is None:
                    raise LegacyCompileError('legacy_reference_invalid')
            references.append(TaskReference(identifier, entity.entity_id, entity.category,
                                            entity.start, entity.end, entity.text))
            local_scalars.append((entity.start, entity.category + ': ' + identifier))
            start, end = entity.start - atom.start, entity.end - atom.start
            replacements.append((start, end, identifier))
        if atom.atom_id in local_only:
            # Keep the narrative local. Only independently supplied task text
            # may be repeated; no source-only clause is inferred to be public.
            # Existing scalar references remain selectors, not new authority.
            public = [text for text in public_anchors
                      if re.search(r'(?<!\w)' + re.escape(text) + r'(?!\w)', atom.text)]
            disclosed.append('\n'.join(public + ['[REQUIRED_FACT_LOCAL_ONLY]']
                                       + [text for _, text in sorted(local_scalars)]))
            continue
        # Match the final gate's exact-literal semantics on source coordinates.
        # Additional occurrences are masks only, never new reference authority.
        spans = []
        for value in protected_values:
            start = atom.text.find(value)
            while start != -1:
                spans.append((start, start + len(value)))
                start = atom.text.find(value, start + 1)
        merged = []
        for start, end in sorted(spans):
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        chunks = []
        cursor = 0
        for start, end in merged:
            chunks.append(atom.text[cursor:start])
            originals = [replacement for left, right, replacement in sorted(replacements)
                         if start <= left and right <= end]
            chunks.append(''.join(originals) if originals else '[SENSITIVE]')
            cursor = end
        chunks.append(atom.text[cursor:])
        disclosed.append(''.join(chunks).strip())
    text = '\n'.join(item for item in disclosed if item)
    if not text:
        raise LegacyCompileError('legacy_empty_projection')
    if any(value in text for value in protected_values):
        raise LegacyCompileError('legacy_protected_value_in_projection')
    return CompiledTask(text, tuple(references), protected_values,
                        rows, _sha(source), _sha(objective), canonical, len(local_only))


def compile_task(reader, objective: str, source: str, *, diagnostic=None) -> CompiledTask:
    flags = {key:False for key in
             ('strict_json_parse_valid','schema_valid','provenance_valid','valid_proposal')}
    flags.update(invalid_id_count=0,provenance_reasons=[],
                 selection_contract='legacy_task_selection_v1',selection_valid=False)
    try:
        if not isinstance(reader, LegacyTaskReader):
            raise LegacyCompileError('legacy_strict_reader_required')
        result = reader.compile(task_instruction=objective, private_source=source)
        # Original generic projection validity is diagnostic only. Every task
        # proposal goes through the same selection validator in _render.
        flags.update({key:bool(getattr(result,key)) for key in
                      ('strict_json_parse_valid','schema_valid','provenance_valid','valid_proposal')})
        if result.verified_projection is not None:
            flags['invalid_id_count'] = len(result.verified_projection.invalid_ids)
            flags['provenance_reasons'] = sorted(set(result.verified_projection.reason_codes) & {
                'atom_manifest_mismatch','entity_manifest_mismatch','invalid_atom_contract',
                'invalid_entity_contract','unknown_or_invalid_atom_id','unknown_or_invalid_entity_id',
                'redaction_entity_not_in_kept_atom','invalid_or_duplicate_required_fact_slot',
                'required_fact_slot_has_no_evidence','unknown_required_fact_evidence_atom_id',
                'duplicate_required_fact_evidence_atom_id'})
        if not result.strict_json_parse_valid or not result.schema_valid or result.parsed_proposal is None:
            raise LegacyCompileError('legacy_proposal_invalid')
        compiled = _render(result.parsed_proposal, objective, source)
        flags['selection_valid'] = True
        return compiled
    finally:
        if diagnostic is not None:
            diagnostic(flags)



_RULE_FALLBACK_CODES = frozenset({
    'legacy_response_invalid', 'legacy_completion_not_stopped',
    'legacy_json_invalid', 'legacy_duplicate_json_key', 'legacy_nonfinite_json',
    'legacy_proposal_invalid', 'legacy_required_facts_missing', 'legacy_empty_projection',
    'legacy_reader_timeout',
})


@dataclass(frozen=True)
class RuleFallbackTask(CompiledTask):
    # No fabricated model evidence, executable aliases, or claim of sufficiency.
    fallback_reason: str = ''


def _render_rule_fallback(objective, source, reason):
    from aoc_runtime.core.pre_sanitizer import deterministic_source_pre_sanitize
    from .egress_guard import sanitize_payload
    if reason not in _RULE_FALLBACK_CODES:
        raise LegacyCompileError('legacy_fallback_reason_invalid')
    pre = deterministic_source_pre_sanitize(source)
    atoms = atomize_source(source)
    entities = detect_local_sensitive_spans(source, atoms)
    local_only = {e.atom_id for e in entities if e.category not in _LOCAL_WRITE_CATEGORIES}
    protected = tuple(dict.fromkeys([span.text for span in pre.spans] +
        [e.text for e in entities] +
        [text for atom in atoms if atom.atom_id in local_only for text in (atom.text, atom.text.strip())]))
    # Remove complete sensitive narratives on original coordinates before any
    # structured identity replacement can change their text.
    working = source
    for atom in sorted((a for a in atoms if a.atom_id in local_only), key=lambda a:a.start, reverse=True):
        working = working[:atom.start] + '[withheld sensitive detail]' + working[atom.end:]
    text = sanitize_payload(deterministic_source_pre_sanitize(working).text, protected).strip() or '[private source withheld]'
    return RuleFallbackTask(projection_text=text, references=(), protected_values=protected,
        classified_atoms=(), source_sha256=_sha(source), objective_sha256=_sha(objective),
        proposal=None, local_only_fact_count=len(local_only), fallback_reason=reason)


def compile_task_with_rule_fallback(reader, objective, source, *, diagnostic=None):
    """One Reader attempt followed only by the explicitly enabled local sanitizer.

    Identity, authorization, budget and unexpected programming errors propagate.
    Rule output carries no model necessity evidence or new execution authority.
    """
    try:
        return compile_task(reader, objective, source, diagnostic=diagnostic)
    except LegacyCompileError as error:
        if len(error.args) != 1 or error.args[0] not in _RULE_FALLBACK_CODES:
            raise
        reason = error.args[0]
    except TimeoutError:
        reason = 'legacy_reader_timeout'
    return _render_rule_fallback(objective, source, reason)

def validate_compiled_task(compiled: CompiledTask, objective: str, source: str) -> None:
    if not isinstance(compiled, CompiledTask):
        raise LegacyCompileError('legacy_compiled_task_invalid')
    if isinstance(compiled, RuleFallbackTask):
        expected = _render_rule_fallback(objective, source, compiled.fallback_reason)
        if expected != compiled:
            raise LegacyCompileError('legacy_compiled_task_mismatch')
        return
    mapping = {ref.entity_id: ref.reference_id for ref in compiled.references}
    if len(mapping) != len(compiled.references) or len(set(mapping.values())) != len(mapping):
        raise LegacyCompileError('legacy_reference_invalid')
    expected = _render(compiled.proposal, objective, source, mapping)
    if expected != compiled:
        raise LegacyCompileError('legacy_compiled_task_mismatch')
