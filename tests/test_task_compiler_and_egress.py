"""Unit tests for necessity-aware task compilation, rule fallback, and whole-envelope egress guard."""

import pytest

from aoc_runtime.core.compiler_ir import CompilerProposalV2, RequiredFactSlot
from aoc_runtime.core.egress_guard import sanitize_payload, validate_egress
from aoc_runtime.core.task_compiler import RuleFallbackTask, _render, _render_rule_fallback


def test_task_compiler_replaces_authorized_scalar_with_opaque_reference():
    objective = "Update shipping address on account page."
    source = "Address: 42 Maple Avenue.\nUnrelated note: favorite color is green."
    proposal = CompilerProposalV2(
        schema_version="aoc.compiler_proposal.v2",
        keep_atom_ids=("s0001",),
        redact_entity_ids=("e0001",),
        required_fact_slots=(RequiredFactSlot(slot_id="address", evidence_atom_ids=("s0001",)),),
        sufficiency="complete",
    )
    compiled = _render(proposal, objective, source)
    assert "42 Maple Avenue" not in compiled.projection_text
    assert "favorite color is green" not in compiled.projection_text
    assert "<AOC_REF_" in compiled.projection_text
    assert len(compiled.references) == 1
    assert compiled.references[0].category == "address"
    assert compiled.references[0].value == "42 Maple Avenue"


def test_rule_fallback_issues_zero_references_and_masks_values():
    source = "From: Alice Example <alice@example.invalid>\nAddress: 99 Pine Road"
    fallback = _render_rule_fallback("Update address", source, "legacy_json_invalid")
    assert isinstance(fallback, RuleFallbackTask)
    assert fallback.references == ()
    assert "alice@example.invalid" not in fallback.projection_text
    assert "99 Pine Road" not in fallback.projection_text


def test_whole_envelope_egress_guard_blocks_registered_feedback():
    protected = ("SECRET-TOKEN-991",)
    envelope = {"messages": [{"role": "user", "content": "Clean page"}, {"role": "user", "content": "Typed SECRET-TOKEN-991"}]}
    with pytest.raises(ValueError, match="protected_value_in_provider_envelope"):
        validate_egress(envelope, protected)
    sanitized = sanitize_payload(envelope, protected)
    validate_egress(sanitized, protected)
    assert "SECRET-TOKEN-991" not in str(sanitized)
