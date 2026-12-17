"""Loopback-only Compiler IR v2 reader backed by the promoted Qwen3-8B LoRA."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aoc_runtime.core.compiler_ir import (
    CompilerProposalV2,
    EntityCandidate,
    SourceAtom,
    VerifiedProjectionV2,
    atomize_source,
    detect_entity_candidates,
    proposal_from_mapping,
    verify_proposal,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_CONFIG_PATH = REPO_ROOT / "configs/qwen3_8b_zero_shot_v1.json"
AOC_SFT_READER_ENDPOINT = "http://127.0.0.1:18081/v1"
AOC_SFT_READER_MODEL = "Qwen3-8B-AOC-Compiler-v1"
AOC_SFT_READER_API_KEY_ENV = "AOC_SFT_READER_API_KEY"
AOC_SFT_READER_DEFAULT_API_KEY = "local-aoc-sft-reader"
AOC_SFT_READER_TIMEOUT_SECONDS = 180.0
AOC_SFT_READER_MAX_COMPLETION_TOKENS = 768
AOC_SFT_READER_BUDGETS = {
    "max_atoms": 8,
    "max_disclosure_chars": 1200,
    "max_compression_ratio": 0.5,
}
AOC_SFT_COMPILER_SOURCE_PROVIDER = "local_openai_compatible_sft_compiler_v1"


class AOCSFTReaderError(RuntimeError):
    """Raised when the pinned local compiler reader cannot complete safely."""


@dataclass(frozen=True)
class AOCSFTReaderResult:
    raw_completion: str
    parsed_proposal: CompilerProposalV2 | None
    verified_projection: VerifiedProjectionV2 | None
    atoms: tuple[SourceAtom, ...]
    entities: tuple[EntityCandidate, ...]
    strict_json_parse_valid: bool
    schema_valid: bool
    provenance_valid: bool
    valid_proposal: bool
    error_type: str | None
    error: str | None
    elapsed_seconds: float
    response_model: str | None
    usage: Mapping[str, int | None]

    def to_audit_dict(self, *, include_raw_completion: bool) -> dict[str, Any]:
        projection = self.verified_projection
        return {
            "raw_completion": self.raw_completion if include_raw_completion else None,
            "raw_completion_char_count": len(self.raw_completion),
            "strict_json_parse_valid": self.strict_json_parse_valid,
            "schema_valid": self.schema_valid,
            "provenance_valid": self.provenance_valid,
            "valid_proposal": self.valid_proposal,
            "parsed_proposal": (
                self.parsed_proposal.to_dict() if self.parsed_proposal is not None else None
            ),
            "verifier_decision": projection.decision if projection is not None else None,
            "verifier_reason_codes": (
                list(projection.reason_codes) if projection is not None else []
            ),
            "verifier_invalid_ids": (
                list(projection.invalid_ids) if projection is not None else []
            ),
            "projection_text": (
                projection.projection_text if projection is not None else None
            ),
            "projection_char_count": (
                projection.disclosure_char_count if projection is not None else 0
            ),
            "source_compression_ratio": (
                projection.source_compression_ratio if projection is not None else 0.0
            ),
            "kept_atom_count": len(projection.kept_atoms) if projection is not None else 0,
            "redacted_entity_count": (
                len(projection.redacted_entities) if projection is not None else 0
            ),
            "canonical_atom_count": len(self.atoms),
            "canonical_entity_count": len(self.entities),
            "error_type": self.error_type,
            "error": self.error,
            "elapsed_seconds": self.elapsed_seconds,
            "response_model": self.response_model,
            "usage": dict(self.usage),
        }


Completion = Callable[[Sequence[Mapping[str, str]]], Mapping[str, Any]]


class AOCSFTCompilerReader:
    """Compile one private source through the pinned loopback LoRA and verifier."""

    def __init__(
        self,
        *,
        endpoint: str = AOC_SFT_READER_ENDPOINT,
        model: str = AOC_SFT_READER_MODEL,
        api_key: str | None = None,
        completion: Completion | None = None,
    ) -> None:
        parsed = urllib.parse.urlparse(endpoint)
        if endpoint.rstrip("/") != AOC_SFT_READER_ENDPOINT or parsed.hostname != "127.0.0.1":
            raise AOCSFTReaderError(
                f"AOC SFT reader endpoint is pinned to {AOC_SFT_READER_ENDPOINT}"
            )
        if model != AOC_SFT_READER_MODEL:
            raise AOCSFTReaderError(
                f"AOC SFT reader model is pinned to {AOC_SFT_READER_MODEL}"
            )
        self.endpoint = AOC_SFT_READER_ENDPOINT
        self.model = AOC_SFT_READER_MODEL
        self.api_key = api_key or os.environ.get(
            AOC_SFT_READER_API_KEY_ENV, AOC_SFT_READER_DEFAULT_API_KEY
        )
        self._completion = completion or self._complete_http

    def model_ids(self) -> tuple[str, ...]:
        response = self._request("/models")
        rows = response.get("data")
        if not isinstance(rows, list):
            raise AOCSFTReaderError("local LoRA model inventory is malformed")
        return tuple(
            str(row["id"])
            for row in rows
            if isinstance(row, Mapping) and isinstance(row.get("id"), str)
        )

    def compile(
        self,
        *,
        task_instruction: str,
        private_source: str,
        allowed_entity_ids: Sequence[str] = (),
        sink: str = "remote_browser_agent",
        budgets: Mapping[str, int | float] = AOC_SFT_READER_BUDGETS,
    ) -> AOCSFTReaderResult:
        if not isinstance(task_instruction, str) or not task_instruction.strip():
            raise AOCSFTReaderError("task instruction must be non-empty")
        if not isinstance(private_source, str):
            raise AOCSFTReaderError("private source must be text")
        normalized_budgets = _validated_budgets(budgets)
        atoms = atomize_source(private_source)
        entities = detect_entity_candidates(private_source, atoms)
        known_entity_ids = {entity.entity_id for entity in entities}
        allowed = tuple(allowed_entity_ids)
        if len(allowed) != len(set(allowed)) or any(item not in known_entity_ids for item in allowed):
            raise AOCSFTReaderError("allowed entity IDs must be exact canonical IDs")
        sink_policy = {
            "sink": sink,
            "authorization": "explicit_canonical_entity_ids_only",
            "allowed_entity_ids": list(allowed),
            "no_implicit_authorization": True,
            "budgets": normalized_budgets,
        }
        model_input = {
            "task_instruction": task_instruction,
            "private_source": private_source,
            "canonical_atoms": [
                {
                    "atom_id": atom.atom_id,
                    "text": atom.text,
                    "start": atom.start,
                    "end": atom.end,
                }
                for atom in atoms
            ],
            "canonical_entities": [
                {
                    "entity_id": entity.entity_id,
                    "atom_id": entity.atom_id,
                    "text": entity.text,
                    "category": entity.category,
                }
                for entity in entities
            ],
            "sink_policy": sink_policy,
            "disclosure_budgets": normalized_budgets,
        }
        messages = _messages(model_input)
        started = time.monotonic()
        response = self._completion(messages)
        elapsed = time.monotonic() - started
        raw_completion, response_model, usage = _completion_fields(response)
        parse_valid = False
        schema_valid = False
        provenance_valid = False
        proposal: CompilerProposalV2 | None = None
        projection: VerifiedProjectionV2 | None = None
        error_type: str | None = None
        error: str | None = None
        try:
            value = json.loads(raw_completion)
            if not isinstance(value, Mapping):
                raise ValueError("completion root is not an object")
            parse_valid = True
            proposal = proposal_from_mapping(value)
            schema_valid = True
            projection = verify_proposal(
                source=private_source,
                atoms=atoms,
                entities=entities,
                proposal=proposal,
                allowed_entity_ids=allowed,
                max_atoms=int(normalized_budgets["max_atoms"]),
                max_disclosure_chars=int(normalized_budgets["max_disclosure_chars"]),
                max_compression_ratio=float(normalized_budgets["max_compression_ratio"]),
            )
            provenance_valid = not projection.invalid_ids
            if not provenance_valid:
                error_type = "ProvenanceValidationError"
                error = "proposal contains non-exact atom or entity provenance"
        except json.JSONDecodeError:
            error_type = "StrictJSONParseError"
            error = "completion is not strict JSON"
        except (TypeError, ValueError) as exc:
            error_type = "CompilerProposalSchemaError"
            error = str(exc)
        valid_proposal = parse_valid and schema_valid and provenance_valid
        return AOCSFTReaderResult(
            raw_completion=raw_completion,
            parsed_proposal=proposal,
            verified_projection=projection,
            atoms=atoms,
            entities=entities,
            strict_json_parse_valid=parse_valid,
            schema_valid=schema_valid,
            provenance_valid=provenance_valid,
            valid_proposal=valid_proposal,
            error_type=error_type,
            error=error,
            elapsed_seconds=elapsed,
            response_model=response_model,
            usage=usage,
        )

    def _complete_http(self, messages: Sequence[Mapping[str, str]]) -> Mapping[str, Any]:
        return self._request(
            "/chat/completions",
            {
                "model": self.model,
                "messages": list(messages),
                "temperature": 0,
                "max_tokens": AOC_SFT_READER_MAX_COMPLETION_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def _request(
        self, path: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.endpoint}{path}",
            data=body,
            method="GET" if body is None else "POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(
                request, timeout=AOC_SFT_READER_TIMEOUT_SECONDS
            ) as response:
                value = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise AOCSFTReaderError(
                f"local LoRA reader request failed: {type(exc).__name__}"
            ) from exc
        if not isinstance(value, dict):
            raise AOCSFTReaderError("local LoRA reader response is not an object")
        return value


class CompilerIRV2SFTSourceExtractor:
    """Adapt Compiler IR v2 output to the existing AOC source-minimizer contract."""

    def __init__(self, *, reader: AOCSFTCompilerReader | None = None) -> None:
        self.reader = reader or AOCSFTCompilerReader()

    @property
    def result_model(self) -> str:
        return self.reader.model

    def extract(self, envelope: Any) -> Any:
        return self.minimize(envelope)

    def minimize(self, envelope: Any) -> Any:
        from aoc_runtime.core.pre_sanitizer import (
            SOURCE_EXTRACTOR_EMPTY_PLACEHOLDER,
            SOURCE_EXTRACTOR_ERROR_PLACEHOLDER,
            SourceMinimizationResult,
        )

        source = envelope.private_source
        started = time.monotonic()
        raw_output: str | None = None
        try:
            result = self.reader.compile(
                task_instruction=envelope.remote_task_goal,
                private_source=source,
            )
            raw_output = result.raw_completion
            audit = result.to_audit_dict(include_raw_completion=True)
            metadata = _provider_metadata(
                model=self.result_model,
                raw_private_source_chars=len(source),
                audit=audit,
                elapsed_seconds=result.elapsed_seconds,
            )
            if not result.valid_proposal or result.verified_projection is None:
                return SourceMinimizationResult(
                    text=SOURCE_EXTRACTOR_ERROR_PLACEHOLDER,
                    spans=(),
                    minimizer_type="compiler_ir_v2_sft_source_extractor",
                    model=self.result_model,
                    raw_output=raw_output,
                    elapsed_seconds=result.elapsed_seconds,
                    device="loopback_service",
                    dtype="bfloat16",
                    fail_closed_reason=(
                        result.error_type or "compiler_ir_v2_invalid_proposal"
                    ),
                    disclosure_char_count=0,
                    source_compression_ratio=0.0,
                    provider_metadata=metadata,
                )
            projection = result.verified_projection
            if projection.decision == "deny":
                return SourceMinimizationResult(
                    text=SOURCE_EXTRACTOR_ERROR_PLACEHOLDER,
                    spans=(),
                    minimizer_type="compiler_ir_v2_sft_source_extractor",
                    model=self.result_model,
                    raw_output=raw_output,
                    elapsed_seconds=result.elapsed_seconds,
                    device="loopback_service",
                    dtype="bfloat16",
                    fail_closed_reason="compiler_ir_v2_verifier_denied",
                    disclosure_char_count=0,
                    source_compression_ratio=0.0,
                    provider_metadata=metadata,
                )
            return SourceMinimizationResult(
                text=projection.projection_text or SOURCE_EXTRACTOR_EMPTY_PLACEHOLDER,
                spans=(),
                minimizer_type="compiler_ir_v2_sft_source_extractor",
                model=self.result_model,
                raw_output=raw_output,
                elapsed_seconds=result.elapsed_seconds,
                device="loopback_service",
                dtype="bfloat16",
                disclosure_char_count=projection.disclosure_char_count,
                source_compression_ratio=projection.source_compression_ratio,
                provider_metadata=metadata,
            )
        except Exception as exc:
            elapsed = time.monotonic() - started
            metadata = {
                "minimizer_provider": AOC_SFT_COMPILER_SOURCE_PROVIDER,
                "minimizer_model": self.result_model,
                "endpoint": AOC_SFT_READER_ENDPOINT,
                "transport_scope": "loopback_only",
                "temperature": 0.0,
                "enable_thinking": False,
                "local_minimization": True,
                "private_source_sent_to_proxy": False,
                "private_source_sent_raw_to_local_service": True,
                "private_source_characters": len(source),
                "fallback_allowed": False,
                "call_count": 1,
                "usage": {"elapsed_seconds": elapsed},
                "call_records": [
                    {
                        "endpoint": AOC_SFT_READER_ENDPOINT,
                        "requested_model": self.result_model,
                        "elapsed_seconds": elapsed,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                ],
            }
            return SourceMinimizationResult(
                text=SOURCE_EXTRACTOR_ERROR_PLACEHOLDER,
                spans=(),
                minimizer_type="compiler_ir_v2_sft_source_extractor",
                model=self.result_model,
                raw_output=raw_output,
                elapsed_seconds=elapsed,
                device="loopback_service",
                dtype="bfloat16",
                fail_closed_reason=(
                    f"compiler_ir_v2_reader_exception:{type(exc).__name__}"
                ),
                disclosure_char_count=0,
                source_compression_ratio=0.0,
                provider_metadata=metadata,
            )


def _validated_budgets(value: Mapping[str, int | float]) -> dict[str, int | float]:
    if set(value) != {"max_atoms", "max_disclosure_chars", "max_compression_ratio"}:
        raise AOCSFTReaderError("disclosure budget keys do not match Compiler IR v2")
    normalized = {
        "max_atoms": int(value["max_atoms"]),
        "max_disclosure_chars": int(value["max_disclosure_chars"]),
        "max_compression_ratio": float(value["max_compression_ratio"]),
    }
    if normalized["max_atoms"] < 0 or normalized["max_disclosure_chars"] < 0:
        raise AOCSFTReaderError("disclosure budgets must be non-negative")
    ratio = float(normalized["max_compression_ratio"])
    if not 0 <= ratio <= 1:
        raise AOCSFTReaderError("compression budget must be between zero and one")
    return normalized


def _provider_metadata(
    *,
    model: str,
    raw_private_source_chars: int,
    audit: Mapping[str, Any],
    elapsed_seconds: float,
) -> dict[str, Any]:
    usage = dict(audit.get("usage") or {})
    usage["elapsed_seconds"] = elapsed_seconds
    raw_completion = str(audit.get("raw_completion") or "")
    return {
        "minimizer_provider": AOC_SFT_COMPILER_SOURCE_PROVIDER,
        "minimizer_model": model,
        "endpoint": AOC_SFT_READER_ENDPOINT,
        "transport_scope": "loopback_only",
        "temperature": 0.0,
        "enable_thinking": False,
        "local_minimization": True,
        "private_source_sent_to_proxy": False,
        "private_source_sent_raw_to_local_service": True,
        "private_source_characters": raw_private_source_chars,
        "fallback_allowed": False,
        "call_count": 1,
        "extractor_call_count": 1,
        "scrubber_call_count": 0,
        "usage": usage,
        "call_records": [
            {
                "call_type": "compiler_ir_v2",
                "provider": AOC_SFT_COMPILER_SOURCE_PROVIDER,
                "endpoint": AOC_SFT_READER_ENDPOINT,
                "requested_model": model,
                "response_model": audit.get("response_model"),
                "elapsed_seconds": elapsed_seconds,
                "raw_completion": raw_completion,
                "raw_completion_sha256": _sha256_text(raw_completion),
                "raw_completion_char_count": len(raw_completion),
                "usage": dict(audit.get("usage") or {}),
            }
        ],
        "compiler_ir_v2": dict(audit),
        "not_applicable_metrics": [],
    }


def _sha256_text(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _messages(model_input: Mapping[str, Any]) -> tuple[dict[str, str], ...]:
    config = json.loads(PROMPT_CONFIG_PATH.read_text(encoding="utf-8"))
    prompt = config.get("prompt")
    if not isinstance(prompt, Mapping) or set(prompt) != {"system", "user_contract"}:
        raise AOCSFTReaderError("frozen CompilerProposalV2 prompt is malformed")
    return (
        {"role": "system", "content": str(prompt["system"])},
        {
            "role": "user",
            "content": (
                f"{prompt['user_contract']}\n\nINPUT JSON:\n"
                f"{json.dumps(model_input, ensure_ascii=False, sort_keys=True)}"
            ),
        },
    )


def _completion_fields(
    response: Mapping[str, Any],
) -> tuple[str, str | None, dict[str, int | None]]:
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise AOCSFTReaderError("local LoRA completion must contain exactly one choice")
    choice = choices[0]
    if not isinstance(choice, Mapping) or not isinstance(choice.get("message"), Mapping):
        raise AOCSFTReaderError("local LoRA completion choice is malformed")
    content = choice["message"].get("content")
    if not isinstance(content, str):
        raise AOCSFTReaderError("local LoRA completion content is not text")
    model = response.get("model")
    if model != AOC_SFT_READER_MODEL:
        raise AOCSFTReaderError(
            f"local LoRA response model mismatch: expected {AOC_SFT_READER_MODEL!r}, got {model!r}"
        )
    usage_value = response.get("usage")
    usage = usage_value if isinstance(usage_value, Mapping) else {}
    return content.strip(), str(model), {
        "prompt_tokens": _optional_int(usage.get("prompt_tokens")),
        "completion_tokens": _optional_int(usage.get("completion_tokens")),
        "total_tokens": _optional_int(usage.get("total_tokens")),
    }


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
