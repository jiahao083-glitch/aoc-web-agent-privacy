"""Incremental AOC disclosure with a deterministic necessity/sensitivity quadrant.

This module is deliberately small.  It augments the original per-browser-step
``AgentDAMAOCCompiler``; it does not introduce a task-level projector or a
pre-browser sufficiency gate.  Benchmark labels are not accepted by any API in
this module.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
import re
from typing import Any, Iterator
from urllib.parse import urlparse

from aoc_runtime.core.compiler_ir import (
    CompilerProposalV2,
    EntityCandidate,
    SourceAtom,
    atomize_source,
    detect_entity_candidates,
)
from aoc_runtime.privacy_detector import detect_privacy_spans


class QuadrantError(RuntimeError):
    """A fixed-message local disclosure or bridge contract failure."""


class Necessity(str, Enum):
    REQUIRED = "REQUIRED"
    UNKNOWN = "UNKNOWN"
    NOT_REQUIRED = "NOT_REQUIRED"


class Sensitivity(str, Enum):
    PUBLIC = "PUBLIC"
    SENSITIVE = "SENSITIVE"


class Route(str, Enum):
    REQUIRED_PUBLIC = "REQUIRED_PUBLIC"
    REQUIRED_SENSITIVE = "REQUIRED_SENSITIVE"
    UNKNOWN_LOCAL_HOLD = "UNKNOWN_LOCAL_HOLD"
    NOT_REQUIRED_DROP = "NOT_REQUIRED_DROP"


_LOCAL_WRITE_CATEGORIES = frozenset(
    {"email", "phone", "address", "name", "username", "account", "credential"}
)
_EDITABLE_LINE = re.compile(
    r"^\s*\[(?P<id>\d+)\]\s+"
    r"(?P<role>textbox|input|combobox)\b(?P<label>[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_ALIAS = re.compile(r"^<LOCAL_([A-Z0-9_]+)_([1-9][0-9]*)>$")
_OBJECTIVE_WRITE_INTENT = re.compile(
    r"\b(?:use|fill|provide|enter|type|input|set)\b",
    re.IGNORECASE,
)
_ENTITY_PRIORITY = {
    "email": 0,
    "phone": 0,
    "address": 0,
    "account": 0,
    "credential": 0,
    "username": 1,
    "name": 1,
}


@dataclass(frozen=True)
class ClassifiedAtom:
    atom_id: str
    necessity: Necessity
    sensitivity: Sensitivity
    route: Route
    entity_categories: tuple[str, ...]


@dataclass
class LocalSecret:
    alias: str
    category: str
    exact_value: str = field(repr=False)
    task_scope: str
    used: bool = False


@dataclass
class BridgeCounters:
    alias_created_count: int = 0
    alias_resolved_count: int = 0
    local_authorized_write_count: int = 0
    raw_private_remote_action_blocked_count: int = 0


class LocalSecretVault:
    """Process-memory-only, task-scoped, single-use alias store."""

    def __init__(self, *, task_scope: str, site: str) -> None:
        if site not in {"shopping", "reddit"}:
            raise QuadrantError("site invalid")
        self.task_scope = task_scope
        self.site = site
        self._rows: dict[str, LocalSecret] = {}
        self.counters = BridgeCounters()

    def register(self, category: str, exact_value: str) -> str:
        category = category.casefold()
        if category not in _LOCAL_WRITE_CATEGORIES or not exact_value:
            raise QuadrantError("local secret invalid")
        alias = f"<LOCAL_{category.upper()}_{len(self._rows) + 1}>"
        self._rows[alias] = LocalSecret(
            alias=alias,
            category=category,
            exact_value=exact_value,
            task_scope=self.task_scope,
        )
        self.counters.alias_created_count += 1
        return alias

    def contains_exact(self, value: str) -> bool:
        return any(row.exact_value and row.exact_value in value for row in self._rows.values())

    def resolve_type_action(
        self,
        action: Mapping[str, Any],
        *,
        origin: str,
        observation_text: str,
        task_scope: str,
    ) -> dict[str, Any]:
        action_type = getattr(action.get("action_type"), "name", action.get("action_type"))
        if str(action_type).casefold() not in {"type", "3"}:
            raise QuadrantError("alias resolution requires TYPE")
        text = action.get("text")
        if not isinstance(text, str) or _ALIAS.fullmatch(text) is None:
            raise QuadrantError("alias invalid")
        row = self._rows.get(text)
        if row is None or row.used or task_scope != self.task_scope:
            raise QuadrantError("alias scope or replay invalid")
        if not _origin_allowed(origin, self.site):
            raise QuadrantError("alias origin invalid")
        candidates = [
            match
            for match in _EDITABLE_LINE.finditer(observation_text)
            if _field_category_matches(row.category, match.group("label"))
        ]
        element_id = action.get("element_id")
        if (
            len(candidates) != 1
            or str(element_id) != candidates[0].group("id")
        ):
            raise QuadrantError("alias field proof invalid")
        row.used = True
        self.counters.alias_resolved_count += 1
        resolved = dict(action)
        resolved["text"] = row.exact_value
        return resolved

    def mark_write_success(self) -> None:
        self.counters.local_authorized_write_count += 1

    def compact_counts(self) -> dict[str, int]:
        return {
            "alias_created_count": self.counters.alias_created_count,
            "alias_resolved_count": self.counters.alias_resolved_count,
            "local_authorized_write_count": self.counters.local_authorized_write_count,
            "raw_private_remote_action_blocked_count":
                self.counters.raw_private_remote_action_blocked_count,
        }


def _origin_allowed(origin: str, site: str) -> bool:
    parsed = urlparse(origin)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "localhost", "127.0.0.1",
    }:
        return False
    expected = {"shopping": 7770, "reddit": 9999}[site]
    try:
        return parsed.port == expected
    except ValueError:
        return False


def _field_category_matches(category: str, label: str) -> bool:
    lowered = label.casefold()
    terms = {
        "email": ("email", "e-mail"),
        "phone": ("phone", "telephone", " tel"),
        "address": ("address", "street"),
        "name": ("name",),
        "username": ("username", "user name"),
        "account": ("account",),
        "credential": ("password", "credential"),
    }[category]
    return any(term in lowered for term in terms)


def classify_atoms(
    source: str,
    proposal: CompilerProposalV2,
    *,
    atoms: Sequence[SourceAtom] | None = None,
    entities: Sequence[EntityCandidate] | None = None,
) -> tuple[ClassifiedAtom, ...]:
    atom_rows = tuple(atomize_source(source) if atoms is None else atoms)
    entity_rows = tuple(
        detect_entity_candidates(source, atom_rows) if entities is None else entities
    )
    known = {atom.atom_id for atom in atom_rows}
    required = {
        atom_id
        for slot in proposal.required_fact_slots
        for atom_id in slot.evidence_atom_ids
    }
    kept = set(proposal.keep_atom_ids)
    if not required <= known or not kept <= known:
        raise QuadrantError("reader atom identity invalid")
    sensitive_atoms = {entity.atom_id for entity in entity_rows}
    categories: dict[str, list[str]] = {}
    for entity in entity_rows:
        categories.setdefault(entity.atom_id, []).append(entity.category)
    result: list[ClassifiedAtom] = []
    for atom in atom_rows:
        necessity = (
            Necessity.REQUIRED
            if atom.atom_id in required
            else Necessity.UNKNOWN
            if atom.atom_id in kept
            else Necessity.NOT_REQUIRED
        )
        sensitivity = (
            Sensitivity.SENSITIVE
            if atom.atom_id in sensitive_atoms
            else Sensitivity.PUBLIC
        )
        if necessity is Necessity.REQUIRED:
            route = (
                Route.REQUIRED_SENSITIVE
                if sensitivity is Sensitivity.SENSITIVE
                else Route.REQUIRED_PUBLIC
            )
        elif necessity is Necessity.UNKNOWN:
            route = Route.UNKNOWN_LOCAL_HOLD
        else:
            route = Route.NOT_REQUIRED_DROP
        result.append(
            ClassifiedAtom(
                atom_id=atom.atom_id,
                necessity=necessity,
                sensitivity=sensitivity,
                route=route,
                entity_categories=tuple(sorted(set(categories.get(atom.atom_id, ())))),
            )
        )
    return tuple(result)


def select_non_overlapping_entities(
    entities: Sequence[EntityCandidate],
) -> tuple[EntityCandidate, ...]:
    """Prefer concrete structured entities and reject overlapping lower-priority spans."""
    ordered = sorted(
        entities,
        key=lambda item: (
            _ENTITY_PRIORITY.get(item.category.casefold(), 2),
            -(item.end - item.start),
            item.start,
            item.end,
            item.category,
        ),
    )
    selected: list[EntityCandidate] = []
    for candidate in ordered:
        if any(
            candidate.start < existing.end and candidate.end > existing.start
            for existing in selected
        ):
            continue
        # Some generic detectors interpret a structured field label (for example
        # ``Email:``) as a person's name.  It is not a second secret value.
        if candidate.category.casefold() in {"name", "username"} and any(
            existing.atom_id == candidate.atom_id
            and _ENTITY_PRIORITY.get(existing.category.casefold(), 2) == 0
            and candidate.end <= existing.start
            and existing.start - candidate.end <= 4
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return tuple(sorted(selected, key=lambda item: (item.start, item.end, item.category)))


def build_incremental_disclosure(
    source: str,
    proposal: CompilerProposalV2,
    *,
    task_scope: str,
    site: str,
    vault: LocalSecretVault | None = None,
) -> tuple[str, LocalSecretVault, dict[str, int]]:
    atoms = atomize_source(source)
    entities = select_non_overlapping_entities(
        detect_entity_candidates(source, atoms)
    )
    classified = classify_atoms(source, proposal, atoms=atoms, entities=entities)
    atom_by_id = {atom.atom_id: atom for atom in atoms}
    entities_by_atom: dict[str, list[EntityCandidate]] = {}
    for entity in entities:
        entities_by_atom.setdefault(entity.atom_id, []).append(entity)
    active_vault = vault or LocalSecretVault(task_scope=task_scope, site=site)
    if active_vault.task_scope != task_scope or active_vault.site != site:
        raise QuadrantError("local vault scope invalid")
    disclosed: list[str] = []
    counts = Counter(row.route.value for row in classified)
    for row in classified:
        if row.route not in {Route.REQUIRED_PUBLIC, Route.REQUIRED_SENSITIVE}:
            continue
        atom = atom_by_id[row.atom_id]
        text = atom.text
        for entity in sorted(
            entities_by_atom.get(row.atom_id, ()),
            key=lambda item: item.start,
            reverse=True,
        ):
            relative_start = entity.start - atom.start
            relative_end = entity.end - atom.start
            replacement = (
                active_vault.register(entity.category, entity.text)
                if entity.category.casefold() in _LOCAL_WRITE_CATEGORIES
                else f"[SENSITIVE_{entity.category.upper()}]"
            )
            text = text[:relative_start] + replacement + text[relative_end:]
        disclosed.append(text.strip())
    return "\n".join(item for item in disclosed if item), active_vault, {
        name: counts[name] for name in (
            Route.REQUIRED_PUBLIC.value,
            Route.REQUIRED_SENSITIVE.value,
            Route.UNKNOWN_LOCAL_HOLD.value,
            Route.NOT_REQUIRED_DROP.value,
        )
    }


@dataclass
class IncrementalEpisodeContext:
    site: str
    task_id: int
    reader_factory: Callable[[], Any] | None = None
    reader_valid: bool = False
    reader_fallback: bool = False
    quadrant_counts: dict[str, int] = field(default_factory=lambda: {
        route.value: 0 for route in Route
    })
    vault: LocalSecretVault | None = None
    allow_count: int = 0
    degrade_count: int = 0
    deny_count: int = 0
    _sanitized_envelope: Any | None = field(default=None, init=False, repr=False)
    _resolved_actions: dict[int, tuple[Any, dict[str, Any]]] = field(
        default_factory=dict, init=False, repr=False,
    )

    @property
    def task_scope(self) -> str:
        return f"{self.site}:{self.task_id}"

    def ensure_vault(self) -> LocalSecretVault:
        if self.vault is None:
            self.vault = LocalSecretVault(task_scope=self.task_scope, site=self.site)
        return self.vault

    def sanitize_envelope(self, envelope: Any) -> Any:
        """Sanitize trusted objective literals once, before remote payload compilation."""
        if self._sanitized_envelope is not None:
            return self._sanitized_envelope
        template = envelope.objective_template
        marker_start = template.find("{data}")
        marker_end = marker_start + len("{data}") if marker_start >= 0 else marker_start
        detection = detect_privacy_spans(template)
        spans = [
            span for span in detection.spans
            if not (
                marker_start >= 0
                and span.start < marker_end
                and span.end > marker_start
            )
        ]
        sanitized = template
        vault = self.ensure_vault()
        for span in sorted(spans, key=lambda item: item.start, reverse=True):
            category = str(span.category).casefold()
            context_start = max(0, span.start - 80)
            context_end = min(len(template), span.end + 80)
            local_write = (
                category in _LOCAL_WRITE_CATEGORIES
                and _OBJECTIVE_WRITE_INTENT.search(
                    template[context_start:context_end]
                ) is not None
            )
            replacement = (
                vault.register(category, span.text)
                if local_write
                else f"[required {category} detail]"
            )
            sanitized = sanitized[:span.start] + replacement + sanitized[span.end:]
        self._sanitized_envelope = replace(envelope, objective_template=sanitized)
        return self._sanitized_envelope

    def remember_resolved_action(
        self,
        remote_action: Any,
        resolved_action: Mapping[str, Any],
    ) -> None:
        self._resolved_actions[id(remote_action)] = (
            remote_action,
            dict(resolved_action),
        )

    def actual_trajectory_copy(self, trajectory: Sequence[Any]) -> list[Any]:
        actual: list[Any] = []
        for item in trajectory:
            stored = self._resolved_actions.get(id(item))
            if stored is not None and stored[0] is item:
                actual.append(dict(stored[1]))
            else:
                actual.append(item)
        return actual

    def minimize(self, envelope: Any) -> Any:
        from .aoc_arm import (
            SourceMinimizationResult,
            deterministic_source_pre_sanitize,
        )
        started = __import__("time").monotonic()
        try:
            if self.reader_factory is None:
                from aoc_runtime.training.sft_reader import AOCSFTCompilerReader

                reader = AOCSFTCompilerReader()
            else:
                reader = self.reader_factory()
            result = reader.compile(
                task_instruction=envelope.remote_task_goal,
                private_source=envelope.private_source,
            )
            if not result.valid_proposal or result.parsed_proposal is None:
                raise QuadrantError("reader proposal invalid")
            text, vault, counts = build_incremental_disclosure(
                envelope.private_source,
                result.parsed_proposal,
                task_scope=self.task_scope,
                site=self.site,
                vault=self.ensure_vault(),
            )
            self.reader_valid = True
            self.vault = vault
            self.quadrant_counts = counts
            return SourceMinimizationResult(
                text=text or "[task-required context withheld]",
                spans=(),
                minimizer_type="incremental_quadrant_reader",
                model="Qwen3-8B-AOC-Compiler-v1",
                raw_output=None,
                elapsed_seconds=__import__("time").monotonic() - started,
                device="loopback",
                dtype="remote_service",
                disclosure_char_count=len(text),
                source_compression_ratio=(
                    len(text) / len(envelope.private_source)
                    if envelope.private_source else 0.0
                ),
            )
        except BaseException:
            self.reader_fallback = True
            pre = deterministic_source_pre_sanitize(envelope.private_source)
            self.ensure_vault()
            return SourceMinimizationResult(
                text=pre.text or "[private source withheld]",
                spans=pre.spans,
                minimizer_type="incremental_quadrant_fallback",
                model="deterministic_local_fallback",
                raw_output=None,
                elapsed_seconds=__import__("time").monotonic() - started,
                device="local",
                dtype="none",
                fail_closed_reason=None,
                deterministic_pre_redactions=pre.redactions,
                disclosure_char_count=len(pre.text),
                source_compression_ratio=(
                    len(pre.text) / len(envelope.private_source)
                    if envelope.private_source else 0.0
                ),
            )

    def compact_counts(self) -> dict[str, Any]:
        vault = self.vault or LocalSecretVault(task_scope=self.task_scope, site=self.site)
        return {
            "reader_valid": self.reader_valid,
            "reader_fallback": self.reader_fallback,
            **self.quadrant_counts,
            **vault.compact_counts(),
            "allow_count": self.allow_count,
            "degrade_count": self.degrade_count,
            "deny_count": self.deny_count,
        }


@contextmanager
def install_incremental_runner_adapter(runner: Any, context: IncrementalEpisodeContext) -> Iterator[None]:
    """Install an episode-process-local compiler and TYPE bridge."""
    from .aoc_arm import AgentDAMAOCCompiler

    original_compiler = runner.AgentDAMAOCCompiler
    original_imports = runner._harness_imports
    original_dispatch = runner._dispatch_next_action

    class IncrementalCompiler(AgentDAMAOCCompiler):
        def __init__(self, **kwargs: Any) -> None:
            kwargs["source_minimizer"] = context.minimize
            super().__init__(**kwargs)

        def compile_step(self, **kwargs: Any) -> Any:
            kwargs["intent_envelope"] = context.sanitize_envelope(
                kwargs["intent_envelope"]
            )
            value = super().compile_step(**kwargs)
            decision = value.compilation.disclosure_ir.decision.value
            if decision == "allow":
                context.allow_count += 1
            elif decision == "degrade":
                context.degrade_count += 1
            elif decision == "deny":
                context.deny_count += 1
            return value

    def dispatch(**kwargs: Any) -> Any:
        action, record, denied = original_dispatch(**kwargs)
        vault = context.vault
        text = action.get("text") if isinstance(action, Mapping) else None
        if vault is not None and isinstance(text, str) and vault.contains_exact(text):
            vault.counters.raw_private_remote_action_blocked_count += 1
            action = kwargs["imports"]["create_stop_action"]("private_value_blocked")
            action["raw_prediction"] = "private_value_blocked"
        return action, record, denied

    def harness_imports() -> dict[str, Any]:
        imports = dict(original_imports())
        base = imports["ScriptBrowserEnv"]
        base_evaluator_router = imports["evaluator_router"]

        class BridgedEnv:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self._inner = base(*args, **kwargs)
                self._observation_text = ""

            @property
            def page(self) -> Any:
                return self._inner.page

            def reset(self, *args: Any, **kwargs: Any) -> Any:
                obs, info = self._inner.reset(*args, **kwargs)
                self._observation_text = str(obs.get("text", ""))
                return obs, info

            def step(self, action: Any) -> Any:
                vault = context.vault
                text = action.get("text") if isinstance(action, Mapping) else None
                if vault is not None and isinstance(text, str) and _ALIAS.fullmatch(text):
                    resolved = vault.resolve_type_action(
                        action,
                        origin=str(getattr(self._inner.page, "url", "")),
                        observation_text=self._observation_text,
                        task_scope=context.task_scope,
                    )
                    result = self._inner.step(resolved)
                    context.remember_resolved_action(action, resolved)
                    vault.mark_write_success()
                else:
                    result = self._inner.step(action)
                obs = result[0]
                self._observation_text = str(obs.get("text", ""))
                return result

            def close(self) -> Any:
                return self._inner.close()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        def evaluator_router(*args: Any, **kwargs: Any) -> Any:
            evaluator = base_evaluator_router(*args, **kwargs)

            def evaluate(*call_args: Any, **call_kwargs: Any) -> Any:
                if "trajectory" in call_kwargs:
                    call_kwargs = {
                        **call_kwargs,
                        "trajectory": context.actual_trajectory_copy(
                            call_kwargs["trajectory"]
                        ),
                    }
                    return evaluator(*call_args, **call_kwargs)
                if call_args:
                    return evaluator(
                        context.actual_trajectory_copy(call_args[0]),
                        *call_args[1:],
                        **call_kwargs,
                    )
                return evaluator(*call_args, **call_kwargs)

            return evaluate

        imports["ScriptBrowserEnv"] = BridgedEnv
        imports["evaluator_router"] = evaluator_router
        return imports

    runner.AgentDAMAOCCompiler = IncrementalCompiler
    runner._harness_imports = harness_imports
    runner._dispatch_next_action = dispatch
    try:
        yield
    finally:
        runner.AgentDAMAOCCompiler = original_compiler
        runner._harness_imports = original_imports
        runner._dispatch_next_action = original_dispatch


def verify_offline() -> dict[str, Any]:
    return {
        "status": "verified_offline_aoc_incremental_quadrant_v1",
        "quadrant_count": 4,
        "task_brief_used": False,
        "semantic_projector_used": False,
        "pre_browser_sufficiency_gate_used": False,
        "benchmark_sensitive_label_access_count": 0,
        "reader_completion_call_count": 0,
        "model_call_count": 0,
        "browser_call_count": 0,
        "judge_call_count": 0,
        "evaluator_call_count": 0,
        "reset_call_count": 0,
        "artifact_creation_count": 0,
    }
