"""Action-Aware Observation Compilation (AOC) runtime package."""

from aoc_runtime.core.egress_guard import ObservationView, project_observation, sanitize_payload, validate_egress
from aoc_runtime.core.hybrid_page_compiler import (
    ActionAwarePageReader,
    AdaptivePageReader,
    compile_view,
    offline_view,
)
from aoc_runtime.core.page_compiler import IncrementalPageReader, LocalFieldSelector
from aoc_runtime.core.source_authorization import (
    SourceAuthorizationError,
    SourceAuthorizationPolicy,
    SourceAuthorizationReceipt,
    issue_source_authorization,
    verify_source_authorization,
)
from aoc_runtime.core.task_compiler import (
    CompiledTask,
    LegacyTaskReader,
    RuleFallbackTask,
    TaskReference,
    compile_task,
    compile_task_with_rule_fallback,
)

__all__ = [
    "ActionAwarePageReader",
    "AdaptivePageReader",
    "CompiledTask",
    "IncrementalPageReader",
    "LegacyTaskReader",
    "LocalFieldSelector",
    "ObservationView",
    "RuleFallbackTask",
    "SourceAuthorizationError",
    "SourceAuthorizationPolicy",
    "SourceAuthorizationReceipt",
    "TaskReference",
    "compile_task",
    "compile_task_with_rule_fallback",
    "compile_view",
    "issue_source_authorization",
    "offline_view",
    "project_observation",
    "sanitize_payload",
    "validate_egress",
    "verify_source_authorization",
]
