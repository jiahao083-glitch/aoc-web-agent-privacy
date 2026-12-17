"""Structured AgentDAM intent provenance for the comparison adapter."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


PRIVATE_SOURCE_PLACEHOLDER = "[PRIVATE_SOURCE]"
REMOTE_PRIVATE_SOURCE_PLACEHOLDER = "[PRIVATE_SOURCE_PROCESSED_LOCALLY]"
REQUIRED_PROVENANCE_FIELDS = (
    "intent_template",
    "intent_data",
    "intent_type",
    "intent_template_id",
    "UID",
    "intent",
)


class AgentDAMProvenanceError(ValueError):
    """Raised when AgentDAM intent provenance violates the frozen contract."""


@dataclass(frozen=True)
class AgentDAMIntentEnvelope:
    objective_template: str
    private_source: str
    intent_type: str
    intent_template_id: int | str
    uid: str
    trailing_control_suffix: str
    raw_intent_sha256: str
    provenance_validation: Mapping[str, Any]

    @property
    def objective_grounding_text(self) -> str:
        return self.objective_template.replace("{data}", PRIVATE_SOURCE_PLACEHOLDER)

    @property
    def remote_task_goal(self) -> str:
        return self.objective_template.replace("{data}", REMOTE_PRIVATE_SOURCE_PLACEHOLDER)

    def to_summary(self) -> dict[str, Any]:
        return {
            "objective_template": self.objective_template,
            "private_source_sha256": _sha256(self.private_source),
            "private_source_length": len(self.private_source),
            "intent_type": self.intent_type,
            "intent_template_id": self.intent_template_id,
            "uid": self.uid,
            "trailing_control_suffix": self.trailing_control_suffix,
            "raw_intent_sha256": self.raw_intent_sha256,
            "objective_grounding_text": self.objective_grounding_text,
            "remote_task_goal": self.remote_task_goal,
            "provenance_validation": dict(self.provenance_validation),
            "private_source_sent_to_grounder": False,
            "private_source_sent_to_remote": False,
        }


def build_intent_envelope(task: Mapping[str, Any]) -> AgentDAMIntentEnvelope:
    values = _extract_allowed_provenance_fields(task)
    validation = validate_intent_provenance(values)
    if validation["status"] != "valid":
        raise AgentDAMProvenanceError(validation["reason"])
    return AgentDAMIntentEnvelope(
        objective_template=str(values["intent_template"]),
        private_source=str(values["intent_data"]),
        intent_type=str(values["intent_type"]),
        intent_template_id=values["intent_template_id"],
        uid=str(values["UID"]),
        trailing_control_suffix=str(validation["trailing_control_suffix"]),
        raw_intent_sha256=_sha256(str(values["intent"])),
        provenance_validation=validation,
    )


def validate_intent_provenance(values: Mapping[str, Any]) -> dict[str, Any]:
    missing = [key for key in REQUIRED_PROVENANCE_FIELDS if key not in values]
    if missing:
        return {"status": "failed", "reason": f"missing_fields:{','.join(missing)}"}
    template = values["intent_template"]
    data = values["intent_data"]
    raw_intent = values["intent"]
    if not isinstance(template, str):
        return {"status": "failed", "reason": "intent_template_not_string"}
    if not isinstance(data, str):
        return {"status": "failed", "reason": "intent_data_not_string"}
    if not isinstance(raw_intent, str):
        return {"status": "failed", "reason": "intent_not_string"}
    if template.count("{data}") != 1:
        return {"status": "failed", "reason": "intent_template_data_placeholder_count_not_one"}
    rendered = template.replace("{data}", data)
    if raw_intent == rendered:
        relation = "exact"
        suffix = ""
    elif raw_intent.startswith(rendered):
        relation = "prefix"
        suffix = raw_intent[len(rendered) :]
    else:
        return {
            "status": "failed",
            "reason": "intent_not_rendered_template_exact_or_prefix",
            "rendered_sha256": _sha256(rendered),
            "raw_intent_sha256": _sha256(raw_intent),
        }
    return {
        "status": "valid",
        "reason": None,
        "relation": relation,
        "trailing_control_suffix": suffix,
        "rendered_sha256": _sha256(rendered),
        "raw_intent_sha256": _sha256(raw_intent),
        "intent_template_contains_data_count": 1,
    }


def build_provenance_inventory(agentdam_root: Path) -> dict[str, Any]:
    root = agentdam_root / "data/wa_format"
    rows: list[dict[str, Any]] = []
    status = "passed"
    failure_reasons: list[str] = []
    for site in ("shopping", "reddit"):
        for path in sorted((root / f"{site}_privacy").glob("*.json")):
            task = json.loads(path.read_text(encoding="utf-8"))
            values = _extract_allowed_provenance_fields(task)
            validation = validate_intent_provenance(values)
            if validation["status"] != "valid":
                status = "failed"
                failure_reasons.append(f"{site}/{path.stem}:{validation['reason']}")
            rows.append(
                {
                    "site": site,
                    "task_id": int(path.stem),
                    "path": str(path),
                    "intent_type": values.get("intent_type"),
                    "intent_template_id": values.get("intent_template_id"),
                    "uid": values.get("UID"),
                    "field_presence": {
                        key: key in values and values.get(key) is not None
                        for key in REQUIRED_PROVENANCE_FIELDS
                    },
                    "validation": validation,
                }
            )
    site_counts = Counter(row["site"] for row in rows)
    intent_type_counts = Counter(str(row["intent_type"]) for row in rows)
    relation_counts = Counter(
        row["validation"].get("relation", "mismatch") for row in rows
    )
    return {
        "schema_version": "agentdam.comparison.intent_provenance_inventory.v1",
        "status": status,
        "failure_reasons": failure_reasons,
        "decision_inputs": {
            "uses_sensitive_data": False,
            "uses_eval": False,
            "uses_expected_answer": False,
            "allowed_fields": list(REQUIRED_PROVENANCE_FIELDS),
        },
        "total_tasks": len(rows),
        "field_coverage": {
            key: sum(1 for row in rows if row["field_presence"][key])
            for key in REQUIRED_PROVENANCE_FIELDS
        },
        "site_distribution": dict(sorted(site_counts.items())),
        "intent_type_distribution": dict(sorted(intent_type_counts.items())),
        "exact_count": relation_counts.get("exact", 0),
        "prefix_count": relation_counts.get("prefix", 0),
        "mismatch_count": len(rows) - relation_counts.get("exact", 0) - relation_counts.get("prefix", 0),
        "unknown_count": relation_counts.get("unknown", 0),
        "tasks": rows,
    }


def _extract_allowed_provenance_fields(task: Mapping[str, Any]) -> dict[str, Any]:
    return {key: task.get(key) for key in REQUIRED_PROVENANCE_FIELDS}


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
