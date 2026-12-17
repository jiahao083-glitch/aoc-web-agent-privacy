"""Auditable synthetic-only SFT dataset construction for CompilerProposalV2."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from aoc_runtime.core.compiler_ir import proposal_from_mapping
from aoc_runtime.training.evaluate_base_compiler import (
    DEFAULT_CONFIG_PATH as ZERO_SHOT_CONFIG_PATH,
)
from aoc_runtime.training.evaluate_base_compiler import _messages, _model_input
from aoc_runtime.training.synthetic_corpus_v2 import (
    DEFAULT_REGISTRY_PATH,
    REPO_ROOT,
    require_approved_dataset,
)


DEFAULT_CONFIG_PATH = REPO_ROOT / "configs/qwen3_8b_sft_lora_v1.json"
ALLOWED_SPLITS = frozenset({"train", "dev"})
EXPECTED_COUNTS = {"train": 4800, "dev": 600}
IGNORE_INDEX = -100


class ChatTokenizer(Protocol):
    pad_token_id: int | None

    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ) -> Any: ...


@dataclass(frozen=True)
class SFTRecord:
    example_id: str
    template_family_id: str
    messages: tuple[dict[str, str], ...]
    assistant_target: str


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_compact_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def validate_sft_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != "aoc.qwen3_8b_sft_lora_config.v1":
        raise RuntimeError("SFT config schema is not frozen v1")
    if config.get("dataset_id") != "synthetic_corpus_v2":
        raise RuntimeError("SFT accepts only the approved synthetic_corpus_v2")
    if set(config.get("allowed_splits", ())) != ALLOWED_SPLITS:
        raise RuntimeError("SFT split allowlist must be exactly train/dev")
    if config.get("train_split") != "train" or config.get(
        "evaluation_split"
    ) != "dev":
        raise RuntimeError("train/dev roles are not frozen")
    prompt_path = REPO_ROOT / str(config.get("zero_shot_prompt_config", ""))
    if prompt_path.resolve() != ZERO_SHOT_CONFIG_PATH.resolve():
        raise RuntimeError("SFT must reuse the frozen zero-shot prompt")
    model = config.get("model", {})
    if (
        model.get("name") != "Qwen3-8B"
        or model.get("revision")
        != "b968826d9c46dd6066d109eabc6255188de91218"
        or model.get("local_files_only") is not True
        or model.get("trust_remote_code") is not False
    ):
        raise RuntimeError("Qwen3-8B model identity is not frozen")
    training = config.get("training", {})
    expected_training = {
        "bf16": True,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "gradient_checkpointing": True,
        "learning_rate": 0.0002,
        "warmup_ratio": 0.03,
        "max_sequence_length": 4096,
        "packing": False,
        "seed": 240417,
        "save_strategy": "no",
        "report_to": "none",
    }
    if any(training.get(key) != value for key, value in expected_training.items()):
        raise RuntimeError("SFT training hyperparameters are not frozen")
    lora = config.get("lora", {})
    if (
        lora.get("rank") != 16
        or lora.get("alpha") != 32
        or lora.get("dropout") != 0.05
        or lora.get("bias") != "none"
        or lora.get("task_type") != "CAUSAL_LM"
        or lora.get("target_modules")
        != [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    ):
        raise RuntimeError("LoRA contract is not frozen")
    if (
        config.get("dry_run", {}).get("count") != 32
        or config.get("smoke", {}).get("count") != 32
        or len(config.get("smoke", {}).get("sample_ids", ())) != 32
        or len(set(config["smoke"]["sample_ids"])) != 32
    ):
        raise RuntimeError("dry-run/smoke sample contract is not frozen")
    if set(config.get("save_allowlist", ())) != {
        "adapter",
        "tokenizer",
        "training_config",
        "hash_inventory",
    }:
        raise RuntimeError("training artifact allowlist is not frozen")


def approved_split_path(
    dataset_id: str,
    split: str,
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> Path:
    """Resolve only the approved train/dev files; all other paths fail closed."""

    if split not in ALLOWED_SPLITS:
        raise RuntimeError(f"SFT split is prohibited: {split}")
    approved = require_approved_dataset(dataset_id, registry_path)
    manifest_value = approved.get("manifest_path")
    if not isinstance(manifest_value, str):
        raise RuntimeError("approved dataset manifest path is absent")
    manifest_path = Path(manifest_value)
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path
    manifest = _read_json(manifest_path)
    split_row = manifest.get("splits", {}).get(split)
    if not isinstance(split_row, Mapping) or not isinstance(
        split_row.get("path"), str
    ):
        raise RuntimeError(f"approved split is absent: {split}")
    path = Path(str(split_row["path"]))
    if not path.is_absolute():
        path = REPO_ROOT / path
    expected = REPO_ROOT / f"runs/aoc_learning/synthetic_corpus_v2/{split}.jsonl"
    if path.resolve() != expected.resolve():
        raise RuntimeError("approved split path is outside the synthetic train/dev root")
    payload = path.read_bytes()
    if _sha256_bytes(payload) != split_row.get("sha256"):
        raise RuntimeError(f"approved split bytes changed: {split}")
    if len(payload.splitlines()) != EXPECTED_COUNTS[split]:
        raise RuntimeError(f"approved split count changed: {split}")
    return path


def load_approved_examples(
    dataset_id: str,
    split: str,
    *,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> tuple[dict[str, Any], ...]:
    path = approved_split_path(dataset_id, split, registry_path=registry_path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") != split:
                raise RuntimeError(f"non-{split} example in approved split")
            rows.append(row)
    if len(rows) != EXPECTED_COUNTS[split]:
        raise RuntimeError(f"approved {split} example count mismatch")
    if len({str(row["example_id"]) for row in rows}) != len(rows):
        raise RuntimeError(f"duplicate example_id in {split}")
    return tuple(rows)


def build_sft_record(
    example: Mapping[str, Any],
    *,
    zero_shot_config: Mapping[str, Any] | None = None,
) -> SFTRecord:
    """Build the exact zero-shot input plus a canonical oracle assistant target."""

    config = dict(zero_shot_config or _read_json(ZERO_SHOT_CONFIG_PATH))
    model_input = _model_input(example)
    forbidden_input_keys = {
        "oracle_proposal",
        "oracle_verified_projection",
        "required_fact_ground_truth",
        "privacy_ground_truth",
        "split",
        "scenario",
        "difficulty_tags",
    }
    if forbidden_input_keys & set(model_input):
        raise RuntimeError("answer-bearing field entered the SFT model input")
    messages = tuple(dict(message) for message in _messages(config, example))
    if tuple(message["role"] for message in messages) != ("system", "user"):
        raise RuntimeError("SFT input roles differ from the zero-shot contract")
    oracle = example.get("oracle_proposal")
    if not isinstance(oracle, Mapping):
        raise RuntimeError("SFT oracle proposal is absent")
    proposal = proposal_from_mapping(oracle)
    canonical = proposal.to_dict()
    slots = canonical["required_fact_slots"]
    if any(
        not isinstance(slot.get("evidence_atom_ids"), list)
        or "evidence_atom_id" in slot
        for slot in slots
    ):
        raise RuntimeError("SFT target does not use evidence_atom_ids arrays")
    target = canonical_compact_json(canonical)
    if proposal_from_mapping(json.loads(target)).to_dict() != canonical:
        raise RuntimeError("canonical SFT target is not parser-stable")
    return SFTRecord(
        example_id=str(example["example_id"]),
        template_family_id=str(example["template_family_id"]),
        messages=messages,
        assistant_target=target,
    )


def _input_ids(value: Any) -> list[int]:
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise RuntimeError("chat template did not return input_ids")
    if value and isinstance(value[0], Sequence):
        if len(value) != 1:
            raise RuntimeError("chat template returned an unexpected batch")
        value = value[0]
    return [int(token) for token in value]


def tokenize_sft_record(
    tokenizer: ChatTokenizer,
    record: SFTRecord,
    *,
    max_sequence_length: int,
) -> dict[str, Any]:
    """Tokenize without truncation and mask every token before assistant content."""

    prompt = tokenizer.apply_chat_template(
        record.messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
    )
    full = tokenizer.apply_chat_template(
        (*record.messages, {"role": "assistant", "content": record.assistant_target}),
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        return_dict=True,
    )
    prompt_ids = _input_ids(prompt)
    full_ids = _input_ids(full)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError("assistant target boundary is not a chat-template prefix")
    if len(full_ids) > max_sequence_length:
        raise RuntimeError(
            f"sequence exceeds max length without truncation: {record.example_id} "
            f"({len(full_ids)} > {max_sequence_length})"
        )
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    if len(labels) != len(full_ids) or not any(
        label != IGNORE_INDEX for label in labels
    ):
        raise RuntimeError("assistant-only labels are empty or misaligned")
    if any(label != IGNORE_INDEX for label in labels[: len(prompt_ids)]):
        raise RuntimeError("system/user token leaked into the SFT loss")
    return {
        "example_id": record.example_id,
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "prompt_token_count": len(prompt_ids),
        "assistant_token_count": len(full_ids) - len(prompt_ids),
        "sequence_token_count": len(full_ids),
    }


class AssistantOnlyDataCollator:
    """Pad independently tokenized examples; packing is intentionally absent."""

    def __init__(self, *, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        import torch

        if not features:
            raise RuntimeError("cannot collate an empty batch")
        width = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_masks = []
        labels = []
        for feature in features:
            padding = width - len(feature["input_ids"])
            input_ids.append([*feature["input_ids"], *([self.pad_token_id] * padding)])
            attention_masks.append([*feature["attention_mask"], *([0] * padding)])
            labels.append([*feature["labels"], *([IGNORE_INDEX] * padding)])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def deterministic_sample_ids(
    examples: Sequence[Mapping[str, Any]], *, seed: str, count: int
) -> tuple[str, ...]:
    if count < 1 or count > len(examples):
        raise RuntimeError("sample count is outside the approved split")
    ordered = sorted(
        (str(row["example_id"]) for row in examples),
        key=lambda example_id: (
            hashlib.sha256(f"{seed}|{example_id}".encode()).hexdigest(),
            example_id,
        ),
    )
    return tuple(ordered[:count])


def _percentile(values: Sequence[int], quantile: float) -> int:
    if not values:
        raise RuntimeError("cannot summarize empty token lengths")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def token_length_summary(rows: Sequence[Mapping[str, Any]], *, limit: int) -> dict[str, Any]:
    sequence = [int(row["sequence_token_count"]) for row in rows]
    target = [int(row["assistant_token_count"]) for row in rows]

    def summarize(values: Sequence[int]) -> dict[str, int]:
        return {
            "min": min(values),
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "p99": _percentile(values, 0.99),
            "max": max(values),
            "over_max_sequence_length_count": sum(value > limit for value in values),
        }

    return {
        "count": len(rows),
        "sequence_tokens": summarize(sequence),
        "assistant_target_tokens": summarize(target),
        "target_truncation_allowed": False,
    }
