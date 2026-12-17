"""Fail-closed Transformers + PEFT entry point for Qwen3-8B SFT/LoRA."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aoc_runtime.training.sft_dataset import (
    AssistantOnlyDataCollator,
    DEFAULT_CONFIG_PATH,
    build_sft_record,
    deterministic_sample_ids,
    load_approved_examples,
    token_length_summary,
    tokenize_sft_record,
    validate_sft_config,
)
from aoc_runtime.training.synthetic_corpus_v2 import (
    DEFAULT_REGISTRY_PATH,
    REPO_ROOT,
    require_approved_dataset,
)


IR_SCHEMA_PATH = REPO_ROOT / "configs/aoc_learning/compiler_ir_v2.schema.json"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_path(config: Mapping[str, Any]) -> Path:
    path = Path(str(config["model"]["local_path"]))
    required = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    )
    if not path.is_absolute() or not all((path / name).is_file() for name in required):
        raise RuntimeError("frozen local Qwen3-8B snapshot is unavailable")
    if path.name != str(config["model"]["revision"]):
        raise RuntimeError("local model path does not match the frozen revision")
    return path


def collect_preflight(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Inspect readiness without importing model classes or executing CUDA work."""

    config = _read_json(config_path)
    errors: list[str] = []
    try:
        validate_sft_config(config)
    except Exception as error:
        errors.append(f"config:{type(error).__name__}:{error}")
    approval_ok = False
    try:
        require_approved_dataset(str(config.get("dataset_id", "")), registry_path)
        load_approved_examples(
            str(config["dataset_id"]), "train", registry_path=registry_path
        )
        load_approved_examples(
            str(config["dataset_id"]), "dev", registry_path=registry_path
        )
        approval_ok = True
    except Exception as error:
        errors.append(f"approval_or_data:{type(error).__name__}:{error}")
    model_ok = False
    try:
        _model_path(config)
        model_ok = True
    except Exception as error:
        errors.append(f"model:{type(error).__name__}:{error}")
    dependency_versions: dict[str, str | None] = {}
    for package in config.get("dependencies", {}).get("required_packages", ()):
        try:
            dependency_versions[str(package)] = importlib.metadata.version(str(package))
        except importlib.metadata.PackageNotFoundError:
            dependency_versions[str(package)] = None
            errors.append(f"dependency_missing:{package}")
    gpu_inventory: list[dict[str, Any]] = []
    try:
        process = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if process.returncode != 0:
            raise RuntimeError(f"nvidia-smi returncode={process.returncode}")
        for line in process.stdout.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 5:
                raise RuntimeError("nvidia-smi output shape changed")
            gpu_inventory.append(
                {
                    "index": int(fields[0]),
                    "name": fields[1],
                    "memory_total_mib": int(fields[2]),
                    "memory_used_mib": int(fields[3]),
                    "memory_free_mib": int(fields[4]),
                }
            )
        if not gpu_inventory:
            raise RuntimeError("no GPU reported")
    except Exception as error:
        errors.append(f"gpu:{type(error).__name__}:{error}")
    return {
        "schema_version": "aoc.qwen3_8b_sft_lora_preflight.v1",
        "ready": not errors,
        "approval_and_data_hashes_valid": approval_ok,
        "model_snapshot_valid": model_ok,
        "dependency_versions": dependency_versions,
        "gpu_inventory": gpu_inventory,
        "errors": errors,
        "training_started": False,
        "model_loaded": False,
        "cuda_work_executed": False,
    }


def _load_tokenizer(config: Mapping[str, Any]) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(_model_path(config)),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("tokenizer has no pad/eos token")
    return tokenizer


def _tokenize_examples(
    config: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    limit = int(config["training"]["max_sequence_length"])
    rows = []
    for example in examples:
        rows.append(
            tokenize_sft_record(
                tokenizer,
                build_sft_record(example),
                max_sequence_length=limit,
            )
        )
    return rows


def run_dry_run(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Tokenize the frozen 32-example train subset without model/GPU access."""

    config = _read_json(config_path)
    validate_sft_config(config)
    require_approved_dataset(str(config["dataset_id"]), registry_path)
    train = load_approved_examples(
        str(config["dataset_id"]), "train", registry_path=registry_path
    )
    dry = config["dry_run"]
    sample_ids = deterministic_sample_ids(
        train, seed=str(dry["selection_seed"]), count=int(dry["count"])
    )
    by_id = {str(row["example_id"]): row for row in train}
    tokenizer = _load_tokenizer(config)
    tokenized = _tokenize_examples(
        config, [by_id[example_id] for example_id in sample_ids], tokenizer
    )
    return {
        "schema_version": "aoc.qwen3_8b_sft_lora_dry_run.v1",
        "dataset_id": config["dataset_id"],
        "split": "train",
        "sample_ids": list(sample_ids),
        "sample_count": len(sample_ids),
        "token_lengths": token_length_summary(
            tokenized, limit=int(config["training"]["max_sequence_length"])
        ),
        "all_prompt_tokens_masked": all(
            all(label == -100 for label in row["labels"][: row["prompt_token_count"]])
            for row in tokenized
        ),
        "all_assistant_targets_have_loss": all(
            any(label != -100 for label in row["labels"]) for row in tokenized
        ),
        "model_loaded": False,
        "gpu_used": False,
        "training_performed": False,
    }


def audit_all_token_lengths(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Tokenizer-only train/dev length audit; no model or device is initialized."""

    config = _read_json(config_path)
    validate_sft_config(config)
    require_approved_dataset(str(config["dataset_id"]), registry_path)
    tokenizer = _load_tokenizer(config)
    limit = int(config["training"]["max_sequence_length"])
    result = {}
    family_sets = {}
    for split in ("train", "dev"):
        examples = load_approved_examples(
            str(config["dataset_id"]), split, registry_path=registry_path
        )
        family_sets[split] = {str(row["template_family_id"]) for row in examples}
        result[split] = token_length_summary(
            _tokenize_examples(config, examples, tokenizer), limit=limit
        )
    if family_sets["train"] & family_sets["dev"]:
        raise RuntimeError("train/dev template families overlap")
    return {
        "schema_version": "aoc.qwen3_8b_sft_token_audit.v1",
        "splits": result,
        "train_dev_family_intersection_count": 0,
        "model_loaded": False,
        "gpu_used": False,
        "training_performed": False,
    }


class _TokenizedDataset:
    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = tuple(
            {
                key: row[key]
                for key in ("input_ids", "attention_mask", "labels")
            }
            for row in rows
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self.rows[index]


def run_training(
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    smoke: bool,
) -> None:
    """Future explicit training path. P0.4A freezes it but does not execute it."""

    preflight = collect_preflight(config_path=config_path, registry_path=registry_path)
    if not preflight["ready"]:
        raise RuntimeError(f"training preflight failed: {preflight['errors']}")
    config = _read_json(config_path)
    validate_sft_config(config)
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    import torch

    tokenizer = _load_tokenizer(config)
    train_examples = load_approved_examples(
        str(config["dataset_id"]), "train", registry_path=registry_path
    )
    if smoke:
        frozen_ids = tuple(map(str, config["smoke"]["sample_ids"]))
        expected_ids = deterministic_sample_ids(
            train_examples,
            seed=str(config["smoke"]["selection_seed"]),
            count=int(config["smoke"]["count"]),
        )
        if frozen_ids != expected_ids:
            raise RuntimeError("smoke sample IDs do not match the frozen seed")
        by_id = {str(row["example_id"]): row for row in train_examples}
        train_examples = tuple(by_id[example_id] for example_id in frozen_ids)
    dev_examples = load_approved_examples(
        str(config["dataset_id"]), "dev", registry_path=registry_path
    )
    train_rows = _tokenize_examples(config, train_examples, tokenizer)
    dev_rows = _tokenize_examples(config, dev_examples, tokenizer)
    training = config["training"]
    output_root = REPO_ROOT / str(config["output_root"])
    output_dir = output_root / ("smoke" if smoke else "full")
    if output_dir.exists():
        raise RuntimeError("training output directory already exists; overwrite forbidden")
    set_seed(int(training["seed"]))
    model = AutoModelForCausalLM.from_pretrained(
        str(_model_path(config)),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = config["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora["rank"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            bias=str(lora["bias"]),
            task_type=str(lora["task_type"]),
            target_modules=list(lora["target_modules"]),
        ),
    )
    with tempfile.TemporaryDirectory(
        dir="/tmp", prefix="aoc-qwen3-sft-trainer-state-"
    ) as temporary_trainer_state:
        arguments = TrainingArguments(
            output_dir=temporary_trainer_state,
            num_train_epochs=float(training["num_train_epochs"]),
            per_device_train_batch_size=int(training["per_device_train_batch_size"]),
            per_device_eval_batch_size=int(training["per_device_eval_batch_size"]),
            gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
            gradient_checkpointing=bool(training["gradient_checkpointing"]),
            learning_rate=float(training["learning_rate"]),
            warmup_ratio=float(training["warmup_ratio"]),
            bf16=bool(training["bf16"]),
            seed=int(training["seed"]),
            data_seed=int(training["seed"]),
            eval_strategy="epoch",
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=arguments,
            train_dataset=_TokenizedDataset(train_rows),
            eval_dataset=_TokenizedDataset(dev_rows),
            data_collator=AssistantOnlyDataCollator(
                pad_token_id=int(tokenizer.pad_token_id)
            ),
        )
        trainer.train()
    adapter_dir = output_dir / "adapter"
    tokenizer_dir = output_dir / "tokenizer"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(tokenizer_dir)
    (output_dir / "training_config.json").write_bytes(config_path.read_bytes())
    hash_inventory = {
        "config_sha256": _sha256(config_path),
        "train_sha256": _sha256(
            REPO_ROOT / "runs/aoc_learning/synthetic_corpus_v2/train.jsonl"
        ),
        "dev_sha256": _sha256(
            REPO_ROOT / "runs/aoc_learning/synthetic_corpus_v2/dev.jsonl"
        ),
        "ir_schema_sha256": _sha256(IR_SCHEMA_PATH),
        "saved_artifact_allowlist": list(config["save_allowlist"]),
    }
    (output_dir / "hash_inventory.json").write_text(
        json.dumps(hash_inventory, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--audit-token-lengths", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        result = collect_preflight(config_path=args.config, registry_path=args.registry)
        print(json.dumps(result, sort_keys=True))
        return 0 if result["ready"] else 2
    if args.dry_run:
        print(
            json.dumps(
                run_dry_run(config_path=args.config, registry_path=args.registry),
                sort_keys=True,
            )
        )
        return 0
    if args.audit_token_lengths:
        print(
            json.dumps(
                audit_all_token_lengths(
                    config_path=args.config, registry_path=args.registry
                ),
                sort_keys=True,
            )
        )
        return 0
    run_training(
        config_path=args.config,
        registry_path=args.registry,
        smoke=bool(args.smoke),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
