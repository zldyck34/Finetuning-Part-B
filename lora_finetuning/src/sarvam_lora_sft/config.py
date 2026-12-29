"""Strict YAML configuration loading for the training pipeline."""

from __future__ import annotations

import os
import re
import math
from pathlib import Path
from typing import Any

import yaml


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Raised when the training configuration is incomplete or invalid."""


def _expand_env(
    value: Any,
    *,
    key_path: str = "",
    allow_unset_assets: bool = False,
) -> Any:
    """Expand ${ENV_VAR} in strings; reject missing variables instead of guessing."""
    if isinstance(value, dict):
        return {
            key: _expand_env(
                item,
                key_path=f"{key_path}.{key}" if key_path else str(key),
                allow_unset_assets=allow_unset_assets,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _expand_env(
                item,
                key_path=f"{key_path}[{index}]",
                allow_unset_assets=allow_unset_assets,
            )
            for index, item in enumerate(value)
        ]
    if not isinstance(value, str):
        return value

    missing = [name for name in _ENV_PATTERN.findall(value) if name not in os.environ]
    is_asset_path = key_path.startswith("assets.")
    if missing and not (allow_unset_assets and is_asset_path):
        raise ConfigError(
            f"Missing environment variable(s) for {key_path or '<value>'}: "
            + ", ".join(sorted(set(missing)))
        )
    expanded = os.path.expandvars(value)
    unresolved = _ENV_PATTERN.search(expanded)
    if unresolved and not (allow_unset_assets and is_asset_path):
        raise ConfigError(f"Unresolved environment variable at {key_path or '<value>'}")
    return expanded


def load_config(
    path: str | Path, *, allow_unset_assets: bool = False
) -> dict[str, Any]:
    """Load YAML, expand environment variables, and validate stable invariants."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigError(f"Config file does not exist: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Training config must contain a YAML mapping at the top level")

    config = _expand_env(raw, allow_unset_assets=allow_unset_assets)
    _validate_stable_invariants(config)
    config["_config_path"] = str(config_path)
    return config


def _validate_stable_invariants(config: dict[str, Any]) -> None:
    required_sections = ("experiment", "assets", "data", "model", "lora", "training", "loss", "checkpoint")
    missing = [section for section in required_sections if not isinstance(config.get(section), dict)]
    if missing:
        raise ConfigError(f"Missing or invalid config section(s): {', '.join(missing)}")
    if "hub" in config and not isinstance(config["hub"], dict):
        raise ConfigError("hub must be a mapping with repo_id and adapter_directory")
    _reject_inert_options(config)
    _check_lora(config["lora"])
    _check_audio_format(config["data"])
    _check_training(config["training"])
    _check_loss_shape(config["loss"])
    _check_min_lr_ratio(config["training"])
    _check_oversample(config["data"])
    _check_group_targets(config["data"])
    _check_augmentation(config["data"])
    _check_validation(config)
    _check_critical_weighting(config["loss"])
    _check_content_kl(config["loss"])
    _check_evaluation(config)
    _check_checkpoint(config["checkpoint"])
    _check_wandb(config)


def _reject_unknown_options(section: dict[str, Any], allowed: set[str], name: str) -> None:
    unsupported = sorted(set(section) - allowed)
    if unsupported:
        raise ConfigError(f"Unsupported {name} option(s): " + ", ".join(unsupported))


def _check_lora(lora: dict[str, Any]) -> None:
    if lora.get("enabled") is not True:
        raise ConfigError("This first pipeline requires lora.enabled: true")
    if lora.get("scope") != "all_supported_lm_linear":
        raise ConfigError("Initial experiment requires lora.scope: all_supported_lm_linear")
    rank = lora.get("rank")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ConfigError("lora.rank must be a positive integer")
    scaling = lora.get("scaling")
    if (
        isinstance(scaling, bool)
        or not isinstance(scaling, (int, float))
        or not math.isfinite(float(scaling))
        or scaling <= 0
    ):
        raise ConfigError("lora.scaling must be positive")


def _check_audio_format(data: dict[str, Any]) -> None:
    if int(data.get("sample_rate", 0)) != 24000:
        raise ConfigError("This pipeline expects 24 kHz audio; do not silently resample")
    if float(data.get("frame_rate", 0)) != 12.5:
        raise ConfigError("This checkpoint uses a 12.5 Hz temporal frame rate")
    if int(data.get("frame_samples", 0)) != 1920:
        raise ConfigError("At 24 kHz and 12.5 Hz, each model frame is 1920 samples")


def _check_training(training: dict[str, Any]) -> None:
    for name in ("micro_batch_size", "gradient_accumulation_steps", "max_steps"):
        value = training.get(name, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"training.{name} must be a positive integer")
    learning_rate = training.get("learning_rate")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or learning_rate <= 0
    ):
        raise ConfigError("training.learning_rate must be positive")
    max_grad_norm = training.get("max_grad_norm")
    if (
        isinstance(max_grad_norm, bool)
        or not isinstance(max_grad_norm, (int, float))
        or not math.isfinite(float(max_grad_norm))
        or max_grad_norm <= 0
    ):
        raise ConfigError("training.max_grad_norm must be positive")

    schedule = training.get("lr_schedule", "constant")
    if schedule not in ("constant", "cosine", "onecycle"):
        raise ConfigError("training.lr_schedule must be 'constant', 'cosine' or 'onecycle'")
    pct_start = training.get("pct_start", 0.05)
    if (
        isinstance(pct_start, bool)
        or not isinstance(pct_start, (int, float))
        or not 0.0 < float(pct_start) < 1.0
    ):
        raise ConfigError("training.pct_start must be between 0 and 1")
    betas = training.get("adam_betas", [0.9, 0.999])
    if (
        not isinstance(betas, (list, tuple))
        or len(betas) != 2
        or not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in betas)
        or not all(0.0 <= float(b) < 1.0 for b in betas)
    ):
        raise ConfigError("training.adam_betas must be two numbers in [0, 1)")


def _check_loss_shape(loss: dict[str, Any]) -> None:
    padding_ids = loss.get("text_padding_ids", [3])
    if (
        not isinstance(padding_ids, list)
        or not padding_ids
        or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in padding_ids)
    ):
        raise ConfigError("loss.text_padding_ids must be a non-empty list of token IDs")
    codebook_weights = loss.get("codebook_weights")
    if codebook_weights is not None and (
        not isinstance(codebook_weights, list) or len(codebook_weights) != 16
    ):
        raise ConfigError("loss.codebook_weights must be null or a list of 16 numbers")


def _check_min_lr_ratio(training: dict[str, Any]) -> None:
    min_lr_ratio = training.get("min_lr_ratio", 0.0)
    if (
        isinstance(min_lr_ratio, bool)
        or not isinstance(min_lr_ratio, (int, float))
        or not 0.0 <= float(min_lr_ratio) <= 1.0
    ):
        raise ConfigError("training.min_lr_ratio must be between 0 and 1")


def _check_oversample(data: dict[str, Any]) -> None:
    oversample_section = data.get("oversample") or {}
    _reject_unknown_options(oversample_section, {
        "enabled", "split_manifest", "rules",
    }, "data.oversample")
    try:
        from .oversample import validate_oversample

        validate_oversample(oversample_section)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _check_group_targets(data: dict[str, Any]) -> None:
    group_section = data.get("group_targets") or {}
    _reject_unknown_options(group_section, {
        "enabled",
    }, "data.group_targets")


def _check_augmentation(data: dict[str, Any]) -> None:
    augmentation = data.get("augmentation") or {}
    if not isinstance(augmentation, dict):
        raise ConfigError("data.augmentation must be a mapping")
    _reject_unknown_options(augmentation, {
        "enabled", "variants", "seed",
    }, "data.augmentation")
    if augmentation.get("enabled"):
        variants = augmentation.get("variants")
        if isinstance(variants, bool) or not isinstance(variants, int) or variants <= 0:
            raise ConfigError(
                "data.augmentation.variants must be a positive integer when augmentation is enabled"
            )


def _check_validation(config: dict[str, Any]) -> None:
    validation = config.get("validation") or {}
    if not isinstance(validation, dict):
        raise ConfigError("validation must be a mapping")
    _reject_unknown_options(validation, {
        "enabled", "holdout_pairs", "manifest", "part_a_manifest", "every_steps",
        "max_pairs", "at_start",
    }, "validation")
    for name in ("holdout_pairs", "every_steps", "max_pairs"):
        value = validation.get(name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ConfigError(f"validation.{name} must be a non-negative integer")
    if validation.get("enabled") and not (
        validation.get("manifest") or validation.get("holdout_pairs")
    ):
        raise ConfigError("validation needs holdout_pairs > 0 or a manifest when enabled")


def _check_critical_weighting(loss: dict[str, Any]) -> None:
    critical = loss.get("critical_token_weighting") or {}
    _reject_unknown_options(critical, {
        "enabled", "w_max", "beta_number", "beta_critical", "beta_entity",
        "entity_tags_file",
    }, "loss.critical_token_weighting")
    try:
        from .critical_tokens import weighting_from_config

        weighting_from_config(loss)
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc


def _check_content_kl(loss: dict[str, Any]) -> None:
    content_kl = loss.get("content_kl") or {}
    _reject_unknown_options(content_kl, {
        "enabled", "weight", "temperature",
    }, "loss.content_kl")
    if content_kl.get("enabled"):
        for key, low_ok in (("weight", True), ("temperature", False)):
            value = content_kl.get(key, 1.0 if key == "temperature" else 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                    or value < 0 or (not low_ok and value == 0):
                raise ConfigError(f"loss.content_kl.{key} must be a finite number ({'>= 0' if low_ok else '> 0'})")


def _check_evaluation(config: dict[str, Any]) -> None:
    evaluation = config.get("evaluation") or {}
    if not isinstance(evaluation, dict):
        raise ConfigError("evaluation must be a mapping")
    _reject_unknown_options(evaluation, {
        "after_training", "checkpoint", "eval_dir", "python", "out_root", "cache_dir",
        "models_dir", "dataset_repo", "dataset_revision", "manifest", "n_records",
        "gpu_profile", "extra_args", "test_ids",
    }, "evaluation")
    if evaluation.get("gpu_profile", "large") not in ("auto", "small", "large"):
        raise ConfigError("evaluation.gpu_profile must be auto, small or large")


def _check_checkpoint(checkpoint: dict[str, Any]) -> None:
    keep_last = checkpoint.get("keep_last")
    if keep_last is not None and (
        isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 1
    ):
        raise ConfigError("checkpoint.keep_last must be a positive integer or null")


def _check_wandb(config: dict[str, Any]) -> None:
    wandb = config.get("wandb") or {}
    if not isinstance(wandb, dict):
        raise ConfigError("wandb must be a mapping")
    _reject_unknown_options(wandb, {
        "enabled", "project", "entity", "run_name", "mode", "tags", "group",
    }, "wandb")
    if wandb.get("mode", "online") not in ("online", "offline", "disabled"):
        raise ConfigError("wandb.mode must be online, offline or disabled")


def _reject_inert_options(config: dict[str, Any]) -> None:
    """Fail rather than silently accepting known configuration no-ops."""
    unsupported = {
        "model.expected": ("model", "expected"),
        "model.freeze_mimi": ("model", "freeze_mimi"),
        "data.num_workers": ("data", "num_workers"),
        "data.max_context_frames": ("data", "max_context_frames"),
        "training.activation_checkpointing": ("training", "activation_checkpointing"),
        "checkpoint.save_adapters_only": ("checkpoint", "save_adapters_only"),
        "checkpoint.save_optimizer_state": ("checkpoint", "save_optimizer_state"),
        "lora.zero_init_b": ("lora", "zero_init_b"),
    }
    found = [
        label
        for label, (section, key) in unsupported.items()
        if key in config.get(section, {})
    ]
    if found:
        raise ConfigError(
            "Unsupported/informational config option(s); remove rather than relying "
            "on them: " + ", ".join(found)
        )


def apply_cli_overrides(
    config: dict[str, Any],
    *,
    max_steps: int | None = None,
    limit: int | None = None,
    resume: str | None = None,
    micro_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    learning_rate: float | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Apply CLI-only overrides without mutating the caller's resolved config."""
    updated = yaml.safe_load(yaml.safe_dump(config))
    if max_steps is not None:
        if max_steps <= 0:
            raise ConfigError("--max-steps must be positive")
        updated["training"]["max_steps"] = max_steps
    if limit is not None:
        if limit <= 0:
            raise ConfigError("--limit must be positive")
        updated["data"]["limit"] = limit
    if resume is not None:
        updated["checkpoint"]["resume"] = resume
    if micro_batch_size is not None:
        if micro_batch_size <= 0:
            raise ConfigError("--micro-batch must be positive")
        updated["training"]["micro_batch_size"] = micro_batch_size
    if gradient_accumulation_steps is not None:
        if gradient_accumulation_steps <= 0:
            raise ConfigError("--grad-accum must be positive")
        updated["training"]["gradient_accumulation_steps"] = gradient_accumulation_steps
    if learning_rate is not None:
        if learning_rate <= 0:
            raise ConfigError("--learning-rate must be positive")
        updated["training"]["learning_rate"] = learning_rate
    if output_dir is not None:
        updated["checkpoint"]["output_dir"] = output_dir
    return updated
