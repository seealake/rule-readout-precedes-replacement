"""Helpers for loading model configs and instantiating Hugging Face models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.models.hf_wrapper import load_model


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_model_config_path(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.suffix in {".yaml", ".yml"}:
        if path.exists() or path.is_absolute():
            return path
        repo_path = REPO_ROOT / path
        return repo_path if repo_path.exists() else path
    cwd_path = Path("configs/model") / f"{model_name_or_path}.yaml"
    if cwd_path.exists():
        return cwd_path
    return REPO_ROOT / "configs/model" / f"{model_name_or_path}.yaml"


def load_model_config(model_name_or_path: str) -> dict[str, Any]:
    config_path = resolve_model_config_path(model_name_or_path)
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in model config: {config_path}")

    config["config_path"] = str(config_path)
    config.setdefault("model_name", config_path.stem)
    return config


def load_model_from_config(model_name_or_path: str):
    config = load_model_config(model_name_or_path)
    loading = config.get("loading", {})
    model, tokenizer = load_model(
        model_id=config["hf_model_id"],
        dtype=loading.get("dtype", "bfloat16"),
        device_map=loading.get("device_map", "auto"),
        load_in_8bit=loading.get("load_in_8bit", False),
        attn_implementation=loading.get("attn_implementation"),
        revision=loading.get("revision"),
    )
    return model, tokenizer, config
