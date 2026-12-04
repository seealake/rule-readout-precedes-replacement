"""Helpers for loading model configs and instantiating Hugging Face models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.models.hf_wrapper import load_model


def resolve_model_config_path(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.suffix in {".yaml", ".yml"}:
        return path
    return Path("configs/model") / f"{model_name_or_path}.yaml"


def load_model_config(model_name_or_path: str) -> dict[str, Any]:
    config_path = resolve_model_config_path(model_name_or_path)
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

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
    )
    return model, tokenizer, config
