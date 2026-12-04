"""Portable runtime and Hugging Face snapshot resolution helpers."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path


def resolve_default_hf_home() -> str | None:
    """Resolve a portable Hugging Face cache directory if configured or present."""
    explicit = os.environ.get("SAE_HF_HOME") or os.environ.get("HF_HOME")
    if explicit:
        return explicit

    default_cache = Path.home() / ".cache" / "huggingface"
    if default_cache.exists():
        return str(default_cache)
    return None


def resolve_cached_model_snapshot(
    model_id: str,
    *,
    hf_home: str | None = None,
    hub_dir: str | Path | None = None,
    revision: str | None = None,
    is_complete_fn: Callable[[str], bool] | None = None,
) -> str | None:
    """Return a complete local Hugging Face snapshot directory if already cached."""
    if hub_dir is not None:
        resolved_hub = Path(hub_dir)
    else:
        resolved_hf_home = hf_home or resolve_default_hf_home()
        if not resolved_hf_home:
            return None
        resolved_hub = Path(resolved_hf_home) / "hub"

    repo_dir = resolved_hub / f"models--{model_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return None

    candidates: list[Path] = []
    if revision:
        candidates.append(snapshots_dir / str(revision))
    else:
        ref_main = repo_dir / "refs" / "main"
        if ref_main.exists():
            rev = ref_main.read_text(encoding="utf-8").strip()
            if rev:
                candidates.append(snapshots_dir / rev)
        candidates.extend(sorted(snapshots_dir.iterdir(), reverse=True))

    required_weights = (
        "model.safetensors.index.json",
        "model.safetensors",
        "pytorch_model.bin.index.json",
        "pytorch_model.bin",
    )
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        has_config = (candidate / "config.json").exists()
        has_tokenizer = (candidate / "tokenizer.json").exists() or (candidate / "tokenizer_config.json").exists()
        has_weights = any((candidate / name).exists() for name in required_weights)
        if has_config and has_tokenizer and has_weights:
            if is_complete_fn is None or is_complete_fn(str(candidate)):
                return str(candidate)
    return None


def resolve_model_source(
    spec: dict,
    config: dict | None = None,
    *,
    is_complete_fn: Callable[[str], bool] | None = None,
) -> str:
    """Resolve a local snapshot path if available on disk, otherwise return ``spec['repo']``."""
    repo = str(spec["repo"])
    revision = spec.get("revision")

    hub_candidates: list[Path] = []
    hf_hub = (config or {}).get("hf_hub")
    if hf_hub:
        hub_candidates.append(Path(str(hf_hub)))
    env_home = resolve_default_hf_home()
    if env_home:
        hub_candidates.append(Path(env_home) / "hub")

    for hub_dir in hub_candidates:
        cached = resolve_cached_model_snapshot(
            repo,
            hub_dir=hub_dir,
            revision=str(revision) if revision else None,
            is_complete_fn=is_complete_fn,
        )
        if cached:
            return cached
    return repo


def apply_gpu_memory_limit(limit_gib: float | None, total_bytes: int) -> float | None:
    """Apply a per-process CUDA memory cap only when the ratio lies strictly inside (0, 1)."""
    if limit_gib is None or limit_gib <= 0 or total_bytes <= 0:
        return None
    fraction = (float(limit_gib) * (2**30)) / float(total_bytes)
    if fraction >= 1.0:
        return None
    import torch

    torch.cuda.set_per_process_memory_fraction(fraction)
    return fraction


def configure_hf_environment(
    *,
    offline: bool = False,
    endpoint: str | None = None,
    hf_home: str | None = None,
) -> None:
    """Configure Hugging Face environment defaults without forcing mirror or offline modes."""
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint

    if hf_home:
        hub_cache = str(Path(hf_home) / "hub")
        os.environ["HF_HOME"] = hf_home
        os.environ["HF_HUB_CACHE"] = hub_cache
        os.environ["HUGGINGFACE_HUB_CACHE"] = hub_cache
    else:
        resolved_hf_home = resolve_default_hf_home()
        if resolved_hf_home:
            hub_cache = str(Path(resolved_hf_home) / "hub")
            os.environ.setdefault("HF_HOME", resolved_hf_home)
            os.environ.setdefault("HF_HUB_CACHE", hub_cache)
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", hub_cache)

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
