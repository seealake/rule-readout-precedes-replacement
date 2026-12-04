"""Model wrapper for HuggingFace causal language models.

Provides loading, tokenization, generation, and activation hook utilities.
Supports chat-template prompt formatting with graceful fallback for non-chat models.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from src.runtime import configure_hf_environment, resolve_cached_model_snapshot

if TYPE_CHECKING:
    from transformers import AutoModelForCausalLM, AutoTokenizer


def _sanitize_generation_config(model: AutoModelForCausalLM) -> None:
    """Normalize pretrained generation defaults for deterministic evaluation.

    Gemma 3 IT ships with sampling-oriented generation defaults (for example
    ``do_sample=True``, ``top_p``, ``top_k`` and ``cache_implementation``).
    Our experiments override generation with deterministic settings via
    ``do_sample=False`` and ``use_cache=False``. Newer Transformers versions
    warn when stale sampling flags remain on the loaded ``generation_config``.
    Clearing them here keeps evaluation behavior explicit and avoids warning
    noise without changing any experiment logic.
    """

    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return

    generation_config.do_sample = False
    for attr in ("top_p", "top_k", "temperature", "cache_implementation"):
        if hasattr(generation_config, attr):
            setattr(generation_config, attr, None)


def _is_complete_model_dir(model_dir: str) -> bool:
    path = Path(model_dir)
    if not path.is_dir():
        return False

    has_config = (path / "config.json").exists()
    has_tokenizer = (path / "tokenizer.json").exists() or (path / "tokenizer_config.json").exists()
    if not (has_config and has_tokenizer):
        return False

    safetensors_index = path / "model.safetensors.index.json"
    if safetensors_index.exists():
        try:
            index_data = json.loads(safetensors_index.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        shard_names = set(index_data.get("weight_map", {}).values())
        if shard_names:
            return all((path / shard_name).exists() for shard_name in shard_names)

    pytorch_index = path / "pytorch_model.bin.index.json"
    if pytorch_index.exists():
        try:
            index_data = json.loads(pytorch_index.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        shard_names = set(index_data.get("weight_map", {}).values())
        if shard_names:
            return all((path / shard_name).exists() for shard_name in shard_names)

    required_any = ("model.safetensors", "pytorch_model.bin")
    return any((path / name).exists() for name in required_any)


def load_model(
    model_id: str = "google/gemma-3-4b-it",
    dtype: str = "bfloat16",
    device_map: str = "auto",
    load_in_8bit: bool = False,
    attn_implementation: str | None = None,
    revision: str | None = None,
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a HuggingFace causal LM and its tokenizer."""
    configure_hf_environment()
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    resolved_dtype = dtype_map.get(dtype, torch.bfloat16)
    model_source = resolve_cached_model_snapshot(
        model_id,
        revision=revision,
        is_complete_fn=_is_complete_model_dir,
    ) or model_id
    if os.path.isdir(model_source) and not _is_complete_model_dir(model_source):
        model_source = model_id

    if not os.path.isdir(model_source):
        # Some mirrors occasionally drop large concurrent shard downloads.
        # Serial snapshot retries trade speed for much better robustness.
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                from huggingface_hub import snapshot_download

                candidate = snapshot_download(
                    repo_id=model_id,
                    revision=revision,
                    max_workers=1,
                )
                if not _is_complete_model_dir(candidate):
                    raise FileNotFoundError(f"Incomplete local snapshot after download: {candidate}")
                model_source = candidate
                break
            except Exception as exc:  # pragma: no cover - network-dependent
                last_error = exc
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        if last_error is not None and not os.path.isdir(model_source):
            raise last_error
    local_files_only = os.path.isdir(model_source)

    import inspect
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from_pretrained_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    dtype_kwarg = "dtype" if "dtype" in from_pretrained_params else "torch_dtype"
    kwargs: dict[str, Any] = {
        dtype_kwarg: resolved_dtype,
        "device_map": device_map,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if local_files_only:
        kwargs["local_files_only"] = True
    elif revision:
        kwargs["revision"] = revision
    if load_in_8bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs.pop(dtype_kwarg, None)

    model = AutoModelForCausalLM.from_pretrained(model_source, **kwargs)
    model.eval()
    _sanitize_generation_config(model)

    tok_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if not local_files_only and revision:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_source, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def format_chat_prompt(prompt: str, tokenizer: AutoTokenizer) -> str:
    """Wrap a prompt in the tokenizer chat template when one exists.

    For non-chat local models (for example tiny GPT-2 checkpoints trained from
    scratch), return the raw prompt unchanged so the same intervention helpers
    can operate without a parallel code path.
    """
    if not hasattr(tokenizer, "apply_chat_template"):
        return prompt

    chat_template = getattr(tokenizer, "chat_template", None)
    if not chat_template:
        return prompt

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return formatted


@torch.no_grad()
def generate_text(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = 8,
    temperature: float = 0.0,
    batch_size: int = 1,
    use_chat_template: bool = True,
) -> list[str]:
    """Generate text completions for a list of prompts.

    Returns only the generated part (not the prompt).
    """
    all_outputs = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]

        if use_chat_template:
            batch = [format_chat_prompt(p, tokenizer) for p in batch]

        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "use_cache": False,  # Ensure hook modifications propagate correctly
        }
        if temperature == 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature

        output_ids = model.generate(**inputs, **gen_kwargs)
        for j, ids in enumerate(output_ids):
            new_tokens = ids[prompt_len:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            all_outputs.append(text)

    return all_outputs


@torch.no_grad()
def get_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    layer_idx: int,
    hook_point: str = "resid_post",
    use_chat_template: bool = True,
) -> torch.Tensor:
    """Get activations at a specific layer and hook point for a single prompt.

    Args:
        hook_point: "resid_post" (output of full decoder layer)

    Returns:
        Tensor of shape (seq_len, d_model) on CPU in float32
    """
    if use_chat_template:
        prompt = format_chat_prompt(prompt, tokenizer)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    captured = {}

    def _hook_fn(module, input, output):
        if isinstance(output, tuple):
            captured["activation"] = output[0].detach().cpu().float()
        else:
            captured["activation"] = output.detach().cpu().float()

    target_module = _get_hook_module(model, layer_idx, hook_point)
    handle = target_module.register_forward_hook(_hook_fn)

    try:
        model(**inputs)
    finally:
        handle.remove()

    return captured["activation"].squeeze(0)


def _get_layers(model: AutoModelForCausalLM):
    """Get the layers ModuleList from the model, handling Gemma 3 multimodal wrapper."""
    if hasattr(model, "model") and hasattr(model.model, 'language_model'):
        return model.model.language_model.layers
    elif hasattr(model, "model") and hasattr(model.model, 'layers'):
        return model.model.layers
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    else:
        raise AttributeError(
            f"Cannot find layers in model. Structure: "
            f"{[n for n, _ in model.named_children()]}"
        )


def _get_input_embedding_module(model: AutoModelForCausalLM):
    """Return the module that produces input token embeddings."""
    if hasattr(model, "get_input_embeddings"):
        module = model.get_input_embeddings()
        if module is not None:
            return module

    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.model.embed_tokens
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "embed_in"):
        return model.gpt_neox.embed_in
    if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        return model.transformer.wte

    raise AttributeError(
        f"Cannot find input embedding module. Structure: "
        f"{[n for n, _ in model.named_children()]}"
    )


def _get_hook_module(model: AutoModelForCausalLM, layer_idx: int, hook_point: str):
    """Get the module to hook for a given layer and hook point.

    For Gemma 3, the architecture is:
        model.model.language_model.layers[i]  (full decoder layer, residual stream)
        model.model.language_model.layers[i].mlp
        model.model.language_model.layers[i].self_attn
    """
    layer = _get_layers(model)[layer_idx]

    if hook_point in ("resid_post", "post_mlp_residual"):
        return layer
    elif hook_point == "mlp_out":
        return layer.mlp
    elif hook_point in ("attn_out", "post_attn"):
        if hasattr(layer, "self_attn"):
            return layer.self_attn
        if hasattr(layer, "attn"):
            return layer.attn
        if hasattr(layer, "attention"):
            return layer.attention
        raise AttributeError(f"Layer {layer_idx} has no attention module for hook_point={hook_point}")
    else:
        raise ValueError(f"Unknown hook_point: {hook_point}. Use: resid_post, mlp_out, attn_out")


@torch.no_grad()
def get_logits(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    use_chat_template: bool = True,
) -> torch.Tensor:
    """Get full logits for a prompt. Returns (seq_len, vocab_size) on CPU."""
    if use_chat_template:
        prompt = format_chat_prompt(prompt, tokenizer)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    outputs = model(**inputs)
    return outputs.logits.squeeze(0).detach().cpu().float()
