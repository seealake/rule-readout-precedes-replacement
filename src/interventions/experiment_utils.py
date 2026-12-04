"""Shared utilities for late-rule-state intervention experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.datasets.ruleswitch.evaluate import parse_answer as default_parse_answer
from src.datasets.ruleswitch.generator import canonicalize_token_position_name, compute_token_positions as default_compute_token_positions
from src.models.hf_wrapper import _get_hook_module, format_chat_prompt, generate_text
from src.reporting.statistics import jensen_shannon_divergence, kl_divergence_categorical


class LocalSparseAE(nn.Module):
    """Sparse autoencoder with ReLU latents and an L1 penalty during training."""

    def __init__(self, d_input: int, d_hidden: int):
        super().__init__()
        self.encoder = nn.Linear(d_input, d_hidden)
        self.decoder = nn.Linear(d_hidden, d_input)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


class LocalDenseAE(nn.Module):
    """Dense autoencoder with a nonlinear bottleneck."""

    def __init__(self, d_input: int, d_hidden: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_input, d_hidden),
            nn.GELU(),
        )
        self.decoder = nn.Linear(d_hidden, d_input)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


LOCAL_AE_SPECS: dict[str, dict[str, Any]] = {
    "sparse_256": {"cls": LocalSparseAE, "hidden_dim": 256, "l1_weight": 1e-3},
    "sparse_1024": {"cls": LocalSparseAE, "hidden_dim": 1024, "l1_weight": 1e-3},
    "dense_256": {"cls": LocalDenseAE, "hidden_dim": 256, "l1_weight": 0.0},
}


def build_local_autoencoder(model_name: str, d_input: int) -> nn.Module:
    spec = LOCAL_AE_SPECS[model_name]
    return spec["cls"](d_input, spec["hidden_dim"])


def train_autoencoder(
    autoencoder: nn.Module,
    train_data: np.ndarray,
    val_data: np.ndarray,
    *,
    lr: float = 1e-3,
    epochs: int = 200,
    l1_weight: float = 0.0,
    batch_size: int = 256,
    device: str = "cuda",
) -> tuple[nn.Module, float]:
    """Train a local autoencoder and restore the best validation checkpoint."""

    autoencoder = autoencoder.to(device)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr)

    train_tensor = torch.tensor(train_data, dtype=torch.float32, device=device)
    val_tensor = torch.tensor(val_data, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        autoencoder.train()
        permutation = torch.randperm(len(train_tensor), device=device)
        for start in range(0, len(train_tensor), batch_size):
            batch = train_tensor[permutation[start:start + batch_size]]
            recon, z = autoencoder(batch)
            recon_loss = ((batch - recon) ** 2).mean()
            l1_loss = z.abs().mean() * l1_weight
            loss = recon_loss + l1_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        autoencoder.eval()
        with torch.no_grad():
            recon_val, _ = autoencoder(val_tensor)
            val_loss = ((val_tensor - recon_val) ** 2).mean().item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in autoencoder.state_dict().items()}

    if best_state is not None:
        autoencoder.load_state_dict(best_state)
    autoencoder.eval()
    return autoencoder, best_val_loss


def get_prompt(sample: dict[str, Any], prompt_key: str) -> str:
    value: Any = sample
    for part in prompt_key.split("."):
        value = value[part]
    return value


def get_valid_output_symbols(sample: dict[str, Any]) -> set[str] | None:
    symbols = sample.get("valid_output_symbols")
    if symbols:
        return set(symbols)
    return None


def _resolve_window_range(
    tok_pos_base: dict[str, int],
    tok_pos_source: dict[str, int],
    window_type: str,
    seq_len_base: int,
    seq_len_source: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    switch_b = tok_pos_base.get("active_rule_switch", -1)
    query_b = tok_pos_base.get("post_query_input", -1)
    answer_b = tok_pos_base.get("answer_start", -1)
    switch_s = tok_pos_source.get("active_rule_switch", -1)
    query_s = tok_pos_source.get("post_query_input", -1)
    answer_s = tok_pos_source.get("answer_start", -1)

    if window_type == "switch_block":
        return (switch_b, query_b), (switch_s, query_s)
    if window_type == "post_switch_query":
        return (query_b, answer_b), (query_s, answer_s)
    if window_type == "answer_onset":
        return (answer_b, seq_len_base), (answer_s, seq_len_source)
    if window_type == "query_to_end":
        return (query_b, seq_len_base), (query_s, seq_len_source)
    raise ValueError(f"Unknown window type: {window_type}")


def _summarize_intervention_records(
    records: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    valid_records = [record for record in records if record.get("is_valid", False)]
    delta_logps = [float(record["delta_logp"]) for record in valid_records]
    kl_values = [
        float(record["kl_divergence"])
        for record in valid_records
        if record.get("kl_divergence") is not None
    ]
    js_values = [
        float(record["js_divergence"])
        for record in valid_records
        if record.get("js_divergence") is not None
    ]
    n_flip = sum(1 for record in valid_records if record.get("flip_to_cf", False))
    n_cf_preferred = sum(1 for record in valid_records if record.get("cf_preferred", False))

    result = {
        "flip_to_cf_rate": n_flip / len(records) if records else 0.0,
        "cf_preferred_rate": n_cf_preferred / len(valid_records) if valid_records else 0.0,
        "mean_delta_logp": float(np.mean(delta_logps)) if delta_logps else 0.0,
        "std_delta_logp": float(np.std(delta_logps)) if delta_logps else 0.0,
        "n_valid": len(valid_records),
        "n_total": len(records),
        "layer": layer_idx,
        "hook_point": hook_point,
        "mean_kl_divergence": float(np.mean(kl_values)) if kl_values else 0.0,
        "std_kl_divergence": float(np.std(kl_values)) if kl_values else 0.0,
        "mean_js_divergence": float(np.mean(js_values)) if js_values else 0.0,
        "std_js_divergence": float(np.std(js_values)) if js_values else 0.0,
    }
    if extra_fields:
        result.update(extra_fields)
    return result


def compute_gold_token_ids(tokenizer, dataset: list[dict[str, Any]], answer_key: str) -> list[int]:
    token_ids = []
    for sample in dataset:
        answer = sample[answer_key]
        encoded = tokenizer.encode(answer, add_special_tokens=False)
        token_ids.append(encoded[0] if encoded else -1)
    return token_ids


@torch.no_grad()
def greedy_decode_until_answer(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    *,
    valid_symbols: set[str] | None = None,
    max_new_tokens: int = 8,
    parse_fn=default_parse_answer,
) -> tuple[str, torch.Tensor]:
    """Greedy decode until a valid answer symbol appears or the budget is exhausted.

    This is semantically equivalent to greedy generation with ``max_new_tokens``
    for our single-symbol task, but avoids decoding unnecessary trailing tokens
    once the answer token has already appeared.
    """

    generated_token_ids: list[int] = []
    first_log_probs: torch.Tensor | None = None
    current_ids = input_ids

    for _ in range(max_new_tokens):
        outputs = model(current_ids)
        next_token_logits = outputs.logits[0, -1].float()
        if not torch.isfinite(next_token_logits).all():
            raise ValueError(
                "Non-finite next-token logits detected during greedy decoding. "
                "On this machine Gemma 3 12B requires bfloat16 for stable full forwards."
            )
        if first_log_probs is None:
            first_log_probs = torch.nn.functional.log_softmax(next_token_logits, dim=-1).detach().cpu()

        next_token_id = int(torch.argmax(next_token_logits).item())
        generated_token_ids.append(next_token_id)
        next_token = torch.tensor([[next_token_id]], device=current_ids.device, dtype=current_ids.dtype)
        current_ids = torch.cat([current_ids, next_token], dim=1)

        text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
        if parse_fn(text, valid_symbols=valid_symbols):
            return text, first_log_probs

    text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
    if first_log_probs is None:
        vocab_size = getattr(tokenizer, "vocab_size", 0) or 0
        first_log_probs = torch.empty(vocab_size, dtype=torch.float32)
    return text, first_log_probs


def generate_baseline_outputs(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    prompt_key: str = "prompt",
    batch_size: int = 8,
    max_new_tokens: int = 8,
) -> list[str]:
    prompts = [get_prompt(sample, prompt_key) for sample in dataset]
    return generate_text(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )


def collect_first_token_log_probs(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    prompt_key: str = "prompt",
) -> list[torch.Tensor]:
    """Collect next-token log-probability vectors for a list of prompts."""

    outputs: list[torch.Tensor] = []
    for sample in tqdm(dataset, desc=f"Baseline log-probs {prompt_key}", leave=False):
        prompt = get_prompt(sample, prompt_key)
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        with torch.no_grad():
            logits = model(input_ids).logits[0, -1].float()
        outputs.append(torch.nn.functional.log_softmax(logits, dim=-1).detach().cpu())
    return outputs


def collect_token_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str = "resid_post",
    prompt_key: str = "prompt",
    position_key: str = "answer_start",
    desc: str | None = None,
    token_position_fn=default_compute_token_positions,
) -> np.ndarray:
    """Collect one activation vector per sample at a named token position."""

    target_module = _get_hook_module(model, layer_idx, hook_point)
    activations = []
    canonical_position_key = canonicalize_token_position_name(position_key)

    for sample in tqdm(dataset, desc=desc or f"Collect L{layer_idx}/{hook_point}", leave=False):
        prompt = get_prompt(sample, prompt_key)
        token_positions = token_position_fn(prompt, tokenizer)
        target_pos = token_positions.get(canonical_position_key, -1)
        if target_pos < 0:
            raise ValueError(
                f"Missing token position {canonical_position_key} for prompt_key={prompt_key}"
            )

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        captured: dict[str, torch.Tensor] = {}

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["act"] = hidden[0].detach().cpu().float()

        handle = target_module.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        hidden = captured["act"]
        if not torch.isfinite(hidden).all():
            raise ValueError(
                f"Non-finite activations at layer={layer_idx}, hook_point={hook_point}. "
                "Check model dtype; Gemma 3 12B is unstable in float16 on this machine."
            )
        if target_pos >= hidden.shape[0]:
            raise IndexError(
                f"Token position {target_pos} out of range for layer={layer_idx}, hook_point={hook_point}"
            )
        activations.append(hidden[target_pos].numpy())

    return np.stack(activations, axis=0)


def collect_paired_token_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str = "resid_post",
    position_key: str = "answer_start",
    desc_prefix: str | None = None,
    token_position_fn=default_compute_token_positions,
) -> tuple[np.ndarray, np.ndarray]:
    prefix = desc_prefix or f"L{layer_idx}/{hook_point}"
    base = collect_token_activations(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        hook_point=hook_point,
        prompt_key="prompt",
        position_key=position_key,
        desc=f"{prefix} base",
        token_position_fn=token_position_fn,
    )
    cf = collect_token_activations(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        hook_point=hook_point,
        prompt_key="cf_prompt",
        position_key=position_key,
        desc=f"{prefix} cf",
        token_position_fn=token_position_fn,
    )
    return base, cf


def cache_sequence_activations(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str = "resid_post",
    prompt_key: str = "prompt",
    desc: str | None = None,
) -> list[torch.Tensor]:
    target_module = _get_hook_module(model, layer_idx, hook_point)
    sequences: list[torch.Tensor] = []

    for sample in tqdm(dataset, desc=desc or f"Cache L{layer_idx}/{hook_point}", leave=False):
        prompt = get_prompt(sample, prompt_key)
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        captured: dict[str, torch.Tensor] = {}

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["act"] = hidden[0].detach().cpu().float()

        handle = target_module.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        hidden = captured["act"]
        if not torch.isfinite(hidden).all():
            raise ValueError(
                f"Non-finite sequence activations at layer={layer_idx}, hook_point={hook_point}. "
                "Check model dtype; Gemma 3 12B is unstable in float16 on this machine."
            )

        sequences.append(hidden)

    return sequences


def _infer_attention_head_layout(attn_module: nn.Module) -> tuple[int, int]:
    if not hasattr(attn_module, "o_proj"):
        raise AttributeError("Attention module must expose o_proj for per-head decomposition")

    o_proj = attn_module.o_proj
    in_features = int(o_proj.weight.shape[1])
    head_dim = int(getattr(attn_module, "head_dim", 0) or 0)
    if head_dim <= 0:
        for attr in ("num_heads", "num_attention_heads", "n_heads"):
            num_heads = int(getattr(attn_module, attr, 0) or 0)
            if num_heads > 0 and in_features % num_heads == 0:
                return num_heads, in_features // num_heads
        raise ValueError("Unable to infer attention head layout from attention module")

    if in_features % head_dim != 0:
        raise ValueError(
            f"o_proj input width {in_features} is not divisible by head_dim={head_dim}"
        )
    return in_features // head_dim, head_dim


def collect_per_head_output_deltas(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    prompt_key: str = "prompt",
    source_prompt_key: str = "cf_prompt",
    desc: str | None = None,
) -> tuple[list[torch.Tensor], dict[str, int]]:
    """Collect per-head attention-output deltas for a paired dataset.

    Returns one tensor per sample with shape ``(seq_len, n_heads, d_model)``.
    Summing across the head axis reconstructs the attention output delta that
    would be produced by swapping the paired source prompt at that layer.
    """

    attn_module = _get_hook_module(model, layer_idx, "attn_out")
    if not hasattr(attn_module, "o_proj"):
        raise AttributeError("Per-head decomposition requires an attention module with o_proj")

    num_heads, head_dim = _infer_attention_head_layout(attn_module)
    o_proj_weight = attn_module.o_proj.weight.detach().cpu().float()
    per_head_deltas: list[torch.Tensor] = []

    def _capture_o_proj_input(prompt: str) -> torch.Tensor:
        captured: dict[str, torch.Tensor] = {}

        def _hook(_module, inputs, _output):
            captured["input"] = inputs[0].detach().cpu().float()[0]

        handle = attn_module.o_proj.register_forward_hook(_hook)
        try:
            chat_prompt = format_chat_prompt(prompt, tokenizer)
            input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if "input" not in captured:
            raise RuntimeError("Failed to capture attention o_proj input")
        return captured["input"]

    for sample in tqdm(
        dataset,
        desc=desc or f"Per-head deltas L{layer_idx}",
        leave=False,
    ):
        base_input = _capture_o_proj_input(get_prompt(sample, prompt_key))
        source_input = _capture_o_proj_input(get_prompt(sample, source_prompt_key))
        if base_input.shape != source_input.shape:
            raise ValueError(
                f"Per-head delta collection requires matched sequence shapes, got "
                f"{tuple(base_input.shape)} vs {tuple(source_input.shape)}"
            )

        delta_input = (source_input - base_input).reshape(base_input.shape[0], num_heads, head_dim)
        contributions = []
        for head_idx in range(num_heads):
            start = head_idx * head_dim
            end = start + head_dim
            head_weight = o_proj_weight[:, start:end]
            head_output = delta_input[:, head_idx, :] @ head_weight.T
            contributions.append(head_output)
        per_head_deltas.append(torch.stack(contributions, dim=1))

    return per_head_deltas, {
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
        "d_model": int(o_proj_weight.shape[0]),
    }


def compute_pca_basis(base_acts: np.ndarray, cf_acts: np.ndarray, rank: int = 16) -> dict[str, Any]:
    deltas = cf_acts - base_acts
    _, singular_values, vt = np.linalg.svd(deltas, full_matrices=False)
    total = np.sum(singular_values ** 2)
    explained = []
    if total > 0:
        cumulative = np.cumsum(singular_values ** 2)
        explained = (cumulative[:rank] / total).tolist()
    return {
        "Vt": vt[:rank],
        "singular_values": singular_values[:rank],
        "explained_variance": explained,
    }


def _has_w_dec(autoencoder: Any) -> bool:
    return hasattr(autoencoder, "W_dec")


def get_autoencoder_device(autoencoder: nn.Module) -> torch.device:
    if _has_w_dec(autoencoder):
        return autoencoder.W_dec.device
    return next(autoencoder.parameters()).device


def get_autoencoder_dtype(autoencoder: nn.Module) -> torch.dtype:
    if _has_w_dec(autoencoder):
        return autoencoder.W_dec.dtype
    return next(autoencoder.parameters()).dtype


def encode_latents(
    autoencoder: nn.Module,
    activations: np.ndarray,
    *,
    feature_indices: list[int] | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    device = get_autoencoder_device(autoencoder)
    dtype = get_autoencoder_dtype(autoencoder)
    latent_batches = []

    for start in range(0, len(activations), batch_size):
        batch = torch.tensor(activations[start:start + batch_size], dtype=torch.float32, device=device)
        with torch.no_grad():
            z = autoencoder.encode(batch.to(dtype=dtype))
        if feature_indices is not None:
            z = z[:, feature_indices]
        latent_batches.append(z.detach().cpu().float().numpy())

    return np.concatenate(latent_batches, axis=0)


def reconstruct_activations(
    autoencoder: nn.Module,
    activations: np.ndarray,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    device = get_autoencoder_device(autoencoder)
    dtype = get_autoencoder_dtype(autoencoder)
    recon_batches = []

    for start in range(0, len(activations), batch_size):
        batch = torch.tensor(activations[start:start + batch_size], dtype=torch.float32, device=device)
        with torch.no_grad():
            recon = autoencoder.decode(autoencoder.encode(batch.to(dtype=dtype)))
        recon_batches.append(recon.detach().cpu().float().numpy())

    return np.concatenate(recon_batches, axis=0)


def reconstruct_differences(
    autoencoder: nn.Module,
    base_acts: np.ndarray,
    cf_acts: np.ndarray,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    base_recon = reconstruct_activations(autoencoder, base_acts, batch_size=batch_size)
    cf_recon = reconstruct_activations(autoencoder, cf_acts, batch_size=batch_size)
    return cf_recon - base_recon


def get_decoder_rows(autoencoder: nn.Module, feature_indices: list[int]) -> torch.Tensor:
    if _has_w_dec(autoencoder):
        return autoencoder.W_dec[feature_indices, :]
    return autoencoder.decoder.weight[:, feature_indices].T


def reconstruct_from_latent_subset(
    autoencoder: nn.Module,
    z_base: np.ndarray,
    z_cf: np.ndarray,
    feature_indices: list[int],
) -> np.ndarray:
    if not feature_indices:
        n_samples = z_base.shape[0]
        if _has_w_dec(autoencoder):
            d_model = autoencoder.W_dec.shape[1]
        else:
            d_model = autoencoder.decoder.out_features
        return np.zeros((n_samples, d_model), dtype=np.float32)

    delta_z = z_cf[:, feature_indices] - z_base[:, feature_indices]
    rows = get_decoder_rows(autoencoder, feature_indices).detach().cpu().float().numpy()
    return delta_z @ rows


def compute_latent_rankings(z_base: np.ndarray, z_cf: np.ndarray) -> list[int]:
    importance = np.mean(np.abs(z_cf - z_base), axis=0)
    return np.argsort(importance)[::-1].tolist()


def compute_projection_r2(true_diff: np.ndarray, recon_diff: np.ndarray, basis: np.ndarray) -> dict[str, Any]:
    y_true = true_diff @ basis.T
    y_pred = recon_diff @ basis.T
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    r2_per_dim = 1 - ss_res / (ss_tot + 1e-10)
    return {
        "r2_mean": float(np.mean(r2_per_dim)),
        "r2_per_dim": [float(value) for value in r2_per_dim],
    }


def compute_reconstruction_cosine(true_diff: np.ndarray, recon_diff: np.ndarray) -> float:
    numer = np.sum(true_diff * recon_diff, axis=1)
    denom = np.linalg.norm(true_diff, axis=1) * np.linalg.norm(recon_diff, axis=1) + 1e-10
    return float(np.mean(numer / denom))


def apply_latent_intervention(
    autoencoder: nn.Module,
    x: torch.Tensor,
    feature_indices: list[int],
    *,
    target_values: torch.Tensor | None = None,
    mode: str = "interchange",
) -> torch.Tensor:
    device = get_autoencoder_device(autoencoder)
    dtype = get_autoencoder_dtype(autoencoder)

    x_dev = x.to(device=device, dtype=dtype)
    z = autoencoder.encode(x_dev)
    current = z[..., feature_indices].clone()

    if mode == "ablation":
        updated = torch.zeros_like(current)
    elif mode == "interchange":
        if target_values is None:
            raise ValueError("interchange mode requires target_values")
        updated = target_values.to(device=device, dtype=dtype)
    else:
        raise ValueError(f"Unknown latent intervention mode: {mode}")

    delta_z = updated - current
    decoder_rows = get_decoder_rows(autoencoder, feature_indices).to(device=device, dtype=dtype)
    delta_x = delta_z @ decoder_rows
    return x_dev + delta_x


def run_answer_onset_delta_intervention(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str,
    deltas: np.ndarray,
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    prompt_key: str = "prompt",
    return_records: bool = False,
    parse_fn=default_parse_answer,
    token_position_fn=default_compute_token_positions,
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
) -> dict[str, Any]:
    target_module = _get_hook_module(model, layer_idx, hook_point)
    records: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(dataset):
        prompt = get_prompt(sample, prompt_key)
        token_positions = token_position_fn(prompt, tokenizer)
        answer_pos = token_positions.get("answer_start", -1)
        if answer_pos < 0:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": "missing_answer_start",
            })
            continue

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        delta_vec = torch.tensor(deltas[sample_index], dtype=torch.float32, device=model.device)

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output
            hidden_new = hidden.clone()
            for position in range(answer_pos, seq_len):
                hidden_new[0, position] = hidden_new[0, position] + delta_vec.to(hidden.dtype)
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        valid_symbols = get_valid_output_symbols(sample)
        handle = target_module.register_forward_hook(_hook)
        try:
            text, log_probs = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
                parse_fn=parse_fn,
            )
            base_logp = log_probs[gold_base_ids[sample_index]].item() if gold_base_ids[sample_index] >= 0 else float("-inf")
            cf_logp = log_probs[gold_cf_ids[sample_index]].item() if gold_cf_ids[sample_index] >= 0 else float("-inf")
        finally:
            handle.remove()

        parsed = parse_fn(text, valid_symbols=valid_symbols)
        parsed_base = parse_fn(baseline_outputs[sample_index], valid_symbols=valid_symbols)
        flip_to_cf = parsed == sample["cf_answer"] and parsed != parsed_base
        cf_preferred = cf_logp > base_logp
        baseline_log_probs_sample = None
        if baseline_log_probs is not None:
            baseline_log_probs_sample = np.asarray(baseline_log_probs[sample_index], dtype=np.float64)
        patched_probs = np.exp(log_probs.numpy())
        baseline_probs = np.exp(baseline_log_probs_sample) if baseline_log_probs_sample is not None else None
        records.append({
            "sample_index": sample_index,
            "is_valid": True,
            "parsed": parsed,
            "parsed_base": parsed_base,
            "gold_base": sample["gold_answer"],
            "gold_cf": sample["cf_answer"],
            "flip_to_cf": flip_to_cf,
            "cf_preferred": cf_preferred,
            "delta_logp": float(cf_logp - base_logp),
            "base_logp": float(base_logp),
            "cf_logp": float(cf_logp),
            "kl_divergence": (
                float(kl_divergence_categorical(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
            "js_divergence": (
                float(jensen_shannon_divergence(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
        })

    result = _summarize_intervention_records(
        records,
        layer_idx=layer_idx,
        hook_point=hook_point,
    )
    if return_records:
        result["sample_records"] = records
    return result


def run_per_head_zero_ablation(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    per_head_output_deltas: list[torch.Tensor],
    ablated_heads: list[int],
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    prompt_key: str = "prompt",
    position_key: str = "answer_start",
    position_mode: str = "through_end",
    token_offsets: list[int] | None = None,
    return_records: bool = False,
    parse_fn=default_parse_answer,
    token_position_fn=default_compute_token_positions,
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
) -> dict[str, Any]:
    """Apply an attention-output delta while zeroing a chosen subset of heads."""

    if len(per_head_output_deltas) != len(dataset):
        raise ValueError("per_head_output_deltas must align one-to-one with dataset samples")

    target_module = _get_hook_module(model, layer_idx, "attn_out")
    ablated_heads_set = {int(head) for head in ablated_heads}
    records: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(dataset):
        prompt = get_prompt(sample, prompt_key)
        token_positions = token_position_fn(prompt, tokenizer)
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        target_positions = _resolve_intervention_positions(
            token_positions,
            seq_len,
            position_key=position_key,
            position_mode=position_mode,
            token_offsets=token_offsets,
        )
        if not target_positions:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": f"missing_{canonicalize_token_position_name(position_key)}",
            })
            continue

        sample_deltas = per_head_output_deltas[sample_index]
        if sample_deltas.ndim != 3:
            raise ValueError("Each per-head delta tensor must have shape (seq_len, n_heads, d_model)")
        if sample_deltas.shape[0] < seq_len:
            raise ValueError(
                f"Per-head delta sequence too short for sample {sample_index}: "
                f"{sample_deltas.shape[0]} < {seq_len}"
            )
        if ablated_heads_set and max(ablated_heads_set) >= sample_deltas.shape[1]:
            raise IndexError(
                f"Ablated head index out of range for sample {sample_index}: "
                f"n_heads={sample_deltas.shape[1]}, requested={sorted(ablated_heads_set)}"
            )

        keep_mask = torch.ones(sample_deltas.shape[1], dtype=torch.bool)
        for head_idx in ablated_heads_set:
            keep_mask[head_idx] = False
        active_delta = sample_deltas[:, keep_mask].sum(dim=1)

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output

            hidden_new = hidden.clone()
            for position in target_positions:
                if 0 <= position < min(seq_len, active_delta.shape[0]):
                    hidden_new[0, position] = hidden_new[0, position] + active_delta[position].to(
                        device=hidden.device,
                        dtype=hidden.dtype,
                    )
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        valid_symbols = get_valid_output_symbols(sample)
        handle = target_module.register_forward_hook(_hook)
        try:
            text, log_probs = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
                parse_fn=parse_fn,
            )
            base_logp = log_probs[gold_base_ids[sample_index]].item() if gold_base_ids[sample_index] >= 0 else float("-inf")
            cf_logp = log_probs[gold_cf_ids[sample_index]].item() if gold_cf_ids[sample_index] >= 0 else float("-inf")
        finally:
            handle.remove()

        parsed = parse_fn(text, valid_symbols=valid_symbols)
        parsed_base = parse_fn(baseline_outputs[sample_index], valid_symbols=valid_symbols)
        flip_to_cf = parsed == sample["cf_answer"] and parsed != parsed_base
        cf_preferred = cf_logp > base_logp
        baseline_log_probs_sample = None
        if baseline_log_probs is not None:
            baseline_log_probs_sample = np.asarray(baseline_log_probs[sample_index], dtype=np.float64)
        patched_probs = np.exp(log_probs.numpy())
        baseline_probs = np.exp(baseline_log_probs_sample) if baseline_log_probs_sample is not None else None
        records.append({
            "sample_index": sample_index,
            "is_valid": True,
            "parsed": parsed,
            "parsed_base": parsed_base,
            "gold_base": sample["gold_answer"],
            "gold_cf": sample["cf_answer"],
            "flip_to_cf": flip_to_cf,
            "cf_preferred": cf_preferred,
            "delta_logp": float(cf_logp - base_logp),
            "base_logp": float(base_logp),
            "cf_logp": float(cf_logp),
            "kl_divergence": (
                float(kl_divergence_categorical(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
            "js_divergence": (
                float(jensen_shannon_divergence(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
        })

    result = _summarize_intervention_records(
        records,
        layer_idx=layer_idx,
        hook_point="attn_out",
        extra_fields={
            "ablated_heads": sorted(ablated_heads_set),
            "head_count": int(per_head_output_deltas[0].shape[1]) if per_head_output_deltas else 0,
            "position_key": canonicalize_token_position_name(position_key),
            "position_mode": position_mode,
        },
    )
    if return_records:
        result["sample_records"] = records
    return result


def _resolve_intervention_positions(
    token_positions: dict[str, int],
    seq_len: int,
    *,
    position_key: str,
    position_mode: str,
    token_offsets: list[int] | None,
) -> list[int]:
    canonical_position_key = canonicalize_token_position_name(position_key)
    anchor_pos = token_positions.get(canonical_position_key, -1)
    if anchor_pos < 0:
        return []

    if position_mode == "through_end":
        return list(range(anchor_pos, seq_len))
    if position_mode == "offsets":
        offsets = token_offsets or [0]
        valid_positions = sorted({anchor_pos + offset for offset in offsets if 0 <= anchor_pos + offset < seq_len})
        return valid_positions
    raise ValueError(f"Unknown position_mode: {position_mode}")


def run_multi_site_delta_intervention(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    site_specs: list[dict[str, Any]],
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    prompt_key: str = "prompt",
    return_records: bool = False,
    parse_fn=default_parse_answer,
    token_position_fn=default_compute_token_positions,
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
) -> dict[str, Any]:
    if not site_specs:
        raise ValueError("run_multi_site_delta_intervention requires at least one site spec")

    grouped_sites: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for site_spec in site_specs:
        layer_idx = int(site_spec["layer_idx"])
        hook_point = str(site_spec.get("hook_point", "resid_post"))
        grouped_sites[(layer_idx, hook_point)].append(site_spec)

    target_modules = {
        key: _get_hook_module(model, key[0], key[1])
        for key in grouped_sites
    }
    records: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(dataset):
        prompt = get_prompt(sample, prompt_key)
        token_positions = token_position_fn(prompt, tokenizer)
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]

        prepared_groups: dict[tuple[int, str], list[tuple[list[int], torch.Tensor]]] = {}
        invalid_reason = None
        for key, sites in grouped_sites.items():
            prepared_sites = []
            for site_spec in sites:
                positions = _resolve_intervention_positions(
                    token_positions,
                    seq_len,
                    position_key=str(site_spec.get("position_key", "answer_start")),
                    position_mode=str(site_spec.get("position_mode", "through_end")),
                    token_offsets=site_spec.get("token_offsets"),
                )
                if not positions:
                    invalid_reason = f"missing_target_positions:{site_spec.get('position_key', 'answer_start')}"
                    break

                delta_array = np.asarray(site_spec["deltas"], dtype=np.float32)
                delta_vec = torch.tensor(delta_array[sample_index], dtype=torch.float32, device=model.device)
                prepared_sites.append((positions, delta_vec))

            if invalid_reason is not None:
                break
            prepared_groups[key] = prepared_sites

        if invalid_reason is not None:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": invalid_reason,
            })
            continue

        handles = []
        for key, target_module in target_modules.items():
            prepared_sites = prepared_groups[key]

            def _make_hook(prepared_payload: list[tuple[list[int], torch.Tensor]]):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if hidden.shape[1] != seq_len:
                        return output
                    hidden_new = hidden.clone()
                    for positions, delta_vec in prepared_payload:
                        typed_delta = delta_vec.to(hidden.dtype)
                        for position in positions:
                            hidden_new[0, position] = hidden_new[0, position] + typed_delta
                    if isinstance(output, tuple):
                        return (hidden_new,) + output[1:]
                    return hidden_new

                return _hook

            handles.append(target_module.register_forward_hook(_make_hook(prepared_sites)))

        valid_symbols = get_valid_output_symbols(sample)
        try:
            text, log_probs = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
                parse_fn=parse_fn,
            )
            base_logp = log_probs[gold_base_ids[sample_index]].item() if gold_base_ids[sample_index] >= 0 else float("-inf")
            cf_logp = log_probs[gold_cf_ids[sample_index]].item() if gold_cf_ids[sample_index] >= 0 else float("-inf")
        finally:
            for handle in handles:
                handle.remove()

        parsed = parse_fn(text, valid_symbols=valid_symbols)
        parsed_base = parse_fn(baseline_outputs[sample_index], valid_symbols=valid_symbols)
        flip_to_cf = parsed == sample["cf_answer"] and parsed != parsed_base
        cf_preferred = cf_logp > base_logp
        baseline_log_probs_sample = None
        if baseline_log_probs is not None:
            baseline_log_probs_sample = np.asarray(baseline_log_probs[sample_index], dtype=np.float64)
        patched_probs = np.exp(log_probs.numpy())
        baseline_probs = np.exp(baseline_log_probs_sample) if baseline_log_probs_sample is not None else None
        records.append({
            "sample_index": sample_index,
            "is_valid": True,
            "parsed": parsed,
            "parsed_base": parsed_base,
            "gold_base": sample["gold_answer"],
            "gold_cf": sample["cf_answer"],
            "flip_to_cf": flip_to_cf,
            "cf_preferred": cf_preferred,
            "delta_logp": float(cf_logp - base_logp),
            "base_logp": float(base_logp),
            "cf_logp": float(cf_logp),
            "kl_divergence": (
                float(kl_divergence_categorical(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
            "js_divergence": (
                float(jensen_shannon_divergence(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
        })

    site_summaries = []
    for site_spec in site_specs:
        site_summaries.append(
            {
                "layer_idx": int(site_spec["layer_idx"]),
                "hook_point": str(site_spec.get("hook_point", "resid_post")),
                "position_key": str(site_spec.get("position_key", "answer_start")),
                "position_mode": str(site_spec.get("position_mode", "through_end")),
                "token_offsets": list(site_spec.get("token_offsets", [])),
            }
        )

    first_layer, first_hook_point = next(iter(grouped_sites.keys()))
    result = _summarize_intervention_records(
        records,
        layer_idx=first_layer,
        hook_point=first_hook_point,
        extra_fields={
            "site_count": len(site_specs),
            "sites": site_summaries,
        },
    )
    if return_records:
        result["sample_records"] = records
    return result


def run_window_patching_intervention(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str,
    source_sequences: list[torch.Tensor],
    source_prompt_key: str,
    window_type: str,
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    prompt_key: str = "prompt",
    return_records: bool = False,
    parse_fn=default_parse_answer,
    token_position_fn=default_compute_token_positions,
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
) -> dict[str, Any]:
    target_module = _get_hook_module(model, layer_idx, hook_point)
    records: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(dataset):
        base_prompt = get_prompt(sample, prompt_key)
        source_prompt = get_prompt(sample, source_prompt_key)

        tok_base = token_position_fn(base_prompt, tokenizer)
        tok_source = token_position_fn(source_prompt, tokenizer)
        chat_prompt = format_chat_prompt(base_prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        source_hidden = source_sequences[sample_index]
        source_len = source_hidden.shape[0]

        try:
            (base_start, base_end), (source_start, source_end) = _resolve_window_range(
                tok_base,
                tok_source,
                window_type,
                seq_len,
                source_len,
            )
        except ValueError:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": f"unknown_window_type:{window_type}",
            })
            continue

        if min(base_start, source_start) < 0 or base_end <= base_start or source_end <= source_start:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": "missing_window_bounds",
            })
            continue

        window_len = min(base_end - base_start, source_end - source_start)
        if window_len <= 0:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": "empty_window",
            })
            continue

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output
            hidden_new = hidden.clone()
            source_slice = source_hidden[source_start:source_start + window_len].to(hidden.device, dtype=hidden.dtype)
            hidden_new[0, base_start:base_start + window_len] = source_slice
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        valid_symbols = get_valid_output_symbols(sample)
        handle = target_module.register_forward_hook(_hook)
        try:
            text, log_probs = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
                parse_fn=parse_fn,
            )
            base_logp = log_probs[gold_base_ids[sample_index]].item() if gold_base_ids[sample_index] >= 0 else float("-inf")
            cf_logp = log_probs[gold_cf_ids[sample_index]].item() if gold_cf_ids[sample_index] >= 0 else float("-inf")
        finally:
            handle.remove()

        parsed = parse_fn(text, valid_symbols=valid_symbols)
        parsed_base = parse_fn(baseline_outputs[sample_index], valid_symbols=valid_symbols)
        flip_to_cf = parsed == sample["cf_answer"] and parsed != parsed_base
        cf_preferred = cf_logp > base_logp
        baseline_log_probs_sample = None
        if baseline_log_probs is not None:
            baseline_log_probs_sample = np.asarray(baseline_log_probs[sample_index], dtype=np.float64)
        patched_probs = np.exp(log_probs.numpy())
        baseline_probs = np.exp(baseline_log_probs_sample) if baseline_log_probs_sample is not None else None
        records.append({
            "sample_index": sample_index,
            "is_valid": True,
            "parsed": parsed,
            "parsed_base": parsed_base,
            "gold_base": sample["gold_answer"],
            "gold_cf": sample["cf_answer"],
            "flip_to_cf": flip_to_cf,
            "cf_preferred": cf_preferred,
            "delta_logp": float(cf_logp - base_logp),
            "base_logp": float(base_logp),
            "cf_logp": float(cf_logp),
            "kl_divergence": (
                float(kl_divergence_categorical(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
            "js_divergence": (
                float(jensen_shannon_divergence(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
        })

    result = _summarize_intervention_records(
        records,
        layer_idx=layer_idx,
        hook_point=hook_point,
        extra_fields={
            "source_prompt_key": source_prompt_key,
            "window_type": window_type,
        },
    )
    if return_records:
        result["sample_records"] = records
    return result


def run_answer_onset_window_patching(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str,
    source_sequences: list[torch.Tensor],
    source_prompt_key: str,
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    prompt_key: str = "prompt",
    return_records: bool = False,
    parse_fn=default_parse_answer,
    token_position_fn=default_compute_token_positions,
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
) -> dict[str, Any]:
    return run_window_patching_intervention(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        hook_point=hook_point,
        source_sequences=source_sequences,
        source_prompt_key=source_prompt_key,
        window_type="answer_onset",
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
        prompt_key=prompt_key,
        return_records=return_records,
        parse_fn=parse_fn,
        token_position_fn=token_position_fn,
        baseline_log_probs=baseline_log_probs,
    )


def run_latent_intervention(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    hook_point: str,
    autoencoder: nn.Module,
    feature_indices: list[int],
    target_latents: np.ndarray | None,
    mode: str,
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    prompt_key: str = "prompt",
    baseline_log_probs: list[torch.Tensor | np.ndarray] | None = None,
    parse_fn=default_parse_answer,
) -> dict[str, Any]:
    target_module = _get_hook_module(model, layer_idx, hook_point)
    records: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(dataset):
        prompt = get_prompt(sample, prompt_key)
        token_positions = default_compute_token_positions(prompt, tokenizer)
        answer_pos = token_positions.get("answer_start", -1)
        if answer_pos < 0:
            records.append({
                "sample_index": sample_index,
                "is_valid": False,
                "invalid_reason": "missing_answer_start",
            })
            continue

        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]

        if mode == "interchange":
            if target_latents is None:
                raise ValueError("interchange mode requires target_latents")
            if target_latents.shape[1] == len(feature_indices):
                target_slice = target_latents[sample_index]
            else:
                target_slice = target_latents[sample_index, feature_indices]
            target_values = torch.tensor(target_slice, dtype=torch.float32)
        else:
            target_values = None

        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] != seq_len:
                return output
            hidden_new = hidden.clone()
            for position in range(answer_pos, seq_len):
                x_pos = hidden_new[0, position].unsqueeze(0)
                x_mod = apply_latent_intervention(
                    autoencoder,
                    x_pos,
                    feature_indices,
                    target_values=target_values,
                    mode=mode,
                )
                hidden_new[0, position] = x_mod.squeeze(0).to(hidden.device, dtype=hidden.dtype)
            if isinstance(output, tuple):
                return (hidden_new,) + output[1:]
            return hidden_new

        valid_symbols = get_valid_output_symbols(sample)
        handle = target_module.register_forward_hook(_hook)
        try:
            text, log_probs = greedy_decode_until_answer(
                model,
                tokenizer,
                input_ids,
                valid_symbols=valid_symbols,
                max_new_tokens=8,
            )
            base_logp = log_probs[gold_base_ids[sample_index]].item() if gold_base_ids[sample_index] >= 0 else float("-inf")
            cf_logp = log_probs[gold_cf_ids[sample_index]].item() if gold_cf_ids[sample_index] >= 0 else float("-inf")
        finally:
            handle.remove()

        parsed = parse_fn(text, valid_symbols=valid_symbols)
        parsed_base = parse_fn(baseline_outputs[sample_index], valid_symbols=valid_symbols)
        baseline_log_probs_sample = None
        if baseline_log_probs is not None:
            baseline_log_probs_sample = np.asarray(baseline_log_probs[sample_index], dtype=np.float64)
        patched_probs = np.exp(log_probs.numpy())
        baseline_probs = np.exp(baseline_log_probs_sample) if baseline_log_probs_sample is not None else None

        records.append({
            "sample_index": sample_index,
            "is_valid": True,
            "parsed": parsed,
            "parsed_base": parsed_base,
            "gold_base": sample["gold_answer"],
            "gold_cf": sample["cf_answer"],
            "flip_to_cf": parsed == sample["cf_answer"] and parsed != parsed_base,
            "cf_preferred": cf_logp > base_logp,
            "delta_logp": float(cf_logp - base_logp),
            "base_logp": float(base_logp),
            "cf_logp": float(cf_logp),
            "kl_divergence": (
                float(kl_divergence_categorical(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
            "js_divergence": (
                float(jensen_shannon_divergence(patched_probs, baseline_probs))
                if baseline_probs is not None else None
            ),
        })

    return _summarize_intervention_records(
        records,
        layer_idx=layer_idx,
        hook_point=hook_point,
        extra_fields={
            "mode": mode,
            "n_features": len(feature_indices),
            "feature_indices": feature_indices,
        },
    )


def match_same_rule_indices(dataset: list[dict[str, Any]]) -> list[tuple[int, int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(dataset):
        groups[sample["rule2_id"]].append(index)

    pairs: list[tuple[int, int]] = []
    for index, sample in enumerate(dataset):
        candidates = [candidate for candidate in groups[sample["rule2_id"]] if candidate != index]
        if candidates:
            pairs.append((index, candidates[0]))
    return pairs


def r2_score_multi(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-10))
