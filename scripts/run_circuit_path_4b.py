"""Stage B.1 runner: 4B circuit-closure analysis around Gemma 4B L23 h3.

This runner reuses the canonical Direction 3 split and the existing per-head
delta intervention stack to measure:
  - source decomposition for the canonical writer head (query-only, KV-only,
    KV-on-definition-only)
  - downstream mediation through L24 and later layers
  - L24 role classification via forwarding / amplification / routing metrics
  - h3 necessity cross-checks on canonical, filler_padded, and switch_special
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from run_interface_invariance import apply_structural_variant
from supplement_experiment_utils import (  # noqa: E402
    DEFAULT_SEEDS,
    add_wilson,
    aggregate_seed_metrics,
    compare_seed_metrics,
    get_git_commit,
    load_canonical_seed_split,
    parse_int_list,
    prepare_output_dir,
    save_json,
)
from src.datasets.ruleswitch.generator import compute_token_positions  # noqa: E402
from src.interventions.experiment_utils import (  # noqa: E402
    _infer_attention_head_layout,
    _resolve_intervention_positions,
    _summarize_intervention_records,
    collect_per_head_output_deltas,
    compute_gold_token_ids,
    generate_baseline_outputs,
    get_prompt,
    get_valid_output_symbols,
    greedy_decode_until_answer,
    run_per_head_zero_ablation,
)
from src.models.hf_wrapper import _get_hook_module, format_chat_prompt, load_model  # noqa: E402
from src.models.model_configs import load_model_config  # noqa: E402
from src.reporting.statistics import bootstrap_confidence_interval, jensen_shannon_divergence  # noqa: E402
from src.runtime import configure_hf_environment  # noqa: E402


configure_hf_environment()


DEFAULT_DIRECTION3_SUBDIR = "results/direction3_linear_ceiling/20260412_093331/c3_1_rank_sweep"
DEFAULT_OUTPUT_ROOT = "runs/circuit_path_4b"
DEFAULT_VARIANTS = ["canonical", "filler_padded", "switch_special"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage B.1 4B circuit-closure analyses")
    parser.add_argument("--model-config", default="gemma3_4b_it")
    parser.add_argument("--direction3-subdir", default=DEFAULT_DIRECTION3_SUBDIR)
    parser.add_argument("--seed-list", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--layer-idx", type=int, default=23)
    parser.add_argument("--head-idx", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _apply_smoke_overrides(args: argparse.Namespace) -> None:
    if not args.smoke:
        return
    args.seed_list = "42"
    args.batch_size = 2
    args.bootstrap_samples = 500


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _release_model(model, tokenizer) -> None:
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_num_hidden_layers(model) -> int:
    config = getattr(model, "config", None)
    if config is None:
        raise AttributeError("Model does not expose a config object")
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(config, attr, None)
        if value is not None:
            return int(value)
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        for attr in ("num_hidden_layers", "n_layer", "num_layers"):
            value = getattr(text_config, attr, None)
            if value is not None:
                return int(value)
    raise AttributeError("Could not infer the model's hidden-layer count")


def _load_eager_model(model_config_name: str):
    model_config = load_model_config(model_config_name)
    loading = model_config.get("loading", {})
    model, tokenizer = load_model(
        model_id=model_config["hf_model_id"],
        dtype=loading.get("dtype", "bfloat16"),
        device_map=loading.get("device_map", "auto"),
        load_in_8bit=loading.get("load_in_8bit", False),
        attn_implementation="eager",
    )
    return model, tokenizer


def _tokenize_with_offsets(prompt: str, tokenizer) -> tuple[str, list[tuple[int, int]], torch.Tensor]:
    text = format_chat_prompt(prompt, tokenizer)
    encoding = tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
    input_ids = encoding["input_ids"]
    offsets = [tuple(pair) for pair in encoding["offset_mapping"][0].tolist()]
    return text, offsets, input_ids


def _definition_span_positions(prompt: str, tokenizer) -> list[int]:
    text, offsets, _ = _tokenize_with_offsets(prompt, tokenizer)
    start_char = text.find("Rule 1:")
    end_char = text.find("Active rule: Rule 1")
    if start_char < 0 or end_char < 0 or end_char <= start_char:
        raise ValueError("Could not identify rule-definition span in prompt")
    positions: list[int] = []
    for token_idx, (char_start, char_end) in enumerate(offsets):
        if char_end <= char_start:
            continue
        if char_end > start_char and char_start < end_char:
            positions.append(token_idx)
    return positions


def _infer_kv_layout(attn_module: torch.nn.Module, head_dim: int, num_heads: int) -> tuple[int, int]:
    if not hasattr(attn_module, "k_proj"):
        raise AttributeError("Attention module does not expose k_proj")
    kv_out_features = int(attn_module.k_proj.weight.shape[0])
    if kv_out_features % head_dim != 0:
        raise ValueError(f"k_proj width {kv_out_features} is not divisible by head_dim={head_dim}")
    num_kv_heads = kv_out_features // head_dim
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads={num_heads} is not divisible by num_kv_heads={num_kv_heads}"
        )
    return num_kv_heads, num_heads // num_kv_heads


def _make_slice_patch_hook(
    source_hidden: torch.Tensor,
    *,
    start: int,
    end: int,
    positions: list[int] | None = None,
):
    def _hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        patched = hidden.clone()
        source = source_hidden.to(device=hidden.device, dtype=hidden.dtype)
        target_positions = positions if positions is not None else list(range(min(hidden.shape[1], source.shape[0])))
        for pos in target_positions:
            if 0 <= pos < hidden.shape[1] and pos < source.shape[0]:
                patched[0, pos, start:end] = source[pos, start:end]
        if isinstance(output, tuple):
            return (patched,) + output[1:]
        return patched

    return _hook


def _capture_attention_state(
    model,
    tokenizer,
    prompt: str,
    *,
    layer_idx: int,
    patch_q: dict[str, Any] | None = None,
    patch_k: dict[str, Any] | None = None,
    patch_v: dict[str, Any] | None = None,
    capture_qkv: bool = True,
    capture_o_input: bool = True,
) -> dict[str, torch.Tensor]:
    attn_module = _get_hook_module(model, layer_idx, "attn_out")
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def _capture_q(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["q"] = hidden.detach().cpu().float()[0]

    def _capture_k(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["k"] = hidden.detach().cpu().float()[0]

    def _capture_v(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["v"] = hidden.detach().cpu().float()[0]

    def _capture_o(_module, inputs, _output):
        captured["o_input"] = inputs[0].detach().cpu().float()[0]

    if patch_q is not None:
        handles.append(attn_module.q_proj.register_forward_hook(_make_slice_patch_hook(**patch_q)))
    if patch_k is not None:
        handles.append(attn_module.k_proj.register_forward_hook(_make_slice_patch_hook(**patch_k)))
    if patch_v is not None:
        handles.append(attn_module.v_proj.register_forward_hook(_make_slice_patch_hook(**patch_v)))
    if capture_qkv:
        handles.extend(
            [
                attn_module.q_proj.register_forward_hook(_capture_q),
                attn_module.k_proj.register_forward_hook(_capture_k),
                attn_module.v_proj.register_forward_hook(_capture_v),
            ]
        )
    if capture_o_input:
        handles.append(attn_module.o_proj.register_forward_hook(_capture_o))

    try:
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        with torch.no_grad():
            model(input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    if capture_qkv:
        for key in ("q", "k", "v"):
            if key not in captured:
                raise RuntimeError(f"Failed to capture {key}_proj outputs")
    if capture_o_input and "o_input" not in captured:
        raise RuntimeError("Failed to capture attention o_proj input")
    return captured


def _head_delta_tensor(
    delta_model: np.ndarray,
    *,
    seq_len: int,
    num_heads: int,
    d_model: int,
    head_idx: int,
) -> torch.Tensor:
    tensor = torch.zeros((seq_len, num_heads, d_model), dtype=torch.float32)
    tensor[:, head_idx, :] = torch.tensor(delta_model, dtype=torch.float32)
    return tensor


def _build_source_decomposition_deltas(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    head_idx: int,
) -> dict[str, list[torch.Tensor]]:
    attn_module = _get_hook_module(model, layer_idx, "attn_out")
    num_heads, head_dim = _infer_attention_head_layout(attn_module)
    num_kv_heads, kv_group_size = _infer_kv_layout(attn_module, head_dim, num_heads)
    kv_head_idx = head_idx // kv_group_size
    if kv_head_idx >= num_kv_heads:
        raise IndexError(
            f"Head {head_idx} maps to KV head {kv_head_idx}, but only {num_kv_heads} KV heads exist"
        )

    q_start = head_idx * head_dim
    q_end = q_start + head_dim
    kv_start = kv_head_idx * head_dim
    kv_end = kv_start + head_dim
    o_proj_weight = attn_module.o_proj.weight.detach().cpu().float()
    head_weight = o_proj_weight[:, q_start:q_end].numpy()
    d_model = int(o_proj_weight.shape[0])

    results = {
        "query_only": [],
        "kv_all_tokens": [],
        "kv_definition_only": [],
    }

    for sample in dataset:
        prompt = sample["prompt"]
        cf_prompt = sample["cf_prompt"]
        base_state = _capture_attention_state(
            model,
            tokenizer,
            prompt,
            layer_idx=layer_idx,
            capture_qkv=True,
            capture_o_input=True,
        )
        cf_state = _capture_attention_state(
            model,
            tokenizer,
            cf_prompt,
            layer_idx=layer_idx,
            capture_qkv=True,
            capture_o_input=False,
        )
        base_o = base_state["o_input"]
        base_o_heads = base_o.reshape(base_o.shape[0], num_heads, head_dim)
        def_positions = _definition_span_positions(prompt, tokenizer)

        query_hybrid = _capture_attention_state(
            model,
            tokenizer,
            prompt,
            layer_idx=layer_idx,
            patch_q={"source_hidden": cf_state["q"], "start": q_start, "end": q_end, "positions": None},
            capture_qkv=False,
            capture_o_input=True,
        )
        kv_all_hybrid = _capture_attention_state(
            model,
            tokenizer,
            prompt,
            layer_idx=layer_idx,
            patch_k={"source_hidden": cf_state["k"], "start": kv_start, "end": kv_end, "positions": None},
            patch_v={"source_hidden": cf_state["v"], "start": kv_start, "end": kv_end, "positions": None},
            capture_qkv=False,
            capture_o_input=True,
        )
        kv_def_hybrid = _capture_attention_state(
            model,
            tokenizer,
            prompt,
            layer_idx=layer_idx,
            patch_k={"source_hidden": cf_state["k"], "start": kv_start, "end": kv_end, "positions": def_positions},
            patch_v={"source_hidden": cf_state["v"], "start": kv_start, "end": kv_end, "positions": def_positions},
            capture_qkv=False,
            capture_o_input=True,
        )

        for name, hybrid_state in (
            ("query_only", query_hybrid),
            ("kv_all_tokens", kv_all_hybrid),
            ("kv_definition_only", kv_def_hybrid),
        ):
            hybrid_heads = hybrid_state["o_input"].reshape(base_o.shape[0], num_heads, head_dim)
            delta_head = hybrid_heads[:, head_idx, :] - base_o_heads[:, head_idx, :]
            delta_model = (delta_head.numpy() @ head_weight.T).astype(np.float32)
            results[name].append(
                _head_delta_tensor(
                    delta_model,
                    seq_len=base_o.shape[0],
                    num_heads=num_heads,
                    d_model=d_model,
                    head_idx=head_idx,
                )
            )

    return results


def _make_delta_add_hook(delta_matrix: torch.Tensor, positions: list[int], seq_len: int):
    def _hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] != seq_len:
            return output
        hidden_new = hidden.clone()
        typed_delta = delta_matrix.to(device=hidden.device, dtype=hidden.dtype)
        for position in positions:
            if 0 <= position < min(seq_len, typed_delta.shape[0]):
                hidden_new[0, position] = hidden_new[0, position] + typed_delta[position]
        if isinstance(output, tuple):
            return (hidden_new,) + output[1:]
        return hidden_new

    return _hook


def _make_zero_positions_hook(positions: list[int], seq_len: int):
    def _hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] != seq_len:
            return output
        hidden_new = hidden.clone()
        for position in positions:
            if 0 <= position < seq_len:
                hidden_new[0, position] = 0
        if isinstance(output, tuple):
            return (hidden_new,) + output[1:]
        return hidden_new

    return _hook


def _run_h3_delta_with_downstream_zero(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    h3_deltas: list[torch.Tensor],
    zero_layers: list[int],
    baseline_outputs: list[str],
    gold_base_ids: list[int],
    gold_cf_ids: list[int],
    position_key: str = "answer_start",
    position_mode: str = "through_end",
) -> dict[str, Any]:
    target_module = _get_hook_module(model, layer_idx, "attn_out")
    zero_modules = [
        _get_hook_module(model, downstream_layer, hook_point)
        for downstream_layer in zero_layers
        for hook_point in ("attn_out", "mlp_out")
    ]
    records: list[dict[str, Any]] = []

    for sample_index, sample in enumerate(dataset):
        prompt = get_prompt(sample, "prompt")
        token_positions = compute_token_positions(prompt, tokenizer)
        chat_prompt = format_chat_prompt(prompt, tokenizer)
        input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
        seq_len = input_ids.shape[1]
        target_positions = _resolve_intervention_positions(
            token_positions,
            seq_len,
            position_key=position_key,
            position_mode=position_mode,
            token_offsets=None,
        )
        if not target_positions:
            records.append(
                {
                    "sample_index": sample_index,
                    "is_valid": False,
                    "invalid_reason": f"missing_{position_key}",
                }
            )
            continue

        delta_matrix = h3_deltas[sample_index]
        if delta_matrix.ndim != 2:
            raise ValueError("Each h3 delta must have shape (seq_len, d_model)")
        if delta_matrix.shape[0] < seq_len:
            raise ValueError(
                f"Delta sequence too short for sample {sample_index}: {delta_matrix.shape[0]} < {seq_len}"
            )

        handles = [target_module.register_forward_hook(_make_delta_add_hook(delta_matrix, target_positions, seq_len))]
        handles.extend(module.register_forward_hook(_make_zero_positions_hook(target_positions, seq_len)) for module in zero_modules)
        valid_symbols = get_valid_output_symbols(sample)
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
            for handle in handles:
                handle.remove()

        parsed = sample["cf_answer"] if text == sample["cf_answer"] else text.strip()
        parsed_base = baseline_outputs[sample_index].strip()
        flip_to_cf = parsed == sample["cf_answer"] and parsed != parsed_base
        cf_preferred = cf_logp > base_logp
        records.append(
            {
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
                "kl_divergence": None,
                "js_divergence": None,
            }
        )

    result = _summarize_intervention_records(
        records,
        layer_idx=layer_idx,
        hook_point="attn_out",
        extra_fields={
            "zero_layers": [int(layer) for layer in zero_layers],
            "position_key": position_key,
            "position_mode": position_mode,
        },
    )
    result["sample_records"] = records
    return result


def _capture_l24_branch_effect(
    model,
    tokenizer,
    sample: dict[str, Any],
    *,
    h3_delta: torch.Tensor,
    layer_idx: int,
    l24_layer: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    prompt = sample["prompt"]
    token_positions = compute_token_positions(prompt, tokenizer)
    chat_prompt = format_chat_prompt(prompt, tokenizer)
    input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
    seq_len = input_ids.shape[1]
    answer_pos = token_positions.get("answer_start", -1)
    if answer_pos < 0:
        raise ValueError("Missing answer_start position")
    target_positions = _resolve_intervention_positions(
        token_positions,
        seq_len,
        position_key="answer_start",
        position_mode="through_end",
        token_offsets=None,
    )

    l24_attn = _get_hook_module(model, l24_layer, "attn_out")
    l24_mlp = _get_hook_module(model, l24_layer, "mlp_out")
    l23_attn = _get_hook_module(model, layer_idx, "attn_out")

    def _collect_branch_outputs(with_patch: bool) -> tuple[np.ndarray, np.ndarray]:
        captured: dict[str, torch.Tensor] = {}
        handles = []

        def _capture_attn(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["attn"] = hidden.detach().cpu().float()[0]

        def _capture_mlp(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured["mlp"] = hidden.detach().cpu().float()[0]

        handles.append(l24_attn.register_forward_hook(_capture_attn))
        handles.append(l24_mlp.register_forward_hook(_capture_mlp))
        if with_patch:
            handles.append(l23_attn.register_forward_hook(_make_delta_add_hook(h3_delta, target_positions, seq_len)))
        try:
            with torch.no_grad():
                model(input_ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()

        if "attn" not in captured or "mlp" not in captured:
            raise RuntimeError("Failed to capture L24 branch outputs")
        return captured["attn"].numpy(), captured["mlp"].numpy()

    base_attn, base_mlp = _collect_branch_outputs(with_patch=False)
    patched_attn, patched_mlp = _collect_branch_outputs(with_patch=True)
    x = h3_delta[answer_pos].detach().cpu().float().numpy()
    y = (patched_attn[answer_pos] + patched_mlp[answer_pos] - base_attn[answer_pos] - base_mlp[answer_pos]).astype(np.float32)
    cosine = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-10))
    return x.astype(np.float32), y, cosine


def _capture_future_attention_js(
    model,
    tokenizer,
    sample: dict[str, Any],
    *,
    h3_delta: torch.Tensor,
    layer_idx: int,
    start_layer: int,
) -> float:
    prompt = sample["prompt"]
    token_positions = compute_token_positions(prompt, tokenizer)
    chat_prompt = format_chat_prompt(prompt, tokenizer)
    input_ids = tokenizer(chat_prompt, return_tensors="pt")["input_ids"].to(model.device)
    seq_len = input_ids.shape[1]
    answer_pos = token_positions.get("answer_start", -1)
    if answer_pos < 0:
        raise ValueError("Missing answer_start position")
    target_positions = _resolve_intervention_positions(
        token_positions,
        seq_len,
        position_key="answer_start",
        position_mode="through_end",
        token_offsets=None,
    )
    l23_attn = _get_hook_module(model, layer_idx, "attn_out")

    def _forward(with_patch: bool):
        handles = []
        if with_patch:
            handles.append(l23_attn.register_forward_hook(_make_delta_add_hook(h3_delta, target_positions, seq_len)))
        try:
            with torch.no_grad():
                outputs = model(input_ids, use_cache=False, output_attentions=True)
        finally:
            for handle in handles:
                handle.remove()
        return outputs.attentions

    base_attentions = _forward(with_patch=False)
    patched_attentions = _forward(with_patch=True)
    js_values: list[float] = []
    for layer in range(start_layer, len(base_attentions)):
        attn_base = base_attentions[layer][0, :, answer_pos, : answer_pos + 1].detach().cpu().float().numpy()
        attn_patch = patched_attentions[layer][0, :, answer_pos, : answer_pos + 1].detach().cpu().float().numpy()
        for head_idx in range(attn_base.shape[0]):
            base_dist = attn_base[head_idx]
            patch_dist = attn_patch[head_idx]
            if base_dist.sum() <= 0 or patch_dist.sum() <= 0:
                continue
            js_values.append(float(jensen_shannon_divergence(base_dist, patch_dist)))
    return float(np.mean(js_values)) if js_values else 0.0


def _bootstrap_mean_ci(values: list[float], *, n_boot: int, seed: int) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    summary = bootstrap_confidence_interval(array, n_boot=n_boot, seed=seed)
    return {"mean": float(summary["mean"]), "low": float(summary["low"]), "high": float(summary["high"])}


def _run_variant_necessity(
    model,
    tokenizer,
    dataset: list[dict[str, Any]],
    *,
    layer_idx: int,
    head_idx: int,
    batch_size: int,
) -> dict[str, Any]:
    baseline_outputs = generate_baseline_outputs(model, tokenizer, dataset, batch_size=batch_size)
    gold_base_ids = compute_gold_token_ids(tokenizer, dataset, "gold_answer")
    gold_cf_ids = compute_gold_token_ids(tokenizer, dataset, "cf_answer")
    per_head_deltas, _ = collect_per_head_output_deltas(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        desc=f"Variant per-head deltas L{layer_idx}",
    )
    full_metric = run_per_head_zero_ablation(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        per_head_output_deltas=per_head_deltas,
        ablated_heads=[],
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
        position_key="answer_start",
        position_mode="through_end",
        return_records=True,
    )
    ablated_metric = run_per_head_zero_ablation(
        model,
        tokenizer,
        dataset,
        layer_idx=layer_idx,
        per_head_output_deltas=per_head_deltas,
        ablated_heads=[head_idx],
        baseline_outputs=baseline_outputs,
        gold_base_ids=gold_base_ids,
        gold_cf_ids=gold_cf_ids,
        position_key="answer_start",
        position_mode="through_end",
        return_records=True,
    )
    return {
        "full_metric": add_wilson(full_metric),
        "ablated_metric": add_wilson(ablated_metric),
        "necessity_score": float(full_metric["flip_to_cf_rate"] - ablated_metric["flip_to_cf_rate"]),
    }


def _plot_bar_summary(source_summary: dict[str, Any], mediation_summary: dict[str, Any], output_dir: Path) -> None:
    rows = [
        ("Full h3", mediation_summary["full_h3"]["pooled_flip_rate"]),
        ("Query-only", source_summary["query_only"]["pooled_flip_rate"]),
        ("KV-only", source_summary["kv_all_tokens"]["pooled_flip_rate"]),
        ("KV def-only", source_summary["kv_definition_only"]["pooled_flip_rate"]),
        ("Direct (L24+ off)", mediation_summary["direct_h3"]["pooled_flip_rate"]),
        ("L24 only", mediation_summary["l24_window"]["pooled_flip_rate"]),
    ]
    labels = [label for label, _ in rows]
    values = [value for _, value in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(np.arange(len(labels)), values, color=["#1f4e79", "#4c78a8", "#72b7b2", "#a0cbe8", "#f58518", "#e45756"])
    ax.set_ylabel("Flip-to-CF rate")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("4B circuit path summary around L23 h3")
    fig.tight_layout()
    fig.savefig(output_dir / "circuit_summary_bar.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    _apply_smoke_overrides(args)
    output_dir = prepare_output_dir(output_root=args.output_root, output_dir=args.output_dir)
    direction3_subdir = Path(args.direction3_subdir)
    seeds = parse_int_list(args.seed_list)

    model, tokenizer = _load_eager_model(args.model_config)
    try:
        num_hidden_layers = _get_num_hidden_layers(model)
        source_seed_metrics: dict[str, dict[int, dict[str, Any]]] = {
            "query_only": {},
            "kv_all_tokens": {},
            "kv_definition_only": {},
        }
        mediation_seed_metrics: dict[str, dict[int, dict[str, Any]]] = {
            "full_h3": {},
            "direct_h3": {},
            "l24_window": {},
        }
        role_rows: list[dict[str, Any]] = []
        routing_values: list[float] = []
        variant_seed_rows: list[dict[str, Any]] = []

        for seed in seeds:
            _, test_data, _, _, _ = load_canonical_seed_split(direction3_subdir, seed)
            if args.smoke:
                test_data = test_data[:16]

            baseline_outputs = generate_baseline_outputs(model, tokenizer, test_data, batch_size=args.batch_size)
            gold_base_ids = compute_gold_token_ids(tokenizer, test_data, "gold_answer")
            gold_cf_ids = compute_gold_token_ids(tokenizer, test_data, "cf_answer")

            full_per_head_deltas, head_meta = collect_per_head_output_deltas(
                model,
                tokenizer,
                test_data,
                layer_idx=args.layer_idx,
                desc=f"Seed {seed} canonical per-head deltas",
            )
            full_h3_metric = run_per_head_zero_ablation(
                model,
                tokenizer,
                test_data,
                layer_idx=args.layer_idx,
                per_head_output_deltas=full_per_head_deltas,
                ablated_heads=[head for head in range(head_meta["num_heads"]) if head != args.head_idx],
                baseline_outputs=baseline_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
                position_key="answer_start",
                position_mode="through_end",
                return_records=True,
            )
            mediation_seed_metrics["full_h3"][seed] = full_h3_metric

            source_deltas = _build_source_decomposition_deltas(
                model,
                tokenizer,
                test_data,
                layer_idx=args.layer_idx,
                head_idx=args.head_idx,
            )
            for source_name, per_head_tensors in source_deltas.items():
                source_metric = run_per_head_zero_ablation(
                    model,
                    tokenizer,
                    test_data,
                    layer_idx=args.layer_idx,
                    per_head_output_deltas=per_head_tensors,
                    ablated_heads=[],
                    baseline_outputs=baseline_outputs,
                    gold_base_ids=gold_base_ids,
                    gold_cf_ids=gold_cf_ids,
                    position_key="answer_start",
                    position_mode="through_end",
                    return_records=True,
                )
                source_seed_metrics[source_name][seed] = source_metric

            h3_deltas = [tensor[:, args.head_idx, :].detach().cpu().float() for tensor in full_per_head_deltas]
            direct_metric = _run_h3_delta_with_downstream_zero(
                model,
                tokenizer,
                test_data,
                layer_idx=args.layer_idx,
                h3_deltas=h3_deltas,
                zero_layers=list(range(args.layer_idx + 1, num_hidden_layers)),
                baseline_outputs=baseline_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
            )
            l24_window_metric = _run_h3_delta_with_downstream_zero(
                model,
                tokenizer,
                test_data,
                layer_idx=args.layer_idx,
                h3_deltas=h3_deltas,
                zero_layers=list(range(args.layer_idx + 2, num_hidden_layers)),
                baseline_outputs=baseline_outputs,
                gold_base_ids=gold_base_ids,
                gold_cf_ids=gold_cf_ids,
            )
            mediation_seed_metrics["direct_h3"][seed] = direct_metric
            mediation_seed_metrics["l24_window"][seed] = l24_window_metric

            role_x: list[np.ndarray] = []
            role_y: list[np.ndarray] = []
            role_cosines: list[float] = []
            for sample, h3_delta in zip(test_data, h3_deltas):
                x, y, cosine = _capture_l24_branch_effect(
                    model,
                    tokenizer,
                    sample,
                    h3_delta=h3_delta,
                    layer_idx=args.layer_idx,
                    l24_layer=args.layer_idx + 1,
                )
                role_x.append(x)
                role_y.append(y)
                role_cosines.append(cosine)
                routing_values.append(
                    _capture_future_attention_js(
                        model,
                        tokenizer,
                        sample,
                        h3_delta=h3_delta,
                        layer_idx=args.layer_idx,
                        start_layer=args.layer_idx + 2,
                    )
                )

            if role_x and role_y:
                x_mat = np.stack(role_x, axis=0)
                y_mat = np.stack(role_y, axis=0)
                cv = KFold(n_splits=min(5, len(role_x)), shuffle=True, random_state=seed)
                r2_scores: list[float] = []
                for train_idx, test_idx in cv.split(x_mat):
                    ridge = Ridge(alpha=10.0)
                    ridge.fit(x_mat[train_idx], y_mat[train_idx])
                    r2_scores.append(float(ridge.score(x_mat[test_idx], y_mat[test_idx])))
                norm_ratios = np.linalg.norm(y_mat, axis=1) / (np.linalg.norm(x_mat, axis=1) + 1e-10)
                role_rows.append(
                    {
                        "seed": int(seed),
                        "ridge_cv_r2_mean": float(np.mean(r2_scores)),
                        "ridge_cv_r2_std": float(np.std(r2_scores)),
                        "cosine_mean": float(np.mean(role_cosines)),
                        "cosine_std": float(np.std(role_cosines)),
                        "norm_ratio_mean": float(np.mean(norm_ratios)),
                        "norm_ratio_std": float(np.std(norm_ratios)),
                    }
                )

            for variant_name in DEFAULT_VARIANTS:
                variant_data = test_data
                if variant_name != "canonical":
                    variant_data = apply_structural_variant(test_data, variant_name)
                variant_result = _run_variant_necessity(
                    model,
                    tokenizer,
                    variant_data,
                    layer_idx=args.layer_idx,
                    head_idx=args.head_idx,
                    batch_size=args.batch_size,
                )
                variant_seed_rows.append(
                    {
                        "seed": int(seed),
                        "variant": variant_name,
                        "full_flip": float(variant_result["full_metric"]["flip_to_cf_rate"]),
                        "ablated_flip": float(variant_result["ablated_metric"]["flip_to_cf_rate"]),
                        "necessity_score": float(variant_result["necessity_score"]),
                    }
                )

        source_summary = {
            name: aggregate_seed_metrics(metrics, n_boot=args.bootstrap_samples, seed=20260418)
            for name, metrics in source_seed_metrics.items()
        }
        mediation_summary = {
            name: aggregate_seed_metrics(metrics, n_boot=args.bootstrap_samples, seed=20260418)
            for name, metrics in mediation_seed_metrics.items()
        }
        mediation_differences = {
            "l24_gain_over_direct": compare_seed_metrics(
                mediation_seed_metrics["direct_h3"],
                mediation_seed_metrics["l24_window"],
                n_boot=args.bootstrap_samples,
                seed=20260418,
                tost_margin=0.05,
            ),
            "post_l24_gain": compare_seed_metrics(
                mediation_seed_metrics["l24_window"],
                mediation_seed_metrics["full_h3"],
                n_boot=args.bootstrap_samples,
                seed=20260418,
                tost_margin=0.05,
            ),
        }

        role_df = pd.DataFrame(role_rows)
        routing_summary = _bootstrap_mean_ci(routing_values, n_boot=args.bootstrap_samples, seed=20260418)
        if not role_df.empty:
            role_summary = {
                "ridge_cv_r2_mean": float(role_df["ridge_cv_r2_mean"].mean()),
                "ridge_cv_r2_std": float(role_df["ridge_cv_r2_mean"].std(ddof=0)),
                "cosine_mean": float(role_df["cosine_mean"].mean()),
                "cosine_std": float(role_df["cosine_mean"].std(ddof=0)),
                "norm_ratio_mean": float(role_df["norm_ratio_mean"].mean()),
                "norm_ratio_std": float(role_df["norm_ratio_mean"].std(ddof=0)),
                "routing_js_mean": routing_summary["mean"],
                "routing_js_bootstrap95": {"low": routing_summary["low"], "high": routing_summary["high"]},
            }
        else:
            role_summary = {
                "ridge_cv_r2_mean": 0.0,
                "ridge_cv_r2_std": 0.0,
                "cosine_mean": 0.0,
                "cosine_std": 0.0,
                "norm_ratio_mean": 0.0,
                "norm_ratio_std": 0.0,
                "routing_js_mean": routing_summary["mean"],
                "routing_js_bootstrap95": {"low": routing_summary["low"], "high": routing_summary["high"]},
            }

        variant_df = pd.DataFrame(variant_seed_rows)
        variant_summary: dict[str, Any] = {}
        if not variant_df.empty:
            for variant_name, group in variant_df.groupby("variant"):
                scores = group["necessity_score"].to_numpy(dtype=np.float64)
                summary = bootstrap_confidence_interval(scores, n_boot=args.bootstrap_samples, seed=20260418)
                variant_summary[str(variant_name)] = {
                    "mean_necessity_score": float(np.mean(scores)),
                    "bootstrap95": {"low": float(summary["low"]), "high": float(summary["high"])},
                    "per_seed": group.to_dict(orient="records"),
                }

        save_json(output_dir / "source_decomposition.json", source_summary)
        save_json(output_dir / "mediation_summary.json", mediation_summary)
        save_json(output_dir / "mediation_differences.json", mediation_differences)
        save_json(output_dir / "l24_role_summary.json", role_summary)
        save_json(output_dir / "variant_crosscheck.json", variant_summary)
        variant_df.to_csv(output_dir / "variant_crosscheck.csv", index=False)
        role_df.to_csv(output_dir / "l24_role_rows.csv", index=False)

        summary = {
            "script": Path(__file__).name,
            "git_commit": get_git_commit(REPO_ROOT),
            "model_config": args.model_config,
            "direction3_subdir": str(direction3_subdir),
            "seeds": [int(seed) for seed in seeds],
            "layer_idx": int(args.layer_idx),
            "head_idx": int(args.head_idx),
            "source_decomposition": source_summary,
            "mediation": mediation_summary,
            "mediation_differences": mediation_differences,
            "l24_role": role_summary,
            "variant_crosscheck": variant_summary,
        }
        save_json(output_dir / "summary.json", summary)
        _plot_bar_summary(source_summary, mediation_summary, output_dir)
    finally:
        _release_model(model, tokenizer)


if __name__ == "__main__":
    main()