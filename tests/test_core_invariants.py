"""Regression tests for Round-1 core fixes, CLI entrypoints, and archive checks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from src import runtime as rt
from src.datasets.agree_disagree import evaluate as ad_eval
from src.datasets.arith_op_switch import evaluate as arith_eval
from src.datasets.evidence_selection import evaluate as ev_eval
from src.datasets.ioi import evaluate as ioi_eval
from src.datasets.language_switch import evaluate as ls_eval
from src.datasets.language_switch import generator as ls_gen
from src.datasets.persona_rule_conflict import evaluate as prc_eval
from src.datasets.phrase_switch import evaluate as ps_eval
from src.datasets.ruleswitch import evaluate as rs_eval
from src.datasets.ruleswitch import generator as rs_gen
from src.datasets.sentiment_switch import evaluate as sent_eval
from src.datasets.structswitch import generator as ss_gen
from src.interventions import experiment_utils as eu
from src.interventions import ridge_utils as ru
from src.reporting import statistics as st

ROOT = Path(__file__).resolve().parents[1]


class _DummyTokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 0
    chat_template = None

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ):
        words = text.split()
        ids = [i + 1 for i, _ in enumerate(words)]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        out: dict[str, object] = {"input_ids": ids}
        if return_offsets_mapping:
            offsets = []
            cursor = 0
            for w in words:
                idx = text.index(w, cursor)
                offsets.append((idx, idx + len(w)))
                cursor = idx + len(w)
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i + 1 for i, _ in enumerate(text.split())]

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return "B"


class _DummyLayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyModel(nn.Module):
    def __init__(self, d_model: int = 4, vocab_size: int = 8):
        super().__init__()
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(layers=[_DummyLayer(d_model)])
        self.vocab_size = vocab_size
        self.d_model = d_model

    def forward(self, input_ids: torch.Tensor):
        batch, seq_len = input_ids.shape
        hidden = torch.zeros((batch, seq_len, self.d_model), dtype=torch.float32)
        hidden = self.model.layers[0](hidden)
        logits = torch.zeros((batch, seq_len, self.vocab_size), dtype=torch.float32)
        logits[:, -1, 1] = 2.0
        return SimpleNamespace(logits=logits, hidden_states=(hidden,))


class _DummyAE(nn.Module):
    def __init__(self, latent_dim: int = 6):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = 4
        self.decoder = nn.Linear(latent_dim, 4, bias=False)
        self.weight = nn.Parameter(torch.zeros(1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], self.latent_dim), dtype=torch.float32)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros((z.shape[0], self.d_model), dtype=torch.float32)


def test_run_latent_intervention_forwards_parse_fn_and_slices_permuted_latents():
    model = _DummyModel()
    tok = _DummyTokenizer()
    ae = _DummyAE(latent_dim=6)
    dataset = [{
        "prompt": "Rule 1: a b\nRule 2: c d\nActive rule: Rule 2\nInput: x\nOutput:",
        "gold_answer": "A",
        "cf_answer": "B",
    }]
    parse_calls = []

    def custom_parse(text: str, valid_symbols=None) -> str:
        parse_calls.append((text, valid_symbols))
        return "B"

    # feature_indices=[4, 1] tests out-of-order slicing on full-width target_latents.
    res = eu.run_latent_intervention(
        model,
        tok,
        dataset,
        layer_idx=0,
        hook_point="resid_post",
        autoencoder=ae,
        feature_indices=[4, 1],
        target_latents=np.array([[10, 20, 30, 40, 50, 60]], dtype=np.float32),
        mode="interchange",
        baseline_outputs=["A"],
        gold_base_ids=[-1],
        gold_cf_ids=[-1],
        parse_fn=custom_parse,
    )
    assert res["n_valid"] == 1
    assert np.isfinite(res["mean_delta_logp"])
    assert len(parse_calls) >= 2


def test_run_multi_site_delta_intervention_handles_none_offsets_and_neg_inf_ids():
    model = _DummyModel()
    tok = _DummyTokenizer()
    dataset = [{
        "prompt": "Rule 1: a b\nRule 2: c d\nActive rule: Rule 2\nInput: x\nOutput:",
        "gold_answer": "A",
        "cf_answer": "B",
    }]
    res = eu.run_multi_site_delta_intervention(
        model,
        tok,
        dataset,
        site_specs=[{
            "layer_idx": 0,
            "hook_point": "resid_post",
            "deltas": np.zeros((1, 4), dtype=np.float32),
            "token_offsets": None,
        }],
        baseline_outputs=["A"],
        gold_base_ids=[-1],
        gold_cf_ids=[-1],
    )
    assert res["sites"][0]["token_offsets"] == []
    assert res["mean_delta_logp"] == 0.0
    assert not np.isnan(res["mean_delta_logp"])


def test_ridge_utils_handles_1d_targets():
    rng = np.random.default_rng(0)
    x_tr = rng.normal(size=(24, 5))
    y_tr = x_tr @ np.array([1.0, -0.5, 0.0, 0.2, 0.0])
    x_va = rng.normal(size=(10, 5))
    y_va = x_va @ np.array([1.0, -0.5, 0.0, 0.2, 0.0])
    model, metrics = ru.fit_standardized_ridge(x_tr, y_tr, x_va, y_va, alpha=1.0)
    assert model is not None
    assert np.isfinite(metrics["val_cosine"])


def test_statistics_list_empty_and_n_boot_guards():
    res_list = st.mcnemar_exact([True, False, True, False], [False, True, True, False])
    assert res_list["n"] == 4
    assert 0.0 <= res_list["p_value"] <= 1.0

    res_empty = st.mcnemar_exact([], [])
    assert res_empty["n"] == 0
    assert res_empty["p_value"] == 1.0

    with pytest.raises(ValueError):
        st.bootstrap_confidence_interval([1.0, 2.0], n_boot=0)


def test_runtime_revision_none_and_env_override(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_ENDPOINT", "https://example.invalid")
    rt.configure_hf_environment(offline=True, endpoint="https://override.example")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_ENDPOINT"] == "https://override.example"

    resolved = rt.resolve_model_source(
        {"source_preference": ["hf_hub"], "repo": "org/model", "revision": None},
    )
    assert resolved == "org/model"


@pytest.mark.parametrize(
    "eval_mod",
    [rs_eval, ad_eval, arith_eval, ev_eval, prc_eval, sent_eval, ioi_eval],
)
def test_evaluators_reject_unequal_lengths_and_honor_empty_valid_symbols(eval_mod):
    with pytest.raises(ValueError):
        eval_mod.evaluate_batch(["a"], ["a", "b"])
    empty_res = eval_mod.evaluate_batch(["A"], ["A"], valid_symbols=set())
    assert empty_res["exact_match"] == 0.0


def test_language_and_phrase_switch_evaluator_edge_cases():
    with pytest.raises(ValueError):
        ls_eval.evaluate_batch(["a"], ["en", "fr"])
    with pytest.raises(ValueError):
        ps_eval.evaluate_batch(["a"], ["a", "b"])
    # Empty list explicitly disables fallback matching to ALL_PHRASES.
    assert ps_eval.parse_phrase("See the prompt: ALL_DONE", valid_symbols=[]) != "ALL_DONE"


def test_language_switch_controls_and_validation():
    train, test, _ = ls_gen.generate_disjoint_random_train_test(train_total_samples=8, test_samples=4, split_seed=42)
    assert len(train) == 8 and len(test) == 4
    s0 = test[0]
    assert s0["controls"]["same_rule_answer"] == s0["pre_lang"]
    assert "Active rule: Rule 1" in s0["controls"]["same_rule_prompt"]
    with pytest.raises(ValueError):
        ls_gen.generate_sample(rng=__import__("random").Random(0), target_lang="fr", cf_lang=None)


def test_structswitch_and_ruleswitch_validation_guards():
    with pytest.raises(ValueError):
        ss_gen.generate_structswitch_split(train_samples=-1, test_samples=5, support_per_schema=20, seed=42)
    with pytest.raises(ValueError):
        ss_gen.generate_structswitch_split(train_samples=45, test_samples=20, support_per_schema=20, seed=42)
    with pytest.raises(ValueError):
        rs_gen.generate_dataset(n_samples=2, seed=42, task_version="v2.1", ood_variant="paraphrase")
    with pytest.raises(ValueError):
        rs_gen.generate_dataset(n_samples=2, seed=42, task_version="v2.5", ood_variant="paraphrase")


def test_verify_paper_evidence_under_optimize_flag():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-O", "scripts/verify_paper_evidence.py"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ALL PAPER EVIDENCE CHECKS PASSED." in proc.stdout

    # Also verify tampering still fails under -O (require() is never stripped).
    probe_code = (
        "import json; from scripts import verify_paper_evidence as v; "
        "real = v._default_load_json; "
        "v.verify_all(v.ROOT, quiet=True, json_loader=lambda r: (lambda d: {**d, 'qwen_suite': {**d['qwen_suite'], 'per_seed': {**d['qwen_suite']['per_seed'], '42': {**d['qwen_suite']['per_seed']['42'], 'autoencoders': {'sparse_1024': {'diagnostics': {'reconstruction_cosine': 0.1, 'projection_r2': {'r2_mean': 0.1}}}}}}}}) (real(r)) if 'qwen_mechanism' in r else real(r))"
    )
    bad = subprocess.run(
        [sys.executable, "-O", "-c", probe_code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0


def test_reproduce_figures_runs_into_tmp_dir(tmp_path):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [sys.executable, "scripts/reproduce_figures.py", "--out-dir", str(tmp_path)],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    for pdf in (
        "fig1_task_schematic.pdf",
        "fig2_triple_dissociation.pdf",
        "fig3_writer_decomposition.pdf",
        "fig4_taxonomy.pdf",
    ):
        assert (tmp_path / pdf).is_file()
        assert (tmp_path / pdf).stat().st_size > 1000


@pytest.mark.parametrize(
    "script_name",
    [
        "export_timing_protocols.py",
        "summarize_layer_scans.py",
        "run_alpha_sweep.py",
        "run_circuit_path_4b.py",
        "run_control_state_extension.py",
        "run_probe_selectivity.py",
        "run_on_manifold_check.py",
    ],
)
def test_scripts_help_without_pythonpath(script_name):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, f"scripts/{script_name}", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"
