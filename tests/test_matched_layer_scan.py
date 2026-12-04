import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.run_matched_layer_scan import collect, decode_batch, patch_hook, summarize


class TinyTokenizer:
    pieces = {0: "", 1: " ", 2: "X", 3: "Y", 4: "Z", 5: "more"}

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(self.pieces[token] for token in token_ids)

    def convert_ids_to_tokens(self, token_ids):
        return [self.pieces[token] for token in token_ids]


class ScheduledDecoder:
    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, *, use_cache, logits_to_keep):
        self.calls.append((input_ids.shape[1], use_cache, logits_to_keep))
        step = input_ids.shape[1] - 2
        schedules = {10: [2, 3], 20: [1, 4]}
        logits = torch.full((len(input_ids), 1, 6), -7.0)
        for row in range(len(input_ids)):
            logits[row, 0, schedules[int(input_ids[row, 0])][step]] = 7.0
        return SimpleNamespace(logits=logits)


def test_batch_decoder_stops_each_row_at_its_own_first_answer():
    tokenizer = TinyTokenizer()
    model = ScheduledDecoder()
    inputs = torch.tensor([[10, 11], [20, 21]])
    result = decode_batch(model, tokenizer, inputs, [2, 3, 4], 8)
    assert result[0]["token_ids"] == [2]
    assert result[1]["token_ids"] == [1, 4]
    assert result[0]["parsed"] == "X"
    assert result[1]["parsed"] == "Z"
    assert model.calls == [(2, False, 1), (3, False, 1)]
    # The second row's stored scores must describe its initial whitespace choice.
    np.testing.assert_allclose(result[1]["first_symbol_log_probs"], [-14.0] * 3, atol=1e-5)
    for row in range(2):
        alone = decode_batch(ScheduledDecoder(), tokenizer, inputs[row:row+1], [2, 3, 4], 8)[0]
        assert alone == result[row]


@pytest.mark.parametrize("position,target", [("answer_window", slice(2, 6)),
                                             ("marker", 2), ("final_prompt", 5)])
def test_patch_uses_donor_window_coordinates_and_preserves_other_tokens(position, target):
    tokens = [
        {"marker": 2, "final_prompt": 5, "window_ids": [11, 12, 13, 14]},
        {"marker": 4, "final_prompt": 7, "window_ids": [11, 12, 13, 14]},
    ]
    windows = np.arange(24, dtype=np.float32).reshape(2, 1, 4, 3)
    original = torch.full((1, 6, 3), -1.0)
    calls = []
    hook = patch_hook(tokens, [(0, 1)], windows, 0, position, 6, calls)
    result, auxiliary = hook(None, None, (original, "retained"))
    expected = original.clone()
    source = windows[1, 0]
    if position == "marker":
        source = source[0]
    elif position == "final_prompt":
        source = source[-1]
    expected[0, target] = torch.from_numpy(source)
    torch.testing.assert_close(result, expected)
    assert auxiliary == "retained"
    assert torch.all(original == -1)
    decode_state = torch.zeros((1, 7, 3))
    assert hook(None, None, decode_state) is decode_state
    assert calls == [6, 7]


def test_summary_distinguishes_actual_flips_hits_and_answer_collision_denominators():
    pairs = [
        ("X", "Y", "X", "Y", "Y", True),
        ("X", "X", "X", "X", "X", False),
        ("Z", "Y", "Z", "Z", "Z", False),
        ("X", "Y", "Z", "Y", "Y", True),
    ]
    rows = [{"gold_base": b, "gold_cf": c, "parsed_base": pb, "parsed_cf": pc,
             "parsed": p, "flip_to_cf": flip, "margin": 0.0, "margin_change": 0.0}
            for b, c, pb, pc, p, flip in pairs]
    result = summarize(rows)
    assert result["n"] == 4
    assert result["flip_count"] == 2
    assert result["flip_rate"] == 0.5
    assert result["different_target_n"] == 3
    assert result["different_target_flip_count"] == 2
    assert result["different_target_flip_rate"] == pytest.approx(2 / 3)
    assert result["base_accuracy"] == 0.75
    assert result["cf_accuracy"] == 0.75
    assert result["base_cf_hit_rate"] == 0.25
    assert result["patched_cf_hit_rate"] == 0.75
    lower, upper = result["flip_wilson95"]
    assert lower < 0.5 < upper


@pytest.mark.parametrize("missing", ["activations.npy", "window_activations.npy"])
@pytest.mark.parametrize("complete", [False, True])
def test_resume_refuses_progress_without_its_activation_array(tmp_path, missing, complete):
    (tmp_path / "baselines.json").write_text(json.dumps({"0": {"parsed": "X"}}))
    (tmp_path / "metadata.json").write_text(json.dumps({"identity": "test", "complete": complete}))
    present = "window_activations.npy" if missing == "activations.npy" else "activations.npy"
    np.save(tmp_path / present, np.ones((1, 1, 2, 3), dtype=np.float32))
    original_files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    with pytest.raises(FileNotFoundError, match=missing):
        collect(None, None, {}, {}, [], {}, [], [], tmp_path, "test")

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original_files


def test_apply_gpu_memory_limit_skips_when_limit_exceeds_total_vram():
    from src.runtime import apply_gpu_memory_limit

    assert apply_gpu_memory_limit(29, 12 * (2**30)) is None
    assert apply_gpu_memory_limit(29, 28 * (2**30)) is None
    assert apply_gpu_memory_limit(0, 48 * (2**30)) is None


def test_resolve_cached_model_snapshot_refuses_mismatched_revision(tmp_path):
    from src.runtime import resolve_cached_model_snapshot

    repo_dir = tmp_path / "hub" / "models--org--model"
    other = repo_dir / "snapshots" / "rev_other"
    other.mkdir(parents=True)
    (other / "config.json").write_text("{}")
    (other / "tokenizer.json").write_text("{}")
    (other / "model.safetensors").write_bytes(b"weights")
    (repo_dir / "refs").mkdir(parents=True)
    (repo_dir / "refs" / "main").write_text("rev_other")

    assert resolve_cached_model_snapshot("org/model", hf_home=str(tmp_path), revision="rev_other") == str(other)
    assert resolve_cached_model_snapshot("org/model", hf_home=str(tmp_path), revision="rev_missing") is None


def test_optional_git_commit_returns_none_outside_git_repo(tmp_path, monkeypatch):
    import subprocess
    from scripts.run_matched_layer_scan import _optional_git_commit

    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert _optional_git_commit(tmp_path) is None

    def fail_git(*_args, **_kwargs):
        raise subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])

    monkeypatch.setattr(subprocess, "check_output", fail_git)
    assert _optional_git_commit(tmp_path) is None

