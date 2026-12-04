from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
save_file = safetensors_torch.save_file

import scripts.run_subspace_semantics as geometry
from scripts.run_unembedding_row_baseline import METHODS, make_output_row_edits, read_output_rows


def snapshot(tmp_path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(tmp_path / "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "weights.safetensors" for key in tensors},
    }))
    return tmp_path


def test_explicit_output_head_is_used_instead_of_input_embeddings(tmp_path):
    matrix = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    folder = snapshot(tmp_path, {
        "language_model.lm_head.weight": matrix,
        "language_model.model.embed_tokens.weight": matrix + 100,
    })
    rows, metadata = read_output_rows(folder, [7, 2, 9], tied_embeddings=False)
    np.testing.assert_array_equal(rows, matrix[[7, 2, 9]].numpy())
    assert metadata["source"] == "lm_head"
    assert metadata["matrix_shape"] == [10, 4]


def test_tied_bfloat16_rows_are_read_in_requested_token_order(tmp_path):
    matrix = torch.arange(48, dtype=torch.bfloat16).reshape(12, 4)
    folder = snapshot(tmp_path, {"language_model.model.embed_tokens.weight": matrix})
    rows, metadata = read_output_rows(folder, [9, 0, 4], tied_embeddings=True)
    np.testing.assert_array_equal(rows, matrix[[9, 0, 4]].float().numpy())
    assert rows.dtype == np.float32
    assert metadata["source"] == "tied_embeddings"
    with pytest.raises(ValueError, match="does not declare tied"):
        read_output_rows(folder, [9, 0, 4], tied_embeddings=False)


def test_invalid_or_duplicate_answer_ids_fail(tmp_path):
    folder = snapshot(tmp_path, {"lm_head.weight": torch.zeros(10, 4)})
    with pytest.raises(ValueError, match="outside"):
        read_output_rows(folder, [0, 1, 10], tied_embeddings=False)
    with pytest.raises(ValueError, match="distinct"):
        read_output_rows(folder, [0, 1, 1], tied_embeddings=False)


def test_centered_output_span_recovers_answer_row_differences():
    rows = np.array([[1.0, 0.0, 0.0, 2.0], [0.0, 2.0, 0.0, 2.0], [0.0, 0.0, 3.0, 2.0]])
    basis, _ = geometry.svd_basis(rows - rows.mean(axis=0), 2)
    reordered, _ = geometry.svd_basis(rows[::-1] - rows.mean(axis=0), 2)
    projector = basis @ basis.T
    np.testing.assert_allclose(projector, reordered @ reordered.T, atol=1e-6)
    differences = rows[:2] - rows[2]
    np.testing.assert_allclose(differences @ projector, differences, atol=1e-6)


def test_output_row_norm_control_keeps_its_direction_and_pca_budget():
    basis = np.eye(4, dtype=np.float32)
    deltas = np.array([[3, 4, 2, 0], [1, -2, 4, 0]], dtype=np.float32)
    edits, scales = make_output_row_edits(deltas, {
        "paired_svd": basis[:, :2], "output_rows": basis[:, 1:3],
    })
    np.testing.assert_allclose(np.linalg.norm(edits["output_rows_normmatched"], axis=1),
                               np.linalg.norm(edits["paired_svd"], axis=1), rtol=1e-6)
    np.testing.assert_allclose(edits["output_rows_normmatched"],
                               edits["output_rows"] * scales["output_rows_normmatched"][:, None], rtol=1e-6)
    assert np.all(edits["output_rows_normmatched"][:, [0, 3]] == 0)


@pytest.mark.parametrize("custom", [False, True])
def test_geometry_runner_defaults_and_explicit_output_row_methods(tmp_path, monkeypatch, custom):
    block = torch.nn.Identity()
    model = SimpleNamespace(model=SimpleNamespace(layers=[block]), device=torch.device("cpu"))
    monkeypatch.setattr(geometry, "check_resources", lambda *_: None)

    def decode(model, _tokenizer, ids, _symbol_ids, _max_tokens):
        hidden = model.model.layers[0](torch.zeros(len(ids), ids.shape[1], 4))
        assert torch.count_nonzero(hidden[:, :1]) == 0
        assert torch.count_nonzero(hidden[:, 1:]) > 0
        return [{"parsed": "Y", "text": "Y", "token_ids": [1], "token_strings": ["Y"],
                 "first_symbol_log_probs": [-2.0, -0.1, -3.0]} for _ in range(len(ids))]

    monkeypatch.setattr(geometry, "decode_batch", decode)
    inventory = [
        {"gold_answer": "X", "group_key": ["r1", "A", "B"]},
        {"gold_answer": "Y", "group_key": ["r1", "A", "B"]},
    ]
    splits = {"42": {"test_pairs": [{"base_index": 0, "cf_index": 1}]}}
    tokens = [{"input_ids": [1, 2, 3], "marker": 1}, {"input_ids": [4, 2, 3], "marker": 1}]
    baselines = {"0": {"parsed": "X", "first_symbol_log_probs": [-0.1, -2.0, -3.0]},
                 "1": {"parsed": "Y", "first_symbol_log_probs": [-2.0, -0.1, -3.0]}}
    eye = np.eye(4, dtype=np.float32)
    fitted = {"42": {"paired_svd": eye[:, :2], "answer_centroids": eye[:, 1:3],
                     "random": eye[:, 2:4], "output_rows": eye[:, 1:3]}}
    kwargs = {"methods": METHODS, "edit_builder": make_output_row_edits} if custom else {}
    geometry.run_interventions(
        model, None, {"max_new_tokens": 1}, {"batch_size": 2}, inventory, splits, tokens,
        [0, 1, 2], np.array([[0, 0, 0, 0], [1, 2, 3, 4]], dtype=np.float32),
        baselines, fitted, tmp_path, "test-identity", {"bootstrap_samples": 10, "bootstrap_seed": 3}, 0,
        **kwargs,
    )
    expected = METHODS if custom else geometry.METHODS
    assert {path.stem for path in (tmp_path / "seed_42").glob("*.json")} == set(expected)
    for method in expected:
        payload = json.loads((tmp_path / "seed_42" / f"{method}.json").read_text())
        assert payload["method"] == method
        assert payload["complete"] is True
        assert payload["summary"]["flip_count"] == 1
