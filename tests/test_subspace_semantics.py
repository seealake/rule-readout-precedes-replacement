import numpy as np
import pytest
import torch

from scripts.run_subspace_semantics import delta_hook, fit_bases, make_edits, match_norms, overlap, svd_basis


def test_uncentered_svd_preserves_the_paired_plane():
    source = np.array([[1., 0., 0., 0.], [0., 2., 0., 0.], [1., 2., 0., 0.]])
    basis, _ = svd_basis(source, 2)
    np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-6)
    np.testing.assert_allclose((source @ basis) @ basis.T, source, atol=1e-6)


def test_answer_centroids_are_rank_two_and_ignore_test_features():
    features = np.array([[2., 0., 1., 0.], [0., 2., 1., 0.], [-2., -2., 1., 0.],
                         [2., 0., -1., 0.], [0., 2., -1., 0.], [-2., -2., -1., 0.],
                         [1000., 2000., 3000., 4000.]], dtype=np.float32)
    inventory = [{"gold_answer": answer} for answer in ("X", "Y", "Z", "X", "Y", "Z", "X")]
    split = {"train_indices": list(range(6)), "train_pairs": [
        {"base_index": b, "cf_index": c} for b in range(6) for c in range(6) if b != c
    ]}
    first = fit_bases(features, inventory, split, 2, 0)
    changed = features.copy()
    changed[-1] *= -100
    second = fit_bases(changed, inventory, split, 2, 0)
    for name in ("paired_svd", "answer_centroids", "random"):
        np.testing.assert_allclose(first[name].T @ first[name], np.eye(2), atol=1e-6)
        np.testing.assert_allclose(first[name], second[name], atol=1e-6)
    expected = np.diag([1., 1., 0., 0.])
    np.testing.assert_allclose(first["answer_centroids"] @ first["answer_centroids"].T, expected, atol=1e-6)


def test_norm_matching_preserves_control_direction_and_reference_magnitude():
    control = np.array([[3., 4., 0.], [0., -2., 0.], [0., 0., 0.]])
    reference = np.array([[0., 0., 2.], [3., 4., 0.], [0., 0., 0.]])
    matched, scales = match_norms(control, reference)
    np.testing.assert_allclose(np.linalg.norm(matched, axis=1), [2., 5., 0.], atol=1e-6)
    np.testing.assert_allclose(matched[:2] / np.linalg.norm(matched[:2], axis=1)[:, None],
                               control[:2] / np.linalg.norm(control[:2], axis=1)[:, None], atol=1e-6)
    np.testing.assert_allclose(scales, [.4, 2.5, 0.])
    with pytest.raises(ValueError, match="zero control"):
        match_norms(np.zeros((1, 3)), np.ones((1, 3)))


def test_edits_use_the_same_paired_delta_and_fixed_budgets():
    bases = {"paired_svd": np.eye(4)[:, :2], "answer_centroids": np.eye(4)[:, 2:],
             "random": np.eye(4)[:, [0, 2]]}
    deltas = np.array([[3., 4., 6., 8.], [-1., 2., 4., 2.]], dtype=np.float32)
    edits, scales = make_edits(deltas, bases)
    np.testing.assert_allclose(edits["unprojected_marker_delta"], deltas)
    np.testing.assert_allclose(edits["paired_svd"], [[3, 4, 0, 0], [-1, 2, 0, 0]])
    for name in ("answer_centroids_normmatched", "random_normmatched"):
        np.testing.assert_allclose(np.linalg.norm(edits[name], axis=1),
                                   np.linalg.norm(edits["paired_svd"], axis=1), atol=1e-6)
    assert overlap(bases["paired_svd"], bases["answer_centroids"])["mean_squared_overlap"] == 0


def test_delta_edit_broadcasts_marker_vector_only_during_prefill():
    tokens = [{"marker": 2}, {"marker": 1}]
    deltas = np.array([[1., 2.], [-3., 4.]], dtype=np.float32)
    source = torch.zeros((2, 4, 2))
    calls = []
    hook = delta_hook(tokens, [0, 1], deltas, 4, calls)
    result = hook(None, None, source)
    expected = source.clone()
    expected[0, 2:] = torch.tensor([1., 2.])
    expected[1, 1:] = torch.tensor([-3., 4.])
    torch.testing.assert_close(result, expected)
    assert torch.count_nonzero(source) == 0
    next_state = torch.zeros((2, 5, 2))
    assert hook(None, None, next_state) is next_state
    assert calls == [4, 5]
