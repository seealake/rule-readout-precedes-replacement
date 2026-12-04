import numpy as np
import pytest
import torch

from scripts.run_early_pathway_mediation import (
    delta_metrics,
    group_bootstrap,
    head_patch_pre_hook,
    summarize_condition,
    summarize_contrasts,
)


def test_head_replacement_preserves_other_heads_and_recomputes_downstream_norm():
    torch.manual_seed(8)
    projector = torch.nn.Linear(8, 5, bias=True)
    norm = torch.nn.LayerNorm(5)
    receiver = torch.randn(2, 4, 8)
    donor = torch.randn(2, 3, 2, 2).numpy()
    tokens = [{"marker": 1}, {"marker": 2}]
    pairs = [(0, 1), (1, 0)]
    calls = []
    hook = head_patch_pre_hook(tokens, pairs, donor, [0, 1], head_slot=0,
        head_index=3, head_dim=2, seq_len=4, calls=calls)
    expected_input = receiver.clone()
    expected_input[0, 1:, 6:8] = torch.from_numpy(donor[0, :3, 0])
    expected_input[1, 2:, 6:8] = torch.from_numpy(donor[1, :2, 0])
    expected = norm(projector(expected_input))
    handle = projector.register_forward_pre_hook(hook)
    try:
        actual = norm(projector(receiver))
        # The prefill intervention must not be repeated on a longer decoded prefix.
        decode_prefix = torch.randn(2, 5, 8)
        decoded = projector(decode_prefix)
    finally:
        handle.remove()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(decoded, projector(decode_prefix))
    assert calls == [4, 5]
    changed = hook(None, (receiver,))[0]
    torch.testing.assert_close(changed[..., :6], receiver[..., :6])
    torch.testing.assert_close(receiver[0, :1], changed[0, :1])
    assert not torch.equal(actual, norm(projector(receiver)))


def test_marker_control_changes_exactly_one_token():
    receiver = torch.zeros(1, 4, 8)
    source = np.ones((1, 3, 2, 2), dtype=np.float32)
    hook = head_patch_pre_hook([{"marker": 1}], [(0, 0)], source, [0],
        head_slot=1, head_index=0, head_dim=2, seq_len=4, scope="marker")
    changed = hook(None, (receiver,))[0]
    expected = receiver.clone()
    expected[:, 1, :2] = 1
    torch.testing.assert_close(changed, expected)


def test_transfer_uses_induced_source_rows_and_identity_is_exact():
    original = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)
    natural = np.zeros((4, 2, 2, 2), dtype=np.float32)
    natural[2, :, 0] = original[0, 1:, 6:8].numpy()
    identity = head_patch_pre_hook([{}, {}, {"marker": 1}], [(2, 3)], natural, [2],
        head_slot=0, head_index=3, head_dim=2, seq_len=3)
    torch.testing.assert_close(identity(None, (original,))[0], original, rtol=0, atol=0)
    induced = np.full((1, 2, 2, 2), 99, dtype=np.float32)
    transfer = head_patch_pre_hook([{}, {}, {"marker": 1}], [(2, 3)], induced, [0],
        head_slot=0, head_index=3, head_dim=2, seq_len=3)
    changed = transfer(None, (original,))[0]
    assert torch.all(changed[0, 1:, 6:8] == 99)
    torch.testing.assert_close(changed[..., :6], original[..., :6])


def test_delta_metrics_keep_zero_reference_undefined():
    zero = np.zeros(4)
    result = delta_metrics(np.ones(4), zero, zero)
    assert result["cf_projection"] is None
    assert result["cosine_to_cf_delta"] is None
    result = delta_metrics(np.array([0.5, 0]), np.zeros(2), np.array([1, 0]))
    assert result["cf_projection"] == 0.5
    assert result["cosine_to_cf_delta"] == 1


def test_group_bootstrap_resamples_whole_groups_with_observation_weights():
    groups = [["a", "A", "B"], ["a", "A", "B"], ["b", "A", "B"]]
    result = group_bootstrap([0, 0, 1], groups, n_boot=2000, seed=9)
    assert result["mean"] == pytest.approx(1 / 3)
    assert result["n_groups"] == 2
    assert result["low"] == 0 and result["high"] == 1
    # Duplicating observations across split seeds must not create more groups.
    duplicated = group_bootstrap([0, 0, 1] * 3, groups * 3, n_boot=2000, seed=9)
    assert duplicated["n_groups"] == 2
    assert duplicated["low"] == result["low"]
    assert duplicated["high"] == result["high"]
    assert group_bootstrap([], [], n_boot=20, seed=1) is None


def _record(margin, *, same_answer=False, flip=False):
    return {"group_key": ["r1", "A", "B"], "gold_base": "X", "gold_cf": "X" if same_answer else "Y",
        "parsed_base": "X", "parsed_cf": "X" if same_answer else "Y", "parsed": "Y" if flip else "X",
        "flip_to_cf": flip, "margin": margin, "base_margin": 0 if same_answer else -2,
        "margin_change": margin if same_answer else margin + 2}


def test_contrasts_are_paired_before_cluster_bootstrap():
    config = {"bootstrap_samples": 50, "bootstrap_seed": 4}
    pairs = [{"base_index": 0, "cf_index": 1}, {"base_index": 2, "cf_index": 3}]
    splits = {"42": {"test_pairs": pairs}, "123": {"test_pairs": pairs}}
    conditions = {}
    for condition, margin in [("early", 3), ("block_h3", -1), ("transfer_h3", 2),
                              ("block_h0", 2.5), ("transfer_h0", -1.5)]:
        conditions[condition] = {"0:1": _record(margin, flip=margin > 0),
                                  "2:3": _record(0, same_answer=True)}
    result = summarize_contrasts(conditions, splits, config)
    assert result["total_early_effect"]["pooled"]["all"]["margin"]["mean"] == 2.5
    assert result["total_early_effect"]["pooled"]["different_target"]["margin"]["mean"] == 5
    assert result["blocked_by_h3"]["pooled"]["different_target"]["margin"]["mean"] == 4
    assert result["transferred_by_h3"]["pooled"]["different_target"]["margin"]["mean"] == 4
    assert result["h3_vs_h0_blocking"]["pooled"]["different_target"]["margin"]["mean"] == 3.5
    summary = summarize_condition(conditions["early"], splits, config)
    assert summary["pooled"]["all"]["n"] == 4
    assert summary["pooled"]["all"]["flip_count"] == 2
    assert summary["pooled"]["different_target"]["n"] == 2
