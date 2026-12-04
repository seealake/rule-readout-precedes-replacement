from __future__ import annotations

import csv
import subprocess
import sys

from scripts.export_rebuttal_protocols import LEGACY, ROOT, first_crossing, new_rows, original_rows, read_json


def test_first_crossing_respects_strict_original_readout():
    curve = {9: 0.8, 0: 0.2, 5: 0.5}
    assert first_crossing(curve, 0.5) == 5
    assert first_crossing(curve, 0.5, strict=True) == 9
    assert first_crossing(curve, 0.9) is None


def test_saved_protocol_rows_preserve_conditions_and_onsets():
    old = original_rows()
    expected_old = {
        ("original_default", "gemma3_4b_it"): (14, 23),
        ("original_default", "gemma3_12b_it"): (17, 29),
        ("original_default", "qwen25_3b_instruct"): (28, 32),
        ("original_half_range_reanalysis", "gemma3_4b_it"): (17, 23),
        ("original_half_range_reanalysis", "gemma3_12b_it"): (20, 29),
        ("original_half_range_reanalysis", "qwen25_3b_instruct"): (30, 32),
    }
    assert len(old) == 6
    assert {(row["protocol"], row["model"]): (row["readout_onset"], row["replacement_onset"])
            for row in old} == expected_old
    for row in old:
        assert row["seed"] == "pooled/mixed original curves"
        assert row["probe_method"] == "raw_l1_fixed"
        if row["protocol"] == "original_default":
            assert row["readout_threshold"] == row["readout_baseline"] + 0.15
    coarse = read_json(LEGACY["gemma3_4b_it"]["coarse"])["metrics_by_window"]["answer_onset"]
    assert sorted(row["layer"] for row in coarse if row["layer"] < 16) == [0, 4, 8, 12]
    with (ROOT / LEGACY["gemma3_4b_it"]["fine"]).open(newline="", encoding="utf-8") as handle:
        assert sorted(int(row["layer"]) for row in csv.DictReader(handle)) == list(range(16, 34))

    new = new_rows()
    expected_new = {}
    for method in ("scaled_l1_tuned", "scaled_l2_tuned"):
        for seed in (42, 123, 777):
            for model, onset in (("gemma3_4b_it", (5, 23)), ("gemma3_12b_it", (5, 29)),
                                 ("qwen25_3b_instruct", (0, 31))):
                expected_new[model, method, seed, "marker", "answer_window"] = onset
            expected_new["gemma3_4b_it", method, seed, "final_prompt", "final_prompt"] = (
                5, 29 if seed == 777 else 23)
    assert len(new) == 24
    assert {(row["model"], row["probe_method"], row["seed"], row["probe_site"], row["edit_site"]):
            (row["readout_onset"], row["replacement_onset"]) for row in new} == expected_new
    for row in new:
        assert row["probe_precision"] == row["replacement_precision"] == "bfloat16"
        assert row["train_validation_test"] == "150/30/90"
        assert row["readout_baseline"] == 1 / 6
        assert row["replacement_baseline"] == 0
    for row in old + new:
        assert row["probe_layer_grid"] and row["replacement_layer_grid"]
        assert row["criterion"] and row["source"] and row["aggregation"] and row["split"]
        assert row["readout_onset"] in map(int, row["probe_layer_grid"].split("/"))
        assert row["replacement_onset"] in map(int, row["replacement_layer_grid"].split("/"))


def test_export_cli_is_deterministic(tmp_path):
    destination = tmp_path / "protocols.csv"
    command = [sys.executable, str(ROOT / "scripts/export_rebuttal_protocols.py"), "--output", str(destination)]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    first_bytes = destination.read_bytes()
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert destination.read_bytes() == first_bytes
    assert first.stdout == second.stdout
    with destination.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 30
