"""Tests ensuring scripts/verify_paper_evidence.py detects tampered evidence."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from scripts.verify_paper_evidence import ROOT, verify_all


def _real_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _real_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_verify_all_passes_on_real_archive():
    verify_all(ROOT, quiet=True)


def test_verify_all_fails_if_surface4_boundaries_and_wrs_are_zeroed():
    def fake_csv(rel: str) -> list[dict[str, str]]:
        rows = copy.deepcopy(_real_csv(rel))
        if rel == "results/interface_invariance/20260418_103329/compact_summary.csv":
            for row in rows:
                row["boundary_mode"] = "0.0"
                row["WR_flip_mean"] = "0.0"
        return rows

    with pytest.raises(AssertionError):
        verify_all(ROOT, json_loader=_real_json, csv_loader=fake_csv, quiet=True)


def test_verify_all_fails_if_surface12_boundaries_and_wrs_are_zeroed():
    def fake_csv(rel: str) -> list[dict[str, str]]:
        rows = copy.deepcopy(_real_csv(rel))
        if rel == "results/interface_invariance/20260418_114658/compact_summary.csv":
            for row in rows:
                row["boundary_mode"] = "0.0"
                row["WR_flip_mean"] = "0.0"
        return rows

    with pytest.raises(AssertionError):
        verify_all(ROOT, json_loader=_real_json, csv_loader=fake_csv, quiet=True)


def test_verify_all_fails_if_qwen_per_seed_rank4_flip_is_tampered():
    def fake_json(rel: str) -> dict:
        data = copy.deepcopy(_real_json(rel))
        if "qwen_interface_mini_sweep/qwen25_3b_instruct/output/seed_" in rel:
            data["rank_flip"] = 1.0
        return data

    with pytest.raises(AssertionError):
        verify_all(ROOT, json_loader=fake_json, csv_loader=_real_csv, quiet=True)


def test_verify_all_fails_if_persona_rank4_is_zeroed():
    def fake_json(rel: str) -> dict:
        data = copy.deepcopy(_real_json(rel))
        if rel == "results/control_state/persona_rule_conflict/20260419_002516/summary.json":
            data["full_sweep"]["mechanism_classification"]["rank_sweep"]["rank_4"]["pooled_flip_rate"] = 0.0
        return data

    with pytest.raises(AssertionError):
        verify_all(ROOT, json_loader=fake_json, csv_loader=_real_csv, quiet=True)


def test_verify_all_fails_if_9x9_boundary_changes():
    def fake_json(rel: str) -> dict:
        data = copy.deepcopy(_real_json(rel))
        if rel == "results/complexity_rank_relation_oos/20260414_003209/summary.json":
            data["aggregates"]["v2.2_9x9"]["seed_summaries"][0]["phase_a"]["boundary_layer"] = 20
        return data

    with pytest.raises(AssertionError):
        verify_all(ROOT, json_loader=fake_json, csv_loader=_real_csv, quiet=True)
