# Rule Readout Precedes Sufficient State Replacement in Language Models

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://drive.google.com/file/d/1M1QJjFnAR-3tb0o52h_4GwH3vMZqsbqD/view)
![AAAI 2027](https://img.shields.io/badge/AAAI-2027-0066cc)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

Official code, task suites, causal intervention harnesses, and curated verification evidence for **Rule Readout Precedes Sufficient State Replacement in Language Models** (AAAI-27).

## Repository Structure

```text
rule-readout-precedes-replacement/
├── configs/
│   ├── model/                     # Checkpoints & layer grids (Gemma 3 4B/12B, Qwen 2.5 3B, Mistral 7B, Phi-3)
│   └── experiment/                # Pinned matched-scan & early-pathway mediation specs
├── results/                       # Read-only curated summary JSON/CSV evidence backing paper tables & figures
├── scripts/
│   ├── verify_paper_evidence.py   # Offline numerical check of headline paper claims against results/
│   ├── reproduce_figures.py       # Regenerates Figs. 1–4 PDFs from results/ into outputs/figures/
│   ├── make_fig1..4_*.py          # Per-figure builders
│   ├── export_timing_protocols.py # Cross-protocol timing alignment CSV exporter
│   ├── run_*.py                   # GPU experiment runners (write fresh runs to runs/ and cache/)
│   └── analyze_*.py               # Offline probe fitting and early-pathway readout analysis
├── src/
│   ├── datasets/                  # 12 task generators & deterministic evaluators (RuleSwitch + extensions)
│   ├── interventions/             # Residual patching, low-rank SVD, autoencoder & per-head PyTorch hooks
│   ├── models/                    # Hugging Face loader, architecture helpers, YAML config loader
│   ├── reporting/                 # Cluster bootstrap, Wilson CI, McNemar, paired TOST, TwoNN intrinsic dim
│   └── runtime.py                 # Snapshot resolution and offline HF cache helpers
└── tests/                         # Unit tests (generators, evaluators, hooks, statistics, evidence & -O checks)
```

## Paper Evidence & Verification Map

| Paper Item | Saved Evidence (`results/`) | Verification / Reproduction Script |
| --- | --- | --- |
| Fig. 1 (Task schematic) | — | [`make_fig1_task_schematic.py`](scripts/make_fig1_task_schematic.py) |
| Fig. 2, Table 1 (BF16 scans & probes) | `rebuttal_v1/report/report.json`, `probe_sweep_formal*/summary.json` | [`run_matched_layer_scan.py`](scripts/run_matched_layer_scan.py), [`analyze_matched_probes.py`](scripts/analyze_matched_probes.py), [`make_fig2_timing_dissociation.py`](scripts/make_fig2_timing_dissociation.py) |
| Fig. 3 (Writer circuit & L17 bridge) | `circuit_path_4b/*/summary.json`, `per_head_interchange/*/`, `per_head_ablation/*/` | [`run_circuit_path_4b.py`](scripts/run_circuit_path_4b.py), [`run_early_pathway_mediation.py`](scripts/run_early_pathway_mediation.py), [`make_fig3_writer_circuit.py`](scripts/make_fig3_writer_circuit.py) |
| Fig. 4a, Table 1 (Cross-model geometry) | `qwen_mechanism/*/summary.json`, `phase2_diagnostics/*/summary.json`, `mistral_minimal_replication/*/summary.json`, `olmo2_replication/*/` | [`run_mechanism_deep_dive.py`](scripts/run_mechanism_deep_dive.py), [`run_gemma12b_boundary_diagnostics.py`](scripts/run_gemma12b_boundary_diagnostics.py), [`run_mistral_minimal_replication.py`](scripts/run_mistral_minimal_replication.py), [`run_gated_model_replication.py`](scripts/run_gated_model_replication.py), [`make_fig4_geometry_taxonomy.py`](scripts/make_fig4_geometry_taxonomy.py) |
| Fig. 4b–c, Table 2 (Surfaces, OOD, scaling) | `interface_invariance/*/compact_summary.csv`, `phase_e4/phase_e4_results.json`, `complexity_rank_relation_formal/*/summary.json`, `complexity_rank_relation_oos/*/summary.json` | [`run_interface_invariance.py`](scripts/run_interface_invariance.py), [`run_ood_subspace_alignment.py`](scripts/run_ood_subspace_alignment.py), [`run_complexity_rank_relation.py`](scripts/run_complexity_rank_relation.py) |
| Sec. 4 (Boundary geometry & writer pathway) | `direction3_linear_ceiling/*/summary.json`, `multi_site_ceiling_test/*/summary.json`, `fv_failure_analysis/*/summary.json`, `on_manifold_check/*/summary.json` | [`run_linear_subspace_ceiling.py`](scripts/run_linear_subspace_ceiling.py), [`run_multi_site_ceiling_test.py`](scripts/run_multi_site_ceiling_test.py), [`run_mean_vector_failure_analysis.py`](scripts/run_mean_vector_failure_analysis.py), [`run_on_manifold_check.py`](scripts/run_on_manifold_check.py) |
| Sec. 3, Sec. 7 (Dose sweep, `4x4`, selectivity, steering) | `alpha_sweep/*/summary.json`, `test_set_expansion/*/summary.json`, `probe_selectivity/*/summary.json`, `probe_steering_bridge/*/summary.json`, `steering_fragility_bridge_formal/*/` | [`run_alpha_sweep.py`](scripts/run_alpha_sweep.py), [`run_test_set_expansion.py`](scripts/run_test_set_expansion.py), [`run_probe_selectivity.py`](scripts/run_probe_selectivity.py), [`run_probe_steering_bridge.py`](scripts/run_probe_steering_bridge.py), [`run_steering_fragility_bridge.py`](scripts/run_steering_fragility_bridge.py) |
| Table 3 (12-task taxonomy & transfer) | `control_state/*/summary.json`, `task_generality_suite/*/*/summary.json`, `structured_format_lifecycle/*/`, `phrase_switch_dissociation/*/`, `language_switch_dissociation/*/`, `cross_task_transfer_matrix/*/` | [`run_control_state_extension.py`](scripts/run_control_state_extension.py), [`run_task_generality_suite.py`](scripts/run_task_generality_suite.py), [`run_structured_format_lifecycle.py`](scripts/run_structured_format_lifecycle.py), [`run_phrase_switch_dissociation.py`](scripts/run_phrase_switch_dissociation.py), [`run_language_switch_dissociation.py`](scripts/run_language_switch_dissociation.py), [`run_cross_task_transfer_matrix.py`](scripts/run_cross_task_transfer_matrix.py) |

See [`results/README.md`](results/README.md) for the exact per-file index of preserved artifacts.

## Installation

```bash
git clone https://github.com/seealake/rule-readout-precedes-replacement.git
cd rule-readout-precedes-replacement
pip install -e .
```

Install optional development or 8-bit quantization extras as needed:

```bash
pip install -e ".[dev]"        # pytest, ruff, pre-commit
pip install -e ".[quant]"      # bitsandbytes for 8-bit Gemma 3 12B runs
pip install -e ".[dev,quant]"  # both
```

## Quick Verification (CPU)

All tests, headline numerical checks, and figure PDFs run offline against `results/` without GPUs or model downloads:

```bash
# Unit, evaluator, hook, runtime, and invariant tests
pytest -q

# Verify paper claims directly against curated results/ summaries (safe under -O as well)
python scripts/verify_paper_evidence.py

# Regenerate Figs. 1–4 PDFs into outputs/figures/
python scripts/reproduce_figures.py

# Export cross-protocol timing alignment CSV into runs/timing_protocols/
python scripts/export_timing_protocols.py
```

## Reproducing GPU Runs

Hardware and environment requirements:
- **CUDA GPU**: `>= 12 GB` VRAM for Gemma 3 4B-IT / Qwen2.5-3B / Phi-3 mini (BF16); `~15–16 GB` for Mistral 7B (BF16) or 8-bit Gemma 3 12B-IT (`pip install -e ".[quant]"`); `>= 28 GB` for unquantized Gemma 3 12B-IT (BF16).
- **Hugging Face access**: set `HF_TOKEN` (or run `hf auth login`) for gated checkpoints (`google/gemma-3-4b-it`, `google/gemma-3-12b-it`, `mistralai/Mistral-7B-Instruct-v0.3`). Revisions in [`configs/experiment/matched_layer_scan.yaml`](configs/experiment/matched_layer_scan.yaml) are strictly pinned. Optional cache override via `HF_HOME` or `SAE_HF_HOME`.

Core scan, probe, geometry, and early-pathway reproduction pipeline (outputs default to `runs/` and `cache/`):

```bash
# 1. Primary BF16 matched scans (run for gemma3_4b_it, gemma3_12b_it, qwen25_3b_instruct)
python scripts/run_matched_layer_scan.py --model gemma3_4b_it
python scripts/analyze_matched_probes.py \
  --cache-dir cache/matched_layer_scan/gemma3_4b_it \
  --output-dir runs/matched_layer_scan/gemma3_4b_it/probe_analysis \
  --layers 0,5,9,14,17,20,22,23,26,29,33 \
  --positions marker,final_prompt \
  --conditional-layers 23
python scripts/analyze_unscaled_probe_baselines.py \
  --cache-dir cache/matched_layer_scan/gemma3_4b_it \
  --output-dir runs/matched_layer_scan/unscaled_probe_baselines

# 2. Subspace semantics, early pathway mediation & report aggregation
python scripts/run_subspace_semantics.py --model gemma3_4b_it --layer 23 --rank 2
python scripts/run_unembedding_row_baseline.py --model gemma3_4b_it --layer 23 --rank 2
python scripts/run_early_pathway_mediation.py
python scripts/analyze_early_pathway_readout.py \
  --bridge-dir runs/matched_layer_scan/gemma3_4b_it/early_pathway \
  --probe-dir runs/matched_layer_scan/gemma3_4b_it/probe_analysis \
  --output-dir runs/matched_layer_scan/gemma3_4b_it/early_pathway/readout
python scripts/summarize_layer_scans.py \
  --results-root runs/matched_layer_scan \
  --cache-root cache/matched_layer_scan \
  --output-dir runs/matched_layer_scan/report \
  --include-score-followups

# 3. Late geometry ceiling, coupling, and L23 writer circuit
python scripts/run_linear_subspace_ceiling.py --output-dir runs/linear_subspace_ceiling/latest
python scripts/run_multi_site_ceiling_test.py --direction3-bundle runs/linear_subspace_ceiling/latest
python scripts/run_mean_vector_failure_analysis.py --direction3-bundle runs/linear_subspace_ceiling/latest
python scripts/run_circuit_path_4b.py --direction3-subdir runs/linear_subspace_ceiling/latest/c3_1_rank_sweep
```

All auxiliary GPU runners in `scripts/` accept `--help` and `--smoke` for reduced debugging runs:

| Suite | Entrypoints |
| --- | --- |
| Cross-model & scaling | `run_mechanism_deep_dive.py`, `run_gemma12b_boundary_diagnostics.py`, `run_mistral_minimal_replication.py`, `run_gated_model_replication.py`, `run_complexity_rank_relation.py` |
| Surfaces & OOD | `run_interface_invariance.py`, `run_ood_subspace_alignment.py`, `run_alpha_sweep.py`, `run_test_set_expansion.py` |
| Head & path checks | `run_per_head_ablation.py`, `run_per_head_interchange.py`, `run_attention_pattern_analysis.py`, `run_writein_path_tracing.py`, `run_on_manifold_check.py`, `run_late_geometry_followups.py` |
| 12-task taxonomy | `run_task_generality_suite.py`, `run_control_state_extension.py`, `run_structured_format_lifecycle.py`, `run_phrase_switch_dissociation.py`, `run_language_switch_dissociation.py`, `run_high_power_task_sweeps.py`, `run_cross_task_transfer_matrix.py`, `run_arith_decode_diagnostic.py`, `run_n500_expansion` (`run_high_power_task_sweeps.py`) |
| Selectivity & steering | `run_probe_selectivity.py`, `run_probe_steering_bridge.py`, `run_probe_sweep_formal.py`, `run_steering_fragility_bridge.py` |

## Citation

```bibtex
@inproceedings{wu2027rulereadout,
  title={Rule Readout Precedes Sufficient State Replacement in Language Models},
  author={Wu, Yulong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

MIT License (see [`LICENSE`](LICENSE)).
