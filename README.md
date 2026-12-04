# Rule Readout Precedes Sufficient State Replacement in Language Models

Code, task generators, configurations, and archived outputs for *Rule Readout Precedes Sufficient State Replacement in Language Models* (AAAI-27). This study aligns linear probing with causal activation patching, low-rank subspace steering, and local dense/sparse autoencoder (SAE) interventions on in-context rule switching across five Transformer LLMs. The `results/` directory is a read-only archive of the paper runs; all experiment scripts write new outputs to `runs/` and `cache/`.

## Quick verification (CPU)

The four paper figures and selected headline claims can be checked directly against `results/` without GPUs or model downloads:

```bash
pip install -e ".[dev]"

# Unit tests (generators, evaluators, statistics, runtime & archive integrity)
pytest -q

# Verify selected headline metrics against archived JSON/CSV files
python scripts/verify_paper_evidence.py

# Regenerate the four paper figure PDFs into outputs/figures/
python scripts/reproduce_figures.py
```

## Evidence map

| Paper item | Saved outputs | Primary scripts |
|---|---|---|
| Fig. 1 (task schematic) | — | `scripts/make_fig1_task_schematic.py` |
| Fig. 2, Table 1 (BF16 scans & probes) | `results/rebuttal_v1/report/report.json` | `scripts/run_matched_layer_scan.py`, `scripts/analyze_matched_probes.py`, `scripts/analyze_unscaled_probe_baselines.py`, `scripts/make_fig2_timing_dissociation.py` |
| Fig. 3 (4B L23 circuit & L17 bridge) | `results/circuit_path_4b/`, `results/per_head_interchange/`, `results/rebuttal_v1/gemma3_4b_it/bridge/` | `scripts/run_circuit_path_4b.py`, `scripts/run_per_head_ablation.py`, `scripts/run_per_head_interchange.py`, `scripts/run_early_pathway_mediation.py`, `scripts/analyze_early_pathway_readout.py`, `scripts/make_fig3_writer_circuit.py` |
| Sec. 4 (4B geometry, coupling, manifold) | `results/rebuttal_v1/gemma3_4b_it/geometry_L23_rank2/`, `results/direction3_linear_ceiling/`, `results/multi_site_ceiling_test/`, `results/fv_failure_analysis/`, `results/on_manifold_check/` | `scripts/run_subspace_semantics.py`, `scripts/run_unembedding_row_baseline.py`, `scripts/run_linear_subspace_ceiling.py`, `scripts/run_multi_site_ceiling_test.py`, `scripts/run_mean_vector_failure_analysis.py`, `scripts/run_on_manifold_check.py` |
| Fig. 4a, Table 1 (cross-model) | `results/qwen_mechanism/`, `results/phase2_diagnostics/`, `results/mistral_minimal_replication/`, `results/olmo2_replication/` | `scripts/run_mechanism_deep_dive.py`, `scripts/run_gemma12b_boundary_diagnostics.py`, `scripts/run_mistral_minimal_replication.py`, `scripts/run_gated_model_replication.py`, `scripts/make_fig4_geometry_taxonomy.py` |
| Fig. 4b–c, Table 2 (surfaces, OOD, scaling) | `results/interface_invariance/`, `results/phase_e4/`, `results/complexity_rank_relation_formal/`, `results/complexity_rank_relation_oos/` | `scripts/run_interface_invariance.py`, `scripts/run_ood_subspace_alignment.py`, `scripts/run_complexity_rank_relation.py` |
| Table 3, Sec. 7 (12 tasks, transfer, selectivity) | `results/control_state/`, `results/task_generality_suite/`, `results/structured_format_lifecycle/`, `results/phrase_switch_dissociation/`, `results/language_switch_dissociation/`, `results/cross_task_transfer_matrix/`, `results/probe_selectivity/`, `results/probe_steering_bridge/` | `scripts/run_control_state_extension.py`, `scripts/run_task_generality_suite.py`, `scripts/run_structured_format_lifecycle.py`, `scripts/run_phrase_switch_dissociation.py`, `scripts/run_language_switch_dissociation.py`, `scripts/run_cross_task_transfer_matrix.py`, `scripts/run_probe_selectivity.py`, `scripts/run_probe_steering_bridge.py` |

See `results/README.md` for the full archive index.

## Running experiments (GPU)

Requirements:
- CUDA GPU: `>= 12 GB` VRAM for Gemma 3 4B-IT / Qwen2.5-3B / Phi-3 mini (BF16); `~15–16 GB` for Mistral 7B (BF16) or 8-bit Gemma 3 12B-IT (`pip install -e ".[dev,quant]"` for `bitsandbytes`); `>= 28 GB` for unquantized Gemma 3 12B-IT (BF16) primary scans.
- `HF_TOKEN` (or `hf auth login`) for gated models (`google/gemma-3-4b-it`, `google/gemma-3-12b-it`, `mistralai/Mistral-7B-Instruct-v0.3`).
- Optional cache override via `HF_HOME` or `SAE_HF_HOME`. Model revisions in `configs/experiment/matched_layer_scan.yaml` are strictly pinned and will not silently fall back to another cached revision.

Primary BF16 scans and per-model probe grids (`11`/`14`/`13` layers; final-token control in 4B only):

```bash
python scripts/run_matched_layer_scan.py --model gemma3_4b_it
python scripts/analyze_matched_probes.py \
  --cache-dir cache/matched_layer_scan/gemma3_4b_it \
  --output-dir runs/matched_layer_scan/gemma3_4b_it/probe_analysis \
  --layers 0,5,9,14,17,20,22,23,26,29,33 \
  --positions marker,final_prompt \
  --conditional-layers 23

python scripts/run_matched_layer_scan.py --model gemma3_12b_it
python scripts/analyze_matched_probes.py \
  --cache-dir cache/matched_layer_scan/gemma3_12b_it \
  --output-dir runs/matched_layer_scan/gemma3_12b_it/probe_analysis \
  --layers 0,5,9,14,17,20,24,27,28,29,32,36,40,47 \
  --positions marker

python scripts/run_matched_layer_scan.py --model qwen25_3b_instruct
python scripts/analyze_matched_probes.py \
  --cache-dir cache/matched_layer_scan/qwen25_3b_instruct \
  --output-dir runs/matched_layer_scan/qwen25_3b_instruct/probe_analysis \
  --layers 0,4,8,12,16,20,24,28,30,31,32,33,35 \
  --positions marker

python scripts/analyze_unscaled_probe_baselines.py \
  --cache-dir cache/matched_layer_scan/gemma3_4b_it \
  --output-dir runs/matched_layer_scan/unscaled_probe_baselines
```

Geometry, early-pathway mediation, summary, and subspace-ceiling follow-up chain:

```bash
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

python scripts/run_linear_subspace_ceiling.py --output-dir runs/linear_subspace_ceiling/latest
python scripts/run_multi_site_ceiling_test.py --direction3-bundle runs/linear_subspace_ceiling/latest
python scripts/run_mean_vector_failure_analysis.py --direction3-bundle runs/linear_subspace_ceiling/latest
python scripts/run_circuit_path_4b.py --direction3-subdir runs/linear_subspace_ceiling/latest/c3_1_rank_sweep
python scripts/run_per_head_ablation.py --direction3-subdir runs/linear_subspace_ceiling/latest/c3_1_rank_sweep
python scripts/run_per_head_interchange.py --direction3-subdir runs/linear_subspace_ceiling/latest/c3_1_rank_sweep
python scripts/run_attention_pattern_analysis.py --direction3-subdir runs/linear_subspace_ceiling/latest/c3_1_rank_sweep
python scripts/run_on_manifold_check.py --direction3-subdir runs/linear_subspace_ceiling/latest/c3_1_rank_sweep
```

Cross-model, prompt surfaces, alphabet scaling (`2x2`–`10x10`), and 12-task / selectivity suites:

```bash
python scripts/run_mechanism_deep_dive.py
python scripts/run_gemma12b_boundary_diagnostics.py
python scripts/run_mistral_minimal_replication.py --direction3-bundle runs/linear_subspace_ceiling/latest
python scripts/run_gated_model_replication.py --model-chain phi3_mini_4k_instruct

python scripts/run_interface_invariance.py
python scripts/run_ood_subspace_alignment.py --output-dir runs/ood_subspace_alignment
python scripts/run_complexity_rank_relation.py --include-8x8 --output-root runs/complexity_rank_relation_formal
python scripts/run_complexity_rank_relation.py --task-versions v2.2_9x9 --high-rank-grid 24,32,48 --output-root runs/complexity_rank_relation_oos
python scripts/run_complexity_rank_relation.py --task-versions v2.2_10x10 --high-rank-grid 24,32,48 --output-root runs/complexity_rank_relation_oos
python scripts/run_alpha_sweep.py
python scripts/run_test_set_expansion.py

python scripts/run_task_generality_suite.py
python scripts/run_steering_fragility_bridge.py
python scripts/run_control_state_extension.py
python scripts/run_structured_format_lifecycle.py
python scripts/run_phrase_switch_dissociation.py
python scripts/run_language_switch_dissociation.py
python scripts/run_high_power_task_sweeps.py
python scripts/run_arith_decode_diagnostic.py
python scripts/run_cross_task_transfer_matrix.py
python scripts/run_probe_selectivity.py
python scripts/run_probe_steering_bridge.py
```

## Layout

```text
configs/   Model YAMLs and experiment configs
src/       Task generators, evaluators, intervention hooks, statistics, runtime
scripts/   Experiment runners, CPU evidence check, figure scripts
tests/     Unit and archive-verification tests
results/   Read-only frozen outputs backing the paper
runs/      Default destination for fresh GPU reruns (gitignored)
```

## Citation and license

```bibtex
@inproceedings{wu2027rulereadout,
  title={Rule Readout Precedes Sufficient State Replacement in Language Models},
  author={Wu, Yulong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

MIT License (see [LICENSE](LICENSE)).
