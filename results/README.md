# Results Archive Index (Paper Evidence)

Read-only formal outputs referenced in *Rule Readout Precedes Sufficient State Replacement in Language Models* (AAAI-27). Smoke runs, exploratory logs, and unrelated SAE runs are excluded. Run `python scripts/verify_paper_evidence.py` from the repository root to check selected headline metrics against these files.

| Directory | Contents | Generating script |
|---|---|---|
| `rebuttal_v1/` | BF16 grouped scans (`4B`, `12B`, `Qwen 3B`), token-94 control, conditional/legacy probes, centroids/output-rows geometry, L17/L22->L23 Head 3 bridge | `run_matched_layer_scan.py`, `analyze_matched_probes.py`, `analyze_unscaled_probe_baselines.py`, `analyze_early_pathway_readout.py`, `run_subspace_semantics.py`, `run_unembedding_row_baseline.py`, `run_early_pathway_mediation.py`, `summarize_layer_scans.py` |
| `qwen_mechanism/20260418_stageb_formal/` | Qwen 3B and Mistral 7B SVD sweeps, participation ratios, Qwen sparse/dense AE runs, Head 7 ablation, pair-disjoint L31/L32 mini-sweep | `run_mechanism_deep_dive.py` |
| `direction3_linear_ceiling/20260412_093331/` | Gemma 4B L23 fixed-site WR/SVD sweep (`r=1..128`), TOST saturation, Ridge & MLP predictors | `run_linear_subspace_ceiling.py` |
| `multi_site_ceiling_test/20260412_133300/` | Gemma 4B L23+L24 joint rank-2 coupling | `run_multi_site_ceiling_test.py` |
| `fv_failure_analysis/formal_run/` | Constant mean vector norm collapse, norm-restored mean, oracle rank-2 | `run_mean_vector_failure_analysis.py` |
| `circuit_path_4b/20260418_stageb_formal/` | Head 3 canonical/filler/special ablation, definition K/V vs. Q-proj source tests, L24+/L25+ zeroing | `run_circuit_path_4b.py` |
| `per_head_ablation/`, `per_head_interchange/`, `attention_pattern_analysis/`, `phase_m1/`, `phase4_followups/` | Per-head ablation/interchange, Head 3 attention weights, attention erasure, natural-run L23 attn vs. MLP ablation | `run_per_head_*.py`, `run_attention_pattern_analysis.py`, `run_writein_path_tracing.py`, `run_late_geometry_followups.py` |
| `on_manifold_check/20260417_104901/` | Mahalanobis distance, 5-NN parity, and nearest-CF cosine in Gemma 4B (L23) and 12B (L29) | `run_on_manifold_check.py` |
| `phase2_diagnostics/` | Gemma 12B fixed-L29 onset, cumulative PCs, L29 attention erasure, OOD symbol/paraphrase refits | `run_gemma12b_boundary_diagnostics.py` |
| `mistral_minimal_replication/`, `olmo2_replication/` | Mistral 7B and Phi-3 mini late-boundary and rank-2 replications | `run_mistral_minimal_replication.py`, `run_gated_model_replication.py` |
| `interface_invariance/`, `phase_e4/` | 11 prompt-surface variants in Gemma 4B and 12B, plus Gemma 4B OOD rotation refit | `run_interface_invariance.py`, `run_ood_subspace_alignment.py` |
| `complexity_rank_relation_formal/`, `complexity_rank_relation_oos/` | Alphabet scaling (`2x2`–`8x8` formal; `9x9` OOS at `20260414_003209/`, `10x10` OOS at `20260414_004805/`) | `run_complexity_rank_relation.py` |
| `alpha_sweep/`, `test_set_expansion/` | L22 vs. L23 dose sweeps and `4x4` (`n=1500`) KL/JSD benchmark | `run_alpha_sweep.py`, `run_test_set_expansion.py` |
| `task_generality_suite/`, `steering_fragility_bridge_formal/`, `control_state/`, `task_family_v23/`, `structured_format_lifecycle/`, `phrase_switch_dissociation/`, `language_switch_dissociation/`, `n500_expansion/`, `arith_decode_diagnostic/`, `cross_task_transfer_matrix/` | 12-task operator taxonomy (Table 3) and cross-task transfer matrix | Corresponding `scripts/run_*.py` |
| `probe_selectivity/`, `probe_steering_bridge/`, `probe_sweep_formal/`, `probe_sweep_formal_12b/`, `probe_sweep_formal_qwen/` | Active-rule vs. random-label probe selectivity, linear probe-normal steering, unscaled protocol baselines (`4B`, `12B`, `Qwen 3B`) | `run_probe_selectivity.py`, `run_probe_steering_bridge.py`, `run_probe_sweep_formal.py`, `export_timing_protocols.py` |
| `cross_model/`, `ioi_boundary_test/`, `phase1_diagnostics/`, `phase3_diagnostics/`, `phase4_related_work/`, `phase6_complexity/`, `phase6_diagnostics/` | Supporting historical diagnostics referenced by paper evidence / follow-up bundles (4B/12B onset, IOI control, rank-2 diagnostics) | Archived diagnostic outputs consumed by `summarize_layer_scans.py`, `run_late_geometry_followups.py`, and `run_structured_format_lifecycle.py` |
