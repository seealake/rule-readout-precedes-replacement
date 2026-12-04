# Results Archive Index (Paper Evidence)

This directory contains only the formal experimental outputs referenced in *Rule Readout Precedes Sufficient State Replacement* (AAAI-27). Smoke tests, exploratory logs, and legacy Gemma Scope SAE runs have been excluded. Run `python scripts/verify_paper_evidence.py` from the repository root to verify selected headline metrics against these JSON/CSV files.

| Directory | Contents & Corresponding Paper Section | Generating Runner |
|---|---|---|
| `rebuttal_v1/` | BF16 grouped scans (`4B`, `12B`, `Qwen 3B`), token-94 control, conditional/legacy probes, centroids/output-rows geometry, L17/L22$\to$L23 Head 3 log-odds bridge | `run_rebuttal.py`, `analyze_rebuttal_*.py`, `run_rebuttal_*.py`, `summarize_rebuttal.py` |
| `qwen_mechanism/20260418_stageb_formal/` | Qwen 3B & Mistral 7B SVD curves, participation ratios, Qwen sparse/dense AE diagnostics, Head 7 ablation, pair-disjoint L31/L32 surface/rank check | `run_mechanism_deep_dive.py` |
| `direction3_linear_ceiling/20260412_093331/` | Gemma 4B L23 fixed-site WR/SVD curve ($r=1\text{--}128$), TOST saturation, Ridge & MLP predictors | `run_direction3_linear_ceiling.py` |
| `multi_site_ceiling_test/20260412_133300/` | Gemma 4B L23+L24 joint rank-2 coupling (`205/270`) | `run_multi_site_ceiling_test.py` |
| `fv_failure_analysis/formal_run/` | Constant mean vector norm collapse & norm-restored mean (`9%`) vs. per-example rank-2 (`57%`) | `run_fv_failure_analysis.py` |
| `circuit_path_4b/20260418_stageb_formal/` | Head 3 canonical/filler/special ablation drops, definition K/V vs. full Q-proj source tests, L24+/L25+ zeroing | `run_circuit_path_4b.py` |
| `per_head_ablation/`, `per_head_interchange/`, `attention_pattern_analysis/`, `phase_m1/`, `phase4_followups/` | Per-head ablation/interchange (`H3 window .733`, `L24 0`), Head 3 attention weights (`84.1%` definitions), attention erasure (`91%`), natural-run L23 attn vs. MLP ablation | `run_per_head_*.py`, `run_attention_pattern_analysis.py`, `run_phase_m1.py`, `run_phase4_followup_diagnostics.py` |
| `on_manifold_check/20260417_104901/` | Mahalanobis distance, 5-NN parity & nearest-CF cosine in Gemma 4B (L23) and 12B (L29) | `run_on_manifold_check.py` |
| `phase2_diagnostics/` | Gemma 12B fixed-L29 onset, cumulative PCs (`r5--6 .367`), L29 attention erasure (`51%`), and OOD symbol/paraphrase refits | `run_phase2_diagnostics.py` |
| `mistral_minimal_replication/`, `olmo2_replication/` | Mistral 7B (`L20`, `L28/31`) and Phi-3 mini (`L20`, `L28/31`, `r2 .019`) formal replications | `run_mistral_minimal_replication.py`, `run_olmo2_replication.py` |
| `interface_invariance/`, `phase_e4/` | 11 prompt-surface variants in Gemma 4B and 12B + Gemma 4B symbol rotation OOD refit | `run_interface_invariance.py`, `run_phase_e4.py` |
| `complexity_rank_relation_formal/`, `complexity_rank_relation_oos/` | Alphabet scaling ($2\times 2$–$8\times 8$ formal; $9\times 9$ OOS at `20260414_003209/`, $10\times 10$ OOS at `20260414_004805/`) | `run_complexity_rank_relation.py` |
| `alpha_sweep/`, `test_set_expansion/` | L22 vs. L23 dose sweeps and $4\times 4$ `n=1500` KL/JSD benchmark | `run_alpha_sweep.py`, `run_test_set_expansion.py` |
| `task_generality_suite/`, `steering_fragility_bridge_formal/`, `control_state/`, `task_family_v23/`, `structured_format_lifecycle/`, `phrase_switch_dissociation/`, `language_switch_dissociation/`, `n500_expansion/`, `arith_decode_diagnostic/`, `cross_task_transfer_matrix/` | 12-task operator taxonomy (Table 3) & cross-task transfer matrix (`57%` / `.989` vs. `0%`/`0.7%`/`17%` IOI) | Corresponding `scripts/run_*.py` |
| `probe_selectivity/`, `probe_steering_bridge/`, `probe_sweep_formal*` | Active-rule vs. random-label probe selectivity (`95--100%`), linear probe-normal steering (`0%`), unscaled `(14,23)/(17,29)/(28,32)` protocol baselines | `run_probe_selectivity.py`, `run_probe_steering_bridge.py`, `run_probe_sweep_formal.py`, `export_rebuttal_protocols.py` |
