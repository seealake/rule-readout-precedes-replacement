# Curated Results Archive Index

Read-only summary JSON and CSV artifacts backing *Rule Readout Precedes Sufficient State Replacement in Language Models* (AAAI-27). Intermediate plots, binary tensor dumps (`.npz`/`.npy`), per-seed dataset mirrors, and exploratory logs are excluded; fresh reruns write to `runs/` and `cache/`.

Verify headline claims and regenerate Figures 1–4 offline from these files via `python scripts/verify_paper_evidence.py` and `python scripts/reproduce_figures.py`.

## Preserved Files

| Directory | Kept Files | Paper Evidence |
| --- | --- | --- |
| `rebuttal_v1/report/` | `report.json` | BF16 grouped scans (`4B`, `12B`, `Qwen 3B`), token-94 control, conditional/legacy probes, centroids, output rows, L17/L22->L23 bridge (Fig. 2, Fig. 3c, Table 1) |
| `probe_sweep_formal*/` | `probe_sweep_formal/20260414_022316/{summary.json,seed_42/summary.json}`, `probe_sweep_formal_12b/{summary.json,seed_42/summary.json}`, `probe_sweep_formal_qwen/{summary.json,seed_42/summary.json}` | Unscaled fixed-$C$ L1-LogReg timing baselines (`4B`, `12B`, `Qwen 3B`; exported by `export_timing_protocols.py`) |
| `circuit_path_4b/` | `20260418_stageb_formal/summary.json` | L23 Head 3 canonical/filler/special ablation, definition K/V vs. Q-proj sources, L24+/L25+ zeroing (Fig. 3a–b) |
| `per_head_ablation/` | `formal_run_resume/summary.json`, `formal_run_resume/per_head_rows.csv` | Per-head L23/L24 necessity sweeps (Fig. 3a) |
| `per_head_interchange/` | `20260416_215900/summary.json`, `20260416_215900/per_head_interchange_rows.csv` | Per-head L23/L24 sufficiency sweeps (Fig. 3a) |
| `attention_pattern_analysis/` | `formal_run/summary.json` | L23 Head 3 definition-vs-switch attention mass |
| `phase4_followups/`, `phase_m1/` | `phase4_followups/20260411_full_followup/stepA_control_writer_ablation/summary.json`, `phase_m1/phase_m1_results.json` | Natural-run L23 attention vs. MLP zeroing & write-in path tracing |
| `direction3_linear_ceiling/` | `20260412_093331/summary.json` | Gemma 4B L23 SVD sweep ($r=1\text{--}128$), TOST saturation, Ridge & MLP predictors (Fig. 4a–b) |
| `multi_site_ceiling_test/` | `20260412_133300/summary.json` | Joint L23+L24 rank-2 coupling (Fig. 4a) |
| `fv_failure_analysis/` | `formal_run/summary.json` | Constant mean-delta collapse vs. norm-restored & oracle rank-2 (Fig. 4b) |
| `on_manifold_check/` | `20260417_104901/summary.json` | Mahalanobis distance, 5-NN parity, nearest-CF cosine (`4B` L23, `12B` L29) |
| `qwen_mechanism/` | `20260418_stageb_formal/summary.json`, `.../qwen_interface_mini_sweep/qwen25_3b_instruct/output/seed_{42,123,777}/summary.json` | Qwen 3B & Mistral 7B SVD curves, participation ratio, sparse/dense AE runs, Head 7 ablation, pair-disjoint L31/L32 mini-sweep (Fig. 4a–b, Table 1) |
| `phase2_diagnostics/` | `20260411_034717/step7_12b_onset_sweep/{summary.json,layer_sweep.csv}`, `.../step8_12b_pc_contributions/summary.json`, `20260411_step9_ood_fix_l29/step9_12b_ood_refit/summary.json` | Gemma 12B fixed-L29 onset, cumulative PCs, and OOD symbol/paraphrase refits (Fig. 4a–b, Table 1) |
| `cross_model/`, `phase3_diagnostics/`, `phase6_complexity/` | `cross_model/{gemma3_12b_it,qwen25_3b_instruct}/output/*/phase_a/phase_a_results.json`, `phase3_diagnostics/.../t1_current/layer_sweep.csv`, `phase6_complexity/.../phase_a/phase_a_results.json` | Protocol alignment reference sweeps consumed by `export_timing_protocols.py` |
| `mistral_minimal_replication/`, `olmo2_replication/` | `mistral_minimal_replication/formal_run/summary.json`, `olmo2_replication/formal_gate_first_local_retry/phi3_mini_4k_instruct/full_replication/summary.json` | Mistral 7B & Phi-3 mini late-boundary and rank-2 replications (Fig. 4a, Table 1) |
| `interface_invariance/`, `phase_e4/` | `interface_invariance/{20260418_103329,20260418_114658}/compact_summary.csv`, `phase_e4/phase_e4_results.json` | 11 prompt-surface variants (`4B`/`12B`, Table 2) and Gemma 4B OOD rotation refit (Fig. 4b) |
| `complexity_rank_relation_formal/`, `complexity_rank_relation_oos/` | `complexity_rank_relation_formal/20260412_041508/summary.json`, `complexity_rank_relation_oos/{20260414_003209,20260414_004805}/summary.json` | Alphabet scaling (`2x2`–`8x8` formal; `9x9`, `10x10` OOS; Fig. 4c) |
| `alpha_sweep/`, `test_set_expansion/` | `alpha_sweep/20260417_031320/summary.json`, `test_set_expansion/formal_v22_4x4_n500/summary.json` | L22 vs. L23 dose sweeps & $4\times 4$ (`n=500`/`1500`) KL/JSD benchmark |
| `control_state/`, `task_generality_suite/`, `structured_format_lifecycle/`, `phrase_switch_dissociation/`, `language_switch_dissociation/`, `n500_expansion/`, `arith_decode_diagnostic/`, `cross_task_transfer_matrix/` | `control_state/{evidence_selection,persona_rule_conflict}/20260419_002516/summary.json`, `task_generality_suite/formal_{sentiment_switch,arith_op_switch}/*/*/summary.json`, `formal_existing_tasks/{v2.3,v2.4,v2.5}/summary.json`, `structured_format_lifecycle/20260412_full/step1_phase_a/summary.json`, `phrase_switch_dissociation/20260416_223948/summary.json`, `language_switch_dissociation/20260416_214446/summary.json`, `n500_expansion/20260417_031806/summary.json`, `arith_decode_diagnostic/20260417_044802/summary.json`, `cross_task_transfer_matrix/formal_run_resume/{summary.json,transfer_matrix.csv}` | 12-task operator taxonomy (Table 3) and cross-task transfer matrix |
| `probe_selectivity/`, `probe_steering_bridge/`, `steering_fragility_bridge_formal/` | `probe_selectivity/20260417_132707/4b/summary.json`, `probe_steering_bridge/20260417_185110/summary.json`, `steering_fragility_bridge_formal/20260412_064340/{step1_layer_sweep,step4_readout_check}/summary.json` | Selectivity controls, probe-normal steering, and steering fragility bridge |
