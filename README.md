# Rule Readout Precedes Sufficient State Replacement

Code, task generators, configurations, and formal experimental outputs backing **Rule Readout Precedes Sufficient State Replacement** (AAAI-27).  
This repository is structured for **empirical auditability and exact reproduction** of all five evaluated models, the L23 Head 3 / L17 probability mediation circuit in Gemma 3 4B-IT, the 11 prompt-surface invariants, and the 12-task operator taxonomy.

---

## Quick Verification (< 15 Seconds, CPU-Only)

The four paper figures and selected headline claims can be verified directly against the saved experimental outputs in `results/` without GPUs or Hugging Face model downloads:

```bash
pip install -e ".[dev]"

# 1. Run unit tests (data generators, metrics, statistics, runtime & protocol logic)
pytest -q

# 2. Audit selected headline claims (Tables 1–3, Figs. 2–4, and circuit metrics) directly against raw results/ JSON/CSV files
python scripts/verify_paper_evidence.py

# 3. Optional: regenerate the 4 paper PDFs from saved results/ into outputs/figures/
python scripts/reproduce_figures.py
```

---

## Paper Evidence Map

| Paper Claim / Artifact | Key Evidence in `results/` | Primary Code / Runner |
|---|---|---|
| **Fig. 2 & Table 1** (3-model BF16 scans `(5,23)`, `(5,29)`, `(0,31)`; token-94 `121/270`; raw L5 `.130 -> .926`) | `results/rebuttal_v1/report/report.json` | `scripts/run_rebuttal.py`, `scripts/analyze_rebuttal_probes.py`, `scripts/analyze_rebuttal_legacy_probes.py`, `scripts/make_aaai_timing_figure.py` |
| **Gemma 4B L23 geometry** (centroids `.519`, output rows `2%/37%`, `unprojected_marker_delta .533`, conditional probes `76%/83% vs 52%`) | `results/rebuttal_v1/gemma3_4b_it/geometry_L23_rank2/summary.json`, `results/on_manifold_check/20260417_104901/summary.json` | `scripts/run_rebuttal_geometry.py`, `scripts/run_rebuttal_output_rows.py`, `scripts/run_on_manifold_check.py` |
| **Gemma 4B L23+24 coupling & mean failure** (`L23+24 .759`; norm-restored mean `9%` vs. `57%`) | `results/direction3_linear_ceiling/20260412_093331/summary.json`, `results/multi_site_ceiling_test/20260412_133300/summary.json`, `results/fv_failure_analysis/formal_run/summary.json` | `scripts/run_direction3_linear_ceiling.py`, `scripts/run_multi_site_ceiling_test.py`, `scripts/run_fv_failure_analysis.py` |
| **Fig. 3 L23 Head 3 & L17->L23 bridge** (`Drop: H3 abl .759`, `Def. K/V .700`, `L17 +1.89` -> `-1.20 / +0.80 nats`, frozen probe `.92 -> .39 -> .17`, `L22 +1.74`) | `results/circuit_path_4b/20260418_stageb_formal/summary.json`, `results/per_head_interchange/20260416_215900/`, `results/rebuttal_v1/gemma3_4b_it/bridge/` | `scripts/run_circuit_path_4b.py`, `scripts/run_per_head_ablation.py`, `scripts/run_per_head_interchange.py`, `scripts/run_rebuttal_bridge.py`, `scripts/analyze_rebuttal_bridge_readout.py`, `scripts/make_aaai_writer_figure.py` |
| **Fig. 4a & Table 1 Cross-Model** (Gemma 12B `L29`, Mistral `L20`/`r2 .407`/`L23 attn 0`, Phi-3 `L20`/`r2 .019`, Qwen pair-disjoint `181/270=.670`, `sparse_1024` AE cosine `.80`/`R2 .84` -> `.022`) | `results/qwen_mechanism/20260418_stageb_formal/summary.json`, `results/phase2_diagnostics/`, `results/mistral_minimal_replication/formal_run/summary.json`, `results/olmo2_replication/formal_gate_first_local_retry/phi3_mini_4k_instruct/full_replication/summary.json` | `scripts/run_mechanism_deep_dive.py`, `scripts/run_phase2_diagnostics.py`, `scripts/run_mistral_minimal_replication.py`, `scripts/run_olmo2_replication.py`, `scripts/make_aaai_geometry_figure.py` |
| **Table 2 & Fig. 4b–c** (11 prompt surfaces in 4B/12B, Qwen 3 surfaces, symbol rotation OOD refit `.556`/`.500`, arity $2\times 2$–$10\times 10$) | `results/interface_invariance/`, `results/phase_e4/phase_e4_results.json`, `results/complexity_rank_relation_formal/20260412_041508/summary.json`, `results/complexity_rank_relation_oos/20260414_003209/` (`9x9`), `results/complexity_rank_relation_oos/20260414_004805/` (`10x10`) | `scripts/run_interface_invariance.py`, `scripts/run_phase_e4.py`, `scripts/run_complexity_rank_relation.py` |
| **Table 3 & Steering Specificity** (12 tasks, JSON/YAML `90/90` 1st token, cross-task IOI transfer, selectivity `95--100%`, probe-normal steering `0%`) | `results/control_state/`, `results/task_generality_suite/`, `results/structured_format_lifecycle/20260412_full/`, `results/cross_task_transfer_matrix/formal_run_resume/`, `results/probe_selectivity/`, `results/probe_steering_bridge/` | `scripts/run_control_state_extension.py`, `scripts/run_task_generality_suite.py`, `scripts/run_structured_format_lifecycle.py`, `scripts/run_cross_task_transfer_matrix.py`, `scripts/run_probe_selectivity.py`, `scripts/run_probe_steering_bridge.py` |

---

## Full GPU Reproduction

> **Archive vs. fresh reruns:** `results/` is the **read-only frozen paper archive**. All GPU runners default to writing under `runs/` (and `cache/`), leaving `results/` strictly unmodified.

### Requirements
- Linux/Windows with CUDA GPU:
  - `>= 12 GB` VRAM for Gemma 3 4B-IT / Qwen 2.5 3B / Phi-3 mini BF16;
  - `~15–16 GB` VRAM for Mistral 7B BF16 (`run_mistral_minimal_replication.py`, `run_mechanism_deep_dive.py`) and 8-bit Gemma 3 12B-IT (`run_phase2_diagnostics.py`, `configs/model/gemma3_12b_it.yaml` using `bitsandbytes`);
  - `>= 28 GB` VRAM for unquantized Gemma 3 12B-IT BF16 primary scans (`run_rebuttal.py`).
- Hugging Face token (`hf auth login` or `export HF_TOKEN=...`) for gated checkpoints (`google/gemma-3-4b-it`, `google/gemma-3-12b-it`, `mistralai/Mistral-7B-Instruct-v0.3`).
- Optional custom cache directory: `export HF_HOME=/path/to/hf_cache` (or `SAE_HF_HOME`).
- **Strict revision pinning:** `configs/experiment/rebuttal.yaml` pins exact Hugging Face commit hashes (`revision`); snapshot resolution refuses mismatched revisions rather than silently substituting another cached revision.

### 1. Primary BF16 Layer Scans, Probes & Same-Token Control
Use the exact per-model scan grids and active-token positions from `configs/experiment/rebuttal.yaml` (`11`/`14`/`13` layers; final-token control in 4B only):

```bash
python scripts/run_rebuttal.py --model gemma3_4b_it
python scripts/analyze_rebuttal_probes.py \
  --cache-dir cache/rebuttal_v1/gemma3_4b_it \
  --output-dir runs/rebuttal_v1/gemma3_4b_it/probe_analysis \
  --layers 0,5,9,14,17,20,22,23,26,29,33 \
  --positions marker,final_prompt \
  --conditional-layers 23

python scripts/run_rebuttal.py --model gemma3_12b_it
python scripts/analyze_rebuttal_probes.py \
  --cache-dir cache/rebuttal_v1/gemma3_12b_it \
  --output-dir runs/rebuttal_v1/gemma3_12b_it/probe_analysis \
  --layers 0,5,9,14,17,20,24,27,28,29,32,36,40,47 \
  --positions marker

python scripts/run_rebuttal.py --model qwen25_3b_instruct
python scripts/analyze_rebuttal_probes.py \
  --cache-dir cache/rebuttal_v1/qwen25_3b_instruct \
  --output-dir runs/rebuttal_v1/qwen25_3b_instruct/probe_analysis \
  --layers 0,4,8,12,16,20,24,28,30,31,32,33,35 \
  --positions marker

python scripts/analyze_rebuttal_legacy_probes.py \
  --cache-dir cache/rebuttal_v1/gemma3_4b_it \
  --output-dir runs/rebuttal_v1/legacy_probe_factor_check
```

### 2. Gemma 4B Geometry, Output Rows & L17->L23 Head 3 Bridge
```bash
python scripts/run_rebuttal_geometry.py --model gemma3_4b_it --layer 23 --rank 2
python scripts/run_rebuttal_output_rows.py --model gemma3_4b_it --layer 23 --rank 2
python scripts/run_rebuttal_bridge.py
python scripts/analyze_rebuttal_bridge_readout.py \
  --bridge-dir runs/rebuttal_v1/gemma3_4b_it/bridge \
  --probe-dir runs/rebuttal_v1/gemma3_4b_it/probe_analysis \
  --output-dir runs/rebuttal_v1/gemma3_4b_it/bridge/readout
python scripts/summarize_rebuttal.py \
  --results-root runs/rebuttal_v1 \
  --cache-root cache/rebuttal_v1 \
  --output-dir runs/rebuttal_v1/report \
  --include-score-followups

python scripts/run_direction3_linear_ceiling.py --output-dir runs/direction3_linear_ceiling/latest
python scripts/run_multi_site_ceiling_test.py --direction3-bundle runs/direction3_linear_ceiling/latest
python scripts/run_fv_failure_analysis.py --direction3-bundle runs/direction3_linear_ceiling/latest
python scripts/run_circuit_path_4b.py --direction3-subdir runs/direction3_linear_ceiling/latest/c3_1_rank_sweep
python scripts/run_per_head_ablation.py --direction3-subdir runs/direction3_linear_ceiling/latest/c3_1_rank_sweep
python scripts/run_per_head_interchange.py --direction3-subdir runs/direction3_linear_ceiling/latest/c3_1_rank_sweep
python scripts/run_attention_pattern_analysis.py --direction3-subdir runs/direction3_linear_ceiling/latest/c3_1_rank_sweep
python scripts/run_on_manifold_check.py --direction3-subdir runs/direction3_linear_ceiling/latest/c3_1_rank_sweep
```

### 3. Cross-Model Compression & Late Boundaries
```bash
python scripts/run_mechanism_deep_dive.py
python scripts/run_phase2_diagnostics.py
python scripts/run_mistral_minimal_replication.py --direction3-bundle runs/direction3_linear_ceiling/latest
python scripts/run_olmo2_replication.py --model-chain phi3_mini_4k_instruct
```

### 4. Prompt Surfaces, OOD Symbol Rotation & Alphabet Scaling
```bash
python scripts/run_interface_invariance.py
python scripts/run_phase_e4.py --output-dir runs/phase_e4
python scripts/run_complexity_rank_relation.py --include-8x8 --output-root runs/complexity_rank_relation_formal
python scripts/run_complexity_rank_relation.py --task-versions v2.2_9x9 --high-rank-grid 24,32,48 --output-root runs/complexity_rank_relation_oos
python scripts/run_complexity_rank_relation.py --task-versions v2.2_10x10 --high-rank-grid 24,32,48 --output-root runs/complexity_rank_relation_oos
python scripts/run_alpha_sweep.py
python scripts/run_test_set_expansion.py
```

### 5. 12-Task Taxonomy, Cross-Task Transfer & Probe Steering
```bash
python scripts/run_task_generality_suite.py
python scripts/run_steering_fragility_bridge.py
python scripts/run_control_state_extension.py
python scripts/run_structured_format_lifecycle.py
python scripts/run_phrase_switch_dissociation.py
python scripts/run_language_switch_dissociation.py
python scripts/run_n500_expansion.py
python scripts/run_arith_decode_diagnostic.py
python scripts/run_cross_task_transfer_matrix.py
python scripts/run_probe_selectivity.py
python scripts/run_probe_steering_bridge.py
```

---

## Repository Structure

```text
configs/      # Five model YAMLs + rebuttal/bridge experiment configs
src/          # Paired task generators, evaluators, intervention hooks, statistics, runtime
scripts/      # Experiment runners, CPU evidence verifier, and figure provenance scripts
tests/        # Unit tests for dataset splits, operators, statistics, and runtime checks
results/      # Frozen paper JSON/CSV outputs backing all tables, figures, and mechanisms
runs/         # Fresh user reruns (gitignored; created by GPU scripts)
```

## Citation

```bibtex
@inproceedings{wu2027rulereadout,
  title={Rule Readout Precedes Sufficient State Replacement},
  author={Wu, Yulong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

MIT License (see [LICENSE](LICENSE)).
