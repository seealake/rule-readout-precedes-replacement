"""Verify selected headline numerical claims in the paper directly against saved results/."""

from __future__ import annotations

from collections.abc import Callable
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SURFACE_VARIANTS = {
    "output",
    "answer",
    "result",
    "direct_next_line",
    "blank_line",
    "switch_natural",
    "switch_special",
    "switch_blank_sep",
    "def_back_loaded",
    "def_interleaved",
    "filler_padded",
    "multi_switch",
}


def _default_load_json(root: Path, rel: str) -> dict:
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(f"Missing evidence file: {rel}")
    return json.loads(path.read_text(encoding="utf-8"))


def _default_load_csv(root: Path, rel: str) -> list[dict[str, str]]:
    path = root / rel
    if not path.exists():
        raise FileNotFoundError(f"Missing evidence CSV: {rel}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def check_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected} +/- {tol}, got {actual}")


def _index_surfaces(rows: list[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    require(len(rows) == 12, f"{label}: expected 12 rows, got {len(rows)}")
    by_var = {row["variant"]: row for row in rows}
    require(set(by_var) == EXPECTED_SURFACE_VARIANTS, f"{label}: unexpected variant keys {set(by_var)}")
    return by_var


def verify_all(
    root: Path = ROOT,
    *,
    json_loader: Callable[[str], dict] | None = None,
    csv_loader: Callable[[str], list[dict[str, str]]] | None = None,
    quiet: bool = False,
) -> None:
    load_json = json_loader or (lambda rel: _default_load_json(root, rel))
    load_csv = csv_loader or (lambda rel: _default_load_csv(root, rel))

    def log(msg: str) -> None:
        if not quiet:
            print(msg)

    report = load_json("results/rebuttal_v1/report/report.json")
    log("[1/6] Checking BF16 full-scan onsets & same-token control...")
    expected_onsets = {"gemma3_4b_it": (5, 23), "gemma3_12b_it": (5, 29), "qwen25_3b_instruct": (0, 31)}
    for model, (exp_r, exp_w) in expected_onsets.items():
        m = report["models"][model]
        for seed in (42, 123, 777):
            row = next(
                j for j in m["joint_onsets"]
                if j["comparison"] == "marker_readout_answer_window_replacement"
                and j["method"] == "scaled_l1_tuned"
                and j["seed"] == seed
            )
            require(
                (row["primary"]["0.5"]["readout"], row["primary"]["0.5"]["replacement"]) == (exp_r, exp_w),
                f"{model} seed {seed} onset mismatch",
            )
        # Verify 0 non-converged tuned probe fits
        for diag_key in ("scaled_l1_tuned", "scaled_l2_tuned"):
            entries = [d for d in m["probes"]["fit_diagnostics"] if d["method"] == diag_key]
            require(bool(entries) and sum(len(d["nonconverged_jobs"]) for d in entries) == 0, f"{model} {diag_key} non-converged")

    for l_method in ("scaled_l1_tuned", "scaled_l2_tuned"):
        g4b_final = [
            (j["primary"]["0.5"]["readout"], j["primary"]["0.5"]["replacement"])
            for j in report["models"]["gemma3_4b_it"]["joint_onsets"]
            if j["comparison"] == "exact_same_final_prompt_token" and j["method"] == l_method
        ]
        require(sorted(g4b_final) == [(5, 23), (5, 23), (5, 29)], f"4B final-token {l_method} onset mismatch: {g4b_final}")
    tok94_l23 = next(
        p["pooled"]["metrics"]["flip_rate"]
        for p in report["models"]["gemma3_4b_it"]["patch_conditions"]
        if p["position"] == "final_prompt" and p["layer"] == 23
    )
    require(int(tok94_l23["numerator"]) == 121 and int(tok94_l23["denominator"]) == 270, "4B final_prompt L23 mismatch")
    legacy_rows = [
        r for r in report["score_condition_followups"]["legacy"]["rows"]
        if r["layer"] == 5 and r["source_kind"] == "s3_style_reconstruction" and r["solver_profile"] == "s3_stopping"
    ]
    raw_rows = [r for r in legacy_rows if r["scaling"] == "raw"]
    scaled_rows = [r for r in legacy_rows if r["scaling"] == "scaled"]
    require(len(raw_rows) == 3 and len(scaled_rows) == 3, f"Unexpected legacy row counts: raw={len(raw_rows)}, scaled={len(scaled_rows)}")
    raw_mean = sum(r["accuracy"]["test"] for r in raw_rows) / len(raw_rows)
    scaled_mean = sum(r["accuracy"]["test"] for r in scaled_rows) / len(scaled_rows)
    check_close(raw_mean, 0.1296, 0.002, "legacy_L5_raw")
    check_close(scaled_mean, 0.9259, 0.002, "legacy_L5_scaled")
    log("  PASS: (5,23), (5,29), (0,31); 4B final-token (5,23)/(5,29) & 121/270; legacy L5 .130->.926")

    log("[2/6] Checking Gemma 4B geometry, centroids, unprojected delta & L23->L24 coupling...")
    g4b_geom = report["models"]["gemma3_4b_it"]["geometry"]
    svd_fr = g4b_geom["interventions"]["paired_svd"]["pooled"]["metrics"]["flip_rate"]["value"]
    cent_fr = g4b_geom["interventions"]["answer_centroids"]["pooled"]["metrics"]["flip_rate"]["value"]
    unproj_fr = g4b_geom["interventions"]["unprojected_marker_delta"]["pooled"]["metrics"]["flip_rate"]["value"]
    check_close(svd_fr, 138 / 270, 1e-4, "paired_svd")
    check_close(cent_fr, 140 / 270, 1e-4, "answer_centroids")
    check_close(unproj_fr, 144 / 270, 1e-4, "unprojected_marker_delta")
    cond_svd = g4b_geom["conditional_pooled"]["paired_svd"]["rule"]["value"]
    check_close(cond_svd, 113 / 216, 1e-4, "conditional_svd_plane")
    multisite = load_json("results/multi_site_ceiling_test/20260412_133300/summary.json")
    l23_24 = multisite["aggregate_layer_conditions"]["joint_window_l23_l24"]["pooled_flip_rate"]
    check_close(l23_24, 205 / 270, 1e-4, "L23+L24")
    fv = load_json("results/fv_failure_analysis/formal_run/summary.json")
    check_close(fv["progression"]["fv_dir_full_norm"]["pooled_flip_rate"], 0.0926, 0.002, "norm_restored_mean")
    check_close(fv["progression"]["rank2_oracle"]["pooled_flip_rate"], 0.5667, 0.002, "rank2_oracle")
    log("  PASS: SVD .511 / centroids .519 / unprojected .533; L23+L24 .759 (205/270); norm mean 9% vs 57%")

    log("[3/6] Checking Gemma 4B L23 Head 3 circuit & L17->L23 log-odds bridge...")
    circuit = load_json("results/circuit_path_4b/20260418_stageb_formal/summary.json")
    check_close(circuit["variant_crosscheck"]["canonical"]["mean_necessity_score"], 0.7593, 0.002, "H3_ablation_drop")
    check_close(circuit["source_decomposition"]["kv_definition_only"]["pooled_flip_rate"], 0.700, 0.002, "def_kv")
    check_close(circuit["source_decomposition"]["query_only"]["pooled_flip_rate"], 0.0074, 0.002, "q_proj_only")
    check_close(circuit["mediation"]["direct_h3"]["pooled_flip_rate"], 0.7741, 0.002, "L24+_zero")
    bridge = report["score_condition_followups"]["bridge"]["conditions"]
    check_close(bridge["L17_answer_window_early"]["pooled"]["all"]["margin_change"]["mean"], 1.887, 0.005, "L17_win")
    check_close(bridge["L17_answer_window_block_h3"]["pooled"]["all"]["margin_change"]["mean"], 0.687, 0.005, "L17+blk_H3")
    check_close(bridge["L17_answer_window_transfer_h3"]["pooled"]["all"]["margin_change"]["mean"], 0.804, 0.005, "H3_replay")
    check_close(bridge["natural_cf_h3_answer_window"]["pooled"]["all"]["margin_change"]["mean"], 26.143, 0.01, "nat_CF_H3")
    check_close(bridge["L22_answer_window_early"]["pooled"]["all"]["margin_change"]["mean"], 1.740, 0.005, "L22_win")
    log("  PASS: H3 drop .759, Def K/V .700, Q-proj .007; L17 +1.89->+0.69/+0.80, nat +26.14, L22 +1.74")

    log("[4/6] Checking Cross-model compression, Qwen pair-disjoint/AE, Mistral & Phi-3...")
    deep = load_json("results/qwen_mechanism/20260418_stageb_formal/summary.json")
    check_close(deep["reference_4b"]["intrinsic_dimension"]["participation_ratio"], 2.727, 0.02, "4B_PR")
    check_close(deep["mistral_suite"]["intrinsic_dimension"]["participation_ratio"]["mean"], 6.080, 0.02, "M7B_PR")
    check_close(deep["qwen_suite"]["intrinsic_dimension"]["participation_ratio"]["mean"], 8.203, 0.02, "Q3B_PR")
    check_close(deep["qwen_suite"]["autoencoder_best_flip"]["mean"], 0.0222, 0.002, "Q3B_AE_flip")
    for seed in ("42", "123", "777"):
        q_ae = deep["qwen_suite"]["per_seed"][seed]["autoencoders"]["sparse_1024"]["diagnostics"]
        require(
            q_ae["reconstruction_cosine"] > 0.79 and q_ae["projection_r2"]["r2_mean"] > 0.83,
            f"Qwen AE diagnostics below threshold for seed {seed}",
        )
    expected_qwen_b = {42: 31, 123: 31, 777: 32}
    matched_flips = 0
    for seed, exp_b in expected_qwen_b.items():
        seed_sum = load_json(
            f"results/qwen_mechanism/20260418_stageb_formal/qwen_interface_mini_sweep/qwen25_3b_instruct/output/seed_{seed}/summary.json"
        )
        b = int(seed_sum["detected_boundary"])
        require(b == exp_b, f"Qwen seed {seed} boundary expected {exp_b}, got {b}")
        require(int(seed_sum["rank_layer"]) == b, f"Qwen seed {seed} rank_layer mismatch")
        require(int(seed_sum["rank_k"]) == 4, f"Qwen seed {seed} rank_k expected 4")
        check_close(float(seed_sum["rank_flip"]), 0.0, 1e-9, f"Qwen seed {seed} rank_4_flip")
        matched_flips += round(float(seed_sum["layer_flips"][str(b)]) * 90)
    require(matched_flips == 181, f"Expected 181/270 matched Qwen WR, got {matched_flips}")
    output_mini_row = next(r for r in deep["qwen_mini_sweep"]["rows"] if r["variant"] == "output")
    require(output_mini_row["rank_4_flip_mean"] == 0.0, "Expected 0.0 rank_4_flip_mean on Qwen output surface")
    check_close(deep["mistral_suite"]["aggregate_rank_metrics"]["rank_2"]["pooled_flip_rate"], 0.4074, 0.002, "M7B_r2")
    check_close(deep["mistral_suite"]["aggregate_rank_metrics"]["rank_16"]["pooled_flip_rate"], 0.4259, 0.002, "M7B_r16")
    phi3 = load_json("results/olmo2_replication/formal_gate_first_local_retry/phi3_mini_4k_instruct/full_replication/summary.json")
    check_close(phi3["whole_residual"]["pooled_flip_rate"], 0.7741, 0.002, "Phi3_WR")
    check_close(phi3["rank2"]["pooled_flip_rate"], 0.0185, 0.002, "Phi3_r2")
    log("  PASS: Qwen pair-disjoint 181/270=.670 vs .000 r4 (per-seed 0.0); AE cos>.79 R2>.83->.022; PR 2.7/6.1/8.2; M7B/P3")

    log("[5/6] Checking Table 2 prompt surfaces, OOD rotation & 2x2-10x10 alphabet scaling...")
    s4 = _index_surfaces(load_csv("results/interface_invariance/20260418_103329/compact_summary.csv"), "surf4")
    s12 = _index_surfaces(load_csv("results/interface_invariance/20260418_114658/compact_summary.csv"), "surf12")
    # Gemma 4B: 10/12 preserved boundaries (switch_blank_sep & multi_switch fail), non-blank preserved WR > 0.70
    require(sum(1 for v in s4.values() if v["boundary_preserved"] == "True") == 10, "4B expected 10/12 preserved")
    require(
        s4["switch_blank_sep"]["boundary_preserved"] == "False" and s4["multi_switch"]["boundary_preserved"] == "False",
        "4B failed surface mismatch",
    )
    require(float(s4["output"]["boundary_mode"]) == 23.0, "4B output boundary expected 23")
    check_close(float(s4["output"]["WR_flip_mean"]), 0.7667, 0.002, "surf4_output_WR")
    check_close(float(s4["output"]["rank_2_flip_mean"]), 0.5630, 0.002, "surf4_output_r2")
    for var in ("answer", "result", "direct_next_line", "switch_natural", "switch_special", "def_back_loaded", "def_interleaved", "filler_padded"):
        require(s4[var]["boundary_preserved"] == "True", f"surf4 {var} expected preserved")
        require(float(s4[var]["boundary_mode"]) == 23.0, f"surf4 {var} expected L23")
        require(float(s4[var]["WR_flip_mean"]) > 0.70, f"surf4 {var} WR unexpectedly low")
    for var in ("answer", "result", "direct_next_line", "def_back_loaded"):
        require(float(s4[var]["rank_2_flip_mean"]) < 0.02, f"surf4 {var} rank-2 should not transfer directly")
    require(
        float(s4["blank_line"]["boundary_mode"]) == 24.0 and float(s4["blank_line"]["best_WR_mean"]) > 0.50,
        "surf4 blank_line mismatch",
    )

    # Gemma 12B: 9/12 preserved L29 boundaries (blank_line, switch_blank_sep, multi_switch fail)
    require(sum(1 for v in s12.values() if v["boundary_preserved"] == "True") == 9, "12B expected 9/12 preserved")
    for var in ("blank_line", "switch_blank_sep", "multi_switch"):
        require(s12[var]["boundary_preserved"] == "False", f"surf12 {var} expected False")
    require(float(s12["output"]["boundary_mode"]) == 29.0, "12B output boundary expected 29")
    check_close(float(s12["output"]["WR_flip_mean"]), 0.7481, 0.002, "surf12_output_WR")
    check_close(float(s12["output"]["rank_7_flip_mean"]), 0.3556, 0.002, "surf12_output_r7")
    for var in ("answer", "result", "direct_next_line", "switch_natural", "switch_special", "def_back_loaded", "def_interleaved"):
        require(float(s12[var]["boundary_mode"]) == 29.0 and float(s12[var]["WR_flip_mean"]) > 0.50, f"surf12 {var} mismatch")
    require(float(s12["filler_padded"]["boundary_mode"]) == 29.0, "surf12 filler_padded boundary expected 29")
    check_close(float(s12["filler_padded"]["WR_flip_mean"]), 0.4185, 0.002, "surf12_filler_WR")
    for var in ("answer", "result", "direct_next_line", "def_back_loaded"):
        require(float(s12[var]["rank_7_flip_mean"]) < 0.01, f"surf12 {var} rank-7 should be near zero")

    e4 = load_json("results/phase_e4/phase_e4_results.json")
    check_close(e4["variants"]["symbol"]["layers"]["23"]["refit_components"]["pc1_pc2"]["flip_to_cf_rate"], 0.5556, 0.002, "4B_sym_refit")
    s9_ood = load_json("results/phase2_diagnostics/20260411_step9_ood_fix_l29/step9_12b_ood_refit/summary.json")
    check_close(s9_ood["variants"]["symbol"]["ood_refit"]["flip_to_cf_rate"], 0.500, 0.002, "12B_sym_refit")
    scale = load_json("results/complexity_rank_relation_formal/20260412_041508/summary.json")
    require([int(s["phase_c"]["saturation_rank_tost"]) for s in scale["aggregates"]["v2.2"]["seed_summaries"]] == [2, 2, 2], "v2.2 rank mismatch")
    scale9 = load_json("results/complexity_rank_relation_oos/20260414_003209/summary.json")
    require([int(s["phase_a"]["boundary_layer"]) for s in scale9["aggregates"]["v2.2_9x9"]["seed_summaries"]] == [23, 23, 23], "9x9 boundary mismatch")
    require([int(s["phase_c"]["saturation_rank_tost"]) for s in scale9["aggregates"]["v2.2_9x9"]["seed_summaries"]] == [8, 8, 8], "9x9 rank mismatch")
    check_close(scale9["aggregates"]["v2.2_9x9"]["whole_residual_flip"]["mean"], 0.8111, 0.002, "9x9_WR")
    scale10 = load_json("results/complexity_rank_relation_oos/20260414_004805/summary.json")
    require([int(s["phase_a"]["boundary_layer"]) for s in scale10["aggregates"]["v2.2_10x10"]["seed_summaries"]] == [23, 23, 23], "10x10 boundary mismatch")
    require([int(s["phase_c"]["saturation_rank_tost"]) for s in scale10["aggregates"]["v2.2_10x10"]["seed_summaries"]] == [12, 12, 12], "10x10 rank mismatch")
    log("  PASS: 12 surface rows (4B/12B boundaries+WR), OOD refit .556/.500, arity 3x3->9x9->10x10 (r 2->8->12 at L23)")

    log("[6/6] Checking Table 3 12-task taxonomy, JSON/YAML 90/90 1st-tok, phrase, selectivity & transfer...")
    sfmt = load_json("results/structured_format_lifecycle/20260412_full/step1_phase_a/summary.json")
    l21 = sfmt["per_layer"]["layer_21"]
    require(l21["flip_to_cf_count"] == 90 and l21["n_total"] == 90, "structured_format L21 mismatch")
    phrase = load_json("results/phrase_switch_dissociation/20260416_223948/summary.json")
    l23_phrase = sum(int(phrase["per_seed"][s]["phase_a"]["23"]["flip_count"]) for s in ("42", "123", "777"))
    l26_phrase = sum(int(phrase["per_seed"][s]["phase_a"]["26"]["flip_count"]) for s in ("42", "123", "777"))
    require(l23_phrase == 168 and l26_phrase == 270, "phrase switch flip count mismatch")
    persona = load_json("results/control_state/persona_rule_conflict/20260419_002516/summary.json")
    evid = load_json("results/control_state/evidence_selection/20260419_002516/summary.json")
    require(int(persona["full_sweep"]["aggregate"]["boundary_layer_mode"]) == 20, "persona boundary mismatch")
    check_close(persona["full_sweep"]["aggregate"]["whole_residual_flip_mean"], 1.0, 1e-4, "persona_WR")
    check_close(persona["full_sweep"]["mechanism_classification"]["rank_sweep"]["rank_1"]["pooled_flip_rate"], 0.9815, 0.002, "persona_r1")
    check_close(persona["full_sweep"]["mechanism_classification"]["rank_sweep"]["rank_4"]["pooled_flip_rate"], 1.0, 1e-4, "persona_r4")
    require(int(evid["full_sweep"]["aggregate"]["boundary_layer_mode"]) == 17, "evidence boundary mismatch")
    check_close(evid["full_sweep"]["aggregate"]["whole_residual_flip_mean"], 0.8259, 0.002, "evidence_WR")
    check_close(evid["full_sweep"]["mechanism_classification"]["rank_sweep"]["rank_12"]["pooled_flip_rate"], 0.7852, 0.002, "evidence_r12")
    psel = load_json("results/probe_selectivity/20260417_132707/4b/summary.json")
    require(psel["aggregate"]["5"]["rule_acc"]["mean"] > 0.95, "probe_selectivity L5 rule_acc too low")
    require(
        max(psel["aggregate"][str(l)]["random_acc"]["mean"] for l in (0, 5, 9, 14, 17, 20, 22, 23, 24, 26)) < 0.25,
        "probe_selectivity random_acc unexpectedly high",
    )
    log("  PASS: JSON/YAML L21 90/90; Phrase L23 168/270 -> L26 270/270; Persona r1 .981/r4 1.000; Evidence .785; selectivity")
    log("\nALL PAPER EVIDENCE CHECKS PASSED.")


def main() -> None:
    verify_all()


if __name__ == "__main__":
    main()
