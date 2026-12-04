"""Export cross-protocol timing alignments from saved baseline curves and matched layer scans."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LEGACY = {
    "gemma3_4b_it": {
        "probe": "results/probe_sweep_formal/20260414_022316/summary.json",
        "coarse": "results/phase6_complexity/v2.2/gemma3_4b_it/output/20260412_000820/phase_a/phase_a_results.json",
        "fine": "results/phase3_diagnostics/20260411_phase3/step14_template_sensitivity/t1_current/layer_sweep.csv",
        "probe_precision": "bfloat16",
        "replacement_seeds": "42 at L0/4/8/12; exhaustive 270 base prompts (seed 99) at L16-L33",
    },
    "gemma3_12b_it": {
        "probe": "results/probe_sweep_formal_12b/summary.json",
        "coarse": "results/cross_model/gemma3_12b_it/output/20260409_003852/phase_a/phase_a_results.json",
        "fine": "results/phase2_diagnostics/20260411_034717/step7_12b_onset_sweep/layer_sweep.csv",
        "probe_precision": "8-bit weights",
        "replacement_seeds": "42",
    },
    "qwen25_3b_instruct": {
        "probe": "results/probe_sweep_formal_qwen/summary.json",
        "coarse": "results/cross_model/qwen25_3b_instruct/output/20260409_204613/phase_a/phase_a_results.json",
        "fine": None,
        "probe_precision": "bfloat16",
        "replacement_seeds": "42",
    },
}
REPORT = "results/rebuttal_v1/report/report.json"


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def grid(layers) -> str:
    return "/".join(map(str, layers))


def first_crossing(curve: dict[int, float], threshold: float, *, strict: bool = False) -> int | None:
    return next((layer for layer, value in sorted(curve.items())
                 if value > threshold or (not strict and value == threshold)), None)


def original_rows() -> list[dict]:
    rows = []
    for model, source in LEGACY.items():
        summary = read_json(source["probe"])
        config = summary["config"]
        probe = {row["layer"]: row["mean_test_acc"] for row in summary["aggregate"]["per_layer"]}
        coarse = read_json(source["coarse"])["metrics_by_window"]["answer_onset"]
        replacement = {row["layer"]: row["flip_to_cf_rate"] for row in coarse}
        if source["fine"]:
            with (ROOT / source["fine"]).open(newline="", encoding="utf-8") as handle:
                replacement.update({int(row["layer"]): float(row["flip_to_cf_rate"])
                                    for row in csv.DictReader(handle)})
        seed_result = read_json(str(Path(source["probe"]).parent / f"seed_{config['seeds'][0]}" / "summary.json"))
        chance = seed_result["per_layer"][0]["chance"]
        common = {
            "model": model, "seed": "pooled/mixed original curves",
            "probe_seeds": grid(config["seeds"]), "replacement_seeds": source["replacement_seeds"],
            "probe_precision": source["probe_precision"], "replacement_precision": "bfloat16",
            "probe_site": "marker", "edit_site": "answer_window",
            "probe_method": "raw_l1_fixed",
            "probe_configuration": config["probe_spec"] + "; raw; tol=0.001; optimizer RNG unspecified",
            "split": "paired-sample-key disjoint; prompt overlap permitted",
            "train_validation_test": f"{config['train_samples']}/0/{config['test_samples']} per seed",
            "probe_layer_grid": grid(sorted(probe)), "replacement_layer_grid": grid(sorted(replacement)),
            "readout_baseline": chance, "replacement_baseline": 0.0,
            "aggregation": "probe accuracy pooled across three seeds; replacement seeds as recorded",
            "source": ";".join(str(path) for path in (source["probe"], source["coarse"], source["fine"]) if path),
        }
        for protocol in ("original_default", "original_half_range_reanalysis"):
            threshold = (chance + 0.15
                         if protocol == "original_default" else chance + 0.5 * (max(probe.values()) - chance))
            rows.append({
                **common, "protocol": protocol,
                "criterion": "readout > chance+0.15; replacement >= 0.5*peak, peak>0.05"
                if protocol == "original_default" else "both >= baseline+0.5*(peak-baseline); replacement peak>0.05",
                "readout_threshold": threshold, "replacement_threshold": 0.5 * max(replacement.values()),
                "readout_onset": first_crossing(probe, threshold, strict=protocol == "original_default"),
                "replacement_onset": first_crossing(replacement, 0.5 * max(replacement.values()))
                if max(replacement.values()) > 0.05 else None,
            })
    return rows


def new_rows() -> list[dict]:
    rows = []
    for model, data in read_json(REPORT)["models"].items():
        settings = data["probes"]["settings"]
        for joint in data["joint_onsets"]:
            if joint["comparison"] not in ("marker_readout_answer_window_replacement", "exact_same_final_prompt_token"):
                continue
            method, seed = joint["method"], joint["seed"]
            if method not in ("scaled_l1_tuned", "scaled_l2_tuned"):
                continue
            probe = next(row for row in data["probes"]["onsets"]
                         if (row["seed"], row["position"], row["method"])
                         == (seed, joint["probe_position"], method))
            replacement = next(row for row in data["patch_onsets"]
                               if (row["seed"], row["position"]) == (seed, joint["replacement_position"]))
            sizes = data["split_sizes"][str(seed)]
            penalty = "L1/SAGA" if method == "scaled_l1_tuned" else "L2/LBFGS"
            rows.append({
                "protocol": "new_grouped_half_range", "model": model, "seed": seed,
                "probe_seeds": seed, "replacement_seeds": seed,
                "probe_precision": data["dtype"], "replacement_precision": data["dtype"],
                "probe_site": joint["probe_position"], "edit_site": joint["replacement_position"],
                "probe_method": method,
                "probe_configuration": f"{penalty}; train-only StandardScaler; validation-selected C from {settings['c_grid']}; "
                f"max_iter={settings['max_iter']}; tol={settings['tolerance']}; optimizer seed={settings['probe_seed']}",
                "split": "rule1/prequery/postquery-group disjoint; prompt-disjoint within seed",
                "train_validation_test": grid(sizes[name] for name in ("train", "val", "test")),
                "probe_layer_grid": grid(joint["probe_layers"]), "replacement_layer_grid": grid(joint["replacement_layers"]),
                "criterion": "both >= baseline+0.5*(peak-baseline); replacement peak>0.05",
                "readout_baseline": probe["primary"]["baseline"],
                "replacement_baseline": replacement["primary"]["baseline"],
                "readout_threshold": probe["primary"]["thresholds"]["0.5"],
                "replacement_threshold": replacement["primary"]["thresholds"]["0.5"],
                "readout_onset": joint["primary"]["0.5"]["readout"],
                "replacement_onset": joint["primary"]["0.5"]["replacement"],
                "aggregation": "per seed; L1 and L2 retained as separate rows",
                "source": REPORT,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "timing_protocols" / "protocol_alignment.csv")
    args = parser.parse_args()
    rows = original_rows() + new_rows()
    rows.sort(key=lambda row: (row["protocol"], row["model"],
                              row["seed"] if isinstance(row["seed"], int) else -1,
                              row["probe_site"], row["probe_method"]))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} protocol rows to {args.output}")
    for row in rows:
        print(f"{row['protocol']} {row['model']} seed={row['seed']} "
              f"{row['probe_site']}/{row['edit_site']} "
              f"{row['probe_method']} "
              f"({row['readout_onset']},{row['replacement_onset']})")


if __name__ == "__main__":
    main()
