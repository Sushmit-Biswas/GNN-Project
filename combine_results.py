"""Combine completed per-model WikiCS benchmark artifacts without overwriting them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MODEL_NAMES = ("gatv2", "graphsage", "h2gcn", "polynormer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="Results directory containing tables/ and plots/.")
    args = parser.parse_args()
    tables = args.results / "tables"
    combined_rows = []
    combined_summaries = []
    manifests = {}

    for model_name in MODEL_NAMES:
        per_seed_path = tables / f"benchmark_per_seed_{model_name}.csv"
        summary_path = tables / f"benchmark_summary_{model_name}.csv"
        manifest_path = tables / f"experiment_manifest_{model_name}.json"
        missing = [str(path) for path in (per_seed_path, summary_path, manifest_path) if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing {model_name} artifacts: {', '.join(missing)}")

        per_seed = pd.read_csv(per_seed_path)
        summary = pd.read_csv(summary_path)
        if len(per_seed) != 100:
            raise ValueError(f"{model_name} has {len(per_seed)} final rows; expected 100 (20 splits x 5 seeds)")
        if per_seed["split"].nunique() != 20 or per_seed["seed"].nunique() != 5:
            raise ValueError(f"{model_name} does not contain 20 splits and 5 seeds")
        if per_seed[["accuracy", "macro_f1"]].isna().any().any():
            raise ValueError(f"{model_name} contains missing Accuracy or Macro-F1 values")

        combined_rows.append(per_seed)
        combined_summaries.append(summary)
        manifests[model_name] = json.loads(manifest_path.read_text(encoding="utf-8"))

    combined = pd.concat(combined_rows, ignore_index=True)
    combined_summary = pd.concat(combined_summaries, ignore_index=True)
    combined.to_csv(tables / "benchmark_all_models_per_seed.csv", index=False)
    combined_summary.to_csv(tables / "benchmark_all_models_summary.csv", index=False)
    (tables / "experiment_manifest_all_models.json").write_text(
        json.dumps({"models": list(MODEL_NAMES), "source_manifests": manifests}, indent=2),
        encoding="utf-8",
    )

    report = combined.groupby(["model", "model_key"], as_index=False).agg(
        runs=("seed", "count"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        fit_seconds_mean=("fit_seconds", "mean"),
        seconds_per_epoch_mean=("mean_epoch_seconds", "mean"),
        inference_seconds_mean=("inference_seconds_per_full_graph", "mean"),
        inference_p50_seconds_mean=("inference_p50_seconds", "mean"),
        inference_p95_seconds_mean=("inference_p95_seconds", "mean"),
        inference_nodes_per_second_mean=("inference_nodes_per_second", "mean"),
        parameters=("parameters", "first"),
        parameter_memory_mb=("parameter_memory_mb", "first"),
        checkpoint_size_mb_mean=("checkpoint_size_mb", "mean"),
        peak_cuda_memory_mb_max=("peak_cuda_memory_mb", "max"),
    ).fillna(0.0)
    report.to_csv(tables / "model_comparison.csv", index=False)

    print("Verified 100 final rows for each model: 20 splits x 5 seeds.")
    print(report.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nWrote combined artifacts to {tables}")


if __name__ == "__main__":
    main()
