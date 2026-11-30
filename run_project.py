"""Reproducible WikiCS benchmark for GATv2, GraphSAGE, and H2GCN."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import platform
import random
import socket
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch_geometric
import yaml

# PyG emits this optional-acceleration advisory repeatedly during GraphSAGE
# max/pool tuning. The native PyTorch fallback remains correct; hide the noise.
warnings.filterwarnings(
    "ignore",
    message=r"The usage of .* can be accelerated via the 'torch-scatter' package, but it was not found",
    category=UserWarning,
)

from src.datasets import load_dataset
from src.evaluate import compute_all_metrics
from src.models import create_model
from src.train import train
from src.utils import count_parameters, set_seed

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
PLOTS = ROOT / "results" / "plots"
MODELS = ROOT / "results" / "models" / "wikics"
MODEL_NAMES = ("gatv2", "graphsage", "h2gcn", "polynormer")
MODEL_LABELS = {
    "gatv2": "GATv2", "graphsage": "GraphSAGE", "h2gcn": "H2GCN",
    "polynormer": "Polynormer",
}


def load_config():
    with (ROOT / "configs" / "hyperparams.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def append_csv_rows(path, rows):
    """Persist completed experiment records incrementally for interrupted runs."""
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def model_kwargs(model_name, cfg, selected):
    params = dict(cfg["models"][model_name])
    params.update(selected)
    params.pop("lr", None)
    params.pop("weight_decay", None)
    if model_name == "polynormer":
        params.pop("local_epochs", None)
        params.pop("global_epochs", None)
    return params


def candidate_configs(model_name, cfg, quick, trials, seed):
    """Sample a reproducible, bounded Cartesian search space."""
    search = cfg["tuning"]["quick" if quick else "full"]
    if model_name == "polynormer":
        keys = [
            "lr", "weight_decay", "hidden_channels", "heads", "local_layers",
            "global_layers", "in_dropout", "dropout", "global_dropout", "beta",
            "local_epochs", "global_epochs",
        ]
    else:
        keys = ["lr", "weight_decay", "dropout", "hidden_channels", "normalization", "residual"]
    if model_name == "h2gcn":
        keys.remove("residual")
    model_search = search.get("model", {}).get(model_name, {})
    if model_name != "polynormer":
        keys.extend(model_search)
        keys = [key for key in keys if key in search] + list(model_search)
    else:
        keys = [key for key in keys if key in search or key in model_search]
    values = [search[key] if key in search else model_search[key] for key in keys]
    combinations = [dict(zip(keys, row)) for row in itertools.product(*values)]
    random.Random(seed).shuffle(combinations)
    safe_candidate = {key: search[key][0] for key in keys if key in search}
    if model_name == "polynormer":
        safe_candidate.update({key: model_search[key][0] for key in model_search})
    elif model_name == "gatv2":
        safe_candidate.update({"heads": model_search["heads"][0],
                               "num_layers": model_search["num_layers"][0],
                               "residual": search["residual"][0]})
    elif model_name == "graphsage":
        safe_candidate.update({"aggr": model_search["aggr"][0],
                               "num_layers": model_search["num_layers"][0],
                               "residual": search["residual"][0]})
    elif model_name == "h2gcn":
        safe_candidate["num_rounds"] = model_search["num_rounds"][0]
    combinations = [safe_candidate] + [item for item in combinations if item != safe_candidate]
    trial_limit = max(1, min(trials, len(combinations)))
    return combinations[:trial_limit], search


def describe_search(model_name, cfg, quick, selected, trials_run):
    """Describe configured coverage and whether selected values hit numeric endpoints."""
    search = cfg["tuning"]["quick" if quick else "full"]
    if model_name == "polynormer":
        keys = [
            "lr", "weight_decay", "hidden_channels", "heads", "local_layers",
            "global_layers", "in_dropout", "dropout", "global_dropout", "beta",
            "local_epochs", "global_epochs",
        ]
    else:
        keys = ["lr", "weight_decay", "dropout", "hidden_channels", "normalization", "residual"]
        if model_name == "h2gcn":
            keys.remove("residual")
    model_search = search.get("model", {}).get(model_name, {})
    if model_name != "polynormer":
        keys = [key for key in keys if key in search] + list(model_search)
    else:
        keys = [key for key in keys if key in search or key in model_search]
    grid = {key: (search[key] if key in search else model_search[key]) for key in keys}
    total_candidates = math.prod(len(values) for values in grid.values())
    boundary_hits = {}
    for key, values in grid.items():
        value = selected[key]
        numeric_values = [item for item in values if isinstance(item, (int, float)) and not isinstance(item, bool)]
        boundary_hits[key] = {
            "value": value,
            "at_tested_minimum": bool(numeric_values and value == min(numeric_values)),
            "at_tested_maximum": bool(numeric_values and value == max(numeric_values)),
            "inside_configured_grid": value in values,
        }
    return {
        "configured_candidate_count": total_candidates,
        "trials_run": trials_run,
        "search_exhaustive": trials_run == total_candidates,
        "selected_values": boundary_hits,
    }


def tune_pair(model_name, data, device, cfg, split, quick, trials):
    """Choose all model and optimizer settings on validation data only."""
    candidates, search = candidate_configs(model_name, cfg, quick, trials, 4200 + split)
    records, best_config, best_score = [], None, -1.0
    data_device = data.to(device)
    tune_seed = 42 + split

    for trial, candidate in enumerate(candidates, 1):
        set_seed(tune_seed)
        started = time.perf_counter()
        val_accuracy = float("nan")
        if model_name == "polynormer":
            print(
                f"    tuning trial {trial}/{len(candidates)} starting: {candidate}",
                flush=True,
            )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            kwargs = model_kwargs(model_name, cfg, candidate)
            model = create_model(model_name, data.num_node_features, data.num_classes, **kwargs).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=float(candidate["lr"]),
                                         weight_decay=float(candidate["weight_decay"]))
            if model_name == "polynormer":
                history = train_model_schedule(
                    model_name, model, data_device, optimizer, cfg, candidate, quick,
                    patience_override=int(search["patience"]),
                )
            else:
                history = train(model, data_device, optimizer,
                                max_epochs=int(search["epochs"]),
                                patience=int(search["patience"]), verbose=False)
            score = float(history["best_val_macro_f1"])
            val_accuracy = float(history["best_val_accuracy"])
            status, error = "ok", ""
            epochs = history["total_epochs"]
            if score > best_score:
                best_config, best_score = dict(candidate), score
        except (RuntimeError, ValueError, TypeError) as exc:
            score, status, error, epochs = float("nan"), "failed", str(exc), 0
        sync_device(device)
        trial_peak_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda" else 0.0
        )
        records.append({
            "dataset": data.dataset_name, "split": split, "model": MODEL_LABELS[model_name],
            "model_key": model_name, "trial": trial, "seed": tune_seed,
            "validation_macro_f1": score,
            "validation_accuracy_at_selected_checkpoint": val_accuracy,
            "epochs": epochs,
            "seconds": time.perf_counter() - started, "status": status,
            "peak_cuda_memory_mb": trial_peak_memory_mb,
            "error": error, "config": json.dumps(candidate, sort_keys=True),
        })
        if model_name == "polynormer":
            print(
                f"    tuning trial {trial}/{len(candidates)} {status}: "
                f"val_macro_f1={score:.4f}, epochs={epochs}, "
                f"seconds={records[-1]['seconds']:.1f}, "
                f"peak_cuda_mb={trial_peak_memory_mb:.0f}",
                flush=True,
            )
        if device.type == "cuda":
            if "optimizer" in locals():
                del optimizer
            if "model" in locals():
                del model
            if "history" in locals():
                del history
            gc.collect()
            torch.cuda.empty_cache()

    if best_config is None:
        raise RuntimeError(f"Every hyperparameter trial failed for {model_name}, split {split}")
    return best_config, best_score, records


def train_model_schedule(model_name, model, data, optimizer, cfg, selected,
                         quick, max_epochs=None, patience_override=None):
    """Train one model, or Polynormer through its local-to-global schedule."""
    if model_name != "polynormer":
        epochs = max_epochs or (30 if quick else int(cfg["global"]["max_epochs"]))
        patience = 8 if quick else int(cfg["global"]["patience"])
        return train(model, data, optimizer, max_epochs=epochs, patience=patience,
                     verbose=False)

    local_epochs = int(selected["local_epochs"])
    global_epochs = int(selected["global_epochs"])
    if max_epochs is not None:
        local_epochs = max(1, max_epochs // 2)
        global_epochs = max(1, max_epochs - local_epochs)
    patience = patience_override or (3 if quick else int(cfg["global"]["patience"]))

    model.set_global(False)
    print(f"      Polynormer local phase: up to {local_epochs} epochs", flush=True)
    local_history = train(model, data, optimizer, max_epochs=local_epochs,
                          patience=patience, verbose=True)
    print(
        f"      local phase complete: {local_history['total_epochs']} epochs, "
        f"best val Macro-F1={local_history['best_val_macro_f1']:.4f}",
        flush=True,
    )
    model.set_global(True)
    print(f"      Polynormer global phase: up to {global_epochs} epochs", flush=True)
    global_history = train(model, data, optimizer, max_epochs=global_epochs,
                           patience=patience, verbose=True)
    print(
        f"      global phase complete: {global_history['total_epochs']} epochs, "
        f"best val Macro-F1={global_history['best_val_macro_f1']:.4f}",
        flush=True,
    )

    def join(key):
        return local_history[key] + global_history[key]

    history = {
        "train_loss": join("train_loss"), "train_acc": join("train_acc"),
        "val_acc": join("val_acc"), "val_macro_f1": join("val_macro_f1"),
        "val_loss": join("val_loss"), "epoch_seconds": join("epoch_seconds"),
        "train_epoch_seconds": join("train_epoch_seconds"),
        "validation_seconds": join("validation_seconds"),
        "total_epochs": local_history["total_epochs"] + global_history["total_epochs"],
        "best_epoch": local_history["total_epochs"] + global_history["best_epoch"],
        "best_val_acc": global_history["best_val_acc"],
        "best_val_accuracy": global_history["best_val_accuracy"],
        "best_val_macro_f1": global_history["best_val_macro_f1"],
        "best_val_metric": global_history["best_val_metric"],
        "selection_metric": global_history["selection_metric"],
        "training_time": local_history["training_time"] + global_history["training_time"],
    }
    history["mean_epoch_seconds"] = float(sum(history["epoch_seconds"]) / len(history["epoch_seconds"]))
    history["mean_train_epoch_seconds"] = float(sum(history["train_epoch_seconds"]) / len(history["train_epoch_seconds"]))
    history["mean_validation_seconds"] = float(sum(history["validation_seconds"]) / len(history["validation_seconds"]))
    return history


@torch.no_grad()
def measure_inference(model, data, device, repeats=30):
    """Measure warmed-up full-graph latency distribution, excluding data transfer."""
    model.eval()
    for _ in range(3):
        model(data.x, data.edge_index)
    sync_device(device)
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        model(data.x, data.edge_index)
        sync_device(device)
        durations.append(time.perf_counter() - started)
    mean_seconds = sum(durations) / len(durations)
    sorted_durations = sorted(durations)
    p50_seconds = sorted_durations[len(sorted_durations) // 2]
    p95_index = min(len(sorted_durations) - 1, int(0.95 * (len(sorted_durations) - 1)))
    p95_seconds = sorted_durations[p95_index]
    return mean_seconds, p50_seconds, p95_seconds, data.num_nodes / mean_seconds if mean_seconds > 0 else float("inf")


def train_one(model_name, data, device, cfg, selected, split, seed, quick,
              total_splits, total_seeds, max_epochs=None, search_details=None):
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    params = model_kwargs(model_name, cfg, selected)
    model = create_model(model_name, data.num_node_features, data.num_classes, **params).to(device)
    data_device = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(selected["lr"]),
                                 weight_decay=float(selected["weight_decay"]))
    sync_device(device)
    started = time.perf_counter()
    history = train_model_schedule(
        model_name, model, data_device, optimizer, cfg, selected, quick, max_epochs,
    )
    sync_device(device)
    fit_seconds = time.perf_counter() - started

    inference_seconds, inference_p50, inference_p95, nodes_per_second = measure_inference(model, data_device, device)
    metrics = compute_all_metrics(model, data_device, data_device.test_mask)
    total_params, trainable_params = count_parameters(model)
    peak_memory_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                      if device.type == "cuda" else 0.0)

    checkpoint_path = MODELS / model_name / f"split_{split}" / f"seed_{seed}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(), "model_name": model_name,
        "dataset": data.dataset_name, "split": split, "seed": seed,
        "model_kwargs": params, "selected_config": selected,
        "best_val_accuracy": history["best_val_acc"], "best_epoch": history["best_epoch"],
        "best_val_macro_f1": history["best_val_macro_f1"],
        "selection_metric": history["selection_metric"],
    }, checkpoint_path)
    checkpoint_size_mb = checkpoint_path.stat().st_size / (1024 ** 2)
    parameter_memory_mb = sum(parameter.numel() * parameter.element_size()
                              for parameter in model.parameters()) / (1024 ** 2)

    row = {
        "dataset": data.dataset_name, "model": MODEL_LABELS[model_name],
        "model_key": model_name, "split": split, "seed": seed,
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "best_val_accuracy": history["best_val_accuracy"],
        "best_val_macro_f1": history["best_val_macro_f1"],
        "checkpoint_selection_metric": history["selection_metric"],
        "best_epoch": history["best_epoch"],
        "epochs": history["total_epochs"], "fit_seconds": fit_seconds,
        "mean_epoch_seconds": history["mean_epoch_seconds"],
        "mean_train_epoch_seconds": history["mean_train_epoch_seconds"],
        "mean_validation_seconds": history["mean_validation_seconds"],
        "time_to_best_epoch_seconds": sum(history["epoch_seconds"][:history["best_epoch"]]),
        "inference_seconds_per_full_graph": inference_seconds,
        "inference_p50_seconds": inference_p50,
        "inference_p95_seconds": inference_p95,
        "inference_nodes_per_second": nodes_per_second,
        "training_label_nodes_per_second": int(data.train_mask.sum().item()) / history["mean_train_epoch_seconds"],
        "parameters": total_params, "trainable_parameters": trainable_params,
        "parameter_memory_mb": parameter_memory_mb,
        "checkpoint_size_mb": checkpoint_size_mb,
        "peak_cuda_memory_mb": peak_memory_mb, "num_runs_per_config": 1,
        "num_seeds": 1, "batch_mode": cfg["global"].get("batch_mode", "full_batch"),
        "run_id": f"split{split}_seed{seed}", "configured_splits": total_splits,
        "configured_seeds": total_seeds, "runs_per_model": total_splits * total_seeds,
        "num_nodes": data.num_nodes, "num_edges": data.num_edges,
        "num_features": data.num_node_features, "num_classes": data.num_classes,
        "train_nodes": int(data.train_mask.sum().item()),
        "validation_nodes": int(data.val_mask.sum().item()),
        "test_nodes": int(data.test_mask.sum().item()), "inference_repeats": 30,
        "tuning_trials": int((search_details or {}).get("trials_run", 0)),
        "tuning_seconds_total": float((search_details or {}).get("tuning_seconds_total", 0.0)),
        "fanout": "not_applicable_full_batch",
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "selected_config": json.dumps(selected, sort_keys=True),
        "search_details": json.dumps(search_details or {}, sort_keys=True),
    }
    epoch_rows = [{
        "dataset": data.dataset_name, "model": MODEL_LABELS[model_name],
        "model_key": model_name, "split": split, "seed": seed,
        "epoch": epoch, "train_loss": history["train_loss"][i],
        "train_accuracy": history["train_acc"][i], "validation_loss": history["val_loss"][i],
        "validation_accuracy": history["val_acc"][i],
        "validation_macro_f1": history["val_macro_f1"][i],
        "train_seconds": history["train_epoch_seconds"][i],
        "validation_seconds": history["validation_seconds"][i],
        "epoch_seconds": history["epoch_seconds"][i],
    } for i, epoch in enumerate(range(1, history["total_epochs"] + 1))]
    return row, epoch_rows


def save_summary(per_run, suffix=""):
    summary = per_run.groupby(["dataset", "model", "model_key"], as_index=False).agg(
        runs=("seed", "count"), splits=("split", "nunique"), seeds=("seed", "nunique"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        validation_accuracy_mean=("best_val_accuracy", "mean"),
        validation_macro_f1_mean=("best_val_macro_f1", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"), fit_seconds_std=("fit_seconds", "std"),
        seconds_per_epoch_mean=("mean_epoch_seconds", "mean"),
        train_epoch_seconds_mean=("mean_train_epoch_seconds", "mean"),
        validation_seconds_mean=("mean_validation_seconds", "mean"),
        time_to_best_epoch_seconds_mean=("time_to_best_epoch_seconds", "mean"),
        inference_seconds_mean=("inference_seconds_per_full_graph", "mean"),
        inference_p50_seconds_mean=("inference_p50_seconds", "mean"),
        inference_p95_seconds_mean=("inference_p95_seconds", "mean"),
        inference_nodes_per_second_mean=("inference_nodes_per_second", "mean"),
        training_label_nodes_per_second_mean=("training_label_nodes_per_second", "mean"),
        tuning_seconds_mean=("tuning_seconds_total", "mean"),
        parameters=("parameters", "first"), peak_cuda_memory_mb_max=("peak_cuda_memory_mb", "max"),
        parameter_memory_mb=("parameter_memory_mb", "first"),
        checkpoint_size_mb_mean=("checkpoint_size_mb", "mean"),
    ).fillna(0.0)
    summary.to_csv(TABLES / f"benchmark_summary{suffix}.csv", index=False)
    return summary


def save_plot(summary, suffix=""):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for axis, mean, std, title in (
        (axes[0], "accuracy_mean", "accuracy_std", "Test accuracy"),
        (axes[1], "macro_f1_mean", "macro_f1_std", "Test macro-F1"),
    ):
        axis.bar(summary["model"], summary[mean], yerr=summary[std], capsize=4,
                 color=["#2a9d8f", "#1b4965", "#e76f51"])
        axis.set_ylim(0, 1)
        axis.set_ylabel("Score")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", rotation=15)
    fig.savefig(PLOTS / f"wikics_benchmark{suffix}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use a tiny tuning/run budget for pipeline checks.")
    parser.add_argument("--model", choices=("all", *MODEL_NAMES), default="all",
                        help="Run one GNN or all three (default: all).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override training seeds.")
    parser.add_argument("--splits", type=int, nargs="+", default=None, help="Official WikiCS split indices (0-19).")
    parser.add_argument("--tune-trials", type=int, default=None, help="Sampled validation trials per model/split.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override final-fit epoch ceiling.")
    parser.add_argument("--skip-tuning", action="store_true", help="Use configured defaults; for debugging only.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    cfg = load_config()
    selected_models = MODEL_NAMES if args.model == "all" else (args.model,)
    suffix = "" if args.model == "all" else f"_{args.model}"
    per_run_path = TABLES / f"benchmark_per_seed{suffix}.csv"
    tuning_path = TABLES / f"tuning_trials{suffix}.csv"
    history_path = TABLES / f"training_history{suffix}.csv"
    seeds = args.seeds if args.seeds is not None else ([42] if args.quick else cfg["global"]["seeds"])
    splits = args.splits if args.splits is not None else ([0] if args.quick else cfg["global"]["splits"])
    if not seeds or not splits or any(split < 0 or split > 19 for split in splits):
        parser.error("provide at least one seed and valid WikiCS split indices from 0 to 19")
    if args.tune_trials is not None and args.tune_trials < 1:
        parser.error("--tune-trials must be at least 1")
    if args.max_epochs is not None and args.max_epochs < 1:
        parser.error("--max-epochs must be at least 1")
    if len(set(splits)) != len(splits):
        parser.error("split indices must be unique")
    device_name = args.device or cfg["global"].get("device", "auto")
    device = torch.device("cuda" if device_name == "cuda" or (device_name == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    for directory in (TABLES, PLOTS, MODELS):
        directory.mkdir(parents=True, exist_ok=True)
    # Start clean; completed rows are then persisted continuously during this invocation.
    for path in (per_run_path, tuning_path, history_path):
        if path.exists():
            path.unlink()

    run_started = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    tuning_rows, run_rows, epoch_rows, selections = [], [], [], {}
    for split in splits:
        data = load_dataset("wikics", root=str(ROOT / "data"), split_index=split)
        print(f"\nWikiCS split {split}: {data.num_nodes:,} nodes, {data.num_edges:,} directed edge entries; device={device}")
        for model_name in selected_models:
            if args.skip_tuning:
                selected = {k: v for k, v in cfg["models"][model_name].items()
                            if k not in ("lr", "weight_decay")}
                selected["lr"] = float(cfg["models"][model_name].get("lr", 0.005))
                selected["weight_decay"] = float(cfg["models"][model_name].get("weight_decay", 5e-4))
                val_score, trial_rows = None, []
            else:
                mode = "quick" if args.quick else "full"
                trial_count = args.tune_trials or int(cfg["tuning"][mode]["trials"])
                selected, val_score, trial_rows = tune_pair(
                    model_name, data, device, cfg, split, args.quick, trial_count,
                )
            tuning_rows.extend(trial_rows)
            append_csv_rows(tuning_path, trial_rows)
            search_info = describe_search(model_name, cfg, args.quick, selected, len(trial_rows))
            search_info["tuning_seconds_total"] = sum(row["seconds"] for row in trial_rows)
            selections[f"{split}:{model_name}"] = {
                "selected_config": selected, "best_validation_macro_f1": val_score,
                "search_details": search_info,
                "trials": len(trial_rows),
            }
            score_display = f"{val_score:.4f}" if val_score is not None else "not tuned"
            print(f"  {MODEL_LABELS[model_name]} selected val macro-F1={score_display}; {selected}")
            for seed in seeds:
                result, epochs = train_one(model_name, data, device, cfg, selected,
                                          split, seed, args.quick, len(splits), len(seeds),
                                          args.max_epochs, search_info)
                run_rows.append(result)
                epoch_rows.extend(epochs)
                append_csv_rows(per_run_path, [result])
                append_csv_rows(history_path, epochs)
                print(f"    seed={seed}: test macro-F1={result['macro_f1']:.4f} acc={result['accuracy']:.4f}; "
                      f"fit={result['fit_seconds']:.1f}s, infer={result['inference_seconds_per_full_graph']:.4f}s")

    per_run = pd.DataFrame(run_rows)
    summary = save_summary(per_run, suffix)
    save_plot(summary, suffix)
    manifest = {
        "dataset": "WikiCS", "quick": args.quick, "device": str(device),
        "started_utc": run_started_utc,
        "total_wall_seconds": time.perf_counter() - run_started,
        "python_version": sys.version,
        "platform": platform.platform(), "hostname": socket.gethostname(),
        "torch_version": torch.__version__, "torch_geometric_version": torch_geometric.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "splits": splits, "seeds": seeds, "num_final_runs": len(run_rows),
        "final_max_epochs": args.max_epochs or (30 if args.quick else int(cfg["global"]["max_epochs"])),
        "final_patience": 8 if args.quick else int(cfg["global"]["patience"]),
        "tuning_trials_per_model_split": 0 if args.skip_tuning else (
            args.tune_trials or int(cfg["tuning"]["quick" if args.quick else "full"]["trials"])
        ),
        "tuning_max_epochs": int(cfg["tuning"]["quick" if args.quick else "full"]["epochs"]),
        "tuning_patience": int(cfg["tuning"]["quick" if args.quick else "full"]["patience"]),
        "models": list(selected_models), "model_selection": args.model,
        "batch_mode": "full_batch",
        "fanout": "not used: full-batch transductive training; all 1-hop neighbors are aggregated",
        "primary_metric": "macro_f1",
        "tuning_metric": "validation macro_f1",
        "reported_metrics": ["macro_f1", "accuracy"],
        "test_used_for_selection": False,
        "validation_tuning": selections,
    }
    (TABLES / f"experiment_manifest{suffix}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nSaved {len(run_rows)} final runs, {len(tuning_rows)} tuning trials, and {len(epoch_rows)} epoch records.")
    print(f"Summary: {TABLES / f'benchmark_summary{suffix}.csv'}")


if __name__ == "__main__":
    main()
