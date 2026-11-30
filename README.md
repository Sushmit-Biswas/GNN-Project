# WikiCS Node Classification Study

This project compares **GATv2**, **GraphSAGE**, **H2GCN**, and **Polynormer** for semi-supervised node classification on the WikiCS graph. WikiCS contains Wikipedia Computer Science articles as nodes, hyperlinks as undirected edges, 300-dimensional article features, and 10 topic labels.

The current benchmark is **WikiCS only**. Older notebooks mention Amazon Computers and Roman-empire; they are legacy and are not run by the benchmark command. The primary results are produced by `run_project.py`.

## Reproducible benchmark

The full configured study tunes each model separately on each of WikiCS's 20 official train/validation splits, then evaluates the selected configuration using five initialization seeds on the fixed test set. This is up to 400 final fits plus tuning trials and may take a long time. Use a smaller split subset for development, but use all official splits and report any budget reductions in the presentation.

Run the full configured study:

```bash
python run_project.py --device cpu
```

Example development run:

```bash
python run_project.py --quick --splits 0 --seeds 42 --device cpu
```

Run only one GNN at a time (the same `--model` option works with `--quick`, `--splits`, `--seeds`, and other flags):

```bash
python run_project.py --model gatv2 --device cpu
python run_project.py --model graphsage --device cpu
python run_project.py --model h2gcn --device cpu
python run_project.py --model polynormer --device cpu
```

The default `--model all` runs all four models together. Single-model runs write model-suffixed tables, manifests, and plots (for example `benchmark_summary_graphsage.csv`) so they do not overwrite another model's run. Running `--model all` creates the unsuffixed combined artifacts.

After all four model runs finish, do not replace the `results` folder. Each run is stored separately in `results/tables/` with model suffixes. Back up that folder, then combine and verify the results with:

```bash
python combine_results.py --results results
```

This verifies 100 final rows per model (20 splits x 5 seeds), checks that Accuracy and Macro-F1 are present, and writes new files only: `benchmark_all_models_per_seed.csv`, `benchmark_all_models_summary.csv`, `model_comparison.csv`, and `experiment_manifest_all_models.json`.

Useful options include `--splits 0 1 2`, `--seeds 42 123`, `--tune-trials 12`, `--max-epochs 300`, and `--skip-tuning`. Skipping tuning is for debugging only, not for the reported comparison. `--quick` is a pipeline smoke test, not a final result.

## Tuning protocol

- **Primary metric: Macro-F1.** Each class contributes equally, so large classes cannot dominate the model-selection score. The best checkpoint and hyperparameter trial are selected by validation Macro-F1. Accuracy is the only secondary predictive metric. Test labels are evaluated only after selection.
- A reproducible sampled search covers learning rate, weight decay, dropout, hidden width, normalization, residual choice, and model-specific choices. GraphSAGE additionally searches neighborhood aggregator (`mean`, `max`, `pool`, `lstm`) and depth. GATv2 searches attention heads and depth; H2GCN searches propagation rounds.
- The search is bounded by the `trials`, `epochs`, and `patience` fields in `configs/hyperparams.yaml`; use `--tune-trials` to set the budget explicitly. Trial configurations, validation scores, errors, and elapsed time are saved.
- GraphSAGE's original work introduces neighborhood sampling, but the three models are compared here in **transductive full-batch mode** on the same fixed graph. Every node aggregates all available neighbors at each layer. Fanout is therefore not set: fanout is a sampled-minibatch parameter and adding it would change the training protocol and require sampling dependencies. The benchmark records this choice explicitly rather than calling full-batch execution sampled GraphSAGE.
- LayerNorm, BatchNorm, and no normalization are tunable where supported. Residual connections are tunable for GATv2 and GraphSAGE; H2GCN keeps the ego/neighbor separation of its design.

### Search space and training mode

| Setting | Values tried |
| --- | --- |
| Learning rate | 0.001, 0.003, 0.01 |
| Weight decay | 0, 0.0005, 0.001 |
| Dropout | 0.3, 0.5, 0.7 |
| Hidden width | 16, 32, 64 |
| Normalization | LayerNorm, BatchNorm, or none |
| Residual connections | On/off for GATv2 and GraphSAGE; not applied to H2GCN |
| GATv2-specific | 1/2/4 heads; 2 layers |
| GraphSAGE-specific | mean/max/pool aggregator; 2/3 layers |
| H2GCN-specific | 1/2 propagation rounds |
| Polynormer-specific | 1/2/4 heads; 2/3/5 local layers; 1/2 global layers; beta and separate local/global epoch budgets |

The search always tries a small baseline first (hidden width 16; one GATv2 head; mean GraphSAGE; one H2GCN round; small Polynormer local/global budgets in quick mode). This limits the chance that the first candidate exhausts a Colab GPU. Only 24 candidates are sampled per split by default.

**BatchNorm is a normalization layer, not a mini-batch setting.** BatchNorm computes statistics over the node dimension in each full-graph forward pass. Training itself is full-batch: each optimizer step uses the full graph for message passing, with loss computed only on training nodes. No sampled mini-batches or neighbor fanouts are used. In each model, dropout is applied at the configured rate to hidden activations; GATv2 also uses that rate for attention dropout. Final model selection is based on validation Macro-F1.

The runner records whether each selected numeric value is at the minimum or maximum tested value, whether it belongs to the configured grid, the total number of possible grid combinations, and whether every combination was evaluated. The full search is sampled (24 trials), not exhaustive; a boundary hit is a warning that the best value may lie beyond the tested range, not proof that the real optimum is outside it. A selected value is guaranteed to be in the configured candidate grid, but no finite search establishes the global optimum. Expand that parameter's range and rerun if a strong result repeatedly hits an endpoint.

GraphSAGE's 2017 paper predates WikiCS and does not provide a WikiCS-specific best configuration. We use its mean-neighbor aggregation as a baseline candidate and tune the available settings on WikiCS validation data rather than presenting a paper's unrelated configuration as a known optimum.

### Polynormer

Polynormer follows the official local-to-global design from Deng, Yue, and Zhang (ICLR 2024). It first trains local GAT-based equivariant layers, then enables kernelized global attention in a second phase. The global attention uses the linear kernel trick and does not construct an $N \times N$ attention matrix. Its separate run artifacts use the `_polynormer` suffix. The implementation is full-batch for WikiCS, while the official repository uses mini-batches only for its very large OGB experiments.

## Metrics and efficiency measures

- **Predictive metrics only:** Macro-F1 (primary; used for validation tuning/checkpoint selection) and Accuracy (secondary).
- **Training cost:** total fit seconds, seconds per epoch, separate training and validation time per epoch, and elapsed time to the best epoch.
- **Inference speed:** average, median (p50), and p95 full-graph forward latency over 30 warmed-up repeats, plus nodes processed per second.
- **Model/memory size:** total and trainable parameter counts, estimated parameter storage, checkpoint file size, and peak CUDA allocated memory for each tuning trial and final fit when using a GPU.
- **Experiment cost/context:** tuning seconds and number of trials, epochs run, split/seed IDs, and total wall time in the manifest.

Accuracy is easy to interpret but can look deceptively good when common classes dominate. Macro-F1 is therefore primary for the imbalanced multiclass comparison; Accuracy remains the only secondary predictive metric in the benchmark tables.

The repository's H2GCN is an H2GCN-inspired lightweight full-batch variant rather than a bit-for-bit implementation of the paper's disjoint higher-order adjacency preprocessing. This implementation detail should be stated when interpreting results.

## Recorded outputs

- `results/tables/benchmark_per_seed*.csv`: one final row per model/split/seed, with Accuracy and Macro-F1 plus best epoch, training/inference timings, throughput, parameter and checkpoint sizes, CUDA peak memory, search-boundary analysis, and selected configuration.
- `results/tables/benchmark_summary*.csv`: mean and standard deviation across final split/seed runs, with counts of runs, splits, and seeds.
- `results/tables/tuning_trials*.csv`: each sampled candidate, validation score, seed, epoch count, elapsed time, and failure details if any.
- `results/tables/training_history*.csv`: per-epoch losses, train/validation accuracy, and train/validation/total seconds.
- `results/tables/experiment_manifest*.json`: splits, seeds, device, model list, batching choice, primary metric, tuning settings, search sizes, range-endpoint indicators, and run count.
- `results/models/wikics/`: best-validation checkpoints, one for each split/seed/model.
- `results/plots/wikics_benchmark*.png`: test Accuracy and Macro-F1 comparison.

Inference latency is measured over 30 warmed-up full-graph forward passes on the selected device and excludes data transfer. CPU tensor memory is not separately profiled; CUDA peak allocated memory is recorded when applicable. Timings depend on hardware, drivers, and software versions.

PyG may warn that max aggregation can be accelerated by the optional `torch-scatter` package. GraphSAGE max/pool aggregation still works through PyTorch's fallback; the runner suppresses this repeated performance advisory so it does not flood Colab output. It does not suppress runtime errors or change model results.

## Models and references

- **GATv2**: dynamic attention; Brody et al., “How Attentive are Graph Attention Networks?” (ICLR 2022).
- **GraphSAGE**: inductive neighborhood aggregation; Hamilton et al., “Inductive Representation Learning on Large Graphs” (NeurIPS 2017).
- **H2GCN**: ego/neighbor separation and higher-order neighborhoods; Zhu et al., “Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs” (NeurIPS 2020).
- **Polynormer**: polynomial-expressive local-to-global graph transformer with linear attention; Deng et al., “Polynormer: Polynomial-Expressive Graph Transformer in Linear Time” (ICLR 2024).

## Environment and tests

Install dependencies from `requirements.txt`, then run `pytest -q` for the pipeline tests. WikiCS is loaded through PyTorch Geometric and its 20 official train/validation splits; the test mask is shared. The data directory may be populated on the first dataset load if the download is available.

## Google Colab

The runner works in Colab, but there is no dedicated notebook wrapper. In Colab, select **Runtime → Change runtime type → GPU**, make the project folder available under Google Drive (or upload/unzip the project), and run:

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/Project-2026
!pip install -r requirements-colab.txt
```

`requirements-colab.txt` deliberately leaves Colab's preinstalled PyTorch/CUDA build alone and avoids optional PyG C++ extensions that often require version-specific wheels. To use the current Polynormer implementation, replace the entire Drive project folder with this current Project-2026 folder, or upload the changed files `src/polynormer.py`, `src/models.py`, `run_project.py`, `configs/hyperparams.yaml`, `combine_results.py`, and `test_pipeline.py`. Do not delete the completed `results` folder unless you have backed it up; Polynormer writes separate files and checkpoints.

First smoke-test one model/split/seed:

```python
!python run_project.py --quick --model graphsage --splits 0 --seeds 42 --device cuda
```

For Polynormer specifically:

```python
!python run_project.py --quick --model polynormer --splits 0 --seeds 42 --device cuda
```

After the smoke test succeeds, run its full benchmark:

```python
!python run_project.py --model polynormer --device cuda
```

This produces `benchmark_summary_polynormer.csv`, `benchmark_per_seed_polynormer.csv`, `tuning_trials_polynormer.csv`, `training_history_polynormer.csv`, `experiment_manifest_polynormer.json`, `wikics_benchmark_polynormer.png`, and 100 Polynormer checkpoints under `results/models/wikics/polynormer/`.

Then run the desired full model command without `--quick`, for example `!python run_project.py --model graphsage --device cuda`. The default full study is very large (20 official splits, 5 seeds, and up to 24 tuning trials per model/split); consider running one model at a time and allow for Colab session limits. Completed per-run CSV rows and checkpoints are saved incrementally, but the runner does **not** resume an interrupted sweep: a rerun of the same model selection starts that model's CSV artifacts fresh. Keep the project/results on mounted Drive if they must survive a runtime reset. WikiCS will download automatically if it is not already in `data/WikiCS` and the runtime has network access.
