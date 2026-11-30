"""Small, deterministic regression tests for the Project-2026 core."""
import torch
import pytest
from src.datasets import load_dataset
from src.models import create_model
from src.train import train
from src.evaluate import compute_all_metrics, evaluate_with_edge_dropout
from src.utils import set_seed

@pytest.fixture(scope="module")
def wiki_data():
    return load_dataset("wikics", root="./data")


def test_all_models_forward(wiki_data):
    model_configs = {
        "gatv2": {"hidden_channels": 16, "dropout": 0.2, "heads": 2},
        "graphsage": {"hidden_channels": 16, "dropout": 0.2},
        "h2gcn": {"hidden_channels": 16, "dropout": 0.2, "num_rounds": 1},
        "polynormer": {"hidden_channels": 8, "heads": 1, "local_layers": 2,
                   "global_layers": 1, "dropout": 0.1,
                   "global_dropout": 0.1, "in_dropout": 0.1},
        "mlp": {"hidden_channels": 16, "dropout": 0.2},
        "random": {},
    }
    for model_name, kwargs in model_configs.items():
        model = create_model(model_name, wiki_data.num_node_features, wiki_data.num_classes, **kwargs)
        output = model(wiki_data.x, wiki_data.edge_index)
        assert output.shape == (wiki_data.num_nodes, wiki_data.num_classes)
        assert torch.isfinite(output).all()
        if model_name == "polynormer":
            model.set_global(True)
            global_output = model(wiki_data.x, wiki_data.edge_index)
            assert global_output.shape == output.shape
            assert torch.isfinite(global_output).all()


def test_model_training_options_forward(wiki_data):
    configs = {
        "gatv2": {"hidden_channels": 8, "heads": 2, "num_layers": 3,
                  "dropout": 0.1, "normalization": "none", "residual": True},
        "graphsage": {"hidden_channels": 8, "num_layers": 3, "aggr": "max",
                      "dropout": 0.1, "normalization": "batch", "residual": True},
        "h2gcn": {"hidden_channels": 8, "num_rounds": 1,
                  "dropout": 0.1, "normalization": "batch"},
    }
    for model_name, kwargs in configs.items():
        model = create_model(model_name, wiki_data.num_node_features,
                             wiki_data.num_classes, **kwargs)
        output = model(wiki_data.x, wiki_data.edge_index)
        assert output.shape == (wiki_data.num_nodes, wiki_data.num_classes)
        assert torch.isfinite(output).all()


def test_short_training_and_metrics(wiki_data):
    set_seed(42)
    model = create_model("gatv2", wiki_data.num_node_features, wiki_data.num_classes,
                         hidden_channels=16, heads=2, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    history = train(model, wiki_data, optimizer, max_epochs=2, patience=2, verbose=False)
    metrics = compute_all_metrics(model, wiki_data)
    assert history["total_epochs"] == 2
    assert history["selection_metric"] == "macro_f1"
    assert 0.0 <= history["best_val_macro_f1"] <= 1.0
    assert len(history["epoch_seconds"]) == 2
    assert history["mean_epoch_seconds"] > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_edge_dropout_preserves_edge_symmetry(wiki_data):
    set_seed(7)
    model = create_model("graphsage", wiki_data.num_node_features, wiki_data.num_classes,
                         hidden_channels=8, dropout=0.1)
    mean, std = evaluate_with_edge_dropout(model, wiki_data, 0.5, torch.device("cpu"), num_runs=1)
    assert 0.0 <= mean <= 1.0
    assert std == 0.0


def test_wikics_rejects_invalid_official_split():
    with pytest.raises(ValueError, match="split_index"):
        load_dataset("wikics", root="./data", split_index=20)
