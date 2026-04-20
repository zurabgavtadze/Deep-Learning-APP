"""Basic tests for the Part 4 multi-task MLP assignment."""

import pandas as pd
import torch
from pathlib import Path

from src.data import get_k_fold_split, make_dataloader, preprocess_house_price_data
from src.experiments import run_k_fold_experiment
from src.model import MultiTaskMLPRegressor
from src.train import get_loss_fn, train_model
from src.utils import get_device, set_seed


def _build_toy_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.DataFrame(
        {
            "Id": [1, 2, 3, 4],
            "GrLivArea": [1200.0, 1500.0, 1800.0, 1600.0],
            "LotArea": [5000.0, 6200.0, 7100.0, 6800.0],
            "Neighborhood": ["A", "B", "A", None],
            "YearBuilt": [2000, 1995, 2010, 2005],
            "SalePrice": [200000.0, 220000.0, 260000.0, 240000.0],
        }
    )
    test_df = pd.DataFrame(
        {
            "Id": [5, 6],
            "GrLivArea": [1400.0, 1700.0],
            "LotArea": [5600.0, 7300.0],
            "Neighborhood": ["B", "C"],
            "YearBuilt": [2001, 2008],
        }
    )
    return train_df, test_df


def _build_synthetic_regression_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [2.0, 1.0, 0.5],
            [3.0, 1.5, 1.0],
            [4.0, 2.0, 1.5],
            [5.0, 2.5, 2.0],
        ],
        dtype=torch.float32,
    )
    sale_prices = torch.tensor(
        [[200000.0], [210000.0], [230000.0], [250000.0], [270000.0], [290000.0]],
        dtype=torch.float32,
    )
    lot_areas = torch.tensor(
        [[5000.0], [5200.0], [5800.0], [6100.0], [6500.0], [7000.0]],
        dtype=torch.float32,
    )
    log_targets = torch.cat([torch.log(sale_prices), torch.log(lot_areas)], dim=1)
    return features, log_targets


def test_preprocess_house_price_data_returns_numeric_tensors() -> None:
    train_df, test_df = _build_toy_frames()
    train_features, train_labels, test_features, columns = preprocess_house_price_data(
        train_df, test_df
    )

    assert train_features.shape[0] == len(train_df)
    assert test_features.shape[0] == len(test_df)
    assert train_labels.shape == (len(train_df), 2)
    assert train_features.dtype == torch.float32
    assert test_features.dtype == torch.float32
    assert "Neighborhood_A" in columns
    assert "LotArea" not in columns


def test_model_output_shape() -> None:
    model = MultiTaskMLPRegressor(input_dim=5)
    dummy_batch = torch.randn(4, 5)
    predictions = model(dummy_batch)
    assert predictions.shape == (4, 2)


def test_supported_losses_return_finite_values() -> None:
    predictions = torch.randn(4, 2)
    labels = torch.randn(4, 2)
    for loss_name in ["mse", "l1", "smooth_l1"]:
        loss = get_loss_fn(loss_name)(predictions, labels)
        assert torch.isfinite(loss).item()


def test_optimizer_step_changes_parameters() -> None:
    set_seed(42)
    device = get_device()
    model = MultiTaskMLPRegressor(input_dim=3).to(device)
    loss_fn = get_loss_fn("mse")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    features = torch.randn(8, 3, device=device)
    labels = torch.randn(8, 2, device=device)

    before = next(model.parameters()).detach().clone()
    predictions = model(features)
    price_loss = loss_fn(predictions[:, :1], labels[:, :1])
    lot_area_loss = loss_fn(predictions[:, 1:], labels[:, 1:])
    loss = price_loss + lot_area_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    after = next(model.parameters()).detach().clone()

    assert not torch.allclose(before, after)


def test_train_model_returns_numeric_metrics() -> None:
    set_seed(42)
    device = get_device()
    features, labels = _build_synthetic_regression_tensors()
    train_x, train_y, val_x, val_y = get_k_fold_split(2, 0, features, labels)
    train_loader = make_dataloader(train_x, train_y, batch_size=2, shuffle=True)
    model = MultiTaskMLPRegressor(input_dim=features.shape[1]).to(device)
    checkpoint_path = Path("tests/tmp_best_model.pt")

    history = train_model(
        model=model,
        train_loader=train_loader,
        train_features=train_x,
        train_labels=train_y,
        val_features=val_x,
        val_labels=val_y,
        learning_rate=0.01,
        weight_decay=0.0,
        epochs=2,
        device=device,
        loss_name="mse",
        early_stopping_patience=2,
        checkpoint_path=str(checkpoint_path),
    )

    assert len(history["train_objective"]) == 2
    assert len(history["train_price_loss"]) == 2
    assert len(history["train_lot_area_loss"]) == 2
    assert len(history["train_mse"]) == 2
    assert len(history["val_mse"]) == 2
    assert len(history["train_price_mse"]) == 2
    assert len(history["train_lot_area_mse"]) == 2
    assert len(history["val_price_mse"]) == 2
    assert len(history["val_lot_area_mse"]) == 2
    assert len(history["train_rmse"]) == 2
    assert len(history["val_rmse"]) == 2
    assert len(history["train_price_rmse"]) == 2
    assert len(history["train_lot_area_rmse"]) == 2
    assert len(history["val_price_rmse"]) == 2
    assert len(history["val_lot_area_rmse"]) == 2
    assert isinstance(history["val_rmse"][0], float)
    assert checkpoint_path.exists()
    checkpoint_path.unlink()


def test_k_fold_experiment_runner_structure() -> None:
    set_seed(42)
    device = get_device()
    features, labels = _build_synthetic_regression_tensors()
    result = run_k_fold_experiment(
        train_features=features,
        train_labels=labels,
        batch_size=2,
        learning_rate=0.01,
        epochs=2,
        device=device,
        hidden_dims=(8,),
        dropout_prob=0.0,
        loss_name="mse",
        k_folds=2,
    )

    assert "avg_best_val_rmse" in result
    assert "avg_best_val_mse" in result
    assert "history" in result
    assert "fold_results" in result
    assert len(result["fold_results"]) == 2
    assert isinstance(result["avg_best_val_rmse"], float)
