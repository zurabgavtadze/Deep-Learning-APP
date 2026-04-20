"""Experiment runners for the Part 4 multi-task house-price assignment."""

from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Dict, List, Sequence

import pandas as pd
import torch

from src.data import get_house_price_tensors, get_k_fold_split, make_dataloader
from src.model import MultiTaskMLPRegressor
from src.train import train_model


DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_K_FOLDS = 5


def _build_model(
    input_dim: int,
    device: torch.device,
    hidden_dims: Sequence[int] = (128,),
    dropout_prob: float = 0.0,
) -> MultiTaskMLPRegressor:
    """Create one multi-task MLP regressor for a single run."""
    return MultiTaskMLPRegressor(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout_prob=dropout_prob,
    ).to(device)


def _average_history(histories: List[Dict[str, List[float]]]) -> Dict[str, List[float]]:
    """Average histories across folds epoch by epoch.

    Early stopping can make fold histories different lengths, so average only
    over folds that have a value for a given epoch.
    """
    keys = histories[0].keys()
    averaged: Dict[str, List[float]] = {}
    for key in keys:
        max_length = max(len(history[key]) for history in histories)
        averaged[key] = []
        for epoch_index in range(max_length):
            epoch_values = [
                history[key][epoch_index]
                for history in histories
                if epoch_index < len(history[key])
            ]
            averaged[key].append(float(mean(epoch_values)))
    return averaged


def run_k_fold_experiment(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    hidden_dims: Sequence[int] = (128,),
    dropout_prob: float = 0.0,
    loss_name: str = "mse",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    k_folds: int = DEFAULT_K_FOLDS,
    early_stopping_patience: int = 2,
    checkpoint_dir: str = "checkpoints",
) -> Dict:
    """Run one K-fold experiment configuration and summarize it."""
    fold_results: List[Dict] = []
    histories: List[Dict[str, List[float]]] = []
    start_time = perf_counter()

    for fold_index in range(k_folds):
        train_x, train_y, val_x, val_y = get_k_fold_split(
            k=k_folds,
            fold_index=fold_index,
            features=train_features,
            labels=train_labels,
        )
        train_loader = make_dataloader(train_x, train_y, batch_size=batch_size, shuffle=True)
        model = _build_model(
            input_dim=train_features.shape[1],
            device=device,
            hidden_dims=hidden_dims,
            dropout_prob=dropout_prob,
        )
        history = train_model(
            model=model,
            train_loader=train_loader,
            train_features=train_x,
            train_labels=train_y,
            val_features=val_x,
            val_labels=val_y,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            epochs=epochs,
            device=device,
            loss_name=loss_name,
            early_stopping_patience=early_stopping_patience,
            checkpoint_path=str(
                Path(checkpoint_dir) / f"best_model_fold_{fold_index}.pt"
            ),
        )
        fold_results.append(
            {
                "fold_index": fold_index,
                "best_val_rmse": float(min(history["val_rmse"])),
                "best_val_mse": float(min(history["val_mse"])),
                "history": history,
            }
        )
        histories.append(history)

    return {
        "avg_best_val_rmse": float(mean(result["best_val_rmse"] for result in fold_results)),
        "avg_best_val_mse": float(mean(result["best_val_mse"] for result in fold_results)),
        "history": _average_history(histories),
        "fold_results": fold_results,
        "training_time_sec": float(perf_counter() - start_time),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "hidden_dims": list(hidden_dims),
        "dropout_prob": float(dropout_prob),
        "loss_name": loss_name,
        "weight_decay": float(weight_decay),
        "k_folds": k_folds,
    }


def run_loss_function_experiments(
    loss_names: Sequence[str],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    hidden_dims: Sequence[int] = (128,),
    dropout_prob: float = 0.0,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    k_folds: int = DEFAULT_K_FOLDS,
    early_stopping_patience: int = 2,
    checkpoint_dir: str = "checkpoints/loss_fn",
) -> List[Dict]:
    """Compare training losses while always evaluating by validation RMSE."""
    if not loss_names:
        raise ValueError("loss_names must not be empty")

    results: List[Dict] = []
    for loss_name in loss_names:
        print(f"\n[Loss Function Experiment] loss={loss_name}")
        result = run_k_fold_experiment(
            train_features=train_features,
            train_labels=train_labels,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            hidden_dims=hidden_dims,
            dropout_prob=dropout_prob,
            loss_name=loss_name,
            weight_decay=weight_decay,
            k_folds=k_folds,
            early_stopping_patience=early_stopping_patience,
            checkpoint_dir=str(Path(checkpoint_dir) / loss_name),
        )
        results.append(result)
    return results


def run_learning_rate_experiments(
    learning_rates: Sequence[float],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    batch_size: int,
    epochs: int,
    device: torch.device,
    hidden_dims: Sequence[int] = (128,),
    dropout_prob: float = 0.0,
    loss_name: str = "mse",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    k_folds: int = DEFAULT_K_FOLDS,
    early_stopping_patience: int = 2,
    checkpoint_dir: str = "checkpoints/learning_rate",
) -> List[Dict]:
    """Compare learning rates with K-fold validation."""
    if not learning_rates:
        raise ValueError("learning_rates must not be empty")

    results: List[Dict] = []
    for learning_rate in learning_rates:
        print(f"\n[Learning Rate Experiment] lr={learning_rate}")
        result = run_k_fold_experiment(
            train_features=train_features,
            train_labels=train_labels,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            hidden_dims=hidden_dims,
            dropout_prob=dropout_prob,
            loss_name=loss_name,
            weight_decay=weight_decay,
            k_folds=k_folds,
            early_stopping_patience=early_stopping_patience,
            checkpoint_dir=str(Path(checkpoint_dir) / f"lr_{learning_rate}"),
        )
        results.append(result)
    return results


def run_batch_size_experiments(
    batch_sizes: Sequence[int],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    hidden_dims: Sequence[int] = (128,),
    dropout_prob: float = 0.0,
    loss_name: str = "mse",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    k_folds: int = DEFAULT_K_FOLDS,
    early_stopping_patience: int = 2,
    checkpoint_dir: str = "checkpoints/batch_size",
) -> List[Dict]:
    """Compare batch sizes with K-fold validation."""
    if not batch_sizes:
        raise ValueError("batch_sizes must not be empty")

    results: List[Dict] = []
    for batch_size in batch_sizes:
        print(f"\n[Batch Size Experiment] batch_size={batch_size}")
        result = run_k_fold_experiment(
            train_features=train_features,
            train_labels=train_labels,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            hidden_dims=hidden_dims,
            dropout_prob=dropout_prob,
            loss_name=loss_name,
            weight_decay=weight_decay,
            k_folds=k_folds,
            early_stopping_patience=early_stopping_patience,
            checkpoint_dir=str(Path(checkpoint_dir) / f"batch_{batch_size}"),
        )
        results.append(result)
    return results


def run_dropout_experiments(
    dropout_probs: Sequence[float],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    hidden_dims: Sequence[int] = (128,),
    loss_name: str = "mse",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    k_folds: int = DEFAULT_K_FOLDS,
    early_stopping_patience: int = 2,
    checkpoint_dir: str = "checkpoints/dropout",
) -> List[Dict]:
    """Compare dropout values with K-fold validation."""
    if not dropout_probs:
        raise ValueError("dropout_probs must not be empty")

    results: List[Dict] = []
    for dropout_prob in dropout_probs:
        print(f"\n[Dropout Experiment] dropout={dropout_prob}")
        result = run_k_fold_experiment(
            train_features=train_features,
            train_labels=train_labels,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            hidden_dims=hidden_dims,
            dropout_prob=dropout_prob,
            loss_name=loss_name,
            weight_decay=weight_decay,
            k_folds=k_folds,
            early_stopping_patience=early_stopping_patience,
            checkpoint_dir=str(Path(checkpoint_dir) / f"dropout_{dropout_prob}"),
        )
        results.append(result)
    return results


def run_hidden_layer_experiments(
    hidden_layer_configs: Sequence[Sequence[int]],
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    dropout_prob: float = 0.0,
    loss_name: str = "mse",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    k_folds: int = DEFAULT_K_FOLDS,
    early_stopping_patience: int = 2,
    checkpoint_dir: str = "checkpoints/hidden_layers",
) -> List[Dict]:
    """Compare hidden-layer configurations with K-fold validation."""
    if not hidden_layer_configs:
        raise ValueError("hidden_layer_configs must not be empty")

    results: List[Dict] = []
    for hidden_dims in hidden_layer_configs:
        print(f"\n[Hidden Layer Experiment] hidden_dims={list(hidden_dims)}")
        result = run_k_fold_experiment(
            train_features=train_features,
            train_labels=train_labels,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            device=device,
            hidden_dims=hidden_dims,
            dropout_prob=dropout_prob,
            loss_name=loss_name,
            weight_decay=weight_decay,
            k_folds=k_folds,
            early_stopping_patience=early_stopping_patience,
            checkpoint_dir=str(Path(checkpoint_dir) / "_".join(map(str, hidden_dims))),
        )
        results.append(result)
    return results


def train_final_model(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    device: torch.device,
    hidden_dims: Sequence[int],
    dropout_prob: float,
    loss_name: str,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    early_stopping_patience: int = 2,
    checkpoint_path: str = "checkpoints/final_model.pt",
) -> tuple[MultiTaskMLPRegressor, Dict[str, List[float]]]:
    """Train one final model on the full training data."""
    train_loader = make_dataloader(train_features, train_labels, batch_size=batch_size, shuffle=True)
    model = _build_model(
        input_dim=train_features.shape[1],
        device=device,
        hidden_dims=hidden_dims,
        dropout_prob=dropout_prob,
    )
    history = train_model(
        model=model,
        train_loader=train_loader,
        train_features=train_features,
        train_labels=train_labels,
        val_features=train_features,
        val_labels=train_labels,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        epochs=epochs,
        device=device,
        loss_name=loss_name,
        early_stopping_patience=early_stopping_patience,
        checkpoint_path=checkpoint_path,
    )
    return model, history


def make_submission(
    model: MultiTaskMLPRegressor,
    test_features: torch.Tensor,
    test_df: pd.DataFrame,
    device: torch.device,
    output_path: str = "submission.csv",
) -> pd.DataFrame:
    """Generate a Kaggle-style submission file for price predictions."""
    model.eval()
    with torch.no_grad():
        predictions = model(test_features.to(device)).cpu()
    log_price_predictions = predictions[:, 0]
    submission = pd.DataFrame(
        {
            "Id": test_df["Id"],
            "SalePrice": torch.exp(log_price_predictions).numpy(),
        }
    )
    submission.to_csv(output_path, index=False)
    return submission


def load_assignment_data(data_dir: str = "./data") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame, pd.DataFrame]:
    """Load the D2L 5.7-style house-price dataset."""
    return get_house_price_tensors(data_dir=data_dir)
