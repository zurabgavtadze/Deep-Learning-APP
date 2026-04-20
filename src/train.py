"""Training and evaluation helpers for the multi-task house-price model."""

import math
from pathlib import Path
from typing import Dict, List

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

History = Dict[str, List[float]]


def get_loss_fn(loss_name: str) -> nn.Module:
    """Return one supported regression loss function."""
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "l1":
        return nn.L1Loss()
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss()
    raise ValueError(f"Unsupported loss_name: {loss_name}")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, float]:
    """Train for one epoch and return average combined and per-head losses."""
    model.train()
    total_loss = 0.0
    total_price_loss = 0.0
    total_lot_area_loss = 0.0
    total_samples = 0

    for features, labels in dataloader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        predictions = model(features)
        price_loss = loss_fn(predictions[:, :1], labels[:, :1])
        lot_area_loss = loss_fn(predictions[:, 1:], labels[:, 1:])
        loss = price_loss + lot_area_loss
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_price_loss += price_loss.item() * batch_size
        total_lot_area_loss += lot_area_loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("No training samples were processed")
    return (
        total_loss / total_samples,
        total_price_loss / total_samples,
        total_lot_area_loss / total_samples,
    )


def evaluate_multitask_mse(
    model: nn.Module,
    features: Tensor,
    labels: Tensor,
    device: torch.device,
) -> tuple[float, float, float]:
    """Return combined, price-head, and lot-area-head MSE on one split."""
    model.eval()
    with torch.no_grad():
        predictions = model(features.to(device))
        target_labels = labels.to(device)
        price_mse = nn.functional.mse_loss(predictions[:, :1], target_labels[:, :1])
        lot_area_mse = nn.functional.mse_loss(predictions[:, 1:], target_labels[:, 1:])
        combined_mse = price_mse + lot_area_mse
    return float(combined_mse.item()), float(price_mse.item()), float(lot_area_mse.item())


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    train_features: Tensor,
    train_labels: Tensor,
    val_features: Tensor,
    val_labels: Tensor,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    device: torch.device,
    loss_name: str = "mse",
    early_stopping_patience: int = 2,
    checkpoint_path: str | None = None,
) -> History:
    """Train the model and return metric history."""
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    if epochs <= 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")
    if early_stopping_patience < 0:
        raise ValueError(
            f"early_stopping_patience must be >= 0, got {early_stopping_patience}"
        )

    loss_fn = get_loss_fn(loss_name)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history: History = {
        "train_objective": [],
        "train_price_loss": [],
        "train_lot_area_loss": [],
        "train_mse": [],
        "val_mse": [],
        "train_price_mse": [],
        "train_lot_area_mse": [],
        "val_price_mse": [],
        "val_lot_area_mse": [],
        "train_rmse": [],
        "val_rmse": [],
        "train_price_rmse": [],
        "train_lot_area_rmse": [],
        "val_price_rmse": [],
        "val_lot_area_rmse": [],
    }
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    checkpoint_file = Path(checkpoint_path) if checkpoint_path else None

    for epoch in range(epochs):
        train_objective, train_price_loss, train_lot_area_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )
        train_mse, train_price_mse, train_lot_area_mse = evaluate_multitask_mse(
            model, train_features, train_labels, device
        )
        val_mse, val_price_mse, val_lot_area_mse = evaluate_multitask_mse(
            model, val_features, val_labels, device
        )
        train_rmse = math.sqrt(train_mse)
        val_rmse = math.sqrt(val_mse)
        train_price_rmse = math.sqrt(train_price_mse)
        train_lot_area_rmse = math.sqrt(train_lot_area_mse)
        val_price_rmse = math.sqrt(val_price_mse)
        val_lot_area_rmse = math.sqrt(val_lot_area_mse)

        history["train_objective"].append(float(train_objective))
        history["train_price_loss"].append(float(train_price_loss))
        history["train_lot_area_loss"].append(float(train_lot_area_loss))
        history["train_mse"].append(float(train_mse))
        history["val_mse"].append(float(val_mse))
        history["train_price_mse"].append(float(train_price_mse))
        history["train_lot_area_mse"].append(float(train_lot_area_mse))
        history["val_price_mse"].append(float(val_price_mse))
        history["val_lot_area_mse"].append(float(val_lot_area_mse))
        history["train_rmse"].append(float(train_rmse))
        history["val_rmse"].append(float(val_rmse))
        history["train_price_rmse"].append(float(train_price_rmse))
        history["train_lot_area_rmse"].append(float(train_lot_area_rmse))
        history["val_price_rmse"].append(float(val_price_rmse))
        history["val_lot_area_rmse"].append(float(val_lot_area_rmse))

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_objective={train_objective:.4f} | "
            f"train_price_loss={train_price_loss:.4f} | "
            f"train_lot_area_loss={train_lot_area_loss:.4f} | "
            f"val_rmse={val_rmse:.4f} | "
            f"val_price_rmse={val_price_rmse:.4f} | "
            f"val_lot_area_rmse={val_lot_area_rmse:.4f}"
        )

        if val_mse < best_val_loss:
            best_val_loss = val_mse
            epochs_without_improvement = 0
            if checkpoint_file is not None:
                checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), checkpoint_file)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                print(
                    "Early stopping triggered: validation loss did not improve "
                    f"for {early_stopping_patience} epochs."
                )
                break

    if checkpoint_file is not None and checkpoint_file.exists():
        model.load_state_dict(torch.load(checkpoint_file, map_location=device))

    return history
