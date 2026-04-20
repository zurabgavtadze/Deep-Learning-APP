"""Plotting utilities."""

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt


def plot_line_results(
    x_values: List[float],
    y_values: List[float],
    output_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    log_x: bool = False,
) -> None:
    """Plot a simple line chart."""
    plt.figure(figsize=(8, 5))
    plt.plot(x_values, y_values, marker="o")
    if log_x:
        plt.xscale("log")
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_named_results(
    labels: List[str],
    values: List[float],
    output_path: Path,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    """Plot categorical experiment results."""
    plt.figure(figsize=(8, 5))
    plt.plot(labels, values, marker="o")
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_rmse_curves(history: dict, output_path: Path, title: str) -> None:
    """Plot train and validation RMSE across epochs."""
    epochs = list(range(1, len(history["train_rmse"]) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_rmse"], marker="o", label="Train RMSE")
    plt.plot(epochs, history["val_rmse"], marker="o", label="Validation RMSE")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE on log prices")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
