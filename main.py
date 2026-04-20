"""Run the Part 4 multi-task house-price project end-to-end."""

from pathlib import Path

from src.experiments import (
    load_assignment_data,
    make_submission,
    run_batch_size_experiments,
    run_dropout_experiments,
    run_hidden_layer_experiments,
    run_learning_rate_experiments,
    run_loss_function_experiments,
    train_final_model,
)
from src.plots import plot_line_results, plot_named_results, plot_rmse_curves
from src.utils import get_device, set_seed


def main() -> None:
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    train_features, train_labels, test_features, _, test_df = load_assignment_data()

    loss_names = ["mse", "l1", "smooth_l1"]
    learning_rates = [0.001, 0.003, 0.01]
    batch_sizes = [16, 32, 64]
    dropout_probs = [0.0, 0.1, 0.3]
    hidden_layer_configs = [[128], [256, 128], [256, 128, 64]]
    k_folds = 5
    epochs = 20
    early_stopping_patience = 2
    base_batch_size = 64
    base_learning_rate = 0.01
    base_hidden_dims = [128]
    base_dropout_prob = 0.0

    loss_results = run_loss_function_experiments(
        loss_names=loss_names,
        train_features=train_features,
        train_labels=train_labels,
        batch_size=base_batch_size,
        learning_rate=base_learning_rate,
        epochs=epochs,
        device=device,
        hidden_dims=base_hidden_dims,
        dropout_prob=base_dropout_prob,
        k_folds=k_folds,
        early_stopping_patience=early_stopping_patience,
    )
    print("\nLoss Function Results (average best validation RMSE):")
    for result in loss_results:
        print(
            f"loss={result['loss_name']:<9} "
            f"avg_best_val_rmse={result['avg_best_val_rmse']:.4f}"
        )
    best_loss_result = min(loss_results, key=lambda result: result["avg_best_val_rmse"])
    best_loss_name = best_loss_result["loss_name"]

    learning_rate_results = run_learning_rate_experiments(
        learning_rates=learning_rates,
        train_features=train_features,
        train_labels=train_labels,
        batch_size=base_batch_size,
        epochs=epochs,
        device=device,
        hidden_dims=base_hidden_dims,
        dropout_prob=base_dropout_prob,
        loss_name=best_loss_name,
        k_folds=k_folds,
        early_stopping_patience=early_stopping_patience,
    )
    print("\nLearning Rate Results (average best validation RMSE):")
    for result in learning_rate_results:
        print(
            f"lr={result['learning_rate']:<5} "
            f"avg_best_val_rmse={result['avg_best_val_rmse']:.4f}"
        )
    best_lr_result = min(learning_rate_results, key=lambda result: result["avg_best_val_rmse"])
    best_learning_rate = best_lr_result["learning_rate"]

    batch_size_results = run_batch_size_experiments(
        batch_sizes=batch_sizes,
        train_features=train_features,
        train_labels=train_labels,
        learning_rate=best_learning_rate,
        epochs=epochs,
        device=device,
        hidden_dims=base_hidden_dims,
        dropout_prob=base_dropout_prob,
        loss_name=best_loss_name,
        k_folds=k_folds,
        early_stopping_patience=early_stopping_patience,
    )
    print("\nBatch Size Results (average best validation RMSE):")
    for result in batch_size_results:
        print(
            f"batch_size={result['batch_size']:<3} "
            f"avg_best_val_rmse={result['avg_best_val_rmse']:.4f} "
            f"time={result['training_time_sec']:.2f}s"
        )
    best_batch_result = min(batch_size_results, key=lambda result: result["avg_best_val_rmse"])
    best_batch_size = best_batch_result["batch_size"]

    dropout_results = run_dropout_experiments(
        dropout_probs=dropout_probs,
        train_features=train_features,
        train_labels=train_labels,
        batch_size=best_batch_size,
        learning_rate=best_learning_rate,
        epochs=epochs,
        device=device,
        hidden_dims=base_hidden_dims,
        loss_name=best_loss_name,
        k_folds=k_folds,
        early_stopping_patience=early_stopping_patience,
    )
    print("\nDropout Results (average best validation RMSE):")
    for result in dropout_results:
        print(
            f"dropout={result['dropout_prob']:<3.1f} "
            f"avg_best_val_rmse={result['avg_best_val_rmse']:.4f}"
        )
    best_dropout_result = min(dropout_results, key=lambda result: result["avg_best_val_rmse"])
    best_dropout_prob = best_dropout_result["dropout_prob"]

    hidden_layer_results = run_hidden_layer_experiments(
        hidden_layer_configs=hidden_layer_configs,
        train_features=train_features,
        train_labels=train_labels,
        batch_size=best_batch_size,
        learning_rate=best_learning_rate,
        epochs=epochs,
        device=device,
        dropout_prob=best_dropout_prob,
        loss_name=best_loss_name,
        k_folds=k_folds,
        early_stopping_patience=early_stopping_patience,
    )
    print("\nHidden Layer Results (average best validation RMSE):")
    for result in hidden_layer_results:
        print(
            f"hidden_dims={result['hidden_dims']} "
            f"avg_best_val_rmse={result['avg_best_val_rmse']:.4f}"
        )
    best_hidden_result = min(hidden_layer_results, key=lambda result: result["avg_best_val_rmse"])
    best_hidden_dims = best_hidden_result["hidden_dims"]

    output_dir = Path("outputs")
    plot_named_results(
        labels=[result["loss_name"] for result in loss_results],
        values=[result["avg_best_val_rmse"] for result in loss_results],
        output_path=output_dir / "loss_function_vs_val_rmse.png",
        title="Loss Function vs Average Best Validation RMSE",
        x_label="Loss Function",
        y_label="Average Best Validation RMSE",
    )
    plot_line_results(
        x_values=[result["learning_rate"] for result in learning_rate_results],
        y_values=[result["avg_best_val_rmse"] for result in learning_rate_results],
        output_path=output_dir / "learning_rate_vs_val_rmse.png",
        title="Learning Rate vs Average Best Validation RMSE",
        x_label="Learning Rate",
        y_label="Average Best Validation RMSE",
        log_x=True,
    )
    plot_named_results(
        labels=[str(result["batch_size"]) for result in batch_size_results],
        values=[result["avg_best_val_rmse"] for result in batch_size_results],
        output_path=output_dir / "batch_size_vs_val_rmse.png",
        title="Batch Size vs Average Best Validation RMSE",
        x_label="Batch Size",
        y_label="Average Best Validation RMSE",
    )
    plot_named_results(
        labels=[str(result["dropout_prob"]) for result in dropout_results],
        values=[result["avg_best_val_rmse"] for result in dropout_results],
        output_path=output_dir / "dropout_vs_val_rmse.png",
        title="Dropout vs Average Best Validation RMSE",
        x_label="Dropout Probability",
        y_label="Average Best Validation RMSE",
    )
    plot_named_results(
        labels=[str(result["hidden_dims"]) for result in hidden_layer_results],
        values=[result["avg_best_val_rmse"] for result in hidden_layer_results],
        output_path=output_dir / "hidden_layers_vs_val_rmse.png",
        title="Hidden Layers vs Average Best Validation RMSE",
        x_label="Hidden Layer Configuration",
        y_label="Average Best Validation RMSE",
    )
    plot_rmse_curves(
        history=best_hidden_result["history"],
        output_path=output_dir / "rmse_curves_best_config.png",
        title=(
            "Train vs Validation RMSE "
            f"({best_loss_name}, lr={best_learning_rate}, batch={best_batch_size}, "
            f"dropout={best_dropout_prob}, hidden_dims={best_hidden_dims})"
        ),
    )

    final_model, _ = train_final_model(
        train_features=train_features,
        train_labels=train_labels,
        batch_size=best_batch_size,
        learning_rate=best_learning_rate,
        epochs=epochs,
        device=device,
        hidden_dims=best_hidden_dims,
        dropout_prob=best_dropout_prob,
        loss_name=best_loss_name,
        early_stopping_patience=early_stopping_patience,
    )
    make_submission(
        model=final_model,
        test_features=test_features,
        test_df=test_df,
        device=device,
        output_path="submission.csv",
    )

    print("\nSaved plots in ./outputs/")
    print("Saved Kaggle-style predictions in ./submission.csv")
    print("Best model checkpoints were saved in ./checkpoints/")


if __name__ == "__main__":
    main()
