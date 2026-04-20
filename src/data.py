"""Data loading and preprocessing for the multi-task house-price task."""

from pathlib import Path
from typing import Tuple
from urllib.request import urlretrieve

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

TRAIN_URL = "http://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_train.csv"
TEST_URL = "http://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_test.csv"
TRAIN_FILENAME = "kaggle_house_pred_train.csv"
TEST_FILENAME = "kaggle_house_pred_test.csv"
PRICE_TARGET_COLUMN = "SalePrice"
LOT_AREA_TARGET_COLUMN = "LotArea"
ID_COLUMN = "Id"


def _download_csv(url: str, destination: Path) -> Path:
    """Download one CSV file if it is missing locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        urlretrieve(url, destination)
    return destination


def load_house_price_data(data_dir: str = "./data") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return the Kaggle house-price train and test tables."""
    data_path = Path(data_dir)
    train_path = _download_csv(TRAIN_URL, data_path / TRAIN_FILENAME)
    test_path = _download_csv(TEST_URL, data_path / TEST_FILENAME)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def preprocess_house_price_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[Tensor, Tensor, Tensor, pd.Index]:
    """Preprocess the Kaggle house-price tables and return multi-task tensors."""
    train_features = train_df.drop(
        columns=[ID_COLUMN, PRICE_TARGET_COLUMN, LOT_AREA_TARGET_COLUMN]
    )
    test_features = test_df.drop(columns=[ID_COLUMN, LOT_AREA_TARGET_COLUMN])
    all_features = pd.concat([train_features, test_features], axis=0)

    numeric_columns = all_features.select_dtypes(exclude=["object"]).columns
    all_features[numeric_columns] = all_features[numeric_columns].apply(
        lambda column: (column - column.mean()) / column.std()
    )
    all_features[numeric_columns] = all_features[numeric_columns].fillna(0)
    all_features = pd.get_dummies(all_features, dummy_na=True)

    processed_train = all_features.iloc[: len(train_df)].copy()
    processed_test = all_features.iloc[len(train_df) :].copy()

    train_features_tensor = torch.tensor(
        processed_train.to_numpy(dtype="float32"), dtype=torch.float32
    )
    test_features_tensor = torch.tensor(
        processed_test.to_numpy(dtype="float32"), dtype=torch.float32
    )
    train_price_tensor = torch.tensor(
        train_df[PRICE_TARGET_COLUMN].to_numpy(dtype="float32").reshape(-1, 1),
        dtype=torch.float32,
    )
    train_lot_area_tensor = torch.tensor(
        train_df[LOT_AREA_TARGET_COLUMN].to_numpy(dtype="float32").reshape(-1, 1),
        dtype=torch.float32,
    )
    train_log_price = torch.log(train_price_tensor)
    train_log_lot_area = torch.log(train_lot_area_tensor)
    train_targets = torch.cat([train_log_price, train_log_lot_area], dim=1)

    return train_features_tensor, train_targets, test_features_tensor, all_features.columns


def get_house_price_tensors(
    data_dir: str = "./data",
) -> Tuple[Tensor, Tensor, Tensor, pd.DataFrame, pd.DataFrame]:
    """Load, preprocess, and return tensors plus raw tables."""
    train_df, test_df = load_house_price_data(data_dir=data_dir)
    train_features, train_labels, test_features, _ = preprocess_house_price_data(
        train_df, test_df
    )
    return train_features, train_labels, test_features, train_df, test_df


def make_dataloader(
    features: Tensor,
    labels: Tensor,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    """Build a simple tensor dataloader."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    dataset = TensorDataset(features, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def get_k_fold_split(
    k: int,
    fold_index: int,
    features: Tensor,
    labels: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return one train/validation split for K-fold cross-validation."""
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    if not 0 <= fold_index < k:
        raise ValueError(f"fold_index must be in [0, {k}), got {fold_index}")
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same number of rows")

    fold_size = len(features) // k
    if fold_size == 0:
        raise ValueError("k is too large for the available number of samples")

    start = fold_index * fold_size
    end = len(features) if fold_index == k - 1 else (fold_index + 1) * fold_size

    val_features = features[start:end]
    val_labels = labels[start:end]
    train_features = torch.cat([features[:start], features[end:]], dim=0)
    train_labels = torch.cat([labels[:start], labels[end:]], dim=0)
    return train_features, train_labels, val_features, val_labels
