# Multi-Task House Price Regression

End-to-end PyTorch project that predicts both house price and lot area from Kaggle house-price tabular data using a shared multi-task MLP.

## Summary

This project explores practical deep learning for structured data with a compact, readable training pipeline. It preprocesses mixed tabular features, trains a shared backbone with two regression heads, compares several optimization and architecture choices, and exports a Kaggle-style price submission.

## Features

- Shared MLP with separate regression heads for `SalePrice` and `LotArea`
- K-fold cross-validation for model comparison
- Early stopping and best-checkpoint saving
- Loss, learning-rate, batch-size, dropout, and hidden-layer experiments
- Tabular preprocessing with numeric standardization and one-hot encoding
- Final inference pipeline that writes `submission.csv`
- Lightweight test coverage for preprocessing, modeling, and training helpers

## Stack

- Python
- PyTorch
- pandas
- NumPy
- Matplotlib
- pytest

## Setup

```bash
cd /path/to/deep-learning-applications-assignment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Run the full experiment pipeline:

```bash
python main.py
```

Run the tests:

```bash
pytest -q
```

Open the notebook workflow, if desired:

```bash
python -m notebook
```

## What I Learned / Skills Demonstrated

- Designing a multi-task regression model with shared representation learning
- Building a clean PyTorch training loop with early stopping and checkpointing
- Preprocessing mixed-type tabular data for neural networks
- Using K-fold validation to compare hyperparameters objectively
- Writing reproducible experiment code and focused tests
- Packaging a project for a public-facing portfolio repository
