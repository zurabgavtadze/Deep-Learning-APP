# Deep Learning Applications (Part 4, Multi-Task House Prices, PyTorch)

This project is a simple, beginner-friendly PyTorch implementation of the Part 4 deep learning applications task built on top of the D2L 5.7 house-price dataset.

It keeps the code explicit and easy to review while covering the main sprint goals:
- build a multi-layer perceptron
- use activation functions in a shared multi-task model
- predict both `SalePrice` and `LotArea`
- evaluate regression with MSE and RMSE on log targets
- compare learning rate, batch size, dropout, hidden layers, and training loss choices
- use K-fold cross-validation
- use early stopping
- save the best checkpoint
- generate a Kaggle-style `submission.csv`

Reference material:
- [D2L: Multilayer Perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/index.html)
- [D2L: 5.7 Predicting House Prices on Kaggle](https://d2l.ai/chapter_multilayer-perceptrons/kaggle-house-price.html)
- [D2L: Builders' Guide](https://d2l.ai/chapter_builders-guide/index.html)
- [Lightning: Training Multilayer Neural Networks Overview](https://lightning.ai/courses/deep-learning-fundamentals/training-multilayer-neural-networks-overview/)
- [Lightning: Organizing Your Code with PyTorch Lightning](https://lightning.ai/courses/deep-learning-fundamentals/overview-organizing-your-code-with-pytorch-lightning/)
- [Bentrevett MLP tutorial](https://github.com/bentrevett/pytorch-image-classification/blob/main/1_mlp.ipynb)

## What this project does

1. Downloads the D2L Kaggle house-price train and test CSV files
2. Preprocesses mixed tabular features
3. Removes `LotArea` from the input features to avoid leakage
4. Builds a shared MLP backbone with two regression heads:
   - one head for `SalePrice`
   - one head for `LotArea`
5. Trains with K-fold cross-validation
5. Compares:
   - training loss (`mse`, `l1`, `smooth_l1`)
   - learning rate
   - batch size
   - dropout
   - deeper hidden-layer configurations
6. Uses:
   - `EarlyStopping`
   - `ModelCheckpoint`
7. Saves plots to `outputs/`
8. Creates `submission.csv` using the price head
9. Includes simple multi-task regression tests

## Project structure

```text
deep-learning-applications-assignment/
├── README.md
├── requirements.txt
├── analysis.ipynb
├── checkpoints/
├── main.py
├── outputs/
├── submission.csv
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── experiments.py
│   ├── model.py
│   ├── plots.py
│   ├── train.py
│   └── utils.py
└── tests/
    ├── conftest.py
    └── test_basic.py
```

## Quick start

```bash
cd /path/to/deep-learning-applications-assignment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Notes before first run:
- Internet access is needed once to download the D2L house-price CSV files.
- The downloaded files are stored locally and reused on later runs.
- On CPU, the full `main.py` experiment pipeline can take a few minutes.

Run the full project:

```bash
python main.py
```

What `main.py` does:
- runs K-fold experiments
- prints average best validation RMSE for each setting
- trains a multi-task model with two outputs
- applies early stopping when validation loss stops improving
- saves the best model checkpoint for each run
- saves plots in `outputs/`
- trains one final model on the full training data
- saves `submission.csv`

Expected success signals:
- terminal output shows experiment blocks for loss function, learning rate, batch size, dropout, and hidden layers
- each block prints:
  - combined validation RMSE
  - price-head validation RMSE
  - lot-area-head validation RMSE
- early stopping messages appear when validation loss stops improving
- the run ends with:
  - `Saved plots in ./outputs/`
  - `Saved Kaggle-style predictions in ./submission.csv`
  - `Best model checkpoints were saved in ./checkpoints/`

## Jupyter quick start

```bash
source .venv/bin/activate
python -m notebook
```

Then open the local browser link, open `analysis.ipynb`, and run cells top to bottom.

If kernel selection is confusing, choose this interpreter:

```text
.venv/bin/python
```

## Run tests

```bash
source .venv/bin/activate
pytest -q
```

Expected result:

```text
6 passed
```

## What the tests check

- preprocessing turns mixed tabular data into numeric tensors
- `LotArea` is removed from the input features
- model output shape is correct for two-task regression
- supported regression losses run correctly
- optimizer step changes parameters
- training returns numeric multi-task metric histories
- checkpoint saving works
- K-fold experiment runner returns clear structured results

## Output files

Running `python main.py` should create:
- `outputs/loss_function_vs_val_rmse.png`
- `outputs/learning_rate_vs_val_rmse.png`
- `outputs/batch_size_vs_val_rmse.png`
- `outputs/dropout_vs_val_rmse.png`
- `outputs/hidden_layers_vs_val_rmse.png`
- `outputs/rmse_curves_best_config.png`
- `checkpoints/`
- `submission.csv`

## Reviewer checklist

For a quick verification, a reviewer should be able to:
- install dependencies from `requirements.txt`
- run `pytest -q` and see `6 passed`
- run `python main.py` without code changes
- see RMSE summaries printed in the terminal
- see early stopping messages during training
- see the plot files appear in `outputs/`
- see saved model files appear in `checkpoints/`
- see `submission.csv` created in the project root
- open `analysis.ipynb` in Jupyter and run the notebook top to bottom

## Notes

- The model predicts two log targets:
  - `log(SalePrice)`
  - `log(LotArea)`
- `LotArea` is not passed as an input feature.
- Validation metric is RMSE on the combined multi-task objective.
- Per-head RMSE is also tracked for price and lot area separately.
- Numerical features are standardized.
- Missing numerical values are filled with `0` after standardization.
- Categorical columns are one-hot encoded with `pd.get_dummies(..., dummy_na=True)`.
- We keep the code in plain PyTorch instead of rewriting it in Lightning.
