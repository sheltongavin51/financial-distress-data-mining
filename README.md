# Financial Distress Data Mining

A starter project for exploring and predicting financial distress from tabular company data. It includes a leak-aware train/validation/test workflow, preprocessing, baseline classifiers, evaluation plots, and notebook outlines.

## Project layout

```text
financial-distress-data-mining/
├── data/                 # Local datasets (not committed)
├── notebooks/            # EDA and modeling notebooks
├── src/                  # Reusable preprocessing, feature, training, evaluation code
└── outputs/              # Generated figures, tables, and model artifact
```

See [`data/README.md`](data/README.md) before adding data. The starter CLI expects `data/financial_distress.csv` with a binary `distress` target encoded as `1` for distressed and `0` otherwise. Change the CLI arguments to match your dataset. Do not include identifiers, post-outcome fields, or other information unavailable at prediction time as features.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python -m src.train --data data/financial_distress.csv --target distress
```

The script makes stratified train/validation/test partitions, fits preprocessing only on training data, chooses a baseline model using validation average precision (PR-AUC), then refits it on train + validation and reports final test metrics. It writes the model to `outputs/model.joblib`, metric tables to `outputs/tables/`, and PR/ROC plots to `outputs/figures/`.

Optional random oversampling is applied only inside the training pipeline:

```bash
python -m src.train --data data/financial_distress.csv --target distress --resampling random-over
```

Available resampling choices are `none` (default) and `random-over`. Compare precision and recall alongside PR-AUC; choose decision thresholds according to the project's operational costs rather than relying automatically on 0.5.

Run the notebooks from the repository root. They are starting points; update dataset-specific assumptions and document sources, licenses, target definitions, and missingness before analysis. Generated outputs and raw data are git-ignored by default.
