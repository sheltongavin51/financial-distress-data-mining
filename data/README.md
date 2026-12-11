# Data

Raw data is intentionally not tracked by Git. Obtain a dataset you are authorized to use and place a working copy at `data/financial_distress.csv`, or pass another path to `src.train`.

## Record the source

Before analysis, document the dataset's exact name and version, publisher/source URL, retrieval date, license or usage terms, and any transformations. Do not redistribute restricted data or commit credentials or personal information.

## Expected modeling input

The starter training script expects:

- One row per observation and a binary target column (default: `distress`).
- Target `1` for financial distress and `0` for non-distress. The target must be known for every included row.
- Remaining columns as candidate predictors. Remove row identifiers and any fields that reveal outcomes or information unavailable at prediction time.

Update the CLI target/path and the notebooks for a different schema. Review duplicate rows, entity/time structure, and whether multiple observations from one company require a grouped or time-based split instead of a random split. The default split is stratified and row-wise; it is not appropriate for every dataset.

## Missingness and class balance

The Python pipeline imputes numeric columns with their training-set median and categorical columns with their training-set most frequent value. It scales numeric features and one-hot encodes categorical features. All fitted preprocessing is confined to the training partition.

In the EDA notebook, record total rows/features, target counts and prevalence, missing counts/percentages by column, and any exclusions or imputations performed before modeling. Check for class imbalance; the training CLI reports precision, recall, F1, ROC-AUC, and average precision (PR-AUC). Optional random oversampling occurs only inside the training pipeline, never before splitting.
