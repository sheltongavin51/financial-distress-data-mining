"""Leak-aware loading, splitting, and preprocessing helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_dataset(path: str, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV and return predictors and a validated binary 0/1 target."""
    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise ValueError(f"Target column {target!r} was not found in {path!r}.")
    y = pd.to_numeric(frame.pop(target), errors="raise")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}) or y.nunique() != 2:
        raise ValueError(f"Target {target!r} must contain both binary labels 0 and 1, with no missing values.")
    return frame, y.astype(int)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Create stratified train/validation/test splits using overall proportions."""
    if test_size <= 0 or validation_size <= 0 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be positive and sum to less than 1.")

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    validation_fraction_of_train_val = validation_size / (1 - test_size)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_fraction_of_train_val,
        stratify=y_train_val,
        random_state=random_state,
    )
    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
    }


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing that learns imputation/scaling/encoding at fit time."""
    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()
    transformers = []
    if numeric_columns:
        numeric = SklearnPipeline(
            [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        )
        transformers.append(("numeric", numeric, numeric_columns))
    if categorical_columns:
        categorical = SklearnPipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical, categorical_columns))
    if not transformers:
        raise ValueError("No feature columns were found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")
