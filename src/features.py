"""Optional feature engineering and unsupervised analysis helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def add_ratio_features(
    frame: pd.DataFrame, ratios: Iterable[tuple[str, str, str]]
) -> pd.DataFrame:
    """Add explicitly specified numerator/denominator ratios; zero denominators become NaN."""
    result = frame.copy()
    for numerator, denominator, name in ratios:
        if numerator not in result or denominator not in result:
            raise KeyError(f"Ratio {name!r} references a missing column.")
        divisor = result[denominator].replace(0, np.nan)
        result[name] = result[numerator] / divisor
    return result


def select_features(k: int = 20) -> SelectKBest:
    """Return a mutual-information selector to fit on training data only."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    return SelectKBest(score_func=mutual_info_classif, k=k)


def cluster_numeric_features(
    frame: pd.DataFrame, *, clusters: int = 4, random_state: int = 42
) -> tuple[object, np.ndarray]:
    """Fit scaled K-means to numeric columns and return the fitted pipeline and labels."""
    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("Clustering requires at least one numeric feature.")
    if clusters < 2:
        raise ValueError("clusters must be at least 2.")
    estimator = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KMeans(n_clusters=clusters, n_init="auto", random_state=random_state),
    )
    return estimator, estimator.fit_predict(numeric)


def flag_numeric_anomalies(
    frame: pd.DataFrame, *, contamination: float = "auto", random_state: int = 42
) -> tuple[object, np.ndarray]:
    """Fit an Isolation Forest to numeric columns; output is 1 for inliers, -1 for outliers."""
    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("Anomaly detection requires at least one numeric feature.")
    estimator = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(contamination=contamination, random_state=random_state),
    )
    return estimator, estimator.fit_predict(numeric)
