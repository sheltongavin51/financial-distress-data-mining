"""Train baseline classifiers with a held-out test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.data_prep import load_dataset, make_preprocessor, split_data
from src.evaluate import binary_metrics, save_curves, save_metrics


def build_pipeline(X: pd.DataFrame, model, resampling: str, random_state: int) -> Pipeline:
    sampler = "passthrough"
    if resampling == "random-over":
        sampler = RandomOverSampler(random_state=random_state)
    return Pipeline(
        [
            ("preprocess", make_preprocessor(X)),
            ("resample", sampler),
            ("model", model),
        ]
    )


def train(args: argparse.Namespace) -> dict[str, float]:
    X, y = load_dataset(args.data, args.target)
    splits = split_data(
        X,
        y,
        test_size=args.test_size,
        validation_size=args.validation_size,
        random_state=args.random_state,
    )
    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=args.random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=args.random_state,
        ),
    }

    validation_rows = []
    best_name = None
    best_score = float("-inf")
    for name, estimator in candidates.items():
        pipeline = build_pipeline(splits["X_train"], estimator, args.resampling, args.random_state)
        pipeline.fit(splits["X_train"], splits["y_train"])
        positive_index = list(pipeline.named_steps["model"].classes_).index(1)
        scores = pipeline.predict_proba(splits["X_validation"])[:, positive_index]
        score = average_precision_score(splits["y_validation"], scores)
        validation_rows.append({"model": name, "average_precision": score})
        if score > best_score:
            best_name, best_score = name, score

    output = Path(args.output_dir)
    (output / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(validation_rows).to_csv(output / "tables" / "validation_model_comparison.csv", index=False)

    final_X = pd.concat([splits["X_train"], splits["X_validation"]])
    final_y = pd.concat([splits["y_train"], splits["y_validation"]])
    final_model = build_pipeline(final_X, candidates[best_name], args.resampling, args.random_state)
    final_model.fit(final_X, final_y)
    positive_index = list(final_model.named_steps["model"].classes_).index(1)
    test_scores = final_model.predict_proba(splits["X_test"])[:, positive_index]
    test_predictions = (test_scores >= args.threshold).astype(int)
    metrics = binary_metrics(splits["y_test"], test_predictions, test_scores)
    metrics["selected_model"] = best_name
    metrics["decision_threshold"] = args.threshold

    (output / "figures").mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, output / "tables" / "test_metrics.csv")
    save_curves(splits["y_test"], test_scores, output / "figures")
    joblib.dump(final_model, output / "model.joblib")
    print(f"Selected {best_name} by validation average precision ({best_score:.4f}).")
    print(pd.Series(metrics).to_string())
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/financial_distress.csv", help="Input CSV path.")
    parser.add_argument("--target", default="distress", help="Binary target column (1 = distressed).")
    parser.add_argument("--output-dir", default="outputs", help="Directory for models, tables, and figures.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Overall test fraction.")
    parser.add_argument("--validation-size", type=float, default=0.2, help="Overall validation fraction.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold for class 1.")
    parser.add_argument("--resampling", choices=("none", "random-over"), default="none")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be strictly between 0 and 1.")
    return args


if __name__ == "__main__":
    train(parse_args())
