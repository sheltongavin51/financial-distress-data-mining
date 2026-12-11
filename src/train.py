from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data_prep import load_and_split_data


def evaluate_models(output_csv: str = "outputs/tables/baseline_results.csv"):
    X_train, X_test, y_train, y_test = load_and_split_data()

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos = neg_count / pos_count

    models = {
        "Logistic Regression (Unweighted)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Logistic Regression (Balanced)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree (Balanced)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)),
        ]),
        "Random Forest (Balanced)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "XGBoost (Weighted)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos,
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "LightGBM (Weighted)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                scale_pos_weight=scale_pos,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            )),
        ]),
    }

    rows = []
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        rows.append({
            "Model": name,
            "PR-AUC": round(average_precision_score(y_test, y_prob), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        })

    results_df = pd.DataFrame(rows).sort_values(by="PR-AUC", ascending=False)
    print("\n=== Baseline & Imbalance-Aware Model Comparison ===")
    print(results_df.to_string(index=False))

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved results table to {out_path}")

    return results_df


if __name__ == "__main__":
    evaluate_models()
