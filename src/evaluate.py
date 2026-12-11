from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data_prep import load_and_split_data
from src.features import rank_financial_ratios, run_feature_ablation


def generate_figures_and_summary(fig_dir: str = "outputs/figures", table_dir: str = "outputs/tables"):
    fig_path = Path(fig_dir)
    tbl_path = Path(table_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    tbl_path.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    })

    X_train, X_test, y_train, y_test = load_and_split_data()
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()

    # 1. Precision-Recall Curves across key models
    fitted_models = {
        "Logistic Regression (Balanced)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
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
    }

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for label, pipe in fitted_models.items():
        pipe.fit(X_train, y_train)
        ap = average_precision_score(y_test, pipe.predict_proba(X_test)[:, 1])
        PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, name=f"{label} (AP={ap:.3f})", ax=ax)

    baseline_prevalence = y_test.mean()
    ax.axhline(baseline_prevalence, linestyle="--", color="gray", label=f"No-Skill Baseline ({baseline_prevalence:.3f})")
    ax.set_title("Precision-Recall Curves on Held-Out Test Set")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path / "pr_curves.png")
    plt.close(fig)

    # 2. Top 15 Financial Ratios (Random Forest Importance)
    rankings = rank_financial_ratios(X_train, y_train)
    top15 = rankings.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.barh(top15["Feature"], top15["RF_Importance"])
    ax.set_xlabel("Random Forest Feature Importance")
    ax.set_title("Top 15 Financial Ratios for Bankruptcy Prediction")
    fig.tight_layout()
    fig.savefig(fig_path / "top15_ratios.png")
    plt.close(fig)

    # 3. Feature Subset Ablation (PR-AUC across top-k features)
    _, ablation_df = run_feature_ablation()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(ablation_df["Feature_Set"], ablation_df["PR-AUC"], marker="o", linewidth=2)
    ax.set_xlabel("Feature Subset")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_title("Feature Selection Ablation (XGBoost)")
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(fig_path / "feature_ablation_prauc.png")
    plt.close(fig)

    # 4. Confusion Matrix + Threshold Check for XGBoost
    xgb_pipe = fitted_models["XGBoost (Weighted)"]
    probs = xgb_pipe.predict_proba(X_test)[:, 1]
    preds_default = (probs >= 0.5).astype(int)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, preds_default),
        display_labels=["Healthy (0)", "Bankrupt (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("XGBoost Confusion Matrix (Threshold = 0.50)")
    fig.tight_layout()
    fig.savefig(fig_path / "xgb_confusion_matrix.png")
    plt.close(fig)

    # Save a concise threshold sensitivity table
    thresh_rows = []
    for t in [0.3, 0.5, 0.7]:
        p = (probs >= t).astype(int)
        thresh_rows.append({
            "Threshold": t,
            "Precision": round(precision_score(y_test, p, zero_division=0), 4),
            "Recall": round(recall_score(y_test, p, zero_division=0), 4),
            "F1": round(f1_score(y_test, p, zero_division=0), 4),
        })
    pd.DataFrame(thresh_rows).to_csv(tbl_path / "xgb_threshold_analysis.csv", index=False)

    print("Generated figures in:", fig_path.resolve())
    print("Generated threshold table in:", (tbl_path / "xgb_threshold_analysis.csv").resolve())


if __name__ == "__main__":
    generate_figures_and_summary()
