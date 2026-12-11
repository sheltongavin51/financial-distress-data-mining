from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.data_prep import load_and_split_data


def rank_financial_ratios(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> pd.DataFrame:
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)

    mi_scores = mutual_info_classif(X_imp, y_train, random_state=random_state)
    rf = RandomForestClassifier(
        n_estimators=250,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_imp, y_train)

    ranking_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Mutual_Info": mi_scores,
        "RF_Importance": rf.feature_importances_,
    })

    # Rank-normalized combined score for quick ordering
    ranking_df["MI_Rank"] = ranking_df["Mutual_Info"].rank(ascending=False)
    ranking_df["RF_Rank"] = ranking_df["RF_Importance"].rank(ascending=False)
    ranking_df["Avg_Rank"] = (ranking_df["MI_Rank"] + ranking_df["RF_Rank"]) / 2.0

    return ranking_df.sort_values(by=["Avg_Rank", "RF_Importance"], ascending=[True, False]).reset_index(drop=True)


def run_feature_ablation(
    k_values=(10, 20, 35, 50, None),
    output_csv: str = "outputs/tables/feature_ablation.csv",
    top_k_csv: str = "outputs/tables/top_financial_ratios.csv",
):
    X_train, X_test, y_train, y_test = load_and_split_data()
    rankings = rank_financial_ratios(X_train, y_train)

    Path(top_k_csv).parent.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(top_k_csv, index=False)

    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    ablation_rows = []

    for k in k_values:
        selected_cols = list(X_train.columns) if k is None else list(rankings.loc[: k - 1, "Feature"])
        label = "All (95)" if k is None else f"Top {k}"

        clf = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos,
                eval_metric="aucpr",
                random_state=42,
                n_jobs=-1,
            )),
        ])
        clf.fit(X_train[selected_cols], y_train)
        probs = clf.predict_proba(X_test[selected_cols])[:, 1]
        preds = (probs >= 0.5).astype(int)

        ablation_rows.append({
            "Feature_Set": label,
            "Num_Features": len(selected_cols),
            "PR-AUC": round(average_precision_score(y_test, probs), 4),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
            "F1": round(f1_score(y_test, preds, zero_division=0), 4),
        })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(output_csv, index=False)

    print("\n=== Top 15 Financial Ratios (Combined MI + RF Rank) ===")
    print(rankings.head(15)[["Feature", "Mutual_Info", "RF_Importance", "Avg_Rank"]].to_string(index=False))

    print("\n=== Feature Subset Ablation (XGBoost) ===")
    print(ablation_df.to_string(index=False))

    return rankings, ablation_df


def cluster_distressed_firms(X_train: pd.DataFrame, y_train: pd.Series, n_clusters: int = 3, random_state: int = 42) -> pd.DataFrame:
    """Explore subgroup structure among bankrupt firms on top ratios."""
    rankings = rank_financial_ratios(X_train, y_train, random_state=random_state)
    top_cols = list(rankings.loc[: min(14, len(rankings) - 1), "Feature"])

    distressed_X = X_train.loc[y_train == 1, top_cols]
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    X_scaled = prep.fit_transform(distressed_X)
    # Clip extreme financial ratio outliers before clustering
    X_clipped = np.clip(X_scaled, -10.0, 10.0)

    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    clusters = km.fit_predict(X_clipped)

    summary = distressed_X.copy()
    summary["Cluster"] = clusters
    return summary.groupby("Cluster").agg(["count", "median"])


if __name__ == "__main__":
    run_feature_ablation()
