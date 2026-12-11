from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_split_data(
    csv_path: str = "data/data.csv",
    test_size: float = 0.2,
    random_state: int = 42,
):
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]

    target_col = "Bankrupt?"
    if target_col not in df.columns:
        raise ValueError(f"Expected target column '{target_col}', found: {list(df.columns[:5])}")

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    print(f"Loaded shape: {df.shape}")
    print(f"Missing values total: {df.isna().sum().sum()}")
    print(f"Overall bankruptcy rate: {y.mean():.4f} ({y.sum()}/{len(y)})")
    print(f"Train shape: {X_train.shape} | Bankruptcies: {y_train.sum()}")
    print(f"Test shape:  {X_test.shape} | Bankruptcies: {y_test.sum()}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    load_and_split_data()
