from __future__ import annotations

from pathlib import Path
import numpy as np
from src.features.build_features import build_features
from src.utils.io import load_rossmann
from tests.baseline import seasonal_naive_last_week

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


if __name__ == "__main__":
    raw_dir = Path("data/raw/rossmann")
    df = load_rossmann(raw_dir)

    # Keep only open days (closed days often have Sales=0)
    df = df[df["Open"] == 1].copy()

    # Start simple: choose ONE store to make a clean univariate daily series
    store_id = 1
    s = df[df["Store"] == store_id].copy()
    s_feat = build_features(s)

    print(s_feat.head())
    print(s_feat.columns)

    # Daily series
    s = s[["Date", "Sales"]].dropna()
    s = s.sort_values("Date")

    # Train/valid split (last 42 days as validation = 6 weeks)
    horizon = 42
    train = s.iloc[:-horizon]
    valid = s.iloc[-horizon:]

    preds = seasonal_naive_last_week(train["Sales"], horizon=horizon)

    score = mae(valid["Sales"].to_numpy(), preds.to_numpy())
    print(f"Store={store_id} | Baseline MAE (42d): {score:.2f}")

    # Optional: save for quick inspection
    out = valid.copy()
    out["pred_baseline"] = preds.to_numpy()
    out.to_csv("data/processed/day1_baseline_store1.csv", index=False)
    print("Saved: data/processed/day1_baseline_store1.csv")