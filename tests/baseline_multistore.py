from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.io import load_rossmann


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def seasonal_naive_last_week(series, horizon):
    if len(series) < 7:
        return np.repeat(series.iloc[-1], horizon)
    last_7 = series.iloc[-7:].to_numpy()
    return np.array([last_7[i % 7] for i in range(horizon)])


if __name__ == "__main__":
    raw_dir = Path("data/raw/rossmann")
    df = load_rossmann(raw_dir)
    df = df[df["Open"] == 1].copy()

    horizon = 42
    max_date = df["Date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon - 1)

    all_true = []
    all_pred = []

    for store_id in df["Store"].unique():
        s = df[df["Store"] == store_id].sort_values("Date")
        train = s[s["Date"] < cutoff]
        valid = s[s["Date"] >= cutoff]

        if len(valid) == 0 or len(train) < 30:
            continue

        preds = seasonal_naive_last_week(train["Sales"], len(valid))

        all_true.extend(valid["Sales"].values)
        all_pred.extend(preds)

    score = mae(np.array(all_true), np.array(all_pred))

    print(f"Global Baseline MAE (42d): {score:.2f}")