from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.utils.io import load_rossmann
from src.features.build_features import build_features


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


if __name__ == "__main__":
    raw_dir = Path("data/raw/rossmann")
    df = load_rossmann(raw_dir)
    df = df[df["Open"] == 1].copy()

    horizon = 42
    max_date = df["Date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon - 1)

    feat = build_features(df)

    train = feat[feat["Date"] < cutoff].copy()
    valid = feat[feat["Date"] >= cutoff].copy()

    feature_cols = [
        "Store",
        "lag_1", "lag_7", "lag_14",
        "rolling_mean_7", "rolling_mean_28",
        "day_of_week", "month", "is_weekend", "week_of_year",
        "Promo", "SchoolHoliday",
        "CompetitionDistance",
        "StoreType", "Assortment", "StateHoliday",
        "Promo2"
    ]

    feature_cols = [c for c in feature_cols if c in train.columns]

    cat_cols = ["Store", "StoreType", "Assortment", "StateHoliday"]
    cat_cols = [c for c in cat_cols if c in feature_cols]

    for c in cat_cols:
        train[c] = train[c].astype("category")
        valid[c] = valid[c].astype("category")

    X_train = train[feature_cols]
    y_train = train["Sales"]

    X_valid = valid[feature_cols]
    y_valid = valid["Sales"]

    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="l1",
        categorical_feature=cat_cols
    )

    preds = model.predict(X_valid)
    score = mae(y_valid.values, preds)

    print(f"Global Baseline MAE: 2093.42")
    print(f"LightGBM Global MAE: {score:.2f}")
    print(f"Improvement: {(2093.42 - score)/2093.42 * 100:.2f}%")