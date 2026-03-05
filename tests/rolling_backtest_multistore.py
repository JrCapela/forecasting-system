from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.utils.io import load_rossmann
from src.features.build_features import build_features


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def make_cutoffs(max_date: pd.Timestamp, horizon: int, n_splits: int, step_days: int) -> list[pd.Timestamp]:
    """
    Create cutoff dates for rolling backtest.
    cutoff defines start of validation window: [cutoff, cutoff+horizon-1]
    We build cutoffs going backwards from the last possible cutoff.
    """
    last_cutoff = max_date - pd.Timedelta(days=horizon - 1)
    cutoffs = []
    for i in range(n_splits):
        cutoffs.append(last_cutoff - pd.Timedelta(days=i * step_days))
    # oldest -> newest (so you read results in time order)
    return list(sorted(cutoffs))


if __name__ == "__main__":
    raw_dir = Path("data/raw/rossmann")

    # 1) Load + minimal cleaning
    df = load_rossmann(raw_dir)
    df = df[df["Open"] == 1].copy()

    # 2) Build features (multi-store safe)
    feat = build_features(df)

    # 3) Define rolling backtest schedule
    horizon = 42
    n_splits = 4
    step_days = 60  # move window by ~2 months each split

    max_date = feat["Date"].max()
    cutoffs = make_cutoffs(max_date=max_date, horizon=horizon, n_splits=n_splits, step_days=step_days)

    # 4) Feature set (same as your multi-store training)
    feature_cols = [
        "Store",
        "lag_1", "lag_7", "lag_14",
        "rolling_mean_7", "rolling_mean_28",
        "day_of_week", "month", "is_weekend", "week_of_year",
        "Promo", "SchoolHoliday",
        "CompetitionDistance",
        "StoreType", "Assortment", "StateHoliday",
        "Promo2",
    ]
    feature_cols = [c for c in feature_cols if c in feat.columns]

    cat_cols = [c for c in ["Store", "StoreType", "Assortment", "StateHoliday"] if c in feature_cols]

    scores = []

    print("ROLLING BACKTEST (MULTI-STORE)")
    print(f"Horizon={horizon} days | Splits={n_splits} | Step={step_days} days\n")

    for idx, cutoff in enumerate(cutoffs, start=1):
        # Train: all dates < cutoff
        train = feat[feat["Date"] < cutoff].copy()
        # Valid: cutoff <= date < cutoff+horizon
        valid_end = cutoff + pd.Timedelta(days=horizon)
        valid = feat[(feat["Date"] >= cutoff) & (feat["Date"] < valid_end)].copy()

        # Convert categoricals
        for c in cat_cols:
            train[c] = train[c].astype("category")
            valid[c] = valid[c].astype("category")

        X_train = train[feature_cols]
        y_train = train["Sales"].astype(float)

        X_valid = valid[feature_cols]
        y_valid = valid["Sales"].astype(float)

        model = lgb.LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=128,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="l1",
            categorical_feature=cat_cols if cat_cols else "auto",
            callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False)],
        )

        preds = model.predict(X_valid)
        score = mae(y_valid.to_numpy(), preds)

        scores.append(score)

        print(f"Split {idx}: cutoff={cutoff.date()} -> valid_end={(valid_end - pd.Timedelta(days=1)).date()} | "
              f"Train rows={len(train)} | Valid rows={len(valid)} | MAE={score:.2f}")

    scores_arr = np.array(scores, dtype=float)
    print("\nSUMMARY")
    print(f"MAE mean: {scores_arr.mean():.2f}")
    print(f"MAE std : {scores_arr.std():.2f}")
    print(f"MAE min : {scores_arr.min():.2f}")
    print(f"MAE max : {scores_arr.max():.2f}")