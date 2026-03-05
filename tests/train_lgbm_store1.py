from __future__ import annotations

from pathlib import Path
import numpy as np
import lightgbm as lgb

from src.utils.io import load_rossmann
from src.features.build_features import build_features
from tests.baseline import seasonal_naive_last_week


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


if __name__ == "__main__":
    # --- paths (assume your Run config working directory = project root) ---
    raw_dir = Path("data/raw/rossmann")

    # --- load ---
    df = load_rossmann(raw_dir)
    df = df[df["Open"] == 1].copy()

    # --- one store first (keep it simple) ---
    store_id = 1
    s = df[df["Store"] == store_id].copy()
    s = s.sort_values("Date")

    # --- baseline (same as before) ---
    horizon = 42
    train_raw = s.iloc[:-horizon].copy()
    valid_raw = s.iloc[-horizon:].copy()
    baseline_preds = seasonal_naive_last_week(train_raw["Sales"], horizon=horizon)
    baseline_score = mae(valid_raw["Sales"].to_numpy(), baseline_preds.to_numpy())

    # --- build ML features ---
    s_feat = build_features(s)

    # Split again AFTER features (keep last 42 days as validation)
    # We use Date to split properly:
    cutoff_date = valid_raw["Date"].min()
    train_df = s_feat[s_feat["Date"] < cutoff_date].copy()
    valid_df = s_feat[s_feat["Date"] >= cutoff_date].copy()

    # Features to use (start simple)
    feature_cols = [
        "lag_1", "lag_7", "lag_14",
        "rolling_mean_7", "rolling_mean_28",
        "day_of_week", "month",
        "Promo", "SchoolHoliday",
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["Sales"]
    X_valid = valid_df[feature_cols]
    y_valid = valid_df["Sales"]

    # --- LightGBM model ---
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )

    preds = model.predict(X_valid)
    lgbm_score = mae(y_valid.to_numpy(), preds)

    improvement = (baseline_score - lgbm_score) / baseline_score * 100.0

    print(f"Store={store_id}")
    print(f"Baseline MAE (42d): {baseline_score:.2f}")
    print(f"LightGBM MAE (42d): {lgbm_score:.2f}")
    print(f"Improvement vs baseline: {improvement:.2f}%")

    # Save predictions for inspection
    out = valid_df[["Date", "Sales"]].copy()
    out["pred_baseline"] = baseline_preds.to_numpy()[:len(out)]
    out["pred_lgbm"] = preds
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out.to_csv(f"data/processed/store{store_id}_baseline_vs_lgbm.csv", index=False)
    print(f"Saved: data/processed/store{store_id}_baseline_vs_lgbm.csv")