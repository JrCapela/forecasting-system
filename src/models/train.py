from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import lightgbm as lgb
import joblib

from src.utils.io import load_rossmann
from src.features.build_features import build_features


if __name__ == "__main__":
    # Paths
    raw_dir = Path("data/raw/rossmann")
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Load + minimal cleaning
    df = load_rossmann(raw_dir)
    df = df[df["Open"] == 1].copy()

    # Build features (multi-store safe)
    feat = build_features(df)

    # Feature set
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

    # Categoricals for LightGBM
    cat_cols = [c for c in ["Store", "StoreType", "Assortment", "StateHoliday"] if c in feature_cols]
    for c in cat_cols:
        feat[c] = feat[c].astype("category")

    X = feat[feature_cols]
    y = feat["Sales"].astype(float)

    # Train final model on ALL available data
    model = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1,
    )

    model.fit(X, y, categorical_feature=cat_cols if cat_cols else "auto")

    # Save model artifact
    joblib.dump(model, artifacts_dir / "lgbm_model.joblib")

    # Save metadata needed for prediction (features + categoricals)
    meta = {
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "train_max_date": str(feat["Date"].max().date()),
        "horizon_days_default": 42,
    }
    with open(artifacts_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved model to: artifacts/lgbm_model.joblib")
    print("Saved meta  to: artifacts/model_meta.json")
    print("Train max date:", meta["train_max_date"])
    print("Features:", len(feature_cols), "| Categoricals:", cat_cols)