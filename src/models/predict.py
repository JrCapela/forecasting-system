from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from src.utils.io import load_rossmann
from src.features.build_features import build_features


def forecast_next_42_days_for_store(model, meta: dict, hist_store: pd.DataFrame, horizon: int = 42) -> pd.DataFrame:
    """
    Forecast next `horizon` days iteratively for ONE store using lag/rolling features.
    hist_store must contain at least: Store, Date, Sales, plus business cols used in features.
    """
    feature_cols = meta["feature_cols"]
    cat_cols = meta["cat_cols"]

    # We will iteratively append predicted Sales so next day's lags update.
    hist = hist_store.copy().sort_values("Date").reset_index(drop=True)
    store_id = int(hist["Store"].iloc[0])

    last_date = hist["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    preds = []

    for d in future_dates:
        # Create a "new row" for date d.
        # For exogenous features (Promo, SchoolHoliday etc.), we DON'T truly know the future here.
        # For now we set them to 0 (conservative). In production you would supply a calendar/promo plan.
        new_row = {
            "Store": store_id,
            "Date": d,
            "Sales": np.nan,              # unknown target
            "Promo": 0,
            "SchoolHoliday": 0,
            "CompetitionDistance": hist["CompetitionDistance"].iloc[-1] if "CompetitionDistance" in hist.columns else np.nan,
            "StoreType": hist["StoreType"].iloc[-1] if "StoreType" in hist.columns else "unknown",
            "Assortment": hist["Assortment"].iloc[-1] if "Assortment" in hist.columns else "unknown",
            "StateHoliday": "0",
            "Promo2": hist["Promo2"].iloc[-1] if "Promo2" in hist.columns else 0,
            "Open": 1,
        }

        hist = pd.concat([hist, pd.DataFrame([new_row])], ignore_index=True)

        # Build features on the growing history, then take the last row
        feat = build_features(hist)
        last = feat.sort_values("Date").iloc[-1:].copy()

        # Ensure categoricals match training
        for c in cat_cols:
            if c in last.columns:
                last[c] = last[c].astype("category")

        X_last = last[feature_cols]
        y_pred = float(model.predict(X_last)[0])

        # Write the prediction back into hist so next step has lags updated
        hist.loc[hist.index[-1], "Sales"] = y_pred
        preds.append({"Store": store_id, "Date": d, "pred_sales": y_pred})

    return pd.DataFrame(preds)


if __name__ == "__main__":
    artifacts_dir = Path("artifacts")
    raw_dir = Path("data/raw/rossmann")

    # Load artifacts
    model = joblib.load(artifacts_dir / "lgbm_model.joblib")
    meta = json.loads((artifacts_dir / "model_meta.json").read_text(encoding="utf-8"))

    # Load data (used as "history")
    df = load_rossmann(raw_dir)
    df = df[df["Open"] == 1].copy()

    # Choose store (you can change)
    store_id = 1
    hist_store = df[df["Store"] == store_id].copy()
    hist_store["Date"] = pd.to_datetime(hist_store["Date"])
    hist_store = hist_store.sort_values("Date")

    horizon = 42
    forecast = forecast_next_42_days_for_store(model, meta, hist_store, horizon=horizon)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"forecast_store{store_id}_{horizon}d.csv"
    forecast.to_csv(out_path, index=False)

    print("Saved forecast to:", out_path)
    print(forecast.head())