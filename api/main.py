from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.utils.io import load_rossmann
from src.features.build_features import build_features


# Paths
ARTIFACTS_DIR = Path("artifacts")
RAW_DIR = Path("data/raw/rossmann")

MODEL_PATH = ARTIFACTS_DIR / "lgbm_model.joblib"
META_PATH = ARTIFACTS_DIR / "model_meta.json"


def forecast_next_days_for_store(model, meta: dict, hist_store: pd.DataFrame, horizon: int) -> list[dict]:
    """
    Iterative forecasting for ONE store.
    NOTE: Promo/SchoolHoliday future are set to 0 (placeholder).
    In real production, you'd pass a promo/calendar plan.
    """
    feature_cols = meta["feature_cols"]
    cat_cols = meta["cat_cols"]

    hist = hist_store.copy().sort_values("Date").reset_index(drop=True)
    store_id = int(hist["Store"].iloc[0])

    last_date = hist["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    preds = []

    for d in future_dates:
        new_row = {
            "Store": store_id,
            "Date": d,
            "Sales": np.nan,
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

        feat = build_features(hist)
        last = feat.sort_values("Date").iloc[-1:].copy()

        for c in cat_cols:
            if c in last.columns:
                last[c] = last[c].astype("category")

        X_last = last[feature_cols]
        y_pred = float(model.predict(X_last)[0])

        # feed prediction back into history (so lags/rolling update)
        hist.loc[hist.index[-1], "Sales"] = y_pred

        preds.append({"store": store_id, "date": str(d.date()), "pred_sales": y_pred})

    return preds


app = FastAPI(title="Rossmann Forecast API")


class PredictRequest(BaseModel):
    store_id: int = 1
    horizon: int = 42


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise HTTPException(status_code=500, detail="Model artifacts not found. Run scripts/train_final.py first.")

    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    df = load_rossmann(RAW_DIR)
    df = df[df["Open"] == 1].copy()

    store_id = req.store_id
    horizon = req.horizon

    hist_store = df[df["Store"] == store_id].copy()
    if len(hist_store) == 0:
        raise HTTPException(status_code=404, detail=f"Store {store_id} not found in dataset.")

    hist_store["Date"] = pd.to_datetime(hist_store["Date"])

    preds = forecast_next_days_for_store(model, meta, hist_store, horizon=horizon)

    return {"store_id": store_id, "horizon": horizon, "predictions": preds}
