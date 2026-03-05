from __future__ import annotations

import pandas as pd

FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14",
    "rolling_mean_7", "rolling_mean_28",
    "day_of_week", "month",
]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("Date").reset_index(drop=True)

    # ---- LAG FEATURES ----
    df["lag_1"] = df["Sales"].shift(1)
    df["lag_7"] = df["Sales"].shift(7)
    df["lag_14"] = df["Sales"].shift(14)

    # ---- ROLLING FEATURES ----
    df["rolling_mean_7"] = df["Sales"].shift(1).rolling(7).mean()
    df["rolling_mean_28"] = df["Sales"].shift(1).rolling(28).mean()

    # ---- DATE FEATURES ----
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month

    # ---- DROP NaNs (caused by lag/rolling) ----
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    return df