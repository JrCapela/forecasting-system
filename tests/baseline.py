from __future__ import annotations

import pandas as pd


def seasonal_naive_last_week(series: pd.Series, horizon: int = 42) -> pd.Series:
    """
    Forecast next `horizon` points using 'same day last week' (seasonal naive with period=7).
    Works great as a baseline for daily retail data.
    """
    if len(series) < 7:
        raise ValueError("Need at least 7 days of history for seasonal naive baseline.")

    last_7 = series.iloc[-7:].to_list()
    preds = []
    for i in range(horizon):
        preds.append(last_7[i % 7])
    return pd.Series(preds)