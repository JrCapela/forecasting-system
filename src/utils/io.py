from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_rossmann(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    train_path = raw_dir / "train.csv"
    store_path = raw_dir / "store.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing file: {train_path}")
    if not store_path.exists():
        raise FileNotFoundError(f"Missing file: {store_path}")

    train = pd.read_csv(train_path, low_memory=False)
    store = pd.read_csv(store_path, low_memory=False)

    df = train.merge(store, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    return df