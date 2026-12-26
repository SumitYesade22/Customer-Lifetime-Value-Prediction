"""Load and save data. Only this file reads or writes data files."""

import json
from pathlib import Path

import joblib
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
RAW = DATA / "synthetic"
PROCESSED = DATA / "processed"
PREDICTIONS = PROCESSED / "predictions"
MONITORING = PROCESSED / "monitoring"


def load_raw(name, folder=RAW):
    """Read a raw CSV table, for example load_raw("orders")."""
    return pd.read_csv(folder / f"{name}.csv", low_memory=False)


def load_table(name, folder=PROCESSED):
    """Read a processed table, for example load_table("sales")."""
    return pd.read_parquet(folder / f"{name}.parquet")


def save_table(table, name, folder=PROCESSED):
    """Save a table. Saving again replaces the file, so no duplicate rows."""
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / f"{name}.parquet", index=False)


def load_json(name, folder=PROCESSED):
    with open(folder / f"{name}.json") as f:
        return json.load(f)


def save_json(value, name, folder=PROCESSED):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.json", "w") as f:
        json.dump(value, f, indent=2)


def load_model(name, folder=PROCESSED):
    """Read a saved model. Only load files that this project created."""
    return joblib.load(folder / f"{name}.joblib")


def save_model(model, name, folder=PROCESSED):
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / f"{name}.joblib")
