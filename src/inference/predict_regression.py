"""Load the saved regression pipeline and predict the ADR of one booking."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.regression.features import MONTHS, RAW_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
PIPELINE_PATH = ROOT / "artifacts" / "regression_pipeline.joblib"
INPUTS_PATH = ROOT / "artifacts" / "regression_inputs.json"
COMPARISON_PATH = ROOT / "outputs" / "regression" / "model_comparison.csv"


@lru_cache(maxsize=1)
def load_pipeline():
    return joblib.load(PIPELINE_PATH)


@lru_cache(maxsize=1)
def load_input_spec():
    """What the form may offer: types, min/max, allowed values."""
    return json.loads(INPUTS_PATH.read_text(encoding="utf-8"))


def model_error():
    """Test-set error of the selected model, read from model_comparison.csv."""
    if not COMPARISON_PATH.exists():
        return None
    df = pd.read_csv(COMPARISON_PATH)
    tuned = df[df["config"] == "tuned"]
    best = tuned.loc[tuned["cv_rmse"].idxmin()]
    return {"model": best["model"],
            "mae": float(best["test_mae"]),
            "rmse": float(best["test_rmse"])}


def predict_adr(booking):
    """booking: dict with the 19 raw columns. Returns {"adr": ...}."""
    missing = [c for c in RAW_COLUMNS if c not in booking]
    if missing:
        raise ValueError(f"Missing booking fields: {missing}")
    if booking["Adults"] < 1:
        raise ValueError("A booking needs at least 1 adult.")
    if booking["StaysInWeekendNights"] + booking["StaysInWeekNights"] < 1:
        raise ValueError("A booking needs at least 1 night (weekend + week nights).")
    # The two columns above are StaysInWeekendNights + StaysInWeekNights
    # (weekend + week), not weekend twice.
    if booking["ArrivalDateMonth"] not in MONTHS:
        raise ValueError(f"Unknown month: {booking['ArrivalDateMonth']}")

    row = pd.DataFrame([booking])[RAW_COLUMNS]
    adr = float(load_pipeline().predict(row)[0])
    return {"adr": max(adr, 0.0)}