"""Build the final regression pipeline: raw booking in -> predicted ADR out.

build_pipeline.py reads the notebook's outputs to learn which model won and with what settings, 
loads raw data with the same split, verifies my preprocessing transformer reproduces the notebook's 33 features, 
trains a pipeline of preprocessing plus Hist Gradient Boosting on raw bookings, checks test RMSE matches the notebook, 
saves that pipeline as a joblib, and writes the input specification JSON that Streamlit uses to build the form."

Run from the project root, in the (.venv) terminal:
    python -m src.regression.build_pipeline
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

from src.regression.features import (
    FEATURE_COLUMNS, MEALS, MONTHS, RAW_COLUMNS, ROOM_TIER,
    RegressionFeatures, load_raw_split)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "regression"
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# ---- 1. Read the notebook's decision: winner + its best settings ----
comparison = pd.read_csv(OUT_DIR / "model_comparison.csv")
tuned = comparison[comparison["config"] == "tuned"]
best_row = tuned.loc[tuned["cv_rmse"].idxmin()]
assert best_row["model"] == "Hist Gradient Boosting", best_row["model"]

info = json.loads((OUT_DIR / "best_params.json").read_text(encoding="utf-8"))
params = dict(info["models"]["Hist Gradient Boosting"]["best_params"])
params["random_state"] = 42
print("Selected model: Hist Gradient Boosting", params)

# ---- 2. Load the raw train/test rows (same split as preprocessing) ----
X_train, X_test, y_train, y_test = load_raw_split()
print(f"Raw rows: train {len(X_train)}, test {len(X_test)}")

# ---- 3. Check our preprocessing reproduces the notebook's feature files ----
fe = RegressionFeatures()
checks = [
    ("train", fe.fit_transform(X_train, y_train), y_train,
     DATA_DIR / "REGpreprocessingReport_train.csv"),
    ("test", fe.transform(X_test), y_test,
     DATA_DIR / "REGpreprocessingReport_test.csv"),
]
for label, features, y, csv_path in checks:
    csv = pd.read_csv(csv_path)
    csv.columns = csv.columns.str.strip()  # raw headers contain trailing spaces
    assert len(csv) == len(features), (label, len(csv), len(features))

    diff = np.abs(features.to_numpy(float) - csv[FEATURE_COLUMNS].to_numpy(float))
    max_diff = pd.Series(diff.max(axis=0), index=FEATURE_COLUMNS)
    # Agent_te is a learned encoding, so it is reported separately below.
    assert max_diff.drop("Agent_te").max() <= 1e-6, max_diff
    assert np.allclose(y.to_numpy(), csv["ADR"].to_numpy()), label
    print(f"{label}: rows and ADR aligned, "
          f"max Agent_te difference = {max_diff['Agent_te']:.3f}")
print("Feature check passed: all columns match the CSV files.")

# ---- 4. Train the deployable pipeline on the 19 raw columns ----
X_train, X_test = X_train[RAW_COLUMNS], X_test[RAW_COLUMNS]
pipe = Pipeline([
    ("features", RegressionFeatures()),
    ("model", HistGradientBoostingRegressor(**params)),
])
pipe.fit(X_train, y_train)

rmse = float(np.sqrt(mean_squared_error(y_test, pipe.predict(X_test))))
expected = float(best_row["test_rmse"])
print(f"Pipeline test RMSE: {rmse:.3f} (model_comparison.csv says {expected:.3f})")
assert abs(rmse - expected) < 0.1, "RMSE does not match the notebook result"

# ---- 5. Save the pipeline and check the saved file works ----
path = ARTIFACTS_DIR / "regression_pipeline.joblib"
joblib.dump(pipe, path, compress=3)
print(f"Saved {path.name}: {path.stat().st_size / 1e6:.1f} MB")

reloaded = joblib.load(path)
sample = X_test.head(5)
assert np.allclose(reloaded.predict(sample), pipe.predict(sample))
print("Reloaded pipeline gives the same predictions: True")
print("Example: predicted ADR", round(float(reloaded.predict(sample.head(1))[0]), 2),
      "| actual", float(y_test.iloc[0]))

# ---- 6. Write regression_inputs.json: what the form may offer ----
spec = {}
for col in RAW_COLUMNS:
    values = X_train[col].dropna()
    if pd.api.types.is_numeric_dtype(values):
        spec[col] = {"type": "int", "min": int(values.min()), "max": int(values.max())}
    else:
        spec[col] = {"type": "category",
                     "values": sorted(values.astype(str).unique().tolist())}

# Make the dropdowns readable and limited to values the model understands.
spec["ArrivalDateMonth"] = {"type": "category", "values": MONTHS}
spec["Meal"] = {"type": "category", "values": MEALS}
spec["ReservedRoomType"] = {"type": "category", "values": sorted(ROOM_TIER)}
spec["MarketSegment"]["values"] = [
    value for value in spec["MarketSegment"]["values"] if value != "Undefined"
]
top_countries = X_train["Country"].value_counts().head(15).index.astype(str).tolist()
spec["Country"] = {"type": "category", "values": top_countries + ["Other"]}

agents = [str(agent) for agent in pipe.named_steps["features"].te_.categories_[0]]
agents.sort(key=lambda agent: (agent != "No Agent",
                               0.0 if agent == "No Agent" else float(agent)))
spec["Agent"] = {"type": "category", "values": agents}

inputs_path = ARTIFACTS_DIR / "regression_inputs.json"
#turns the dictionary into readable JSON
inputs_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
print(f"Saved {inputs_path.name} with {len(spec)} input fields")
