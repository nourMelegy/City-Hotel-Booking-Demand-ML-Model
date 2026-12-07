"""Build the final regression pipeline: raw booking in -> predicted ADR out.

Run from the project root, in the (.venv) terminal:
    python -m src.regression.build_pipeline
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.regression.features import (
    FEATURE_COLUMNS, MEALS, MONTHS, RAW_COLUMNS, ROOM_TIER,
    RegressionFeatures, load_raw_split)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "regression"
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

MAX_TREES = 150   # keeps the file small enough for GitHub
# columns the notebook standardised (only KNN is sensitive to this)
SCALED_COLUMNS = ["Agent_te", "log_lead", "TotalNights", "Adults", "Children",
                  "TotalOfSpecialRequests", "ReservedRoomType", "market_segment_tier"]
ESTIMATORS = {"KNN": KNeighborsRegressor,
              "Decision Tree": DecisionTreeRegressor,
              "Random Forest": RandomForestRegressor,
              "Hist Gradient Boosting": HistGradientBoostingRegressor}

# ---- 1. which model won + its best settings (read from files we already made) ----
comparison = pd.read_csv(OUT_DIR / "model_comparison.csv")
tuned = comparison[comparison["config"] == "tuned"]
best_row = tuned.loc[tuned["cv_rmse"].idxmin()]
best_name = best_row["model"]
info = json.loads((OUT_DIR / "best_params.json").read_text(encoding="utf-8"))
params = dict(info["models"][best_name]["best_params"])
if best_name == "Random Forest":
    params["n_estimators"] = min(params.get("n_estimators", 100), MAX_TREES)
    params.update(random_state=42, n_jobs=-1)
elif best_name == "Decision Tree":
    params["random_state"] = 42
elif best_name == "Hist Gradient Boosting":
    params["random_state"] = 42
print("Selected model:", best_name, params)

# ---- 2. raw rows ----
X_train, X_test, y_train, y_test = load_raw_split()
print(f"Raw rows: train {len(X_train)}, test {len(X_test)}")

# ---- 3. check: do our rules reproduce the cleaned CSVs in data/? ----
# looks for the scaled files first (what the notebook trained on), then the unscaled ones
candidates = [("scaled", "train_scaled_cleanedREGn.csv", "test_scaled_cleanedREGn.csv"),
              ("unscaled", "train_cleanedREGn.csv", "test_cleanedREGn.csv")]
chosen = next(((kind, DATA_DIR / tr, DATA_DIR / te) for kind, tr, te in candidates
               if (DATA_DIR / tr).exists() and (DATA_DIR / te).exists()), None)
if chosen is None:
    print("NOTE: no cleaned CSVs found in data/, so the column-by-column check is skipped. "
          "The test RMSE below is the check instead.")
else:
    kind, train_csv, test_csv = chosen
    fe = RegressionFeatures()
    F_train = fe.fit_transform(X_train, y_train)
    F_test = fe.transform(X_test)
    if kind == "scaled":
        scaler = StandardScaler().fit(F_train[SCALED_COLUMNS])

        def apply_scaler(F):
            scaled = pd.DataFrame(scaler.transform(F[SCALED_COLUMNS]),
                                  columns=SCALED_COLUMNS, index=F.index)
            return F.drop(columns=SCALED_COLUMNS).join(scaled)[FEATURE_COLUMNS]

        F_train, F_test = apply_scaler(F_train), apply_scaler(F_test)

    ok = True
    for label, F, y, csv_path in [("train", F_train, y_train, train_csv),
                                  ("test", F_test, y_test, test_csv)]:
        csv = pd.read_csv(csv_path)
        if len(csv) != len(F):
            print(f"MISMATCH {label}: {len(F)} rows here vs {len(csv)} in {csv_path.name}")
            ok = False
            continue
        if F.isna().any().any():
            print(f"MISSING values in {label} features:", F.columns[F.isna().any()].tolist())
            ok = False
            continue
        diff = np.abs(F.to_numpy(float) - csv[FEATURE_COLUMNS].to_numpy(float))
        per_col = pd.Series(diff.max(axis=0), index=FEATURE_COLUMNS)
        bad = per_col.drop("Agent_te")
        bad = bad[bad > 1e-6]
        adr_same = np.allclose(y.to_numpy(), csv["ADR"].to_numpy())
        print(f"{label} ({csv_path.name}): ADR rows aligned = {adr_same}, "
              f"max Agent_te difference = {per_col['Agent_te']:.3f}")
        if len(bad) or not adr_same:
            print("   columns that do not match:", list(bad.index))
            ok = False
    if ok:
        print("Feature check passed: all columns match the CSV files.")
    else:
        print("WARNING: some columns differ from the CSV files. The CSVs may be older "
              "than H2.csv. The test RMSE below decides if the model is usable.")

# ---- 4. train the pipeline on the RAW rows ----
X_train, X_test = X_train[RAW_COLUMNS], X_test[RAW_COLUMNS]
steps = [("features", RegressionFeatures())]
if best_name == "KNN":   # distance-based, so it needs the same scaling as the notebook
    steps.append(("scale", ColumnTransformer(
        [("scale", StandardScaler(), SCALED_COLUMNS)], remainder="passthrough")))
steps.append(("model", ESTIMATORS[best_name](**params)))
pipe = Pipeline(steps)
pipe.fit(X_train, y_train)
rmse = float(np.sqrt(mean_squared_error(y_test, pipe.predict(X_test))))
expected = float(best_row["test_rmse"])
print(f"Pipeline test RMSE: {rmse:.3f} (model_comparison.csv says {expected:.3f})")
if abs(rmse - expected) > 1.0:
    print("WARNING: the RMSE differs by more than 1.0 from the notebook result. "
          "Do not use this model yet, send me these lines.")
else:
    print("RMSE matches the notebook result, so the preprocessing is correct.")

# ---- 5. save the pipeline ----
path = ARTIFACTS_DIR / "regression_pipeline.joblib"
joblib.dump(pipe, path, compress=3)
print(f"Saved {path.name}: {path.stat().st_size / 1e6:.1f} MB")
reloaded = joblib.load(path)
sample = X_test.head(5)
print("Reloaded pipeline gives the same predictions:",
      bool(np.allclose(reloaded.predict(sample), pipe.predict(sample))))
print("Example: predicted ADR", round(float(reloaded.predict(sample.head(1))[0]), 2),
      "| actual", float(y_test.iloc[0]))

# ---- 6. regression_inputs.json: what the form is allowed to offer ----
spec = {}
for col in RAW_COLUMNS:
    s = X_train[col].dropna()
    if pd.api.types.is_numeric_dtype(s):
        spec[col] = {"type": "int", "min": int(s.min()), "max": int(s.max())}
    else:
        spec[col] = {"type": "category",
                     "values": sorted(s.astype(str).unique().tolist())}
spec["ArrivalDateMonth"] = {"type": "category", "values": MONTHS}
spec["Meal"] = {"type": "category", "values": MEALS}
spec["ReservedRoomType"] = {"type": "category", "values": sorted(ROOM_TIER)}
spec["MarketSegment"]["values"] = [v for v in spec["MarketSegment"]["values"]
                                   if v != "Undefined"]
top = X_train["Country"].value_counts().head(15).index.astype(str).tolist()
spec["Country"] = {"type": "category", "values": top + ["Other"]}
agents = [str(a) for a in pipe.named_steps["features"].te_.categories_[0]]
agents.sort(key=lambda a: (a != "No Agent", 0.0 if a == "No Agent" else float(a)))
spec["Agent"] = {"type": "category", "values": agents}

inputs_path = ARTIFACTS_DIR / "regression_inputs.json"
inputs_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
print(f"Saved {inputs_path.name} with {len(spec)} input fields")