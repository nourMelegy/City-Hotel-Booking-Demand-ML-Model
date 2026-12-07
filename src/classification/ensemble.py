"""Weighted-vote ensemble: Random Forest 40% + XGBoost 40% + Extra Trees 20%.

The three models are saved as three pipelines. At prediction time we load them,
average their cancel probabilities with the weights, and apply the saved threshold.
"""
import json
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import cross_val_predict

from .common import ARTIFACTS, CV5, MODELS, SEED, best_threshold, load_data, make_pipe
from .train import load_params

ENSEMBLE_KEY = "ensemble"
LABEL = "Ensemble (RF 40% + XGB 40% + ET 20%)"
WEIGHTS = {"random_forest": 0.4, "xgboost": 0.4, "extra_trees": 0.2}

# Extra Trees settings (the same ones used in the notebook)
ET_PARAMS = {"n_estimators": 500, "max_features": "sqrt",
             "min_samples_leaf": 2, "class_weight": "balanced"}


#makes the same pipeline used in the notebook.
#RF and XGB use your tuned settings from outputs/. Extra Trees uses fixed settings.
def build_member(key):
    """One full pipeline (Agent encoder + model) for one member of the ensemble."""
    if key == "extra_trees":
        return make_pipe(ExtraTreesClassifier(random_state=SEED, n_jobs=-1, **ET_PARAMS))
    spec = MODELS[key]
    params, _ = load_params(key)                 # tuned settings if they exist
    return make_pipe(spec["make"](**params), spec["scale"])


#a small wrapper with one method, predict_proba. 
# It averages the 3 cancel probabilities using the weights. 
# Because it looks like a normal model, evaluate and predict can use it unchanged
class EnsembleModel:
    """Acts like a normal model: predict_proba(X) returns [P(not canceled), P(canceled)]."""

    def __init__(self, pipes, weights):
        self.pipes = pipes
        self.weights = weights

    def predict_proba(self, X):
        p_cancel = sum(self.weights[k] * self.pipes[k].predict_proba(X)[:, 1]
                       for k in self.pipes)
        return np.column_stack([1 - p_cancel, p_cancel])


#gets OOF probabilities on the train file, blends them, 
#picks the threshold (hm_2_1 rule), fits the 3 models on all train data and saves them
def train_ensemble():
    X_train, y_train, _, _ = load_data()         # the test file is NOT loaded

    # 1) out-of-fold probabilities of each member (train data only)
    oof = {}
    for key in WEIGHTS:
        print(f"Out-of-fold predictions for {key} ...")
        oof[key] = cross_val_predict(build_member(key), X_train, y_train,
                                     cv=CV5, method="predict_proba")[:, 1]

    # 2) blend them with the weights, then pick the threshold (same rule as before)
    blended = sum(w * oof[k] for k, w in WEIGHTS.items())
    threshold = best_threshold(y_train, blended)
    print("Chosen threshold:", threshold)

    # 3) fit each member on ALL train data and save it
    ARTIFACTS.mkdir(exist_ok=True)
    start = time.time()
    for key in WEIGHTS:
        print("Fitting", key, "...")
        pipe = build_member(key).fit(X_train, y_train)
        joblib.dump(pipe, ARTIFACTS /
                    f"classification_{ENSEMBLE_KEY}_{key}.joblib")
    fit_seconds = time.time() - start

    # 4) save the info file (same keys as the single models, plus the weights)
    meta = {
        "model": ENSEMBLE_KEY, "label": LABEL, "weights": WEIGHTS,
        "extra_trees_params": ET_PARAMS, "threshold": threshold,
        "threshold_rule": "best weighted harmonic mean of recall and specificity "
                          "(recall counts double), on blended out-of-fold train predictions",
        "feature_columns": list(X_train.columns),
        "known_agents": sorted(X_train["Agent"].unique().tolist()),
        "train_rows": int(len(X_train)), "seed": SEED,
        "fit_time_sec": round(fit_seconds, 2), "sklearn_version": sklearn.__version__,
    }
    with open(ARTIFACTS / f"classification_{ENSEMBLE_KEY}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved the ensemble in artifacts/ (threshold = {threshold})")


def load_ensemble():
    """Load the 3 saved pipelines. Returns (model, meta) like load_artifact does."""
    meta_path = ARTIFACTS / f"classification_{ENSEMBLE_KEY}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            "No saved ensemble. Run: python main.py train --task classification --model ensemble")
    with open(meta_path) as f:
        meta = json.load(f)
    pipes = {k: joblib.load(ARTIFACTS / f"classification_{ENSEMBLE_KEY}_{k}.joblib")
             for k in meta["weights"]}
    return EnsembleModel(pipes, meta["weights"]), meta
