"""Hyperparameter search (command: tune). Uses the TRAIN data only."""
# Which combination of hyperparameters gives the best cross-validation PR-AUC?

import json
import time

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from .common import CV5, MODELS, OUTPUTS, SCORING, SEED, load_data, make_pipe

# make numpy values safe for JSON.


def _clean(o):
    # if if the object o has an .item()(like np.int64, np.float64, np.bool_)
    # converts it into a standard Python int, float, or bool, which JSON accepts
    return o.item() if hasattr(o, "item") else str(o)


def tune(model_key, n_iter=None):
    spec = MODELS[model_key]
    # the test file is NOT loaded into the search
    X_train, y_train, _, _ = load_data()

    # encoder + optional scaler + model
    pipe = make_pipe(spec["make"](), spec["scale"])

    # "model__" means: this setting belongs to the pipeline step called "model"
    # step_name__parameter_name
    space = {}
    for k, v in spec["space"].items():
        space[f"model__{k}"] = v

    n_iter = n_iter or spec["n_iter"]

    search = RandomizedSearchCV(
        pipe,
        space,
        n_iter=n_iter,
        cv=CV5,
        scoring=SCORING,  # Calculate all the defined evaluation metrics
        refit="pr_auc",  # the winner is the one with the best PR-AUC
        n_jobs=-1,
        random_state=SEED,
        verbose=1)

    start = time.time()
    # .fit perform
    # - Random hyperparameter selection.
    # - Cross-validation.
    # - Preprocessing.
    # - Model fitting.
    # - Metric calculation.
    # - Best-parameter selection.
    search.fit(X_train, y_train)
    seconds = time.time() - start

    best = {}
    for k, v in search.best_params_.items():
        best[k.removeprefix("model__")] = v

    print(
        f"\n{spec['label']} | best CV PR-AUC: {search.best_score_:.4f} | {seconds:.0f} sec")
    print("best settings:", best)

    # CSV files creation
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(search.cv_results_).to_csv(
        OUTPUTS / f"classification_tuning_{model_key}.csv", index=False)

    summary = {"model": model_key,
               "search_space": spec["space"],
               "n_iter": n_iter,
               "metric": "pr_auc (average_precision), 5-fold CV on train",
               "best_params": best,
               "best_cv_pr_auc": search.best_score_,
               "tune_time_sec": seconds}

    with open(OUTPUTS / f"classification_best_params_{model_key}.json", "w") as f:
        json.dump(summary, f, indent=2, default=_clean)
    print("saved tuning table and best settings in outputs/")

# What files does tuning produce?
# outputs/
# classification_tuning_random_forest.csv
# classification_tuning_xgboost.csv
# classification_tuning_mlp.csv
# classification_best_params_random_forest.json
# classification_best_params_xgboost.json
# classification_best_params_mlp.json
