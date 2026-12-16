"""Score saved models on the TEST file (commands: evaluate)."""

from .common import ARTIFACTS, MODELS, OUTPUTS, load_data
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
import matplotlib.pyplot as plt
import json

import joblib
import matplotlib

from .ensemble import load_ensemble, ensemble_predict_proba
from .common import metrics_row
from .ensemble import LABEL

matplotlib.use("Agg")  # draw to files

#Its purpose is to load a saved model and its metadata
def load_artifact(model_key):

    if model_key == "ensemble":
        return load_ensemble()

    model_path = ARTIFACTS / f"classification_{model_key}.joblib"
    meta_path = ARTIFACTS / f"classification_{model_key}_meta.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved model for '{model_key}'. Run: "
            f"python main.py train --task classification --model {model_key}"
        )

    with open(meta_path) as f:
        meta = json.load(f)

    return joblib.load(model_path), meta


def evaluate(model_key="all"):

    if model_key == "all":
        keys = list(MODELS) + ["ensemble"]
    else:
        keys = [model_key]
    _, _, X_test, y_test = load_data()

    rows = []
    for key in keys:
        try:
            pipe, meta = load_artifact(key)
        except FileNotFoundError as e:
            print("skipping", key, "->", e)
            continue
        if key == "ensemble":
            proba = ensemble_predict_proba(pipe,meta["weights"],X_test[meta["feature_columns"]])[:, 1]
        else:
            proba = pipe.predict_proba(X_test[meta["feature_columns"]])[:, 1]

        for version, t in [("threshold 0.50", 0.50), ("saved threshold", meta["threshold"])]:
            rows.append(
                #mara 0.5 thershold w mara el best thershold el saved
                {"model": meta["label"], "version": version, **metrics_row(y_test, proba, t)})

        # confusion matrix picture at the saved threshold
        fig, ax = plt.subplots(figsize=(4.5, 4))

        ConfusionMatrixDisplay.from_predictions(
            y_test, 
            (proba >= meta["threshold"]).astype(int), 
            ax=ax, 
            colorbar=False)
        ax.set_title(f"{meta['label']} (threshold {meta['threshold']:.2f})")
        fig.tight_layout()
        OUTPUTS.mkdir(exist_ok=True)
        fig.savefig(OUTPUTS / f"classification_confusion_{key}.png", dpi=150)
        plt.close(fig)

    if not rows:
        print("Nothing to evaluate. Train a model first.")
        return
    #turn list into csv
    table = pd.DataFrame(rows).round(4)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(table.to_string(index=False))
    table.to_csv(OUTPUTS / "classification_evaluate_results.csv", index=False)
    print("\nsaved outputs/classification/classification_evaluate_results.csv and the confusion matrix pictures")

#return trained models .joblib and there data(meta)
def trained_models():
    keys = []
    for k in MODELS:
        model_path = ARTIFACTS / f"classification_{k}.joblib"
        if model_path.exists():
            keys.append(k)
    if (ARTIFACTS / "classification_ensemble_meta.json").exists():
        keys.insert(0, "ensemble")
    return keys


def model_label(key):
    if key == "ensemble":
        return LABEL
    return MODELS[key]["label"]
