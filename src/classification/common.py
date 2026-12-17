"""Shared pieces for the classification
Everything the other classification files need 
paths, data loading, the model list, the pipeline, and the metrics.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from xgboost import XGBClassifier

SEED = 42
TARGET = "IsCanceled"
DEPLOYED_MODEL = "ensemble"  # the model used by default unless --model is given

# project root (folder with main.py)
ROOT = Path(__file__).resolve().parents[2]
# Folder containing the datasets
DATA_DIR = ROOT / "src" / "data" / "classificationdata"
TRAIN_PATH = DATA_DIR / "H2_classification_train_with_agent.csv"  # Training CSV
TEST_PATH = DATA_DIR / "H2_classification_test_with_agent.csv"  # Testing CSV
ARTIFACTS = ROOT / "artifacts"  # saved models
OUTPUTS = ROOT / "outputs" / "classification" # Where result files are saved

# same 5-fold split everywhere, so every comparison is fair
CV5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# These are the possible classification thresholds to test later
# 0.10, 0.11, 0.12, ... 0.89, 0.90
THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.01), 2)

# For each model: how to build it
# its default (best tuned) settings
MODELS = {
    "random_forest": {
        "label": "RandomForest",
        "scale": False,
        #lambda creates a small anonymous function (a function without a name)
        #**p allows the function to accept multiple keyword arguments
        #p = {"n_estimators": 200,"max_depth": 20, "min_samples_leaf": 1}
        "make": lambda **p: RandomForestClassifier(random_state=SEED, n_jobs=-1, **p),
        # Initial/best settings
        # Number of decision trees, Maximum depth of each decision tree, Minimum number of training samples required in a leaf node
        "default_params": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 1},

        # Hyperparameter values to explore by RandomizedSearchCV
        "space": {"n_estimators": [100, 200, 300, 500],
                  "max_depth": [10, 20, 30, None],
                  "min_samples_leaf": [1, 2, 5, 10]},
        "n_iter": 20,  # Number of random combinations to test by RandomizedSearchCV
    },
    "xgboost": {
        "label": "XGBoost",
        "scale": False,
        "make": lambda **p: XGBClassifier(random_state=SEED, eval_metric="logloss", **p),
        # Initial/best settings

        "default_params": {"n_estimators": 200, "max_depth": 8, "learning_rate": 0.1},

        # Hyperparameter values to explore by RandomizedSearchCV
        "space": {"n_estimators": [200, 400, 600],
                  "max_depth": [3, 4, 6, 8],
                  "learning_rate": [0.03, 0.05, 0.1, 0.2]},
        "n_iter": 20,  # Number of random combinations to test by RandomizedSearchCV
    },
    "mlp": {
        "label": "MLP",
        # Because MLP is a neural network that is sensitive to feature scales
        "scale": True,
        "make": lambda **p: MLPClassifier(max_iter=300, early_stopping=True,
                                          random_state=SEED, **p),
        # Initial/best settings

        "default_params": {"hidden_layer_sizes": (100, 50), "alpha": 0.1, "learning_rate_init": 0.003},

        # Hyperparameter values to explore by RandomizedSearchCV
        "space": {"hidden_layer_sizes": [(50,), (100,), (100, 50), (64, 32)],
                  "alpha": [1e-4, 1e-3, 1e-2, 1e-1],
                  "learning_rate_init": [1e-3, 3e-3, 1e-2]},
        "n_iter": 10,  # Number of random combinations to test by RandomizedSearchCV
    },
}


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    train.columns = train.columns.str.strip()
    test.columns = test.columns.str.strip()

    # Agent_te was made by the preprocessing team; dropped it and encode Agent
    # inside the pipeline instead (so the encoding never sees the test labels)
    # the problem of XGboost
    X_train = train.drop(columns=[TARGET, "Agent_te"])
    X_test = test.drop(columns=[TARGET, "Agent_te"])
    X_train["Agent"] = X_train["Agent"].astype(str)
    X_test["Agent"] = X_test["Agent"].astype(str)
    return X_train, train[TARGET], X_test, test[TARGET]


# el scaling w el agent encodingg
# scale for MLP bas
# encoding for agent la kolo
def make_pipe(estimator, scale=False):

    # ColumnTransformer: It allows you to apply different preprocessing operations to different column
    # - Apply TargetEncoder to Agent.
    # - Leave all other columns unchanged.
    encoder = ColumnTransformer(
        # TargetEncoder replaces categorical values with values based on their relationship with the target
        [("agent", TargetEncoder(target_type="binary",
                                 smooth="auto",
                                 cv=5,
                                 random_state=SEED),
          ["Agent"])],
        remainder="passthrough")  # every other column passes through
    steps = [("enc", encoder)]
    if scale:
        # StandardScaler: transforms each value x into a z-score
        steps.append(("scaler", StandardScaler()))

    steps.append(("model", estimator))
    return Pipeline(steps)

# custom metric: Weighted Harmonic Mean
# want to identify canceled bookings-> so missing a cancellation (FN) is particularly costly.
# also want the model to correctly identify bookings that will not be canceled.
# The metric balances both objectives while prioritizing recall.
# gives Recall twice the importance of Specificity
def weighted_hm(y_true, y_pred, w_recall=2, w_spec=1):
    recall = recall_score(y_true, y_pred, pos_label=1)
    spec = recall_score(y_true, y_pred, pos_label=0)
    if recall == 0 or spec == 0:
        return 0.0
    return (w_recall + w_spec) / (w_recall / recall + w_spec / spec)


SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    # The weighted_hm function is passed as an argument to the make_scorer() function, which returns a scorer object
    "hm_1_1": make_scorer(weighted_hm, w_recall=1, w_spec=1),
    "hm_2_1": make_scorer(weighted_hm, w_recall=2, w_spec=1),
    "hm_3_1": make_scorer(weighted_hm, w_recall=3, w_spec=1),
}


def best_threshold(y_true, proba):
    best_score = -float("inf")
    best_t = THRESHOLDS[0]

    for t in THRESHOLDS:
        score = weighted_hm(y_true, (proba >= t).astype(int), 2, 1)
        if score > best_score:
            best_score = score
            best_t = t

    return float(best_t)

def metrics_row(y_true, proba, threshold):
    # Converts probabilities into final predictions
    pred = (proba >= threshold).astype(int)
    # Extracts the four confusion matrix values
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, pred),
        "hm_2_1": weighted_hm(y_true, pred, 2, 1),
        "roc_auc": roc_auc_score(y_true, proba),
        # Multiply the precision by the change in recall at each step, then sum all the products.
        "pr_auc": average_precision_score(y_true, proba),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }
