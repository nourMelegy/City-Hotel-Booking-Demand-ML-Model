# %% [markdown]
# ## Install the Core Data Libraries

# %%


# %% [markdown]
# ## Install Scikit-Learn

# %%


# %% [markdown]
# ## Import Libraries and Configure Paths

# %%
import pandas as pd
import numpy as np
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "regression"

#DATA_DIR = Path("../../data")
#OUT_DIR = Path("../../outputs/regression")
OUT_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "REGpreprocessingReport_train.csv")
test_df = pd.read_csv(DATA_DIR / "REGpreprocessingReport_test.csv")

print("Training data shape:", train_df.shape)
print("Testing data shape:", test_df.shape)

display(train_df.head())

# %% [markdown]
# ## Split Features and Target for Training and Testing

# %%
X_train = train_df.drop(columns=["ADR"])
y_train = train_df["ADR"]

X_test = test_df.drop(columns=["ADR"])
y_test = test_df["ADR"]

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# %% [markdown]
# ## Import Cross-Validation and Modeling Libraries

# %%
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# %% [markdown]
# ## Cross-Validation Setup

# %%
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# %% [markdown]
# ## Define a shared cross-validation evaluation function

# %%
def evaluate_cv_model(name, model, X_train, y_train, cv):

    start = time.time()

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2"
        },
        n_jobs=1
    )

    elapsed = time.time() - start

    return {
        "Model": name,
        "MAE": -scores["test_mae"].mean(),
        "MSE": -scores["test_mse"].mean(),
        "RMSE": -scores["test_rmse"].mean(),
        "R2": scores["test_r2"].mean(),
        "Cross-validation time (s)": elapsed
    }

# %% [markdown]
# ## Baseline Models

# %%
from sklearn.ensemble import HistGradientBoostingRegressor

baseline_models = {
    "KNN": KNeighborsRegressor(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        random_state=42
    )
}

# %% [markdown]
# ## Run cross-validation and collect the baseline results

# %%
baseline_results = []

for name, model in baseline_models.items():

    print(f"Evaluating {name}...")

    result = evaluate_cv_model(
        name,
        model,
        X_train,
        y_train,
        cv
    )

    baseline_results.append(result)

baseline_results_df = pd.DataFrame(baseline_results)

print(
    baseline_results_df
    .sort_values("RMSE")
    .to_string(index=False)
)

# %% [markdown]
# ## PCA Pipeline
# Each pipeline performs these steps in order:
# 1. Learn PCA components from the training portion of a fold.
# 2. Transform that fold's training features.
# 3. Train the regression model on the transformed features.
# 4. Transform the validation features using the same PCA transformation.
# 5. Evaluate the predictions on that validation fold.

# %%
pca_models = {
    "KNN + PCA": Pipeline([
        ("pca", PCA(
            n_components=0.95,
            svd_solver="full"
        )),
        ("model", KNeighborsRegressor())
    ]),

    "Random Forest + PCA": Pipeline([
        ("pca", PCA(
            n_components=0.95,
            svd_solver="full"
        )),
        ("model", RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        ))
    ])
}

# %% [markdown]
# ## Train and evaluate the PCA models using cross-validation

# %%
pca_results = []

for name, model in pca_models.items():

    print(f"Evaluating {name}...")

    result = evaluate_cv_model(
        name,
        model,
        X_train,
        y_train,
        cv
    )

    pca_results.append(result)

pca_results_df = pd.DataFrame(pca_results)

print(
    pca_results_df
    .sort_values("RMSE")
    .to_string(index=False)
)

# %% [markdown]
# ## Explained Variance

# %%
pca_check = PCA()

pca_check.fit(X_train)

variance_df = pd.DataFrame({
    "Component": range(
        1,
        len(pca_check.explained_variance_ratio_) + 1
    ),

    "Explained Variance":
        pca_check.explained_variance_ratio_,

    "Cumulative Variance":
        np.cumsum(pca_check.explained_variance_ratio_)
})

display(variance_df)

# %% [markdown]
# ## Find out how many components PCA retained

# %%
# Determine the number of components needed to retain 95% variance

cumulative_variance = np.cumsum(
    pca_check.explained_variance_ratio_
)

n_components_95 = np.where(
    cumulative_variance >= 0.95
)[0][0] + 1

print("Original number of features:", X_train.shape[1])

print("Number of retained principal components:", n_components_95)

print(
    "Retained explained variance:",
    round(cumulative_variance[n_components_95 - 1], 4)
)

# %% [markdown]
# ## Review Feature Variance

# %%
feature_variance = X_train.var().sort_values(ascending=False)

print("Feature variances:")
print(feature_variance.to_string())

# %% [markdown]
# ## Install Matplotlib

# %%
import matplotlib
matplotlib.use("Agg")   # draw charts to files, no pop-up windows
from IPython.display import display

# %% [markdown]
# ## Plot Cumulative Explained Variance

# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(
    variance_df["Component"],
    variance_df["Cumulative Variance"],
    marker="o"
)

plt.axhline(
    y=0.95,
    color="red",
    linestyle="--",
    label="95% variance"
)

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - Cumulative Explained Variance")
plt.legend()
plt.grid()

plt.show()

# %% [markdown]
# ## Create one comparison table

# %%
all_results_df = pd.concat(
    [baseline_results_df, pca_results_df],
    ignore_index=True
)

print(
    all_results_df[
        [
            "Model",
            "MAE",
            "MSE",
            "RMSE",
            "R2",
            "Cross-validation time (s)"
        ]
    ]
    .sort_values("RMSE")
    .to_string(index=False)
)

# %% [markdown]
# ## KNN Tuning

# %%
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
import time

# %% [markdown]
# ## 1. Defining the hyperparameter search space

# %%
knn_param_grid = {
    "n_neighbors": [3, 5, 7, 9, 11, 15, 20],
    "weights": ["uniform", "distance"],
    "p": [1, 2]
}

# %% [markdown]
# ## 2. Creating the GridSearchCV object

# %%
knn_grid_search = GridSearchCV(
    estimator=KNeighborsRegressor(),
    param_grid=knn_param_grid,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    refit="RMSE",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    return_train_score=True
)

# %% [markdown]
# ## 3. hyperparameter search

# %%
start = time.time()

knn_grid_search.fit(X_train, y_train)

knn_tuning_time = time.time() - start

print("KNN tuning completed!")
print("Tuning time:", round(knn_tuning_time, 2), "seconds")

# %% [markdown]
# ## 4. Compare the configurations

# %%
knn_results = pd.DataFrame(knn_grid_search.cv_results_)

knn_results = knn_results[
    [
        "params",
        "mean_test_MAE",
        "mean_test_MSE",
        "mean_test_RMSE",
        "mean_test_R2",
        "rank_test_RMSE"
    ]
].copy()

knn_results["MAE"] = -knn_results["mean_test_MAE"]
knn_results["MSE"] = -knn_results["mean_test_MSE"]
knn_results["RMSE"] = -knn_results["mean_test_RMSE"]
knn_results["R2"] = knn_results["mean_test_R2"]

knn_results = knn_results[
    ["params", "MAE", "MSE", "RMSE", "R2", "rank_test_RMSE"]
]

knn_results = knn_results.sort_values("RMSE")

display(knn_results)

# %% [markdown]
# ## 5. Display the best configuration

# %%
print("Best KNN Parameters:")
print(knn_grid_search.best_params_)

print("\nBest Cross-Validation RMSE:")
print(round(-knn_grid_search.best_score_, 4))

# %% [markdown]
# ## 6. Create the baseline vs tuned KNN comparison table.

# %%
def baseline_scores(model_name):
    """Read a model's baseline CV scores from baseline_results_df."""
    row = baseline_results_df.loc[baseline_results_df["Model"] == model_name].iloc[0]
    return {m: row[m] for m in ["MAE", "MSE", "RMSE", "R2"]}


def tuned_scores(search):
    """Read the best configuration's CV scores from a fitted GridSearchCV / RandomizedSearchCV."""
    i = search.best_index_
    res = search.cv_results_
    return {
        "MAE": -res["mean_test_MAE"][i],
        "MSE": -res["mean_test_MSE"][i],
        "RMSE": -res["mean_test_RMSE"][i],
        "R2": res["mean_test_R2"][i],
    }


def build_comparison(label, baseline_name, search):
    return pd.DataFrame([
        {"Model": f"{label} Baseline", **baseline_scores(baseline_name)},
        {"Model": f"{label} Tuned", **tuned_scores(search)},
    ])


knn_comparison = build_comparison("KNN", "KNN", knn_grid_search)
display(knn_comparison)

# %% [markdown]
# ## Decision Tree Tuning

# %% [markdown]
# ## 1. Define the hyperparameter search space

# %%

dt_param_grid = {
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 10, 20],
    "min_samples_leaf": [1, 2, 5],
    "max_features": [None, "sqrt"]
}


# %% [markdown]
# ## 2. Configure GridSearchCV

# %%

dt_grid_search = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid=dt_param_grid,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    refit="RMSE",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    return_train_score=True
)


# %% [markdown]
# ## 3. hyperparameter search

# %%

start = time.time()

dt_grid_search.fit(X_train, y_train)

dt_tuning_time = time.time() - start

print("Decision Tree tuning completed!")
print("Tuning time:", round(dt_tuning_time, 2), "seconds")


# %% [markdown]
# ## 4. Compare the configurations

# %%

dt_results = pd.DataFrame(dt_grid_search.cv_results_)

dt_results = dt_results[
    [
        "params",
        "mean_test_MAE",
        "mean_test_MSE",
        "mean_test_RMSE",
        "mean_test_R2",
        "rank_test_RMSE"
    ]
].copy()

dt_results["MAE"] = -dt_results["mean_test_MAE"]
dt_results["MSE"] = -dt_results["mean_test_MSE"]
dt_results["RMSE"] = -dt_results["mean_test_RMSE"]
dt_results["R2"] = dt_results["mean_test_R2"]

dt_results = dt_results[
    ["params", "MAE", "MSE", "RMSE", "R2", "rank_test_RMSE"]
]

dt_results = dt_results.sort_values("RMSE")

display(dt_results)


# %% [markdown]
# ## 5. Display the best configuration

# %%

print("Best Decision Tree Parameters:")
print(dt_grid_search.best_params_)

best_dt_rmse = -dt_grid_search.best_score_

print("Best CV RMSE:", best_dt_rmse)


# %% [markdown]
# ## 6. Create the baseline vs tuned Decision Tree comparison table.

# %%
best_dt_model = dt_grid_search.best_estimator_

dt_comparison = build_comparison("Decision Tree", "Decision Tree", dt_grid_search)
display(dt_comparison)


# %% [markdown]
# ## Random Forest Hyperparameter Tuning

# %% [markdown]
# ## 1. Define the hyperparameter search space

# %%

rf_param_distributions = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 10, 20, 30, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5, 1.0]
}


# %% [markdown]
# ## 2. Configure RandomizedSearchCV

# %%

from sklearn.model_selection import RandomizedSearchCV


rf_random_search = RandomizedSearchCV(
    estimator=RandomForestRegressor(
        random_state=42,
        n_jobs=1
    ),
    param_distributions=rf_param_distributions,
    n_iter=30,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    refit="RMSE",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    random_state=42,
    return_train_score=True
)


# %% [markdown]
# ## 3. hyperparameter search

# %%

start = time.time()

rf_random_search.fit(X_train, y_train)

rf_tuning_time = time.time() - start

print("Random Forest tuning completed!")
print("Tuning time:", round(rf_tuning_time, 2), "seconds")


# %% [markdown]
# ## 4. Compare the configurations

# %%

rf_results = pd.DataFrame(rf_random_search.cv_results_)

rf_results = rf_results[
    [
        "params",
        "mean_test_MAE",
        "mean_test_MSE",
        "mean_test_RMSE",
        "mean_test_R2",
        "rank_test_RMSE"
    ]
].copy()

rf_results["MAE"] = -rf_results["mean_test_MAE"]
rf_results["MSE"] = -rf_results["mean_test_MSE"]
rf_results["RMSE"] = -rf_results["mean_test_RMSE"]
rf_results["R2"] = rf_results["mean_test_R2"]

rf_results = rf_results[
    ["params", "MAE", "MSE", "RMSE", "R2", "rank_test_RMSE"]
]

rf_results = rf_results.sort_values("RMSE")

display(rf_results)


# %% [markdown]
# ## 5. Display the best configuration

# %%

print("Best Random Forest Parameters:")
print(rf_random_search.best_params_)

best_rf_rmse = -rf_random_search.best_score_

print("Best CV RMSE:", best_rf_rmse)


# %% [markdown]
# ## 6. Create the baseline vs tuned Random Forest comparison table.

# %%
best_rf_model = rf_random_search.best_estimator_

rf_comparison = build_comparison("Random Forest", "Random Forest", rf_random_search)
display(rf_comparison)


# %% [markdown]
# ## Hist Gradient Boosting Hyperparameter Tuning

# %%
hgb_param_distributions = {
    "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "max_iter": [200, 400, 600],
    "max_depth": [None, 6, 10, 15],
    "max_leaf_nodes": [31, 63, 127],
    "min_samples_leaf": [10, 20, 40],
    "l2_regularization": [0.0, 0.1, 1.0],
}

hgb_random_search = RandomizedSearchCV(
    estimator=HistGradientBoostingRegressor(random_state=42),
    param_distributions=hgb_param_distributions,
    n_iter=30,
    scoring={
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    },
    refit="RMSE",
    cv=cv,
    n_jobs=-1,
    verbose=2,
    random_state=42,
    return_train_score=True
)

start = time.time()
hgb_random_search.fit(X_train, y_train)
hgb_tuning_time = time.time() - start

print("Hist Gradient Boosting tuning completed!")
print("Tuning time:", round(hgb_tuning_time, 2), "seconds")
print("Best settings:", hgb_random_search.best_params_)
print("Best CV RMSE:", -hgb_random_search.best_score_)

# %% [markdown]
# ## Compare the Configuration

# %%
hgb_results = pd.DataFrame(hgb_random_search.cv_results_)[
    ["params", "mean_test_MAE", "mean_test_MSE",
     "mean_test_RMSE", "mean_test_R2", "rank_test_RMSE"]
].copy()

hgb_results["MAE"] = -hgb_results["mean_test_MAE"]
hgb_results["MSE"] = -hgb_results["mean_test_MSE"]
hgb_results["RMSE"] = -hgb_results["mean_test_RMSE"]
hgb_results["R2"] = hgb_results["mean_test_R2"]

hgb_results = hgb_results[
    ["params", "MAE", "MSE", "RMSE", "R2", "rank_test_RMSE"]
].sort_values("RMSE")

display(hgb_results)

# %% [markdown]
# ## Create the baseline vs tuned hgb comparison table.

# %%
best_hgb_model = hgb_random_search.best_estimator_

hgb_comparison = build_comparison(
    "Hist Gradient Boosting", "Hist Gradient Boosting", hgb_random_search)
display(hgb_comparison)

# %% [markdown]
# ## Comparison Table

# %%
final_comparison = pd.concat(
    [knn_comparison, dt_comparison, rf_comparison, hgb_comparison],
    ignore_index=True
)
display(final_comparison.sort_values("RMSE"))

# %% [markdown]
# ## Test Set Evaluation

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def test_scores(model):
    """Score a fitted model on the held-out test set."""
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_test, pred),
    }


tuned_models = {
    "KNN Tuned": knn_grid_search.best_estimator_,
    "Decision Tree Tuned": dt_grid_search.best_estimator_,
    "Random Forest Tuned": rf_random_search.best_estimator_,
    "Hist Gradient Boosting Tuned": hgb_random_search.best_estimator_,
}

test_results = pd.DataFrame(
    [{"Model": name, **test_scores(model)} for name, model in tuned_models.items()]
)

# Compare against the CV RMSE already in final_comparison
cv_rmse = (
    final_comparison[final_comparison["Model"].str.contains("Tuned")]
    .set_index("Model")["RMSE"]
)

test_results = test_results.rename(columns={"RMSE": "Test RMSE"})
test_results["CV RMSE"] = test_results["Model"].map(cv_rmse)
test_results["Gap (Test - CV)"] = test_results["Test RMSE"] - test_results["CV RMSE"]

display(test_results.sort_values("Test RMSE"))

# %% [markdown]
# ## Save Results

# %%
final_comparison.to_csv(OUT_DIR / "cv_comparison.csv", index=False)
test_results.to_csv(OUT_DIR / "test_results.csv", index=False)

# %% [markdown]
# ## Prepare Held-Out Test Scoring

# %%
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def holdout_scores(model):
    pred = model.predict(X_test)
    return {
        "test_mae": mean_absolute_error(y_test, pred),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_r2": r2_score(y_test, pred),
    }


searches = {
    "KNN": knn_grid_search,
    "Decision Tree": dt_grid_search,
    "Random Forest": rf_random_search,
    "Hist Gradient Boosting": hgb_random_search,
}

rows = []
for name, search in searches.items():
    # baseline: train on the full training set and time it
    base = clone(baseline_models[name])
    t0 = time.time()
    base.fit(X_train, y_train)
    base_time = time.time() - t0

    b = baseline_scores(name)
    rows.append({
        "model": name, "config": "baseline",
        "cv_mae": b["MAE"], "cv_rmse": b["RMSE"], "cv_r2": b["R2"],
        **holdout_scores(base),
        "train_time_sec": base_time,
    })

    t = tuned_scores(search)
    rows.append({
        "model": name, "config": "tuned",
        "cv_mae": t["MAE"], "cv_rmse": t["RMSE"], "cv_r2": t["R2"],
        **holdout_scores(search.best_estimator_),
        "train_time_sec": search.refit_time_,
    })

model_comparison = pd.DataFrame(rows)
model_comparison.to_csv(OUT_DIR / "model_comparison.csv", index=False)
display(model_comparison)

# %% [markdown]
# ## Select the Winner and Write the Result Files

# %%
import json

# --- Pick the winner: the tuned model with the lowest CV RMSE ---
tuned_rows = model_comparison[model_comparison["config"] == "tuned"]
best_name = tuned_rows.loc[tuned_rows["cv_rmse"].idxmin(), "model"]
best_model = searches[best_name].best_estimator_
print("Selected model:", best_name)


# --- best_params.json ---
def json_safe(o):
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


search_spaces = {
    "KNN": knn_param_grid,
    "Decision Tree": dt_param_grid,
    "Random Forest": rf_param_distributions,
    "Hist Gradient Boosting": hgb_param_distributions,
}

best_params = {
    "metric": (
        "RMSE (neg_root_mean_squared_error), mean over "
        f"{cv.n_splits}-fold KFold (shuffle={cv.shuffle}, random_state={cv.random_state})"
    ),
    "models": {
        name: {
            "search_method": type(search).__name__,
            "n_iter": getattr(search, "n_iter", None),
            "search_space": json_safe(search_spaces[name]),
            "best_params": json_safe(search.best_params_),
            "best_cv_rmse": float(-search.best_score_),
        }
        for name, search in searches.items()
    },
}

with open(OUT_DIR / "best_params.json", "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=2)


# --- selected_model.txt ---
base_row = model_comparison[
    (model_comparison["model"] == best_name) & (model_comparison["config"] == "baseline")
].iloc[0]
best_row = tuned_rows[tuned_rows["model"] == best_name].iloc[0]

text = (
    f"Selected model: {best_name} (tuned).\n"
    f"Reason: lowest cross-validated RMSE of the {len(searches)} tuned models "
    f"({best_row['cv_rmse']:.2f}, R2 {best_row['cv_r2']:.3f}); "
    f"tuning improved it from {base_row['cv_rmse']:.2f}.\n"
    f"Held-out test: RMSE {best_row['test_rmse']:.2f}, "
    f"MAE {best_row['test_mae']:.2f}, R2 {best_row['test_r2']:.3f}.\n"
)

(OUT_DIR / "selected_model.txt").write_text(text, encoding="utf-8")
print(text)

# %% [markdown]
# ## create the three charts: 
# Predicted vs actual: a cloud of dots with a red dashed diagonal line. The closer the dots are to the line, the better the model.
# Residuals: the left chart shows the errors, and the right chart shows how the errors are spread. A good model has errors centered around 0.
# Feature importance: a bar chart of the 15 columns the model relies on most. It only appears for Random Forest or Decision Tree. If your winner is KNN, you'll see the "skipped" message instead, which is fine because your teammate wrote "if the model supports it".

# %%
import matplotlib.pyplot as plt

pred = best_model.predict(X_test)
resid = y_test.to_numpy() - pred

# 1) predicted_vs_actual.png
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, pred, alpha=0.3, s=10)
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ax.plot(lims, lims, "r--", label="Perfect prediction")
ax.set_xlabel("Actual ADR")
ax.set_ylabel("Predicted ADR")
ax.set_title(f"Predicted vs actual - {best_name} (test set)")
ax.legend()
fig.savefig(OUT_DIR / "predicted_vs_actual.png", dpi=150, bbox_inches="tight")
plt.show()

# 2) residuals.png
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(pred, resid, alpha=0.3, s=10)
axes[0].axhline(0, color="r", linestyle="--")
axes[0].set_xlabel("Predicted ADR")
axes[0].set_ylabel("Residual (actual - predicted)")
axes[0].set_title("Residuals vs predicted")
axes[1].hist(resid, bins=50)
axes[1].set_xlabel("Residual")
axes[1].set_ylabel("Count")
axes[1].set_title("Residual distribution")
fig.savefig(OUT_DIR / "residuals.png", dpi=150, bbox_inches="tight")
plt.show()

# 3) feature_importance.png (only if the model supports it)
final_est = best_model.steps[-1][1] if hasattr(best_model, "steps") else best_model
if hasattr(final_est, "feature_importances_"):
    imp = (
        pd.Series(final_est.feature_importances_, index=X_train.columns)
        .nlargest(15)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top 15 feature importances - {best_name}")
    fig.savefig(OUT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print(f"{best_name} has no feature importances, so feature_importance.png is skipped.")


