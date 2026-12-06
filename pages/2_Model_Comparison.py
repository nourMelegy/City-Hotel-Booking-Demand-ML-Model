import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app import highlight_best_model
from src.classification.common import ARTIFACTS, DEPLOYED_MODEL, MODELS, OUTPUTS, load_data
from src.classification.evaluate import load_artifact

st.title("Model Comparison")

tab_class, tab_reg = st.tabs(
    ["Classification", "Regression"])




# ---------- helpers ----------
@st.cache_data
def read_csv(name):
    path = OUTPUTS / name
    return pd.read_csv(path) if path.exists() else None


def show_table(title, name, note=None, metric=None):
    st.subheader(title)

    if note:
        st.caption(note)

    table = read_csv(name)

    if table is None:
        st.warning(f"File not found: outputs/{name}")
    else:
        if metric:
            st.dataframe(
                highlight_best_model(table, metric),
                use_container_width=True
            )
        else:
            st.dataframe(table, use_container_width=True)


@st.cache_data
def curve_data(model_key):
    """Probabilities of one saved model on the TEST file (used only for drawing curves)."""
    pipe, meta = load_artifact(model_key)
    _, _, X_test, y_test = load_data()
    proba = pipe.predict_proba(X_test[meta["feature_columns"]])[:, 1]
    return y_test.to_numpy(), proba


# ---------- classification tab ----------
with tab_class:
    # 1) chosen model
    st.subheader("Chosen model")
    st.success(f"Deployed model: **{MODELS[DEPLOYED_MODEL]['label']}**")
    st.write(
        "- Predicted cancellation **when the booking is created**, so only information "
        "known at that moment is used.\n"
        "- Screened 8 models with 5-fold cross-validation and kept the best 3: "
        "Random Forest, XGBoost and MLP.\n"
        "- Each one was tuned with RandomizedSearchCV, scored by **PR-AUC** "
        "- Random Forest was chosen because it had the best PR-AUC and the best balance "
        "between recall and specificity on the test file.\n"
        "- The default cut-off 0.5 missed many cancellations, so we picked a lower "
        "threshold."
    )

    # 2) tables
    show_table("Baseline vs tuned (5-fold CV on train)",
               "Notebook_outputs/classification_baseline_vs_tuned_cv.csv",
               "Untuned and tuned results for each model.",
               metric="pr_auc")
    show_table("Final test results", "Notebook_outputs/classification_test_results.csv",
               metric="pr_auc")
    show_table("Test results at threshold 0.50 and at the saved threshold",
               "classification_evaluate_results.csv",  metric="recall")

    # 3) best settings
    st.subheader("Hyperparameter search")
    for key in MODELS:
        path = OUTPUTS / f"classification_best_params_{key}.json"
        if path.exists():
            with open(path) as f:
                s = json.load(f)
            with st.expander(f"{MODELS[key]['label']}: best CV PR-AUC {s['best_cv_pr_auc']:.4f}"):
                st.write("Metric:", s["metric"])
                st.write("Settings tried:", s["n_iter"])
                st.write("Search space:")
                st.json(s["search_space"])
                st.write("Best settings:")
                st.json(s["best_params"])

    # 4) confusion matrices
    st.subheader("Confusion matrices (test file)")
    pics = [OUTPUTS / f"classification_confusion_{k}.png" for k in MODELS]
    pics = [p for p in pics if p.exists()]
    if pics:
        cols = st.columns(len(pics))
        for col, p in zip(cols, pics):
            col.image(str(p), use_container_width=True)
    else:
        st.warning(
            "No pictures yet. Run: python main.py evaluate --task classification --model all")

    # 5) ROC and PR curves, drawn live from the saved models
    st.subheader("ROC and PR curves (test file)")
    trained = [k for k in MODELS if (
        ARTIFACTS / f"classification_{k}.joblib").exists()]
    if not trained:
        st.warning(
            "Train the models first (see the commands at the top of this answer).")
    else:
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        fig_pr, ax_pr = plt.subplots(figsize=(5, 4))
        for key in trained:
            y_true, proba = curve_data(key)
            fpr, tpr, _ = roc_curve(y_true, proba)
            prec, rec, _ = precision_recall_curve(y_true, proba)
            ax_roc.plot(fpr, tpr, label=MODELS[key]["label"])
            ax_pr.plot(rec, prec, label=MODELS[key]["label"])
        ax_roc.plot([0, 1], [0, 1], "k--", label="Random guess")
        ax_roc.set(xlabel="False positive rate",
                   ylabel="True positive rate", title="ROC curve")
        ax_pr.set(xlabel="Recall", ylabel="Precision",
                  title="Precision-Recall curve")
        ax_roc.legend()
        ax_pr.legend()
        c1, c2 = st.columns(2)
        c1.pyplot(fig_roc)
        c2.pyplot(fig_pr)

    # 6) PCA / LDA
    show_table("PCA / LDA comparison (CV)",
               "Notebook_outputs/classification_pca_lda_comparison_cv.csv",
               "Original features vs PCA vs LDA. The original features were best, "
               "so the final model does not use PCA or LDA.",
               metric="pr_auc")
    show_table("PCA / LDA on the test file",
               "Notebook_outputs/classification_pca_lda_test_results.csv",
               metric="pr_auc")



# ---------- regression tab ----------
REG = "regression"   # folder inside outputs/


def show_pic(container, name):
    p = OUTPUTS / REG / name
    if p.exists():
        container.image(str(p), use_container_width=True)
    else:
        container.info(f"{name} was not generated.")


with tab_reg:
    # 1) chosen model
    st.subheader("Chosen model")
    selected = OUTPUTS / REG / "selected_model.txt"
    if selected.exists():
        st.success(selected.read_text(encoding="utf-8").replace("\n", "  \n"))
    else:
        st.warning(f"File not found: outputs/{REG}/selected_model.txt")
    st.write(
        "- Predicts the **ADR** (average daily rate) of a booking.\n"
        "- Compared three models with 5-fold cross-validation: KNN, Decision Tree "
        "and Random Forest, each untuned and tuned, scored by **RMSE**.\n"
        "- The winner was chosen by cross-validated RMSE, not test RMSE, so the test "
        "file stays an unbiased final check."
    )

    # 2) tables
    show_table("Baseline vs tuned", f"{REG}/model_comparison.csv",
               "cv_* = 5-fold cross-validation on train. test_* = held-out test file. "
               "MAE and RMSE: lower is better. R2: higher is better.")

    table = read_csv(f"{REG}/model_comparison.csv")
    if table is not None:
        st.subheader("Cross-validated RMSE")
        st.bar_chart(table.pivot(index="model", columns="config", values="cv_rmse"))

    # 3) best settings
    st.subheader("Hyperparameter search")
    params_path = OUTPUTS / REG / "best_params.json"
    if params_path.exists():
        with open(params_path) as f:
            info = json.load(f)
        st.write("Metric:", info["metric"])
        for name, s in info["models"].items():
            with st.expander(
                    f"{name}: best CV RMSE {s['best_cv_rmse']:.3f} ({s['search_method']})"):
                st.write("Search space:")
                st.json(s["search_space"])
                st.write("Best settings:")
                st.json(s["best_params"])
    else:
        st.warning(f"File not found: outputs/{REG}/best_params.json")

    # 4) figures
    st.subheader("Selected model on the test file")
    c1, c2 = st.columns(2)
    show_pic(c1, "predicted_vs_actual.png")
    show_pic(c2, "feature_importance.png")
    show_pic(st.container(), "residuals.png")