from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app import highlight_best_model
from src.classification.common import DEPLOYED_MODEL, MODELS, OUTPUTS, load_data
from src.classification.evaluate import load_artifact, model_label, trained_models
from src.classification.ensemble import load_ensemble, ensemble_predict_proba

st.title("Model Comparison")

tab_class, tab_reg = st.tabs(
    ["Classification", "Regression"])


# helpers
@st.cache_data
def read_csv(name):
    path = OUTPUTS / name
    if path.exists():
        return pd.read_csv(path)
    else:
        return None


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


# Probabilities of one saved model on the TEST file (used only for drawing curves)
@st.cache_data
def curve_data(model_key):
    _, _, X_test, y_test = load_data()
    if model_key == "ensemble":
        pipes, meta = load_ensemble()
        proba = ensemble_predict_proba(
            pipes,
            meta["weights"],
            X_test[meta["feature_columns"]]
        )
        proba = proba[:, 1]
    else:
        pipe, meta = load_artifact(model_key)

        proba = pipe.predict_proba(
            X_test[meta["feature_columns"]]
        )[:, 1]
    return y_test.to_numpy(), proba


# classification tab
with tab_class:
    # 1) chosen model
    st.subheader("Chosen model")
    st.success(f"Deployed model: **{model_label(DEPLOYED_MODEL)}**")
    st.caption("Intial trained models: 1.Linear Regression (baseline), 2.K-Nearest Neighbors Regressor, 3.Decision Tree Regressor, 4.Random Forest Regressor, 5.XGBoost Regressor or another approved gradient-boosted tree implementation, 6.Multilayer Perceptron / Neural Network Regressor, 7.Gaussian Naive Bayes, 8.Support Vector Machine")

    # 2) tables
    show_table("Baseline the intial classification_Cross-validation results",
               "FromNotebooks/classification_Cross-validation_Results_AfterAgent.csv",
               "#Train all 8 candidate models with default settings and compare them by cross-validation",
               metric="cv_pr_auc")
    show_table("Baseline vs tuned (5-fold CV on train)",
               "FromNotebooks/classification_baseline_vs_tuned_cv.csv",
               "Untuned and tuned results for each model.",
               metric="cv_pr_auc")
    show_table("Validation results of top 3 tuned models accross diffrent threshold",
               "FromNotebooks/classification_threshold_results.csv",
               metric="hm_2_1")

    show_table("Extra models validation results",
               "FromNotebooks/classification_extra_models_cv.csv",
               metric="cv_pr_auc")
    show_table("Ensemble Weighted voting",
               "FromNotebooks/classification_extra_trees_ensembles.csv",
               metric="pr_auc")
    show_table("Validation results Ensemble threshold",
               "FromNotebooks/classification_RF_XGBoost_ExtraTrees_Ensemble_Thersholdevaluation.csv",
               metric="hm_2_1")

    show_table("Best models",
               "FromNotebooks/classification_best_models_test.csv",
               "Choosen deployed model is ensemble RF40 + XGB40 + ET20.",
               metric="cv_pr_auc")
    show_table("Final test results",
               "classification_evaluate_results.csv",
               metric="hm_2_1")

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

    if "ensemble" in trained_models():
        with st.expander("Deployed ensemble: weights and threshold"):
            _, ens_meta = load_artifact("ensemble")
            st.json({"weights": ens_meta["weights"],
                     "threshold": ens_meta["threshold"],
                     "extra_trees_params": ens_meta["extra_trees_params"]})

    # 4) confusion matrices
    st.subheader("Confusion matrices (test file)")
    pics = [
        OUTPUTS / f"classification_confusion_{k}.png" for k in list(MODELS) + ["ensemble"]]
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
    trained = trained_models()
    if not trained:
        st.warning(
            "Train the models first.")
    else:
        fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
        fig_pr, ax_pr = plt.subplots(figsize=(5, 4))
        for key in trained:
            y_true, proba = curve_data(key)
            fpr, tpr, _ = roc_curve(y_true, proba)
            prec, rec, _ = precision_recall_curve(y_true, proba)
            ax_roc.plot(fpr, tpr, label=model_label(key))
            ax_pr.plot(rec, prec, label=model_label(key))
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
    show_table("PCA / LDA comparison for RF, XG, MLP (CV)",
               "FromNotebooks/classification_pca_lda_comparison_cv.csv",
               "Original features vs PCA vs LDA. The original features were best, "
               "so the final model does not use PCA or LDA.",
               metric="cv_pr_auc")
    show_table("PCA / LDA on the test file for RF, XG, MLP",
               "FromNotebooks/classification_pca_lda_test_results.csv",
               metric="pr_auc")


# regression tab
REG = "regression"   # folder inside outputs/
ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_REG = ROOT / "outputs"


def show_pic(container, name):
    p = OUTPUTS_REG / REG / name
    if p.exists():
        container.image(str(p), width="stretch")
    else:
        container.info(f"{name} was not generated.")


with tab_reg:
    # 1) chosen model
    st.subheader("Chosen model")
    selected = OUTPUTS_REG / REG / "selected_model.txt"
    if selected.exists():
        st.success(selected.read_text(encoding="utf-8").replace("\n", "  \n"))
    else:
        st.warning(f"File not found: outputs/{REG}/selected_model.txt")
    st.write(
        "- Predicts the **ADR** (average daily rate) of a booking.\n"
        "- Compared four models with 5-fold cross-validation: KNN, Decision Tree, "
        "Random Forest and Hist Gradient Boosting, each untuned and tuned, "
        "scored by **RMSE**.\n"
        "- Uses 33 features, including ArrivalDateWeekNumber.\n"
        "- The winner was chosen by cross-validated RMSE, not test RMSE, so the test "
        "file stays an unbiased final check."
    )

    # 2) tables
    show_table("Baseline vs tuned",
               f"{OUTPUTS_REG}/{REG}/model_comparison.csv",
               "cv_* = 5-fold cross-validation on train. test_* = held-out test file. "
               "MAE and RMSE: lower is better. R2: higher is better.")

    table = read_csv(f"{OUTPUTS_REG}/{REG}/model_comparison.csv")
    if table is not None:
        st.subheader("Cross-validated RMSE")
        st.bar_chart(table.pivot(
            index="model", columns="config", values="cv_rmse"))

    # 3) best settings
    st.subheader("Hyperparameter search")
    params_path = OUTPUTS_REG / REG / "best_params.json"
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
