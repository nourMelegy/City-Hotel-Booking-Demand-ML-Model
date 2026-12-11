"""GMM clustering pipeline: CSV with the H2 columns -> preprocessing -> GMM preprocessing (Heba) -> final GMM -> interpretation -> validation.

Interpretation and validation use only the bookings the GMM clustered (cluster -1 = removed by the GMM preprocessing).

Run:  python clustering_gmm_pipeline.py H2.csv
or from Python / Streamlit:  results = run("H2.csv")      (fits the model, saves the outputs and the model)
      new bookings, no retraining:   predict(bookings_dataframe)
"""
import json
import joblib
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from itertools import product
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

OUT = Path("outputs/clustering/gmm")
MODEL_FILE = Path("artifacts/clustering_gmm.joblib")
GMM_FEATURES = ["LeadTime_log", "TotalNights", "ADR"]
COVS = ["full", "tied", "diag"]
REG_COVAR = 1e-3                       # small fixed value that only prevents singular covariances
METRIC_SEED = 0
SEEDS = [0, 1, 2]                      # fixed seeds (reproducible)
K_RANGE = range(2, 11)                 # k = 2 ... 10
K_MIN = 2
MIN_SHARE = 0.02                       # every cluster must hold at least 2% of bookings
STAB_MIN = 0.90                        # stability (ARI across seeds) must be at least 0.90
VALIDATION_COLS = ["IsCanceled", "ReservationStatus", "MarketSegment",
                   "CustomerType", "DepositType", "ArrivalDateMonth"]


#  1. preprocessing (preprocessingfinal1 steps)
def preprocess(path):
    df = pd.read_csv(path)

    for col in df.select_dtypes(include=["object", "string"]).columns:   # strip whitespace from string columns
        df[col] = df[col].str.strip()
    df = df.replace(r'^\s*$', pd.NA, regex=True)                          # replace empty strings with NaN
    df = df.replace(['NULL', 'Undefined'], pd.NA)

    df = df.drop_duplicates().copy()
    df = df.dropna(subset=['Children', 'Country']).copy()
    df = df[df['Adults'] != 0].copy()
    df = df[(df['StaysInWeekendNights'] != 0) | (df['StaysInWeekNights'] != 0)].copy()

    df['LeadTime_log'] = np.log1p(df['LeadTime'])
    df = df.drop(columns=['LeadTime'])

    df = df[df["Babies"] < 9].copy()
    df['TotalGuests'] = df['Adults'] + df['Children'] + df['Babies']
    df['TotalNights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']
    df = df[df["ADR"] < 5000].copy()

    df = df.drop(columns=['ArrivalDateYear', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth'])
    df = df.drop(columns=['Adults', 'Children', 'Babies'])
    df = df.drop(columns=['PreviousBookingsNotCanceled'])
    df = df.drop(columns=['BookingChanges', 'DaysInWaitingList'])
    df = df.drop(columns=['RequiredCarParkingSpaces'])
    df = df.drop(columns=['StaysInWeekendNights', 'StaysInWeekNights'])

    validation = df[[c for c in VALIDATION_COLS if c in df.columns]].copy()

    categorical_cols = df.select_dtypes(include=["object", "str", "category"]).columns
    df = df.drop(columns=categorical_cols)
    df = df.drop(columns=["IsCanceled"], errors="ignore")
    df = df.drop(columns=["IsRepeatedGuest"])
    df = df.drop(columns=["PreviousCancellations"])           # final feature set (section 5.10) = pfinal2

    assert len(df) == len(validation) and (df.index == validation.index).all(), "rows don't match!"

    real = df.reset_index(drop=True).astype(float)            # unscaled values, for the interpretation tables
    scaler = StandardScaler().fit(df)
    scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
    return scaled, real, validation.reset_index(drop=True), scaler


# 2. GMM preprocessing (Heba) + modelling (gmm_final3)
def gmm_prep(raw, cols, jitter_cols, drop_zero_adr=True, contamination=0.01, seed=METRIC_SEED):
    X = raw[cols].copy()
    info = {}
    if drop_zero_adr and "ADR" in cols:
        at_min = X["ADR"] == X["ADR"].min()                        # zero-price stays
        info["zero_price_removed"] = int(at_min.sum())
        X = X[~at_min]
    rng = np.random.default_rng(seed)
    for c in jitter_cols:                                          # spread whole-number values a little
        gap = np.diff(np.sort(X[c].unique())).min()
        X[c] = X[c] + rng.uniform(-0.5 * gap, 0.5 * gap, len(X))
    # outliers: IsolationForest on a rank-normal copy, so one huge value can't distort the detector
    quantile = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit(X)
    Zr = quantile.transform(X)
    iforest = IsolationForest(contamination=contamination, random_state=seed).fit(Zr)
    keep = iforest.predict(Zr) == 1
    info["outliers_removed"] = int((~keep).sum())
    removed = X[~keep]
    X = X[keep]
    power = PowerTransformer(method="yeo-johnson", standardize=True).fit(X)          # closer to normal
    Z = power.transform(X)
    info["fitted"] = {"quantile": quantile, "iforest": iforest, "power": power}
    return pd.DataFrame(Z, columns=cols, index=X.index), removed, info


def model(df):
    XA, removed, prep_info = gmm_prep(df, GMM_FEATURES, ["TotalNights"])
    fitted = prep_info.pop("fitted")
    X = XA.to_numpy()
    midx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)   # fixed rows for silhouette

    def scores(lab):
        return {"silhouette": silhouette_score(X[midx], lab[midx]),
                "davies_bouldin": davies_bouldin_score(X, lab),
                "calinski_harabasz": calinski_harabasz_score(X, lab),
                "min_share": np.bincount(lab).min() / len(lab)}

    def summarize(labels, fit_times):
        s = pd.DataFrame([scores(l) for l in labels])
        return {**s.mean().drop("min_share"),
                "min_share": s["min_share"].min(),
                "stability": np.mean([adjusted_rand_score(labels[0], l) for l in labels[1:]]),
                "fit_s": np.mean(fit_times)}

    def icl(m):
        # ICL = BIC + 2 x entropy of the memberships (penalises overlapping clusters); lower is better
        p = m.predict_proba(X)
        return m.bic(X) + 2 * -(p * np.log(np.clip(p, 1e-12, None))).sum()

    def run(make):
        models, labels, times = [], [], []
        for s in SEEDS:
            t0 = time.time(); m = make(s).fit(X); times.append(time.time() - t0)
            models.append(m); labels.append(m.predict(X))
        return {**summarize(labels, times), "bic": models[0].bic(X), "icl": icl(models[0]),
                "converged": all(m.converged_ for m in models)}

    # search over k and covariance type
    grid = pd.DataFrame([{"k": k, "cov": cov,
                          **run(lambda s: GaussianMixture(k, covariance_type=cov, reg_covar=REG_COVAR,
                                                          n_init=10, max_iter=500, random_state=s))}
                         for k, cov in product(K_RANGE, COVS)])
    valid = grid[grid.converged & (grid.min_share >= MIN_SHARE) & (grid.stability >= STAB_MIN) & (grid.k >= K_MIN)]
    assert len(valid), "no setting passes the rule; look at `grid`"
    best = valid.sort_values("icl").iloc[0]
    K, COV = int(best.k), best["cov"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    for cov in COVS:
        d = grid[grid["cov"] == cov]
        for ax, col in zip(axes, ["icl", "bic", "stability"]):
            ax.plot(d.k, d[col], marker="o", label=cov)
    for ax, t in zip(axes, ["ICL (lower is better)", "BIC (lower is better)", "Stability (ARI across seeds)"]):
        ax.set_title(t); ax.set_xlabel("k"); ax.legend(); ax.grid(True)
    fig.tight_layout(); fig.savefig(OUT / "k_search.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # baseline vs tuned
    cols = ["icl", "bic", "silhouette", "davies_bouldin", "calinski_harabasz", "min_share", "stability", "fit_s"]
    compare = pd.DataFrame({
        f"baseline (defaults, k={K})": pd.Series(run(lambda s: GaussianMixture(K, random_state=s)))[cols],
        f"tuned (k={K}, {COV})": best[cols]}).astype(float).round(4)
    compare.to_csv(OUT / "baseline_vs_tuned.csv")
    grid.to_csv(OUT / "search.csv", index=False)
    json.dump({"model": "GaussianMixture", "features": GMM_FEATURES,
               "preprocessing": "zero-price dropped, TotalNights jittered, 1% IsolationForest, Yeo-Johnson",
               "search_space": {"k": list(K_RANGE), "covariance_type": COVS, "reg_covar": REG_COVAR,
                                "n_init": 10, "max_iter": 500, "seeds": SEEDS},
               "rule": "all fits converged, every cluster >= 2%, stability >= 0.90, k >= 2; lowest ICL",
               "best": {"k": K, "covariance_type": COV, **{c: float(best[c]) for c in cols}}},
              open(OUT / "best_config.json", "w"), indent=2)

    # final model
    t0 = time.time()
    final = GaussianMixture(K, covariance_type=COV, reg_covar=REG_COVAR, n_init=10, max_iter=500, random_state=0).fit(X)
    labels = final.predict(X)
    confidence = final.predict_proba(X).max(axis=1)           # probability of the chosen cluster
    fit_info = (f"fit time {time.time() - t0:.1f}s | converged: {final.converged_} after {final.n_iter_} iterations | "
                f"k = {K}, {COV} | bookings less than 60% sure of their cluster: {(confidence < 0.6).mean() * 100:.1f}%")

    # PCA 2D and 3D (on the GMM features)
    MODEL = f"GMM ({COV})"
    share = np.bincount(labels) / len(labels) * 100
    pca2 = PCA(2, random_state=0); xy = pca2.fit_transform(X); v2 = pca2.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(K):
        m = midx[labels[midx] == c]
        ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set(xlabel=f"PC1 ({v2[0]:.1f}%)", ylabel=f"PC2 ({v2[1]:.1f}%)", title=f"{MODEL}, k = {K} - 2D PCA")
    ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / "pca2d.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    pca3 = PCA(3, random_state=0); X3 = pca3.fit_transform(X); v3 = pca3.explained_variance_ratio_ * 100
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(111, projection="3d")
    for c in range(K):
        m = midx[labels[midx] == c]
        ax.scatter(X3[m, 0], X3[m, 1], X3[m, 2], s=5, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set_xlabel(f"PC1 ({v3[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({v3[1]:.1f}%)"); ax.set_zlabel(f"PC3 ({v3[2]:.1f}%)")
    ax.set_title(f"{MODEL}, k = {K} - 3D PCA"); ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / "pca3d.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    html = None
    try:                                                      # interactive 3D plot (needs plotly)
        import plotly.express as px
        plot_df = pd.DataFrame({"PC1": X3[midx, 0], "PC2": X3[midx, 1], "PC3": X3[midx, 2],
                                "cluster": [f"cluster {c}" for c in labels[midx]]})
        fig3 = px.scatter_3d(plot_df, x="PC1", y="PC2", z="PC3", color="cluster", opacity=0.6, height=750,
                             labels={"PC1": f"PC1 ({v3[0]:.1f}%)", "PC2": f"PC2 ({v3[1]:.1f}%)", "PC3": f"PC3 ({v3[2]:.1f}%)"},
                             title=f"{MODEL}, k = {K} - drag to rotate")
        fig3.update_traces(marker=dict(size=2))
        html = OUT / "pca3d_interactive.html"
        fig3.write_html(html)
    except ImportError:
        pass

    # clusters for every booking: -1 = removed by the GMM preprocessing
    full = np.full(len(df), -1)
    full[XA.index.to_numpy()] = labels
    clusters = pd.DataFrame({"row_index": np.arange(len(df)), "cluster": full, "confidence": np.nan, "note": ""})
    zero_price = (df["ADR"] == df["ADR"].min()).to_numpy()
    clusters.loc[zero_price, "note"] = "removed: zero price"
    clusters.loc[removed.index.to_numpy(), "note"] = "removed: outlier"
    clusters.loc[XA.index.to_numpy(), "confidence"] = confidence.round(4)
    clusters.to_csv(OUT / "gmm_clusters.csv", index=False)
    return {"k": K, "labels": full, "grid": grid, "baseline_vs_tuned": compare, "fit_info": fit_info,
            "prep_info": prep_info, "pca3d_html": html, "fitted": fitted, "final": final}


#  3. interpretation (two tables)
def word(z):
    if z >= 1:    return "Very high"
    if z >= 0.3:  return "High"
    if z <= -1:   return "Very low"
    if z <= -0.3: return "Low"
    return "Normal"


def interpret(df, real, labels, FEATURES):
    profile = df.groupby(labels).mean().round(2)
    profile.insert(0, "size_%", (np.bincount(labels) / len(labels) * 100).round(1))
    profile.index.name = "cluster"
    words = profile[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
    words.insert(0, "size_%", profile["size_%"])
    words.to_csv(OUT / "cluster_profile_words.csv")

    r = real.copy()
    r["LeadTime_days"] = np.expm1(r["LeadTime_log"]).round()   # lead time in days (easier to read than the log)
    r["cluster"] = [f"cluster {c}" for c in labels]
    cols = ["ADR", "TotalGuests", "TotalNights", "LeadTime_days", "TotalOfSpecialRequests"]
    real_profile = r.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
    real_profile.loc["ALL bookings"] = r[cols].agg(["mean", "median"]).T.stack().round(1)
    real_profile.to_csv(OUT / "cluster_profile_real_units.csv")
    return words, real_profile


#  4. validation (IsCanceled + decision tree)
def validate(df, validation, labels, FEATURES, removed_validation=None):
    cancel = None
    if "IsCanceled" in validation.columns:
        cancel = validation.groupby(labels)["IsCanceled"].agg(bookings="count", cancelled="sum")
        cancel["cancel_rate_%"] = (cancel["cancelled"] / cancel["bookings"] * 100).round(1)
        cancel.index.name = "cluster"
        cancel.loc["ALL clustered bookings"] = [len(validation), validation["IsCanceled"].sum(),
                                                round(validation["IsCanceled"].mean() * 100, 1)]
        if removed_validation is not None and len(removed_validation):
            cancel.loc["removed bookings"] = [len(removed_validation), removed_validation["IsCanceled"].sum(),
                                              round(removed_validation["IsCanceled"].mean() * 100, 1)]
        cancel[["bookings", "cancelled"]] = cancel[["bookings", "cancelled"]].astype(int)
        cancel.to_csv(OUT / "validation_cancellation.csv")

    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], labels, test_size=0.3, random_state=0)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)
    pred = tree.predict(X_te)
    accuracy = round((pred == y_te).mean() * 100, 1)
    per_cluster = (pd.crosstab(y_te, pred, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100).round(1)
    per_cluster.to_csv(OUT / "validation_tree_per_cluster.csv")

    plt.figure(figsize=(62, 15))
    plot_tree(tree, feature_names=FEATURES, class_names=[f"cluster {c}" for c in tree.classes_],
              filled=True, rounded=True, impurity=False, proportion=True, precision=2, fontsize=12)
    plt.title("Decision tree that reproduces the GMM clusters (values scaled: 0 = average booking)", fontsize=20)
    plt.savefig(OUT / "decision_tree.png", dpi=90, bbox_inches="tight"); plt.close()
    return cancel, accuracy, per_cluster


# run everything
def run(path):
    OUT.mkdir(parents=True, exist_ok=True)
    df, real, validation, scaler = preprocess(path)          # Mal's preprocessing (= pfinal2)
    m = model(df)                                             # Heba's GMM preprocessing + GMM
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": "GaussianMixture", "features": list(df.columns), "gmm_features": GMM_FEATURES,
                 "scaler": scaler, "zero_adr": float(real["ADR"].min()), **m["fitted"], "gmm": m["final"]}, MODEL_FILE)
    keep = m["labels"] != -1                                  # only the bookings the GMM clustered
    labels = m["labels"][keep]
    FEATURES = list(df.columns)
    df_k, real_k = df[keep].reset_index(drop=True), real[keep].reset_index(drop=True)
    words, real_profile = interpret(df_k, real_k, labels, FEATURES)
    real_profile.loc["ALL bookings"] = real.assign(LeadTime_days=np.expm1(real["LeadTime_log"]).round())[
        ["ADR", "TotalGuests", "TotalNights", "LeadTime_days", "TotalOfSpecialRequests"]].agg(["mean", "median"]).T.stack().round(1)
    real_profile.to_csv(OUT / "cluster_profile_real_units.csv")
    cancel, tree_accuracy, tree_per_cluster = validate(df_k, validation[keep].reset_index(drop=True), labels, FEATURES,
                                                       removed_validation=validation[~keep])
    return {"bookings": len(df), "clustered": int(keep.sum()), "removed": int((~keep).sum()), **m["prep_info"],
            "k": m["k"], "fit_info": m["fit_info"],
            "search": m["grid"], "baseline_vs_tuned": m["baseline_vs_tuned"],
            "cluster_profile_words": words, "cluster_profile_real_units": real_profile,
            "cancellation": cancel, "tree_accuracy_%": tree_accuracy, "tree_per_cluster": tree_per_cluster,
            "figures": {"k_search": OUT / "k_search.png", "pca2d": OUT / "pca2d.png", "pca3d": OUT / "pca3d.png",
                        "pca3d_interactive": m["pca3d_html"], "decision_tree": OUT / "decision_tree.png"},
            "model_file": MODEL_FILE}


# 5. saved model: put NEW bookings into clusters
def booking_features(bookings):
    """Raw H2-style rows -> the 5 features, plus the reason a row cannot be clustered ("" = ok).
    The rules are the row rules of the preprocessing; duplicates are not removed for new bookings."""
    b = bookings.copy()
    for col in ["LeadTime", "Adults", "Children", "Babies", "StaysInWeekendNights", "StaysInWeekNights",
                "ADR", "TotalOfSpecialRequests"]:
        b[col] = pd.to_numeric(b[col].replace(["NULL", "Undefined", ""], np.nan), errors="coerce")
    reason = pd.Series("", index=b.index)
    reason[b["Children"].isna()] = "Children missing"
    reason[b["Adults"] == 0] = "0 adults"
    reason[(b["StaysInWeekendNights"] + b["StaysInWeekNights"]) == 0] = "0 nights"
    reason[b["Babies"] >= 9] = "9 or more babies"
    reason[b["ADR"] >= 5000] = "ADR 5000 or more"
    f = pd.DataFrame({"ADR": b["ADR"],
                      "TotalOfSpecialRequests": b["TotalOfSpecialRequests"],
                      "LeadTime_log": np.log1p(b["LeadTime"]),
                      "TotalGuests": b["Adults"] + b["Children"] + b["Babies"],
                      "TotalNights": b["StaysInWeekendNights"] + b["StaysInWeekNights"]}, index=b.index)
    return f, reason


def predict(bookings, model_file=MODEL_FILE):
    """Load the saved model (no retraining) and return the cluster of each booking (-1 = cannot be clustered),
    with the GMM's confidence. The same GMM steps are applied: zero-price and outlier bookings get -1."""
    art = joblib.load(model_file)
    f, reason = booking_features(bookings)
    reason = reason.copy()
    reason[(reason == "") & (f["ADR"] == art["zero_adr"])] = "zero price"
    ok = (reason == "").to_numpy()
    cluster, confidence = np.full(len(f), -1), np.full(len(f), np.nan)
    if ok.any():
        X5 = pd.DataFrame(art["scaler"].transform(f.loc[ok, art["features"]]), columns=art["features"])
        G = X5[art["gmm_features"]]
        outlier = art["iforest"].predict(art["quantile"].transform(G)) == -1
        idx = np.where(ok)[0]
        reason.iloc[idx[outlier]] = "outlier"
        Z = art["power"].transform(G[~outlier])
        cluster[idx[~outlier]] = art["gmm"].predict(Z)
        confidence[idx[~outlier]] = art["gmm"].predict_proba(Z).max(axis=1).round(4)
    return pd.DataFrame({"cluster": cluster, "confidence": confidence, "note": reason.to_numpy()}, index=bookings.index)


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else "H2.csv")
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print("bookings:", res["bookings"], "| clustered:", res["clustered"], "| removed:", res["removed"], "| chosen k =", res["k"], "|", res["fit_info"])
    print(res["baseline_vs_tuned"], "\n")
    print(res["cluster_profile_words"], "\n")
    print(res["cluster_profile_real_units"], "\n")
    print(res["cancellation"], "\n")
    print("tree accuracy:", res["tree_accuracy_%"], "%")
    print("files saved in", OUT, "| model saved in", MODEL_FILE)
