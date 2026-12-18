import json
import sys
import joblib
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from itertools import product
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer, PowerTransformer

OUT = Path("outputs/clustering/gmm")
H2_PATH = "data/H2.csv"
PREP_OUT = Path("outputs/clustering")
KMEANS_CLUSTERS = Path("outputs/clustering/kmeans/kmeans_clusters.csv")
HIER_V1_CLUSTERS = Path("outputs/clustering/hierarchical_v1/hierarchical_clusters.csv")
VALIDATION_COLS = ["IsCanceled", "ReservationStatus"]
SEEDS = [0, 1, 2]
K_RANGE = range(2, 11)
K_MIN = 2
MIN_SHARE = 0.02
STAB_MIN = 0.90
GMM_FEATURES = ["LeadTime_log", "TotalNights", "ADR"]
COVS = ["full", "tied", "diag"]
REG_COVAR = 1e-3
METRIC_SEED = 0
ARTIFACTS = Path("artifacts/clustering")

def preprocess(path):
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df = df.replace(r"^\s*$", pd.NA, regex=True)
    df = df.replace(["NULL", "Undefined"], pd.NA)

    df = df.drop_duplicates().copy()
    df = df.dropna(subset=["Children", "Country"]).copy()
    df = df[df["Adults"] != 0].copy()
    df = df[(df["StaysInWeekendNights"] != 0) | (df["StaysInWeekNights"] != 0)].copy()

    df["LeadTime_log"] = np.log1p(df["LeadTime"])
    df = df.drop(columns=["LeadTime"])

    df = df[df["Babies"] < 9].copy()
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df = df[df["ADR"] < 5000].copy()

    df = df.drop(columns=["ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth"])
    df = df.drop(columns=["Adults", "Children", "Babies"])
    df = df.drop(columns=["PreviousBookingsNotCanceled"])
    df = df.drop(columns=["BookingChanges", "DaysInWaitingList"])
    df = df.drop(columns=["RequiredCarParkingSpaces"])
    df = df.drop(columns=["StaysInWeekendNights", "StaysInWeekNights"])

    validation = df[VALIDATION_COLS].copy()

    categorical_cols = df.select_dtypes(include=["object", "str", "category"]).columns
    df = df.drop(columns=categorical_cols)
    df = df.drop(columns=["IsCanceled"], errors="ignore")
    df = df.drop(columns=["IsRepeatedGuest"])
    df = df.drop(columns=["PreviousCancellations"])

    assert len(df) == len(validation) and (df.index == validation.index).all(), "rows don't match!"

    real = df.reset_index(drop=True).astype(float)
    real["LeadTime_days"] = np.expm1(real["LeadTime_log"]).round()
    scaled = pd.DataFrame(StandardScaler().fit_transform(df), columns=df.columns)
    validation = validation.reset_index(drop=True)

    PREP_OUT.mkdir(parents=True, exist_ok=True)
    scaled.to_csv(PREP_OUT / "preprocessed.csv", index=False)
    validation.to_csv(PREP_OUT / "preprocessed_validation.csv", index=False)
    return scaled, real, validation

def pca_plots(X, labels, K, MODEL, midx):
    share = np.bincount(labels) / len(labels) * 100
    pca2 = PCA(2, random_state=0)
    xy = pca2.fit_transform(X)
    v2 = pca2.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(K):
        m = midx[labels[midx] == c]
        ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set(xlabel=f"PC1 ({v2[0]:.1f}%)", ylabel=f"PC2 ({v2[1]:.1f}%)", title=f"{MODEL}, k = {K} - 2D PCA")
    ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / "pca2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pca3 = PCA(3, random_state=0)
    X3 = pca3.fit_transform(X)
    v3 = pca3.explained_variance_ratio_ * 100
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for c in range(K):
        m = midx[labels[midx] == c]
        ax.scatter(X3[m, 0], X3[m, 1], X3[m, 2], s=5, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set_xlabel(f"PC1 ({v3[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({v3[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({v3[2]:.1f}%)")
    ax.set_title(f"{MODEL}, k = {K} - 3D PCA")
    ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / "pca3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    try:
        import plotly.express as px
        plot_df = pd.DataFrame({"PC1": X3[midx, 0], "PC2": X3[midx, 1], "PC3": X3[midx, 2],
                                "cluster": [f"cluster {c}" for c in labels[midx]]})
        fig3 = px.scatter_3d(plot_df, x="PC1", y="PC2", z="PC3", color="cluster", opacity=0.6, height=750,
                             labels={"PC1": f"PC1 ({v3[0]:.1f}%)", "PC2": f"PC2 ({v3[1]:.1f}%)", "PC3": f"PC3 ({v3[2]:.1f}%)"},
                             title=f"{MODEL}, k = {K} - drag to rotate")
        fig3.update_traces(marker=dict(size=2))
        fig3.write_html(OUT / "pca3d_interactive.html")
    except ImportError:
        print("plotly is not installed: the interactive 3D plot was skipped.")


def gmm_prep(raw, cols, jitter_cols, drop_zero_adr=True, contamination=0.01, seed=METRIC_SEED):
    X = raw[cols].copy()
    info = {}
    if drop_zero_adr and "ADR" in cols:
        at_min = X["ADR"] == X["ADR"].min()
        info["zero_price_removed"] = int(at_min.sum())
        X = X[~at_min]
    rng = np.random.default_rng(seed)
    for c in jitter_cols:
        gap = np.diff(np.sort(X[c].unique())).min()
        X[c] = X[c] + rng.uniform(-0.5 * gap, 0.5 * gap, len(X))
    Zr = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit_transform(X)
    keep = IsolationForest(contamination=contamination, random_state=seed).fit_predict(Zr) == 1
    info["outliers_removed"] = int((~keep).sum())
    X = X[keep]
    Z = PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(X)
    return pd.DataFrame(Z, columns=cols, index=X.index), info


def model(df):
    XA, prep_info = gmm_prep(df, GMM_FEATURES, ["TotalNights"])
    print("GMM preprocessing:", prep_info, "\n")
    X = XA.to_numpy()
    midx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)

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
        p = m.predict_proba(X)
        return m.bic(X) + 2 * -(p * np.log(np.clip(p, 1e-12, None))).sum()

    def run_gmm(make):
        models, labels, times = [], [], []
        for s in SEEDS:
            t0 = time.time()
            m = make(s).fit(X)
            times.append(time.time() - t0)
            models.append(m)
            labels.append(m.predict(X))
        return {**summarize(labels, times), "bic": models[0].bic(X), "icl": icl(models[0]),
                "converged": all(m.converged_ for m in models)}

    grid = pd.DataFrame([{"k": k, "cov": cov,
                          **run_gmm(lambda s: GaussianMixture(k, covariance_type=cov, reg_covar=REG_COVAR,
                                                              n_init=10, max_iter=500, random_state=s))}
                         for k, cov in product(K_RANGE, COVS)])
    valid = grid[grid.converged & (grid.min_share >= MIN_SHARE) & (grid.stability >= STAB_MIN) & (grid.k >= K_MIN)]
    assert len(valid), "no setting passes the rule; look at the search table"
    best = valid.sort_values("icl").iloc[0]
    K, COV = int(best.k), best["cov"]
    print("Search:")
    print(grid.round(3), "\n")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    for cov in COVS:
        d = grid[grid["cov"] == cov]
        for ax, col in zip(axes, ["icl", "bic", "stability"]):
            ax.plot(d.k, d[col], marker="o", label=cov)
    for ax, t in zip(axes, ["ICL (lower is better)", "BIC (lower is better)", "Stability (ARI across seeds)"]):
        ax.set_title(t)
        ax.set_xlabel("k")
        ax.legend()
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(OUT / "k_search.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    cols = ["icl", "bic", "silhouette", "davies_bouldin", "calinski_harabasz", "min_share", "stability", "fit_s"]
    compare = pd.DataFrame({
        f"baseline (defaults, k={K})": pd.Series(run_gmm(lambda s: GaussianMixture(K, random_state=s)))[cols],
        f"tuned (k={K}, {COV})": best[cols]}).astype(float).round(4)
    print("Baseline vs tuned:")
    print(compare, "\n")

    t0 = time.time()
    final = GaussianMixture(K, covariance_type=COV, reg_covar=REG_COVAR, n_init=10, max_iter=500, random_state=0).fit(X)
    labels = final.predict(X)
    confidence = final.predict_proba(X).max(axis=1)
    print(f"final model: k = {K}, {COV} | fit time {time.time() - t0:.1f}s | converged: {final.converged_} | "
          f"bookings less than 60% sure of their cluster: {(confidence < 0.6).mean() * 100:.1f}%\n")

    pca_plots(X, labels, K, f"GMM ({COV})", midx)

    full = np.full(len(df), -1)
    full[XA.index.to_numpy()] = labels
    pd.DataFrame({"row_index": np.arange(len(df)), "cluster": full}).to_csv(OUT / "gmm_clusters.csv", index=False)
    midx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)
    final_metrics = {
        "silhouette": float(silhouette_score(X[midx], labels[midx])),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "less_than_60%_sure_%": float((confidence < 0.6).mean() * 100),
    }
    return full, K, COV, final, prep_info, confidence, final_metrics

def word(z):
    if z >= 1:
        return "Very high"
    if z >= 0.3:
        return "High"
    if z <= -1:
        return "Very low"
    if z <= -0.3:
        return "Low"
    return "Normal"


def interpret(df, real, labels, real_all=None):
    FEATURES = list(df.columns)
    profile = df.groupby(labels).mean().round(2)
    profile.insert(0, "size_%", (np.bincount(labels) / len(labels) * 100).round(1))
    profile.index.name = "cluster"
    words = profile[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
    words.insert(0, "size_%", profile["size_%"])
    words.to_csv(OUT / "cluster_profile_words.csv")
    print("Cluster profile (standardized values):")
    print(words, "\n")

    cols = ["ADR", "TotalGuests", "TotalNights", "LeadTime_days", "TotalOfSpecialRequests"]
    seg = pd.Series([f"cluster {c}" for c in labels], name="cluster")
    r = real.reset_index(drop=True).assign(cluster=seg)
    real_profile = r.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
    every = r if real_all is None else real_all
    real_profile.loc["ALL bookings"] = every[cols].agg(["mean", "median"]).T.stack().round(1)
    real_profile.to_csv(OUT / "cluster_profile_real_units.csv")
    print("Cluster profile (real units):")
    print(real_profile, "\n")
    return real_profile


def match_with(labels, other_file, row_name, col_name, keep=None):
    if not Path(other_file).exists():
        print(f"{other_file} not found: run its pipeline first to see the match with {col_name}.\n")
        return None
    other = pd.read_csv(other_file)["cluster"].to_numpy()
    if keep is not None:
        other = other[keep]
    assert len(other) == len(labels), f"{other_file} does not match the bookings"
    match = pd.crosstab(labels, other, rownames=[row_name], colnames=[col_name], normalize="index") * 100
    match.round(1).to_csv(OUT / "match_with_kmeans.csv")
    print(f"% of each {row_name} cluster that comes from each {col_name} cluster (each row adds up to 100%):")
    print(match.round(1), "\n")
    return other

def cancellation(validation, labels):
    v = validation.reset_index(drop=True).assign(cluster=labels)
    cancel = v.groupby("cluster")["IsCanceled"].agg(bookings="count", cancelled="sum")
    cancel["cancel_rate_%"] = (cancel["cancelled"] / cancel["bookings"] * 100).round(1)
    cancel.to_csv(OUT / "cancellation_rate.csv")
    print("Cancellation rate per cluster:")
    print(cancel)
    print("overall cancellation rate:", round(v["IsCanceled"].mean() * 100, 1), "%")
    print("cancelled bookings add up:", cancel["cancelled"].sum() == v["IsCanceled"].sum(), "\n")


def surrogate_tree(df, labels, title, filename):
    FEATURES = list(df.columns)
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], labels, test_size=0.3, random_state=0)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)
    pred = tree.predict(X_te)
    print("tree accuracy on held-out bookings:", round((pred == y_te).mean() * 100, 1), "%")
    per_cluster = (pd.crosstab(y_te, pred, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100).round(1)
    per_cluster.to_csv(OUT / "tree_per_cluster.csv")
    print(per_cluster, "\n")
    accuracy = round((pred == y_te).mean() * 100, 1)

    plt.figure(figsize=(34, 12))
    plot_tree(tree, feature_names=FEATURES, class_names=[f"cluster {c}" for c in tree.classes_],
              filled=True, rounded=True, impurity=False, proportion=True, fontsize=9)
    plt.title(f"Decision tree that reproduces the {title} clusters (values scaled: 0 = average booking)")
    plt.savefig(OUT / filename, dpi=150, bbox_inches="tight")
    plt.close()
    return accuracy



def save_for_app(df, real, full, final):
    features = list(df.columns)
    scaler = StandardScaler().fit(real[features])

    X = df[GMM_FEATURES].copy()
    lowest_adr = X["ADR"].min()
    X = X[X["ADR"] != lowest_adr]
    rng = np.random.default_rng(METRIC_SEED)
    gap = np.diff(np.sort(X["TotalNights"].unique())).min()
    X["TotalNights"] = X["TotalNights"] + rng.uniform(-0.5 * gap, 0.5 * gap, len(X))
    quantile = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=METRIC_SEED).fit(X)
    outlier_finder = IsolationForest(contamination=0.01, random_state=METRIC_SEED).fit(quantile.transform(X))
    kept = outlier_finder.predict(quantile.transform(X)) == 1
    power = PowerTransformer(method="yeo-johnson", standardize=True).fit(X[kept])
    assert (X[kept].index.to_numpy() == np.where(full != -1)[0]).all(), "the app steps do not match gmm_prep"

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "features": features, "gmm_features": GMM_FEATURES,
                 "lowest_adr": float(lowest_adr), "quantile": quantile, "outlier_finder": outlier_finder,
                 "power": power, "gmm": final},
                ARTIFACTS / "gmm.joblib")


def make_features(lead_time_days, adr, adults, children, babies, weekend_nights, week_nights, special_requests):
    return pd.DataFrame([{
        "ADR": adr,
        "TotalOfSpecialRequests": special_requests,
        "LeadTime_log": np.log1p(lead_time_days),
        "TotalGuests": adults + children + babies,
        "TotalNights": weekend_nights + week_nights,
    }])


def predict_cluster(bundle, booking):
    booking = booking[bundle["features"]]
    scaled_booking = pd.DataFrame(bundle["scaler"].transform(booking), columns=bundle["features"])
    x = scaled_booking[bundle["gmm_features"]]

    if x["ADR"].iloc[0] <= bundle["lowest_adr"] + 1e-9:
        return {"cluster": -1, "confidence": None, "note": "lowest price: removed by the GMM preprocessing"}

    if bundle["outlier_finder"].predict(bundle["quantile"].transform(x))[0] == -1:
        return {"cluster": -1, "confidence": None, "note": "outlier: removed by the GMM preprocessing"}

    x_gmm = bundle["power"].transform(x)
    cluster = int(bundle["gmm"].predict(x_gmm)[0])
    confidence = float(bundle["gmm"].predict_proba(x_gmm).max())
    return {"cluster": cluster, "confidence": confidence, "note": ""}


def run(path):
    OUT.mkdir(parents=True, exist_ok=True)
    df, real, validation = preprocess(path)
    print("bookings:", len(df), "| features:", list(df.columns), "\n")
    full, K, COV, final, prep_info, confidence, model_metrics = model(df)
    save_for_app(df, real, full, final)
    keep = full != -1
    labels = full[keep]
    print("clustered:", keep.sum(), "| removed by the GMM preprocessing:", (~keep).sum(), "\n")

    df_k = df[keep].reset_index(drop=True)
    interpret(df_k, real[keep], labels, real_all=real)
    kmeans_labels = match_with(labels, KMEANS_CLUSTERS, "GMM", "K-Means", keep=keep)

    cancellation(validation[keep], labels)
    removed_cancel_rate = round(validation.loc[~keep, "IsCanceled"].mean() * 100, 1)
    print("cancellation rate of the removed bookings:", removed_cancel_rate, "%\n")
    tree_accuracy = surrogate_tree(df_k, labels, "GMM", "decision_tree.png")
    ari_with_kmeans = None
    if kmeans_labels is not None:
        ari_with_kmeans = round(adjusted_rand_score(kmeans_labels, labels), 3)
        print("ARI with K-Means (GMM):", ari_with_kmeans, "\n")

    metrics = {
        "k": K,
        "covariance_type": COV,
        "clustered": int(keep.sum()),
        "removed": int((~keep).sum()),
        "lowest_price_removed": int(prep_info.get("zero_price_removed", 0)),
        "outliers_removed": int(prep_info.get("outliers_removed", 0)),
        "removed_cancel_rate_%": removed_cancel_rate,
        "tree_accuracy_%": tree_accuracy,
        "ari_with_kmeans": ari_with_kmeans,
        **model_metrics,
    }
    with open(OUT / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("files saved in", PREP_OUT, "and", OUT)



if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    run(sys.argv[1] if len(sys.argv) > 1 else H2_PATH)