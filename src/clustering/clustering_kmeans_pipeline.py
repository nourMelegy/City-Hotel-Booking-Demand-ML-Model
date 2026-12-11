"""K-Means clustering pipeline: CSV with the H2 columns -> preprocessing -> final K-Means -> interpretation -> validation.

Run:  python clustering_kmeans_pipeline.py H2.csv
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

OUT = Path("outputs/clustering/kmeans")
MODEL_FILE = Path("artifacts/clustering_kmeans.joblib")
SEEDS = [0, 1, 2]                      # fixed seeds (reproducible)
K_RANGE = range(2, 11)                 # k = 2 ... 10
K_MIN = 2
MIN_SHARE = 0.02                       # every cluster must hold at least 2% of bookings
STAB_MIN = 0.90                        # stability (ARI across seeds) must be at least 0.90
VALIDATION_COLS = ["IsCanceled", "ReservationStatus", "MarketSegment",
                   "CustomerType", "DepositType", "ArrivalDateMonth"]


# ---------------------------------------------------------------- 1. preprocessing (preprocessingfinal1 steps)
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


# ---------------------------------------------------------------- 2. modelling (kmeans_final4)
def model(df):
    FEATURES = list(df.columns)
    X = df[FEATURES].to_numpy(dtype=np.float64)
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

    def run(make):
        labels, times = [], []
        for s in SEEDS:
            t0 = time.time(); m = make(s).fit(X); times.append(time.time() - t0)
            labels.append(m.labels_)
        return summarize(labels, times)

    def mean_rank(d):
        return pd.concat([d.silhouette.rank(ascending=False),
                          d.davies_bouldin.rank(ascending=True),
                          d.calinski_harabasz.rank(ascending=False)], axis=1).mean(axis=1)

    # search over k
    grid = pd.DataFrame([{"k": k, **run(lambda s: KMeans(k, init="k-means++", n_init=10, max_iter=500, random_state=s))}
                         for k in K_RANGE if k < len(X)])
    valid = grid[(grid.min_share >= MIN_SHARE) & (grid.stability >= STAB_MIN) & (grid.k >= K_MIN)].copy()
    assert len(valid), "no k passes the rule; look at `grid`"
    valid["mean_rank"] = mean_rank(valid)
    best = valid.sort_values(["mean_rank", "silhouette"], ascending=[True, False]).iloc[0]
    K = int(best.k)

    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for ax, (col, title) in zip(axes.ravel(), [("silhouette", "Silhouette (higher is better)"),
                                               ("davies_bouldin", "Davies-Bouldin (lower is better)"),
                                               ("calinski_harabasz", "Calinski-Harabasz (higher is better)"),
                                               ("min_share", "Smallest cluster share"),
                                               ("stability", "Stability (ARI across seeds)"),
                                               ("fit_s", "Fit time per seed (s)")]):
        ax.plot(grid.k, grid[col], marker="o"); ax.axvline(K, color="black", ls="--", alpha=.6)
        ax.set_title(title); ax.set_xlabel("k"); ax.grid(True)
    fig.tight_layout(); fig.savefig(OUT / "k_search.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # baseline vs tuned
    cols = ["silhouette", "davies_bouldin", "calinski_harabasz", "min_share", "stability", "fit_s"]
    compare = pd.DataFrame({
        "baseline (defaults, k=8)": pd.Series(run(lambda s: KMeans(random_state=s)))[cols],
        f"baseline (defaults, k={K})": pd.Series(run(lambda s: KMeans(n_clusters=K, random_state=s)))[cols],
        f"tuned (k={K}, k-means++, n_init=10)": best[cols]}).astype(float).round(4)
    compare.to_csv(OUT / "baseline_vs_tuned.csv")
    grid.to_csv(OUT / "k_search.csv", index=False)
    json.dump({"model": "KMeans", "features": FEATURES,
               "search_space": {"k": list(K_RANGE), "init": "k-means++", "n_init": 10, "max_iter": 500, "seeds": SEEDS},
               "rule": "every cluster >= 2%, stability >= 0.90, k >= 2; best mean rank of silhouette, Davies-Bouldin, Calinski-Harabasz",
               "best": {"k": K, **{c: float(best[c]) for c in cols}}},
              open(OUT / "best_config.json", "w"), indent=2)

    # final model
    t0 = time.time()
    final = KMeans(K, init="k-means++", n_init=10, max_iter=500, random_state=0).fit(X)
    labels = final.labels_
    fit_info = f"fit time {time.time() - t0:.1f}s | converged after {final.n_iter_} of 500 iterations"

    # PCA 2D and 3D
    share = np.bincount(labels) / len(labels) * 100
    pca2 = PCA(2, random_state=0); xy = pca2.fit_transform(X); v2 = pca2.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(K):
        m = midx[labels[midx] == c]
        ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set(xlabel=f"PC1 ({v2[0]:.1f}%)", ylabel=f"PC2 ({v2[1]:.1f}%)", title=f"K-Means, k = {K} - 2D PCA")
    ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / "pca2d.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    pca3 = PCA(3, random_state=0); X3 = pca3.fit_transform(X); v3 = pca3.explained_variance_ratio_ * 100
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(111, projection="3d")
    for c in range(K):
        m = midx[labels[midx] == c]
        ax.scatter(X3[m, 0], X3[m, 1], X3[m, 2], s=5, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set_xlabel(f"PC1 ({v3[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({v3[1]:.1f}%)"); ax.set_zlabel(f"PC3 ({v3[2]:.1f}%)")
    ax.set_title(f"K-Means, k = {K} - 3D PCA"); ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / "pca3d.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    html = None
    try:                                                      # interactive 3D plot (needs plotly)
        import plotly.express as px
        plot_df = pd.DataFrame({"PC1": X3[midx, 0], "PC2": X3[midx, 1], "PC3": X3[midx, 2],
                                "cluster": [f"cluster {c}" for c in labels[midx]]})
        fig3 = px.scatter_3d(plot_df, x="PC1", y="PC2", z="PC3", color="cluster", opacity=0.6, height=750,
                             labels={"PC1": f"PC1 ({v3[0]:.1f}%)", "PC2": f"PC2 ({v3[1]:.1f}%)", "PC3": f"PC3 ({v3[2]:.1f}%)"},
                             title=f"K-Means, k = {K} - drag to rotate")
        fig3.update_traces(marker=dict(size=2))
        html = OUT / "pca3d_interactive.html"
        fig3.write_html(html)
    except ImportError:
        pass

    pd.DataFrame({"row_index": np.arange(len(df)), "cluster": labels}).to_csv(OUT / "kmeans_clusters.csv", index=False)
    return {"features": FEATURES, "k": K, "labels": labels, "grid": grid, "baseline_vs_tuned": compare,
            "fit_info": fit_info, "pca3d_html": html, "final": final}


# ---------------------------------------------------------------- 3. interpretation (two tables)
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


# ---------------------------------------------------------------- 4. validation (IsCanceled + decision tree)
def validate(df, validation, labels, FEATURES):
    cancel = None
    if "IsCanceled" in validation.columns:
        cancel = validation.groupby(labels)["IsCanceled"].agg(bookings="count", cancelled="sum")
        cancel["cancel_rate_%"] = (cancel["cancelled"] / cancel["bookings"] * 100).round(1)
        cancel.index.name = "cluster"
        cancel.loc["ALL bookings"] = [len(validation), validation["IsCanceled"].sum(),
                                      round(validation["IsCanceled"].mean() * 100, 1)]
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
    plt.title("Decision tree that reproduces the K-Means clusters (values scaled: 0 = average booking)", fontsize=20)
    plt.savefig(OUT / "decision_tree.png", dpi=90, bbox_inches="tight"); plt.close()
    return cancel, accuracy, per_cluster


# ---------------------------------------------------------------- run everything
def run(path):
    OUT.mkdir(parents=True, exist_ok=True)
    df, real, validation, scaler = preprocess(path)
    m = model(df)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": "KMeans", "features": m["features"], "scaler": scaler, "kmeans": m["final"]}, MODEL_FILE)
    words, real_profile = interpret(df, real, m["labels"], m["features"])
    cancel, tree_accuracy, tree_per_cluster = validate(df, validation, m["labels"], m["features"])
    return {"bookings": len(df), "k": m["k"], "fit_info": m["fit_info"],
            "k_search": m["grid"], "baseline_vs_tuned": m["baseline_vs_tuned"],
            "cluster_profile_words": words, "cluster_profile_real_units": real_profile,
            "cancellation": cancel, "tree_accuracy_%": tree_accuracy, "tree_per_cluster": tree_per_cluster,
            "figures": {"k_search": OUT / "k_search.png", "pca2d": OUT / "pca2d.png", "pca3d": OUT / "pca3d.png",
                        "pca3d_interactive": m["pca3d_html"], "decision_tree": OUT / "decision_tree.png"},
            "model_file": MODEL_FILE}


# ---------------------------------------------------------------- 5. saved model: put NEW bookings into clusters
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
    """Load the saved model (no retraining) and return the cluster of each booking (-1 = cannot be clustered)."""
    art = joblib.load(model_file)
    f, reason = booking_features(bookings)
    ok = (reason == "").to_numpy()
    cluster = np.full(len(f), -1)
    if ok.any():
        cluster[ok] = art["kmeans"].predict(art["scaler"].transform(f.loc[ok, art["features"]]))
    return pd.DataFrame({"cluster": cluster, "note": reason.to_numpy()}, index=bookings.index)


if __name__ == "__main__":
    res = run(sys.argv[1] if len(sys.argv) > 1 else "H2.csv")
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print("bookings:", res["bookings"], "| chosen k =", res["k"], "|", res["fit_info"])
    print(res["baseline_vs_tuned"], "\n")
    print(res["cluster_profile_words"], "\n")
    print(res["cluster_profile_real_units"], "\n")
    print(res["cancellation"], "\n")
    print("tree accuracy:", res["tree_accuracy_%"], "%")
    print("files saved in", OUT, "| model saved in", MODEL_FILE)
