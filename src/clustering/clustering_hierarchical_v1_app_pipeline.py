import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, cophenet
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

H2_PATH = "data/H2.csv"
PREP_OUT = Path("outputs/clustering")
OUT = Path("outputs/clustering/hierarchical_v1")
ARTIFACTS = Path("artifacts/clustering")
KMEANS_CLUSTERS = Path("outputs/clustering/kmeans/kmeans_clusters.csv")
VALIDATION_COLS = ["IsCanceled", "ReservationStatus"]
FEATURES = ["ADR", "TotalOfSpecialRequests", "LeadTime_log", "TotalGuests", "TotalNights"]

LINK = "ward"
METRIC = "euclidean"
K = 5
N_SAMPLE = 5000
SAMPLE_SEED = 0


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
    assert list(df.columns) == FEATURES, "the features are not the expected five"

    real = df.reset_index(drop=True).astype(float)
    real["LeadTime_days"] = np.expm1(real["LeadTime_log"]).round()
    scaler = StandardScaler().fit(df)
    scaled = pd.DataFrame(scaler.transform(df), columns=FEATURES)
    validation = validation.reset_index(drop=True)

    PREP_OUT.mkdir(parents=True, exist_ok=True)
    scaled.to_csv(PREP_OUT / "preprocessed.csv", index=False)
    validation.to_csv(PREP_OUT / "preprocessed_validation.csv", index=False)
    return scaled, real, validation, scaler


def fit_model(scaled):
    X = scaled[FEATURES].to_numpy(dtype=np.float64)
    sample_rows = np.random.default_rng(SAMPLE_SEED).choice(len(X), min(N_SAMPLE, len(X)), replace=False)
    X_sample = X[sample_rows]

    Z = linkage(X_sample, method=LINK, metric=METRIC)
    sample_labels = fcluster(Z, K, "maxclust") - 1

    assigner = NearestCentroid().fit(X_sample, sample_labels)
    labels = assigner.predict(X)
    assert len(np.unique(labels)) == K, "not every cluster got bookings"

    midx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)
    metrics = {
        "linkage": LINK,
        "metric": METRIC,
        "k": K,
        "sample_size": len(X_sample),
        "silhouette": float(silhouette_score(X[midx], labels[midx])),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "cophenetic": float(cophenet(Z, pdist(X_sample, metric=METRIC))[0]),
        "cluster_sizes_%": (np.bincount(labels) / len(labels) * 100).round(1).tolist(),
    }
    return Z, X, labels, assigner, midx, metrics


def dendrogram_plot(Z, n_sample):
    cut = (Z[-K, 2] + Z[-(K - 1), 2]) / 2
    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(Z, truncate_mode="lastp", p=30, show_leaf_counts=True, color_threshold=cut, leaf_rotation=45, ax=ax)
    ax.axhline(cut, color="red", ls="--", label=f"cut at k = {K}")
    ax.set(title=f"{LINK.capitalize()} ({METRIC}) dendrogram, sample of {n_sample:,} bookings", ylabel="Linkage distance")
    ax.legend()
    fig.savefig(OUT / "dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def pca_plots(X, labels, MODEL, midx):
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


def interpret(scaled, real, labels):
    profile = scaled.groupby(labels).mean().round(2)
    profile.insert(0, "size_%", (np.bincount(labels) / len(labels) * 100).round(1))
    profile.index.name = "cluster"
    words = profile[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
    words.insert(0, "size_%", profile["size_%"])
    print("Cluster profile (standardized values):")
    print(words, "\n")

    cols = ["ADR", "TotalGuests", "TotalNights", "LeadTime_days", "TotalOfSpecialRequests"]
    seg = pd.Series([f"cluster {c}" for c in labels], name="cluster")
    r = real.reset_index(drop=True).assign(cluster=seg)
    real_profile = r.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
    real_profile.loc["ALL bookings"] = r[cols].agg(["mean", "median"]).T.stack().round(1)
    print("Cluster profile (real units):")
    print(real_profile, "\n")

    profile.to_csv(OUT / "cluster_profile.csv")
    words.to_csv(OUT / "cluster_profile_words.csv")
    real_profile.to_csv(OUT / "cluster_profile_real_units.csv")


def match_with_kmeans(labels):
    if not KMEANS_CLUSTERS.exists():
        print(f"{KMEANS_CLUSTERS} not found: run the K-Means pipeline first to see the match with K-Means.\n")
        return None
    kmeans_labels = pd.read_csv(KMEANS_CLUSTERS)["cluster"].to_numpy()
    assert len(kmeans_labels) == len(labels), "the K-Means clusters file does not match the bookings"
    match = pd.crosstab(labels, kmeans_labels, rownames=["hierarchical v1"], colnames=["K-Means"], normalize="index") * 100
    print("% of each hierarchical v1 cluster that comes from each K-Means cluster (each row adds up to 100%):")
    print(match.round(1), "\n")
    match.round(1).to_csv(OUT / "match_with_kmeans.csv")
    return kmeans_labels


def cancellation(validation, labels):
    v = validation.reset_index(drop=True).assign(cluster=labels)
    cancel = v.groupby("cluster")["IsCanceled"].agg(bookings="count", cancelled="sum")
    cancel["cancel_rate_%"] = (cancel["cancelled"] / cancel["bookings"] * 100).round(1)
    print("Cancellation rate per cluster:")
    print(cancel)
    print("overall cancellation rate:", round(v["IsCanceled"].mean() * 100, 1), "%")
    print("cancelled bookings add up:", cancel["cancelled"].sum() == v["IsCanceled"].sum(), "\n")
    cancel.to_csv(OUT / "cancellation_rate.csv")


def surrogate_tree(scaled, labels):
    X_tr, X_te, y_tr, y_te = train_test_split(scaled[FEATURES], labels, test_size=0.3, random_state=0)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)
    pred = tree.predict(X_te)
    accuracy = (pred == y_te).mean() * 100
    print("tree accuracy on held-out bookings:", round(accuracy, 1), "%")
    per_cluster = pd.crosstab(y_te, pred, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100
    print(per_cluster.round(1), "\n")
    per_cluster.round(1).to_csv(OUT / "tree_per_cluster.csv")

    plt.figure(figsize=(34, 12))
    plot_tree(tree, feature_names=FEATURES, class_names=[f"cluster {c}" for c in tree.classes_],
              filled=True, rounded=True, impurity=False, proportion=True, fontsize=9)
    plt.title("Decision tree that reproduces the hierarchical (v1: KNC + sample) clusters (values scaled: 0 = average booking)")
    plt.savefig(OUT / "decision_tree.png", dpi=150, bbox_inches="tight")
    plt.close()
    return accuracy


def make_features(lead_time_days, adr, adults, children, babies, weekend_nights, week_nights, special_requests):
    return pd.DataFrame([{
        "ADR": adr,
        "TotalOfSpecialRequests": special_requests,
        "LeadTime_log": np.log1p(lead_time_days),
        "TotalGuests": adults + children + babies,
        "TotalNights": weekend_nights + week_nights,
    }])[FEATURES]


def predict_cluster(bundle, booking):
    scaled_booking = bundle["scaler"].transform(booking[bundle["features"]])
    cluster = int(bundle["assigner"].predict(scaled_booking)[0])
    return cluster


def run(path):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    scaled, real, validation, scaler = preprocess(path)
    print("bookings:", len(scaled), "| features:", FEATURES, "\n")

    Z, X, labels, assigner, midx, metrics = fit_model(scaled)
    print(pd.Series(metrics).to_frame("final model"), "\n")
    dendrogram_plot(Z, metrics["sample_size"])
    pca_plots(X, labels, f"Hierarchical v1 ({LINK})", midx)
    pd.DataFrame({"row_index": np.arange(len(labels)), "cluster": labels}).to_csv(OUT / "hierarchical_clusters.csv", index=False)

    interpret(scaled, real, labels)
    kmeans_labels = match_with_kmeans(labels)
    cancellation(validation, labels)
    metrics["tree_accuracy_%"] = float(surrogate_tree(scaled, labels))
    if kmeans_labels is not None:
        metrics["ari_with_kmeans"] = float(adjusted_rand_score(kmeans_labels, labels))
        print("ARI with K-Means (v1):", round(metrics["ari_with_kmeans"], 3), "\n")

    with open(OUT / "final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    joblib.dump({"scaler": scaler, "assigner": assigner, "features": FEATURES,
                 "linkage": LINK, "metric": METRIC, "k": K},
                ARTIFACTS / "hierarchical_v1.joblib")
    print("files saved in", PREP_OUT, ",", OUT, "and", ARTIFACTS)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else H2_PATH)
