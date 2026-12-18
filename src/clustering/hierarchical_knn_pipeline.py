import json
from pathlib import Path

import fastcluster
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

H2_PATH = "data/H2.csv"
KMEANS_LABELS_PATH = "outputs/clusteringfinal/kmeans_final4/kmeans_clusters.csv"
OUT = Path("outputs/clustering/hierarchical_knn_no_sample")
ARTIFACTS = Path("artifacts/clustering")

FEATURES = ["ADR", "TotalOfSpecialRequests", "LeadTime_log", "TotalGuests", "TotalNights"]
VALIDATION_COLS = ["IsCanceled", "ReservationStatus"]
LINK, METRIC, K = "complete", "cosine", 2
N_NEIGHBORS = 15
HOLDOUT = 0.10
SIL_CHUNK = 500


def preprocess(path):
    df = pd.read_csv(path)
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].str.strip()
    df = df.replace(r"^\s*$", pd.NA, regex=True).replace(["NULL", "Undefined"], pd.NA)
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=["Children", "Country"]).copy()
    df = df[df["Adults"] != 0].copy()
    df = df[(df["StaysInWeekendNights"] != 0) | (df["StaysInWeekNights"] != 0)].copy()
    df["LeadTime_log"] = np.log1p(df["LeadTime"])
    df = df[df["Babies"] < 9].copy()
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df = df[df["ADR"] < 5000].copy().reset_index(drop=True)

    real = df[FEATURES].astype(float)
    real["LeadTime_days"] = df["LeadTime"]
    val = df[VALIDATION_COLS].copy()
    scaler = StandardScaler().fit(real[FEATURES])
    scaled = pd.DataFrame(scaler.transform(real[FEATURES]), columns=FEATURES)
    return scaled, real, val, scaler


def knn_vote(index, distance, labels, n_clusters):
    weights = 1.0 / np.maximum(distance, 1e-12)
    voted = labels[index]
    n_queries = len(index)
    cell = (np.arange(n_queries)[:, None] * n_clusters + voted).ravel()
    votes = np.bincount(cell, weights=weights.ravel(), minlength=n_queries * n_clusters)
    return votes.reshape(n_queries, n_clusters).argmax(axis=1)


class KnnAssigner:
    def __init__(self, metric="euclidean", n_neighbors=15):
        self.metric = metric
        self.n_neighbors = n_neighbors

    def fit(self, X_reference, labels):
        self.labels_ = np.asarray(labels, dtype=int)
        self.n_clusters_ = int(self.labels_.max()) + 1
        k = max(2, min(self.n_neighbors, len(self.labels_)))
        self.nn_ = NearestNeighbors(n_neighbors=k, metric=self.metric).fit(np.asarray(X_reference, dtype=float))
        return self

    def predict(self, X_query):
        distance, index = self.nn_.kneighbors(np.asarray(X_query, dtype=float))
        return knn_vote(index, distance, self.labels_, self.n_clusters_)

    def outlier_score(self, X_query, exclude_self=False):
        distance, _ = self.nn_.kneighbors(np.asarray(X_query, dtype=float))
        return distance[:, 1] if exclude_self else distance[:, 0]


def exact_silhouette(X, labels, metric, chunk=SIL_CHUNK):
    n, n_clusters = len(X), int(labels.max()) + 1
    membership = np.zeros((n, n_clusters))
    membership[np.arange(n), labels] = 1.0
    size = membership.sum(axis=0)
    total = 0.0
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sums = pairwise_distances(X[start:stop], X, metric=metric) @ membership
        rows = np.arange(stop - start)
        own = labels[start:stop]
        a = sums[rows, own] / np.maximum(size[own] - 1, 1)
        mean_to = sums / size
        mean_to[rows, own] = np.inf
        b = mean_to.min(axis=1)
        den = np.maximum(a, b)
        s = np.divide(b - a, den, out=np.zeros_like(a), where=den > 0)
        total += np.where(size[own] > 1, s, 0.0).sum()
    return total / n


def fit_model(X):
    Z = fastcluster.linkage(pdist(X, metric=METRIC), method=LINK, preserve_input=False)
    labels = cut_tree(Z, n_clusters=K).ravel().astype(int)
    assigner = KnnAssigner(METRIC, N_NEIGHBORS).fit(X, labels)
    train, test = train_test_split(np.arange(len(X)), test_size=HOLDOUT, random_state=0)
    check = KnnAssigner(METRIC, N_NEIGHBORS).fit(X[train], labels[train]).predict(X[test])
    metrics = {
        f"silhouette ({METRIC})": exact_silhouette(X, labels, METRIC),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(X, labels),
        "cluster_sizes_%": (np.bincount(labels) / len(labels) * 100).round(1).tolist(),
        "knn_holdout_ari": adjusted_rand_score(labels[test], check),
        "knn_holdout_agreement": float((check == labels[test]).mean()),
    }
    return Z, labels, assigner, metrics


def plot_model(Z, X, labels):
    cut = (Z[-K, 2] + Z[-(K - 1), 2]) / 2
    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(Z, truncate_mode="lastp", p=30, show_leaf_counts=True, color_threshold=cut, leaf_rotation=45, ax=ax)
    ax.axhline(cut, color="red", ls="--", label=f"cut at k = {K}")
    ax.set(title=f"{LINK.capitalize()} ({METRIC}) dendrogram, all {len(X):,} bookings", ylabel="Linkage distance")
    ax.legend()
    fig.savefig(OUT / "dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    share = np.bincount(labels) / len(labels) * 100
    pca = PCA(2, random_state=0)
    xy = pca.fit_transform(X)
    var = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(K):
        ax.scatter(xy[labels == c, 0], xy[labels == c, 1], s=3, alpha=.4, rasterized=True,
                   label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set(xlabel=f"PC1 ({var[0]:.1f}%)", ylabel=f"PC2 ({var[1]:.1f}%)",
           title=f"Hierarchical ({LINK}, {METRIC}), k = {K} - 2D PCA")
    ax.legend(markerscale=4, fontsize=8)
    fig.savefig(OUT / "pca2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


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


def interpret(scaled, real, labels, kmeans_labels):
    profile = scaled.groupby(labels).mean().round(2)
    profile.insert(0, "size_%", (np.bincount(labels) / len(labels) * 100).round(1))
    profile.index.name = "cluster"
    words = profile[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
    words.insert(0, "size_%", profile["size_%"])

    cols = ["ADR", "TotalGuests", "TotalNights", "LeadTime_days", "TotalOfSpecialRequests"]
    seg = pd.Series([f"cluster {c}" for c in labels], name="cluster")
    r = real.assign(cluster=seg)
    real_profile = r.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
    real_profile.loc["ALL bookings"] = r[cols].agg(["mean", "median"]).T.stack().round(1)

    profile.to_csv(OUT / "cluster_profile.csv")
    words.to_csv(OUT / "cluster_profile_words.csv")
    real_profile.to_csv(OUT / "cluster_profile_real_units.csv")
    print(words, "\n")
    print(real_profile, "\n")

    if kmeans_labels is not None:
        match = pd.crosstab(labels, kmeans_labels, rownames=["KNN + no sample"], colnames=["K-Means"],
                            normalize="index") * 100
        match.round(1).to_csv(OUT / "match_with_kmeans.csv")
        print(match.round(1), "\n")


def validate(scaled, val, labels, kmeans_labels):
    v = val.assign(cluster_knn=labels)
    cancel = v.groupby("cluster_knn")["IsCanceled"].agg(bookings="count", cancelled="sum")
    cancel["cancel_rate_%"] = (cancel["cancelled"] / cancel["bookings"] * 100).round(1)
    cancel.to_csv(OUT / "cancellation_rate.csv")
    print(cancel)
    print("overall cancellation rate:", round(v["IsCanceled"].mean() * 100, 1), "%")
    print("cancelled bookings add up:", cancel["cancelled"].sum() == v["IsCanceled"].sum(), "\n")

    X_tr, X_te, y_tr, y_te = train_test_split(scaled[FEATURES], labels, test_size=0.3, random_state=0)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)
    pred = tree.predict(X_te)
    print("tree accuracy on held-out bookings:", round((pred == y_te).mean() * 100, 1), "%")
    per_cluster = pd.crosstab(y_te, pred, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100
    per_cluster.round(1).to_csv(OUT / "tree_per_cluster.csv")
    print(per_cluster.round(1), "\n")

    plt.figure(figsize=(34, 12))
    plot_tree(tree, feature_names=FEATURES, class_names=[f"cluster {c}" for c in tree.classes_],
              filled=True, rounded=True, impurity=False, proportion=True, fontsize=9)
    plt.title("Decision tree that reproduces the hierarchical (KNN + no sample) clusters (values scaled: 0 = average booking)")
    plt.savefig(OUT / "decision_tree.png", dpi=150, bbox_inches="tight")
    plt.savefig(OUT / "surrogate_tree_knn.png", dpi=150, bbox_inches="tight")
    plt.close()

    if kmeans_labels is not None:
        print("ARI with K-Means (KNN + no sample):", round(adjusted_rand_score(kmeans_labels, labels), 3), "\n")


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    scaled, real, val, scaler = preprocess(H2_PATH)
    X = np.ascontiguousarray(scaled[FEATURES].to_numpy(dtype=np.float64))
    print("bookings:", len(X), "| features:", FEATURES, "\n")

    Z, labels, assigner, metrics = fit_model(X)
    print(pd.Series(metrics).to_frame("final model"), "\n")
    plot_model(Z, X, labels)

    pd.DataFrame({"row_index": np.arange(len(X)), "cluster": labels}).to_csv(OUT / "hierarchical_clusters.csv", index=False)
    pd.DataFrame({"row_index": np.arange(len(X)), "cluster": labels}).to_csv(OUT / "hierarchical_clusters2.csv", index=False)
    json.dump({"linkage": LINK, "metric": METRIC, "k": K, "final_metrics": metrics},
              open(OUT / "final_metrics.json", "w"), indent=2, default=float)
    joblib.dump({"scaler": scaler, "assigner": assigner, "features": FEATURES,
                 "outlier_threshold_p99": float(np.quantile(assigner.outlier_score(X, exclude_self=True), 0.99)),
                 "linkage": LINK, "metric": METRIC, "k": K},
                ARTIFACTS / "hierarchical_knn_no_sample.joblib")

    kmeans_labels = None
    if Path(KMEANS_LABELS_PATH).exists():
        kmeans_labels = pd.read_csv(KMEANS_LABELS_PATH)["cluster"].to_numpy()
        assert len(kmeans_labels) == len(labels), "the K-Means clusters file does not match the bookings"

    interpret(scaled, real, labels, kmeans_labels)
    validate(scaled, val, labels, kmeans_labels)


if __name__ == "__main__":
    main()
