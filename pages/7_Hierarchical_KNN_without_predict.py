import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import adjusted_rand_score

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
# This file is in pages/, so the project folder is one level up.
ROOT = Path(__file__).resolve().parents[1]
# The folder hierarchical_knn_pipeline.py saves its results in.
HIER_DIR = ROOT / "outputs" / "clustering" / "hierarchical_knn_no_sample"
json_path = HIER_DIR / "final_metrics.json"
SURROGATE_TREE_IMAGE = "surrogate_tree_knn.png"

KMEANS_FILE = ROOT / "outputs" / "clustering" / "kmeans" / "kmeans_clusters.csv"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
@st.cache_data
def read_csv(folder, name):
    # The folder is passed in, so each page caches its own files.
    path = folder / name
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def read_json(folder, name):
    # The folder is passed in, so each page caches its own files.
    path = folder / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def show_table(name):
    table = read_csv(HIER_DIR, name)
    if table is None:
        st.warning(f"File not found: outputs/clustering/hierarchical_knn_no_sample/{name}")
        return None
    st.dataframe(table, width="stretch")
    return table


def show_image(name, caption):
    path = HIER_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: outputs/clustering/hierarchical_knn_no_sample/{name}")


# ------------------------------------------------------------------
# Title
# ------------------------------------------------------------------
st.title("Clustering - Hierarchical (KNN + no sample)")
st.write(
    "This page shows the hierarchical clustering segments (version 2). "
    "The tree is built on **all** bookings, with no sample. "
    "It uses the same five features as K-Means: "
    "**ADR, TotalOfSpecialRequests, LeadTime_log, TotalGuests, TotalNights**. "
    "A new booking is given the cluster most of its 15 nearest bookings belong to (KNN). "
    "Its cluster numbers are not the same as those of K-Means."
)

# ------------------------------------------------------------------
# 0) The output folder must exist
# ------------------------------------------------------------------
if not HIER_DIR.exists():
    st.error(
        "Hierarchical (KNN) results not found. Run this first, from the project folder:\n\n"
        "`python src/clustering/hierarchical_knn_pipeline.py`"
    )
    st.stop()

info = read_json(HIER_DIR, "final_metrics.json")
if info is None:
    st.error("File not found: outputs/clustering/hierarchical_knn_no_sample/final_metrics.json")
    st.stop()
metrics = info.get("final_metrics", info)

# ------------------------------------------------------------------
# 1) Chosen model
# ------------------------------------------------------------------
st.subheader("Chosen model")
st.success(
    f"Hierarchical, **{info['linkage']}** linkage, **{info['metric']}** distance, "
    f"**k = {info['k']}**  |  tree built on all bookings"
)

silhouette_name = f"silhouette ({info['metric']})"
silhouette = metrics.get(silhouette_name, metrics.get("silhouette"))
cols = st.columns(3)
cols[0].metric(f"Silhouette ({info['metric']})", f"{silhouette:.4f}" if silhouette is not None else "N/A")
cols[1].metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.4f}")
cols[2].metric("Calinski-Harabasz", f"{metrics['calinski_harabasz']:.1f}")
st.caption(
    "Silhouette: higher is better. "
    "Davies-Bouldin: lower is better. Calinski-Harabasz: higher is better."
)
if "knn_holdout_ari" in metrics and "knn_holdout_agreement" in metrics:
    st.write(
        "KNN check on 10% of bookings it did not learn from: "
        f"ARI **{metrics['knn_holdout_ari']:.4f}**, "
        f"same cluster for **{metrics['knn_holdout_agreement'] * 100:.2f}%** of them."
    )

# ------------------------------------------------------------------
# 2) Dendrogram
# ------------------------------------------------------------------
st.subheader("Dendrogram")
show_image(
    "dendrogram.png",
    "Dendrogram of all bookings; the red line is the cut that gives k clusters.",
)

# ------------------------------------------------------------------
# 3) Cluster profile in words
# ------------------------------------------------------------------
st.subheader("What each cluster looks like - in words")
st.caption(
    "Values are standardised (z-scores): 0 is the average booking, "
    "+1 is one standard deviation above average, -1 is one below. "
    "Very high is +1 or more, High is +0.3 or more, Low is -0.3 or less, "
    "Very low is -1 or less, otherwise Normal. "
    "size_% is the share of all bookings in that cluster."
)
show_table("cluster_profile_words.csv")

# ------------------------------------------------------------------
# 4) Cluster profile in real numbers
# ------------------------------------------------------------------
st.subheader("What each cluster looks like - in real numbers")
st.caption("Mean and median per cluster. LeadTime_days is the lead time in days.")
real_path = HIER_DIR / "cluster_profile_real_units.csv"
if real_path.exists():
    # This file has two header rows (feature name, then mean / median).
    real = pd.read_csv(real_path, header=[0, 1], index_col=0)
    real.columns = [f"{feature} ({stat})" for feature, stat in real.columns]
    real.index.name = "cluster"
    st.dataframe(real, width="stretch")
else:
    st.warning("File not found: outputs/clustering/hierarchical_knn_no_sample/cluster_profile_real_units.csv")

# ------------------------------------------------------------------
# 5) Match with K-Means
# ------------------------------------------------------------------
# Calculated here from the two cluster files (one row per booking, same order).
st.subheader("Match with K-Means")
st.caption(
    "For each hierarchical cluster: the % of its bookings that belong to each "
    "K-Means cluster. Each row adds up to 100%. The biggest number in a row "
    "shows which K-Means cluster it matches."
)
hier_labels = read_csv(HIER_DIR, "hierarchical_clusters.csv")
if hier_labels is None:
    # Backward-compatible name used by older pipeline runs.
    hier_labels = read_csv(HIER_DIR, "hierarchical_clusters2.csv")
if hier_labels is None:
    st.warning(
        "File not found: outputs/clustering/hierarchical_knn_no_sample/"
        "hierarchical_clusters.csv"
    )
else:
    match_table = read_csv(HIER_DIR, "match_with_kmeans.csv")
    if match_table is not None:
        st.dataframe(match_table, width="stretch")

if "ari_with_kmeans" in metrics:
    st.write(
        f"Agreement with K-Means (ARI): **{metrics['ari_with_kmeans']:.3f}** "
        "(1 = identical clusters, 0 = no more than random)."
    )
elif hier_labels is not None and KMEANS_FILE.exists():
    kmeans_labels = pd.read_csv(KMEANS_FILE)
    if len(kmeans_labels) == len(hier_labels):
        ari = adjusted_rand_score(kmeans_labels["cluster"], hier_labels["cluster"])
        st.write(
            f"Agreement with K-Means (ARI): **{ari:.3f}** "
            "(1 = identical clusters, 0 = no more than random)."
        )
    else:
        st.warning("The K-Means and hierarchical cluster files do not have the same bookings.")
elif hier_labels is not None:
    st.warning("File not found: outputs/clustering/kmeans/kmeans_clusters.csv")

    
st.subheader("Interpretation of each cluster")

st.info(
    "**Cluster 0 (49.1%)**\n\n"
    "smaller, cheaper bookings, mostly without special requests: Requests Low (median 0 vs 1), Price Low (median ADR 92.6 vs 106.0), Guests Low (mean 1.6 vs 2.0), lead time and nights Normal."
)

st.info(
    "**Cluster 1 (50.9%)**\n\n"
    "larger, more expensive bookings that usually include a special request: Requests High (median 1), Price High (median ADR 120.7 vs 106.0), Guests High (mean 2.4 vs 2.0), lead time and nights Normal."
)

# ------------------------------------------------------------------
# 6) Validation - cancellation by cluster
# ------------------------------------------------------------------
st.subheader("Validation - cancellation by cluster")
st.caption(
    "Cancellation was not used to build the clusters. It is shown here "
    "to check whether the clusters behave differently."
)
cancel = read_csv(HIER_DIR, "cancellation_rate.csv")
if cancel is None:
    st.warning("File not found: outputs/clustering/hierarchical_knn_no_sample/cancellation_rate.csv")
else:
    # The pipeline calls this column "cluster_knn"; rename it to "cluster".
    cancel = cancel.rename(columns={"cluster_knn": "cluster"})
    st.dataframe(cancel, width="stretch")
    # Overall rate of all bookings, from the same table.
    overall_rate = cancel["cancelled"].sum() / cancel["bookings"].sum() * 100
    st.write(f"Cancellation rate of all bookings: **{overall_rate:.1f}%**")
    chart_data = cancel.set_index("cluster")["cancel_rate_%"]
    st.bar_chart(chart_data)

# ------------------------------------------------------------------
# 7) Validation - decision tree
# ------------------------------------------------------------------
st.subheader("Validation - decision tree")
st.caption(
    "A decision tree (max depth 4) was trained to reproduce the hierarchical "
    "clusters on 70% of the bookings and tested on the other 30%. Each row is "
    "the true cluster, each column is what the tree says, in %. "
    "The diagonal is the share the tree gets right."
)
show_table("validation_tree_per_cluster.csv")
show_image(
    SURROGATE_TREE_IMAGE,
    "Surrogate decision tree for the hierarchical KNN clusters."
)

# ------------------------------------------------------------------
# 8) Figure - PCA
# ------------------------------------------------------------------
st.subheader("Clusters in 2D (PCA)")
st.caption("PCA is only used here to draw the clusters. The plot shows all bookings.")
show_image("pca2d.png", "Hierarchical (KNN + no sample) - 2D PCA")
