import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
# This file is in pages/, so the project folder is one level up.
ROOT = Path(__file__).resolve().parents[1]
HIER_DIR = ROOT / "outputs" / "clustering" / "hierarchical_v1"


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
        st.warning(f"File not found: outputs/clustering/hierarchical_v1/{name}")
        return None
    st.dataframe(table, width="stretch")
    return table


def show_image(name, caption):
    path = HIER_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: outputs/clustering/hierarchical_v1/{name}")


# ------------------------------------------------------------------
# Title
# ------------------------------------------------------------------
st.title("Clustering - Hierarchical (KNC + sample)")
st.write(
    "This page shows the hierarchical clustering segments (version 1). "
    "The tree is built on a random sample of bookings, and every booking is "
    "then given the cluster of its nearest cluster centre (NearestCentroid). "
    "It uses the same five features as K-Means: "
    "**ADR, TotalOfSpecialRequests, LeadTime_log, TotalGuests, TotalNights**. "
    "Its cluster numbers are not the same as those of K-Means."
)

# ------------------------------------------------------------------
# 0) The output folder must exist
# ------------------------------------------------------------------
if not HIER_DIR.exists():
    st.error(
        "Hierarchical results not found. Run this first, from the project folder:\n\n"
        "`python src/clustering/clustering_hierarchical_v1_app_pipeline.py data/H2.csv`"
    )
    st.stop()

metrics = read_json(HIER_DIR, "final_metrics.json")
if metrics is None:
    st.error("File not found: outputs/clustering/hierarchical_v1/final_metrics.json")
    st.stop()

# ------------------------------------------------------------------
# 1) Chosen model
# ------------------------------------------------------------------
st.subheader("Chosen model")
st.success(
    f"Hierarchical, **{metrics['linkage']}** linkage, **{metrics['metric']}** distance, "
    f"**k = {metrics['k']}**  |  tree built on a sample of {metrics['sample_size']:,} bookings"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Silhouette", f"{metrics['silhouette']:.4f}")
c2.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.4f}")
c3.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz']:.1f}")
c4.metric("Cophenetic", f"{metrics['cophenetic']:.4f}")
st.caption(
    "Silhouette: higher is better. Davies-Bouldin: lower is better. "
    "Calinski-Harabasz: higher is better. Cophenetic: how well the tree keeps "
    "the original distances between the sampled bookings (1 is perfect)."
)

# ------------------------------------------------------------------
# 2) Dendrogram
# ------------------------------------------------------------------
st.subheader("Dendrogram")
show_image(
    "dendrogram.png",
    "Dendrogram of the sampled bookings; the red line is the cut that gives k clusters.",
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
    st.warning("File not found: outputs/clustering/hierarchical_v1/cluster_profile_real_units.csv")

# ------------------------------------------------------------------
# 5) Match with K-Means
# ------------------------------------------------------------------
st.subheader("Match with K-Means")
st.caption(
    "For each hierarchical cluster: the % of its bookings that belong to each "
    "K-Means cluster. Each row adds up to 100%. The biggest number in a row "
    "shows which K-Means cluster it matches."
)
show_table("match_with_kmeans.csv")
if "ari_with_kmeans" in metrics:
    st.write(
        f"Agreement with K-Means (ARI): **{metrics['ari_with_kmeans']:.3f}** "
        "(1 = identical clusters, 0 = no more than random)."
    )


st.subheader("Interpretation of each cluster")

st.info(
    "**Cluster 0 (25.8%)**\n\n"
    "short trips booked a few days before arrival, mostly by one person: Lead time Very low (median 6 vs 51 days), shorter stays (median 2 nights), fewer guests (median 1), price and requests Low."
)

st.info(
    "**Cluster 1 (7.3%)**\n\n"
    "stays of about a week planned months in advance: Nights Very high (median 7 vs 3), Lead time High (median 95 days), price, guests and requests Normal."
)

st.info(
    "**Cluster 2 (45.4%)**\n\n"
    "ordinary bookings for two people, about 3 nights, made months ahead: no Very high or Very low value, Lead time High (median 86 vs 51 days), requests Low."
)

st.info(
    "**Cluster 3 (7.2%)**\n\n"
    "larger groups paying a much higher price per night: Guests Very high (median 3 vs 2), Price Very high (median ADR 190.0 vs 106.0), lead time, nights and requests Normal."
)

st.info(
    "**Cluster 4 (14.3%)**\n\n"
    "ordinary bookings by guests who ask for specific things: Requests Very high (median 2 vs 1), guests slightly higher (mean 2.2 vs 2.0), lead time, price and nights Normal."
)

# ------------------------------------------------------------------
# 6) Validation - cancellation by cluster
# ------------------------------------------------------------------
st.subheader("Validation - cancellation by cluster")
st.caption(
    "Cancellation was not used to build the clusters. It is shown here "
    "to check whether the clusters behave differently."
)
cancel = show_table("cancellation_rate.csv")
if cancel is not None:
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
    "the true cluster, each column is what the tree says, in %."
)
st.write(f"Tree accuracy on held-out bookings: **{metrics['tree_accuracy_%']:.1f}%**")
show_table("tree_per_cluster.csv")
show_image(
    "decision_tree.png",
    "Decision tree that reproduces the hierarchical clusters (values scaled: 0 = average booking).",
)

# ------------------------------------------------------------------
# 8) Figures - PCA
# ------------------------------------------------------------------
st.subheader("Clusters in 2D and 3D (PCA)")
st.caption(
    "PCA is only used here to draw the clusters. "
    "The plots show a fixed sample of 10,000 bookings."
)
c1, c2 = st.columns(2)
with c1:
    show_image("pca2d.png", "Hierarchical - 2D PCA")
with c2:
    show_image("pca3d.png", "Hierarchical - 3D PCA")
