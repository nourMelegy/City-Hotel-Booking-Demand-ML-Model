import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
# This file is in pages/, so the project folder is one level up.
ROOT = Path(__file__).resolve().parents[1]
GMM_DIR = ROOT / "outputs" / "clustering" / "gmm"
json_path = GMM_DIR / "final_metrics.json"
MODEL_FILE = ROOT / "artifacts" / "clustering" / "gmm.joblib"

# The predict functions come from the GMM pipeline file.
# If that file is missing, the results above the form still work.
try:
    from src.clustering.clustering_gmm_app_pipeline import make_features, predict_cluster
    IMPORT_ERROR = None
except Exception as error:
    make_features = None
    predict_cluster = None
    IMPORT_ERROR = str(error)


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
    table = read_csv(GMM_DIR, name)
    if table is None:
        st.warning(f"File not found: outputs/clustering/gmm/{name}")
        return None
    st.dataframe(table, width="stretch")
    return table


def show_image(name, caption):
    path = GMM_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Figure not found: outputs/clustering/gmm/{name}")


@st.cache_resource
def load_model(path):
    # The path is passed in, so each page caches its own model file.
    return joblib.load(path)


# ------------------------------------------------------------------
# Title
# ------------------------------------------------------------------
st.title("Clustering - Gaussian Mixture Model (GMM)")
st.write(
    "This page shows the GMM customer segments. "
    "The GMM uses its own preprocessing and only three features: "
    "**LeadTime_log, TotalNights and ADR**. "
    "Some bookings are removed by that preprocessing and get no GMM cluster."
)

# ------------------------------------------------------------------
# 0) The output folder must exist
# ------------------------------------------------------------------
if not GMM_DIR.exists():
    st.error(
        "GMM results not found. Run this first, from the project folder:\n\n"
        "`python src/clustering/clustering_gmm_app_pipeline.py data/H2.csv`"
    )
    st.stop()

metrics = read_json(GMM_DIR, "final_metrics.json")
if metrics is None:
    st.error("File not found: outputs/clustering/gmm/final_metrics.json")
    st.stop()

# ------------------------------------------------------------------
# 1) Chosen model
# ------------------------------------------------------------------
st.subheader("Chosen model")
st.success(
    f"GMM, **k = {metrics['k']}**, covariance type **{metrics['covariance_type']}**  |  "
    f"{metrics['clustered']:,} bookings clustered, {metrics['removed']:,} removed"
)
st.write(
    f"- Removed by the GMM preprocessing: **{metrics['lowest_price_removed']}** bookings "
    f"with the lowest price, and **{metrics['outliers_removed']}** outliers.\n"
    f"- Bookings less than 60% sure of their cluster: "
    f"**{metrics['less_than_60%_sure_%']:.1f}%**."
)

c1, c2, c3 = st.columns(3)
c1.metric("Silhouette", f"{metrics['silhouette']:.4f}")
c2.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.4f}")
c3.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz']:.1f}")
st.caption(
    "Silhouette: higher is better. Davies-Bouldin: lower is better. "
    "Calinski-Harabasz: higher is better. These scores are calculated on "
    "the three GMM features after the GMM preprocessing."
)

# ------------------------------------------------------------------
# 2) Cluster profile in words
# ------------------------------------------------------------------
st.subheader("What each cluster looks like - in words")
st.caption(
    "Values are standardised (z-scores): 0 is the average booking, "
    "+1 is one standard deviation above average, -1 is one below. "
    "Very high is +1 or more, High is +0.3 or more, Low is -0.3 or less, "
    "Very low is -1 or less, otherwise Normal. "
    "Special requests and guests were NOT used to build the GMM clusters; "
    "they only describe them. size_% is the share of the clustered bookings."
)
show_table("cluster_profile_words.csv")

# ------------------------------------------------------------------
# 3) Cluster profile in real numbers
# ------------------------------------------------------------------
st.subheader("What each cluster looks like - in real numbers")
st.caption(
    "Mean and median per cluster. LeadTime_days is the lead time in days. "
    "The ALL bookings row covers all 52,814 bookings."
)
real_path = GMM_DIR / "cluster_profile_real_units.csv"
if real_path.exists():
    # This file has two header rows (feature name, then mean / median).
    real = pd.read_csv(real_path, header=[0, 1], index_col=0)
    real.columns = [f"{feature} ({stat})" for feature, stat in real.columns]
    real.index.name = "cluster"
    st.dataframe(real, width="stretch")
else:
    st.warning("File not found: outputs/clustering/gmm/cluster_profile_real_units.csv")

# ------------------------------------------------------------------
# 4) Match with K-Means
# ------------------------------------------------------------------
st.subheader("Match with K-Means")
st.caption(
    "For each GMM cluster: the % of its bookings that belong to each K-Means "
    "cluster. Each row adds up to 100%. The biggest number in a row shows "
    "which K-Means cluster it matches."
)
show_table("match_with_kmeans.csv")
if metrics.get("ari_with_kmeans") is not None:
    st.write(
        f"Agreement with K-Means (ARI): **{metrics['ari_with_kmeans']:.3f}** "
        "(1 = identical clusters, 0 = no more than random)."
    )
    # ------------------------------------------------------------------
# Interpretation of each cluster
# ------------------------------------------------------------------
st.subheader("Interpretation of each cluster")

st.info(
    "**Cluster 0 (68.2%)**\n\n"
    " bookings made well in advance: Lead time High (median 90 vs 51 days),Slightly longer stays (mean 3.7 vs 3.2 nights), Price, guests and requests Normal."
)

st.info(
    "**Cluster 1 (31.8%)**\n\n"
    " bookings made shortly before arrival: Lead time Very low (median 7 days),Shorter stays (median 2 nights), Price, guests and requests Normal."
)

# ------------------------------------------------------------------
# 5) Validation - cancellation by cluster
# ------------------------------------------------------------------
st.subheader("Validation - cancellation by cluster")
st.caption(
    "Cancellation was not used to build the clusters. It is shown here "
    "to check whether the clusters behave differently."
)
cancel = show_table("cancellation_rate.csv")
if cancel is not None:
    # Overall rate of the clustered bookings, from the same table.
    clustered_rate = cancel["cancelled"].sum() / cancel["bookings"].sum() * 100
    st.write(
        f"- Cancellation rate of all clustered bookings: **{clustered_rate:.1f}%**\n"
        f"- Cancellation rate of the removed bookings: "
        f"**{metrics['removed_cancel_rate_%']:.1f}%**"
    )
    chart_data = cancel.set_index("cluster")["cancel_rate_%"]
    st.bar_chart(chart_data)

# ------------------------------------------------------------------
# 6) Validation - decision tree
# ------------------------------------------------------------------
st.subheader("Validation - decision tree")
st.caption(
    "A decision tree (max depth 4) was trained to reproduce the GMM clusters "
    "on 70% of the bookings and tested on the other 30%. Each row is the true "
    "cluster, each column is what the tree says, in %."
)
st.write(f"Tree accuracy on held-out bookings: **{metrics['tree_accuracy_%']:.1f}%**")
show_table("tree_per_cluster.csv")
show_image(
    "decision_tree.png",
    "Decision tree that reproduces the GMM clusters (values scaled: 0 = average booking).",
)

# ------------------------------------------------------------------
# 7) Figures - PCA
# ------------------------------------------------------------------
st.subheader("Clusters in 2D and 3D (PCA)")
st.caption(
    "PCA is only used here to draw the clusters, on the three GMM features. "
    "The plots show a fixed sample of 10,000 bookings."
)
c1, c2 = st.columns(2)
with c1:
    show_image("pca2d.png", "GMM - 2D PCA")
with c2:
    show_image("pca3d.png", "GMM - 3D PCA")

# ------------------------------------------------------------------
# 8) Assign a new booking to a cluster (saved model, no retraining)
# ------------------------------------------------------------------
st.divider()
st.subheader("Assign a new booking to a GMM cluster")
st.write(
    "Enter a booking below. The page loads the saved GMM from "
    "`artifacts/clustering/gmm.joblib` and applies the same GMM steps, "
    "with no retraining. A booking with the lowest price, or one the "
    "outlier detector flags, gets no cluster, as in the GMM preprocessing."
)

with st.form("gmm_booking"):
    fa, fb = st.columns(2)
    with fa:
        lead_time = st.number_input("Lead time (days)", min_value=0, max_value=700, value=80, step=1)
        adr = st.number_input("ADR (price per night)", min_value=0.0, max_value=4999.0, value=100.0, step=1.0)
        adults = st.number_input("Adults", min_value=1, max_value=10, value=2, step=1)
        children = st.number_input("Children", min_value=0, max_value=10, value=0, step=1)
    with fb:
        babies = st.number_input("Babies", min_value=0, max_value=8, value=0, step=1)
        weekend_nights = st.number_input("Stays in weekend nights", min_value=0, max_value=14, value=1, step=1)
        week_nights = st.number_input("Stays in week nights", min_value=0, max_value=34, value=2, step=1)
        special_requests = st.number_input("Total of special requests", min_value=0, max_value=5, value=0, step=1)
    submitted = st.form_submit_button("Find my GMM cluster")

if submitted:
    if predict_cluster is None:
        st.error(f"Cannot assign a cluster: the GMM pipeline could not be imported ({IMPORT_ERROR}).")
    elif not MODEL_FILE.exists():
        st.error(
            "Cannot assign a cluster: artifacts/clustering/gmm.joblib does not exist yet. "
            "Run: python src/clustering/clustering_gmm_app_pipeline.py data/H2.csv"
        )
    elif weekend_nights + week_nights == 0:
        st.error("Cannot be clustered: the booking has 0 nights.")
    else:
        bundle = load_model(str(MODEL_FILE))
        booking = make_features(lead_time, adr, adults, children, babies,
                                weekend_nights, week_nights, special_requests)
        result = predict_cluster(bundle, booking)

        if result["cluster"] == -1:
            st.error(f"Cannot be clustered: {result['note']}")
        else:
            st.success(
                f"This booking belongs to **GMM cluster {result['cluster']}** "
                f"({result['confidence'] * 100:.1f}% sure)"
            )
            # Show that cluster's profile and cancellation rate.
            words = read_csv(GMM_DIR, "cluster_profile_words.csv")
            if words is not None:
                st.write("Profile (standardised units):")
                st.dataframe(words[words["cluster"] == result["cluster"]], width="stretch")
            if cancel is not None:
                row = cancel[cancel["cluster"] == result["cluster"]]
                if not row.empty:
                    st.write(
                        f"Cancellation rate in this cluster: "
                        f"**{float(row['cancel_rate_%'].iloc[0]):.1f}%** "
                        f"({int(row['bookings'].iloc[0]):,} bookings in the cluster)"
                    )
