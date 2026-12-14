"""Clustering page - K-Means only.

Source of truth for everything on this page is the teammate-provided
K-Means output in ``outputs/clustering/kmeans/``, produced by
``src/clustering/clustering_kmeans_pipeline.py`` (run on H2.csv).

This page does NOT retrain anything. It reads the saved tables and
figures, and it can assign a new booking to a cluster using the saved
model in ``artifacts/clustering_kmeans.joblib``. That model file is
created by running the v2 pipeline:
``python src/clustering/clustering_kmeans_pipeline.py data/H2.csv``
The v1 pipeline did not save a model; v2 does, and it also provides
the ``predict()`` function used by the form at the bottom of this page.

Other clustering models are still being edited by the teammate, so
only K-Means is shown here. Do not add other models from the old
notebook - those results may be outdated.
"""

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Project root is the parent of pages/, so this file does not depend
# on src/classification (which needs xgboost) or on any other page.
ROOT = Path(__file__).resolve().parents[1]
KMEANS_DIR = ROOT / "outputs" / "clustering" / "kmeans"
MODEL_FILE = ROOT / "artifacts" / "clustering_kmeans.joblib"

# The assign form uses the teammate's v2 predict() function, which
# loads the saved model with no retraining. Guard the import so the
# display sections above still work if that file is missing.
# Doaa approved using the v2 file for this form on 2026-12-11.
try:
    from src.clustering.clustering_kmeans_pipeline import predict as clustering_predict
    _PREDICT_IMPORT_ERROR = None
except Exception as _exc:  # noqa: BLE001 - show the reason on the page
    clustering_predict = None
    _PREDICT_IMPORT_ERROR = str(_exc)

st.title("Clustering")

st.write(
    "This page shows the **K-Means** customer segments from the "
    "teammate-provided results, and it can assign a new booking to "
    "one of those segments. It does not retrain a model."
)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
@st.cache_data
def read_csv(name):
    path = KMEANS_DIR / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def read_json(name):
    path = KMEANS_DIR / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def show_image(name, caption=None):
    path = KMEANS_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: outputs/clustering/kmeans/{name}")


def show_table(title, name, note=None):
    st.subheader(title)
    if note:
        st.caption(note)
    table = read_csv(name)
    if table is None:
        st.warning(f"File not found: outputs/clustering/kmeans/{name}")
        return None
    st.dataframe(table, use_container_width=True)
    return table


# ------------------------------------------------------------------
# 0) The output folder must exist
# ------------------------------------------------------------------
if not KMEANS_DIR.exists():
    st.error(
        "K-Means results not found. Copy the teammate's outputs into:\n\n"
        "`outputs/clustering/kmeans/`\n\n"
        "That folder should contain best_config.json, k_search.csv, "
        "cluster_profile_words.csv, cluster_profile_real_units.csv, "
        "validation_cancellation.csv and the figures."
    )
    st.stop()

config = read_json("best_config.json")
if config is None:
    st.error("File not found: outputs/clustering/kmeans/best_config.json")
    st.stop()

best = config["best"]
K = int(best["k"])
FEATURES = config["features"]

# Number of bookings: count the cluster labels if present, otherwise
# use the validation table total. Both should be 52,814.
labels = read_csv("kmeans_clusters.csv")
n_bookings = int(len(labels)) if labels is not None else None

# ------------------------------------------------------------------
# 1) Chosen model
# ------------------------------------------------------------------
st.subheader("Chosen model")
st.success(
    f"K-Means, **k = {K}**  |  "
    f"{n_bookings:,} bookings" if n_bookings else f"K-Means, **k = {K}**"
)
st.write(
    "- Model: **KMeans** (k-means++, n_init=10, max_iter=500, seeds 0, 1, 2).\n"
    "- The model was chosen by trying k = 2 to 10 and keeping the k with "
    "the best mean rank of silhouette, Davies-Bouldin and "
    "Calinski-Harabasz, with the rule that every cluster must hold at "
    "least 2% of bookings and stability across seeds must be at least 0.90.\n"
    "- Features used to group bookings, only these 5: "
    "**ADR, TotalOfSpecialRequests, LeadTime_log, TotalGuests, TotalNights**. "
    "LeadTime_log is log(1 + LeadTime in days).\n"
    "- No other clustering model is shown here. The teammate is still "
    "editing the other models."
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("k", K)
c2.metric("Silhouette", f"{best['silhouette']:.4f}")
c3.metric("Davies-Bouldin", f"{best['davies_bouldin']:.4f}")
c4.metric("Calinski-Harabasz", f"{best['calinski_harabasz']:.1f}")
c5.metric("Stability (ARI)", f"{best['stability']:.4f}")
c6.metric("Smallest cluster", f"{best['min_share'] * 100:.1f}%")
st.caption(
    "Silhouette: higher is better. Davies-Bouldin: lower is better. "
    "Calinski-Harabasz: higher is better. Stability: how much the "
    "clusters agree across the 3 seeds, 1.0 is perfect agreement."
)

# ------------------------------------------------------------------
# 2) How k was chosen
# ------------------------------------------------------------------
st.subheader("How k was chosen (k = 2 to 10)")
grid = read_csv("k_search.csv")
if grid is not None:
    grid = grid.round(4)
    st.caption(
        "k = 5 is the chosen k. k = 6, 9 and 10 fail the rule: "
        "k = 6 has stability 0.53, and k = 9 and 10 have a smallest "
        "cluster below 2%."
    )
    # Mark the chosen k in the table itself (no DataFrame.style, so
    # the page does not need jinja2).
    grid.insert(0, "chosen", ["<-- chosen" if int(k) == K else "" for k in grid["k"]])
    st.dataframe(grid, use_container_width=True)

    st.subheader("Silhouette by k")
    st.bar_chart(grid.set_index("k")["silhouette"])

show_image("k_search.png", "k-search: silhouette, Davies-Bouldin, "
           "Calinski-Harabasz, smallest cluster share, stability and fit time.")

baseline = read_csv("baseline_vs_tuned.csv")
if baseline is not None:
    st.subheader("Baseline vs tuned")
    st.caption(
        "Defaults vs the tuned k = 5 model. The tuned model has the "
        "best silhouette and Davies-Bouldin, and stability close to 1.0."
    )
    st.dataframe(baseline, use_container_width=True)

# ------------------------------------------------------------------
# Feature-removal experiment (PCA collage)
# ------------------------------------------------------------------
st.subheader("Feature-removal experiment")
st.caption(
    "K-Means was refitted with different features removed, and each run "
    "is drawn in 2D PCA. Each panel title shows which features were "
    "removed and the k found for that run. The panel "
    "'minus_PreviousCancellations: k=5' is the chosen model. "
    "Cluster numbers inside this figure do not match the cluster numbers "
    "in the tables on this page, because each run was fitted separately. "
    "Compare clusters by their size share instead."
)
show_image(
    "feature_removal_pca_collage.png",
    "Feature-removal experiment: K-Means with different features removed, 2D PCA.",
)    

# ------------------------------------------------------------------
# 3) Cluster sizes
# ------------------------------------------------------------------
st.subheader("Cluster sizes")
if labels is not None:
    sizes = (
        labels["cluster"].value_counts().sort_index().rename("bookings").to_frame()
    )
    sizes["share_%"] = (sizes["bookings"] / len(labels) * 100).round(1)
    sizes.index.name = "cluster"
    st.dataframe(sizes, use_container_width=True)
    st.bar_chart(sizes["bookings"])
else:
    st.warning("File not found: outputs/clustering/kmeans/kmeans_clusters.csv")

# ------------------------------------------------------------------
# 4) Cluster profiles
# ------------------------------------------------------------------
st.subheader("What each cluster looks like - in words")
st.caption(
    "Values are standardised (z-scores): 0 is the average booking, "
    "+1 is one standard deviation above average, -1 is one below. "
    "Very high is +1 or more, High is +0.3 or more, Low is -0.3 or less, "
    "Very low is -1 or less, otherwise Normal. These are NOT raw counts."
)
show_table(
    "Profile (standardised units)",
    "cluster_profile_words.csv",
    "size_% is the share of all bookings in that cluster.",
)

st.subheader("What each cluster looks like - in real numbers")
st.caption(
    "Mean and median per cluster. LeadTime_days is the lead time in "
    "days, converted back from LeadTime_log."
)
real_path = KMEANS_DIR / "cluster_profile_real_units.csv"
if real_path.exists():
    real = pd.read_csv(real_path, header=[0, 1], index_col=0)
    real.columns = [f"{a} ({b})" for a, b in real.columns]
    real.index.name = "cluster"
    st.dataframe(real, use_container_width=True)
else:
    st.warning(
        "File not found: outputs/clustering/kmeans/cluster_profile_real_units.csv"
    )

# Plain-language summary, from the real-numbers table above.
st.info(
    "**In plain words:**\n\n"
    "- **Cluster 0 (44.7%)** - the biggest group: ADR about 99, "
    "2 guests, 3 nights, booked about 105 days ahead.\n"
    "- **Cluster 1 (21.9%)** - last-minute: ADR about 99, "
    "1.5 guests, 1.9 nights, booked only about 6 days ahead.\n"
    "- **Cluster 2 (12.7%)** - expensive, bigger groups: ADR about 175, "
    "3.2 guests, 3 nights.\n"
    "- **Cluster 3 (13.7%)** - many special requests: ADR about 118, "
    "2.2 guests, 3.2 nights, 2.2 special requests on average.\n"
    "- **Cluster 4 (6.9%)** - long stays: ADR about 106, "
    "2 guests, 8 nights, booked about 106 days ahead."
)

# ------------------------------------------------------------------
# 5) Validation - cancellation by cluster
# ------------------------------------------------------------------
st.subheader("Validation - cancellation by cluster")
cancel = show_table(
    "Cancellation rate",
    "validation_cancellation.csv",
    "Cancellation was not used to build the clusters. It is shown here "
    "to check whether the clusters behave differently.",
)
if cancel is not None and "cancel_rate_%" in cancel.columns:
    chart_data = cancel[cancel["cluster"] != "ALL bookings"].copy()
    chart_data = chart_data.set_index("cluster")["cancel_rate_%"]
    st.bar_chart(chart_data)

# ------------------------------------------------------------------
# 6) Validation - decision tree that reproduces the clusters
# ------------------------------------------------------------------
st.subheader("Validation - decision tree")
st.caption(
    "A decision tree (max depth 4) was trained to reproduce the K-Means "
    "labels. Each row is the true cluster, each column is what the tree "
    "says, in %. The diagonal is the share the tree gets right. "
    "Overall tree accuracy when the pipeline was run: 92.6%."
)
show_table(
    "Tree vs K-Means, % by true cluster",
    "validation_tree_per_cluster.csv",
)
show_image(
    "decision_tree.png",
    "Decision tree that reproduces the K-Means clusters "
    "(values scaled: 0 = average booking).",
)

# ------------------------------------------------------------------
# 7) Figures - PCA
# ------------------------------------------------------------------
st.subheader("Clusters in 2D and 3D (PCA)")
st.caption(
    "PCA is only used here to draw the clusters. It is not part of the "
    "K-Means model. The plots show a fixed sample of 10,000 bookings."
)
c1, c2 = st.columns(2)
with c1:
    show_image("pca2d.png", "K-Means, k = 5 - 2D PCA")
with c2:
    show_image("pca3d.png", "K-Means, k = 5 - 3D PCA")

html_path = KMEANS_DIR / "pca3d_interactive.html"
if html_path.exists():
    st.subheader("Interactive 3D PCA - drag to rotate")
    with open(html_path, encoding="utf-8") as f:
        components.html(f.read(), height=750, scrolling=True)
else:
    st.warning(
        "File not found: outputs/clustering/kmeans/pca3d_interactive.html"
    )

# ------------------------------------------------------------------
# 8) Assign a new booking to a cluster (saved model, no retraining)
# ------------------------------------------------------------------
st.divider()
st.subheader("Assign a new booking to a cluster")
st.write(
    "Enter a booking below. The page loads the saved K-Means model "
    "from `artifacts/clustering_kmeans.joblib` and uses the teammate's "
    "`predict()` function, with no retraining. It only needs the same "
    "8 raw values the pipeline uses to build the 5 features: ADR, "
    "TotalOfSpecialRequests, LeadTime, Adults, Children, Babies, "
    "weekend nights and week nights."
)
st.caption(
    "TotalGuests = Adults + Children + Babies. "
    "TotalNights = weekend nights + week nights. "
    "LeadTime_log = log(1 + LeadTime in days)."
)

CLUSTER_DESCRIPTIONS = {
    0: "The biggest group: ADR about 99, 2 guests, 3 nights, booked about 105 days ahead. Cancellation 35.8%.",
    1: "Last-minute: ADR about 99, 1.5 guests, 1.9 nights, booked only about 6 days ahead. Cancellation 14.4%, the lowest.",
    2: "Expensive, bigger groups: ADR about 175, 3.2 guests, 3 nights. Cancellation 40.6%.",
    3: "Many special requests: ADR about 118, 2.2 guests, 3.2 nights, 2.2 special requests on average. Cancellation 20.6%.",
    4: "Long stays: ADR about 106, 2 guests, 8 nights, booked about 106 days ahead. Cancellation 43.3%, the highest.",
}

if clustering_predict is None:
    st.warning(
        "Assign form is not available: could not import the teammate's "
        f"predict() function from src/clustering/clustering_kmeans_pipeline.py. "
        f"Error: {_PREDICT_IMPORT_ERROR}"
    )
elif not MODEL_FILE.exists():
    st.warning(
        "Saved model not found: artifacts/clustering_kmeans.joblib. "
        "Run the v2 pipeline first, from the repo root:\n\n"
        "python src/clustering/clustering_kmeans_pipeline.py data/H2.csv\n\n"
        "That creates the model file. The tables and figures above still work without it."
    )

with st.form("assign_booking"):
    fa, fb = st.columns(2)
    with fa:
        lead_time = st.number_input("Lead time (days)", min_value=0, max_value=700, value=80, step=1)
        adr = st.number_input("ADR (price per night)", min_value=0.0, max_value=4999.0, value=100.0, step=1.0)
        adults = st.number_input("Adults", min_value=0, max_value=10, value=2, step=1)
        children = st.number_input("Children", min_value=0, max_value=10, value=0, step=1)
    with fb:
        babies = st.number_input("Babies", min_value=0, max_value=8, value=0, step=1)
        weekend_nights = st.number_input("Stays in weekend nights", min_value=0, max_value=14, value=1, step=1)
        week_nights = st.number_input("Stays in week nights", min_value=0, max_value=34, value=2, step=1)
        special_requests = st.number_input("Total of special requests", min_value=0, max_value=5, value=0, step=1)
    submitted = st.form_submit_button("Find my cluster")

if submitted:
    if clustering_predict is None:
        st.error("Cannot assign a cluster: the predict() function could not be imported.")
    elif not MODEL_FILE.exists():
        st.error(
            "Cannot assign a cluster: artifacts/clustering_kmeans.joblib does not exist yet. "
            "Run: python src/clustering/clustering_kmeans_pipeline.py data/H2.csv"
        )
    else:
        booking = pd.DataFrame([{
            "LeadTime": int(lead_time),
            "Adults": int(adults),
            "Children": int(children),
            "Babies": int(babies),
            "StaysInWeekendNights": int(weekend_nights),
            "StaysInWeekNights": int(week_nights),
            "ADR": float(adr),
            "TotalOfSpecialRequests": int(special_requests),
        }])
        try:
            result = clustering_predict(booking)
            assigned = int(result["cluster"].iloc[0])
            note = str(result["note"].iloc[0])
        except FileNotFoundError:
            st.error(
                "Cannot assign a cluster: artifacts/clustering_kmeans.joblib does not exist yet. "
                "Run: python src/clustering/clustering_kmeans_pipeline.py data/H2.csv"
            )
            assigned = None
            note = ""
        except Exception as exc:  # noqa: BLE001 - show the reason on the page
            st.error(f"Could not assign a cluster: {exc}")
            assigned = None
            note = ""

        if assigned is not None:
            total_guests = int(adults) + int(children) + int(babies)
            total_nights = int(weekend_nights) + int(week_nights)
            st.write(
                f"Total guests: **{total_guests}**  |  "
                f"Total nights: **{total_nights}**  |  "
                f"LeadTime_log: **{math.log1p(int(lead_time)):.2f}**"
            )
            if assigned == -1:
                st.error(f"Cannot be clustered: {note}")
            else:
                st.success(f"This booking belongs to **Cluster {assigned}**")
                st.write(CLUSTER_DESCRIPTIONS.get(assigned, ""))
                # Show that cluster's profile and cancellation, if the tables loaded.
                #After predict() returns the cluster, I show the calculated guests, nights and log, then the success message and description, then I filter the profile table to that one cluster, and I look up its cancellation rate in the validation table."
                words = read_csv("cluster_profile_words.csv")
                if words is not None and assigned in words["cluster"].tolist():
                    st.write("Profile (standardised units):")
                    st.dataframe(
                        words[words["cluster"] == assigned], use_container_width=True
                    )
                cancel_table = read_csv("validation_cancellation.csv")
                if cancel_table is not None:
                    row = cancel_table[cancel_table["cluster"].astype(str) == str(assigned)]
                    if not row.empty:
                        st.write(
                            f"Cancellation rate in this cluster: "
                            f"**{float(row['cancel_rate_%'].iloc[0]):.1f}%** "
                            f"({int(row['bookings'].iloc[0]):,} bookings in the cluster)"
                        )

st.caption(
    "Source: outputs/clustering/kmeans/, produced by "
    "src/clustering/clustering_kmeans_pipeline.py on H2.csv. "
    "Saved model: artifacts/clustering_kmeans.joblib, created by running "
    "the v2 pipeline. K-Means only - other clustering models are still being edited."
)
