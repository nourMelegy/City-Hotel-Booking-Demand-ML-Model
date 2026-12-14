from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

DATA_PATH = "pfinal2.csv"
VAL_PATH = "pfinal2validation.csv"
MODEL_OUT = Path("outputs/clusteringfinal/kmeans_final4")
OUT = Path("outputs/clusteringfinal/validationfinal")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
FEATURES = list(df.columns)
labels = pd.read_csv(MODEL_OUT / "kmeans_clusters.csv")["cluster"].to_numpy()
every_k = pd.read_csv(MODEL_OUT / "kmeans_labels_every_k.csv")
LABELS = {int(c[1:]): every_k[c].to_numpy() for c in every_k.columns if c != "row_index"}
K = len(np.unique(labels))

val = pd.read_csv(VAL_PATH, usecols=["IsCanceled", "ReservationStatus"])
assert len(labels) == len(df) == len(val), "files do not have the same rows"
val["cluster"] = labels
print("bookings:", len(df), "| k =", K)
display(val.head())

cancel = val.groupby("cluster")["IsCanceled"].agg(bookings="count", cancelled="sum")

cancel["cancel_rate_%"] = (cancel["cancelled"] / cancel["bookings"] * 100).round(1)
display(cancel)

print("overall cancellation rate:", round(val["IsCanceled"].mean() * 100, 1), "%")

print("cancelled bookings add up:", cancel["cancelled"].sum() == val["IsCanceled"].sum())

status = pd.crosstab(val["cluster"], val["ReservationStatus"], normalize="index") * 100

status.loc["ALL bookings"] = val["ReservationStatus"].value_counts(normalize=True) * 100

display(status.round(1))

not_arrived = val["ReservationStatus"] != "Check-Out"
print("Canceled + No-Show = IsCanceled:", (not_arrived == (val["IsCanceled"] == 1)).all())

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], labels, test_size=0.3, random_state=0)

tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)

pred = tree.predict(X_te)
print("tree accuracy on held-out bookings:", round((pred == y_te).mean() * 100, 1), "%")

display((pd.crosstab(y_te, pred, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100).round(1))

plt.figure(figsize=(34, 12))
plot_tree(tree,
          feature_names=FEATURES,
          class_names=[f"cluster {c}" for c in tree.classes_],
          filled=True, rounded=True,
          impurity=False,
          proportion=True,
          fontsize=9)
plt.title("Decision tree that reproduces the K-Means clusters (values scaled: 0 = average booking)")
plt.savefig(OUT / "surrogate_tree.png", dpi=150, bbox_inches="tight")
plt.show()

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

X = df[FEATURES].to_numpy()
rng = np.random.default_rng(0)
aris = []
aris_out = []
profiles = []

for run in range(20):
    sample = rng.choice(len(X), int(0.8 * len(X)), replace=False)
    left_out = np.setdiff1d(np.arange(len(X)), sample)
    km = KMeans(K, init="k-means++", n_init=10, max_iter=500, random_state=run).fit(X[sample])
    new_labels = km.predict(X)
    aris.append(adjusted_rand_score(labels, new_labels))
    aris_out.append(adjusted_rand_score(labels[left_out], new_labels[left_out]))

    rename = pd.crosstab(new_labels, labels).idxmax(axis=1)
    matched = rename[new_labels].to_numpy()
    profiles.append(df.groupby(matched).mean())

print(f"ARI over 20 refits (all bookings):     mean {np.mean(aris):.3f}, min {np.min(aris):.3f}")
print(f"ARI over 20 refits (left-out 20% only): mean {np.mean(aris_out):.3f}, min {np.min(aris_out):.3f}")

all_profiles = pd.concat(profiles)
spread = (all_profiles.groupby(level=0).max() - all_profiles.groupby(level=0).min()).round(3)
spread.index = [f"cluster {c}" for c in range(K)]
display(spread)

HIER_OUT = Path(".")
hier_knc = pd.read_csv(HIER_OUT / "hierarchical_clusters.csv")["cluster"].to_numpy()
assert len(hier_knc) == len(df) == len(val), "the hierarchical clusters file does not match pfinal2"
val["cluster_knc"] = hier_knc
K_H = len(np.unique(hier_knc))
print("bookings:", len(hier_knc), "| k =", K_H)

cancel_h = val.groupby("cluster_knc")["IsCanceled"].agg(bookings="count", cancelled="sum")

cancel_h["cancel_rate_%"] = (cancel_h["cancelled"] / cancel_h["bookings"] * 100).round(1)
display(cancel_h)

print("overall cancellation rate:", round(val["IsCanceled"].mean() * 100, 1), "%")
print("cancelled bookings add up:", cancel_h["cancelled"].sum() == val["IsCanceled"].sum())

X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], hier_knc, test_size=0.3, random_state=0)

tree_h = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)

pred_h = tree_h.predict(X_te)
print("tree accuracy on held-out bookings:", round((pred_h == y_te).mean() * 100, 1), "%")

display((pd.crosstab(y_te, pred_h, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100).round(1))

plt.figure(figsize=(34, 12))
plot_tree(tree_h,
          feature_names=FEATURES,
          class_names=[f"cluster {c}" for c in tree_h.classes_],
          filled=True, rounded=True,
          impurity=False,
          proportion=True,
          fontsize=9)
plt.title("Decision tree that reproduces the hierarchical (KNC + sample) clusters (values scaled: 0 = average booking)")
plt.savefig(OUT / "surrogate_tree_knc.png", dpi=150, bbox_inches="tight")
plt.show()

from sklearn.metrics import adjusted_rand_score
print("ARI with K-Means (KNC + sample):", round(adjusted_rand_score(labels, hier_knc), 3))

hier_knn = pd.read_csv(HIER_OUT / "hierarchical_clusters2.csv")["cluster"].to_numpy()
assert len(hier_knn) == len(df) == len(val), "the hierarchical clusters 2 file does not match pfinal2"
val["cluster_knn"] = hier_knn
K_H2 = len(np.unique(hier_knn))
print("bookings:", len(hier_knn), "| k =", K_H2)

cancel_h2 = val.groupby("cluster_knn")["IsCanceled"].agg(bookings="count", cancelled="sum")

cancel_h2["cancel_rate_%"] = (cancel_h2["cancelled"] / cancel_h2["bookings"] * 100).round(1)
display(cancel_h2)

print("overall cancellation rate:", round(val["IsCanceled"].mean() * 100, 1), "%")
print("cancelled bookings add up:", cancel_h2["cancelled"].sum() == val["IsCanceled"].sum())

X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], hier_knn, test_size=0.3, random_state=0)

tree_h2 = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)

pred_h2 = tree_h2.predict(X_te)
print("tree accuracy on held-out bookings:", round((pred_h2 == y_te).mean() * 100, 1), "%")

display((pd.crosstab(y_te, pred_h2, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100).round(1))

plt.figure(figsize=(34, 12))
plot_tree(tree_h2,
          feature_names=FEATURES,
          class_names=[f"cluster {c}" for c in tree_h2.classes_],
          filled=True, rounded=True,
          impurity=False,
          proportion=True,
          fontsize=9)
plt.title("Decision tree that reproduces the hierarchical (KNN + no sample) clusters (values scaled: 0 = average booking)")
plt.savefig(OUT / "surrogate_tree_knn.png", dpi=150, bbox_inches="tight")
plt.show()

print("ARI with K-Means (KNN + no sample):", round(adjusted_rand_score(labels, hier_knn), 3))

GMM_OUT = Path(".")
gmm = pd.read_csv(GMM_OUT / "gmm_clusters.csv")["cluster"].to_numpy()
assert len(gmm) == len(df) == len(val), "the GMM clusters file does not match pfinal2"
val["cluster_gmm"] = gmm
keep = gmm != -1
K_G = len(np.unique(gmm[keep]))
print("bookings:", len(gmm), "| clustered:", keep.sum(), "| removed:", (~keep).sum(), "| k =", K_G)

cancel_g = val[keep].groupby("cluster_gmm")["IsCanceled"].agg(bookings="count", cancelled="sum")

cancel_g["cancel_rate_%"] = (cancel_g["cancelled"] / cancel_g["bookings"] * 100).round(1)
display(cancel_g)

print("cancellation rate of all clustered bookings:", round(val.loc[keep, "IsCanceled"].mean() * 100, 1), "%")
print("cancellation rate of the removed bookings:", round(val.loc[~keep, "IsCanceled"].mean() * 100, 1), "%")
print("cancelled bookings add up:", cancel_g["cancelled"].sum() == val.loc[keep, "IsCanceled"].sum())

X_tr, X_te, y_tr, y_te = train_test_split(df[keep][FEATURES], gmm[keep], test_size=0.3, random_state=0)

tree_g = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)

pred_g = tree_g.predict(X_te)
print("tree accuracy on held-out bookings:", round((pred_g == y_te).mean() * 100, 1), "%")

display((pd.crosstab(y_te, pred_g, rownames=["cluster"], colnames=["tree says"], normalize="index") * 100).round(1))

plt.figure(figsize=(34, 12))
plot_tree(tree_g,
          feature_names=FEATURES,
          class_names=[f"cluster {c}" for c in tree_g.classes_],
          filled=True, rounded=True,
          impurity=False,
          proportion=True,
          fontsize=9)
plt.title("Decision tree that reproduces the GMM clusters (values scaled: 0 = average booking)")
plt.savefig(OUT / "surrogate_tree_gmm.png", dpi=150, bbox_inches="tight")
plt.show()

print("ARI with K-Means (GMM):", round(adjusted_rand_score(labels[keep], gmm[keep]), 3))
