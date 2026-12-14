import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

DATA_PATH = "pfinal1.csv"
OUT = Path("outputs/feature_removal"); OUT.mkdir(parents=True, exist_ok=True)

k_values  = list(range(2, 14))
MIN_SHARE = 0.02
STAB_MIN  = 0.90
K_MIN     = 3

data = pd.read_csv(DATA_PATH)
FEATURES = list(data.columns)
print("Rows:", len(data), "| features:", FEATURES)
assert len(FEATURES) == 6 and "IsCanceled" not in FEATURES

def friend_sweep(df, show_plot=True):

    sample_idx = np.random.RandomState(42).choice(len(df), 10000, replace=False)
    X_s = df.iloc[sample_idx]

    rows = []
    all_labels = {}
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, max_iter=1000, random_state=42).fit(df)
        lab = km.labels_
        all_labels[k] = lab

        others = [KMeans(k, n_init=5, random_state=s).fit_predict(df) for s in (1, 2)]
        stab = np.mean([adjusted_rand_score(lab, o) for o in others])

        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X_s, lab[sample_idx]),
            "davies_bouldin": davies_bouldin_score(df, lab),
            "calinski_harabasz": calinski_harabasz_score(df, lab),
            "smallest_cluster_%": np.bincount(lab).min() / len(lab) * 100,
            "stability_ARI": stab,
        })

    sweep = pd.DataFrame(rows).set_index("k")

    if show_plot:
        panels = [("inertia", "Inertia (look for the elbow)", "tab:blue"),
                  ("silhouette", "Silhouette (higher is better)", "tab:orange"),
                  ("davies_bouldin", "Davies-Bouldin (lower is better)", "tab:green"),
                  ("calinski_harabasz", "Calinski-Harabasz (higher is better)", "tab:purple"),
                  ("smallest_cluster_%", "Smallest cluster (% of bookings)", "tab:red"),
                  ("stability_ARI", "Stability: ARI across seeds (near 1 is good)", "tab:brown")]
        fig, axes = plt.subplots(2, 3, figsize=(18, 9))
        for ax, (col, title, color) in zip(axes.ravel(), panels):
            ax.plot(sweep.index, sweep[col], marker="o", color=color)
            ax.set_title(title); ax.set_xlabel("k"); ax.set_xticks(k_values); ax.grid(True)
        plt.tight_layout(); plt.show()

    return sweep, all_labels

def mean_rank(d):
    return pd.concat([d.silhouette.rank(ascending=False),
                      d.davies_bouldin.rank(ascending=True),
                      d.calinski_harabasz.rank(ascending=False)], axis=1).mean(axis=1)

def friend_rule(sweep):

    s = sweep.reset_index()
    valid = s[(s["smallest_cluster_%"] >= MIN_SHARE * 100) &
              (s["stability_ARI"] >= STAB_MIN) & (s["k"] >= K_MIN)].copy()
    if valid.empty:
        return None
    valid["mean_rank"] = mean_rank(valid)
    return valid.sort_values(["mean_rank", "silhouette"], ascending=[True, False]).iloc[0]

def cluster_summary(X, labels):
    t = X.groupby(labels).mean().round(2)
    t.insert(0, "size_%", (pd.Series(labels).value_counts(normalize=True).sort_index() * 100).round(1).values)
    t.index.name = "cluster"
    return t

def pca_plot(X, labels, title, filename):
    midx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)
    pca = PCA(2, random_state=0); xy = pca.fit_transform(X.values)
    pc1, pc2 = pca.explained_variance_ratio_ * 100
    share = np.bincount(labels) / len(labels) * 100
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(labels.max() + 1):
        m = midx[labels[midx] == c]
        ax.scatter(xy[m, 0], xy[m, 1], s=8, alpha=.5, label=f"cluster {c} ({share[c]:.1f}%)")
    ax.set(xlabel=f"PC1 ({pc1:.1f}%)", ylabel=f"PC2 ({pc2:.1f}%)", title=title)
    ax.legend(markerscale=2, fontsize=8)
    fig.savefig(OUT / filename, dpi=150, bbox_inches="tight"); plt.show()

results = []

def run_trial(stage, removed):
    cols = [f for f in FEATURES if f not in removed]
    name = "baseline" if not removed else "minus_" + "_".join(removed)
    print(f"\n===== Stage {stage}: {name}  ({len(cols)} features) =====")
    t0 = time.time()

    X = data[cols]
    sweep, all_labels = friend_sweep(X, show_plot=(stage == 0))
    if stage == 0:
        global BASE_LABELS
        BASE_LABELS = all_labels
    best = friend_rule(sweep)
    if best is None:
        print("No k passes the rule for this trial. Sweep table:")
        display(sweep.round(3))
        results.append(dict(stage=stage, trial=name, removed=", ".join(removed) or "(none)",
                            n_features=len(cols), chosen_k=None))
        return

    k = int(best["k"])
    lab = all_labels[k]

    ari_vs_base = adjusted_rand_score(BASE_LABELS[k], lab) if stage > 0 else 1.0

    display(sweep.round(3))
    print(f"Chosen k = {k} | ARI vs baseline (same k) = {ari_vs_base:.3f} | time {time.time()-t0:.0f}s")
    display(cluster_summary(X, lab))
    pca_plot(X, lab, f"{name}: k={k}", f"pca_{name}.png")

    results.append(dict(stage=stage, trial=name, removed=", ".join(removed) or "(none)",
                        n_features=len(cols), chosen_k=k,
                        silhouette=best["silhouette"], davies_bouldin=best["davies_bouldin"],
                        calinski_harabasz=best["calinski_harabasz"],
                        smallest_cluster_pct=best["smallest_cluster_%"],
                        stability_ARI=best["stability_ARI"], ARI_vs_baseline=ari_vs_base))

run_trial(0, ())

lab5 = BASE_LABELS[5]
small = np.argmin(np.bincount(lab5))
print("micro-cluster size:", (lab5 == small).sum( ))
display(data[FEATURES][lab5 == small].describe().round(2))

for removed in combinations(FEATURES, 1):
    run_trial(1, removed)

def show_stage(stage):
    t = pd.DataFrame(results)
    t = t[t.stage.isin([0, stage])].round(3)
    display(t.drop(columns=["stage"]).set_index("trial"))

    s = t[t.stage == stage].set_index("removed")
    base = t[t.stage == 0].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4 + 0.25 * len(s)))
    for ax, col, title in [(axes[0], "silhouette", "Silhouette (higher is better)"),
                           (axes[1], "davies_bouldin", "Davies-Bouldin (lower is better)"),
                           (axes[2], "ARI_vs_baseline", "ARI vs baseline (1 = same clusters)")]:
        s[col].plot(kind="barh", ax=ax, color="tab:blue")
        ax.axvline(base[col], color="red", ls="--", label="baseline")
        ax.set_title(title); ax.set_ylabel("removed"); ax.legend()
    plt.tight_layout(); fig.savefig(OUT / f"stage{stage}_summary.png", dpi=150, bbox_inches="tight"); plt.show()

show_stage(1)
pd.DataFrame(results).to_csv(OUT / "feature_removal_results.csv", index=False)

for removed in combinations(FEATURES, 2):
    run_trial(2, removed)

show_stage(2)
pd.DataFrame(results).to_csv(OUT / "feature_removal_results.csv", index=False)

for removed in combinations(FEATURES, 3):
    run_trial(3, removed)

show_stage(3)
pd.DataFrame(results).to_csv(OUT / "feature_removal_results.csv", index=False)

display(pd.DataFrame(results).round(3).set_index("trial"))

sweep, all_labels = friend_sweep(X)
best = friend_rule(sweep)

def cluster_summary(X, labels):
    t = X.groupby(labels).mean().round(2)
    t.insert(0, "size_%", (pd.Series(labels).value_counts(normalize=True).sort_index() * 100).round(1).values)
    return t
