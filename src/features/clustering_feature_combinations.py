import time, json, pickle
from pathlib import Path
from itertools import product, combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score

DATA_PATH = "H2.csv"
OUT = Path("outputs/clustering/combinations_final3"); OUT.mkdir(parents=True, exist_ok=True)
RERUN = False

SEEDS = [0, 1, 2]
K_RANGE = range(2, 11)
K_MIN, MIN_SHARE, STAB_MIN = 2, 0.02, 0.90

MANDATORY = ["TotalGuests", "TotalOfSpecialRequests"]
SLOTS = {"lead":   [["LeadTime_log"], ["LeadTime"]],
         "nights": [["TotalNights"], ["StaysInWeekendNights", "StaysInWeekNights"]]}
OPTIONAL = ["IsRepeatedGuest", "PreviousCancellations", "ADR", "ArrivalDateYear"]
LEAKAGE = ["BookingChanges", "IsCanceled"]
FINAL = ["ADR", "TotalOfSpecialRequests", "LeadTime_log", "TotalGuests", "TotalNights"]
VALIDATION = ["IsCanceled", "ReservationStatus", "MarketSegment", "CustomerType", "DepositType", "ArrivalDateMonth"]

def build_features(path):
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
    cand = MANDATORY + [c for v in SLOTS.values() for opt in v for c in opt] + OPTIONAL + LEAKAGE
    return df[cand].astype(float), df[VALIDATION]

feat, val = build_features(DATA_PATH)
Z = pd.DataFrame(StandardScaler().fit_transform(feat), columns=feat.columns)
y = val["IsCanceled"].astype(int).to_numpy()
print("rows:", len(feat), "(should be 52,814)")

if Path("pfinal2.csv").exists():
    p2 = pd.read_csv("pfinal2.csv")
    print("final features identical to pfinal2.csv:", np.allclose(Z[list(p2.columns)].values, p2.values))

midx = np.random.default_rng(0).choice(len(Z), 10000, replace=False)

def sweep(cols):
    X = Z[cols].to_numpy()
    rows, labels0 = [], {}
    for k in K_RANGE:
        labs, times = [], []
        for s in SEEDS:
            t0 = time.time()
            labs.append(KMeans(k, init="k-means++", n_init=10, max_iter=500, random_state=s).fit_predict(X))
            times.append(time.time() - t0)
        sc = pd.DataFrame([{"silhouette": silhouette_score(X[midx], l[midx]),
                            "davies_bouldin": davies_bouldin_score(X, l),
                            "calinski_harabasz": calinski_harabasz_score(X, l),
                            "min_share": np.bincount(l).min() / len(l)} for l in labs])
        rows.append({"k": k, **sc.mean().drop("min_share"), "min_share": sc["min_share"].min(),
                     "stability": np.mean([adjusted_rand_score(labs[0], l) for l in labs[1:]]),
                     "fit_s": np.mean(times)})
        labels0[k] = labs[0].astype(np.int8)
    return pd.DataFrame(rows), labels0

def pick_rule(sw):
    v = sw[(sw.min_share >= MIN_SHARE) & (sw.stability >= STAB_MIN) & (sw.k >= K_MIN)].copy()
    if v.empty:
        return None
    v["mean_rank"] = pd.concat([v.silhouette.rank(ascending=False), v.davies_bouldin.rank(),
                                v.calinski_harabasz.rank(ascending=False)], axis=1).mean(axis=1)
    return int(v.sort_values(["mean_rank", "silhouette"], ascending=[True, False]).iloc[0].k)

def cramers_v(labels):
    t = pd.crosstab(labels, y)
    return np.sqrt(chi2_contingency(t)[0] / (t.values.sum() * (min(t.shape) - 1)))

combos = []
for lead, nights in product(*SLOTS.values()):
    for r in range(len(OPTIONAL) + 1):
        for extra in combinations(OPTIONAL, r):
            combos.append({"lead": lead[0], "nights": " + ".join(nights), "included": " + ".join(extra) or "(none)",
                           "cols": MANDATORY + lead + nights + list(extra)})
print("combinations:", len(combos))

res_file, lab_file, sw_file = OUT / "results.csv", OUT / "labels.pkl", OUT / "sweeps.pkl"

if res_file.exists() and not RERUN:
    res = pd.read_csv(res_file); LABELS = pickle.load(open(lab_file, "rb")); SWEEPS = pickle.load(open(sw_file, "rb"))
    print("loaded saved results:", len(res), "combinations")
else:
    rows, LABELS, SWEEPS = [], {}, {}
    t_all = time.time()
    for i, c in enumerate(combos):
        sw, labs = sweep(c["cols"])
        SWEEPS[i], LABELS[i] = sw, labs
        k_rule, k_sil = pick_rule(sw), int(sw.loc[sw.silhouette.idxmax(), "k"])
        row = {"experiment": i, "lead": c["lead"], "nights": c["nights"], "included": c["included"],
               "n_features": len(c["cols"]), "cols": "|".join(c["cols"]),
               "sil_k": k_sil, "sil_silhouette": sw.set_index("k").silhouette[k_sil],
               "sil_cramers_v": cramers_v(labs[k_sil]), "rule_k": k_rule}
        if k_rule is not None:
            r = sw.set_index("k").loc[k_rule]
            cr = pd.Series(y).groupby(labs[k_rule]).mean() * 100
            row.update(rule_silhouette=r.silhouette, rule_davies_bouldin=r.davies_bouldin,
                       rule_calinski_harabasz=r.calinski_harabasz, rule_min_share=r.min_share,
                       rule_stability=r.stability, rule_fit_s=r.fit_s,
                       rule_cramers_v=cramers_v(labs[k_rule]), rule_cancel_min=cr.min(), rule_cancel_max=cr.max())
        rows.append(row)
        if (i + 1) % 8 == 0:
            print(f"  {i + 1}/{len(combos)} done ({time.time() - t_all:.0f}s)")
    res = pd.DataFrame(rows)
    res.to_csv(res_file, index=False); pickle.dump(LABELS, open(lab_file, "wb")); pickle.dump(SWEEPS, open(sw_file, "wb"))
    print(f"finished in {time.time() - t_all:.0f}s")

passed = res.dropna(subset=["rule_k"])
print(f"{len(passed)} of {len(res)} combinations have at least one k that passes the rule")

cols_show = ["experiment", "lead", "nights", "included", "rule_k", "rule_silhouette", "rule_davies_bouldin",
             "rule_min_share", "rule_stability", "rule_cramers_v"]
print("Top 10 by the rule (sorted by silhouette at the chosen k):")
display(passed.sort_values("rule_silhouette", ascending=False)[cols_show].head(10).round(3))
print("Top 10 by silhouette alone:")
display(res.sort_values("sil_silhouette", ascending=False)[["experiment", "lead", "nights", "included", "sil_k",
                                                            "sil_silhouette", "sil_cramers_v"]].head(10).round(3))

def effect(mask_with, name):
    out = {}
    for label, m in [("with", mask_with), ("without", ~mask_with)]:
        d, p = res[m], res[m].dropna(subset=["rule_k"])
        if len(d) == 0:
            continue
        out[label] = {"sets": len(d), "pass rate %": round(len(p) / len(d) * 100, 1),
                      "mean k": round(p.rule_k.mean(), 2), "mean silhouette": round(p.rule_silhouette.mean(), 3),
                      "mean Cramer's V": round(p.rule_cramers_v.mean(), 3)}
    return pd.DataFrame(out).T.assign(choice=name).set_index("choice", append=True)

has = lambda f: res["cols"].str.split("|").apply(lambda c: f in c)
effects = pd.concat([effect(has(f), f) for f in OPTIONAL] +
                    [effect(res["lead"] == "LeadTime_log", "LeadTime_log (vs LeadTime)"),
                     effect(res["nights"] == "TotalNights", "TotalNights (vs weekend + week)")])
display(effects)
effects.to_csv(OUT / "feature_effects.csv")

fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(passed.rule_silhouette, passed.rule_cramers_v, c=passed.n_features, cmap="viridis", s=40)
ax.set(xlabel="Silhouette at the chosen k (chosen without IsCanceled)", ylabel="Cramér's V with IsCanceled (check only)",
       title="Cluster quality vs link with cancellation (one dot per combination)")
plt.colorbar(sc, label="number of features"); ax.grid(alpha=.3)
fig.savefig(OUT / "silhouette_vs_cramers_v.png", dpi=150, bbox_inches="tight"); plt.show()
print("correlation silhouette vs Cramér's V:", round(passed.rule_silhouette.corr(passed.rule_cramers_v), 3))

def find(cols):
    key = sorted(cols)
    hit = res[res["cols"].str.split("|").apply(sorted).apply(lambda c: c == key)]
    assert len(hit), "this feature set is not one of the 64 combinations"
    return int(hit.experiment.iloc[0])

def show(exp, k=None):
    exp = find(exp) if isinstance(exp, (list, tuple)) else exp
    row = res.set_index("experiment").loc[exp]
    cols = row["cols"].split("|")
    k = k or (int(row.rule_k) if pd.notna(row.rule_k) else int(row.sil_k))
    lab = LABELS[exp][k]
    print(f"experiment {exp} | features: {cols}")
    print(f"k chosen by the rule: {row.rule_k} | by silhouette: {row.sil_k} | showing k = {k}")
    display(SWEEPS[exp].round(3))

    prof = Z[cols].groupby(lab).mean().round(2)
    prof.insert(0, "size_%", (np.bincount(lab) / len(lab) * 100).round(1))
    real = feat[cols].groupby(lab).mean().round(1)
    if "LeadTime_log" in cols:
        real["LeadTime_days"] = np.expm1(feat["LeadTime_log"]).groupby(lab).mean().round(1)
    cancel = (pd.Series(y).groupby(lab).mean() * 100).round(1).rename("cancel_%")
    print("profile (scaled: 0 = average booking):"); display(prof)
    print("profile (real units) + cancellation rate (check only):"); display(real.join(cancel))
    print(f"Cramér's V with IsCanceled: {cramers_v(lab):.3f} | overall cancel rate {y.mean() * 100:.1f}%")

    X = Z[cols].to_numpy(); xy = PCA(2, random_state=0).fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(k):
        m = midx[lab[midx] == c]
        ax.scatter(xy[m, 0], xy[m, 1], s=6, alpha=.5, label=f"cluster {c} ({np.mean(lab == c) * 100:.1f}%)")
    ax.set(title=f"experiment {exp}, k = {k} (PCA)", xlabel="PC1", ylabel="PC2"); ax.legend(markerscale=2, fontsize=8)
    plt.show()

show(FINAL)

k_final = int(res.set_index("experiment").loc[find(FINAL), "rule_k"])
lab_final = LABELS[find(FINAL)][k_final]
leak_rows = []
for col in LEAKAGE:
    sw, labs = sweep(FINAL + [col])
    k = pick_rule(sw)
    if k is None:
        leak_rows.append({"added column": col, "k (rule)": "no k passes"}); continue
    r = sw.set_index("k").loc[k]
    leak_rows.append({"added column": col, "k (rule)": k, "silhouette": r.silhouette, "stability": r.stability,
                      "Cramér's V with IsCanceled": cramers_v(labs[k]),
                      "ARI with final clusters": adjusted_rand_score(lab_final, labs[k])})
leak = pd.DataFrame([{"added column": "(none: final 5 features)", "k (rule)": k_final,
                      "silhouette": res.set_index("experiment").loc[find(FINAL), "rule_silhouette"],
                      "stability": res.set_index("experiment").loc[find(FINAL), "rule_stability"],
                      "Cramér's V with IsCanceled": cramers_v(lab_final), "ARI with final clusters": 1.0}] + leak_rows)
display(leak.round(3))
leak.to_csv(OUT / "leakage_examples.csv", index=False)

cols = MANDATORY + ["LeadTime_log", "TotalNights", "IsRepeatedGuest", "PreviousCancellations"]
lab = KMeans(2, init="k-means++", n_init=10, max_iter=500, random_state=0).fit_predict(Z[cols])
small = np.argmin(np.bincount(lab))
rep = feat["IsRepeatedGuest"].to_numpy()
print("small cluster size:", (lab == small).sum())
print("repeated guests in it:", int(rep[lab == small].sum()), "| all repeated guests:", int(rep.sum()))
display(feat[cols][lab == small].describe().round(2))
