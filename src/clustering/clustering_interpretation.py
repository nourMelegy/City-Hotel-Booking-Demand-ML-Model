from pathlib import Path #for folders/files 
import numpy as np #for np.unique, np.bincount, np.log1p, np.allclose 
import pandas as pd # for reading CSVs, groupby, crosstab
#import matplotlib.pyplot as plt 
#from sklearn.preprocessing import StandardScaler

DATA_PATH = "pfinal2.csv" #preprocessed data
H2_PATH = "H2.csv" #the data itself
MODEL_OUT = Path("outputs/clusteringfinal/kmeans_final4") #where to find the outputs of kmeans
OUT = Path("outputs/clusteringfinalfinal/interpretationfinalfinal") #where to save outputs of interpretation
OUT.mkdir(parents=True, exist_ok=True) #create folder if missing the default is false, if already exists no error

df = pd.read_csv(DATA_PATH) 
FEATURES = list(df.columns) #stores column names as a list, to later just read the names from the file instead of typing them
labels = pd.read_csv(MODEL_OUT / "kmeans_clusters.csv")["cluster"].to_numpy() # go to folder find the cluster csv, take only 
#cluster column and the .tonumpy changes to an array later we use labe[i] which is cluster of row i of df
every_k = pd.read_csv(MODEL_OUT / "kmeans_labels_every_k.csv") # read a csv that has row index and every k in a column
LABELS = {int(c[1:]): every_k[c].to_numpy() for c in every_k.columns if c != "row_index"} # only used for printing 
#int(c[1:]) cutting off the k so numbe =r stays an dconverting it to a number and thats the key 
#every_k[c].to_numpy() is the labels array for that k 
K = len(np.unique(labels)) #get number of clusters by finding them [0,1,2,3] and their length array 
assert len(labels) == len(df), "the clusters file does not match pfinal2" #can use np.array_equal to check row order as well
print("bookings:", len(df), "| k =", K, "| k values in the search:", list(LABELS))

def word(z):
    if z >= 1:    return "Very high"
    if z >= 0.3:  return "High"
    if z <= -1:   return "Very low"
    if z <= -0.3: return "Low"
    return "Normal"

profile = df.groupby(labels).mean().round(2)
profile.insert(0, "size_%", (np.bincount(labels) / len(labels) * 100).round(1))
profile.index.name = "cluster"
profile.to_csv(OUT / "cluster_profile.csv")

words = profile[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
words.insert(0, "size_%", profile["size_%"])
display(words) #jupyter function would give an error in py

raw = pd.read_csv(H2_PATH)
for c in raw.select_dtypes(include=["object", "string"]).columns:
    raw[c] = raw[c].str.strip()
raw = raw.replace(r"^\s*$", pd.NA, regex=True).replace(["NULL", "Undefined"], pd.NA)
raw = raw.drop_duplicates().copy()
raw = raw.dropna(subset=["Children", "Country"]).copy()
raw = raw[raw["Adults"] != 0].copy()
raw = raw[(raw["StaysInWeekendNights"] != 0) | (raw["StaysInWeekNights"] != 0)].copy()
raw["LeadTime_log"] = np.log1p(raw["LeadTime"])
raw = raw[raw["Babies"] < 9].copy()
raw["TotalGuests"] = raw["Adults"] + raw["Children"] + raw["Babies"]
raw["TotalNights"] = raw["StaysInWeekendNights"] + raw["StaysInWeekNights"]
raw = raw[raw["ADR"] < 5000].copy().reset_index(drop=True)

real = raw[FEATURES].astype(float)
real["LeadTime_days"] = raw["LeadTime"]
print("rows:", len(real), "| same as pfinal2:",
      np.allclose(StandardScaler().fit_transform(real[FEATURES]), df[FEATURES].values))
seg = pd.Series([f"cluster {c}" for c in labels], name="cluster")
r = real.assign(cluster=seg)
cols = ["ADR", "TotalGuests", "TotalNights", "LeadTime_days", "TotalOfSpecialRequests"]
real_profile = r.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
real_profile.loc["ALL bookings"] = r[cols].agg(["mean", "median"]).T.stack().round(1)
display(real_profile)
real_profile.to_csv(OUT / "cluster_profile_real_units.csv")

HIER_OUT = Path(".")
hier = pd.read_csv(HIER_OUT / "hierarchical_clusters.csv")["cluster"].to_numpy()
assert len(hier) == len(df), "the hierarchical clusters file does not match pfinal2"
K_H = len(np.unique(hier))
print("bookings:", len(hier), "| k =", K_H)

profile_h = df.groupby(hier).mean().round(2)
profile_h.insert(0, "size_%", (np.bincount(hier) / len(hier) * 100).round(1))
profile_h.index.name = "cluster"

words_h = profile_h[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
words_h.insert(0, "size_%", profile_h["size_%"])
display(words_h)

seg_h = pd.Series([f"cluster {c}" for c in hier], name="cluster")
r_h = real.assign(cluster=seg_h)
real_profile_h = r_h.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
real_profile_h.loc["ALL bookings"] = r_h[cols].agg(["mean", "median"]).T.stack().round(1)
display(real_profile_h)

match = pd.crosstab(hier, labels, rownames=["hierarchical"], colnames=["K-Means"], normalize="index") * 100
display(match.round(1))

HIER_OUT = Path(".")
hier = pd.read_csv(HIER_OUT / "hierarchical_clusters2.csv")["cluster"].to_numpy()
assert len(hier) == len(df), "the hierarchical clusters file does not match pfinal2"
K_H = len(np.unique(hier))
print("bookings:", len(hier), "| k =", K_H)

profile_h = df.groupby(hier).mean().round(2)
profile_h.insert(0, "size_%", (np.bincount(hier) / len(hier) * 100).round(1))
profile_h.index.name = "cluster"

words_h = profile_h[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
words_h.insert(0, "size_%", profile_h["size_%"])
display(words_h)

seg_h2= pd.Series([f"cluster {c}" for c in hier], name="cluster")
r_h = real.assign(cluster=seg_h2)
real_profile_h = r_h.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
real_profile_h.loc["ALL bookings"] = r_h[cols].agg(["mean", "median"]).T.stack().round(1)
display(real_profile_h)

hier_knc = pd.read_csv(HIER_OUT / "hierarchical_clusters.csv")["cluster"].to_numpy()
hier_knn = pd.read_csv(HIER_OUT / "hierarchical_clusters2.csv")["cluster"].to_numpy()
assert len(hier_knc) == len(hier_knn) == len(df), "the two hierarchical files do not match pfinal2"

match_hh = pd.crosstab(hier_knn, hier_knc, rownames=["KNN + no sample"], colnames=["KNC + sample"], normalize="index") * 100
display(match_hh.round(1))

match_knn_km = pd.crosstab(hier_knn, labels, rownames=["KNN + no sample"], colnames=["K-Means"], normalize="index") * 100
display(match_knn_km.round(1))

GMM_OUT = Path(".")
gmm_file = pd.read_csv(GMM_OUT / "gmm_clusters.csv")
assert len(gmm_file) == len(df), "the GMM clusters file does not match pfinal2"
gmm = gmm_file["cluster"].to_numpy()
keep = gmm != -1
K_G = len(np.unique(gmm[keep]))
print("bookings:", len(gmm), "| clustered:", keep.sum(), "| removed:", (~keep).sum(), "| k =", K_G)

profile_g = df[keep].groupby(gmm[keep]).mean().round(2)
profile_g.insert(0, "size_%", (np.bincount(gmm[keep]) / keep.sum() * 100).round(1))
profile_g.index.name = "cluster"

words_g = profile_g[FEATURES].apply(lambda col: col.map(lambda z: f"{word(z)} ({z:+.2f})"))
words_g.insert(0, "size_%", profile_g["size_%"])
display(words_g)

seg_g = pd.Series([f"cluster {c}" for c in gmm[keep]], name="cluster")
r_g = real[keep].reset_index(drop=True).assign(cluster=seg_g)
real_profile_g = r_g.groupby("cluster")[cols].agg(["mean", "median"]).round(1)
real_profile_g.loc["ALL bookings"] = r[cols].agg(["mean", "median"]).T.stack().round(1)
display(real_profile_g)

match_g = pd.crosstab(gmm[keep], labels[keep], rownames=["GMM"], colnames=["K-Means"], normalize="index") * 100
display(match_g.round(1))
