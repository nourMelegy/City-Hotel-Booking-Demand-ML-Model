import sys
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import QuantileTransformer, PowerTransformer
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def preprocess(path):
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df = df.replace(r'^\s*$', pd.NA, regex=True)
    df = df.replace(['NULL', 'Undefined'], pd.NA)
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=['Children', 'Country']).copy()
    df = df[df['Adults'] != 0].copy()
    df = df[(df['StaysInWeekendNights'] != 0) | (df['StaysInWeekNights'] != 0)].copy()
    df['LeadTime_log'] = np.log1p(df['LeadTime'])
    df = df.drop(columns=['LeadTime'])
    df = df[df["Babies"] < 9].copy()
    df['TotalGuests'] = df['Adults'] + df['Children'] + df['Babies']
    df['TotalNights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']
    df = df[df["ADR"] < 5000].copy()
    df = df.drop(columns=['ArrivalDateYear', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth'])
    df = df.drop(columns=['Adults', 'Children', 'Babies'])
    df = df.drop(columns=['PreviousBookingsNotCanceled'])
    df = df.drop(columns=['BookingChanges', 'DaysInWaitingList'])
    df = df.drop(columns=['RequiredCarParkingSpaces'])
    df = df.drop(columns=['StaysInWeekendNights', 'StaysInWeekNights'])
    categorical_cols = df.select_dtypes(include=["object", "str", "category"]).columns
    df = df.drop(columns=categorical_cols)
    df = df.drop(columns=["IsCanceled"], errors="ignore")
    df = df.drop(columns=["IsRepeatedGuest"])
    df = df.drop(columns=["PreviousCancellations"])
    return pd.DataFrame(StandardScaler().fit_transform(df), columns=df.columns)


def evaluate(name, X, labels):
    idx = np.random.default_rng(0).choice(len(X), min(10000, len(X)), replace=False)
    sizes = np.bincount(labels) / len(labels) * 100
    print(name)
    print("  clusters:", len(sizes), "| sizes %:", sizes.round(1))
    print("  silhouette:", round(silhouette_score(X[idx], labels[idx]), 4),
          "| davies_bouldin:", round(davies_bouldin_score(X, labels), 4),
          "| calinski_harabasz:", round(calinski_harabasz_score(X, labels), 1))


def gmm_prep(df, cols=("LeadTime_log", "TotalNights", "ADR"), seed=0):
    X = df[list(cols)].copy()
    X = X[X["ADR"] != X["ADR"].min()]
    rng = np.random.default_rng(seed)
    gap = np.diff(np.sort(X["TotalNights"].unique())).min()
    X["TotalNights"] = X["TotalNights"] + rng.uniform(-0.5 * gap, 0.5 * gap, len(X))
    Zr = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed).fit_transform(X)
    X = X[IsolationForest(contamination=0.01, random_state=seed).fit_predict(Zr) == 1]
    return PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(X)


if __name__ == "__main__":
    df = preprocess(sys.argv[1] if len(sys.argv) > 1 else "H2.csv")
    X = gmm_prep(df)
    evaluate("GaussianMixture(n_components=2) untuned (scikit-learn defaults at the chosen k)", X, GaussianMixture(n_components=2, random_state=0).fit(X).predict(X))
