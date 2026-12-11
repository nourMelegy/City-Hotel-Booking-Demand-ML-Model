import sys
from sklearn.cluster import KMeans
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


if __name__ == "__main__":
    df = preprocess(sys.argv[1] if len(sys.argv) > 1 else "H2.csv")
    X = df.to_numpy(dtype=np.float64)
    evaluate("KMeans() untuned (scikit-learn defaults, k = 8)", X, KMeans(random_state=0).fit(X).labels_)
    evaluate("KMeans(n_clusters=5) untuned (scikit-learn defaults at the chosen k)", X, KMeans(n_clusters=5, random_state=0).fit(X).labels_)
