"""KNN assignment of new bookings to the clusters of the hierarchical tree.
Every clustered booking is a reference point; distances use the tree's own metric."""
from typing import NamedTuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


class Neighbors(NamedTuple):
    index: np.ndarray       # (n_queries, n_neighbors) positions among the reference bookings
    distance: np.ndarray    # (n_queries, n_neighbors) distances in the tree's metric


def knn_vote(neighbors, labels, n_clusters):
    """Distance-weighted vote of the neighbours' cluster labels (labels must be 0 ... n_clusters-1)."""
    labels = np.asarray(labels, dtype=int)
    n_queries = len(neighbors.index)
    weights = 1.0 / np.maximum(neighbors.distance, 1e-12)            # exact duplicates dominate the vote
    voted = labels[neighbors.index]                                  # (n_queries, n_neighbors)
    cell = (np.arange(n_queries)[:, None] * n_clusters + voted).ravel()
    votes = np.bincount(cell, weights=weights.ravel(), minlength=n_queries * n_clusters)
    return votes.reshape(n_queries, n_clusters).argmax(axis=1)


class KnnAssigner:
    def __init__(self, metric="euclidean", n_neighbors=15):
        self.metric = metric
        self.n_neighbors = n_neighbors

    def fit(self, X_reference, labels):
        self.labels_ = np.asarray(labels, dtype=int)
        self.n_clusters_ = int(self.labels_.max()) + 1
        k = max(2, min(self.n_neighbors, len(self.labels_)))
        self.nn_ = NearestNeighbors(n_neighbors=k, metric=self.metric).fit(np.asarray(X_reference, dtype=float))
        return self

    def _neighbors(self, X_query):
        distance, index = self.nn_.kneighbors(np.asarray(X_query, dtype=float))
        return Neighbors(index, distance)

    def predict(self, X_query):
        return knn_vote(self._neighbors(X_query), self.labels_, self.n_clusters_)

    def outlier_score(self, X_query, exclude_self=False):
        """Distance to the nearest clustered booking; large = unlike anything the clusters were built on.
        exclude_self=True is for scoring the reference bookings themselves (skips the booking's own entry)."""
        distance = self._neighbors(X_query).distance
        return distance[:, 1] if exclude_self else distance[:, 0]
