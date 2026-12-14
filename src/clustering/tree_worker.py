"""Builds ONE hierarchical tree on all bookings in its own process.
All of its memory goes back to the OS when it exits, and if the OS kills it (out of memory) the notebook survives."""
import gc
import sys
import time

import fastcluster
import numpy as np
from scipy.spatial.distance import pdist


def build(data_path, link, metric, out_path):
    X = np.load(data_path)
    t0 = time.time()
    if link == "ward":
        Z = fastcluster.linkage_vector(X, method="ward")                 # works on the data, no distance array
    else:
        Y = pdist(X, metric=metric)                                       # every pairwise distance (the big array)
        Z = fastcluster.linkage(Y, method=link, preserve_input=False)     # clusters it in place: no second copy
        del Y
        gc.collect()
    np.savez(out_path, Z=Z, seconds=time.time() - t0)


if __name__ == "__main__":
    build(*sys.argv[1:5])
