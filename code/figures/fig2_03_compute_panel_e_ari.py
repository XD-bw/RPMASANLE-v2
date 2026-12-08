"""Compute the adjusted Rand index for one matrix of precomputed features."""

import argparse
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


def compute_ari(features, labels):
    if features.ndim != 2 or labels.ndim != 1 or features.shape[0] != labels.size:
        raise ValueError("Expected a feature matrix and one label per row.")
    if not np.isfinite(features).all():
        raise ValueError("The feature matrix contains a non-finite value.")
    with threadpool_limits(limits=4):
        clusters = KMeans(
            n_clusters=3, init="k-means++", n_init=20, max_iter=300,
            tol=1e-4, random_state=0, algorithm="lloyd",
        ).fit(features)
    return adjusted_rand_score(labels, clusters.labels_)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", help="Numeric .npy matrix, one row per observation")
    parser.add_argument("labels", help="One-dimensional .npy array in the same row order")
    args = parser.parse_args()
    features = np.load(args.features, allow_pickle=False)
    labels = np.load(args.labels, allow_pickle=False)
    print(f"ARI = {compute_ari(features, labels):.12g}")
