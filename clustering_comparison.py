"""
Comparison of 5 clustering algorithms on the Wine dataset (scikit-learn).

Algorithms: K-Means, Agglomerative (Ward), DBSCAN, Gaussian Mixture, Spectral.
Metrics:    ARI, NMI (use true labels)  |  Silhouette, Calinski-Harabasz,
            Davies-Bouldin (do not use labels)  |  fit time.

Run:  python clustering_comparison.py
Out:  results.json, fig_*.png
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
K = 3  # number of clusters (the dataset has 3 classes)

# ------------------------------------------------------------------ data
wine = load_wine()
X_raw, y_true = wine.data, wine.target
X = StandardScaler().fit_transform(X_raw)  # all methods use distances -> scale
print(f"Data: {X.shape[0]} samples, {X.shape[1]} features, "
      f"classes: {np.bincount(y_true).tolist()}")

# 2-D projection used ONLY for plotting
X2 = PCA(n_components=2, random_state=SEED).fit_transform(X)

# ------------------------------------------------------------------ K-Means: choosing k
ks = list(range(2, 9))
inertia, sil_k = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    inertia.append(float(km.inertia_))
    sil_k.append(float(silhouette_score(X, km.labels_)))

# ------------------------------------------------------------------ GMM: choosing k with BIC
bic = [float(GaussianMixture(n_components=k, covariance_type="full",
                             random_state=SEED, n_init=5).fit(X).bic(X))
       for k in ks]

# ------------------------------------------------------------------ DBSCAN: choosing eps
# min_samples fixed; eps chosen from a grid by silhouette on non-noise points
# (an unsupervised criterion: true labels are NOT used for tuning).
MIN_SAMPLES = 5
kdist = np.sort(NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X)
                .kneighbors(X)[0][:, -1])  # k-distance curve
eps_grid = np.round(np.arange(1.5, 4.01, 0.1), 2)
dbscan_scan = []
for eps in eps_grid:
    lab = DBSCAN(eps=float(eps), min_samples=MIN_SAMPLES).fit_predict(X)
    n_cl = len(set(lab)) - (1 if -1 in lab else 0)
    mask = lab != -1
    s = (float(silhouette_score(X[mask], lab[mask]))
         if n_cl >= 2 and mask.sum() > n_cl else None)  # None: silhouette undefined
    dbscan_scan.append({"eps": float(eps), "clusters": n_cl,
                        "noise": int((~mask).sum()), "silhouette": s})
# Selection rule: at least 2 clusters and at most 25% of points labelled noise,
# then the highest silhouette. (Without the noise limit, silhouette picks eps=1.6,
# which labels 162 of 178 points as noise - a degenerate solution.)
MAX_NOISE = 0.25
valid = [d for d in dbscan_scan
         if d["silhouette"] is not None and d["noise"] <= MAX_NOISE * len(X)]
best_eps = max(valid, key=lambda d: d["silhouette"])["eps"]

# ------------------------------------------------------------------ models
models = {
    "K-Means": KMeans(n_clusters=K, n_init=10, random_state=SEED),
    "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=K, linkage="ward"),
    "DBSCAN": DBSCAN(eps=best_eps, min_samples=MIN_SAMPLES),
    "Gaussian Mixture": GaussianMixture(n_components=K, covariance_type="full",
                                        n_init=5, random_state=SEED),
    "Spectral": SpectralClustering(n_clusters=K, affinity="nearest_neighbors",
                                   n_neighbors=10, assign_labels="kmeans",
                                   random_state=SEED),
}

# ------------------------------------------------------------------ train + evaluate
def evaluate(labels):
    """Internal metrics ignore DBSCAN noise (-1); external metrics keep it as a label."""
    mask = labels != -1
    n_cl = len(set(labels[mask]))
    out = {
        "clusters": n_cl,
        "noise": int((~mask).sum()),
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "NMI": float(normalized_mutual_info_score(y_true, labels)),
    }
    if n_cl >= 2:
        out["Silhouette"] = float(silhouette_score(X[mask], labels[mask]))
        out["Calinski-Harabasz"] = float(calinski_harabasz_score(X[mask], labels[mask]))
        out["Davies-Bouldin"] = float(davies_bouldin_score(X[mask], labels[mask]))
    return out


results, all_labels = {}, {}
for name, model in models.items():
    t0 = time.perf_counter()
    labels = model.fit_predict(X)
    elapsed = time.perf_counter() - t0
    all_labels[name] = labels
    results[name] = evaluate(labels)
    results[name]["time_ms"] = elapsed * 1000
    r = results[name]
    print(f"{name:22s} clusters={r['clusters']} noise={r['noise']:3d} "
          f"ARI={r['ARI']:.3f} NMI={r['NMI']:.3f} "
          f"Sil={r.get('Silhouette', float('nan')):.3f} "
          f"CH={r.get('Calinski-Harabasz', float('nan')):.1f} "
          f"DB={r.get('Davies-Bouldin', float('nan')):.3f} "
          f"t={r['time_ms']:.1f}ms")

# reference: the true classes evaluated with the same internal metrics
ref = evaluate(y_true)
print("True classes (reference):", {k: round(v, 3) for k, v in ref.items()})

# ------------------------------------------------------------------ save numbers
with open("results.json", "w") as f:
    json.dump({
        "dataset": {"samples": int(X.shape[0]), "features": int(X.shape[1]),
                    "class_counts": np.bincount(y_true).tolist()},
        "k_scan": {"k": ks, "inertia": inertia, "silhouette": sil_k, "bic": bic},
        "dbscan": {"min_samples": MIN_SAMPLES, "best_eps": best_eps,
                   "scan": dbscan_scan, "kdist": kdist.tolist()},
        "results": results,
        "true_reference": ref,
        "pca_var_ratio": PCA(n_components=2, random_state=SEED).fit(X)
                         .explained_variance_ratio_.tolist(),
    }, f, indent=2)

# ------------------------------------------------------------------ figures
PAL = ["#1b6ca8", "#e07a1f", "#2a9d6f", "#8c5fb0", "#c0392b", "#7f8c8d"]
def scatter(ax, labels, title):
    for i, l in enumerate(sorted(set(labels))):
        m = labels == l
        if l == -1:
            ax.scatter(X2[m, 0], X2[m, 1], s=22, c="#555555", marker="x", label="noise")
        else:
            ax.scatter(X2[m, 0], X2[m, 1], s=22, c=PAL[i % 5], label=f"cluster {l}")
    ax.set_title(title, fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])

fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
scatter(axes[0, 0], y_true, "True classes (reference)")
for ax, (name, lab) in zip(axes.flat[1:], all_labels.items()):
    scatter(ax, lab, name)
fig.tight_layout()
fig.savefig("fig_pca_grid.png", dpi=170)
plt.close(fig)
print("saved results.json, fig_pca_grid.png")
