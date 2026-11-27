"""
The same five clustering methods on six 2-D toy datasets of different shapes.
Dataset types follow the scikit-learn example "Comparing different clustering
algorithms on toy datasets" (circles, moons, varied blobs, anisotropic blobs,
blobs, no structure). Points are generated here with fixed seeds.

Run:  python shape_comparison.py
Out:  fig_shapes_grid.png, shapes_results.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 42
N = 500
rng = np.random.RandomState(SEED)

# ---------------------------------------------------------------- datasets
circles = datasets.make_circles(n_samples=N, factor=0.5, noise=0.05, random_state=SEED)
moons = datasets.make_moons(n_samples=N, noise=0.05, random_state=SEED)
varied = datasets.make_blobs(n_samples=N, cluster_std=[1.0, 2.5, 0.5], random_state=SEED)
Xb, yb = datasets.make_blobs(n_samples=N, random_state=170)
aniso = (Xb @ np.array([[0.6, -0.6], [-0.4, 0.8]]), yb)
blobs = datasets.make_blobs(n_samples=N, random_state=SEED)
no_structure = (rng.rand(N, 2), None)

DATA = [  # name, (X, y), number of clusters given to K-Means / Ward / GMM / Spectral
    ("Noisy circles", circles, 2),
    ("Noisy moons", moons, 2),
    ("Varied blobs", varied, 3),
    ("Anisotropic blobs", aniso, 3),
    ("Blobs", blobs, 3),
    ("No structure", no_structure, 3),
]
METHODS = ["K-Means", "Ward", "DBSCAN", "Gaussian Mixture", "Spectral"]


def make_model(name, k, eps):
    if name == "K-Means":
        return KMeans(n_clusters=k, n_init=10, random_state=SEED)
    if name == "Ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward")
    if name == "DBSCAN":
        return DBSCAN(eps=eps, min_samples=5)
    if name == "Gaussian Mixture":
        return GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=SEED)
    return SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=10,
                              random_state=SEED)


results, labels_all, X_all = {}, {}, {}
eps_prev = 0.2
for dname, (X, y), k in DATA:
    X = StandardScaler().fit_transform(X)
    X_all[dname] = X
    # DBSCAN eps: best ARI over a small grid (best case, like hand-tuning in the
    # scikit-learn example). For "No structure" there are no labels, so the eps of
    # the row above is reused.
    if y is not None:
        grid = np.round(np.arange(0.05, 0.61, 0.05), 2)
        scores = [adjusted_rand_score(y, DBSCAN(eps=float(e), min_samples=5).fit_predict(X)) for e in grid]
        eps = float(grid[int(np.argmax(scores))])
    else:
        eps = eps_prev
    eps_prev = eps
    results[dname] = {"dbscan_eps": eps}
    for m in METHODS:
        lab = make_model(m, k, eps).fit_predict(X)
        labels_all[(dname, m)] = lab
        n_cl = len(set(lab) - {-1})
        results[dname][m] = {
            "ARI": None if y is None else float(adjusted_rand_score(y, lab)),
            "clusters": n_cl,
            "noise": int((lab == -1).sum()),
        }
        r = results[dname][m]
        print(f"{dname:18s} {m:17s} clusters={n_cl} noise={r['noise']:3d} "
              f"ARI={'n/a' if r['ARI'] is None else format(r['ARI'], '.2f')}")

with open("shapes_results.json", "w") as f:
    json.dump(results, f, indent=2)

# ---------------------------------------------------------------- figure
PAL = ["#1b6ca8", "#e07a1f", "#2a9d6f", "#8c5fb0", "#c0392b"]
FW, FH = 9.0, 4.4
LEFT, TOP, BOT = 1.3, 0.35, 0.05
cw = (FW - LEFT - 0.05) / len(DATA)
rh = (FH - TOP - BOT) / len(METHODS)
side = rh * 0.94
fig = plt.figure(figsize=(FW, FH))
for j, (dname, _, _) in enumerate(DATA):
    X = X_all[dname]
    fig.text((LEFT + j * cw + side / 2) / FW, 1 - 0.18 / FH, dname, ha="center", va="center",
             fontsize=10, color="#1A2B33")
    for i, m in enumerate(METHODS):
        x0 = (LEFT + j * cw) / FW
        y0 = (FH - TOP - (i + 1) * rh + (rh - side) / 2) / FH
        ax = fig.add_axes([x0, y0, side / FW, side / FH])
        lab = labels_all[(dname, m)]
        for c, l in enumerate(sorted(set(lab))):
            mk = lab == l
            if l == -1:
                ax.scatter(X[mk, 0], X[mk, 1], s=3, c="#444444", marker="x", linewidths=0.5)
            else:
                ax.scatter(X[mk, 0], X[mk, 1], s=3, c=PAL[c % 5])
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ari = results[dname][m]["ARI"]
        txt = "n/a" if ari is None else f"{abs(ari) if abs(ari) < 0.005 else ari:.2f}"
        ax.text(1.12, 0.5, txt, transform=ax.transAxes, ha="left", va="center",
                fontsize=10, fontweight="bold", color="#1A2B33")
        if j == 0:
            fig.text((LEFT - 0.1) / FW, y0 + side / FH / 2, m, ha="right", va="center",
                     fontsize=10, color="#1A2B33")
fig.savefig("fig_shapes_grid.png", dpi=220)
print("saved fig_shapes_grid.png, shapes_results.json")
