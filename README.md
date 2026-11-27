# Clustering Algorithms: A Practical Comparison

Five clustering algorithms, five evaluation metrics, one real dataset and six toy shapes. The project shows **how each method works, how to measure it, and where it fails**.

| Method | Family | Idea |
|---|---|---|
| **K-Means** | Partitional | k centers; every point joins the nearest center |
| **Agglomerative (Ward)** | Hierarchical | merge the closest groups step by step, bottom-up |
| **DBSCAN** | Density-based | clusters are dense areas; the rest is noise |
| **Gaussian Mixture (GMM)** | Model-based | data is a mix of bell-shaped distributions (soft probabilities) |
| **Spectral** | Graph-based | build a neighbor graph, then cut it into groups |

## What is inside

| File | Description |
|---|---|
| `Clustering_Comparison_EN.ipynb` | Main notebook in English: step-by-step code, outputs and explanations |
| `Clustering_Comparison_RU.ipynb` | The same notebook in Russian |
| `clustering_comparison.py` | Script version of the Wine experiment |
| `shape_comparison.py` | Script version of the six-shapes experiment |
| `results.json`, `shapes_results.json` | Saved results of the experiments |
| `fig_pca_grid.png`, `fig_shapes_grid.png` | Result figures |
| `requirements.txt` | Python packages |

## Experiments

**Part A: Wine dataset.** 178 wines, 13 chemical features, 3 grape types (59 / 71 / 48). Features are standardized first. PCA to 2D is used **only for plotting**; all models train on the full 13 features.

**Part B: six 2D shapes** (500 points each): noisy circles, noisy moons, varied-size blobs, stretched blobs, normal blobs, and random points with no structure.

## Evaluation metrics

| Type | Metric | Better | Question it answers |
|---|---|---|---|
| External (needs true labels) | **ARI** (Adjusted Rand Index) | higher (1 = perfect, 0 = random) | Do pairs of points agree with the real classes? |
| External | **NMI** (Normalized Mutual Information) | higher (max 1) | How much information is shared with the real classes? |
| Internal (no labels) | **Silhouette** | higher (-1 to 1) | Is each point closer to its own cluster than to the next one? |
| Internal | **Calinski-Harabasz** | higher | Distance between clusters vs. spread inside clusters |
| Internal | **Davies-Bouldin** | **lower** | How well separated is the most similar pair of clusters? |

## Results

### Wine dataset

| Method | ARI | NMI | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---|---|---|---|---|
| K-Means | **0.897** | **0.876** | 0.285 | 70.94 | 1.389 |
| Agglomerative (Ward) | 0.790 | 0.786 | 0.277 | 67.65 | 1.419 |
| DBSCAN | 0.384 | 0.476 | 0.331 | 70.47 | 1.182 |
| Gaussian Mixture | 0.880 | 0.861 | 0.284 | 70.69 | 1.394 |
| Spectral | 0.880 | 0.861 | 0.283 | 70.04 | 1.391 |
| *True classes (reference)* | 1.000 | 1.000 | 0.280 | 68.25 | 1.407 |

**Takeaway:** DBSCAN has the best internal scores but the worst ARI. It marked 42 hard points (about 24%) as noise. Internal metrics ignore noise, while ARI and NMI count it as errors. Internal metrics alone can be misleading.

![Wine results on the PCA plane](fig_pca_grid.png)

### Six shapes (ARI)

| Method | Circles | Moons | Varied blobs | Stretched blobs | Blobs | No structure |
|---|---|---|---|---|---|---|
| K-Means | -0.00 | 0.45 | 0.95 | 0.57 | 1.00 | n/a |
| Ward | 0.01 | 0.66 | 1.00 | 0.62 | 1.00 | n/a |
| DBSCAN* | 1.00 | 1.00 | 0.94 | 0.99 | 1.00 | n/a |
| Gaussian Mixture | -0.00 | 0.47 | 1.00 | 1.00 | 1.00 | n/a |
| Spectral | 1.00 | 1.00 | 0.98 | 0.98 | 1.00 | n/a |

\*DBSCAN `eps` is tuned with the true labels on the shapes (its best case). On Wine, `eps` is chosen without labels. "n/a": random points have no true classes.

![Methods vs. shapes](fig_shapes_grid.png)

## Which method when?

| Your data looks like... | Try first |
|---|---|
| Round clouds of similar size, lots of data | **K-Means** |
| Overlapping or stretched ellipses, or you need probabilities | **GMM** |
| Any shape plus noise or outliers | **DBSCAN** |
| Complex, intertwined shapes (rings, moons) | **Spectral** (or DBSCAN) |
| You want a merge tree and the data is small | **Agglomerative (Ward)** |

There is no best method for everything. Every method has its own idea of a "cluster". Choose by the shape of your data, and judge with more than one metric.

## How to run

```bash
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\activate

# 2. Install packages
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook Clustering_Comparison_EN.ipynb

# or run the scripts
python clustering_comparison.py
python shape_comparison.py
```

On Linux or macOS, activate with `source .venv/bin/activate`.

All experiments use `SEED = 42`, so results are reproducible. Small differences in the timing numbers are normal.

## Tech stack

Python, scikit-learn, NumPy, pandas, Matplotlib, Jupyter.
