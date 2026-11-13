"""Build and execute the teaching notebooks in learn/ (clustering from first principles to advanced practice).

    python scripts/build_learn.py            # all
    python scripts/build_learn.py 02         # one
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbtools import code, md, write_and_run  # noqa: E402

LEARN = Path(__file__).resolve().parents[1] / "learn"

SETUP = code("""
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.precision", 3)
plt.rcParams.update({"figure.figsize": (7, 4), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
from council_resilience.clustering import Prep, FEATURES_UPPER, LABELS
panel = pd.read_parquet(ROOT / "data/processed/panel.parquet")
ref = panel[(panel.year == 2023) & (panel.tier == "upper")].reset_index(drop=True)
Z = Prep(FEATURES_UPPER).fit_transform(ref)
rng = np.random.default_rng(0)
print(Z.shape)
""")

# ----------------------------------------------------------------------------- 01
L01 = [
    md("""
# 01. k-means from scratch, and why scaling decides the answer

Clustering is the first **unsupervised** model in this portfolio. There is no target to predict: the job is to find groups
of similar councils. Everything depends on what "similar" means, which is a distance between rows.

**k-means** finds k centres that minimise the within-cluster sum of squares (inertia):

$$\\min_{\\mu_1..\\mu_k} \\sum_{i=1}^{n} \\min_j \\lVert x_i - \\mu_j \\rVert^2$$

Lloyd's algorithm alternates two steps until nothing changes:
1. **assign** every point to its nearest centre;
2. **update** every centre to the mean of its points.

Each step can only lower the inertia, so it converges, but only to a *local* minimum.
"""),
    SETUP,
    code("""
def kmeans(X, k, iters=100, init="random", seed=0):
    r = np.random.default_rng(seed)
    if init == "random":
        C = X[r.choice(len(X), k, replace=False)]
    else:                                   # k-means++: spread the starting centres out
        C = [X[r.integers(len(X))]]
        for _ in range(k - 1):
            d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
            C.append(X[r.choice(len(X), p=d2 / d2.sum())])
        C = np.array(C)
    for it in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)          # assign
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])   # update
        if np.allclose(newC, C):
            break
        C = newC
    inertia = ((X - C[lab]) ** 2).sum()
    return lab, C, inertia, it + 1

lab, C, inertia, n_it = kmeans(Z, 3, init="++")
print(f"converged in {n_it} iterations, inertia {inertia:.1f}, sizes {np.bincount(lab)}")
"""),
    md("""## Local minima: run it many times"""),
    code("""
res = pd.DataFrame([{"seed": s, "init": init, "inertia": kmeans(Z, 3, init=init, seed=s)[2]}
                    for init in ["random", "++"] for s in range(100)])
print(res.groupby("init").inertia.describe()[["min", "50%", "max"]])
ax = res.pivot(columns="init", values="inertia").plot.hist(bins=30, alpha=0.7)
ax.set_xlabel("final inertia"); ax.set_title("100 restarts of k-means, k = 3", loc="left"); plt.show()
"""),
    md("""
Different starts end in different local minima. k-means++ starts better on average, but the only safe practice is
**many restarts, keeping the lowest inertia**. The project uses 500. Check the from-scratch answer matches scikit-learn:
"""),
    code("""
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
best = min((kmeans(Z, 3, init="++", seed=s) for s in range(200)), key=lambda r: r[2])
sk = KMeans(3, n_init=200, random_state=0).fit(Z)
print(f"scratch best inertia {best[2]:.2f}, sklearn {sk.inertia_:.2f}, ARI between them {adjusted_rand_score(best[0], sk.labels_):.3f}")
"""),
    md("""
## Scaling: the same algorithm, three different answers

k-means uses Euclidean distance, so a variable measured in larger numbers dominates. Councils' ratios are also
very skewed:
* Thurrock's gross debt is ten times its budget;
* Westminster's reserves are over twice its budget.

Compare three preprocessing choices on the same 11 indicators.
"""),
    code("""
X = ref[FEATURES_UPPER].astype(float); X = X.fillna(X.median())
versions = {
    "raw ratios": X.values,
    "z-scores": ((X - X.mean()) / X.std()).values,
    "winsorise + Yeo-Johnson (project)": Z,
}
for name, V in versions.items():
    l = KMeans(3, n_init=100, random_state=0).fit_predict(V)
    print(f"{name:35s} sizes {sorted(np.bincount(l), reverse=True)}")
print("\\nskewness of each indicator:"); print(X.skew().round(1).sort_values(ascending=False).head(6))
"""),
    md("""
* **Raw ratios:** distance is dominated by net debt, which has the biggest numbers, so this is a debt split.
* **z-scores:** every variable is put on unit variance, but the outliers stay 5-10 standard deviations away. k-means then
  spends clusters on single councils, because each extreme council on its own is worth a centre.
* **Winsorise + Yeo-Johnson:** clips the 1% tails, makes each distribution roughly symmetric, and standardises. The
  clusters now describe the bulk of councils.

**Rule:** for k-means on financial ratios, transform first. Look at `X.skew()` before you cluster anything.

## Exercise
1. Re-run with k = 4 and k = 6. Do the new clusters split an existing one or cut across?
2. Write `kmedians` (update step = coordinate-wise median, L1 distance). Is it less sensitive to scaling?
"""),
]

# ----------------------------------------------------------------------------- 02
L02 = [
    md("""
# 02. Choosing k and judging a clustering

There is no test-set accuracy for clustering, so two kinds of validation are used:
* **internal:** does the data have this structure? (compactness against separation, stability)
* **external:** do the clusters line up with something we know but did not use? Here, later bailouts.

This notebook builds the internal criteria from scratch, then the external ones.
"""),
    SETUP,
    code("""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
"""),
    md("""
## Silhouette (Rousseeuw, 1987)

For point i:
* **a(i):** mean distance to its own cluster;
* **b(i):** mean distance to the nearest other cluster;
* **s(i) = (b - a) / max(a, b).**

Values near 1 mean well placed, near 0 on a border, below 0 probably in the wrong cluster.
"""),
    code("""
def silhouette(X, lab):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = lab == lab[i]
        a = D[i, own & (np.arange(len(X)) != i)].mean()
        b = min(D[i, lab == c].mean() for c in np.unique(lab) if c != lab[i])
        s[i] = (b - a) / max(a, b)
    return s

lab = KMeans(3, n_init=200, random_state=0).fit_predict(Z)
s = silhouette(Z, lab)
print(f"scratch {s.mean():.4f}   sklearn {silhouette_score(Z, lab):.4f}")
print(f"councils with negative silhouette: {(s < 0).sum()} of {len(s)}")
"""),
    code("""
fig, ax = plt.subplots(figsize=(7, 4)); y = 0
for c in range(3):
    v = np.sort(s[lab == c]); ax.barh(np.arange(y, y + len(v)), v, height=1.0); y += len(v) + 5
ax.axvline(s.mean(), color="k", ls="--"); ax.set_yticks([]); ax.set_xlabel("silhouette")
ax.set_title("Silhouette plot, k = 3: thin, many near zero", loc="left"); plt.show()
"""),
    md("""
A mean silhouette of 0.13 is low: published guidance treats < 0.25 as "no substantial structure". Many councils sit on
borders. This does not make clustering useless, but it changes how the result should be described: **a partition
of a continuum**, useful for summarising, not discovering natural kinds.

## The gap statistic (Tibshirani, Walther and Hastie, 2001)

Inertia always falls as k grows. The gap compares log-inertia with what you would get from data **with no clusters**
(uniform in the same bounding box):

$$\\mathrm{Gap}(k) = E^*[\\log W_k^{\\mathrm{ref}}] - \\log W_k$$

Choose the smallest k with Gap(k) >= Gap(k+1) - s(k+1).
"""),
    code("""
from council_resilience.clustering import gap_statistic
g = pd.DataFrame([(k, *gap_statistic(Z, k, B=30)) for k in range(1, 8)], columns=["k", "gap", "se"])
g["rule"] = [g.gap[i] >= g.gap[i + 1] - g.se[i + 1] if i + 1 < len(g) else np.nan for i in range(len(g))]
g
"""),
    md("""
Read this table carefully. **Gap(1) is the largest value**, so Tibshirani's rule, applied from k = 1, says *one cluster*:
by this test the councils do not split into groups more clearly than a uniform cloud of the same shape would. Restricted
to k >= 2 (we have decided to partition), the rule first holds at k = 3, the value the project uses. Together with the low
silhouette, this is strong evidence that the archetypes are a convenient partition of a continuum, not discovered islands.

## Stability: the criterion that matters most in practice

If the clusters are real, they should come back when the data are resampled. **Hennig's (2007) cluster-wise Jaccard**:
1. bootstrap the councils;
2. re-cluster;
3. for each original cluster, find the most similar new cluster and record the Jaccard overlap of their members.

Clusters averaging below 0.6 are "dissolving"; above 0.75 "stable".
"""),
    code("""
from council_resilience.clustering import bootstrap_stability
for k in [2, 3, 4, 6]:
    jac, ari = bootstrap_stability(Z, k, B=40)
    print(f"k={k}: per-cluster Jaccard {np.round(jac, 2)}  mean ARI {ari:.2f}")
"""),
    md("""
## External validation: comparing a partition with known labels

* **Adjusted Rand index (ARI):** agreement between two partitions, corrected for chance (0 = random, 1 = identical).
  Use it to compare methods or runs.
* **Outcome rates by cluster, with Fisher's exact test.** Use this to ask whether an outside event concentrates in a cluster.
  Fisher's test suits small counts, which a chi-squared approximation does not.
"""),
    code("""
from scipy.stats import fisher_exact
from council_resilience.experiments import outcomes
dist = pd.read_parquet(ROOT / "data/processed/distress.parquet")
r = ref.merge(dist[["ons", "first_efs_year", "first_s114"]], on="ons")
r["prior"], r["new"] = outcomes(r, 2023)
r["cluster"] = lab
t = r[~r.prior].groupby("cluster").new.agg(["size", "sum", "mean"]); print(t)
c = t["sum"].idxmax(); rest = t.drop(c)
table = [[t.loc[c, "sum"], t.loc[c, "size"] - t.loc[c, "sum"]], [rest["sum"].sum(), (rest["size"] - rest["sum"]).sum()]]
print("odds ratio %.2f, p = %.3f" % fisher_exact(table))
"""),
    md("""
**Pitfall: choosing k by the outcome.** It is tempting to try k = 2..10 and keep the one where distress concentrates
most. That turns the external test into a fitted model and its p-value into fiction. The project fixes k from internal
criteria and reports finer k only as exploration.

## Exercise
Compute the Calinski-Harabasz index from scratch, (between-cluster dispersion / (k-1)) / (within / (n-k)), and check it
against `calinski_harabasz_score`.
"""),
]

# ----------------------------------------------------------------------------- 03
L03 = [
    md("""
# 03. Beyond k-means: hierarchical clustering, Gaussian mixtures and density

k-means assumes round clusters of similar size and forces every point into one. The three alternatives below each relax
one assumption:
* **hierarchical clustering:** a whole tree instead of one k;
* **Gaussian mixtures:** soft membership and elliptical clusters;
* **density-based clustering (HDBSCAN):** any shape, and points allowed to be noise.
"""),
    SETUP,
    code("""
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
km = KMeans(3, n_init=200, random_state=0).fit_predict(Z)
"""),
    md("""
## Agglomerative clustering

Start with every council alone and repeatedly merge the closest pair of clusters. "Closest" is the **linkage**:
* **single:** nearest members (chains);
* **complete:** farthest members;
* **average:** mean distance;
* **Ward:** the merge that increases inertia least, which is k-means' objective built greedily.
"""),
    code("""
d = pdist(Z)
for method in ["single", "complete", "average", "ward"]:
    L = linkage(Z, method)
    lab = fcluster(L, 3, "maxclust")
    print(f"{method:9s} cophenetic r = {cophenet(L, d)[0]:.2f}   sizes {sorted(np.bincount(lab)[1:], reverse=True)}"
          f"   ARI vs k-means {adjusted_rand_score(km, lab):.2f}")
"""),
    md("""
The **cophenetic correlation** measures how faithfully the tree's merge heights preserve the original distances.
Average linkage has the highest, yet its 3-cluster cut is one giant group plus two singletons. A tree can describe
distances well and still be a poor way to make groups. Ward gives balanced groups and is the natural partner of k-means.
"""),
    code("""
L = linkage(Z, "ward")
fig, ax = plt.subplots(figsize=(11, 4))
dendrogram(L, truncate_mode="lastp", p=30, ax=ax, color_threshold=L[-3, 2])
ax.set_title("Ward dendrogram (last 30 merges); colour cut at 3 clusters", loc="left"); plt.show()
"""),
    md("""
## Gaussian mixture models by EM, from scratch

A GMM says each council was drawn from one of k Gaussians. EM alternates:
* **E-step:** responsibilities r_ij = P(cluster j | x_i);
* **M-step:** re-estimate weights, means and (here diagonal) variances weighted by r.

k-means is the limit of a spherical, equal-variance GMM with hard assignments.
"""),
    code("""
def gmm_diag(X, k, iters=300, seed=0):
    r_ = np.random.default_rng(seed); n, p = X.shape
    mu = X[r_.choice(n, k, replace=False)]; var = np.ones((k, p)); w = np.ones(k) / k; ll_old = -np.inf
    for _ in range(iters):
        logp = (-0.5 * (((X[:, None] - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(-1)) + np.log(w)
        m = logp.max(1, keepdims=True); ll = (m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum()
        R = np.exp(logp - m); R /= R.sum(1, keepdims=True)                                         # E-step
        Nk = R.sum(0); w = Nk / n; mu = (R.T @ X) / Nk[:, None]                                   # M-step
        var = (R.T @ X ** 2) / Nk[:, None] - mu ** 2 + 1e-6
        if ll - ll_old < 1e-6: break
        ll_old = ll
    n_par = k * 2 * p + (k - 1)
    return R, ll, -2 * ll + n_par * np.log(n)

for k in range(1, 6):
    R, ll, bic = min((gmm_diag(Z, k, seed=s) for s in range(10)), key=lambda t: t[2])
    print(f"k={k}  log-lik {ll:8.1f}  BIC {bic:8.1f}")
"""),
    md("""
BIC = -2 log L + (parameters) log n trades fit against complexity. Look at the jump between k = 3 and k = 4: the
from-scratch EM with 10 random starts finds a poor k = 3 solution (BIC about 4,700), while scikit-learn with k-means
initialisation and 20 starts reaches 4,134 at k = 3, its minimum (see `outputs/tables/selection_upper.csv`). **EM has
local optima just like k-means**; BIC comparisons are only as good as the optimiser behind each k. The GMM's own
3-cluster partition also differs from k-means (ARI about 0.1). With diagonal variances it can make a
cluster out of councils that are *more variable* on some indicator, rather than different on average. Two
reasonable models of the same data giving different groups is another sign of a continuum.

## Density: DBSCAN, HDBSCAN and the curse of dimensionality

Density methods call a region a cluster if points are packed more tightly than around it. In high dimensions,
distances between random points become nearly equal, so "dense" loses meaning:
"""),
    code("""
for p in [2, 5, 11, 50]:
    U = rng.normal(size=(150, p)); D = pdist(U)
    print(f"dim {p:2d}: (max - min) / min distance = {(D.max() - D.min()) / D.min():6.1f}")
"""),
    code("""
from sklearn.cluster import HDBSCAN
import umap
print("HDBSCAN on 11-d Z: labels", np.unique(HDBSCAN(min_cluster_size=8).fit(Z).labels_))
E = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, random_state=0).fit_transform(Z)
for m in [5, 10, 15]:
    l = HDBSCAN(min_cluster_size=m).fit(E).labels_
    print(f"HDBSCAN on 5-d UMAP, min_cluster_size {m}: {l.max()+1} clusters, {np.mean(l<0):.0%} noise")
"""),
    md("""
With 150 councils in 11 dimensions, HDBSCAN finds **no** dense region: every council is noise. A common
recipe is to reduce to a few UMAP dimensions first (`min_dist=0` keeps points packed). It then finds clusters, but how many
depends strongly on `min_cluster_size`, and UMAP itself has random seeds and tuning. Treat density clusters on small tabular
data with suspicion.

## Exercise
Fit `GaussianMixture(3, covariance_type="full")` and compare BIC with the diagonal model. With 11 dimensions and 150
points, how many parameters does a full covariance add per cluster?
"""),
]

# ----------------------------------------------------------------------------- 04
L04 = [
    md("""
# 04. Seeing, explaining and tracking clusters

Three questions follow any clustering:
* **What does it look like?** (dimensionality reduction)
* **Why is this council in that cluster?** (explanation)
* **How do memberships change over time?** (a frozen reference scale)
"""),
    SETUP,
    code("""
from sklearn.cluster import KMeans
km = KMeans(3, n_init=200, random_state=0).fit(Z); lab = km.labels_
"""),
    md("""
## PCA from the singular value decomposition

Centre the data, take the SVD X = U S V^T:
* the rows of V^T are the principal directions;
* S^2 / (n-1) are their variances.

PCA is linear and keeps global distances, so it is the honest first picture.
"""),
    code("""
Xc = Z - Z.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
var = S ** 2 / (len(Z) - 1); share = var / var.sum()
print("variance share, first 5:", np.round(share[:5], 3))
from sklearn.decomposition import PCA
print("sklearn:                 ", np.round(PCA().fit(Z).explained_variance_ratio_[:5], 3))
P = Xc @ Vt[:2].T
pd.DataFrame(Vt[:2].T, index=[LABELS[f] for f in FEATURES_UPPER], columns=["PC1", "PC2"]).round(2)
"""),
    md("""
## t-SNE and UMAP: good pictures, bad rulers

Both build a 2-d map that preserves *local* neighbourhoods. Distances *between* clusters, and cluster sizes, are not
meaningful in these maps, and the picture changes with `perplexity` / `n_neighbors` and the random seed.
"""),
    code("""
from sklearn.manifold import TSNE
import umap
maps = {"PCA": P,
        "t-SNE (perplexity 30)": TSNE(perplexity=30, random_state=0).fit_transform(Z),
        "UMAP (n_neighbors 15)": umap.UMAP(n_neighbors=15, random_state=0).fit_transform(Z),
        "UMAP (n_neighbors 50)": umap.UMAP(n_neighbors=50, random_state=0).fit_transform(Z)}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, (t, M) in zip(axes, maps.items()):
    ax.scatter(M[:, 0], M[:, 1], c=lab, cmap="viridis", s=14); ax.set_title(t, fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()
"""),
    code("""
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
for t, M in maps.items():
    print(f"{t:24s} rank correlation of pairwise distances with 11-d: {spearmanr(pdist(Z), pdist(M))[0]:.2f}")
"""),
    md("""
PCA keeps the most global structure. UMAP keeps less, but separates the archetypes more visibly. Use the embedding for
the picture, and the original space for every number.

## Explaining membership

1. **Centroid profiles:** the cluster means in standardised units (notebook 03 of the analysis). These are simple and global.
2. **A surrogate tree:** fit a shallow decision tree to predict the cluster from *raw* ratios. Its accuracy (fidelity)
   says how far the clusters can be expressed as simple rules.
3. **SHAP on a surrogate model:** per-council attributions, such as why Bradford counts as Running down reserves.
"""),
    code("""
from sklearn.tree import DecisionTreeClassifier
raw = ref[FEATURES_UPPER].fillna(ref[FEATURES_UPPER].median())
for depth in [1, 2, 3, 4, 6]:
    t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=8, random_state=0).fit(raw, lab)
    print(f"depth {depth}: fidelity {(t.predict(raw) == lab).mean():.0%}")
"""),
    code("""
import lightgbm as lgb, shap
Zdf = pd.DataFrame(Z, columns=FEATURES_UPPER)
gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=8, verbose=-1).fit(Zdf, lab)
sv = shap.TreeExplainer(gbm).shap_values(Zdf)
sv = np.moveaxis(sv, -1, 0) if not isinstance(sv, list) else np.stack(sv)
i = ref.index[ref.name == "Bradford"][0]; c = lab[i]
print(f"Bradford is in cluster {c}; top reasons:")
pd.Series(sv[c][i], index=[LABELS[f] for f in FEATURES_UPPER]).sort_values(key=abs, ascending=False).head(5).round(2)
"""),
    md("""
## Tracking over time: freeze the scale

To ask "did council X move archetype?", the preprocessing **and** the centroids must be frozen at the reference year.
Refitting every year re-centres the scale. When the whole sector drains its reserves, a refitted model still puts a third of
councils in each group, hiding the drift.
"""),
    code("""
from council_resilience.clustering import Prep
up = panel[(panel.tier == "upper") & panel.reserves_change_3y.notna()]
prep = Prep(FEATURES_UPPER).fit(ref)
frozen = {y: np.bincount(km.predict(prep.transform(g)), minlength=3) / len(g) for y, g in up.groupby("year")}
refit = {}
for y, g in up.groupby("year"):
    Zy = Prep(FEATURES_UPPER).fit_transform(g)
    refit[y] = np.sort(np.bincount(KMeans(3, n_init=50, random_state=0).fit_predict(Zy)) / len(g))
print("frozen 2022-23 scale (share in each 2022-23 cluster):"); print(pd.DataFrame(frozen, index=[f"cluster {i}" for i in range(3)]).round(2))
print("\\nrefitted every year (sorted shares):"); print(pd.DataFrame(refit).round(2))
"""),
    md("""
On the frozen scale, one cluster (Running down reserves) goes from almost empty in 2020-21 to two thirds of councils by
2024-25. Refitted each year, shares stay similar and the drift is invisible. This is concept drift for unsupervised models:
**decide whether you want "types relative to today's sector" (refit) or "types on a fixed ruler" (freeze)**. For
monitoring, freeze.

## Further reading
* Lloyd (1982), Least squares quantization in PCM, *IEEE Trans. Information Theory*.
* Arthur and Vassilvitskii (2007), k-means++: the advantages of careful seeding, *SODA*.
* Rousseeuw (1987), Silhouettes, *J. Computational and Applied Mathematics*.
* Tibshirani, Walther and Hastie (2001), Estimating the number of clusters via the gap statistic, *JRSS B*.
* Hennig (2007), Cluster-wise assessment of cluster stability, *Computational Statistics & Data Analysis*.
* Campello, Moulavi and Sander (2013), Density-based clustering based on hierarchical density estimates (HDBSCAN), *PAKDD*.
* McInnes, Healy and Melville (2018), UMAP, arXiv:1802.03426. Wattenberg et al. (2016), How to use t-SNE effectively, *Distill*.
"""),
]

ALL = {"01": ("01_kmeans_from_scratch_and_scaling.ipynb", L01), "02": ("02_choosing_k_and_validation.ipynb", L02),
       "03": ("03_hierarchical_gmm_density.ipynb", L03), "04": ("04_seeing_explaining_tracking.ipynb", L04)}

if __name__ == "__main__":
    for k in (sys.argv[1:] or ALL):
        name, cells = ALL[k]
        write_and_run(cells, LEARN / name)
