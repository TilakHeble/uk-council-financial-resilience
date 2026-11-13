# Learn: clustering from first principles to advanced practice

Four notebooks on unsupervised learning, using this project's data: the 150 upper-tier councils' financial indicators
for 2022-23. Each builds the core algorithm from scratch in NumPy and checks it against scikit-learn. Each then shows
what goes wrong on real, skewed, continuous data.

| # | Notebook | What you learn |
|---|---|---|
| 1 | [k-means from scratch, and scaling](01_kmeans_from_scratch_and_scaling.ipynb) | Lloyd's algorithm and k-means++ in 20 lines; local minima across 100 restarts; why raw ratios give a debt split and z-scores give a one-council cluster, and how winsorising plus Yeo-Johnson fixes it |
| 2 | [Choosing k and validation](02_choosing_k_and_validation.ipynb) | Silhouette from scratch, and what 0.13 means; the gap statistic, including the case where k = 1 wins; Hennig bootstrap stability; ARI and Fisher's test for external validation; why choosing k by the outcome invalidates the test |
| 3 | [Hierarchical, Gaussian mixtures, density](03_hierarchical_gmm_density.ipynb) | Single, complete, average and Ward linkage, the cophenetic correlation and dendrograms; EM for a diagonal GMM from scratch, BIC and local optima; the curse of dimensionality; HDBSCAN in raw space and on UMAP |
| 4 | [Seeing, explaining, tracking](04_seeing_explaining_tracking.ipynb) | PCA by SVD; t-SNE and UMAP versus PCA (how much of the distance structure each keeps); surrogate-tree fidelity; SHAP for one council; frozen against refitted scales over time (concept drift for unsupervised models) |

Run them from this folder after `python -m council_resilience.build` has created `data/processed/panel.parquet`. Each
takes under a minute.

**Further reading**
* Hastie, Tibshirani and Friedman (2009), *The Elements of Statistical Learning*, chapter 14.
* Lloyd (1982), Least squares quantization in PCM, *IEEE Trans. Information Theory*. Arthur and Vassilvitskii (2007), k-means++, *SODA*.
* Rousseeuw (1987), Silhouettes, *J. Computational and Applied Mathematics*.
* Tibshirani, Walther and Hastie (2001), Estimating the number of clusters via the gap statistic, *JRSS B*.
* Hennig (2007), Cluster-wise assessment of cluster stability, *Computational Statistics & Data Analysis*.
* Campello, Moulavi and Sander (2013), HDBSCAN, *PAKDD*. McInnes, Healy and Melville (2018), UMAP, arXiv:1802.03426.
* Wattenberg, Viégas and Johnson (2016), How to use t-SNE effectively, *Distill*.
