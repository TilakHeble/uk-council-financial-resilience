"""Preprocessing, clustering methods, model-selection criteria and stability for council finances."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer

# Indicators chosen in advance from CIPFA's Financial Resilience Index (reserves level, change and
# sustainability; debt and interest; social care ratio; council tax and fees self-reliance; growth in
# demand) plus the high-needs DSG deficit. They were never tuned against the distress outcomes.
FEATURES_UPPER = [
    "reserves_ratio", "unallocated_ratio", "reserves_change_3y", "reserve_drawdown", "dsg_deficit_ratio",
    "net_debt_ratio", "debt_service_ratio", "social_care_share", "social_care_growth_3y",
    "council_tax_ratio", "sales_fees_ratio",
]
# Shire districts have no social care or schools, and housing and commercial property matter more.
FEATURES_DISTRICT = [
    "reserves_ratio", "unallocated_ratio", "reserves_change_3y", "reserve_drawdown",
    "net_debt_ratio", "debt_service_ratio", "investments_ratio", "council_tax_ratio",
    "sales_fees_ratio", "housing_share", "nre_growth_3y",
]
LABELS = {
    "reserves_ratio": "Usable reserves / net revenue spend", "unallocated_ratio": "Unallocated reserves / spend",
    "reserves_change_3y": "Change in reserves ratio, 3 years", "reserve_drawdown": "Reserves used this year / spend",
    "dsg_deficit_ratio": "Schools (SEND) deficit / spend", "net_debt_ratio": "Net debt / spend",
    "gross_debt_ratio": "Gross debt / spend", "debt_service_ratio": "Interest + debt repayment / spend",
    "social_care_share": "Social care share of service spend", "social_care_growth_3y": "Social care spend growth, 3 years",
    "council_tax_ratio": "Council tax / spend", "sales_fees_ratio": "Fees and charges / gross spend",
    "investments_ratio": "Investments / spend", "housing_share": "Housing share of service spend",
    "nre_growth_3y": "Net spend growth, 3 years", "commercial_income_ratio": "Investment property income / spend",
    "flex_capital_ratio": "Capital receipts used for revenue / spend",
}


@dataclass
class Prep:
    """Median impute -> winsorise at the 1st/99th percentile -> Yeo-Johnson -> standardise.

    Fitted once on a reference year and then frozen, so later years are placed on the same scale
    (needed to track councils moving between clusters)."""
    features: list
    lo: pd.Series = None
    hi: pd.Series = None
    med: pd.Series = None
    pt: PowerTransformer = None

    def fit(self, df):
        X = df[self.features].astype(float)
        self.med = X.median()
        X = X.fillna(self.med)
        self.lo, self.hi = X.quantile(0.01), X.quantile(0.99)
        self.pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(X.clip(self.lo, self.hi, axis=1))
        return self

    def transform(self, df):
        X = df[self.features].astype(float).fillna(self.med).clip(self.lo, self.hi, axis=1)
        return np.clip(self.pt.transform(X), -4, 4)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


def fit_method(name, Z, k, seed=0):
    if name == "kmeans":
        m = KMeans(k, n_init=200, random_state=seed).fit(Z)
        return m.labels_, m
    if name == "ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(Z), None
    if name == "average":
        return AgglomerativeClustering(k, linkage="average").fit_predict(Z), None
    if name == "gmm":
        m = GaussianMixture(k, covariance_type="diag", n_init=20, random_state=seed).fit(Z)
        return m.predict(Z), m
    if name == "spectral":
        m = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10, random_state=seed,
                               assign_labels="cluster_qr").fit(Z)
        return m.labels_, None
    raise ValueError(name)


def gap_statistic(Z, k, B=50, seed=0):
    """Tibshirani, Walther & Hastie (2001) gap, with reference data drawn uniformly in the PCA-aligned box."""
    rng = np.random.default_rng(seed)
    Zc = Z - Z.mean(0)
    _, _, vt = np.linalg.svd(Zc, full_matrices=False)
    Zp = Zc @ vt.T
    lo, hi = Zp.min(0), Zp.max(0)
    w = np.log(KMeans(k, n_init=20, random_state=seed).fit(Z).inertia_)
    ref = []
    for b in range(B):
        R = rng.uniform(lo, hi, size=Zp.shape) @ vt
        ref.append(np.log(KMeans(k, n_init=5, random_state=b).fit(R).inertia_))
    ref = np.array(ref)
    return ref.mean() - w, ref.std() * np.sqrt(1 + 1 / B)


def bootstrap_stability(Z, k, method="kmeans", B=100, seed=0):
    """Hennig (2007) cluster-wise Jaccard stability, plus the mean ARI between the full-data partition and
    each bootstrap partition (on the resampled points)."""
    rng = np.random.default_rng(seed)
    base, _ = fit_method(method, Z, k, seed)
    n = len(Z)
    jac = np.zeros((B, k))
    aris = []
    for b in range(B):
        idx = rng.choice(n, n, replace=True)
        uniq = np.unique(idx)
        lab, m = fit_method(method, Z[idx], k, seed + b + 1)
        # labels for the unique resampled points
        lab_u = pd.Series(lab, index=idx).groupby(level=0).first().reindex(uniq).values
        aris.append(adjusted_rand_score(base[uniq], lab_u))
        for c in range(k):
            A = set(uniq[base[uniq] == c])
            if not A:
                continue
            jac[b, c] = max(len(A & set(uniq[lab_u == j])) / len(A | set(uniq[lab_u == j])) for j in range(k))
    return jac.mean(0), float(np.mean(aris))


def selection_table(Z, ks=range(2, 9), B=100, gap_B=50):
    rows = []
    for k in ks:
        lab, km = fit_method("kmeans", Z, k)
        gap, gap_se = gap_statistic(Z, k, B=gap_B)
        jac, ari = bootstrap_stability(Z, k, B=B)
        ward, _ = fit_method("ward", Z, k)
        bics = {ct: GaussianMixture(k, covariance_type=ct, n_init=10, random_state=0).fit(Z).bic(Z)
                for ct in ["diag", "full"]}
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, lab),
                     "calinski_harabasz": calinski_harabasz_score(Z, lab), "davies_bouldin": davies_bouldin_score(Z, lab),
                     "gap": gap, "gap_se": gap_se, "bic_gmm_diag": bics["diag"], "bic_gmm_full": bics["full"],
                     "bootstrap_ari": ari, "min_cluster_jaccard": jac.min(), "mean_cluster_jaccard": jac.mean(),
                     "ari_kmeans_vs_ward": adjusted_rand_score(lab, ward), "smallest_cluster": np.bincount(lab).min()})
    t = pd.DataFrame(rows)
    # Tibshirani's rule: smallest k with gap(k) >= gap(k+1) - se(k+1)
    ok = [t.k[i] for i in range(len(t) - 1) if t.gap[i] >= t.gap[i + 1] - t.gap_se[i + 1]]
    t["gap_rule_choice"] = t.k == (ok[0] if ok else t.k.iloc[-1])
    return t


def align(ref, lab):
    """Relabel `lab` to best match `ref` (Hungarian algorithm on the contingency table)."""
    k = max(ref.max(), lab.max()) + 1
    C = np.zeros((k, k))
    for a, b in zip(ref, lab):
        C[a, b] += 1
    r, c = linear_sum_assignment(-C)
    m = dict(zip(c, r))
    return np.array([m.get(x, x) for x in lab])


def profile(Z, lab, features):
    return pd.DataFrame(Z, columns=features).groupby(lab).mean()
