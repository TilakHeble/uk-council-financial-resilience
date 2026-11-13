"""All clustering experiments. Writes tables to outputs/tables and models to outputs/models.

    PYTHONPATH=src python -m council_resilience.experiments          # about 6 minutes on 2 cores

Design
------
* Unit: English councils. Upper tier (unitary, metropolitan, London boroughs, counties: the councils
  responsible for social care) is the main analysis; shire districts are analysed separately because
  their responsibilities and balance sheets are not comparable.
* Reference year 2023 = financial year 2022-23 (outturn published autumn 2023), the last full year
  before the wave of Exceptional Financial Support (EFS) decisions from February 2024.
* Clusters are fitted on finances only. The EFS / section 114 history is never used to fit or choose
  anything; it is held back to test whether the archetypes found in 2022-23 anticipated later distress.
* A second, earlier test: fit on 2020-21 and look at distress from 2022-23 onwards.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

from council_resilience import clustering as C

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
PROC, T, MOD = ROOT / "data/processed", ROOT / "outputs/tables", ROOT / "outputs/models"
REF_YEAR, BACKTEST_YEAR = 2023, 2021
SEED = 0

NAMES_UPPER = {  # archetype names, assigned from centroid profiles by `name_clusters`
    "fragile": "Running down reserves",
    "leveraged": "Big balance sheet",
    "steady": "Low-debt, tax-funded",
}


def load():
    d = pd.read_parquet(PROC / "panel.parquet")
    x = pd.read_parquet(PROC / "distress.parquet")
    return d.merge(x.drop(columns=["name", "tier"]), on="ons", how="left")


def outcomes(df, ref_year):
    """prior = distress already known when the reference-year accounts were published;
    new = first EFS decision or s114 notice after that."""
    cut_efs = ref_year + 1          # EFS pages decided in Feb of year ref_year+1 cover FY ending ref_year+2
    cut_s114 = pd.Timestamp(f"{ref_year}-04-01")
    prior = (df.first_efs_year <= cut_efs) | (df.first_s114 < cut_s114)
    new = ~prior & ((df.first_efs_year > cut_efs) | (df.first_s114 >= cut_s114))
    return prior.fillna(False).astype(bool), new.fillna(False).astype(bool)


def name_clusters(prof: pd.DataFrame) -> dict:
    """Map k=3 k-means cluster ids to archetype keys from their standardised centroids."""
    fragility = -prof.reserves_ratio - prof.reserves_change_3y + prof.reserve_drawdown
    fragile = fragility.idxmax()
    rest = prof.drop(index=fragile)
    leveraged = (rest.net_debt_ratio + rest.debt_service_ratio).idxmax()
    steady = [c for c in prof.index if c not in (fragile, leveraged)][0]
    return {fragile: "fragile", leveraged: "leveraged", steady: "steady"}


def auc_ci(y, s, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    a = roc_auc_score(y, s)
    bs = []
    for _ in range(B):
        i = rng.choice(len(y), len(y))
        if y[i].min() != y[i].max():
            bs.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def rate_table(df, lab_col, names=None):
    rows = []
    m = ~df.prior
    for c, g in df.groupby(lab_col):
        gm = g[~g.prior]
        a, b = int(gm.new.sum()), len(gm) - int(gm.new.sum())
        rest = df[m & (df[lab_col] != c)]
        cc, dd = int(rest.new.sum()), len(rest) - int(rest.new.sum())
        orr, p = fisher_exact([[a, b], [cc, dd]])
        rows.append({"cluster": c, "archetype": (names or {}).get(c, str(c)), "councils": len(g),
                     "already_distressed": int(g.prior.sum()), "at_risk": len(gm), "new_distress": a,
                     "new_distress_rate": a / max(len(gm), 1), "rate_elsewhere": cc / max(cc + dd, 1),
                     "odds_ratio": orr, "fisher_p": p})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- upper tier
def upper(d):
    out = {}
    ref = d[(d.year == REF_YEAR) & (d.tier == "upper")].reset_index(drop=True)
    ref["prior"], ref["new"] = outcomes(ref, REF_YEAR)
    prep = C.Prep(C.FEATURES_UPPER).fit(ref)
    Z = prep.transform(ref)

    print("model selection (upper tier, 2022-23)")
    sel = C.selection_table(Z, B=100, gap_B=50)
    sel.to_csv(T / "selection_upper.csv", index=False)
    k = 3
    print(sel.round(3).to_string())

    km = KMeans(k, n_init=500, random_state=SEED).fit(Z)
    lab = km.labels_
    prof = C.profile(Z, lab, C.FEATURES_UPPER)
    key = name_clusters(prof)
    order = {"fragile": 0, "leveraged": 1, "steady": 2}
    remap = {c: order[key[c]] for c in key}
    lab = np.array([remap[c] for c in lab])
    km.cluster_centers_ = km.cluster_centers_[[next(c for c in remap if remap[c] == i) for i in range(k)]]
    names = {order[v]: NAMES_UPPER[v] for v in order}
    ref["cluster"] = lab
    ref["archetype"] = ref.cluster.map(names)
    dist = km.transform(Z)
    ref["dist_to_centre"] = dist[np.arange(len(Z)), lab]

    # other methods, aligned to k-means labels
    meth = {"kmeans": lab}
    for m in ["ward", "average", "gmm", "spectral"]:
        l, _ = C.fit_method(m, Z, k, SEED)
        meth[m] = C.align(lab, l)
        ref[f"cluster_{m}"] = meth[m]
    agree = pd.DataFrame([[adjusted_rand_score(meth[a], meth[b]) for b in meth] for a in meth], index=meth, columns=meth)
    agree.to_csv(T / "method_agreement_upper.csv")

    # embeddings
    pca = PCA(random_state=SEED).fit(Z)
    P = pca.transform(Z)
    ref["pc1"], ref["pc2"] = P[:, 0], P[:, 1]
    import umap
    emb = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=SEED).fit_transform(Z)
    ref["umap1"], ref["umap2"] = emb[:, 0], emb[:, 1]
    pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
                  "explained": pca.explained_variance_ratio_}).to_csv(T / "pca_variance_upper.csv", index=False)
    pd.DataFrame(pca.components_[:4].T, index=C.FEATURES_UPPER, columns=["PC1", "PC2", "PC3", "PC4"]).to_csv(T / "pca_loadings_upper.csv")

    # HDBSCAN: density clusters do not exist in 11 dimensions with 150 points; try in a 5-d UMAP space
    hd_rows = []
    hd_raw = HDBSCAN(min_cluster_size=8).fit(Z).labels_
    emb5 = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, random_state=SEED).fit_transform(Z)
    for mcs in [5, 8, 10, 15, 20]:
        hl = HDBSCAN(min_cluster_size=mcs).fit(emb5).labels_
        hd_rows.append({"space": "UMAP 5-d", "min_cluster_size": mcs, "clusters": int(hl.max() + 1),
                        "noise_share": float((hl < 0).mean()),
                        "ari_vs_kmeans": adjusted_rand_score(lab[hl >= 0], hl[hl >= 0]) if hl.max() >= 0 else np.nan})
    hd_rows.append({"space": "raw 11-d", "min_cluster_size": 8, "clusters": int(hd_raw.max() + 1),
                    "noise_share": float((hd_raw < 0).mean()), "ari_vs_kmeans": np.nan})
    pd.DataFrame(hd_rows).to_csv(T / "hdbscan_upper.csv", index=False)
    ref["hdbscan"] = HDBSCAN(min_cluster_size=10).fit(emb5).labels_

    # stability per cluster (Hennig bootstrap Jaccard, with clusters aligned to the archetype labels)
    jac_al = np.zeros(k)
    rng = np.random.default_rng(SEED)
    B = 200
    for b in range(B):
        idx = rng.choice(len(Z), len(Z))
        u = np.unique(idx)
        l, _ = C.fit_method("kmeans", Z[idx], k, b + 1)
        lu = pd.Series(l, index=idx).groupby(level=0).first().reindex(u).values
        for c in range(k):
            A = set(u[lab[u] == c])
            jac_al[c] += max(len(A & set(u[lu == j])) / len(A | set(u[lu == j])) for j in range(k)) / B
    stab = pd.DataFrame({"cluster": range(k), "archetype": [names[i] for i in range(k)], "bootstrap_jaccard": jac_al})
    stab.to_csv(T / "stability_upper.csv", index=False)

    # profiles: standardised centroids and medians in natural units
    prof = C.profile(Z, lab, C.FEATURES_UPPER)
    prof.index = [names[i] for i in prof.index]
    prof.to_csv(T / "profile_z_upper.csv")
    extra = ["gross_debt_ratio", "investments_ratio", "housing_share", "commercial_income_ratio", "flex_capital_ratio",
             "imd_score", "log_nre"]
    med = ref.groupby("archetype")[C.FEATURES_UPPER + extra].median().T
    med["England"] = ref[C.FEATURES_UPPER + extra].median()
    med.to_csv(T / "profile_median_upper.csv")
    ref.groupby("archetype").subclass.value_counts().unstack(fill_value=0).to_csv(T / "archetype_by_type_upper.csv")

    # ---- external validation
    rt = rate_table(ref, "cluster", names)
    rt.to_csv(T / "validation_upper.csv", index=False)
    print(rt.round(3).to_string())
    mrows = []
    for m in meth:
        r = rate_table(ref.assign(_c=meth[m]), "_c")
        f = r[r.cluster == 0].iloc[0]
        mrows.append({"method": m, "fragile_cluster_size": int(f.councils), "fragile_new_distress_rate": f.new_distress_rate,
                      "rate_elsewhere": f.rate_elsewhere, "odds_ratio": f.odds_ratio, "fisher_p": f.fisher_p,
                      "ari_vs_kmeans": adjusted_rand_score(lab, meth[m])})
    pd.DataFrame(mrows).to_csv(T / "validation_by_method_upper.csv", index=False)

    # continuous scores: how well does each rank later distress? (councils not already distressed)
    m = ~ref.prior.values
    y = ref.new.values[m]
    gmm = GaussianMixture(k, covariance_type="diag", n_init=50, random_state=SEED, means_init=km.cluster_centers_).fit(Z)
    post = gmm.predict_proba(Z)[:, 0]
    axis = km.cluster_centers_[0] - km.cluster_centers_[2]          # steady -> fragile direction
    frag_index = (Z - km.cluster_centers_[2]) @ axis / np.linalg.norm(axis) ** 2
    ref["fragility_index"] = frag_index
    ref["p_fragile_gmm"] = post
    iso = IsolationForest(n_estimators=1000, random_state=SEED).fit(Z)
    ref["anomaly"] = -iso.score_samples(Z)
    pc1 = P[:, 0] * (-np.sign(pca.components_[0][C.FEATURES_UPPER.index("reserves_ratio")]))
    scores = {
        "Fragility index (position between Low-debt and Running-down centres)": frag_index,
        "GMM probability of the Fragile archetype": post,
        "In the Fragile cluster (k-means, yes/no)": (lab == 0).astype(float),
        "First principal component (oriented to low reserves)": pc1,
        "Isolation-forest anomaly score": ref.anomaly.values,
        "Low usable reserves alone (CIPFA headline)": -ref.reserves_ratio.values,
        "High net debt alone": ref.net_debt_ratio.fillna(ref.net_debt_ratio.median()).values,
    }
    arows = []
    for nm, s in scores.items():
        a, lo, hi = auc_ci(y, np.asarray(s)[m])
        arows.append({"score": nm, "type": "unsupervised" if "alone" not in nm else "single ratio", "auc": a, "ci_low": lo, "ci_high": hi})
    # supervised ceiling: logistic regression on the same 11 features, cross-validated (uses the labels!)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=SEED)
    preds = np.zeros(m.sum())
    Zm = Z[m]
    for r, (tr, te) in enumerate(cv.split(Zm, y)):
        lr = LogisticRegression(C=0.3, max_iter=2000).fit(Zm[tr], y[tr])
        preds[te] += lr.predict_proba(Zm[te])[:, 1] / 20
    a, lo, hi = auc_ci(y, preds)
    arows.append({"score": "Logistic regression trained on the outcome (5-fold CV, ceiling)", "type": "supervised",
                  "auc": a, "ci_low": lo, "ci_high": hi})
    auc = pd.DataFrame(arows).sort_values("auc", ascending=False)
    auc.to_csv(T / "score_auc_upper.csv", index=False)
    print(auc.round(3).to_string())

    # top-decile hit rates of the fragility index
    q = pd.qcut(pd.Series(frag_index[m]).rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
    pd.DataFrame({"quintile": q, "new": y}).groupby("quintile").new.agg(["size", "sum", "mean"]).to_csv(
        T / "fragility_quintiles_upper.csv")

    # ---- explaining the clusters
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=SEED).fit(ref[C.FEATURES_UPPER].fillna(prep.med), lab)
    rules = export_text(tree, feature_names=[C.LABELS[f] for f in C.FEATURES_UPPER], decimals=2)
    (T / "surrogate_tree_upper.txt").write_text(
        f"Depth-3 tree reproducing the k-means archetypes from raw ratios. Agreement with k-means: "
        f"{(tree.predict(ref[C.FEATURES_UPPER].fillna(prep.med)) == lab).mean():.1%}\n"
        f"Classes: {', '.join(f'{i} = {names[i]}' for i in range(k))}\n\n{rules}")
    import lightgbm as lgb
    import shap
    gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=7, min_child_samples=8,
                             verbose=-1, random_state=SEED).fit(pd.DataFrame(Z, columns=C.FEATURES_UPPER), lab)
    sv = shap.TreeExplainer(gbm).shap_values(pd.DataFrame(Z, columns=C.FEATURES_UPPER))
    sv = np.stack(sv, axis=0) if isinstance(sv, list) else np.moveaxis(sv, -1, 0)
    imp = pd.DataFrame({names[c]: np.abs(sv[c][lab == c]).mean(0) for c in range(k)}, index=C.FEATURES_UPPER)
    imp.to_csv(T / "shap_by_archetype_upper.csv")
    np.save(T / "shap_values_upper.npy", sv)

    # ---- every year on the frozen 2022-23 scale: movements between archetypes
    allu = d[d.tier == "upper"].reset_index(drop=True)
    Za = prep.transform(allu)
    allu["cluster"] = km.predict(Za)
    allu["archetype"] = allu.cluster.map(names)
    allu["fragility_index"] = (Za - km.cluster_centers_[2]) @ axis / np.linalg.norm(axis) ** 2
    allu["complete_3y"] = allu.reserves_change_3y.notna()
    allu[["ons", "name", "subclass", "year", "cluster", "archetype", "fragility_index", "complete_3y"]].to_parquet(
        T / "archetypes_by_year_upper.parquet", index=False)
    share = allu[allu.complete_3y].groupby("year").archetype.value_counts(normalize=True).unstack().fillna(0)
    share.to_csv(T / "archetype_share_by_year_upper.csv")
    p = allu.pivot_table(index="ons", columns="year", values="archetype", aggfunc="first")
    last = max(c for c in p.columns if p[c].notna().sum() > 100)
    trans = pd.crosstab(p[REF_YEAR], p[last], rownames=[f"FY ending {REF_YEAR}"], colnames=[f"FY ending {last}"])
    trans.to_csv(T / "transitions_upper.csv")

    # ---- watchlist: latest year, councils in the Fragile archetype or on the fragile side, without EFS so far
    lat = allu[allu.year == last].copy()
    lat["ever_efs_or_s114"] = lat.first_efs_year.notna() | lat.first_s114.notna()
    keep = ["ons", "name", "subclass", "year", "archetype", "fragility_index", "reserves_ratio", "unallocated_ratio",
            "net_debt_ratio", "debt_service_ratio", "dsg_deficit_ratio", "social_care_growth_3y", "reserve_drawdown",
            "first_efs_year", "efs_years", "first_s114", "ever_efs_or_s114"]
    lat.sort_values("fragility_index", ascending=False)[keep].to_csv(T / "latest_year_upper.csv", index=False)
    meta = {"reference_year": REF_YEAR, "latest_year": int(last), "k": k, "names": names,
            "n_reference": len(ref), "n_prior": int(ref.prior.sum()), "n_new": int(ref.new.sum())}

    ref.drop(columns=[c for c in ref.columns if c.startswith("RS")], errors="ignore").to_parquet(
        T / "reference_upper.parquet", index=False)
    joblib.dump({"prep": prep, "kmeans": km, "gmm": gmm, "axis": axis, "names": names, "features": C.FEATURES_UPPER},
                MOD / "upper_tier_archetypes.joblib")
    out["meta"] = meta
    return out


# ----------------------------------------------------------------------------- back-test
def backtest(d):
    """Same pipeline fitted on FY 2020-21, scored against distress first seen from 2022-23 onwards."""
    ref = d[(d.year == BACKTEST_YEAR) & (d.tier == "upper")].reset_index(drop=True)
    ref["prior"], ref["new"] = outcomes(ref, BACKTEST_YEAR)
    prep = C.Prep(C.FEATURES_UPPER).fit(ref)
    Z = prep.transform(ref)
    sel = C.selection_table(Z, ks=range(2, 7), B=50, gap_B=30)
    sel.to_csv(T / "selection_backtest.csv", index=False)
    km = KMeans(3, n_init=500, random_state=SEED).fit(Z)
    prof = C.profile(Z, km.labels_, C.FEATURES_UPPER)
    key = name_clusters(prof)
    order = {"fragile": 0, "leveraged": 1, "steady": 2}
    lab = np.array([order[key[c]] for c in km.labels_])
    names = {order[v]: NAMES_UPPER[v] for v in order}
    ref["cluster"] = lab
    rt = rate_table(ref, "cluster", names)
    rt.to_csv(T / "validation_backtest.csv", index=False)
    cen = np.vstack([km.cluster_centers_[next(c for c in key if key[c] == v)] for v in ["fragile", "leveraged", "steady"]])
    axis = cen[0] - cen[2]
    fi = (Z - cen[2]) @ axis / np.linalg.norm(axis) ** 2
    m = ~ref.prior.values
    a, lo, hi = auc_ci(ref.new.values[m], fi[m])
    a2, lo2, hi2 = auc_ci(ref.new.values[m], -ref.reserves_ratio.values[m])
    pd.DataFrame([{"score": "Fragility index", "auc": a, "ci_low": lo, "ci_high": hi},
                  {"score": "Low usable reserves alone", "auc": a2, "ci_low": lo2, "ci_high": hi2}]).to_csv(
        T / "score_auc_backtest.csv", index=False)
    # agreement with the 2022-23 archetypes for councils present in both years
    frozen = joblib.load(MOD / "upper_tier_archetypes.joblib")
    lab23 = frozen["kmeans"].predict(frozen["prep"].transform(ref))
    pd.DataFrame([{"ari_backtest_vs_2023_model_on_2021_data": adjusted_rand_score(lab, lab23)}]).to_csv(
        T / "backtest_agreement.csv", index=False)
    pd.DataFrame(C.profile(Z, lab, C.FEATURES_UPPER).rename(index=names)).to_csv(T / "profile_z_backtest.csv")
    print("back-test"); print(rt.round(3).to_string())


# ----------------------------------------------------------------------------- robustness
def robustness(d):
    ref = d[(d.year == REF_YEAR) & (d.tier == "upper")].reset_index(drop=True)
    ref["prior"], ref["new"] = outcomes(ref, REF_YEAR)
    base = joblib.load(MOD / "upper_tier_archetypes.joblib")
    lab0 = base["kmeans"].predict(base["prep"].transform(ref))
    rows = []

    def run(label, feats, scaler="power", k=3, seed=SEED):
        X = ref[feats].astype(float)
        if scaler == "power":
            Z = C.Prep(feats).fit_transform(ref)
        else:
            Xf = X.fillna(X.median())
            if scaler == "standard":
                Z = ((Xf - Xf.mean()) / Xf.std()).values
            elif scaler == "robust":
                Z = ((Xf - Xf.median()) / (Xf.quantile(.75) - Xf.quantile(.25))).clip(-10, 10).values
            elif scaler == "rank":
                Z = ((Xf.rank(pct=True) - 0.5) * np.sqrt(12)).values
        km = KMeans(k, n_init=200, random_state=seed).fit(Z)
        prof = C.profile(Z, km.labels_, feats)
        try:
            key = name_clusters(prof) if k == 3 else None
        except AttributeError:      # an indicator used for naming was dropped: align to the main labels instead
            key = None
        if key is None:
            lab = C.align(lab0, km.labels_)
        else:
            lab = np.array([{"fragile": 0, "leveraged": 1, "steady": 2}[key[c]] for c in km.labels_])
        r = rate_table(ref.assign(_c=lab), "_c")
        worst = r.sort_values("new_distress_rate").iloc[-1]
        f = r[r.cluster == 0].iloc[0]
        rows.append({"variant": label, "ari_vs_main": adjusted_rand_score(lab0, lab),
                     "fragile_size": int(f.councils), "fragile_rate": f.new_distress_rate,
                     "highest_rate_cluster_rate": worst.new_distress_rate, "lowest_rate": r.new_distress_rate.min()})

    F = C.FEATURES_UPPER
    run("Main: 11 indicators, Yeo-Johnson", F)
    for s in ["standard", "robust", "rank"]:
        run(f"Scaling: {s}", F, scaler=s)
    for f in F:
        run(f"Drop {C.LABELS[f]}", [x for x in F if x != f])
    run("Add gross debt and investments", F + ["gross_debt_ratio", "investments_ratio"])
    run("Add housing share", F + ["housing_share"])
    for s in [1, 2, 3]:
        run(f"Seed {s}", F, seed=s)
    for k in [4, 5, 6]:
        run(f"k = {k} (exploratory)", F, k=k)
    pd.DataFrame(rows).to_csv(T / "robustness_upper.csv", index=False)


# ----------------------------------------------------------------------------- districts
# District clusters are ordered from most to least indebted; names were given after inspecting the
# centroids (outputs/tables/profile_median_district.csv) and are checked by tests/test_core.py.
NAMES_DISTRICT = {0: "Property investors", 1: "Indebted", 2: "Thin reserves, little debt", 3: "Cash-rich, debt-free"}


def districts(d):
    ref = d[(d.year == REF_YEAR) & (d.tier == "district")].reset_index(drop=True)
    ref["prior"], ref["new"] = outcomes(ref, REF_YEAR)
    prep = C.Prep(C.FEATURES_DISTRICT).fit(ref)
    Z = prep.transform(ref)
    sel = C.selection_table(Z, ks=range(2, 8), B=60, gap_B=30)
    sel.to_csv(T / "selection_district.csv", index=False)
    print("districts"); print(sel.round(3).to_string())
    stab = sel.set_index("k")
    # most stable k among 3..6 by mean bootstrap Jaccard (ties -> smaller k)
    k = int(stab.loc[3:6, "mean_cluster_jaccard"].idxmax())
    km = KMeans(k, n_init=500, random_state=SEED).fit(Z)
    lab = km.labels_
    prof = C.profile(Z, lab, C.FEATURES_DISTRICT)
    # order clusters from most to least indebted
    order = (prof.net_debt_ratio + prof.debt_service_ratio).sort_values(ascending=False).index.tolist()
    lab = np.array([order.index(c) for c in lab])
    km.cluster_centers_ = km.cluster_centers_[order]
    prof = C.profile(Z, lab, C.FEATURES_DISTRICT)
    ref["cluster"] = lab
    names = NAMES_DISTRICT if k == 4 else {i: f"Group {i + 1}" for i in range(k)}
    ref["archetype"] = ref.cluster.map(names)
    import umap
    emb = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=SEED).fit_transform(Z)
    ref["umap1"], ref["umap2"] = emb[:, 0], emb[:, 1]
    emb5 = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, random_state=SEED).fit_transform(Z)
    ref["hdbscan"] = HDBSCAN(min_cluster_size=10).fit(emb5).labels_
    iso = IsolationForest(n_estimators=1000, random_state=SEED).fit(Z)
    ref["anomaly"] = -iso.score_samples(Z)
    prof.rename(index=names).to_csv(T / "profile_z_district.csv")
    med = ref.groupby("archetype")[C.FEATURES_DISTRICT + ["gross_debt_ratio", "commercial_income_ratio", "imd_score"]].median().T
    med["All districts"] = ref[C.FEATURES_DISTRICT + ["gross_debt_ratio", "commercial_income_ratio", "imd_score"]].median()
    med.to_csv(T / "profile_median_district.csv")
    rate_table(ref, "cluster", names).to_csv(T / "validation_district.csv", index=False)
    keep = ["ons", "name", "cluster", "archetype", "umap1", "umap2", "hdbscan", "anomaly", "prior", "new", "efs_years", "first_s114"] + \
        C.FEATURES_DISTRICT + ["gross_debt_ratio", "commercial_income_ratio"]
    ref[keep].to_parquet(T / "reference_district.parquet", index=False)
    joblib.dump({"prep": prep, "kmeans": km, "names": names, "features": C.FEATURES_DISTRICT}, MOD / "district_archetypes.joblib")
    return {"k_district": k, "names_district": names}


def main():
    T.mkdir(parents=True, exist_ok=True)
    MOD.mkdir(parents=True, exist_ok=True)
    d = load()
    out = upper(d)
    backtest(d)
    robustness(d)
    out["meta"].update(districts(d))
    (T / "meta.json").write_text(json.dumps(out["meta"], indent=2, default=str))


if __name__ == "__main__":
    main()
