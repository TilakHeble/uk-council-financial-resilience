from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from council_resilience import build, clustering as C
from council_resilience.experiments import name_clusters, outcomes

ROOT = Path(__file__).resolve().parents[1]


def blobs(k=3, n=150, seed=0):
    X, y = make_blobs(n_samples=n, centers=k, n_features=5, cluster_std=0.6, random_state=seed)
    return X, y


def test_name_normaliser_matches_mhclg_spellings():
    assert build._norm("Windsor & Maidenhead UA") == build._norm("Windsor and Maidenhead")
    assert build._norm("Bournemouth, Christchurch and Poole UA") == build._norm("Bournemouth, Christchurch and Poole")
    assert build._norm("Stoke-on-Trent UA") == build._norm("Stoke-on-Trent")
    assert build._norm("Kent CC") == build._norm("Kent")
    assert build._norm("Woking BC") == build._norm("Woking")


def test_features_on_toy_council():
    d = pd.DataFrame({"ons": ["E1"] * 4, "year": [2020, 2021, 2022, 2023], "tier": "upper",
                      "nre": [100.0] * 4, "service_net": [90.0] * 4, "service_gross": [200.0] * 4,
                      "res_unallocated": [10.0, 10, 10, 5], "res_earmarked": [30.0, 30, 30, 15],
                      "res_earmarked_adj": [np.nan] * 4, "dsg_adjustment": [0, 0, 0, -20.0], "dsg_reserve": [0.0] * 4,
                      "app_unallocated": [0, 0, 0, -5.0], "app_earmarked": [0, 0, 0, -15.0],
                      "gross_debt": [200.0] * 4, "net_debt": [150.0] * 4, "cfr": [250.0] * 4, "investments": [50.0] * 4,
                      "interest_paid": [8.0] * 4, "mrp": [4.0] * 4, "council_tax": [60.0] * 4, "sales_fees": [20.0] * 4,
                      "asc_net": [30.0, 30, 30, 36], "csc_net": [20.0, 20, 20, 24], "housing_net": [2.0] * 4,
                      "cap_receipts_flex": [0.0] * 4, "capitalised_by_direction": [0.0] * 4,
                      "investment_property_income": [0.0] * 4})
    f = build.add_features(d).set_index("year")
    assert f.loc[2023, "reserves_ratio"] == pytest.approx(0.20)
    assert f.loc[2023, "dsg_deficit_ratio"] == pytest.approx(0.20)
    assert f.loc[2023, "reserve_drawdown"] == pytest.approx(0.20)
    assert f.loc[2023, "reserves_change_3y"] == pytest.approx(-0.20)
    assert f.loc[2023, "social_care_growth_3y"] == pytest.approx(0.20)
    assert f.loc[2023, "debt_service_ratio"] == pytest.approx(0.12)
    assert np.isnan(f.loc[2022, "reserves_change_3y"])          # no t-3 year available


def test_prep_is_frozen_and_finite():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.lognormal(size=(200, 3)), columns=["a", "b", "c"])
    df.iloc[0, 0] = np.nan
    p = C.Prep(["a", "b", "c"]).fit(df)
    Z = p.transform(df)
    assert np.isfinite(Z).all() and Z.shape == (200, 3)
    assert abs(Z.mean()) < 0.1
    shifted = p.transform(df * 3)                                 # later year on the same scale: means move
    assert shifted.mean() > Z.mean()


def test_align_recovers_permutation():
    ref = np.array([0, 0, 1, 1, 2, 2])
    assert (C.align(ref, np.array([2, 2, 0, 0, 1, 1])) == ref).all()


def test_stability_and_gap_on_clear_blobs():
    X, _ = blobs()
    jac, ari = C.bootstrap_stability(X, 3, B=10)
    assert jac.min() > 0.9 and ari > 0.9
    gaps = [C.gap_statistic(X, k, B=10)[0] for k in (2, 3, 4)]
    assert gaps[1] > gaps[0]


def test_name_clusters_on_toy_profile():
    prof = pd.DataFrame({"reserves_ratio": [-1, 1, 0.2], "reserves_change_3y": [-1, 0.8, 0.3],
                         "reserve_drawdown": [1, -0.4, -0.7], "net_debt_ratio": [0.2, 0.6, -0.7],
                         "debt_service_ratio": [0, 1.2, -0.7]})
    assert name_clusters(prof) == {0: "fragile", 1: "leveraged", 2: "steady"}


def test_outcome_windows():
    df = pd.DataFrame({"first_efs_year": [2021, 2025, np.nan, np.nan, 2024],
                       "first_s114": pd.to_datetime([None, None, "2023-09-05", "2022-12-19", None])})
    prior, new = outcomes(df, 2023)
    assert prior.tolist() == [True, False, False, True, True]
    assert new.tolist() == [False, True, True, False, False]


@pytest.mark.skipif(not (ROOT / "outputs/tables/reference_upper.parquet").exists(), reason="run experiments first")
def test_saved_archetypes_are_consistent():
    r = pd.read_parquet(ROOT / "outputs/tables/reference_upper.parquet")
    assert r.archetype.nunique() == 3 and len(r) == 150
    med = r.groupby("archetype")[["reserves_ratio", "net_debt_ratio", "council_tax_ratio"]].median()
    assert med.reserves_ratio.idxmin() == "Running down reserves"
    assert med.net_debt_ratio.idxmax() == "Big balance sheet"
    assert med.council_tax_ratio.idxmax() == "Low-debt, tax-funded"
    d = pd.read_parquet(ROOT / "outputs/tables/reference_district.parquet")
    dm = d.groupby("archetype")[["net_debt_ratio", "reserves_ratio"]].median()
    assert dm.net_debt_ratio.idxmax() == "Property investors"
    assert dm.net_debt_ratio.idxmin() == "Cash-rich, debt-free"
    assert dm.reserves_ratio.idxmin() == "Thin reserves, little debt"
