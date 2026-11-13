"""Turn the raw GOV.UK files into one council-year panel of financial-resilience indicators.

    PYTHONPATH=src python -m council_resilience.build

Outputs (data/processed/):
  panel.parquet      one row per council and financial year (2017-18 to latest), indicators + raw amounts
  distress.parquet   one row per council: Exceptional Financial Support (EFS) and section 114 history

All money is in GBP thousands, cash terms. Years are labelled by the year the financial year ends
(2023 = April 2022 to March 2023), as in MHCLG's files.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, PROC, REF = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/reference"

TIERS = {"Unitary Authority": "upper", "Met District": "upper", "London": "upper",
         "Shire County": "upper", "Shire District": "district"}
# Councils whose finances are not comparable with any other: the City of London (a tiny resident
# population with a large private estate) and the Isles of Scilly (2,000 residents).
EXCLUDE = {"E09000001", "E06000053"}

RO_COLS = {
    "RS_netrevexp_net_exp": "nre",              # net revenue expenditure (the scale denominator)
    "RS_totsx_net_exp": "service_net",          # net current expenditure on services
    "RS_asc_net_exp": "asc_net", "RS_csc_net_exp": "csc_net", "RS_edu_net_exp": "edu_net",
    "RS_hous_net_exp": "housing_net", "RS_trans_net_exp": "transport_net", "RS_env_net_exp": "env_net",
    "RS_cul_net_exp": "culture_net", "RS_plan_net_exp": "planning_net", "RS_cen_net_exp": "central_net",
    "RSX_totsx_tot_exp": "service_gross", "RSX_totsx_sfc": "sales_fees",
    "RS_resunall_end_cy": "res_unallocated", "RS_resoth_end_cy": "res_earmarked",
    "RS_resoth_adj_end_cy": "res_earmarked_adj",
    "RS_resdsgadj_end_cy": "dsg_adjustment", "RS_resdsg_end_cy": "dsg_reserve",
    "RS_appresunall_net_exp": "app_unallocated", "RS_appresoth_net_exp": "app_earmarked",
    "RS_intextpay_net_exp": "interest_paid", "RS_provprin_net_exp": "mrp", "RS_intinvinc_net_exp": "interest_received",
    "RS_ctrtot_net_exp": "council_tax", "RS_grantrsg_net_exp": "rsg", "RS_retainnndr_net_exp": "business_rates",
    "RS_caprecflex_net_exp": "cap_receipts_flex", "RS_adjexpcap_net_exp": "capitalised_by_direction",
    "RS_invprop_net_exp": "investment_property_income", "RS_colfunct_net_exp": "ct_collection_fund",
}

# Successor unitaries created in 2021-2023 inherit outcomes for their predecessor county, so that
# distress after reorganisation can be traced back to the pre-reorganisation finances.
SUCCESSORS = {
    "E06000063": "E10000006", "E06000064": "E10000006",   # Cumberland, Westmorland and Furness <- Cumbria CC
    "E06000065": "E10000023",                             # North Yorkshire <- North Yorkshire CC
    "E06000066": "E10000027",                             # Somerset <- Somerset CC
    "E06000061": "E10000021", "E06000062": "E10000021",   # North / West Northamptonshire <- Northamptonshire CC
    "E06000060": "E10000002",                             # Buckinghamshire <- Buckinghamshire CC
}


# ----------------------------------------------------------------------------- revenue outturn
def load_revenue_outturn() -> pd.DataFrame:
    f = RAW / "ro" / "revenue_outturn_time_series.csv"
    head = pd.read_csv(f, nrows=0).columns
    keep = ["year_ending", "ONS_code", "LA_name", "status", "LA_subclass"] + [c for c in RO_COLS if c in head]
    d = pd.read_csv(f, usecols=keep, low_memory=False)
    d = d[(d.status == "submitted") & d.LA_subclass.isin(TIERS) & ~d.ONS_code.isin(EXCLUDE)]
    d = d.rename(columns={"ONS_code": "ons", "LA_name": "name", "LA_subclass": "subclass", **RO_COLS})
    d["year"] = d.pop("year_ending") // 100
    d["tier"] = d.subclass.map(TIERS)
    d["name"] = d.name.str.strip()
    for c in RO_COLS.values():
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.drop(columns="status").reset_index(drop=True)


# ----------------------------------------------------------------------------- capital outturn (COR C)
def _cor_sheet(x: dict, key: str) -> pd.DataFrame:
    name = next(k for k in x if key in k.lower().replace(" ", "_") and "drop" not in k.lower())
    raw = x[name]
    hdr = next(i for i in range(12) if raw.iloc[i].astype(str).str.fullmatch("ONS Code").any())
    df = raw.iloc[hdr + 1:].copy()
    df.columns = raw.iloc[hdr].astype(str).str.strip()
    return df[df["ONS Code"].astype(str).str.match(r"E\d{8}$")]


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").replace({"[x]": np.nan, ":": np.nan, "-": np.nan,
                                                                       "[z]": np.nan}), errors="coerce")


def load_capital_outturn() -> pd.DataFrame:
    out = []
    for f in sorted((RAW / "cor_c").glob("cor_c_*")):
        year = int(re.search(r"(\d{4})", f.stem).group(1))
        x = pd.read_excel(f, sheet_name=None, header=None)
        b = _cor_sheet(x, "borrowing")
        c = _cor_sheet(x, "financing_requirement")

        def end(df, pat):
            cols = [k for k in df.columns if re.search(pat, k, re.I) and re.search(r"31 March", k)]
            assert len(cols) == 1, (f.name, pat, cols)
            return _num(df[cols[0]])

        r = pd.DataFrame({
            "ons": b["ONS Code"].values,
            "year": year,
            "gross_borrowing": end(b, r"^Gross borrowing").values,
            "gross_debt": end(b, r"^Gross (external )?debt").values,
            "investments": end(b, r"^Investments").values,
            "net_debt": end(b, r"^Net (external )?debt").values,
        })
        cfr = pd.DataFrame({"ons": c["ONS Code"].values,
                            "cfr": end(c, r"Capital Financing Requirement").values})
        out.append(r.merge(cfr, on="ons", how="left"))
    return pd.concat(out, ignore_index=True).drop_duplicates(["ons", "year"])


# ----------------------------------------------------------------------------- features
def _ratio(a, b):
    return np.where(b > 0, a / b, np.nan)


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["ons", "year"]).copy()
    nre = d.nre.where(d.nre > 0)
    earmarked = d.res_earmarked_adj.fillna(d.res_earmarked)
    d["usable_reserves"] = d.res_unallocated + earmarked
    # Dedicated Schools Grant: from 2022-23 deficits sit in a statutory override account; before that
    # they were netted in the DSG reserve line. A negative balance is an accumulated high-needs (SEND) deficit.
    dsg = d.dsg_adjustment.where(d.year >= 2023).fillna(0) + d.dsg_reserve.fillna(0).clip(upper=0)
    d["dsg_deficit"] = (-dsg).clip(lower=0)

    f = pd.DataFrame(index=d.index)
    f["reserves_ratio"] = _ratio(d.usable_reserves, nre)
    f["unallocated_ratio"] = _ratio(d.res_unallocated, nre)
    f["dsg_deficit_ratio"] = _ratio(d.dsg_deficit, nre)
    f["reserves_net_of_dsg"] = f.reserves_ratio - f.dsg_deficit_ratio
    f["reserve_drawdown"] = _ratio(-(d.app_unallocated.fillna(0) + d.app_earmarked.fillna(0)), nre)
    f["gross_debt_ratio"] = _ratio(d.gross_debt, nre)
    f["net_debt_ratio"] = _ratio(d.net_debt, nre)
    f["cfr_ratio"] = _ratio(d.cfr, nre)
    f["investments_ratio"] = _ratio(d.investments, nre)
    f["debt_service_ratio"] = _ratio(d.interest_paid.fillna(0) + d.mrp.fillna(0), nre)
    f["interest_ratio"] = _ratio(d.interest_paid, nre)
    f["council_tax_ratio"] = _ratio(d.council_tax, nre)
    f["sales_fees_ratio"] = _ratio(d.sales_fees, d.service_gross)
    f["social_care_share"] = _ratio(d.asc_net.fillna(0) + d.csc_net.fillna(0), d.service_net)
    f["adult_care_share"] = _ratio(d.asc_net, d.service_net)
    f["children_care_share"] = _ratio(d.csc_net, d.service_net)
    f["housing_share"] = _ratio(d.housing_net, d.service_net)
    f["flex_capital_ratio"] = _ratio(-(d.cap_receipts_flex.fillna(0) + d.capitalised_by_direction.fillna(0)), nre)
    f["commercial_income_ratio"] = _ratio(-d.investment_property_income, nre)
    f["log_nre"] = np.log(nre)
    d = pd.concat([d, f], axis=1)

    # three-year changes (the year t value minus the year t-3 value, same council)
    g = d.groupby("ons")
    for c in ["reserves_ratio", "net_debt_ratio", "dsg_deficit_ratio"]:
        lag = g[c].shift(3).where(g.year.shift(3) == d.year - 3)
        d[c.replace("_ratio", "") + "_change_3y"] = d[c] - lag
    sc = d.asc_net.fillna(0) + d.csc_net.fillna(0)
    lag = sc.groupby(d.ons).shift(3).where(g.year.shift(3) == d.year - 3)
    d["social_care_growth_3y"] = np.where(lag > 0, sc / lag - 1, np.nan)
    lag = d.nre.groupby(d.ons).shift(3).where(g.year.shift(3) == d.year - 3)
    d["nre_growth_3y"] = np.where(lag > 0, d.nre / lag - 1, np.nan)
    return d.reset_index(drop=True)


# ----------------------------------------------------------------------------- distress outcomes
def _norm(s: str) -> str:
    s = s.lower().replace("&", "and").replace(",", " ")
    s = re.sub(r"\b(ua|cc|bc|dc|mbc|council|city of|city|borough|metropolitan|county|the)\b", " ", s)
    return re.sub(r"[^a-z]+", "", s)


NAME_ALIASES = {"medwaytowns": "medway"}   # MHCLG spells some names differently across files


def parse_efs() -> pd.DataFrame:
    rows = []
    for f in sorted((RAW / "efs").glob("efs_*.json")):
        year = f.stem.split("_")[1]
        body = json.loads(f.read_text())["details"]["body"]
        for tr in re.findall(r"<tr>(.*?)</tr>", body, flags=re.S):
            cells = [html.unescape(re.sub(r"<[^>]+>", " ", c)).strip()
                     for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
            if len(cells) < 2 or cells[0].startswith("Local authority") or re.match(r"\d{4}-\d{2}", cells[0]):
                continue
            detail = re.sub(r"\s+", " ", cells[1])
            amounts = [float(a) for a in re.findall(r"£([\d.]+)m", detail)]
            rows.append({"efs_page": year, "council": cells[0], "detail": detail,
                         "withdrawn": "withdrew" in detail, "first_amount_m": amounts[0] if amounts else np.nan})
    return pd.DataFrame(rows)


def build_distress(panel: pd.DataFrame) -> pd.DataFrame:
    names = (panel.sort_values("year").drop_duplicates("ons", keep="last")[["ons", "name", "tier"]])
    names["key"] = names.name.map(_norm).replace(NAME_ALIASES)
    lookup = dict(zip(names.key, names.ons))
    efs = parse_efs()
    efs["key"] = efs.council.map(_norm)
    efs["ons"] = efs.key.map(lookup)
    unmatched = efs[efs.ons.isna()].council.unique().tolist()
    efs.to_csv(REF / "efs_decisions.csv", index=False)
    efs = efs.dropna(subset=["ons"])
    efs["page_year"] = efs.efs_page.str[:4].astype(int) + 1         # 2024-25 -> 2025 (year the FY ends)
    agreed = efs[~efs.withdrawn]

    s114 = pd.read_csv(REF / "s114_notices.csv", parse_dates=["date"])
    out = names[["ons", "name", "tier"]].copy()
    first_efs = agreed.groupby("ons").page_year.min()
    out["first_efs_year"] = out.ons.map(first_efs)
    out["efs_years"] = out.ons.map(agreed.groupby("ons").efs_page.apply(lambda s: ", ".join(sorted(set(s)))))
    out["efs_withdrawn"] = out.ons.isin(efs[efs.withdrawn].ons) & out.first_efs_year.isna()
    first114 = s114.groupby("ons").date.min()
    out["first_s114"] = out.ons.map(first114)
    # Predecessor counties take the earliest outcome of their successors (e.g. Cumbria CC <- Cumberland).
    for succ, pred in SUCCESSORS.items():
        if succ in out.ons.values and pred in out.ons.values:
            s = out.loc[out.ons == succ].iloc[0]
            p = out.ons == pred
            if pd.notna(s.first_efs_year):
                out.loc[p, "first_efs_year"] = np.nanmin([out.loc[p, "first_efs_year"].iloc[0], s.first_efs_year])
                out.loc[p, "efs_years"] = (out.loc[p, "efs_years"].fillna("") + f" (via {s['name']}: {s.efs_years})").str.strip()
    print("EFS rows not matched to a council (expected: police, combined authorities, City of London):", unmatched)
    return out.reset_index(drop=True)


def deprivation() -> pd.DataFrame:
    out = []
    for tier, f, code in [("upper", "imd2025_lad_upper_tier.xlsx", "Upper Tier Local Authority District code (2024)"),
                          ("district", "imd2025_lad_lower_tier.xlsx", "Local Authority District code (2024)")]:
        x = pd.read_excel(RAW / "imd" / f, sheet_name="IMD")
        x.columns = x.columns.str.strip()
        out.append(pd.DataFrame({"ons": x[code], "tier": tier, "imd_score": x["IMD - Average score"],
                                 "imd_share_most_deprived": x["IMD - Proportion of LSOAs in most deprived 10% nationally"]}))
    return pd.concat(out, ignore_index=True)


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    ro = load_revenue_outturn()
    cor = load_capital_outturn()
    d = ro.merge(cor, on=["ons", "year"], how="left")
    d = add_features(d)
    imd = deprivation()
    d = d.merge(imd, on=["ons", "tier"], how="left")
    d.to_parquet(PROC / "panel.parquet", index=False)
    dist = build_distress(d)
    dist.to_parquet(PROC / "distress.parquet", index=False)
    print(f"panel: {len(d):,} council-years, {d.ons.nunique()} councils, years {d.year.min()}-{d.year.max()}")
    print(d.groupby(["year", "tier"]).size().unstack())
    print("debt coverage:", d.groupby("year").gross_debt.apply(lambda s: s.notna().mean()).round(3).to_dict())
    print(f"councils with agreed EFS: {dist.first_efs_year.notna().sum()}, with s114: {dist.first_s114.notna().sum()}")


if __name__ == "__main__":
    main()
