"""Council financial resilience dashboard.

Reads precomputed tables in outputs/tables and the processed panel; places any council-year on the frozen
2022-23 archetype scale with the saved model (no training at runtime).
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from council_resilience.clustering import FEATURES_UPPER, LABELS  # noqa: E402,F401  (Prep is needed to unpickle)

T, MOD, PROC = ROOT / "outputs/tables", ROOT / "outputs/models", ROOT / "data/processed"
COL = {"Running down reserves": "#eb6834", "Big balance sheet": "#2a78d6", "Low-debt, tax-funded": "#1baf7a"}
DCOL = {"Indebted": "#eb6834", "Property investors": "#2a78d6", "Thin reserves, little debt": "#1baf7a",
        "Cash-rich, debt-free": "#b4b2a9"}
PCT = {"reserves_ratio", "unallocated_ratio", "reserves_change_3y", "reserve_drawdown", "dsg_deficit_ratio",
       "debt_service_ratio", "social_care_share", "social_care_growth_3y", "council_tax_ratio", "sales_fees_ratio"}

st.set_page_config(page_title="Council financial resilience", page_icon="🏛️", layout="wide")


@st.cache_data
def tables():
    r = pd.read_parquet(T / "reference_upper.parquet")
    by_year = pd.read_parquet(T / "archetypes_by_year_upper.parquet")
    panel = pd.read_parquet(PROC / "panel.parquet")
    dist = pd.read_parquet(PROC / "distress.parquet")
    return r, by_year, panel, dist


@st.cache_resource
def model():
    return joblib.load(MOD / "upper_tier_archetypes.joblib")


def csv(name, **kw):
    return pd.read_csv(T / name, **kw)


def fmt(f, v):
    if pd.isna(v):
        return "–"
    return f"{v:.0%}" if f in PCT else f"{v:.2f}"


def fy(y):
    return f"{y - 1}-{str(y)[2:]}"


ref, by_year, panel, dist = tables()
meta = json.loads((T / "meta.json").read_text())
m = model()

st.title("Which councils are heading for financial trouble?")
st.caption("Clustering England's councils into financial-resilience archetypes from their published accounts, "
           "then testing the archetypes against the Exceptional Financial Support and section 114 decisions that followed. "
           "Data: MHCLG Revenue and Capital Outturn returns, EFS decisions, English Indices of Deprivation 2025 (OGL v3.0).")

tabs = st.tabs(["Overview", "Council explorer", "Watchlist", "Archetypes", "Did they see it coming?", "Shire districts"])

# ----------------------------------------------------------------------------- overview
with tabs[0]:
    v = csv("validation_upper.csv").set_index("archetype")
    q = csv("fragility_quintiles_upper.csv")
    a = csv("score_auc_upper.csv")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Upper-tier councils clustered (2022-23)", meta["n_reference"])
    c2.metric("Later needed a bailout or s114", f"{meta['n_new']} of {meta['n_reference'] - meta['n_prior']}")
    c3.metric("Distress rate, most fragile fifth", f"{q['mean'].iloc[-1]:.0%}", f"vs {q['mean'].iloc[0]:.0%} least fragile",
              delta_color="off")
    fi = a[a.score.str.startswith("Fragility")].iloc[0]
    c4.metric("Fragility index AUC (never saw outcomes)", f"{fi.auc:.2f}",
              f"model trained on outcomes: {a[a.type == 'supervised'].auc.iloc[0]:.2f}", delta_color="off")

    left, right = st.columns([3, 2])
    with left:
        fig = px.scatter(ref, x="umap1", y="umap2", color="archetype", color_discrete_map=COL, hover_name="name",
                         hover_data={"umap1": False, "umap2": False, "fragility_index": ":.2f",
                                     "reserves_ratio": ":.0%", "net_debt_ratio": ":.2f"},
                         symbol=np.where(ref.new, "later distress", np.where(ref.prior, "already distressed", "no distress")),
                         symbol_map={"later distress": "circle-open", "already distressed": "x", "no distress": "circle"},
                         height=520, title="Archetypes in 2022-23 (UMAP map; hover for a council)")
        fig.update_traces(marker=dict(size=10, line=dict(width=1.5)))
        fig.update_layout(xaxis_visible=False, yaxis_visible=False, legend_title=None, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    with right:
        vv = v.loc[list(COL)].reset_index()
        fig = px.bar(vv, x="archetype", y="new_distress_rate", color="archetype", color_discrete_map=COL,
                     text=vv.apply(lambda r: f"{r.new_distress_rate:.0%} ({int(r.new_distress)}/{int(r.at_risk)})", axis=1),
                     height=260, title="Later bailout or s114, by archetype")
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None,
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
        s = csv("archetype_share_by_year_upper.csv", index_col=0)
        s.index = [fy(y) for y in s.index]
        fig = px.line(s.reset_index().melt(id_vars="index"), x="index", y="value", color="variable",
                      color_discrete_map=COL, markers=True, height=260, title="Share of councils on the frozen 2022-23 scale")
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None,
                          margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    st.markdown(
        "* **Running down reserves** (orange): thin, falling reserves, heavy use of reserves to balance the budget, and fast "
        "social-care growth. A third of these councils later needed a bailout.\n"
        "* **Big balance sheet** (blue): high reserves and high borrowing, mostly London boroughs and big cities. "
        "Includes Birmingham.\n"
        "* **Low-debt, tax-funded** (green): mostly shire counties. The lowest risk, but the largest schools (SEND) deficits.\n\n"
        "Council finances are a continuum (silhouette 0.13), so the **fragility index** ranks councils within and between archetypes.")

# ----------------------------------------------------------------------------- explorer
with tabs[1]:
    names = sorted(by_year.name.unique())
    who = st.selectbox("Council", names, index=names.index("Bradford") if "Bradford" in names else 0)
    ons = by_year.loc[by_year.name == who, "ons"].iloc[0]
    hist = by_year[(by_year.ons == ons) & by_year.complete_3y].sort_values("year")
    p = panel[panel.ons == ons].sort_values("year")
    d = dist[dist.ons == ons].iloc[0]
    c1, c2 = st.columns([2, 3])
    with c1:
        last = hist.iloc[-1] if len(hist) else None
        if last is not None:
            st.metric(f"Archetype in {fy(int(last.year))}", last.archetype)
            st.metric("Fragility index", f"{last.fragility_index:.2f}",
                      help="0 = typical Low-debt, tax-funded council; 1 = typical Running down reserves council, on the 2022-23 scale")
        st.write(f"**Type:** {p.subclass.iloc[-1]}")
        st.write(f"**Exceptional Financial Support:** {d.efs_years if isinstance(d.efs_years, str) else 'none so far'}")
        st.write(f"**Section 114 notice:** {d.first_s114.date() if pd.notna(d.first_s114) else 'none'}")
    with c2:
        if len(hist):
            fig = go.Figure()
            fig.add_scatter(x=[fy(y) for y in hist.year], y=hist.fragility_index, mode="lines+markers",
                            marker=dict(size=12, color=[COL[a] for a in hist.archetype]), line=dict(color="#8a8984"),
                            text=hist.archetype, hovertemplate="%{x}: %{text}<br>fragility %{y:.2f}<extra></extra>")
            fig.add_hline(y=0, line_dash="dot", annotation_text="Low-debt centre", line_color="#1baf7a")
            fig.add_hline(y=1, line_dash="dot", annotation_text="Running-down centre", line_color="#eb6834")
            fig.update_layout(height=320, title="Fragility index and archetype by year (marker colour = archetype)",
                              margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig, width="stretch")
    eng = panel[(panel.tier == "upper")].groupby("year")[FEATURES_UPPER].median()
    rows = []
    for f in FEATURES_UPPER:
        row = {"Indicator": LABELS[f]}
        for y in p.year.tail(4):
            row[fy(y)] = fmt(f, p.loc[p.year == y, f].iloc[0])
        row[f"England median {fy(int(p.year.max()))}"] = fmt(f, eng.loc[p.year.max(), f])
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Ratios are to net revenue expenditure. Latest year is provisional where councils have not finalised returns.")

# ----------------------------------------------------------------------------- watchlist
with tabs[2]:
    lat = csv("latest_year_upper.csv")
    st.subheader(f"Most fragile councils on {fy(meta['latest_year'])} accounts")
    st.caption("A screening list built only from published returns, which may be revised. "
               "It cannot see councils' own plans, asset sales or the 2026-27 settlement, and is not a prediction of failure.")
    only_new = st.checkbox("Hide councils that have already had EFS or a s114 notice", value=False)
    show = lat[~lat.ever_efs_or_s114] if only_new else lat
    out = show[["name", "archetype", "fragility_index", "reserves_ratio", "reserve_drawdown", "net_debt_ratio",
                "debt_service_ratio", "dsg_deficit_ratio", "social_care_growth_3y", "efs_years"]].copy()
    out.columns = ["Council", "Archetype", "Fragility index", "Reserves / spend", "Reserves used this year",
                   "Net debt / spend", "Debt service / spend", "SEND deficit / spend", "Social care growth 3y", "EFS agreed"]
    st.dataframe(out.head(40).style.format({"Fragility index": "{:.2f}", "Reserves / spend": "{:.0%}",
                                            "Reserves used this year": "{:.0%}", "Net debt / spend": "{:.2f}",
                                            "Debt service / spend": "{:.0%}", "SEND deficit / spend": "{:.0%}",
                                            "Social care growth 3y": "{:.0%}"}, na_rep="–"),
                 hide_index=True, width="stretch", height=600)

# ----------------------------------------------------------------------------- archetypes
with tabs[3]:
    z = csv("profile_z_upper.csv", index_col=0).loc[list(COL), FEATURES_UPPER]
    zz = z.T.reset_index().melt(id_vars="index", var_name="archetype", value_name="z")
    zz["indicator"] = zz["index"].map(LABELS)
    fig = px.scatter(zz, x="z", y="indicator", color="archetype", color_discrete_map=COL, height=480,
                     title="Cluster centres (standard deviations from the England average)")
    fig.update_traces(marker=dict(size=13, line=dict(width=1.5, color="white")))
    fig.add_vline(x=0, line_color="#52514e")
    fig.update_layout(yaxis=dict(autorange="reversed", title=None), legend_title=None, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    med = csv("profile_median_upper.csv", index_col=0)
    med = med.loc[FEATURES_UPPER, list(COL) + ["England"]]
    med.index = [LABELS[i] for i in med.index]
    st.write("**Medians in natural units**")
    st.dataframe(med.style.format("{:.2f}"), width="stretch")
    st.write("**Plain-language rules** (a depth-3 decision tree reproduces 88% of the k-means assignments)")
    st.code((T / "surrogate_tree_upper.txt").read_text(), language=None)
    for a in COL:
        st.write(f"**{a}** ({(ref.archetype == a).sum()}): " + ", ".join(sorted(ref[ref.archetype == a].name)))

# ----------------------------------------------------------------------------- validation
with tabs[4]:
    st.markdown(
        "The archetypes were fitted on 2022-23 accounts **without** the distress history. Councils already rescued by "
        "spring 2023 are set aside. The test: did the rest later receive Exceptional Financial Support (decisions from "
        "February 2024) or issue a s114 notice (from April 2023)?")
    a = csv("score_auc_upper.csv").sort_values("auc")
    fig = go.Figure(go.Scatter(x=a.auc, y=a.score, mode="markers", marker=dict(size=12, color=a.type.map(
        {"unsupervised": "#2a78d6", "single ratio": "#8a8984", "supervised": "#eb6834"})),
        error_x=dict(type="data", symmetric=False, array=a.ci_high - a.auc, arrayminus=a.auc - a.ci_low)))
    fig.add_vline(x=0.5, line_dash="dash")
    fig.update_layout(height=380, title="ROC AUC for later distress (95% bootstrap interval); blue = unsupervised, "
                      "grey = single ratio, orange = trained on outcome", margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.write("**By fifth of the fragility index**")
    c1.dataframe(csv("fragility_quintiles_upper.csv").rename(columns={"size": "councils", "sum": "later distress",
                                                                     "mean": "rate"}), hide_index=True)
    c2.write("**Back-test fitted on 2020-21 (COVID-distorted reserves)**")
    c2.dataframe(csv("validation_backtest.csv")[["archetype", "at_risk", "new_distress", "new_distress_rate", "fisher_p"]],
                 hide_index=True)
    st.write("**Robustness**")
    st.dataframe(csv("robustness_upper.csv"), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- districts
with tabs[5]:
    dr = pd.read_parquet(T / "reference_district.parquet")
    fig = px.scatter(dr, x="umap1", y="umap2", color="archetype", color_discrete_map=DCOL, hover_name="name",
                     hover_data={"umap1": False, "umap2": False, "net_debt_ratio": ":.1f", "reserves_ratio": ":.2f"},
                     symbol=np.where(dr.new | dr.prior, "bailout or s114", "none"),
                     symbol_map={"bailout or s114": "circle-open", "none": "circle"}, height=520,
                     title="Shire districts, 2022-23 (k-means, k = 4)")
    fig.update_traces(marker=dict(size=9, line=dict(width=1.5)))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, legend_title=None, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(csv("validation_district.csv")[["archetype", "councils", "already_distressed", "new_distress", "fisher_p"]],
                 hide_index=True)
    st.markdown("All three districts with new distress (Woking, Worthing, Gloucester) are in the **Indebted** group "
                "(3 of 51, against 0 of 128 elsewhere). With five distress events among 181 districts, this part is descriptive.")
