"""Check the processed panel against MHCLG's own published totals and lists.

    python scripts/validate.py      -> outputs/tables/data_checks.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from council_resilience.build import parse_efs  # noqa: E402

T = ROOT / "outputs/tables"
rows = []


def check(name, ours, published, tol=0.005, note=""):
    ok = abs(ours - published) <= tol * max(abs(published), 1)
    rows.append({"check": name, "ours": ours, "published": published, "pass": ok, "note": note})


# 1. Revenue outturn: sum of councils in each class equals MHCLG's class total row (all councils, incl. City/Scilly)
ro = pd.read_csv(ROOT / "data/raw/ro/revenue_outturn_time_series.csv", low_memory=False,
                 usecols=["year_ending", "ONS_code", "status", "LA_class", "RS_netrevexp_net_exp", "RS_resunall_end_cy",
                          "RS_resoth_end_cy"])
cls = {"E06": "Unitary Authority", "E07": "Shire District", "E08": "Met District", "E09": "London", "E10": "Shire County"}
for y in [2023, 2025]:
    yr = ro[ro.year_ending == y * 100 + 3]
    for code, c in cls.items():
        tot = yr[(yr.status == "total") & (yr.ONS_code == code)]
        mem = yr[(yr.status == "submitted") & (yr.LA_class == c)]
        missing = yr[(yr.status == "not submitted") & yr.LA_class.isin([c, {"Unitary Authority": "UA"}.get(c, c)])]
        for col in ["RS_netrevexp_net_exp", "RS_resoth_end_cy"]:
            if len(tot):
                note = "class total row in the RO file"
                tol = 0.005
                if len(missing):   # MHCLG's total includes its own estimate for councils that did not file
                    note += f"; total includes MHCLG's estimate for {', '.join(missing.ONS_code.astype(str))} (not submitted)"
                    tol = 0.03
                check(f"RO {y-1}-{str(y)[2:]} {c}: {col}", mem[col].sum(), tot[col].iloc[0], tol=tol, note=note)

# 2. Panel coverage: upper-tier councils with complete indicators in the reference year
panel = pd.read_parquet(ROOT / "data/processed/panel.parquet")
ref = panel[(panel.year == 2023) & (panel.tier == "upper")]
check("Upper-tier councils in 2022-23 (excl. City of London, Isles of Scilly)", len(ref), 150, tol=0)
check("Share of 2022-23 upper-tier councils with COR debt data", ref.gross_debt.notna().mean(), 1.0, tol=0)

# 3. EFS: number of councils agreed per year matches the counts stated on the GOV.UK pages
efs = parse_efs()
stated = {"2020-21": 7, "2023-24": 8, "2025-26": 30}
for y, n in stated.items():
    e = efs[(efs.efs_page == y) & ~efs.withdrawn & ~efs.council.str.contains("Police|Combined Authority")]
    check(f"EFS councils agreed, {y} page", e.council.nunique(), n, tol=0,
          note="GOV.UK page text; 2025-26 total includes Lambeth's Housing Revenue Account support")

# 4. Distress list cross-check: every s114 council in the reference list is matched to a panel council
s114 = pd.read_csv(ROOT / "data/reference/s114_notices.csv")
check("s114 councils matched to the panel", s114.ons.isin(panel.ons).mean(), 1.0, tol=0)

out = pd.DataFrame(rows)
out.to_csv(T / "data_checks.csv", index=False)
print(out.to_string())
print(f"\n{out['pass'].sum()} of {len(out)} checks pass")
