"""Download the public data behind the project into data/raw/.

    PYTHONPATH=src python -m council_resilience.download

Everything comes from GOV.UK (Open Government Licence v3.0). File URLs change when departments
re-publish, so they are looked up through the GOV.UK Content API rather than hard-coded.
About 30 MB in total.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
API = "https://www.gov.uk/api/content"

RO_PAGE = "/government/statistics/local-authority-revenue-expenditure-and-financing-england-revenue-outturn-multi-year-data-set"
# Capital outturn return, section C (prudential system: borrowing, investments, capital financing requirement).
# The page slug changed in 2018-19 ("financing" -> "receipts").
COR_YEARS = {
    2018: "local-authority-capital-expenditure-and-financing-in-england-2017-to-2018-individual-local-authority-data",
    **{y: f"local-authority-capital-expenditure-and-receipts-in-england-{y-1}-to-{y}-individual-local-authority-data"
       for y in range(2019, 2027)},
}
EFS_YEARS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
IMD_PAGE = "/government/statistics/english-indices-of-deprivation-2025"

S = requests.Session()
S.headers["User-Agent"] = "uk-council-financial-resilience (research; github.com/TilakHeble)"


def _get(url, **kw):
    for i in range(4):
        try:
            r = S.get(url, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(2 ** i)


def attachments(path):
    return _get(API + path).json()["details"].get("attachments", [])


def fetch(url, dest: Path, force=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.write_bytes(_get(url).content)
    print(f"  {dest.relative_to(ROOT)}  {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def revenue_outturn():
    for a in attachments(RO_PAGE):
        t = a.get("title", "")
        if t.startswith("Revenue Outturn time series data"):
            fetch(a["url"], RAW / "ro" / "revenue_outturn_time_series.csv")
        elif t.startswith("Revenue Outturn metadata"):
            fetch(a["url"], RAW / "ro" / "revenue_outturn_metadata.ods")


def capital_outturn():
    for y, slug in COR_YEARS.items():
        hit = [a for a in attachments("/government/statistics/" + slug)
               if "(COR C)" in a.get("title", "") or "COR_C" in a.get("url", "")]
        if not hit:
            raise RuntimeError(f"no COR C file found for {y}")
        url = hit[0]["url"]
        fetch(url, RAW / "cor_c" / f"cor_c_{y}{Path(url).suffix}")


def exceptional_financial_support():
    for y in EFS_YEARS:
        dest = RAW / "efs" / f"efs_{y}.json"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(_get(f"{API}/guidance/exceptional-financial-support-for-local-authorities-for-{y}").json()))
            print(" ", dest.relative_to(ROOT))


def deprivation():
    for a in attachments(IMD_PAGE):
        t = a.get("title", "")
        if t.startswith("File 10"):
            fetch(a["url"], RAW / "imd" / "imd2025_lad_lower_tier.xlsx")
        elif t.startswith("File 11"):
            fetch(a["url"], RAW / "imd" / "imd2025_lad_upper_tier.xlsx")


def main():
    print("Revenue outturn (2017-18 to latest)"); revenue_outturn()
    print("Capital outturn return, section C"); capital_outturn()
    print("Exceptional Financial Support decisions"); exceptional_financial_support()
    print("English Indices of Deprivation 2025"); deprivation()


if __name__ == "__main__":
    main()
