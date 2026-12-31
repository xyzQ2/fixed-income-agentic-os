"""Rates, repo funding, primary dealer inventory, and DTCC SOFR swap curves (100% free, no API key).

Sources:
- Treasury.gov : same-day 3:30 PM ET daily Treasury par yield curve (1M-30Y), eliminating FRED's T+1 lag
                 for live bond-spread pricing and backfilling missing FRED nominal curve dates.
- NY Fed API   : daily SOFR (with 1st/25th/75th/99th percentile repo dispersion), BGCR, TGCR, EFFR, OBFR,
                 compounded 30d/90d/180d SOFR averages, and weekly Primary Dealer net positions in HY corp,
                 IG corp, and US Treasuries.
- DTCC CFTC    : daily CFTC_CUMULATIVE_RATES_{d}.zip from the same public S3 bucket as credits -> trade-derived
                 spot USD SOFR OIS swap curve (1Y-30Y) and live SOFR swap spreads (SOFR_nY - UST_nY).
"""
import concurrent.futures as cf, io, json, os, zipfile
from datetime import datetime

import httpx
import numpy as np
import pandas as pd

from .data import FRED, SNAP, fetch

SCHEMA = """
CREATE TABLE IF NOT EXISTS ust_curve_daily(date TEXT, tenor_yr REAL, rate REAL, PRIMARY KEY(date, tenor_yr));
CREATE TABLE IF NOT EXISTS dtcc_rates_seen(date TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS sofr_swap(date TEXT, tenor TEXT, rate_pct REAL, vol_mm REAL, trades INTEGER,
  PRIMARY KEY(date, tenor));
"""

UA = {"User-Agent": "fi-agentos-research/0.1"}

TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
)
TREASURY_COLS = {
    "1 Mo": (1 / 12, "DGS1MO"), "2 Mo": (2 / 12, None), "3 Mo": (0.25, "DGS3MO"),
    "4 Mo": (4 / 12, None), "6 Mo": (0.5, "DGS6MO"), "1 Yr": (1.0, "DGS1"),
    "2 Yr": (2.0, "DGS2"), "3 Yr": (3.0, "DGS3"), "5 Yr": (5.0, "DGS5"),
    "7 Yr": (7.0, "DGS7"), "10 Yr": (10.0, "DGS10"), "20 Yr": (20.0, "DGS20"),
    "30 Yr": (30.0, "DGS30"),
}

NYFED_BASE = "https://markets.newyorkfed.org/api"
PD_HY_KEYS = ["PDPOSCSBND-BELL13", "PDPOSCSBND-BELG13", "PDPOSCSBND-BELG5L10", "PDPOSCSBND-BELG10"]
PD_IG_KEYS = ["PDPOSCSBND-L13", "PDPOSCSBND-G13", "PDPOSCSBND-G5L10", "PDPOSCSBND-G10"]
PD_EXTRA_KEYS = {"PD_CORP_TOT": "PDPOSCS-TOT", "PD_UST_TOT": "PDPOSGST-TOT"}

DTCC_RATES_URL = "https://kgc0418-tdw-data-0.s3.amazonaws.com/cftc/eod/CFTC_CUMULATIVE_RATES_{d}.zip"
DTCC_RATES_START = os.environ.get("AGENTOS_DTCC_RATES_START", "2026-06-01")
DTCC_RATES_COLS = [
    "Action type", "Effective Date", "Expiration Date", "Notional amount-Leg 1",
    "Notional currency-Leg 1", "Fixed rate-Leg 1", "Fixed rate-Leg 2", "UPI FISN", "UPI Underlier Name",
]
SOFR_TENORS = {
    "1Y": (0.85, 1.15), "2Y": (1.85, 2.15), "3Y": (2.85, 3.15), "5Y": (4.75, 5.25),
    "7Y": (6.75, 7.25), "10Y": (9.50, 10.50), "20Y": (19.0, 21.0), "30Y": (28.5, 31.5),
}
SOFR_UNDERLIERS = {"USD-SOFR-COMPOUND", "USD-SOFR-OIS Compound", "USD-SOFR"}

RATES_DESC = {
    "SOFR": "NY Fed Secured Overnight Financing Rate % (daily)",
    "SOFR_VOL": "NY Fed SOFR daily repo transaction volume USD bn",
    "SOFR_DISPERSION": "NY Fed SOFR 99th minus 1st percentile dispersion, bp (repo/funding stress indicator)",
    "SOFR_AVG30": "NY Fed 30-day compounded SOFR average % (daily)",
    "SOFR_AVG90": "NY Fed 90-day compounded SOFR average % (daily)",
    "SOFR_AVG180": "NY Fed 180-day compounded SOFR average % (daily)",
    "BGCR": "NY Fed Broad General Collateral Rate % (daily)",
    "TGCR": "NY Fed Tri-Party General Collateral Rate % (daily)",
    "EFFR": "NY Fed Effective Federal Funds Rate % (daily)",
    "OBFR": "NY Fed Overnight Bank Funding Rate % (daily)",
    "PD_HY_CORP": "NY Fed Primary Dealer net positions in below-investment-grade (HY) corporate bonds, USD mm (weekly)",
    "PD_IG_CORP": "NY Fed Primary Dealer net positions in investment-grade corporate bonds, USD mm (weekly)",
    "PD_CORP_TOT": "NY Fed Primary Dealer total corporate securities net positions, USD mm (weekly)",
    "PD_UST_TOT": "NY Fed Primary Dealer total US Treasury net positions, USD mm (weekly)",
    "SOFR_SWAP_1Y": "DTCC trade-derived spot 1Y USD SOFR OIS swap rate % (daily median)",
    "SOFR_SWAP_2Y": "DTCC trade-derived spot 2Y USD SOFR OIS swap rate % (daily median)",
    "SOFR_SWAP_5Y": "DTCC trade-derived spot 5Y USD SOFR OIS swap rate % (daily median)",
    "SOFR_SWAP_10Y": "DTCC trade-derived spot 10Y USD SOFR OIS swap rate % (daily median)",
    "SOFR_SWAP_30Y": "DTCC trade-derived spot 30Y USD SOFR OIS swap rate % (daily median)",
    "SOFR_SPREAD_2Y": "2Y USD SOFR swap rate minus 2Y UST yield, bp (swap spread)",
    "SOFR_SPREAD_5Y": "5Y USD SOFR swap rate minus 5Y UST yield, bp (swap spread)",
    "SOFR_SPREAD_10Y": "10Y USD SOFR swap rate minus 10Y UST yield, bp (swap spread)",
    "SOFR_SPREAD_30Y": "30Y USD SOFR swap rate minus 30Y UST yield, bp (swap spread)",
    "OFR_FSI": "US Treasury OFR Financial Stress Index (daily back to 2000; positive = above-average stress)",
    "OFR_FSI_CREDIT": "OFR FSI Credit sub-index (daily back to 2000)",
    "OFR_FSI_FUNDING": "OFR FSI Funding sub-index (daily back to 2000)",
    "OFR_FSI_VOL": "OFR FSI Volatility sub-index (daily back to 2000)",
    "OFR_FSI_SAFE": "OFR FSI Safe Assets sub-index (daily back to 2000)",
}
OFR_FSI_URL = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"
OFR_COLS = {
    "OFR FSI": "OFR_FSI", "Credit": "OFR_FSI_CREDIT", "Funding": "OFR_FSI_FUNDING",
    "Volatility": "OFR_FSI_VOL", "Safe assets": "OFR_FSI_SAFE",
}


def _put(store, sid, s, desc=None):
    s = s.dropna()
    if s.empty:
        return
    store.x("DELETE FROM series WHERE sid=?", (sid,))
    store.x("INSERT INTO series VALUES(?,?,?)", [(sid, str(d)[:10], float(v)) for d, v in s.items()], many=True)
    store.node(f"series:{sid}", "series", sid, desc=desc or RATES_DESC.get(sid) or FRED.get(sid, sid))


def _series(store, sid):
    r = store.q("SELECT date, value FROM series WHERE sid=? ORDER BY date", (sid,))
    return pd.Series({x["date"]: x["value"] for x in r}, dtype=float)


# ---------------------------------------------------------------- Treasury.gov same-day daily par curve
def parse_treasury_csv(raw):
    """Treasury.gov daily par yield curve CSV -> list of (date, tenor_yr, fred_sid_or_none, rate_pct)."""
    df = pd.read_csv(io.BytesIO(raw))
    if df.empty or "Date" not in df.columns:
        return []
    out = []
    for _, row in df.iterrows():
        raw_d = str(row["Date"]).strip()
        try:
            d = datetime.strptime(raw_d, "%m/%d/%Y").strftime("%Y-%m-%d")
        except ValueError:
            continue
        for col, (yrs, sid) in TREASURY_COLS.items():
            if col not in df.columns:
                continue
            v = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(v):
                out.append((d, float(yrs), sid, float(v)))
    return out


def ingest_treasury_curve(store, offline=False, years=3):
    """Ingest same-day Treasury.gov par yield curves into ust_curve_daily and fill newer/missing DGS* series dates."""
    store.executescript(SCHEMA)
    cur_y = pd.Timestamp.today().year
    curve_rows, by_sid = [], {}
    for y in range(cur_y - years + 1, cur_y + 1):
        snap = f"rates/treasury_{y}.csv"
        use_cache = offline or (y < cur_y and (SNAP / snap).exists())
        try:
            raw = fetch(TREASURY_URL.format(year=y), snap, use_cache, UA)
        except RuntimeError:
            continue
        for d, yrs, sid, val in parse_treasury_csv(raw):
            curve_rows.append((d, yrs, val))
            if sid:
                by_sid.setdefault(sid, []).append((sid, d, val))
    if curve_rows:
        store.x("INSERT OR REPLACE INTO ust_curve_daily VALUES(?,?,?)", curve_rows, many=True)
    for sid, rows in by_sid.items():
        # Preserve existing FRED history; fill any missing or same-day newer dates from Treasury.gov
        store.x("INSERT OR IGNORE INTO series VALUES(?,?,?)", rows, many=True)
        store.node(f"series:{sid}", "series", sid, desc=FRED.get(sid, sid))
    last = store.q("SELECT max(date) d, count(DISTINCT date) n FROM ust_curve_daily")[0]
    return {"days": last["n"], "last": last["d"]}


# ---------------------------------------------------------------- NY Fed Markets Data API (SOFR + Primary Dealers)
def parse_nyfed_rates(raw, rate_type):
    """Parse NY Fed reference-rate search JSON -> dict of {series_name: pd.Series}."""
    refs = json.loads(raw).get("refRates", [])
    if not refs:
        return {}
    df = pd.DataFrame(refs)
    if "effectiveDate" not in df.columns:
        return {}
    df = df.drop_duplicates(subset=["effectiveDate"]).set_index("effectiveDate").sort_index()
    out = {}
    if rate_type == "SOFRAI":
        for sid, col in [("SOFR_AVG30", "average30day"), ("SOFR_AVG90", "average90day"), ("SOFR_AVG180", "average180day")]:
            if col in df.columns:
                out[sid] = pd.to_numeric(df[col], errors="coerce").dropna()
        return out
    if "percentRate" in df.columns:
        out[rate_type] = pd.to_numeric(df["percentRate"], errors="coerce").dropna()
    if rate_type == "SOFR":
        if "volumeInBillions" in df.columns:
            out["SOFR_VOL"] = pd.to_numeric(df["volumeInBillions"], errors="coerce").dropna()
        if {"percentPercentile99", "percentPercentile1"} <= set(df.columns):
            p99 = pd.to_numeric(df["percentPercentile99"], errors="coerce")
            p01 = pd.to_numeric(df["percentPercentile1"], errors="coerce")
            out["SOFR_DISPERSION"] = ((p99 - p01) * 100.0).dropna()
    return out


def parse_nyfed_pd(raw):
    """Parse NY Fed Primary Dealer timeseries JSON -> pd.Series indexed by asofdate (USD mm)."""
    ts = json.loads(raw).get("pd", {}).get("timeseries", [])
    if not ts:
        return pd.Series(dtype=float)
    df = pd.DataFrame(ts)
    if "asofdate" not in df.columns or "value" not in df.columns:
        return pd.Series(dtype=float)
    s = pd.to_numeric(df["value"], errors="coerce")
    return pd.Series(s.values, index=df["asofdate"].astype(str).values, dtype=float).dropna().groupby(level=0).last().sort_index()


def ingest_nyfed(store, offline=False):
    """Ingest NY Fed SOFR/BGCR/TGCR/EFFR/OBFR/SOFRAI and Primary Dealer weekly corporate & UST positions."""
    loaded = {}
    endpoints = [
        ("SOFR", f"{NYFED_BASE}/rates/secured/sofr/search.json?startDate=2018-04-03", "rates/nyfed_sofr.json"),
        ("SOFRAI", f"{NYFED_BASE}/rates/secured/sofrai/search.json?startDate=2020-03-02", "rates/nyfed_sofrai.json"),
        ("BGCR", f"{NYFED_BASE}/rates/secured/bgcr/search.json?startDate=2018-04-03", "rates/nyfed_bgcr.json"),
        ("TGCR", f"{NYFED_BASE}/rates/secured/tgcr/search.json?startDate=2018-04-03", "rates/nyfed_tgcr.json"),
        ("EFFR", f"{NYFED_BASE}/rates/unsecured/effr/search.json?startDate=2016-03-01", "rates/nyfed_effr.json"),
        ("OBFR", f"{NYFED_BASE}/rates/unsecured/obfr/search.json?startDate=2016-03-01", "rates/nyfed_obfr.json"),
    ]
    for kind, url, snap in endpoints:
        try:
            raw = fetch(url, snap, offline, UA)
            for sid, s in parse_nyfed_rates(raw, kind).items():
                _put(store, sid, s)
                loaded[sid] = len(s)
        except (RuntimeError, ValueError, KeyError):
            continue

    # Primary Dealer positions (weekly)
    pd_series = {}
    for keyid in set(PD_HY_KEYS + PD_IG_KEYS + list(PD_EXTRA_KEYS.values())):
        try:
            raw = fetch(f"{NYFED_BASE}/pd/get/{keyid}.json", f"rates/nyfed_pd_{keyid}.json", offline, UA)
            pd_series[keyid] = parse_nyfed_pd(raw)
        except (RuntimeError, ValueError, KeyError):
            continue
    for sid, keys in (("PD_HY_CORP", PD_HY_KEYS), ("PD_IG_CORP", PD_IG_KEYS)):
        parts = [pd_series[k] for k in keys if k in pd_series and not pd_series[k].empty]
        if parts:
            tot = pd.concat(parts, axis=1).sum(axis=1, min_count=1).dropna()
            _put(store, sid, tot)
            loaded[sid] = len(tot)
    for sid, keyid in PD_EXTRA_KEYS.items():
        if keyid in pd_series and not pd_series[keyid].empty:
            _put(store, sid, pd_series[keyid])
            loaded[sid] = len(pd_series[keyid])
    return loaded


# ---------------------------------------------------------------- DTCC CFTC Cumulative Rates (USD SOFR OIS curve)
def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[,+]", "", regex=True), errors="coerce")


def parse_dtcc_rates(df, day):
    """Extract median spot-starting USD SOFR OIS swap rates across benchmark tenors (1Y-30Y)."""
    x = df[
        (df["Action type"] == "NEWT")
        & (df["Notional currency-Leg 1"] == "USD")
        & (df["UPI FISN"].isin(["NA/Swap OIS USD", "NA/Swap Fxd Flt USD"]))
        & (df["UPI Underlier Name"].isin(SOFR_UNDERLIERS))
    ].copy()
    if x.empty:
        return []
    eff = pd.to_datetime(x["Effective Date"], errors="coerce")
    exp = pd.to_datetime(x["Expiration Date"], errors="coerce")
    trade_dt = pd.Timestamp(day)
    # Spot-starting swaps only (effective date within 14 calendar days of trade date)
    spot = (eff - trade_dt).abs().dt.days <= 14
    x = x[spot & eff.notna() & exp.notna()].copy()
    if x.empty:
        return []
    x["yrs"] = (exp[x.index] - eff[x.index]).dt.days / 365.25
    r1, r2 = _num(x["Fixed rate-Leg 1"]), _num(x["Fixed rate-Leg 2"])
    r = r1.combine_first(r2)
    # DTCC reports fixed rates as decimals (0.0425 = 4.25%); drop obvious outliers/mis-keys
    x["rate_pct"] = r * 100.0
    x["mm"] = _num(x["Notional amount-Leg 1"]) / 1e6
    x = x[(x["rate_pct"] > 0.25) & (x["rate_pct"] < 15.0)]
    out = []
    for tenor, (lo, hi) in SOFR_TENORS.items():
        y = x[(x["yrs"] >= lo) & (x["yrs"] <= hi)]
        if len(y) < 3:
            continue
        out.append((day, tenor, round(float(y["rate_pct"].median()), 4), round(float(y["mm"].sum()), 2), len(y)))
    return out


def _dtcc_rates_file(d, offline):
    path = SNAP / "dtcc_rates" / f"CFTC_RATES_{d}.zip"
    if not path.exists():
        if offline:
            return None
        try:
            r = httpx.get(DTCC_RATES_URL.format(d=d), timeout=60)
        except httpx.HTTPError:
            return None
        if r.status_code != 200:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(z.open(z.namelist()[0]), dtype=str, usecols=lambda c: c in DTCC_RATES_COLS).reindex(columns=DTCC_RATES_COLS)


def ingest_dtcc_rates(store, offline=False):
    """Ingest DTCC CFTC Cumulative Rates -> spot USD SOFR OIS swap curve (1Y-30Y) and swap spreads."""
    store.executescript(SCHEMA)
    seen = {r["date"] for r in store.q("SELECT date FROM dtcc_rates_seen")}
    days = [d.strftime("%Y_%m_%d") for d in pd.bdate_range(DTCC_RATES_START, pd.Timestamp.today().normalize())]
    todo = [d for d in days if d not in seen]

    def one(d):
        df = _dtcc_rates_file(d, offline)
        if df is None:
            return d, None
        return d, parse_dtcc_rates(df, d.replace("_", "-"))

    new_days = 0
    with cf.ThreadPoolExecutor(6) as ex:
        for d, rows in ex.map(one, todo):
            if rows is None:
                continue
            if rows:
                store.x("INSERT OR REPLACE INTO sofr_swap VALUES(?,?,?,?,?)", rows, many=True)
            store.x("INSERT OR IGNORE INTO dtcc_rates_seen VALUES(?)", (d,))
            new_days += 1

    sw = pd.DataFrame(store.q("SELECT * FROM sofr_swap"))
    if not sw.empty:
        for tenor in ("1Y", "2Y", "5Y", "10Y", "30Y"):
            sub = sw[sw["tenor"] == tenor].set_index("date")["rate_pct"].sort_index()
            if not sub.empty:
                _put(store, f"SOFR_SWAP_{tenor}", sub)
        # Derived SOFR swap spreads (SOFR_nY - UST_nY) in bp
        for tenor, ust_sid in (("2Y", "DGS2"), ("5Y", "DGS5"), ("10Y", "DGS10"), ("30Y", "DGS30")):
            s_sw, s_ust = _series(store, f"SOFR_SWAP_{tenor}"), _series(store, ust_sid)
            j = pd.concat([s_sw, s_ust], axis=1, join="inner").dropna()
            if not j.empty:
                _put(store, f"SOFR_SPREAD_{tenor}", (j.iloc[:, 0] - j.iloc[:, 1]) * 100.0)
    return {"dtcc_rates_days_new": new_days, "sofr_swap_days": int(sw["date"].nunique()) if not sw.empty else 0}


def ingest_ofr_fsi(store, offline=False):
    """Ingest US Treasury OFR daily Financial Stress Index (back to 2000, free, no API key)."""
    try:
        raw = fetch(OFR_FSI_URL, "rates/ofr_fsi.csv", offline, UA)
    except RuntimeError:
        return {}
    df = pd.read_csv(io.BytesIO(raw))
    if df.empty or "Date" not in df.columns:
        return {}
    df = df.set_index("Date").sort_index()
    out = {}
    for col, sid in OFR_COLS.items():
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            _put(store, sid, s)
            out[sid] = len(s)
    return out


def ingest_rates(store, offline=False):
    store.executescript(SCHEMA)
    return {
        "treasury_curve": ingest_treasury_curve(store, offline),
        "nyfed": ingest_nyfed(store, offline),
        "ofr_fsi": ingest_ofr_fsi(store, offline),
        "dtcc_rates": ingest_dtcc_rates(store, offline),
    }


def funding_and_curve(store):
    """Live snapshot of repo funding stress (SOFR dispersion), SOFR OIS swap curve, swap spreads, and Primary Dealer inventory.

    Returns calendar-aligned 1W (`chg_1w`) and 1M (`chg_1m`) deltas alongside legacy `chg_20d` so both
    daily series (SOFR, swap spreads) and weekly series (NY Fed Primary Dealer inventory) display
    accurate weekly and monthly changes.
    """
    def latest(sid):
        r = store.q("SELECT date, value FROM series WHERE sid=? ORDER BY date DESC LIMIT 40", (sid,))
        if not r:
            return None
        cur = r[0]
        cur_dt = pd.Timestamp(cur["date"])
        cur_val = float(cur["value"])

        def _delta_days(days):
            cutoff = str((cur_dt - pd.Timedelta(days=days)).date())
            prev = next((x for x in r[1:] if x["date"] <= cutoff), None)
            if prev is None:
                return None
            return round(cur_val - float(prev["value"]), 3)

        chg_20d = round(cur_val - float(r[min(20, len(r) - 1)]["value"]), 3) if len(r) >= 20 else None
        hist = [{"date": x["date"], "value": round(float(x["value"]), 3)} for x in reversed(r[:24])]
        return {
            "as_of": cur["date"],
            "value": round(cur_val, 3),
            "chg_1w": _delta_days(6),
            "chg_1m": _delta_days(27),
            "chg_20d": chg_20d,
            "history": hist,
        }

    return {
        "funding": {k: latest(k) for k in ("SOFR", "SOFR_DISPERSION", "SOFR_VOL", "SOFR_AVG30", "BGCR", "TGCR", "EFFR", "OBFR")
                    if latest(k) is not None},
        "primary_dealer_inventory_mm": {k: latest(k) for k in ("PD_HY_CORP", "PD_IG_CORP", "PD_CORP_TOT", "PD_UST_TOT")
                                        if latest(k) is not None},
        "sofr_swap_curve_pct": {k: latest(k) for k in ("SOFR_SWAP_1Y", "SOFR_SWAP_2Y", "SOFR_SWAP_5Y", "SOFR_SWAP_10Y", "SOFR_SWAP_30Y")
                                if latest(k) is not None},
        "sofr_swap_spreads_bp": {k: latest(k) for k in ("SOFR_SPREAD_2Y", "SOFR_SPREAD_5Y", "SOFR_SPREAD_10Y", "SOFR_SPREAD_30Y")
                                 if latest(k) is not None},
    }
