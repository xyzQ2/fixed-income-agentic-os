"""ETF holdings, flows, YTW bond spreads, primary supply tracker, and long-history ETF total returns.

iShares : daily holdings CSV (par, price, YTW, YTC, YTM, duration, mod/real duration, sector, location,
          effective date, 144A flag, CUSIP) and shares outstanding. Latest day only, so history builds
          up one snapshot per business day. Includes IG, broad HY, BB/defensive/rate-hedged HY, and the
          iBonds HY maturity ladder (IBHG-IBHL) for HY term structure & roll-down.
SPDR    : daily holdings xlsx, plus NAV and shares-outstanding history back to inception (daily flow backfill),
          covering IG, HY (JNK, SJNK), and Senior Leveraged Loans (SRLN).
VanEck  : daily holdings xlsx + full NAV/price/premium-discount history back to 2012 for ANGL (Fallen Angels).
Vanguard: month-end holdings from its public fund API.
History : 18+ year daily dividend-reinvested ETF total-return panels (HYG, JNK, LQD, TLT, IEF, SHY, ANGL,
          HYGH, BKLN) for multi-cycle walk-forward validation.
Every file is snapshotted under its as-of date and never re-downloaded.
"""
import csv, io, json, re
from datetime import datetime

import numpy as np
import openpyxl
import pandas as pd

from .data import SNAP, fetch

UA = {"User-Agent": "fi-agentos-research/0.1"}
ISHARES = {  # ticker: product id/slug on ishares.com
    "LQD": "239566/ishares-iboxx-investment-grade-corporate-bond-etf",
    "USIG": "239460/ishares-broad-usd-investment-grade-corporate-bond-etf",
    "IGSB": "239451/ishares-1-5-year-investment-grade-corporate-bond-etf",
    "IGIB": "239463/ishares-5-10-year-investment-grade-corporate-bond-etf",
    "QLTA": "239431/ishares-aaa-a-rated-corporate-bond-etf",
    "LQDB": "318688/ishares-bbb-rated-corporate-bond-etf",
    "HYG": "239565/ishares-iboxx-high-yield-corporate-bond-etf",
    "USHY": "291299/ishares-broad-usd-high-yield-corporate-bond-etf",
    "SHYG": "258100/ishares-0-5-year-high-yield-corporate-bond-etf",
    "FALN": "283855/ishares-fallen-angels-usd-bond-etf",
    "HYBB": "305259/ishares-bb-rated-corporate-bond-etf",
    "HYDB": "288478/ishares-high-yield-systematic-bond-etf",
    "HYGH": "264544/ishares-interest-rate-hedged-high-yield-bond-etf",
    "IBHG": "319422/ishares-ibonds-2027-term-high-yield-and-income-etf",
    "IBHH": "326459/ishares-ibonds-2028-term-high-yield-and-income-etf",
    "IBHI": "326462/ishares-ibonds-2029-term-high-yield-and-income-etf",
    "IBHJ": "332287/ishares-ibonds-2030-term-high-yield-and-income-etf",
    "IBHK": "337468/ishares-ibonds-2031-term-high-yield-and-income-etf",
    "IBHL": "342115/ishares-ibonds-2032-term-high-yield-and-income-etf",
    "CLOA": "330488/ishares-aaa-clo-active-etf",
    "BCLO": "341497/ishares-bbb-b-clo-active-etf",
    "CMBS": "239459/ishares-cmbs-etf",
    "EMHY": "239527/ishares-j-p-morgan-em-high-yield-bond-etf",
    "EMB": "239572/ishares-j-p-morgan-usd-emerging-markets-bond-etf",
}
IBONDS_HY = {"IBHG": 2027, "IBHH": 2028, "IBHI": 2029, "IBHJ": 2030, "IBHK": 2031, "IBHL": 2032}
SPDR = {
    "SPBO": "IG", "SPSB": "IG", "SPIB": "IG", "SPLB": "IG",
    "JNK": "HY", "SJNK": "HY",
    "SRLN": "LOAN",
}
VANECK = {  # ticker: (url slug, class)
    "ANGL": ("angel-high-yield-bond-etf-angl", "HY"),
}
VANGUARD = ["VCIT", "VCSH", "VCLT", "VTC"]
HIST_ETFS = [
    "HYG", "JNK", "LQD", "TLT", "IEF", "SHY", "IEI",
    "ANGL", "FALN", "HYGH", "BKLN",
    "VCSH", "VCIT", "VCLT", "SHYG", "SJNK",
]
SSGA = "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/{kind}-us-en-{t}.xlsx"
VANECK_URL = "https://www.vaneck.com/us/en/investments/{slug}/downloads/{kind}/"

HOLD_COLS = (
    "cusip", "isin", "issuer", "sector", "asset_class", "par", "value", "weight",
    "price", "ytm", "duration", "maturity", "coupon",
    "ytw", "ytc", "mod_duration", "real_duration", "location", "accrual_date", "effective_date", "is_144a",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS etf_hold(fund TEXT, asof TEXT, cusip TEXT, isin TEXT, issuer TEXT, sector TEXT,
  asset_class TEXT, par REAL, value REAL, weight REAL, price REAL, ytm REAL, duration REAL, maturity TEXT, coupon REAL,
  ytw REAL, ytc REAL, mod_duration REAL, real_duration REAL, location TEXT, accrual_date TEXT, effective_date TEXT,
  is_144a INTEGER);
CREATE INDEX IF NOT EXISTS etf_hold_fa ON etf_hold(fund, asof);
CREATE TABLE IF NOT EXISTS etf_fund(fund TEXT, asof TEXT, family TEXT, shares_out REAL, nav REAL, net_assets REAL,
  PRIMARY KEY(fund, asof));
CREATE TABLE IF NOT EXISTS bond_spread_hist(asof TEXT, fund TEXT, cusip TEXT, issuer TEXT, sector TEXT,
  price REAL, ytw REAL, ytm REAL, duration REAL, mod_duration REAL, spread_bp REAL, vs_sector_bp REAL,
  call_risk INTEGER, is_144a INTEGER, effective_date TEXT, PRIMARY KEY(asof, fund, cusip));
CREATE INDEX IF NOT EXISTS bond_spread_hist_cf ON bond_spread_hist(cusip, fund, asof);
CREATE TABLE IF NOT EXISTS etf_price_hist(fund TEXT, date TEXT, close REAL, adj_close REAL, volume REAL,
  PRIMARY KEY(fund, date));
"""

_EXTRA_HOLD_COLS = [
    ("ytw", "REAL"), ("ytc", "REAL"), ("mod_duration", "REAL"), ("real_duration", "REAL"),
    ("location", "TEXT"), ("accrual_date", "TEXT"), ("effective_date", "TEXT"), ("is_144a", "INTEGER"),
]

ETF_DESC = {
    "ETF_IG_FLOW_SPDR": "cumulative net creations minus redemptions, USD mm, SPDR IG corporate ETFs (SPBO SPSB SPIB SPLB); "
                        "change over a window = net flow in that window (daily NAV x change in shares)",
    "ETF_HY_FLOW_SPDR": "cumulative net flow USD mm, SPDR HY ETFs JNK and SJNK (daily)",
    "ETF_LOAN_FLOW_SPDR": "cumulative net flow USD mm, SPDR Senior Loan ETF SRLN (daily)",
    "ETF_ANGL_PREMDISC": "VanEck Fallen Angel HY ETF (ANGL) market price minus NAV premium/discount % (daily, back to 2012)",
    "ETF_TR_HYG": "HYG total return index (dividend-reinvested, base 100 at inception 2007)",
    "ETF_TR_JNK": "JNK total return index (dividend-reinvested, base 100 at inception 2007)",
    "ETF_TR_LQD": "LQD total return index (dividend-reinvested, base 100 at inception 2002)",
    "ETF_TR_TLT": "TLT 20Y+ UST total return index (dividend-reinvested, base 100 at inception 2002)",
    "ETF_TR_IEF": "IEF 7-10Y UST total return index (dividend-reinvested, base 100 at inception 2002)",
    "ETF_TR_SHY": "SHY 1-3Y UST total return index (dividend-reinvested, base 100 at inception 2002)",
    "ETF_HY_XS_UST": "duration-hedged HY excess total-return index (HYG minus 0.29*IEF - 0.71*SHY, ~3.5y dur-matched, base 100, back to 2007)",
    "ETF_IG_XS_UST": "duration-hedged IG excess total-return index (LQD minus 0.90*IEF - 0.10*TLT, ~8.4y dur-matched, base 100, back to 2002)",
    "ETF_HY_IG_TR": "HYG vs LQD total-return ratio (base 100 in 2007; rises when HY outperforms IG)",
    "ETF_IG_CURVE_2S5S_5S10S": "IG credit curve front-vs-belly duration-matched excess TR (2.30*VCSH_XS - VCIT_XS, base 100, back to 2009)",
    "ETF_IG_CURVE_5S10S_LONG": "IG credit curve belly-vs-long duration-matched excess TR (2.03*VCIT_XS - VCLT_XS, base 100, back to 2009)",
    "ETF_HY_CURVE_FRONT_BROAD": "HY credit curve 0-5Y vs broad HY duration-matched excess TR (1.59*SJNK_XS - HYG_XS, base 100, back to 2012)",
    "ETF_FA_VS_HY": "Fallen Angel vs Broad HY duration-matched basis TR index (ANGL - HYG - 0.30*(IEF - SHY), base 100, back to 2012)",
    "ETF_HY_LOAN_BASIS": "HY Bond vs Senior Leveraged Loan cash-matched credit basis TR (HYG_XS - (BKLN - SHY), base 100, back to 2011)",
    "ETF_LOAN_XS_CASH": "Senior Leveraged Loan excess TR over overnight cash (BKLN minus daily DFF/SOFR cash return, base 100, back to 2011)",
}

UST = {
    "DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5,
    "DGS1": 1.0, "DGS2": 2.0, "DGS3": 3.0, "DGS5": 5.0,
    "DGS7": 7.0, "DGS10": 10.0, "DGS20": 20.0, "DGS30": 30.0,
}


def ensure_schema(store):
    store.executescript(SCHEMA)
    have = store.table_columns("etf_hold")
    for col, typ in _EXTRA_HOLD_COLS:
        if col not in have:
            store.x(f"ALTER TABLE etf_hold ADD COLUMN {col} {typ}")


def _f(x):
    """'$1,234.5%' / '-' / '' / number -> float or None."""
    if x is None or isinstance(x, (int, float)):
        return None if (isinstance(x, float) and np.isnan(x)) else x
    x = str(x).replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return float(x)
    except ValueError:
        return None


def _date(s, *fmts):
    for f in fmts:
        try:
            return datetime.strptime(str(s).strip(), f).strftime("%Y-%m-%d")
        except ValueError:
            pass
    raise ValueError(f"unrecognised date {s!r}")


def _opt_date(s):
    if not s or str(s).strip() in ("-", "--", "N/A", ""):
        return None
    for f in ("%b %d, %Y", "%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(str(s).strip(), f).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def _is_144a(name):
    return 1 if re.search(r"\b144A\b", str(name or ""), re.I) else 0


# ---------------------------------------------------------------- parsers (pure: bytes in, rows out)
def parse_ishares(raw):
    lines = raw.decode("utf-8-sig", errors="replace").splitlines()
    head = {r[0]: r[1] for r in csv.reader(lines[:10]) if len(r) >= 2}
    asof = _date(head["Fund Holdings as of"], "%b %d, %Y")
    start = next(i for i, l in enumerate(lines) if l.startswith("Name,"))
    body = []
    for r in csv.DictReader(lines[start:]):
        if not r.get("Market Value") or _f(r["Market Value"]) is None:  # disclaimer trailer
            break
        body.append(r)
    hold = [{
        "cusip": r.get("CUSIP"), "isin": r.get("ISIN"), "issuer": r.get("Name"), "sector": r.get("Sector"),
        "asset_class": r.get("Asset Class"), "par": _f(r.get("Par Value")), "value": _f(r.get("Market Value")),
        "weight": _f(r.get("Weight (%)")), "price": _f(r.get("Price")), "ytm": _f(r.get("YTM (%)")),
        "duration": _f(r.get("Duration")), "maturity": r.get("Maturity"), "coupon": _f(r.get("Coupon (%)")),
        "ytw": _f(r.get("Yield to Worst (%)")), "ytc": _f(r.get("Yield to Call (%)")),
        "mod_duration": _f(r.get("Mod. Duration")), "real_duration": _f(r.get("Real Duration")),
        "location": (r.get("Location") or "").strip() or None,
        "accrual_date": _opt_date(r.get("Accrual Date")),
        "effective_date": _opt_date(r.get("Effective Date")),
        "is_144a": _is_144a(r.get("Name")),
    } for r in body]
    return asof, _f(head.get("Shares Outstanding")), hold


def _xlsx_rows(raw):
    return list(openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True).active.iter_rows(values_only=True))


def _blank_extra(issuer=None, location=None):
    return {"ytw": None, "ytc": None, "mod_duration": None, "real_duration": None,
            "location": location, "accrual_date": None, "effective_date": None, "is_144a": _is_144a(issuer)}


def parse_spdr_holdings(raw):
    rows = _xlsx_rows(raw)
    asof = _date(str(next(r[1] for r in rows if r[0] == "Holdings:")).replace("As of", ""), "%d-%b-%Y")
    i = next(k for k, r in enumerate(rows) if r[0] == "Name")
    cols = rows[i]
    hold = []
    for r in rows[i + 1:]:
        if not r[0]:
            break
        d = dict(zip(cols, r))
        par, mv = _f(d.get("Par Value")), _f(d.get("Market Value"))
        ident = str(d.get("Identifier") or "")
        hold.append({
            "cusip": ident[2:11] if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}\d", ident) else ident,
            "isin": ident if len(ident) == 12 else None, "issuer": d["Name"], "sector": None,
            "asset_class": None, "par": par, "value": mv, "weight": _f(d.get("Weight")),  # SPDR already quotes percent
            "price": 100 * mv / par if par and mv else None, "ytm": None, "duration": None,
            "maturity": str(d.get("Maturity") or ""), "coupon": _f(d.get("Coupon")),
            **_blank_extra(d["Name"]),
        })
    return asof, hold


def parse_spdr_nav(raw):
    rows = _xlsx_rows(raw)
    i = next(k for k, r in enumerate(rows) if r[0] == "Date")
    out = []
    for r in rows[i + 1:]:
        if not r[0]:
            break
        out.append((_date(r[0], "%d-%b-%Y"), _f(r[2]), _f(r[1]), _f(r[3])))  # date, shares, nav, net assets
    return out


def parse_vaneck_holdings(raw):
    rows = _xlsx_rows(raw)
    head_txt = " ".join(str(x or "") for r in rows[:3] for x in r)
    m = re.search(r"(\d{2}/\d{2}/\d{4})", head_txt)
    if not m:
        raise ValueError(f"cannot find as-of date in VanEck header: {head_txt[:100]!r}")
    asof = _date(m.group(1), "%m/%d/%Y")
    i = next(k for k, r in enumerate(rows) if any(str(x or "").strip() == "Holding Name" for x in r))
    cols = [str(c or "").strip() for c in rows[i]]
    hold = []
    for r in rows[i + 1:]:
        d = dict(zip(cols, r))
        name = str(d.get("Holding Name") or "").strip()
        if not name or name.lower().startswith("total") or d.get("Market Value") is None:
            continue
        mv = _f(d.get("Market Value"))
        par = _f(d.get("Par Value/ Contracts") or d.get("Par Value"))
        if mv is None:
            continue
        ident = str(d.get("CUSIP") or d.get("Identifier (FIGI)") or d.get("ISIN") or "").strip()
        asset = str(d.get("Asset Class") or "").strip()
        if asset.lower() == "bond":
            asset = "Fixed Income"
        hold.append({
            "cusip": ident if ident and ident != "--" else None,
            "isin": ident if len(ident) == 12 and not ident.startswith("BBG") else None,
            "issuer": name, "sector": None, "asset_class": asset or None,
            "par": par, "value": mv, "weight": _f(d.get("% of Net Assets")),
            "price": 100 * mv / par if par and mv else None, "ytm": None, "duration": None,
            "maturity": str(d.get("Maturity") or ""), "coupon": _f(d.get("Coupon")),
            **_blank_extra(name, str(d.get("Country") or "").strip() or None),
        })
    return asof, hold


def parse_vaneck_hist(raw):
    """VanEck historical NAV/price/premium-discount xlsx -> list of (date, nav, last_trade, prem_disc_pct)."""
    rows = _xlsx_rows(raw)
    i = next(k for k, r in enumerate(rows) if r and str(r[0] or "").strip() == "Date")
    cols = [str(c or "").strip() for c in rows[i]]
    out = []
    for r in rows[i + 1:]:
        if not r or not r[0]:
            continue
        d = dict(zip(cols, r))
        dt = _opt_date(d.get("Date"))
        nav = _f(d.get("NAV"))
        if dt and nav is not None:
            out.append((dt, nav, _f(d.get("Last Trade")), _f(d.get("% Premium/Discount"))))
    return out


def parse_vanguard(raw):
    d = json.loads(raw)
    ent = d["fund"]["entity"]
    asof = d["asOfDate"][:10]
    hold = [{
        "cusip": e.get("cusip"), "isin": e.get("isin"), "issuer": e.get("shortName"), "sector": None,
        "asset_class": None, "par": _f(e.get("faceAmount")), "value": _f(e.get("marketValue")),
        "weight": _f(e.get("percentWeight")), "price": None, "ytm": None, "duration": None,
        "maturity": e.get("maturityDate"), "coupon": _f(e.get("couponRate")),
        **_blank_extra(e.get("shortName")),
    } for e in ent]
    for h in hold:
        h["price"] = 100 * h["value"] / h["par"] if h["par"] and h["value"] else None
    return asof, hold


# ---------------------------------------------------------------- ingest
def _dated(fund, ext, raw, asof):
    p = SNAP / "etf" / f"{fund}_{asof}.{ext}"
    if not p.exists():
        p.write_bytes(raw)


def _store_hold(store, fund, asof, hold):
    store.x("DELETE FROM etf_hold WHERE fund=? AND asof=?", (fund, asof))
    cols = "fund,asof," + ",".join(HOLD_COLS)
    ph = ",".join("?" * (2 + len(HOLD_COLS)))
    store.x(f"INSERT INTO etf_hold({cols}) VALUES({ph})",
            [(fund, asof, *(h.get(k) for k in HOLD_COLS)) for h in hold], many=True)


def ingest_etf_history(store, offline=False):
    """Long-history daily total return (dividend-reinvested Adj Close) for key bond ETFs back to 2002-2007."""
    ensure_schema(store)
    hdir = SNAP / "etf_hist"
    hdir.mkdir(parents=True, exist_ok=True)
    if not offline:
        try:
            import yfinance as yf
            dl = yf.download(HIST_ETFS, period="max", auto_adjust=False, progress=False, threads=True)
            if not dl.empty:
                for t in HIST_ETFS:
                    try:
                        sub = pd.DataFrame({
                            "close": dl["Close"][t] if isinstance(dl.columns, pd.MultiIndex) else dl["Close"],
                            "adj_close": dl["Adj Close"][t] if isinstance(dl.columns, pd.MultiIndex) else dl["Adj Close"],
                            "volume": dl["Volume"][t] if isinstance(dl.columns, pd.MultiIndex) else dl["Volume"],
                        }).dropna(subset=["adj_close"])
                        if not sub.empty:
                            sub.index = pd.to_datetime(sub.index).strftime("%Y-%m-%d")
                            sub.index.name = "date"
                            sub.to_csv(hdir / f"{t}.csv")
                    except (KeyError, TypeError):
                        continue
        except Exception:
            pass
    loaded = {}
    panels = {}
    for t in HIST_ETFS:
        p = hdir / f"{t}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p).dropna(subset=["adj_close"])
        if df.empty:
            continue
        store.x("INSERT OR REPLACE INTO etf_price_hist VALUES(?,?,?,?,?)",
                [(t, str(r.date)[:10], _f(r.close), _f(r.adj_close), _f(r.volume)) for r in df.itertuples()], many=True)
        s = pd.Series(df["adj_close"].astype(float).values, index=df["date"].astype(str).values).sort_index()
        panels[t] = s
        loaded[t] = len(s)
    from .credit import _put  # noqa: avoids import cycle
    for t in ("HYG", "JNK", "LQD", "TLT", "IEF", "SHY"):
        if t in panels and len(panels[t]) > 20:
            s = panels[t]
            _put(store, f"ETF_TR_{t}", 100.0 * s / s.iloc[0], ETF_DESC[f"ETF_TR_{t}"])
    # True self-financing modified-duration-matched HY & IG excess total return indices (zero OLS return fitting)
    if {"HYG", "IEF", "SHY"} <= set(panels):
        j = pd.concat([panels["HYG"], panels["IEF"], panels["SHY"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            # HYG ~3.5y mod dur matched by 0.29*IEF (~7.5y) + 0.71*SHY (~1.9y) = 3.52y (weights sum to 1.0)
            xs = j.iloc[:, 0] - 0.29 * j.iloc[:, 1] - 0.71 * j.iloc[:, 2]
            _put(store, "ETF_HY_XS_UST", 100.0 * (1.0 + xs).cumprod(), ETF_DESC["ETF_HY_XS_UST"])
    if {"LQD", "IEF", "TLT"} <= set(panels):
        j = pd.concat([panels["LQD"], panels["IEF"], panels["TLT"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            # LQD ~8.4y mod dur matched by 0.90*IEF (~7.5y) + 0.10*TLT (~16.5y) = 8.40y (weights sum to 1.0)
            xs = j.iloc[:, 0] - 0.90 * j.iloc[:, 1] - 0.10 * j.iloc[:, 2]
            _put(store, "ETF_IG_XS_UST", 100.0 * (1.0 + xs).cumprod(), ETF_DESC["ETF_IG_XS_UST"])
    if {"HYG", "LQD"} <= set(panels):
        j = pd.concat([panels["HYG"], panels["LQD"]], axis=1, join="inner").dropna()
        if len(j) > 20:
            ratio = j.iloc[:, 0] / j.iloc[:, 1]
            _put(store, "ETF_HY_IG_TR", 100.0 * ratio / ratio.iloc[0], ETF_DESC["ETF_HY_IG_TR"])
    # Duration-matched Credit Curve Steepener/Flattener & Basis Total-Return Indices (real 14-17y daily ETF history)
    if {"VCSH", "VCIT", "SHY", "IEI", "IEF"} <= set(panels):
        j = pd.concat([panels["VCSH"], panels["VCIT"], panels["SHY"], panels["IEI"], panels["IEF"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            vcsh_xs = j.iloc[:, 0] - 0.68 * j.iloc[:, 2] - 0.32 * j.iloc[:, 3]  # ~2.7y mod dur matched
            vcit_xs = j.iloc[:, 1] - 0.42 * j.iloc[:, 3] - 0.58 * j.iloc[:, 4]  # ~6.2y mod dur matched
            # CS01-neutral credit curve steepener (6.2 / 2.7 = 2.30x front vs 1.0x belly)
            crv_fb = 2.30 * vcsh_xs - vcit_xs
            _put(store, "ETF_IG_CURVE_2S5S_5S10S", 100.0 * (1.0 + crv_fb).cumprod(), ETF_DESC["ETF_IG_CURVE_2S5S_5S10S"])
    if {"VCIT", "VCLT", "IEI", "IEF", "TLT"} <= set(panels):
        j = pd.concat([panels["VCIT"], panels["VCLT"], panels["IEI"], panels["IEF"], panels["TLT"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            vcit_xs = j.iloc[:, 0] - 0.42 * j.iloc[:, 2] - 0.58 * j.iloc[:, 3]  # ~6.2y mod dur matched
            vclt_xs = j.iloc[:, 1] - 0.48 * j.iloc[:, 3] - 0.52 * j.iloc[:, 4]  # ~12.6y mod dur matched
            crv_bl = 2.03 * vcit_xs - vclt_xs
            _put(store, "ETF_IG_CURVE_5S10S_LONG", 100.0 * (1.0 + crv_bl).cumprod(), ETF_DESC["ETF_IG_CURVE_5S10S_LONG"])
    if {"SJNK", "HYG", "SHY", "IEI", "IEF"} <= set(panels):
        j = pd.concat([panels["SJNK"], panels["HYG"], panels["SHY"], panels["IEI"], panels["IEF"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            sjnk_xs = j.iloc[:, 0] - 0.88 * j.iloc[:, 2] - 0.12 * j.iloc[:, 3]  # ~2.2y mod dur matched
            hyg_xs = j.iloc[:, 1] - 0.29 * j.iloc[:, 4] - 0.71 * j.iloc[:, 2]   # ~3.5y mod dur matched
            crv_hy = 1.59 * sjnk_xs - hyg_xs
            _put(store, "ETF_HY_CURVE_FRONT_BROAD", 100.0 * (1.0 + crv_hy).cumprod(), ETF_DESC["ETF_HY_CURVE_FRONT_BROAD"])
    if {"ANGL", "HYG", "IEF", "SHY"} <= set(panels):
        j = pd.concat([panels["ANGL"], panels["HYG"], panels["IEF"], panels["SHY"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            # ANGL (~4.8y) vs HYG (~3.5y): hedge ~1.3y residual duration mismatch via 0.30*(IEF - SHY)
            basis_fa = (j.iloc[:, 0] - j.iloc[:, 1]) - 0.30 * (j.iloc[:, 2] - j.iloc[:, 3])
            _put(store, "ETF_FA_VS_HY", 100.0 * (1.0 + basis_fa).cumprod(), ETF_DESC["ETF_FA_VS_HY"])
    if {"HYG", "IEF", "SHY", "BKLN"} <= set(panels):
        j = pd.concat([panels["HYG"], panels["IEF"], panels["SHY"], panels["BKLN"]], axis=1, join="inner").pct_change().dropna()
        if len(j) > 20:
            hyg_xs = j.iloc[:, 0] - 0.29 * j.iloc[:, 1] - 0.71 * j.iloc[:, 2]
            # Subtract BKLN excess over SHY so both legs are excess-over-Treasury (no short-SOFR units mismatch)
            bkln_xs = j.iloc[:, 3] - j.iloc[:, 2]
            basis_hl = hyg_xs - bkln_xs
            _put(store, "ETF_HY_LOAN_BASIS", 100.0 * (1.0 + basis_hl).cumprod(), ETF_DESC["ETF_HY_LOAN_BASIS"])
    if "BKLN" in panels and len(panels["BKLN"]) > 20:
        bk = panels["BKLN"].pct_change().dropna()
        dff_rows = store.q("SELECT date, value FROM series WHERE sid='DFF' ORDER BY date")
        if dff_rows:
            dff = pd.Series({r["date"]: float(r["value"]) for r in dff_rows}).reindex(bk.index).ffill().shift(1).fillna(0.0)
            loan_xs = bk - (dff / 100.0) / 252.0
            _put(store, "ETF_LOAN_XS_CASH", 100.0 * (1.0 + loan_xs).cumprod(), ETF_DESC["ETF_LOAN_XS_CASH"])
    return loaded


def ingest_etf(store, offline=False):
    ensure_schema(store)
    (SNAP / "etf").mkdir(parents=True, exist_ok=True)
    out = {}
    jobs = [(t, "ishares", "csv", f"https://www.ishares.com/us/products/{p}/latest-holdings.csv") for t, p in ISHARES.items()] + \
           [(t, "spdr", "xlsx", SSGA.format(kind="holdings-daily", t=t.lower())) for t in SPDR] + \
           [(t, "vaneck", "xlsx", VANECK_URL.format(slug=slug, kind="holdings")) for t, (slug, _) in VANECK.items()] + \
           [(t, "vanguard", "json", f"https://investor.vanguard.com/api/investment-retail-webservice/{t}/portfolio-holding/bond") for t in VANGUARD]
    for fund, fam, ext, url in jobs:
        if not offline:  # today's file -> dated snapshot (a failed download just means no new day)
            try:
                raw = fetch(url, f"etf/{fund}_latest.{ext}", False, UA)
                asof = (parse_ishares(raw)[0] if fam == "ishares" else
                        parse_spdr_holdings(raw)[0] if fam == "spdr" else
                        parse_vaneck_holdings(raw)[0] if fam == "vaneck" else
                        parse_vanguard(raw)[0])
                _dated(fund, ext, raw, asof)
            except (RuntimeError, ValueError, KeyError, StopIteration) as e:
                out[fund] = f"failed: {type(e).__name__}: {e}"
                continue
        have = {r["asof"]: r["n_ytw"] for r in store.q(
            "SELECT asof, count(ytw) n_ytw FROM etf_hold WHERE fund=? GROUP BY asof", (fund,))}
        for p in sorted((SNAP / "etf").glob(f"{fund}_????-??-??.{ext}")):
            asof = p.stem.split("_")[1]
            # Re-parse iShares snapshots that were ingested before ytw/effective_date columns existed
            if asof in have and not (fam == "ishares" and have[asof] == 0):
                continue
            raw = p.read_bytes()
            if fam == "ishares":
                _, shares, hold = parse_ishares(raw)
                na = sum(h["value"] or 0 for h in hold)
                store.x("INSERT OR REPLACE INTO etf_fund VALUES(?,?,?,?,?,?)",
                        (fund, asof, "ishares", shares, na / shares if shares else None, na))
            elif fam == "spdr":
                hold = parse_spdr_holdings(raw)[1]
            elif fam == "vaneck":
                hold = parse_vaneck_holdings(raw)[1]
            else:
                hold = parse_vanguard(raw)[1]
            _store_hold(store, fund, asof, hold)
        out.setdefault(fund, store.q("SELECT count(DISTINCT asof) n, max(asof) last FROM etf_hold WHERE fund=?", (fund,))[0])
    # SPDR NAV / shares history -> daily flows back to inception
    for t in SPDR:
        try:
            raw = fetch(SSGA.format(kind="navhist", t=t.lower()), f"etf/{t}_navhist.xlsx", offline, UA)
        except RuntimeError:
            continue
        store.x("INSERT OR REPLACE INTO etf_fund VALUES(?,?,?,?,?,?)",
                [(t, d, "spdr", s, n, a) for d, s, n, a in parse_spdr_nav(raw)], many=True)
    # VanEck historical NAV & premium/discount
    from .credit import _put  # noqa: avoids an import cycle at module load
    for t, (slug, _) in VANECK.items():
        try:
            raw = fetch(VANECK_URL.format(slug=slug, kind="fundhistoprices"), f"etf/{t}_navhist.xlsx", offline, UA)
            vh = parse_vaneck_hist(raw)
        except (RuntimeError, ValueError, StopIteration):
            continue
        if vh:
            pd_s = pd.Series({d: pm for d, _, _, pm in vh if pm is not None}, dtype=float).sort_index()
            if len(pd_s) and t == "ANGL":
                _put(store, "ETF_ANGL_PREMDISC", pd_s, ETF_DESC["ETF_ANGL_PREMDISC"])
    for sid, funds in (("ETF_IG_FLOW_SPDR", [t for t, k in SPDR.items() if k == "IG"]),
                       ("ETF_HY_FLOW_SPDR", [t for t, k in SPDR.items() if k == "HY"]),
                       ("ETF_LOAN_FLOW_SPDR", [t for t, k in SPDR.items() if k == "LOAN"])):
        fl = flows(store, funds)
        if len(fl):
            _put(store, sid, fl.sum(axis=1, min_count=1).dropna().cumsum(), ETF_DESC[sid])
    out["price_history"] = ingest_etf_history(store, offline=offline)
    out["bond_spreads_recorded"] = record_bond_spreads(store)
    return out


def flows(store, funds):
    """Daily net flow USD mm per fund = change in shares outstanding x NAV. Columns = funds."""
    if not funds:
        return pd.DataFrame()
    df = pd.DataFrame(store.q(f"SELECT fund, asof, shares_out, nav FROM etf_fund WHERE fund IN ({','.join('?' * len(funds))})",
                              tuple(funds)))
    if df.empty:
        return df
    out = {}
    for f, g in df.groupby("fund"):
        g = g.sort_values("asof").set_index("asof")
        out[f] = g.shares_out.diff() * g.nav / 1e6
    return pd.DataFrame(out).sort_index()


# ---------------------------------------------------------------- analytics for agents
def etf_flows(store):
    """Per ETF: latest net flow, 5-day and 20-day net flows (USD mm) and assets. SPDR has history; iShares builds daily."""
    funds = [r["fund"] for r in store.q("SELECT DISTINCT fund FROM etf_fund")]
    fl = flows(store, funds)
    out = []
    for f in funds:
        s = fl[f].dropna() if f in fl else pd.Series(dtype=float)
        na = store.q("SELECT asof, net_assets FROM etf_fund WHERE fund=? ORDER BY asof DESC LIMIT 1", (f,))[0]
        out.append({"fund": f, "as_of": na["asof"], "net_assets_bn": round((na["net_assets"] or 0) / 1e9, 2),
                    "days_of_flow_history": len(s), "flow_1d_mm": round(float(s.iloc[-1]), 1) if len(s) else None,
                    "flow_5d_mm": round(float(s.tail(5).sum()), 1) if len(s) >= 5 else None,
                    "flow_20d_mm": round(float(s.tail(20).sum()), 1) if len(s) >= 20 else None})
    return out


def etf_activity(store, top=12):
    """Issuer-level net buying/selling by ETFs: change in par held between each fund's last two daily snapshots,
    summed across funds. Par (not market value) so price moves do not count as trading."""
    rows = []
    for (f,) in [(r["fund"],) for r in store.q("SELECT DISTINCT fund FROM etf_hold")]:
        d = [r["asof"] for r in store.q("SELECT DISTINCT asof FROM etf_hold WHERE fund=? ORDER BY asof DESC LIMIT 2", (f,))]
        if len(d) < 2:
            continue
        q = lambda a: pd.DataFrame(store.q("SELECT issuer, sum(par) par FROM etf_hold WHERE fund=? AND asof=? AND par>0 "
                                           "GROUP BY issuer", (f, a))).set_index("issuer")["par"]
        a, b = q(d[0]), q(d[1])
        ch = a.reindex(a.index.union(b.index), fill_value=0) - b.reindex(a.index.union(b.index), fill_value=0)
        rows.append(ch.rename(f"{f} {d[1]}..{d[0]}"))
    if not rows:
        return {"note": "needs two daily snapshots per fund; run ingest each business day"}
    m = pd.concat(rows, axis=1).fillna(0)
    tot = m.sum(axis=1) / 1e6
    fmt = lambda s: [{"issuer": k, "par_change_mm": round(float(v), 1)} for k, v in s.items()]
    return {"windows": list(m.columns), "net_bought": fmt(tot.nlargest(top)), "net_sold": fmt(tot.nsmallest(top))}


def _ust_curve(store, asof):
    """Return {tenor_years: yield_pct} as of `asof`, preferring same-day Treasury.gov curve then FRED series."""
    curve = {}
    has_live = store.has_table("ust_curve_daily")
    if has_live:
        dt = store.q("SELECT max(date) d FROM ust_curve_daily WHERE date<=?", (asof,))[0]["d"]
        if dt:
            for r in store.q("SELECT tenor_yr, rate FROM ust_curve_daily WHERE date=?", (dt,)):
                curve[float(r["tenor_yr"])] = float(r["rate"])
    for sid, yrs in UST.items():
        if yrs in curve:
            continue
        r = store.q("SELECT value FROM series WHERE sid=? AND date<=? ORDER BY date DESC LIMIT 1", (sid, asof))
        if r:
            curve[yrs] = float(r[0]["value"])
    return curve


def _compute_spreads_df(store, fund, asof):
    curve = _ust_curve(store, asof)
    if not curve:
        return pd.DataFrame(), curve
    x = sorted(curve)
    y = [curve[k] for k in x]
    df = pd.DataFrame(store.q(
        "SELECT cusip, issuer, sector, maturity, coupon, price, ytm, ytw, ytc, duration, mod_duration, "
        "real_duration, weight, is_144a, effective_date FROM etf_hold "
        "WHERE fund=? AND asof=? AND coalesce(ytw, ytm) IS NOT NULL AND duration>=0.5 AND asset_class='Fixed Income'",
        (fund, asof)))
    if df.empty:
        return df, curve
    df["yield_used"] = df["ytw"].combine_first(df["ytm"])
    df["call_risk"] = ((df["ytm"] - df["ytw"]) > 0.25).fillna(False).astype(int)
    df["spread_bp"] = 100.0 * (df["yield_used"] - np.interp(df["duration"], x, y))
    df["vs_sector_bp"] = df["spread_bp"] - df.groupby("sector")["spread_bp"].transform("median")
    return df, curve


def record_bond_spreads(store):
    """Persist daily per-bond YTW spread history into bond_spread_hist for all iShares snapshots."""
    ensure_schema(store)
    have = {(r["fund"], r["asof"]) for r in store.q("SELECT DISTINCT fund, asof FROM bond_spread_hist")}
    pairs = store.q("SELECT DISTINCT fund, asof FROM etf_hold WHERE coalesce(ytw, ytm) IS NOT NULL AND asset_class='Fixed Income'")
    n = 0
    for p in pairs:
        key = (p["fund"], p["asof"])
        if key in have:
            continue
        df, _ = _compute_spreads_df(store, p["fund"], p["asof"])
        if df.empty:
            continue
        rows = [(
            p["asof"], p["fund"], r.cusip, r.issuer, r.sector,
            None if pd.isna(r.price) else float(r.price),
            None if pd.isna(r.ytw) else float(r.ytw),
            None if pd.isna(r.ytm) else float(r.ytm),
            None if pd.isna(r.duration) else float(r.duration),
            None if pd.isna(r.mod_duration) else float(r.mod_duration),
            round(float(r.spread_bp), 2), round(float(r.vs_sector_bp), 2),
            int(r.call_risk), int(r.is_144a or 0), r.effective_date,
        ) for r in df.drop_duplicates("cusip").itertuples() if r.cusip]
        store.x("INSERT OR REPLACE INTO bond_spread_hist VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows, many=True)
        n += len(rows)
    return n


def bond_spreads(store, fund="USIG", top=10):
    """Per-bond spread over Treasuries = YTW (fallback YTM) minus the UST yield interpolated at the bond's
    effective duration across the full UST curve, with call-risk flagging when YTM - YTW > 25 bps."""
    ensure_schema(store)
    a = store.q("SELECT max(asof) d FROM etf_hold WHERE fund=? AND coalesce(ytw, ytm) IS NOT NULL", (fund,))[0]["d"]
    if not a:
        return {"note": f"no YTW/YTM data for {fund}"}
    df, curve = _compute_spreads_df(store, fund, a)
    if df.empty:
        return {"note": f"no eligible fixed-income bonds with duration>=0.5 for {fund} on {a}"}
    cols = ["cusip", "issuer", "sector", "maturity", "duration", "mod_duration", "ytw", "ytm", "spread_bp", "vs_sector_bp",
            "call_risk", "is_144a", "effective_date"]
    fmt = lambda z: [{k: (None if pd.isna(v) else (round(float(v), 2) if isinstance(v, (float, np.floating)) else v))
                      for k, v in rec.items()} for rec in z[cols].to_dict("records")]
    sec = df.groupby("sector").agg(bonds=("cusip", "size"), median_spread_bp=("spread_bp", "median")).round(1)
    return {
        "fund": fund, "as_of": a, "yield_basis": "YTW (fallback YTM)" if df["ytw"].notna().any() else "YTM",
        "ust_curve_pct": {str(round(k, 2)): round(v, 3) for k, v in sorted(curve.items())},
        "bonds": len(df), "median_spread_bp": round(float(df.spread_bp.median()), 1),
        "call_risk_bonds": int(df["call_risk"].sum()),
        "pct_144a": round(100.0 * float(df["is_144a"].fillna(0).mean()), 1),
        "by_sector": sec.reset_index().to_dict("records"),
        "cheapest_vs_sector": fmt(df.nlargest(top, "vs_sector_bp")),
        "richest_vs_sector": fmt(df.nsmallest(top, "vs_sector_bp")),
    }


def new_issues(store, days=30, fund=None, top=25):
    """Primary supply tracker: bonds whose iShares Effective Date falls within the last `days` calendar days."""
    ensure_schema(store)
    w = "AND h.fund=?" if fund else ""
    args = (fund,) if fund else ()
    latest = store.q(f"SELECT max(asof) d FROM etf_hold h WHERE effective_date IS NOT NULL {w}", args)[0]["d"]
    if not latest:
        return {"note": "no effective_date data ingested yet; run ingest to populate from iShares CSVs"}
    cutoff = (pd.Timestamp(latest) - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d")
    rows = store.q(
        f"SELECT h.cusip, max(h.issuer) issuer, max(h.sector) sector, max(h.effective_date) effective_date, "
        f"max(h.maturity) maturity, max(h.coupon) coupon, avg(coalesce(h.ytw, h.ytm)) ytw, avg(h.price) price, "
        f"max(h.is_144a) is_144a, sum(h.par)/1e6 par_held_mm, group_concat(DISTINCT h.fund) funds "
        f"FROM etf_hold h JOIN (SELECT fund, max(asof) asof FROM etf_hold GROUP BY fund) l USING(fund, asof) "
        f"WHERE h.asset_class='Fixed Income' AND h.effective_date>=? AND h.effective_date<=? {w} "
        f"GROUP BY h.cusip ORDER BY effective_date DESC, par_held_mm DESC",
        (cutoff, latest, *args))
    return {
        "as_of": latest, "window_days": days, "since": cutoff, "new_issues_count": len(rows),
        "pct_144a": round(100.0 * sum(1 for r in rows if r["is_144a"]) / max(1, len(rows)), 1),
        "total_etf_par_mm": round(sum(r["par_held_mm"] or 0 for r in rows), 1),
        "issues": [{**r, "ytw": round(r["ytw"], 2) if r["ytw"] is not None else None,
                    "price": round(r["price"], 2) if r["price"] is not None else None,
                    "par_held_mm": round(r["par_held_mm"], 2) if r["par_held_mm"] is not None else None}
                   for r in rows[:top]],
    }


def hy_term_structure(store):
    """HY spread & YTW term structure across the iBonds HY maturity ladder (IBHG-IBHL) and broad HY ETFs."""
    ensure_schema(store)
    out = []
    for fund, mat_yr in sorted(IBONDS_HY.items(), key=lambda kv: kv[1]):
        sp = bond_spreads(store, fund, top=1)
        if "note" in sp:
            continue
        a = sp["as_of"]
        agg = store.q(
            "SELECT sum(weight*coalesce(ytw,ytm))/nullif(sum(weight),0) w_ytw, "
            "sum(weight*duration)/nullif(sum(weight),0) w_dur, "
            "sum(weight*mod_duration)/nullif(sum(weight),0) w_moddur "
            "FROM etf_hold WHERE fund=? AND asof=? AND asset_class='Fixed Income' AND coalesce(ytw,ytm) IS NOT NULL",
            (fund, a))[0]
        out.append({
            "fund": fund, "maturity_year": mat_yr, "as_of": a, "bonds": sp["bonds"],
            "weighted_ytw_pct": round(agg["w_ytw"], 2) if agg["w_ytw"] is not None else None,
            "weighted_duration": round(agg["w_dur"], 2) if agg["w_dur"] is not None else None,
            "weighted_mod_duration": round(agg["w_moddur"], 2) if agg["w_moddur"] is not None else None,
            "median_spread_bp": sp["median_spread_bp"],
            "call_risk_bonds": sp["call_risk_bonds"],
        })
    return {"ladder": out} if out else {"note": "no iBonds HY holdings ingested yet (IBHG-IBHL)"}
