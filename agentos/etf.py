"""ETF holdings and flows straight from issuer websites (ETFs publish full holdings daily under SEC Rule 6c-11).

iShares : daily holdings CSV (par, price, YTM, duration, sector, CUSIP) and shares outstanding. Latest day only,
          so history builds up one snapshot per ingest: run ingest every business day.
SPDR    : daily holdings xlsx, plus NAV and shares-outstanding history back to inception (daily flow backfill).
Vanguard: month-end holdings from its public fund API (daily files are not published for its bond ETFs).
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
}
SPDR = {"SPBO": "IG", "SPSB": "IG", "SPIB": "IG", "SPLB": "IG", "JNK": "HY", "SJNK": "HY"}
VANGUARD = ["VCIT", "VCSH", "VCLT", "VTC"]
SSGA = "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/{kind}-us-en-{t}.xlsx"

SCHEMA = """
CREATE TABLE IF NOT EXISTS etf_hold(fund TEXT, asof TEXT, cusip TEXT, isin TEXT, issuer TEXT, sector TEXT,
  asset_class TEXT, par REAL, value REAL, weight REAL, price REAL, ytm REAL, duration REAL, maturity TEXT, coupon REAL);
CREATE INDEX IF NOT EXISTS etf_hold_fa ON etf_hold(fund, asof);
CREATE TABLE IF NOT EXISTS etf_fund(fund TEXT, asof TEXT, family TEXT, shares_out REAL, nav REAL, net_assets REAL,
  PRIMARY KEY(fund, asof));
"""
ETF_DESC = {
    "ETF_IG_FLOW_SPDR": "cumulative net creations minus redemptions, USD mm, SPDR IG corporate ETFs (SPBO SPSB SPIB SPLB); "
                        "change over a window = net flow in that window (daily NAV x change in shares)",
    "ETF_HY_FLOW_SPDR": "cumulative net flow USD mm, SPDR HY ETFs JNK and SJNK (daily)",
}


def _f(x):
    """'1,234.5' / '-' / '' / number -> float or None."""
    if x is None or isinstance(x, (int, float)):
        return x
    x = str(x).replace(",", "").strip()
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
    hold = [{"cusip": r["CUSIP"], "isin": r["ISIN"], "issuer": r["Name"], "sector": r["Sector"],
             "asset_class": r["Asset Class"], "par": _f(r["Par Value"]), "value": _f(r["Market Value"]),
             "weight": _f(r["Weight (%)"]), "price": _f(r.get("Price")), "ytm": _f(r["YTM (%)"]),
             "duration": _f(r["Duration"]), "maturity": r["Maturity"], "coupon": _f(r["Coupon (%)"])} for r in body]
    return asof, _f(head.get("Shares Outstanding")), hold


def _xlsx_rows(raw):
    return list(openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True).active.iter_rows(values_only=True))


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
        hold.append({"cusip": ident[2:11] if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}\d", ident) else ident,
                     "isin": ident if len(ident) == 12 else None, "issuer": d["Name"], "sector": None,
                     "asset_class": None, "par": par, "value": mv, "weight": _f(d.get("Weight")),  # SPDR already quotes percent
                     "price": 100 * mv / par if par and mv else None, "ytm": None, "duration": None,
                     "maturity": str(d.get("Maturity") or ""), "coupon": _f(d.get("Coupon"))})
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


def parse_vanguard(raw):
    d = json.loads(raw)
    ent = d["fund"]["entity"]
    asof = d["asOfDate"][:10]
    hold = [{"cusip": e.get("cusip"), "isin": e.get("isin"), "issuer": e.get("shortName"), "sector": None,
             "asset_class": None, "par": _f(e.get("faceAmount")), "value": _f(e.get("marketValue")),
             "weight": _f(e.get("percentWeight")), "price": None, "ytm": None, "duration": None,
             "maturity": e.get("maturityDate"), "coupon": _f(e.get("couponRate"))} for e in ent]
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
    store.x("INSERT INTO etf_hold VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(fund, asof, *(h[k] for k in ("cusip", "isin", "issuer", "sector", "asset_class", "par", "value", "weight",
                                            "price", "ytm", "duration", "maturity", "coupon"))) for h in hold], many=True)


def ingest_etf(store, offline=False):
    store.db.executescript(SCHEMA)
    (SNAP / "etf").mkdir(parents=True, exist_ok=True)
    out = {}
    jobs = [(t, "csv", f"https://www.ishares.com/us/products/{p}/latest-holdings.csv") for t, p in ISHARES.items()] + \
           [(t, "xlsx", SSGA.format(kind="holdings-daily", t=t.lower())) for t in SPDR] + \
           [(t, "json", f"https://investor.vanguard.com/api/investment-retail-webservice/{t}/portfolio-holding/bond") for t in VANGUARD]
    for fund, ext, url in jobs:
        if not offline:  # today's file -> dated snapshot (a failed download just means no new day)
            try:
                raw = fetch(url, f"etf/{fund}_latest.{ext}", False, UA)
                asof = (parse_ishares(raw)[0] if ext == "csv" else parse_spdr_holdings(raw)[0] if ext == "xlsx"
                        else parse_vanguard(raw)[0])
                _dated(fund, ext, raw, asof)
            except (RuntimeError, ValueError, KeyError, StopIteration) as e:
                out[fund] = f"failed: {type(e).__name__}: {e}"
                continue
        have = {r["asof"] for r in store.q("SELECT DISTINCT asof FROM etf_hold WHERE fund=?", (fund,))}
        for p in sorted((SNAP / "etf").glob(f"{fund}_????-??-??.{ext}")):
            asof = p.stem.split("_")[1]
            if asof in have:
                continue
            raw = p.read_bytes()
            if ext == "csv":
                _, shares, hold = parse_ishares(raw)
                na = sum(h["value"] or 0 for h in hold)
                store.x("INSERT OR REPLACE INTO etf_fund VALUES(?,?,?,?,?,?)",
                        (fund, asof, "ishares", shares, na / shares if shares else None, na))
            else:
                hold = (parse_spdr_holdings(raw) if ext == "xlsx" else parse_vanguard(raw))[1]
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
    from .credit import _put  # noqa: avoids an import cycle at module load
    for sid, funds in (("ETF_IG_FLOW_SPDR", [t for t, k in SPDR.items() if k == "IG"]),
                       ("ETF_HY_FLOW_SPDR", [t for t, k in SPDR.items() if k == "HY"])):
        fl = flows(store, funds)
        if len(fl):
            _put(store, sid, fl.sum(axis=1, min_count=1).dropna().cumsum(), ETF_DESC[sid])
    return out


def flows(store, funds):
    """Daily net flow USD mm per fund = change in shares outstanding x NAV. Columns = funds."""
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


UST = {"DGS1": 1, "DGS2": 2, "DGS5": 5, "DGS10": 10, "DGS30": 30}


def bond_spreads(store, fund="USIG", top=10):
    """Per-bond spread over Treasuries = YTM minus the UST yield interpolated at the bond's duration (FRED curve),
    with each bond's gap to its sector median: cheap/rich relative value. iShares funds only (they report YTM)."""
    a = store.q("SELECT max(asof) d FROM etf_hold WHERE fund=? AND ytm IS NOT NULL", (fund,))[0]["d"]
    if not a:
        return {"note": f"no YTM data for {fund}"}
    curve = {}
    for sid, yrs in UST.items():
        r = store.q("SELECT value FROM series WHERE sid=? AND date<=? ORDER BY date DESC LIMIT 1", (sid, a))
        if r:
            curve[yrs] = r[0]["value"]
    x = sorted(curve)
    df = pd.DataFrame(store.q("SELECT cusip, issuer, sector, maturity, coupon, price, ytm, duration, weight FROM etf_hold "
                              "WHERE fund=? AND asof=? AND ytm IS NOT NULL AND duration>=0.5 AND asset_class='Fixed Income'", (fund, a)))
    # duration < 0.5: bonds about to be called or mature, where yield-to-maturity is noise
    df["spread_bp"] = 100 * (df.ytm - np.interp(df.duration, x, [curve[k] for k in x]))
    df["vs_sector_bp"] = df.spread_bp - df.groupby("sector").spread_bp.transform("median")
    rows = lambda z: z[["cusip", "issuer", "sector", "maturity", "duration", "spread_bp", "vs_sector_bp"]].round(2).to_dict("records")
    sec = df.groupby("sector").agg(bonds=("cusip", "size"), median_spread_bp=("spread_bp", "median")).round(1)
    return {"fund": fund, "as_of": a, "ust_curve_pct": curve, "bonds": len(df),
            "median_spread_bp": round(float(df.spread_bp.median()), 1), "by_sector": sec.reset_index().to_dict("records"),
            "cheapest_vs_sector": rows(df.nlargest(top, "vs_sector_bp")), "richest_vs_sector": rows(df.nsmallest(top, "vs_sector_bp"))}
