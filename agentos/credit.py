"""IG credit layer: DTCC public CDS trades, SEC N-PORT fund holdings/flows/cash, FINRA TRACE aggregates,
Federal Register rule counts, and derived equity-credit and CDS-cash basis series.

Market-wide daily series go into `series` and become backtestable features (Frame lags them one business day).
Issuer- and bond-level detail (CDS by reference entity, fund holdings by bond) goes into its own tables and
reaches the agents through credit_intel(): live context for ideas and briefs, not backtest features.
"""
import concurrent.futures as cf, json, os, re, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import pandas as pd

from .data import ISSUERS, SEC_UA, SNAP, fetch

SCHEMA = """
CREATE TABLE IF NOT EXISTS dtcc_seen(reg TEXT, date TEXT, PRIMARY KEY(reg, date));
CREATE TABLE IF NOT EXISTS cds_index(date TEXT, idx TEXT, expiry TEXT, level REAL, vol_mm REAL, trades INTEGER,
  PRIMARY KEY(date, idx));
CREATE TABLE IF NOT EXISTS cds_entity(date TEXT, entity TEXT, newt_mm REAL, term_mm REAL, trades INTEGER,
  PRIMARY KEY(date, entity));
CREATE TABLE IF NOT EXISTS nport_fund(fund TEXT, series_id TEXT, name TEXT, filed TEXT, period TEXT,
  net_assets REAL, cash_usd REAL, flows TEXT, PRIMARY KEY(fund, period));
CREATE TABLE IF NOT EXISTS nport_hold(fund TEXT, period TEXT, cusip TEXT, isin TEXT, lei TEXT, issuer TEXT,
  title TEXT, par REAL, value REAL, pct REAL, maturity TEXT, coupon REAL, asset_cat TEXT, issuer_cat TEXT);
CREATE INDEX IF NOT EXISTS nport_hold_fp ON nport_hold(fund, period);
"""

# ---------------------------------------------------------------- DTCC public price dissemination (CFTC + SEC SBSDR)
DTCC_START = "2024-07-01"  # DTCC keeps about 2.5 years of daily files; earlier dates return 403
DTCC_URL = "https://kgc0418-tdw-data-0.s3.amazonaws.com/{r}/eod/{R}_CUMULATIVE_CREDITS_{d}.zip"
DTCC_COLS = ["Action type", "Expiration Date", "Notional amount-Leg 1", "Notional currency-Leg 1", "Spread-Leg 1", "UPI FISN",
             "UPI Underlier Name", "Underlying Asset Name", "Underlier ID-Leg 1"]
CDX = {"CDX.NA.IG": "IG", "CDX.NA.HY": "HY"}

CREDIT_DESC = {
    "CDX_IG_5Y": "CDX.NA.IG on-the-run 5Y traded spread bp (DTCC public trades, daily median; from mid-2024; "
                 "small jump at each March/September roll)",
    "CDX_HY_PX": "CDX.NA.HY on-the-run 5Y traded price, points (DTCC; from mid-2024)",
    "CDX_IG_VOL": "CDX.NA.IG new-trade notional USD mm/day (DTCC, large trades capped; from mid-2024)",
    "CDX_HY_VOL": "CDX.NA.HY new-trade notional USD mm/day (DTCC, capped; from mid-2024)",
    "SNCDS_VOL": "single-name corporate CDS new-trade notional USD mm/day (SEC SBSDR via DTCC, capped; from mid-2024)",
    "CDX_CASH_BASIS": "CDX IG 5Y spread minus ICE BofA IG cash OAS, bp (synthetic vs cash basis; from mid-2024)",
    "CORR_SPX_IG_60": "60-day correlation of S&P 500 daily returns with IG OAS daily changes (equity-credit link)",
    "HY_CCC_BB_SPREAD": "ICE BofA CCC & Lower OAS minus BB OAS % (HY quality decompression spread)",
    "HY_IG_OAS_SPREAD": "ICE BofA US HY OAS minus IG OAS % (HY-IG credit compression/decompression)",
    "REG_FINREG": "count of Federal Register final and proposed rules from Fed, OCC, FDIC, SEC and Treasury (daily)",
}
COUNT_SERIES = {"REG_FINREG"}  # event counts: summed over the window, already lagged at ingest


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[,+]", "", regex=True), errors="coerce")


def entity_key(name, uid=None):
    """Normalise a CDS reference-entity name so 'ORACLE CORPORATION' and 'Oracle Corp.' match."""
    n = str(name or "").upper()
    if not n or n == "NAN" or re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}\d", n):  # missing or an ISIN: keep the identifier
        u = str(uid or "").upper()
        return u if u and u != "NAN" else (n if n != "NAN" else "UNIDENTIFIED")
    n = re.sub(r"[^A-Z0-9 ]", " ", n)
    n = re.sub(r"\b(THE|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LLC|PLC|LTD|LIMITED|HOLDINGS?|GROUP|SA|AG|NV)\b", " ", n)
    return " ".join(n.split())


def _dtcc_file(reg, d, offline):
    path = SNAP / "dtcc" / f"{reg}_{d}.zip"
    if not path.exists():
        if offline:
            return None
        try:
            r = httpx.get(DTCC_URL.format(r=reg.lower(), R=reg, d=d), timeout=60)
        except httpx.HTTPError:
            return None
        if r.status_code != 200:  # holiday, not yet published, or older than DTCC keeps
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)  # a published day's file does not change: never re-downloaded
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(z.open(z.namelist()[0]), dtype=str, usecols=lambda c: c in DTCC_COLS).reindex(columns=DTCC_COLS)


def _parse_cftc(df, day):
    x = df[(df["Action type"] == "NEWT") & (df["UPI FISN"] == "NA/CDS Corp Idx")  # excludes swaptions and tranches
           & (df["Notional currency-Leg 1"] == "USD")]
    out = []
    for name, k in CDX.items():
        y = x[x["UPI Underlier Name"] == name]
        if y.empty:
            continue
        exp = y["Expiration Date"].value_counts().idxmax()  # on-the-run 5Y = the most-traded maturity
        v = _num(y.loc[y["Expiration Date"] == exp, "Spread-Leg 1"]).dropna()
        if k == "IG":
            v = v[(v > 0) & (v < 0.1)] * 1e4  # decimal spread -> bp; drops mis-keyed prints
        else:  # HY trades on price, reported either as points or as points / 10000
            v = v.where(v > 1, v * 1e4)
            v = v[(v > 50) & (v < 150)]
        lvl = v.median() if len(v) >= 3 else None  # thin holiday sessions give no level
        out.append((day, k, exp, None if lvl is None else float(lvl), float(_num(y["Notional amount-Leg 1"]).sum() / 1e6), len(y)))
    return out


def _parse_sec(df, day):
    x = df[df["UPI FISN"].fillna("").str.startswith("NA/CDS Corp SN") & df["Action type"].isin(["NEWT", "TERM"])
           & (df["Notional currency-Leg 1"] == "USD")].copy()  # USD only: yen/euro notionals would swamp the sums
    if x.empty:
        return []
    x["entity"] = [entity_key(n, u) for n, u in zip(x["Underlying Asset Name"], x["Underlier ID-Leg 1"])]
    x["mm"] = _num(x["Notional amount-Leg 1"]) / 1e6
    g = x.groupby(["entity", "Action type"])["mm"].agg(["sum", "size"]).unstack(fill_value=0)
    rows = []
    for e, r in g.iterrows():
        s, n = r["sum"], r["size"]
        rows.append((day, e, float(s.get("NEWT", 0)), float(s.get("TERM", 0)), int(n.sum())))
    return rows


def ingest_dtcc(store, offline=False):
    seen = {(r["reg"], r["date"]) for r in store.q("SELECT reg, date FROM dtcc_seen")}
    days = [d.strftime("%Y_%m_%d") for d in pd.bdate_range(DTCC_START, pd.Timestamp.today().normalize())]
    todo = [(reg, d) for d in days for reg in ("CFTC", "SEC") if (reg, d) not in seen]

    def one(job):
        reg, d = job
        df = _dtcc_file(reg, d, offline)
        if df is None:
            return job, None
        day = d.replace("_", "-")
        return job, (_parse_cftc if reg == "CFTC" else _parse_sec)(df, day)

    with cf.ThreadPoolExecutor(8) as ex:
        for (reg, d), rows in ex.map(one, todo):
            if rows is None:
                continue
            store.x(f"INSERT OR REPLACE INTO {'cds_index' if reg == 'CFTC' else 'cds_entity'} VALUES"
                    f"({','.join('?' * (6 if reg == 'CFTC' else 5))})", rows, many=True)
            store.x("INSERT OR IGNORE INTO dtcc_seen VALUES(?,?)", (reg, d))
    # market-wide daily series
    ix = pd.DataFrame(store.q("SELECT * FROM cds_index"))
    if not ix.empty:
        for sid, k, col in [("CDX_IG_5Y", "IG", "level"), ("CDX_HY_PX", "HY", "level"),
                            ("CDX_IG_VOL", "IG", "vol_mm"), ("CDX_HY_VOL", "HY", "vol_mm")]:
            _put(store, sid, ix[ix.idx == k].set_index("date")[col])
    en = pd.DataFrame(store.q("SELECT date, sum(newt_mm) n, sum(term_mm) t FROM cds_entity GROUP BY date"))
    if not en.empty:
        en = en.set_index("date")
        _put(store, "SNCDS_VOL", en["n"])
        store.x("DELETE FROM series WHERE sid='SNCDS_NET'")  # dropped: 0.998 correlated with SNCDS_VOL
    return {"dtcc_days_new": len(todo), "cds_index_days": len(ix), "cds_entity_days": len(en)}


def _put(store, sid, s, desc=None):
    s = s.dropna()
    store.x("DELETE FROM series WHERE sid=?", (sid,))
    store.x("INSERT INTO series VALUES(?,?,?)", [(sid, str(d)[:10], float(v)) for d, v in s.items()], many=True)
    store.node(f"series:{sid}", "series", sid, desc=desc or CREDIT_DESC[sid])


def _series(store, sid):
    r = store.q("SELECT date, value FROM series WHERE sid=? ORDER BY date", (sid,))
    return pd.Series({x["date"]: x["value"] for x in r}, dtype=float)


def derive(store):
    """Cross-source series, computed from what is already stored (run after FRED and DTCC)."""
    spx, ig, cdx = _series(store, "SP500"), _series(store, "BAMLC0A0CM"), _series(store, "CDX_IG_5Y")
    j = pd.concat([spx.pct_change(fill_method=None), ig.diff()], axis=1, join="inner").dropna()
    if len(j) > 60:
        _put(store, "CORR_SPX_IG_60", j.iloc[:, 0].rolling(60).corr(j.iloc[:, 1]))
    b = pd.concat([cdx, ig * 100], axis=1, join="inner").dropna()
    if len(b):
        _put(store, "CDX_CASH_BASIS", b.iloc[:, 0] - b.iloc[:, 1])
    ccc, bb = _series(store, "BAMLH0A3HYC"), _series(store, "BAMLH0A1HYBB")
    cb = pd.concat([ccc, bb], axis=1, join="inner").dropna()
    if len(cb):
        _put(store, "HY_CCC_BB_SPREAD", cb.iloc[:, 0] - cb.iloc[:, 1])
    hy = _series(store, "BAMLH0A0HYM2")
    hi = pd.concat([hy, ig], axis=1, join="inner").dropna()
    if len(hi):
        _put(store, "HY_IG_OAS_SPREAD", hi.iloc[:, 0] - hi.iloc[:, 1])


# ---------------------------------------------------------------- SEC N-PORT: bond-level holdings, cash, monthly flows
# Quarterly public filings; everything is dated by FILING date (when the market could know it), not the period.
FUNDS = {  # ticker: (SEC series id, IG/HY, role). Series ids from sec.gov/files/company_tickers_mf.json
    "USIG": ("S000013699", "IG", "benchmark proxy: tracks the broad ICE BofA US Corporate index"),
    "LQD": ("S000004361", "IG", "passive, iBoxx liquid IG"),
    "IGIB": ("S000013698", "IG", "passive, intermediate IG"),
    "VCIT": ("S000026863", "IG", "passive, intermediate IG (Vanguard)"),
    "PIGIX": ("S000009688", "IG", "active IG credit (PIMCO)"),
    "VFIDX": ("S000002586", "IG", "active intermediate IG (Vanguard)"),
    "USHY": ("S000059297", "HY", "benchmark proxy: tracks the broad ICE BofA US High Yield (constrained) index"),
    "HYG": ("S000016772", "HY", "passive ETF, iBoxx liquid HY"),
    "JNK": ("S000019669", "HY", "passive ETF, Bloomberg HY very liquid (SPDR)"),
    "SJNK": ("S000036414", "HY", "passive ETF, short-term HY (SPDR)"),
    "SHYG": ("S000042353", "HY", "passive ETF, 0-5 year HY (iShares)"),
    "HYLB": ("S000044475", "HY", "passive ETF, HY (Xtrackers)"),
    "ANGL": ("S000036772", "HY", "passive ETF, fallen angels (VanEck)"),
    "FALN": ("S000054186", "HY", "passive ETF, fallen angels (iShares)"),
    "VWEHX": ("S000002584", "HY", "active HY corporate (Vanguard)"),
    "PHIYX": ("S000009685", "HY", "active HY (PIMCO)"),
    "PRHYX": ("S000002132", "HY", "active HY (T. Rowe Price)"),
    "AHITX": ("S000009230", "HY", "active HY (American Funds American High-Income)"),
    "OHYFX": ("S000003486", "HY", "active HY (JPMorgan)"),
    "FAGIX": ("S000007495", "HY", "active HY and equity (Fidelity Capital & Income)"),
    "SPHIX": ("S000017690", "HY", "active HY (Fidelity High Income)"),
    "LHYAX": ("S000007278", "HY", "active HY (Lord Abbett)"),
    "MWHYX": ("S000001149", "HY", "active HY (Metropolitan West)"),
}
BENCHES = {"IG": "USIG", "HY": "USHY"}
BENCH = BENCHES["IG"]
bench = lambda fund: BENCHES[FUNDS[fund][1]] if fund in FUNDS else BENCH
NPORT_FILINGS = 8        # active mutual funds: 2 years (8 quarters)
NPORT_FILINGS_HIST = 24  # core IG/HY index & ETF bond pricing panels: 6 full years (2020-2026)
NPORT_HIST_FUNDS = {"USIG", "LQD", "USHY", "HYG", "JNK", "SJNK", "SHYG", "ANGL", "FALN"}


def _strip(root):
    for el in root.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    return root


def parse_nport(xml):
    r = _strip(ET.fromstring(xml))
    g, f = r.find(".//genInfo"), r.find(".//fundInfo")
    num = lambda el, t: float(el.findtext(t) or 0)
    flows = {m: {k: float(v) for k, v in (f.find(f".//{m}Flow").attrib.items() if f.find(f".//{m}Flow") is not None else [])}
             for m in ("mon1", "mon2", "mon3")}
    hold = []
    for s in r.iter("invstOrSec"):
        isin = s.find("identifiers/isin")
        hold.append({"cusip": s.findtext("cusip"), "isin": isin.get("value") if isin is not None else None,
                     "lei": s.findtext("lei"), "issuer": s.findtext("name"), "title": s.findtext("title"),
                     "par": float(s.findtext("balance") or 0) if s.findtext("units") == "PA" else None,
                     "value": float(s.findtext("valUSD") or 0), "pct": float(s.findtext("pctVal") or 0),
                     "maturity": s.findtext("debtSec/maturityDt"), "coupon": float(s.findtext("debtSec/annualizedRt") or 0),
                     "asset_cat": s.findtext("assetCat"), "issuer_cat": s.findtext("issuerCat")})
        cc = s.find("securityLending/cashCollateralCondition")
        if s.findtext("securityLending/isCashCollateral") == "Y" or (cc is not None and cc.get("isCashCollateral") == "Y"):
            hold[-1]["asset_cat"] = "SL_COLLATERAL"  # reinvested securities-lending cash: owed back, not fund cash
    cash = num(f, "cshNotRptdInCorD") + sum(h["value"] for h in hold if h["asset_cat"] == "STIV")
    return {"series_id": g.findtext("seriesId"), "name": g.findtext("seriesName"), "period": g.findtext("repPdDate"),
            "net_assets": num(f, "netAssets"), "cash_usd": cash, "flows": flows, "holdings": hold}


def ingest_nport(store, offline=False, funds=None):
    h, n = {"User-Agent": SEC_UA}, 0
    target_funds = {k: v for k, v in FUNDS.items() if (funds is None or k in funds)}
    for fund, (sid, _, _) in target_funds.items():
        lim = NPORT_FILINGS_HIST if fund in NPORT_HIST_FUNDS else NPORT_FILINGS
        atom_name = f"nport/{sid}_40.atom" if lim > 10 else f"nport/{sid}.atom"
        try:
            atom = fetch(f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={sid}&type=NPORT-P"
                         f"&dateb=&owner=include&count=40&output=atom", atom_name, offline, h)
        except RuntimeError:
            # Fallback to existing 10-entry offline snapshot if offline and _40.atom isn't cached yet
            if offline and atom_name.endswith("_40.atom"):
                try:
                    atom = fetch("", f"nport/{sid}.atom", True, h)
                except RuntimeError:
                    continue
            else:
                continue
        entries = re.findall(rb"<filing-date>([^<]+)</filing-date>.*?<filing-href>([^<]+)</filing-href>", atom, re.S)
        for filed, href in entries[:lim]:
            filed, base = filed.decode(), href.decode().rsplit("/", 1)[0]
            snap = SNAP / "nport" / f"{sid}_{base.rsplit('/', 1)[-1]}.xml"
            try:  # a filing never changes: reuse the snapshot
                if not snap.exists() and not offline:
                    time.sleep(0.15)  # SEC fair access: under 10 requests a second
                xml = snap.read_bytes() if snap.exists() else fetch(f"{base}/primary_doc.xml", str(snap.relative_to(SNAP)), offline, h)
            except RuntimeError:
                continue
            p = parse_nport(xml)
            store.x("INSERT OR REPLACE INTO nport_fund VALUES(?,?,?,?,?,?,?,?)",
                    (fund, p["series_id"], p["name"], filed, p["period"], p["net_assets"], p["cash_usd"], json.dumps(p["flows"])))
            store.x("DELETE FROM nport_hold WHERE fund=? AND period=?", (fund, p["period"]))
            store.x("INSERT INTO nport_hold VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(fund, p["period"], *(x[k] for k in ("cusip", "isin", "lei", "issuer", "title", "par", "value", "pct",
                                                          "maturity", "coupon", "asset_cat", "issuer_cat"))) for x in p["holdings"]], many=True)
            n += 1
    return n


# ---------------------------------------------------------------- FINRA TRACE market aggregates (needs API credentials)
FINRA_DATASETS = {
    "BRD": "corporateMarketBreadth",
    "SNT": "corporateMarketSentiment",
    "B144": "corporate144AMarketBreadth",
    "S144": "corporate144AMarketSentiment",
    "CAP": "corporatesAndAgenciesCappedVolume",
    "TSY": "treasuryDailyAggregates",
    "SEC": "securitizedProductsCappedVolume",
}
# Category words -> sid tags. Anything else (church bonds, converts, ELNs) is dropped.
FINRA_ABBR = {"investment grade": "IG", "high yield": "HY", "all securities": "ALL", "customer buy": "CBUY",
              "customer sell": "CSELL", "inter-dealer": "IDLR", "affiliate buy": "ABUY", "affiliate sell": "ASELL"}
TSY_ABBR = {"Bills": "BILLS", "Nominal Coupons": "NOM", "TIPS": "TIPS", "FRNs": "FRN"}
FINRA_FEATURES = SNAP / "finra_features.json"  # written at ingest; research.py reads it to whitelist the series


def _finra_token():
    a, b = os.environ.get("FINRA_CLIENT_ID"), os.environ.get("FINRA_CLIENT_SECRET")
    if not (a and b):
        return None
    for user, pw in ((a, b), (b, a)):  # shortcut: the two values arrived unlabelled; drop the swap once confirmed
        r = httpx.post("https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token?grant_type=client_credentials",
                       auth=(user, pw), timeout=30)
        if r.status_code == 200:
            return r.json()["access_token"]
    raise RuntimeError(f"FINRA token request refused (HTTP {r.status_code}); check FINRA_CLIENT_ID/FINRA_CLIENT_SECRET")


def finra_series(ab, ds, rows):
    """FINRA rows -> {sid: (desc, daily/periodic Series)}. Handles breadth, sentiment (incl. 144A),
    corporate/agency capped block volume, Treasury daily aggregates, and securitized capped volume."""
    df = pd.DataFrame(rows)
    out = {}
    if df.empty:
        return out
    date = next(c for c in df.columns if "date" in c.lower())
    if ab == "CAP":
        for (grade, f144), g in df.groupby(["gradeCode", "144AFlag"]):
            if grade not in ("IG", "HY", "AGCY"):
                continue
            tag = f"{grade}_{'144A' if f144 == 'Y' else 'REG'}"
            g = g.groupby(date).sum(numeric_only=True).sort_index()
            if "totalVolumeQuantity" in g:
                out[f"FINRA_CAP_{tag}_TOTALVOL"] = (f"FINRA TRACE capped total volume ({grade}, 144A={f144}), USD bn",
                                                    (pd.to_numeric(g["totalVolumeQuantity"], errors="coerce") / 1e9).dropna())
            if "parGreaterThan25MillionQuantity" in g:
                out[f"FINRA_CAP_{tag}_BLOCK25M"] = (f"FINRA TRACE >$25M block par volume ({grade}, 144A={f144}), USD bn",
                                                    (pd.to_numeric(g["parGreaterThan25MillionQuantity"], errors="coerce") / 1e9).dropna())
            if "totalTradeCount" in g:
                out[f"FINRA_CAP_{tag}_TRADES"] = (f"FINRA TRACE capped trade count ({grade}, 144A={f144})",
                                                  pd.to_numeric(g["totalTradeCount"], errors="coerce").dropna())
        return out
    if ab == "TSY":
        for cat, g in df.groupby("productCategory"):
            tag = TSY_ABBR.get(cat)
            if not tag:
                continue
            g = g.groupby(date)[["dealerCustomerVolume", "atsInterdealerVolume"]].sum(min_count=1).sort_index()
            d2c = pd.to_numeric(g["dealerCustomerVolume"], errors="coerce").dropna()
            idlr = pd.to_numeric(g["atsInterdealerVolume"], errors="coerce").dropna()
            out[f"FINRA_TSY_{tag}_D2CVOL"] = (f"FINRA TRACE Treasury dealer-to-customer volume ({cat}), USD bn, daily", d2c)
            out[f"FINRA_TSY_{tag}_IDLRVOL"] = (f"FINRA TRACE Treasury ATS/interdealer volume ({cat}), USD bn, daily", idlr)
            tot = (d2c + idlr).replace(0, float("nan"))
            out[f"FINRA_TSY_{tag}_D2CSHARE"] = (f"FINRA TRACE Treasury D2C share of total volume ({cat}), daily", (d2c / tot).dropna())
        return out
    if ab == "SEC":
        for ptype, g in df.groupby("productType"):
            if ptype not in ("ABS", "MBS", "TBA"):
                continue
            s = pd.to_numeric(g.groupby(date)["averageTransactionCount"].sum(min_count=1), errors="coerce").sort_index().dropna()
            out[f"FINRA_SEC_{ptype}_AVGTRADES"] = (f"FINRA TRACE securitized capped average transaction count ({ptype})", s)
        return out
    cats = [c for c in df.columns if c != date and df[c].dtype == object]
    nums = [c for c in df.columns if c != date and c not in cats]
    for key, g in df.groupby(cats) if cats else [((), df)]:
        key = key if isinstance(key, tuple) else (key,)
        if not all(k in FINRA_ABBR for k in key):
            continue
        tag, label = "_".join(FINRA_ABBR[k] for k in key) or "ALL", "/".join(key) or "all"
        g = g.set_index(date).sort_index()
        for c in nums:
            out[f"FINRA_{ab}_{tag}_{c.upper()}"] = (f"FINRA TRACE {ds}: {c} ({label}), daily",
                                                    pd.to_numeric(g[c], errors="coerce").dropna())
        if {"advances", "declines"} <= set(nums):
            out[f"FINRA_{ab}_{tag}_ADVMINUSDEC"] = (f"FINRA TRACE {ds}: advances minus declines ({label}), daily",
                                                    (g["advances"] - g["declines"]).astype(float))
    if ab in ("SNT", "S144"):  # dealer-customer flow: customer buy minus customer sell volume, USD mm
        for t in ("IG", "HY", "ALL"):
            b, s = out.get(f"FINRA_{ab}_{t}_CBUY_TOTALVOLUME"), out.get(f"FINRA_{ab}_{t}_CSELL_TOTALVOLUME")
            if b and s:
                out[f"FINRA_{ab}_{t}_NETCUSTBUY"] = (
                    f"FINRA TRACE {'144A ' if ab == 'S144' else ''}customer buy minus sell volume ({t}), USD mm, daily",
                    (b[1] - s[1]).dropna())
    return out


def ingest_finra(store, offline=False):
    """FINRA TRACE corporate/144A/Treasury/securitized aggregates (public API, needs credentials) -> daily series;
    whitelisted via FINRA_FEATURES. Token never touches disk: only data responses are snapshotted."""
    token = None if offline else _finra_token()
    if token is None and not FINRA_FEATURES.exists():
        return "skipped: set FINRA_CLIENT_ID and FINRA_CLIENT_SECRET in .env"
    hdr = {"Authorization": f"Bearer {token}", "Accept": "application/json"} if token else None
    feats = {}
    for ab, ds in FINRA_DATASETS.items():
        rows, off = [], 0
        while True:
            try:
                raw = fetch(f"https://api.finra.org/data/group/fixedIncomeMarket/name/{ds}?limit=5000&offset={off}",
                            f"finra/{ds}_{off}.json", offline or not token, hdr)
            except RuntimeError:
                break
            page = json.loads(raw or b"[]")
            rows += page
            if len(page) < 5000:
                break
            off += 5000
        for sid, (desc, s) in finra_series(ab, ds, rows).items():
            store.x("DELETE FROM series WHERE sid=?", (sid,))
            store.x("INSERT INTO series VALUES(?,?,?)", [(sid, str(d)[:10], float(v)) for d, v in s.items()], many=True)
            feats[sid] = desc
            store.node(f"series:{sid}", "series", sid, desc=desc)
    FINRA_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    FINRA_FEATURES.write_text(json.dumps(feats, indent=1))
    return len(feats)


# ---------------------------------------------------------------- Federal Register: financial-regulation rule flow
FR_AGENCIES = ["federal-reserve-system", "comptroller-of-the-currency", "federal-deposit-insurance-corporation",
               "securities-and-exchange-commission", "treasury-department"]


def ingest_fedreg(store, offline=False, start=2010):
    dates = []
    for y in range(start, pd.Timestamp.today().year + 1):
        q = "&".join([f"conditions[agencies][]={a}" for a in FR_AGENCIES] + ["conditions[type][]=RULE", "conditions[type][]=PRORULE",
                      f"conditions[publication_date][gte]={y}-01-01", f"conditions[publication_date][lte]={y}-12-31",
                      "fields[]=publication_date", "per_page=1000"])
        page = 1
        while True:
            try:
                raw = fetch(f"https://www.federalregister.gov/api/v1/documents.json?{q}&page={page}",
                            f"fedreg/{y}_{page}.json", offline or (y < pd.Timestamp.today().year and (SNAP / f"fedreg/{y}_{page}.json").exists()))
            except RuntimeError:
                break
            d = json.loads(raw)
            dates += [r["publication_date"] for r in d.get("results", [])]
            if page >= d.get("total_pages", 0):
                break
            page += 1
    if not dates:
        return 0
    c = pd.Series(1, index=pd.to_datetime(dates)).groupby(level=0).sum()
    bdays = pd.bdate_range(f"{start}-01-01", pd.Timestamp.today().normalize())
    _put(store, "REG_FINREG", c.reindex(bdays, fill_value=0).shift(1).fillna(0))  # usable the next session
    return len(dates)


def ingest_credit(store, offline=False):
    store.executescript(SCHEMA)
    from .etf import ingest_etf
    out = {"dtcc": ingest_dtcc(store, offline), "nport_filings": ingest_nport(store, offline),
           "etf_issuer_sites": ingest_etf(store, offline),
           "fedreg_rules": ingest_fedreg(store, offline)}
    try:
        out["finra"] = ingest_finra(store, offline)
    except (RuntimeError, httpx.HTTPError, ValueError) as e:  # bad credentials must not stop the rest of ingest
        out["finra"] = f"failed: {e}"
    from .refdata import ingest_refdata  # imports this module
    try:
        out["refdata"] = ingest_refdata(store, offline)
    except (RuntimeError, httpx.HTTPError, ValueError, KeyError) as e:  # reference links are context, not features
        out["refdata"] = f"failed: {e}"
    from .ratings import ingest_ratings
    try:
        out["ratings"] = ingest_ratings(store, offline)
    except (RuntimeError, ValueError, KeyError) as e:
        out["ratings"] = f"failed: {e}"
    from .fundamentals import ingest_fundamentals
    try:
        out["fundamentals"] = ingest_fundamentals(store, offline)
    except (RuntimeError, httpx.HTTPError, ValueError, KeyError) as e:
        out["fundamentals"] = f"failed: {e}"
    from .social import ingest_social
    try:
        out["social"] = ingest_social(store, offline)
    except (RuntimeError, httpx.HTTPError, ValueError, KeyError) as e:
        out["social"] = f"failed: {e}"
    from .cross_sectional import ingest_equity_history
    try:
        out["equity_hist"] = ingest_equity_history(store, offline)
    except (RuntimeError, ValueError, KeyError) as e:
        out["equity_hist"] = f"failed: {e}"
    derive(store)
    return out


# ---------------------------------------------------------------- analytics for agents (live context)
def cds_activity(store, days=5, top=12):
    """Reference entities with the most new single-name CDS trading over the last `days` file dates, against their
    own trailing 60-day daily average. Public data shows almost no terminations (compression is not disseminated),
    so this is gross new trading, not the change in CDS outstanding, and trade direction is not public."""
    d = [r["date"] for r in store.q("SELECT DISTINCT date FROM cds_entity ORDER BY date DESC LIMIT ?", (days + 60,))]
    if len(d) <= days:
        return {"note": "no DTCC single-name data ingested"}
    recent, base = d[:days], d[days:]
    df = pd.DataFrame(store.q(f"SELECT * FROM cds_entity WHERE date >= ?", (d[-1],)))
    df["net"] = df.newt_mm - df.term_mm
    r = df[df.date.isin(recent)].groupby("entity")[["newt_mm", "term_mm", "net", "trades"]].sum()
    b = df[df.date.isin(base)].groupby("entity")["newt_mm"].sum() / len(base)
    r["vol_vs_60d_avg"] = (r.newt_mm / days) / b.reindex(r.index).replace(0, float("nan"))
    r = r.drop("UNIDENTIFIED", errors="ignore")
    names = {entity_key(n): f"issuer:{c}" for c, n, _, _ in ISSUERS}
    out = lambda x: [{"entity": e, "issuer_node": names.get(e), **{k: round(float(v), 2) for k, v in row.items() if v == v}}
                     for e, row in x.iterrows()]
    return {"window": f"{recent[-1]}..{recent[0]}", "units": "USD mm, large trades capped",
            "caveat": "gross new trading, direction unknown; not the change in CDS outstanding",
            "most_new_trading": out(r.nlargest(top, "newt_mm")),
            "unusual_volume": out(r[r.newt_mm >= 25].nlargest(top, "vol_vs_60d_avg"))}


def fund_flows(store):
    """Per fund: latest N-PORT cash, monthly creations/redemptions, and cash cover of a month of redemptions."""
    out = []
    for fund in FUNDS:
        f = store.q("SELECT * FROM nport_fund WHERE fund=? ORDER BY period DESC LIMIT 2", (fund,))
        if not f:
            continue
        cur, fl = f[0], json.loads(f[0]["flows"])
        red = [m.get("redemption", 0) for m in fl.values()]
        net = [m.get("sales", 0) + m.get("reinvestment", 0) - m.get("redemption", 0) for m in fl.values()]
        cash_pct = 100 * cur["cash_usd"] / cur["net_assets"] if cur["net_assets"] else None
        prev_pct = 100 * f[1]["cash_usd"] / f[1]["net_assets"] if len(f) > 1 and f[1]["net_assets"] else None
        out.append({"fund": fund, "class": FUNDS[fund][1], "role": FUNDS[fund][2],
                    "note": "ETF redemptions are mostly in kind; cash cover matters for mutual funds" if "ETF" in (cur["name"] or "") else None, "name": cur["name"], "period": cur["period"], "filed": cur["filed"],
                    "net_assets_bn": round(cur["net_assets"] / 1e9, 2), "cash_pct": cash_pct and round(cash_pct, 2),
                    "cash_pct_chg_qoq": round(cash_pct - prev_pct, 2) if cash_pct and prev_pct else None,
                    "net_flows_bn_by_month": [round(x / 1e9, 3) for x in net],
                    "redemptions_pct_na_last_month": round(100 * red[-1] / cur["net_assets"], 2) if cur["net_assets"] else None,
                    "months_of_redemptions_covered_by_cash": round(cur["cash_usd"] / (sum(red) / 3), 2) if sum(red) else None})
    return out


def _issuer_w(store, fund, period):
    df = pd.DataFrame(store.q("SELECT coalesce(nullif(lei,'N/A'), issuer) k, issuer, pct FROM nport_hold "
                              "WHERE fund=? AND period=? AND asset_cat='DBT' AND issuer_cat='CORP'", (fund, period)))
    return df.groupby("k").agg(issuer=("issuer", "first"), pct=("pct", "sum")) if not df.empty else None


def positioning(store, fund, top=10):
    """Corporate issuer active weights (fund % minus benchmark-proxy %) and their quarter-on-quarter change.
    IG funds are measured against USIG, HY funds against USHY. Holdings outside the corporate benchmark
    (Treasuries, sovereigns, securitised) are one separate bucket."""
    BENCH = bench(fund)
    pf = [r["period"] for r in store.q("SELECT period FROM nport_fund WHERE fund=? ORDER BY period DESC LIMIT 2", (fund,))]
    pb = [r["period"] for r in store.q("SELECT period FROM nport_fund WHERE fund=? ORDER BY period DESC LIMIT 2", (BENCH,))]
    if len(pf) < 2 or len(pb) < 2:
        return {"note": f"need two N-PORT periods for {fund} and {BENCH}"}
    act = []
    for f, b in zip(pf, pb):
        fw, bw = _issuer_w(store, fund, f), _issuer_w(store, BENCH, b)
        a = fw["pct"].reindex(fw.index.union(bw.index), fill_value=0) - bw["pct"].reindex(fw.index.union(bw.index), fill_value=0)
        act.append((a, pd.concat([fw["issuer"], bw["issuer"]]).groupby(level=0).first()))
    (now_, names), (prev, _) = act
    d = pd.DataFrame({"issuer": names, "active_pct": now_, "chg_pct": now_ - prev.reindex(now_.index, fill_value=0)})
    rows = lambda x: [{"issuer": r.issuer, "active_weight_pct": round(r.active_pct, 3), "change_pct": round(r.chg_pct, 3)}
                      for r in x.itertuples()]
    off = store.q("SELECT sum(pct) p FROM nport_hold WHERE fund=? AND period=? AND coalesce(issuer_cat,'')!='CORP' "
                  "AND asset_cat!='SL_COLLATERAL'", (fund, pf[0]))[0]["p"]
    return {"fund": fund, "benchmark_proxy": BENCH, "periods": {"fund": pf, "benchmark": pb},
            "non_corporate_holdings_pct": round(off or 0, 2),
            "largest_overweights": rows(d.nlargest(top, "active_pct")), "largest_underweights": rows(d.nsmallest(top, "active_pct")),
            "biggest_adds_vs_benchmark": rows(d.nlargest(top, "chg_pct")), "biggest_cuts_vs_benchmark": rows(d.nsmallest(top, "chg_pct"))}


def bond_moves(store, fund="USIG", top=10):
    """Bond price (value / par) change between the last two N-PORT periods: evaluated month-end prices."""
    p = [r["period"] for r in store.q("SELECT period FROM nport_fund WHERE fund=? ORDER BY period DESC LIMIT 2", (fund,))]
    if len(p) < 2:
        return {"note": f"need two N-PORT periods for {fund}"}
    q = lambda per: pd.DataFrame(store.q("SELECT cusip, issuer, title, maturity, coupon, 100*value/par px FROM nport_hold "
                                         "WHERE fund=? AND period=? AND par>0 AND asset_cat='DBT'", (fund, per))).drop_duplicates("cusip").set_index("cusip")
    a, b = q(p[0]), q(p[1])
    a["px_chg"] = a.px - b.px.reindex(a.index)
    a = a.dropna(subset=["px_chg"])
    rows = lambda x: [{"cusip": c, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}} for c, r in x.iterrows()]
    return {"fund": fund, "periods": p, "bonds_matched": len(a), "median_px_chg": round(float(a.px_chg.median()), 3),
            "worst": rows(a.nsmallest(top, "px_chg")), "best": rows(a.nlargest(top, "px_chg"))}


def credit_intel(store, section, fund=None, query=None):
    from . import cross_sectional as CS, etf, fundamentals, rates, ratings, refdata, social
    if section == "etf_flows":
        return etf.etf_flows(store)
    if section == "etf_activity":
        return etf.etf_activity(store)
    if section == "bond_spreads":
        return etf.bond_spreads(store, fund or "USIG")
    if section == "new_issues":
        return etf.new_issues(store, fund=fund)
    if section == "hy_term":
        return etf.hy_term_structure(store)
    if section == "funding":
        return rates.funding_and_curve(store)
    if section == "ratings":
        return ratings.rating_summary(store)
    if section == "fundamentals":
        return fundamentals.leverage_screen(store, cls=query)
    if section == "social":
        return social.social_feed(store, query=query)
    if section == "merton":
        return CS.merton_signals(store)
    if section == "curve_rv":
        return CS.curve_rv_screen(store, fund=fund or "HYG")
    if section == "alpha_radar":
        return CS.alpha_radar(store, fund=fund or "HYG")
    if section == "cds":
        return cds_activity(store)
    if section == "flows":
        return fund_flows(store)
    if section == "positioning":
        return positioning(store, fund or "PIGIX")
    if section == "bonds":
        return bond_moves(store, fund or "USIG")
    if section == "issuers":
        return refdata.issuers(store, query.upper() if query and query.upper() in ("IG", "HY") else None)
    if section == "issuer":
        return refdata.issuer_profile(store, query or fund)
    raise ValueError("section must be cds, flows, positioning, bonds, etf_flows, etf_activity, bond_spreads, "
                     "new_issues, hy_term, funding, ratings, fundamentals, social, merton, curve_rv, alpha_radar, "
                     "issuers or issuer")
