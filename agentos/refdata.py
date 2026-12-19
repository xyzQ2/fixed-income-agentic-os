"""Issuer reference, free sources only: bond CUSIP -> issuer (first 6 CUSIP characters) -> OpenFIGI issuer ticker
-> SEC CIK -> SIC industry, recent 8-K filings and issuer-tagged news. The bond universe is every corporate bond in
the ETF and N-PORT holdings already ingested; there is no licensed CUSIP master. Index membership = weight in the
USIG (IG) and USHY (HY) holdings files, the benchmark proxies.

Linked issuers stay out of data.ISSUERS on purpose: that list fixes the panel behind the EDGAR_* count features, and
widening it would rewrite their history under trials already scored."""
import hashlib, json, os, re, time, xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import httpx
import pandas as pd

from .credit import FUNDS, entity_key
from .data import ISSUERS, ITEM_EVENTS, SEC_UA, fetch
from .store import now

SCHEMA = """
CREATE TABLE IF NOT EXISTS issuer_ref(cusip6 TEXT PRIMARY KEY, name TEXT, sample_cusip TEXT, sector TEXT, cls TEXT,
  ig_mv REAL, hy_mv REAL, ig_index_pct REAL, hy_index_pct REAL, n_bonds INTEGER, funds TEXT,
  figi_ticker TEXT, figi_name TEXT, ticker TEXT, cik INTEGER, sec_name TEXT, sic TEXT, sic_desc TEXT, mapped TEXT);
"""
FIGI_URL = "https://api.openfigi.com/v3/mapping"
NEWS_TOP = {"HY": 20, "IG": 10}  # issuer-specific news queries per run, largest holdings first
EDGAR_DAYS = 365  # 8-K window for linked issuers


def universe(store):
    """One row per issuer (CUSIP6): name, sector, IG/HY market value held, index weights, funds holding it.
    Latest snapshot per fund only."""
    etf = pd.DataFrame(store.q(
        "SELECT h.fund, h.cusip, h.issuer, h.sector, h.value, h.weight FROM etf_hold h JOIN "
        "(SELECT fund, max(asof) asof FROM etf_hold GROUP BY fund) l USING(fund, asof) "
        "WHERE length(h.cusip)=9 AND coalesce(h.value,0)>0"))
    npt = pd.DataFrame(store.q(
        "SELECT h.fund, h.cusip, h.issuer, NULL sector, h.value, h.pct weight FROM nport_hold h JOIN "
        "(SELECT fund, max(period) period FROM nport_fund GROUP BY fund) l USING(fund, period) "
        "WHERE h.asset_cat='DBT' AND h.issuer_cat='CORP' AND length(h.cusip)=9 AND h.value>0"))
    df = pd.concat([etf, npt], ignore_index=True)
    if df.empty:
        return df
    df["cusip6"] = df.cusip.str[:6]
    hy_etfs = {"HYG", "USHY", "SHYG", "FALN", "HYBB", "HYDB", "HYGH", "JNK", "SJNK", "ANGL", "SRLN",
               "IBHG", "IBHH", "IBHI", "IBHJ", "IBHK", "IBHL"}
    df["cls"] = df.fund.map(lambda f: "HY" if f in hy_etfs else FUNDS.get(f, (None, "IG"))[1])
    df["issuer"] = df.issuer.fillna("").str.replace(r"\s+(144A|REGS|MTN)\b.*$", "", regex=True).str.strip()
    g = df.groupby("cusip6")
    out = pd.DataFrame({
        "name": g.issuer.agg(lambda s: s[s != ""].mode().iat[0] if (s != "").any() else ""),
        "sample_cusip": g.cusip.first(),
        "sector": g.sector.agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else None),
        "ig_mv": df[df.cls == "IG"].groupby("cusip6").value.sum(),
        "hy_mv": df[df.cls == "HY"].groupby("cusip6").value.sum(),
        "ig_index_pct": df[df.fund == "USIG"].groupby("cusip6").weight.sum(),
        "hy_index_pct": df[df.fund == "USHY"].groupby("cusip6").weight.sum(),
        "n_bonds": g.cusip.nunique(),
        "funds": g.fund.agg(lambda s: ",".join(sorted(set(s)))),
    }).fillna({"ig_mv": 0, "hy_mv": 0, "ig_index_pct": 0, "hy_index_pct": 0})
    out["cls"] = (out.hy_mv > out.ig_mv).map({True: "HY", False: "IG"})
    return out.reset_index()


def figi_root(item):
    """One OpenFIGI mapping result -> (Bloomberg issuer ticker, issuer name). A corporate bond's ticker is
    'ROOT coupon maturity'; ROOT is the issuer's equity ticker when it has listed stock."""
    d = (item or {}).get("data") or []
    if not d:
        return None, None
    return (d[0].get("ticker") or "").split(" ")[0] or None, d[0].get("name")


def _openfigi(cusips):
    """POST to OpenFIGI with backoff. Without a key: 10 jobs a request, 25 requests a minute."""
    key = os.environ.get("OPENFIGI_API_KEY")
    hdr = {"Content-Type": "application/json", **({"X-OPENFIGI-APIKEY": key} if key else {})}
    for wait in (0, 10, 30, 60):
        time.sleep(wait)
        r = httpx.post(FIGI_URL, json=[{"idType": "ID_CUSIP", "idValue": c} for c in cusips], headers=hdr, timeout=30)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
    r.raise_for_status()


def sec_tickers(offline=False):
    raw = fetch("https://www.sec.gov/files/company_tickers.json", "sec_company_tickers.json", offline, {"User-Agent": SEC_UA})
    return {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in json.loads(raw).values()}


def link(store, offline=False, limit=None):
    """Refresh holdings-derived columns for every issuer; OpenFIGI-map only issuers never mapped before.
    shortcut: a failed or empty OpenFIGI answer is never retried; clear issuer_ref.mapped to retry."""
    store.db.executescript(SCHEMA)
    u = universe(store)
    if u.empty:
        return {"issuers": 0}
    cols = ["name", "sample_cusip", "sector", "cls", "ig_mv", "hy_mv", "ig_index_pct", "hy_index_pct", "n_bonds", "funds"]
    store.x(f"INSERT INTO issuer_ref(cusip6,{','.join(cols)}) VALUES(?{',?' * len(cols)}) ON CONFLICT(cusip6) DO UPDATE SET "
            + ",".join(f"{c}=excluded.{c}" for c in cols),
            [(r.cusip6, *(getattr(r, c).item() if hasattr(getattr(r, c), "item") else getattr(r, c) for c in cols))
             for r in u.itertuples()], many=True)
    todo = [(r["cusip6"], r["sample_cusip"]) for r in store.q(
        "SELECT cusip6, sample_cusip FROM issuer_ref WHERE mapped IS NULL ORDER BY ig_mv+hy_mv DESC")][:limit]
    batch = 100 if os.environ.get("OPENFIGI_API_KEY") else 10
    pause = 0.25 if batch == 100 else 2.5
    n_new = 0
    for i in range(0, 0 if offline else len(todo), batch):
        chunk = todo[i:i + batch]
        try:
            res = _openfigi([c for _, c in chunk])
        except httpx.HTTPError as e:
            return {"issuers": len(u), "figi_mapped_now": n_new, "figi_error": str(e)[:200]}
        for (c6, _), item in zip(chunk, res):
            root, fname = figi_root(item)
            store.x("UPDATE issuer_ref SET figi_ticker=?, figi_name=?, mapped=? WHERE cusip6=?", (root, fname, now(), c6))
            n_new += 1
        time.sleep(pause)
    tick = sec_tickers(offline)
    for r in store.q("SELECT cusip6, figi_ticker FROM issuer_ref WHERE figi_ticker IS NOT NULL"):
        cik, title = tick.get(r["figi_ticker"].replace("/", "-").upper(), (None, None))
        store.x("UPDATE issuer_ref SET ticker=?, cik=?, sec_name=? WHERE cusip6=?",
                (r["figi_ticker"] if cik else None, cik, title, r["cusip6"]))
    s = store.q("SELECT count(*) n, count(figi_ticker) figi, count(cik) cik, count(DISTINCT cik) ciks FROM issuer_ref")[0]
    return {"issuers": s["n"], "figi_mapped_now": n_new, "with_figi_ticker": s["figi"], "with_sec_cik": s["cik"], "distinct_ciks": s["ciks"]}


def ingest_filings(store, offline=False):
    """Recent 8-Ks and SIC industry for every linked CIK -> docs (source edgar_8k_ref) and issuer nodes.
    Issuers already in data.ISSUERS keep their curated node. shortcut: refetches every CIK each run (~0.3s each),
    move to an If-Modified-Since check if ingest time matters."""
    h, rows, n = {"User-Agent": SEC_UA}, [], 0
    curated = {c for c, *_ in ISSUERS}
    since = (pd.Timestamp.today() - pd.Timedelta(days=EDGAR_DAYS)).strftime("%Y-%m-%d")
    for r in store.q("SELECT cik, max(sec_name) sec_name, group_concat(cusip6) c6, max(ticker) ticker, max(cls) cls "
                     "FROM issuer_ref WHERE cik IS NOT NULL GROUP BY cik ORDER BY sum(ig_mv+hy_mv) DESC"):
        cik = r["cik"]
        try:
            if not offline:
                time.sleep(0.12)  # SEC fair access: under 10 requests a second
            sub = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"edgar_ref/{cik}.json", offline, h))
        except (RuntimeError, ValueError):
            continue
        n += 1
        store.x("UPDATE issuer_ref SET sic=?, sic_desc=? WHERE cik=?", (sub.get("sic"), sub.get("sicDescription"), cik))
        if cik not in curated:
            store.node(f"issuer:{cik}", "issuer", r["sec_name"], cik=cik, sic=sub.get("sic"), sic_desc=sub.get("sicDescription"),
                       tickers=sub.get("tickers", []), cusip6=r["c6"].split(","), cls=r["cls"], source="issuer_ref")
        b = sub["filings"]["recent"]
        for form, fd, items, acc in zip(b["form"], b["filingDate"], b["items"], b["accessionNumber"]):
            if form == "8-K" and fd >= since:
                ev = sorted({ITEM_EVENTS.get(i.strip(), "other") for i in items.split(",") if i.strip()})
                rows.append((f"8k:{acc}", "edgar_8k_ref", f"issuer:{cik}", f"{r['sec_name']} 8-K items {items}: {', '.join(ev)}",
                             f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=8-K",
                             items, fd, fd, 1))
    store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    return {"ciks_fetched": n, "filings_8k": len(rows)}


def short_name(name):
    """'FORD MOTOR CREDIT COMPANY LLC' -> 'FORD MOTOR CREDIT' style key for headline matching."""
    return entity_key(name or "")


def tag_news(store):
    """Tag untagged headlines with the issuer whose name appears in them (longest name first). Names under two
    words and 6 characters are skipped: too many false hits."""
    names = {}
    for r in store.q("SELECT cik, sec_name FROM issuer_ref WHERE cik IS NOT NULL GROUP BY cik"):
        k = short_name(r["sec_name"])
        if len(k) >= 6 and (" " in k or len(k) >= 8):
            names[k] = f"issuer:{r['cik']}"
    pats = sorted(names, key=len, reverse=True)
    n = 0
    for d in store.q("SELECT id, title FROM docs WHERE source IN ('news','gdelt','finnhub','polygon','x_social') AND issuer IS NULL"):
        t = " " + re.sub(r"[^A-Z0-9&]+", " ", (d["title"] or "").upper()) + " "
        hit = next((p for p in pats if f" {p} " in t), None)
        if hit:
            store.x("UPDATE docs SET issuer=? WHERE id=?", (names[hit], d["id"]))
            n += 1
    return n


def ingest_issuer_news(store, offline=False):
    """Google News RSS for the largest HY and IG issuers with a listed parent; headlines tagged to that issuer."""
    rows = []
    for cls, k in NEWS_TOP.items():
        col = "hy_mv" if cls == "HY" else "ig_mv"
        for r in store.q(f"SELECT cik, max(sec_name) sec_name FROM issuer_ref WHERE cik IS NOT NULL AND cls=? "
                         f"GROUP BY cik ORDER BY sum({col}) DESC LIMIT ?", (cls, k)):
            nm = short_name(r["sec_name"]).title()
            url = f"https://news.google.com/rss/search?q={quote_plus(chr(34) + nm + chr(34))}+bonds+OR+debt+OR+credit+when:7d&hl=en-US&gl=US&ceid=US:en"
            try:
                root = ET.fromstring(fetch(url, f"news_issuer/{r['cik']}.xml", offline))
            except (RuntimeError, ET.ParseError):
                continue
            if not offline:
                time.sleep(1)
            for it in root.iter("item"):
                link_, title = it.findtext("link", ""), it.findtext("title", "")
                try:
                    pub = parsedate_to_datetime(it.findtext("pubDate")).strftime("%Y-%m-%dT%H:%M:%S")
                except (TypeError, ValueError):
                    pub = now()
                rows.append(("news:" + hashlib.sha1(link_.encode()).hexdigest()[:16], "news", f"issuer:{r['cik']}",
                             title, link_, None, pub, now(), 0))
    store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    return len(rows)


def ingest_refdata(store, offline=False):
    out = {"link": link(store, offline)}
    out["filings"] = ingest_filings(store, offline)
    out["issuer_news"] = ingest_issuer_news(store, offline)
    out["news_tagged"] = tag_news(store)
    return out


# ---------------------------------------------------------------- analytics
def issuers(store, cls=None, top=25):
    """Largest issuers held across the fund universe, with their equity/SEC link and index weights."""
    w = "WHERE cls=?" if cls else ""
    rows = store.q(f"SELECT cusip6, name, cls, sector, ticker, cik, sic_desc, round((ig_mv+hy_mv)/1e6,1) held_usd_mm, "
                   f"round(ig_index_pct,3) ig_index_pct, round(hy_index_pct,3) hy_index_pct, n_bonds, funds "
                   f"FROM issuer_ref {w} ORDER BY ig_mv+hy_mv DESC LIMIT ?", ((cls,) if cls else ()) + (top,))
    s = store.q("SELECT cls, count(*) n, count(cik) linked FROM issuer_ref GROUP BY cls")
    return {"coverage": s, "issuers": rows}


def issuer_profile(store, q):
    """One issuer: reference link, bonds held per fund, recent 8-Ks, tagged news, CDS trading. q = ticker,
    CUSIP (6 or 9 characters) or part of the name."""
    q = (q or "").strip().upper()
    refs = store.q("SELECT * FROM issuer_ref WHERE ticker=? OR cusip6=? ORDER BY ig_mv+hy_mv DESC", (q, q[:6])) or \
        store.q("SELECT * FROM issuer_ref WHERE upper(name) LIKE ? OR upper(sec_name) LIKE ? ORDER BY ig_mv+hy_mv DESC LIMIT 10",
                (f"%{q}%", f"%{q}%"))
    if not refs:
        return {"note": f"no issuer matches {q!r}"}
    cik = refs[0]["cik"]
    c6 = [r["cusip6"] for r in refs if (cik and r["cik"] == cik)] or [refs[0]["cusip6"]]
    ph = ",".join("?" * len(c6))
    held = store.q(
        f"SELECT h.fund, count(DISTINCT h.cusip) bonds, round(sum(h.value)/1e6,1) usd_mm, round(sum(h.weight),3) weight_pct, h.asof, 'ETF daily file' source "
        f"FROM etf_hold h JOIN (SELECT fund, max(asof) asof FROM etf_hold GROUP BY fund) l USING(fund, asof) "
        f"WHERE substr(h.cusip,1,6) IN ({ph}) GROUP BY h.fund "
        f"UNION ALL SELECT h.fund, count(DISTINCT h.cusip), round(sum(h.value)/1e6,1), round(sum(h.pct),3), h.period, 'SEC N-PORT' "
        f"FROM nport_hold h JOIN (SELECT fund, max(period) period FROM nport_fund GROUP BY fund) l USING(fund, period) "
        f"WHERE substr(h.cusip,1,6) IN ({ph}) AND h.asset_cat='DBT' GROUP BY h.fund ORDER BY 3 DESC", (*c6, *c6))
    node = f"issuer:{cik}" if cik else None
    filings = store.q("SELECT valid_time date, title, url FROM docs WHERE issuer=? AND source LIKE 'edgar_8k%' "
                      "ORDER BY valid_time DESC LIMIT 15", (node,)) if node else []
    news = store.q("SELECT source, valid_time date, title, url FROM docs "
                   "WHERE issuer=? AND source IN ('news','gdelt','finnhub','polygon','x_social') "
                   "ORDER BY valid_time DESC LIMIT 20", (node,)) if node else []
    from . import fundamentals as FN
    xbrl = FN.fundamentals_as_of(store, cik) if cik else None
    has_rt = store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='bond_rating_tier'")
    tiers = (store.q(
        f"SELECT tier, count(*) bonds, sum(is_fallen_angel) fallen_angels FROM bond_rating_tier "
        f"WHERE cusip6 IN ({ph}) AND asof=(SELECT max(asof) FROM bond_rating_tier) GROUP BY tier", tuple(c6))
        if has_rt else [])
    keys = {entity_key(r["name"]) for r in refs if cik is None or r["cik"] == cik} | ({entity_key(refs[0]["sec_name"])} if refs[0]["sec_name"] else set())
    cds = store.q(f"SELECT date, entity, newt_mm, trades FROM cds_entity WHERE entity IN ({','.join('?' * len(keys))}) "
                  f"ORDER BY date DESC LIMIT 20", tuple(keys))
    keep = ["cusip6", "name", "cls", "sector", "ticker", "cik", "sec_name", "sic_desc", "ig_index_pct", "hy_index_pct", "n_bonds"]
    return {"issuer": {k: refs[0][k] for k in keep}, "issuer_codes": c6,
            "other_matches": [r["name"] for r in refs[1:6] if r["cusip6"] not in c6],
            "etf_implied_ratings": tiers,
            "xbrl_fundamentals_pit": xbrl,
            "held_by": held, "filings_8k": filings, "news": news,
            "cds_single_name_trading": cds or "no DTCC single-name trades matched this name"}
