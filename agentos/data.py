"""Ingestion: FRED bond/macro series, SEC EDGAR 8-K filings, Google News RSS.

Every fetch is snapshotted to disk so the system replays offline and tests are deterministic.
"""
import hashlib, io, json, os, re, time, xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus

import httpx
import pandas as pd

from .store import now

SNAP = Path(os.environ.get("AGENTOS_SNAPSHOTS", Path(__file__).parent.parent / "data" / "snapshots"))
SEC_UA = os.environ.get("SEC_USER_AGENT", "fi-agentos-prototype research-contact@example.com")

# Bond time series (FRED public CSV or official FRED JSON API via FRED_API_KEY). Desc doubles as feature catalogue.
FRED = {
    # Full 11-point US Treasury nominal curve
    "DGS1MO": "1M UST yield %", "DGS3MO": "3M UST yield %", "DGS6MO": "6M UST yield %",
    "DGS1": "1Y UST yield %", "DGS2": "2Y UST yield %", "DGS3": "3Y UST yield %",
    "DGS5": "5Y UST yield %", "DGS7": "7Y UST yield %", "DGS10": "10Y UST yield %",
    "DGS20": "20Y UST yield %", "DGS30": "30Y UST yield %",
    # Curve slopes & policy
    "T10Y2Y": "10Y-2Y curve slope %", "T10Y3M": "10Y-3M curve slope %", "DFF": "Fed funds effective %",
    # TIPS real yields & breakeven inflation
    "DFII5": "5Y TIPS real yield %", "DFII7": "7Y TIPS real yield %", "DFII10": "10Y TIPS real yield %",
    "DFII20": "20Y TIPS real yield %", "DFII30": "30Y TIPS real yield %",
    "T5YIE": "5Y breakeven inflation %", "T10YIE": "10Y breakeven inflation %",
    "T5YIFR": "5Y5Y forward inflation expectation %",
    # Fed liquidity & policy plumbing
    "IORB": "Interest on reserve balances %",
    "RRPONTSYD": "Fed ON RRP take-up USD bn (daily)",
    "WRESBAL": "Reserve balances with Federal Reserve Banks USD mm (weekly)",
    # Vol & credit spreads (IG + HY tiers + HY effective yield & total return)
    "VIXCLS": "VIX equity vol index",
    "BAA10Y": "Moody's Baa corp yield minus 10Y UST % (long-history IG credit spread)",
    "AAA10Y": "Moody's Aaa corp yield minus 10Y UST %",
    "BAMLC0A0CM": "ICE BofA US IG corp OAS % (FRED keeps ~3y only)",
    "BAMLH0A0HYM2": "ICE BofA US HY OAS % (FRED keeps ~3y only)",
    "BAMLH0A1HYBB": "ICE BofA BB US HY OAS % (FRED keeps ~3y only)",
    "BAMLH0A2HYB": "ICE BofA Single-B US HY OAS % (FRED keeps ~3y only)",
    "BAMLH0A3HYC": "ICE BofA CCC & Lower US HY OAS % (FRED keeps ~3y only)",
    "BAMLH0A0HYM2EY": "ICE BofA US HY effective yield % (FRED keeps ~3y only)",
    "BAMLHYH0A0HYM2TRIV": "ICE BofA US HY total return index value (FRED keeps ~3y only)",
    "BAMLC0A3CA": "ICE BofA single-A corp OAS % (FRED keeps ~3y only)",
    "BAMLC0A4CBBB": "ICE BofA BBB corp OAS % (FRED keeps ~3y only)",
    "DRTSCILM": "Fed SLOOS net % banks tightening C&I loans to large/mid firms (quarterly leading HY credit indicator)",
    "STLFSI4": "St. Louis Fed Financial Stress Index (weekly)",
    "SP500": "S&P 500 index level (equity market)", "NFCI": "Chicago Fed financial conditions index (weekly)",
    "ICSA": "initial jobless claims (weekly)", "DCOILWTICO": "WTI crude oil USD/bbl",
}

# Issuer universe: (cik, name, sector, analyst-prior theme exposures)
ISSUERS = [
    (19617, "JPMorgan Chase", "banks", ["bank_funding", "fed_policy", "cre_refinancing"]),
    (70858, "Bank of America", "banks", ["bank_funding", "fed_policy", "cre_refinancing"]),
    (72971, "Wells Fargo", "banks", ["bank_funding", "cre_refinancing", "consumer_credit"]),
    (886982, "Goldman Sachs", "banks", ["bank_funding", "fed_policy"]),
    (37996, "Ford Motor", "autos", ["auto_credit", "tariffs_trade", "consumer_credit"]),
    (1467858, "General Motors", "autos", ["auto_credit", "tariffs_trade", "consumer_credit"]),
    (732717, "AT&T", "telecom", ["fiscal_supply", "ai_capex"]),
    (732712, "Verizon", "telecom", ["fiscal_supply"]),
    (34088, "Exxon Mobil", "energy", ["oil_price", "energy_transition"]),
    (1341439, "Oracle", "tech", ["ai_capex"]),
    (50863, "Intel", "tech", ["ai_capex", "tariffs_trade"]),
    (12927, "Boeing", "industrials", ["geopolitics", "tariffs_trade"]),
    (78003, "Pfizer", "pharma", ["tech_regulation"]),
    (1166691, "Comcast", "media", ["consumer_credit"]),
    (1326160, "Duke Energy", "utilities", ["energy_transition", "fed_policy"]),
]

# 8-K item codes -> typed credit events (structured, point-in-time, no LLM => backtestable)
ITEM_EVENTS = {"1.01": "material_agreement", "1.03": "default_or_distress", "2.01": "m_and_a",
               "2.02": "earnings_release", "2.03": "debt_issuance", "2.04": "default_or_distress",
               "2.05": "restructuring", "2.06": "impairment", "3.01": "default_or_distress",
               "5.02": "exec_departure"}
EDGAR_SERIES = {"EDGAR_8K_ALL": None, "EDGAR_DEBT_ISSUE": {"2.03"}, "EDGAR_EARNINGS": {"2.02"}, "EDGAR_MGMT_CHANGE": {"5.02"},
                "EDGAR_DISTRESS": {"1.03", "2.04", "2.05", "2.06", "3.01"}}
EDGAR_DESC = {"EDGAR_8K_ALL": "count of 8-K filings across issuer universe (daily)",
              "EDGAR_DEBT_ISSUE": "count of 8-K item 2.03 (new direct financial obligation = debt issuance)",
              "EDGAR_EARNINGS": "count of 8-K item 2.02 (earnings releases: earnings-season intensity)",
              "EDGAR_MGMT_CHANGE": "count of 8-K item 5.02 (officer/director departures)",
              "EDGAR_DISTRESS": "count of 8-K items 1.03/2.04/2.05/2.06/3.01 (distress, impairment, restructuring)"}

THEMES = {  # theme -> series that proxy it (static links in the KG)
    "fed_policy": ["DFF", "DGS2"], "inflation": ["T10YIE"], "fiscal_supply": ["DGS30", "DGS10"],
    "bank_funding": ["BAA10Y"], "cre_refinancing": ["BAA10Y"], "auto_credit": ["BAMLH0A0HYM2"],
    "consumer_credit": ["BAMLH0A0HYM2"], "ai_capex": ["BAMLC0A0CM"], "oil_price": ["BAMLH0A0HYM2"],
    "energy_transition": ["BAMLC0A0CM"], "tariffs_trade": ["VIXCLS"], "geopolitics": ["VIXCLS"],
    "tech_regulation": [], "labor_market": ["DGS2"], "credit_cycle": ["BAA10Y", "BAMLH0A0HYM2"],
}
NEWS_QUERIES = ["corporate bond issuance", "credit spreads", "Federal Reserve rates", "Treasury yields",
                "credit rating downgrade", "high yield default", "AI data center debt financing",
                "commercial real estate refinancing", "tariffs corporate earnings",
                "bank capital rules regulators", "SEC rule bond market", "investment grade bond fund flows",
                "credit default swaps protection"] + \
               [f"{n} bonds" for _, n, _, _ in ISSUERS[:10]]


STALE = []  # snapshots used because a live download failed; reported by ingest_all into the audit trail


def fetch(url, snap, offline=False, headers=None):
    """GET url and snapshot it; fall back to the snapshot when offline or the fetch fails."""
    path = SNAP / snap
    if not offline:
        try:
            r = httpx.get(url, headers=headers or {}, timeout=30, follow_redirects=True)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return r.content
        except httpx.HTTPError:
            STALE.append(snap)
    if path.exists():
        return path.read_bytes()
    raise RuntimeError(f"no data for {url} and no snapshot {path}")


REVISED_MACRO_SERIES = {"NFCI", "ICSA", "DRTSCILM", "WRESBAL", "STLFSI4"}


def _fetch_fred(sid, offline=False):
    """Fetch a FRED series as CSV bytes: uses official FRED JSON API when FRED_API_KEY is set, else fredgraph.csv.
    For retroactively revised macro series, requests ALFRED initial-release-only vintages (output_type=4) when
    FRED_API_KEY is available (disable with AGENTOS_ALFRED_VINTAGE=0)."""
    snap = f"fred_{sid}.csv"
    path = SNAP / snap
    key = os.environ.get("FRED_API_KEY")
    if not offline and key:
        try:
            use_alfred = sid in REVISED_MACRO_SERIES and os.environ.get("AGENTOS_ALFRED_VINTAGE", "1") != "0"
            extra = "&output_type=4&realtime_start=1990-01-01&realtime_end=9999-12-31" if use_alfred else ""
            url = f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&api_key={key}&file_type=json{extra}"
            r = httpx.get(url, timeout=30, follow_redirects=True)
            r.raise_for_status()
            obs = r.json().get("observations", [])
            # Keep first-vintage observation per date when ALFRED output_type=4 is active
            by_date = {}
            for o in obs:
                v = o.get("value")
                if v not in (None, "", ".") and o["date"] not in by_date:
                    by_date[o["date"]] = v
            lines = [f"observation_date,{sid}"] + [f"{d},{by_date[d]}" for d in sorted(by_date)]
            raw = ("\n".join(lines) + "\n").encode("utf-8")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            return raw
        except (httpx.HTTPError, ValueError, KeyError):
            STALE.append(snap)
            if path.exists():
                return path.read_bytes()
            raise RuntimeError(f"FRED API failed for {sid} and no snapshot {path}")
    return fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", snap, offline)


def ingest_fred(store, offline=False):
    n = 0
    for sid in FRED:
        try:
            raw = _fetch_fred(sid, offline)
        except RuntimeError:
            continue
        df = pd.read_csv(io.BytesIO(raw), na_values=".").dropna()
        if df.empty or df.shape[1] < 2:
            continue
        store.x("DELETE FROM series WHERE sid=?", (sid,))
        store.x("INSERT INTO series VALUES(?,?,?)", [(sid, d, float(v)) for d, v in df.iloc[:, :2].values], many=True)
        store.node(f"series:{sid}", "series", sid, desc=FRED[sid])
        n += 1
    return n


def ingest_edgar(store, offline=False, extra_pages=3):
    h = {"User-Agent": SEC_UA}
    rows, coverage = [], {}
    for cik, name, sector, themes in ISSUERS:
        sub = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"edgar_{cik}.json", offline, h))
        blocks = [sub["filings"]["recent"]]
        for i, f in enumerate(sub["filings"].get("files", [])[:extra_pages]):
            blocks.append(json.loads(fetch(f"https://data.sec.gov/submissions/{f['name']}", f"edgar_{cik}_p{i}.json", offline, h)))
            if not offline:
                time.sleep(0.15)  # SEC fair-access: <10 req/s
        dates = []
        for b in blocks:
            for form, fd, items, acc in zip(b["form"], b["filingDate"], b["items"], b["accessionNumber"]):
                dates.append(fd)
                if form == "8-K":
                    ev = sorted({ITEM_EVENTS.get(i.strip(), "other") for i in items.split(",") if i.strip()})
                    rows.append((f"8k:{acc}", "edgar_8k", f"issuer:{cik}", f"{name} 8-K items {items}: {', '.join(ev)}",
                                 f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=8-K",
                                 items, fd, fd, 1))  # structured -> marked processed; KG edges added below
        coverage[f"issuer:{cik}"] = min(dates)
        store.node(f"issuer:{cik}", "issuer", name, cik=cik, sector=sector, sic=sub.get("sic"),
                   tickers=sub.get("tickers", []))
        store.edge(f"issuer:{cik}", "in_sector", f"sector:{sector}")
        store.node(f"sector:{sector}", "sector", sector)
        for t in themes:
            store.edge(f"issuer:{cik}", "exposed_to", f"theme:{t}", weight=0.5, confidence=0.6, source_doc="analyst_prior")
    store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    # typed-event edges for credit-relevant 8-Ks in the last 2 years (keeps the graph readable)
    cut_2y = (pd.Timestamp.today().normalize() - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
    for d in store.q("SELECT * FROM docs WHERE source='edgar_8k' AND valid_time>=?", (cut_2y,)):
        for i in d["items"].split(","):
            ev = ITEM_EVENTS.get(i.strip())
            if ev and ev not in ("earnings_release", "material_agreement"):
                store.node(d["id"], "event", d["title"], event_type=ev, date=d["valid_time"])
                store.edge(d["issuer"], "affected_by", d["id"], valid_time=d["valid_time"], source_doc=d["id"])
    # derived daily event-count series over a fixed panel of issuers whose filing history reaches
    # back to 2010, starting where all of them are covered (no coverage/survivorship drift).
    # High-volume filers (big banks) only expose recent history via the API -> KG only.
    panel = [k for k, d in coverage.items() if d <= "2010-01-01"]
    start = max(coverage[k] for k in panel)
    docs = pd.DataFrame(store.q(f"SELECT valid_time, items FROM docs WHERE source='edgar_8k' AND valid_time>=? "
                                f"AND issuer IN ({','.join('?' * len(panel))})", (start, *panel)))
    bdays = pd.bdate_range(start, pd.Timestamp.today().normalize())
    for sid, items in EDGAR_SERIES.items():
        m = docs if items is None else docs[docs["items"].apply(lambda s: bool(items & {i.strip() for i in s.split(",")}))]
        c = m.groupby("valid_time").size()
        c.index = pd.to_datetime(c.index)
        # shift 1 bday: a filing is usable from the next session (point-in-time)
        c = c.reindex(bdays, fill_value=0).shift(1).fillna(0)
        store.x("DELETE FROM series WHERE sid=?", (sid,))
        store.x("INSERT INTO series VALUES(?,?,?)", [(sid, d.strftime("%Y-%m-%d"), float(v)) for d, v in c.items()], many=True)
        store.node(f"series:{sid}", "series", sid, desc=EDGAR_DESC[sid])
    return len(rows), start, len(panel)


def ingest_news(store, offline=False):
    rows = []
    for qy in NEWS_QUERIES:
        url = f"https://news.google.com/rss/search?q={quote_plus(qy)}+when:7d&hl=en-US&gl=US&ceid=US:en"
        root = ET.fromstring(fetch(url, f"news_{re.sub(r'[^a-z0-9]+', '_', qy.lower())}.xml", offline))
        for it in root.iter("item"):
            link, title = it.findtext("link", ""), it.findtext("title", "")
            try:
                pub = parsedate_to_datetime(it.findtext("pubDate")).strftime("%Y-%m-%dT%H:%M:%S")
            except (TypeError, ValueError):
                pub = now()
            rows.append(("news:" + hashlib.sha1(link.encode()).hexdigest()[:16], "news", None, title, link, None, pub, now(), 0))
    store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    return len(rows)


def seed_themes(store):
    for t, sids in THEMES.items():
        store.node(f"theme:{t}", "theme", t)
        for s in sids:
            store.edge(f"theme:{t}", "proxied_by", f"series:{s}")


def ingest_all(store, offline=False):
    STALE.clear()
    seed_themes(store)
    out = {"fred_series": ingest_fred(store, offline)}
    from .rates import ingest_rates  # imports this module; run before credit/etf so live UST curve is ready
    out["rates"] = ingest_rates(store, offline)
    out["edgar_8k"], out["edgar_panel_start"], out["edgar_panel_issuers"] = ingest_edgar(store, offline)
    out["news"] = ingest_news(store, offline)
    from .credit import ingest_credit  # imports this module
    out["credit"] = ingest_credit(store, offline)
    out["stale_snapshots"] = list(STALE)  # live download failed; saved copy used
    return out
