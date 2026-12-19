"""Multi-source live News & X/Social ingestion (strictly point-in-time via immutable known_time).

Sources:
- GDELT 2.0 Doc API   : free, no API key (global fixed-income & credit stress headlines)
- Finnhub API         : general market news + issuer-specific company news (FINNHUB_API_KEY)
- Massive / Polygon   : ticker-tagged financial news (MASSIVE_API_KEY or POLYGON_API_KEY)
- X API v2            : filtered credit-desk / HY / LME / distressed posts (X_BEARER_TOKEN)

Critical discipline:
Every ingested article/post is stored with immutable `known_time` (`INSERT OR IGNORE`) and is NEVER
fed into historical backtests (pretraining look-ahead bias). Used strictly for live catalyst /
value-trap filtering and forward OOS accumulation.
"""
import hashlib, json, os, time
from datetime import datetime, timezone
from urllib.parse import quote_plus

import httpx
import pandas as pd

from .data import fetch
from .store import now

UA = {"User-Agent": "fi-agentos-research/0.1"}
SOCIAL_SOURCES = ("news", "gdelt", "finnhub", "polygon", "x_social")

X_QUERIES = [
    '("high yield" OR "HYG" OR "CDX" OR "credit spreads" OR "fallen angel") lang:en -is:retweet',
    '("distressed debt" OR "liability management" OR "uptiering" OR "bond default" OR "junk bonds") lang:en -is:retweet',
]


def _doc_id(prefix, unique_key):
    return f"{prefix}:{hashlib.sha1(str(unique_key).encode()).hexdigest()[:16]}"


def _iso_from_ts(ts):
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    except (TypeError, ValueError, OSError):
        return now()


def _top_tickers(store, hy_n=12, ig_n=5):
    """Return list of (ticker, cik) for largest linked HY and IG issuers."""
    if not store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='issuer_ref'"):
        return []
    out = []
    for cls, lim in (("HY", hy_n), ("IG", ig_n)):
        col = "hy_mv" if cls == "HY" else "ig_mv"
        for r in store.q(
            f"SELECT ticker, cik FROM issuer_ref WHERE ticker IS NOT NULL AND cik IS NOT NULL AND cls=? "
            f"GROUP BY cik ORDER BY sum({col}) DESC LIMIT ?", (cls, lim)):
            out.append((r["ticker"].upper(), int(r["cik"])))
    return out


def _ticker_to_cik(store):
    if not store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='issuer_ref'"):
        return {}
    return {r["ticker"].upper(): int(r["cik"]) for r in store.q(
        "SELECT DISTINCT ticker, cik FROM issuer_ref WHERE ticker IS NOT NULL AND cik IS NOT NULL")}


# ---------------------------------------------------------------- GDELT 2.0 (free, no key)
def parse_gdelt(raw):
    d = json.loads(raw)
    rows = []
    kt = now()
    for art in d.get("articles") or []:
        url = art.get("url") or ""
        title = (art.get("title") or "").strip()
        if not (url and title):
            continue
        sd = str(art.get("seendate") or "")
        try:
            vt = datetime.strptime(sd[:15], "%Y%m%dT%H%M%S").strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            vt = kt
        rows.append((_doc_id("gdelt", url), "gdelt", None, title, url, art.get("domain"), vt, kt, 0))
    return rows


def ingest_gdelt(store, offline=False):
    q = '("high yield" OR "credit spreads" OR "corporate default" OR "fallen angel" OR "distressed debt" OR "bond downgrade")'
    url = f"https://api.gdeltproject.org/api/v2/doc/doc?query={quote_plus(q)}&mode=artlist&maxrecords=50&format=json"
    try:
        raw = fetch(url, "social/gdelt_credit.json", offline, UA)
        rows = parse_gdelt(raw)
    except (RuntimeError, ValueError):
        return 0
    if rows:
        store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    return len(rows)


# ---------------------------------------------------------------- Finnhub News API
def parse_finnhub(raw, issuer_node=None):
    items = json.loads(raw)
    if not isinstance(items, list):
        return []
    rows, kt = [], now()
    for it in items:
        url = it.get("url") or ""
        head = (it.get("headline") or "").strip()
        if not (url and head):
            continue
        vt = _iso_from_ts(it.get("datetime"))
        rel = it.get("related") or it.get("category") or ""
        rows.append((_doc_id("finnhub", it.get("id") or url), "finnhub", issuer_node, head, url, rel, vt, kt, 0))
    return rows


def ingest_finnhub(store, offline=False):
    key = os.environ.get("FINNHUB_API_KEY")
    if not key and not offline:
        return "skipped: set FINNHUB_API_KEY in .env"
    rows = []
    # General market news
    try:
        url = f"https://finnhub.io/api/v1/news?category=general&token={key or ''}"
        raw = fetch(url, "social/finnhub_general.json", offline or not key, UA)
        rows += parse_finnhub(raw)
    except (RuntimeError, ValueError):
        pass
    # Issuer-specific company news (last 7 days)
    to_d = pd.Timestamp.today().strftime("%Y-%m-%d")
    from_d = (pd.Timestamp.today() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    for ticker, cik in _top_tickers(store, hy_n=12, ig_n=4):
        try:
            url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from={from_d}&to={to_d}&token={key or ''}"
            raw = fetch(url, f"social/finnhub_{ticker}.json", offline or not key, UA)
            rows += parse_finnhub(raw, issuer_node=f"issuer:{cik}")
            if not offline and key:
                time.sleep(0.15)  # stay comfortably under 60 req/min free tier
        except (RuntimeError, ValueError):
            continue
    if rows:
        store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    return len(rows)


# ---------------------------------------------------------------- Massive / Polygon News API
def parse_polygon(raw, ticker_map=None):
    d = json.loads(raw)
    results = d.get("results") or []
    tmap = ticker_map or {}
    rows, kt = [], now()
    for it in results:
        url = it.get("article_url") or ""
        title = (it.get("title") or "").strip()
        if not (url and title):
            continue
        tickers = [str(t).upper() for t in (it.get("tickers") or [])]
        cik = next((tmap[t] for t in tickers if t in tmap), None)
        vt = str(it.get("published_utc") or kt)[:19].replace("Z", "")
        rows.append((
            _doc_id("polygon", it.get("id") or url), "polygon",
            f"issuer:{cik}" if cik else None, title, url, ",".join(tickers[:6]), vt, kt, 0,
        ))
    return rows


def ingest_polygon(store, offline=False):
    key = os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")
    if not key and not offline:
        return "skipped: set MASSIVE_API_KEY or POLYGON_API_KEY in .env"
    tmap = _ticker_to_cik(store)
    rows = []
    # General market news (Massive primary, Polygon fallback)
    for base in ("https://api.massive.com", "https://api.polygon.io"):
        try:
            raw = fetch(f"{base}/v2/reference/news?limit=50&apiKey={key or ''}",
                        "social/polygon_news.json", offline or not key, UA)
            rows += parse_polygon(raw, tmap)
            break
        except (RuntimeError, ValueError):
            continue
    # Top HY tickers
    for ticker, cik in _top_tickers(store, hy_n=5, ig_n=0):
        try:
            raw = fetch(f"https://api.massive.com/v2/reference/news?ticker={ticker}&limit=10&apiKey={key or ''}",
                        f"social/polygon_{ticker}.json", offline or not key, UA)
            got = parse_polygon(raw, {**tmap, ticker: cik})
            rows += got
            if not offline and key:
                time.sleep(0.25)
        except (RuntimeError, ValueError):
            continue
    if rows:
        store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
    return len(rows)


# ---------------------------------------------------------------- X API v2 (Credit-Desk Social Stream)
def parse_x_tweets(raw):
    d = json.loads(raw)
    data = d.get("data") or []
    users = {u["id"]: u.get("username", "") for u in (d.get("includes", {}).get("users") or [])}
    rows, kt = [], now()
    for tw in data:
        tid = str(tw.get("id") or "")
        text = " ".join(str(tw.get("text") or "").split())
        if not (tid and text):
            continue
        user = users.get(tw.get("author_id"), "")
        title = f"@{user}: {text[:240]}" if user else text[:240]
        url = f"https://x.com/{user}/status/{tid}" if user else f"https://x.com/i/web/status/{tid}"
        vt = str(tw.get("created_at") or kt)[:19].replace("Z", "")
        rows.append((f"x:{tid}", "x_social", None, title, url, user, vt, kt, 0))
    return rows


def ingest_x(store, offline=False):
    tok = os.environ.get("X_BEARER_TOKEN")
    if not tok and not offline:
        return "skipped: set X_BEARER_TOKEN in .env"
    hdr = {"Authorization": f"Bearer {tok}", "User-Agent": "fi-agentos-research/0.1"} if tok else UA
    rows, err = [], None
    for idx, qy in enumerate(X_QUERIES):
        url = (f"https://api.x.com/2/tweets/search/recent?query={quote_plus(qy)}"
               f"&max_results=20&tweet.fields=created_at,author_id,public_metrics&expansions=author_id")
        try:
            raw = fetch(url, f"social/x_credit_{idx}.json", offline or not tok, hdr)
            rows += parse_x_tweets(raw)
        except RuntimeError as e:
            err = str(e)[:140]
            continue
        except ValueError:
            continue
    if rows:
        store.x("INSERT OR IGNORE INTO docs VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
        return len(rows)
    return f"0 (X API note: {err})" if err else 0


def ingest_social(store, offline=False):
    out = {
        "gdelt": ingest_gdelt(store, offline),
        "finnhub": ingest_finnhub(store, offline),
        "polygon": ingest_polygon(store, offline),
        "x_social": ingest_x(store, offline),
    }
    # Auto-tag untagged headlines to linked issuers
    from .refdata import tag_news
    out["issuer_tagged"] = tag_news(store)
    return out


def social_feed(store, query=None, days=7, limit=30):
    """Live PIT news & social catalyst feed across Finnhub, Massive/Polygon, GDELT, X, and Google News."""
    ph = ",".join("?" * len(SOCIAL_SOURCES))
    cutoff = (pd.Timestamp.today() - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d")
    if query:
        q = f"%{query.strip()}%"
        rows = store.q(
            f"SELECT id, source, issuer, title, url, valid_time, known_time FROM docs "
            f"WHERE source IN ({ph}) AND valid_time>=? AND (title LIKE ? OR items LIKE ?) "
            f"ORDER BY valid_time DESC LIMIT ?", (*SOCIAL_SOURCES, cutoff, q, q, int(limit)))
    else:
        rows = store.q(
            f"SELECT id, source, issuer, title, url, valid_time, known_time FROM docs "
            f"WHERE source IN ({ph}) AND valid_time>=? ORDER BY valid_time DESC LIMIT ?",
            (*SOCIAL_SOURCES, cutoff, int(limit)))
    counts = store.q(f"SELECT source, count(*) n FROM docs WHERE source IN ({ph}) AND valid_time>=? GROUP BY source",
                     (*SOCIAL_SOURCES, cutoff))
    return {
        "window_days": days,
        "pit_discipline": "live catalyst & value-trap context only; never fed into historical backtests",
        "counts_by_source": counts,
        "items": rows,
    }
