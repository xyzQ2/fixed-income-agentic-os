"""Credit ratings layer (100% free hybrid architecture):

1. Live daily ETF-implied rating tiers (0-day lag):
   Cross-references daily Rule 6c-11 holdings across QLTA (AAA-A), LQDB (BBB), HYBB (BB),
   FALN/ANGL (Fallen Angels), USHY/HYG/JNK/SHYG/HYDB/IBHG-IBHL (B/CCC remainder),
   CLOA (AAA CLO), BCLO (BBB-B CLO), and SRLN (Senior Loans).
   Detects daily rating migrations (Fallen Angels, Rising Stars, BB->B/CCC downgrades)
   and writes typed transition events into the bitemporal knowledge graph.

2. Historical NRSRO ratings (10-15y history, strict statutory lag):
   Parses official SEC Rule 17g-7(b) ROCR XBRL/XML archives (S&P, Moody's, Fitch, KBRA, DBRS)
   from data/snapshots/nrsro/. Applies the statutory 12-month (issuer-paid) / 24-month
   (unsolicited) lag to compute `known_date` so historical Fallen Angel backtests have zero look-ahead.
"""
import re, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from .data import SNAP

SCHEMA = """
CREATE TABLE IF NOT EXISTS bond_rating_tier(
  asof TEXT, cusip TEXT, cusip6 TEXT, issuer TEXT, tier TEXT,
  is_fallen_angel INTEGER, funds TEXT, PRIMARY KEY(asof, cusip)
);
CREATE INDEX IF NOT EXISTS bond_rating_tier_c ON bond_rating_tier(cusip, asof);
CREATE TABLE IF NOT EXISTS rating_transition(
  asof TEXT, cusip TEXT, cusip6 TEXT, issuer TEXT, prev_tier TEXT, new_tier TEXT, kind TEXT,
  PRIMARY KEY(asof, cusip, kind)
);
CREATE TABLE IF NOT EXISTS nrsro_ratings(
  agency TEXT, cusip TEXT, lei TEXT, issuer TEXT, rating TEXT, notch INTEGER,
  action_code TEXT, action_date TEXT, known_date TEXT,
  PRIMARY KEY(agency, cusip, action_date, action_code)
);
CREATE INDEX IF NOT EXISTS nrsro_ratings_c ON nrsro_ratings(cusip, known_date);
"""

# Rating tier ordering for migration detection (higher = lower credit quality)
TIER_RANK = {
    "IG_AAA_A": 1,
    "IG_BBB": 2,
    "IG": 2,
    "HY_BB": 3,
    "HY_FA": 3,
    "HY_B_CCC": 4,
}

# Standard 22-notch unified credit rating scale (1 = AAA/Aaa ... 10 = BBB-/Baa3 [IG], 11 = BB+/Ba1 [HY] ... 22 = D)
NOTCH_MAP = {
    "AAA": 1, "AA+": 2, "AA": 3, "AA-": 4, "A+": 5, "A": 6, "A-": 7,
    "BBB+": 8, "BBB": 9, "BBB-": 10,
    "BB+": 11, "BB": 12, "BB-": 13, "B+": 14, "B": 15, "B-": 16,
    "CCC+": 17, "CCC": 18, "CCC-": 19, "CC": 20, "C": 21, "D": 22, "SD": 22, "RD": 22,
    # Moody's equivalents
    "AAA_M": 1, "AA1": 2, "AA2": 3, "AA3": 4, "A1": 5, "A2": 6, "A3": 7,
    "BAA1": 8, "BAA2": 9, "BAA3": 10,
    "BA1": 11, "BA2": 12, "BA3": 13, "B1": 14, "B2": 15, "B3": 16,
    "CAA1": 17, "CAA2": 18, "CAA3": 19, "CA": 20,
}

IG_AAA_A_FUNDS = {"QLTA"}
IG_BBB_FUNDS = {"LQDB"}
IG_BROAD_FUNDS = {"USIG", "LQD", "IGSB", "IGIB", "SPBO", "SPSB", "SPIB", "SPLB", "VCIT", "VCSH", "VCLT", "VTC"}
HY_BB_FUNDS = {"HYBB"}
FA_FUNDS = {"FALN", "ANGL"}
HY_BROAD_FUNDS = {"USHY", "HYG", "SHYG", "HYDB", "HYGH", "JNK", "SJNK", "IBHG", "IBHH", "IBHI", "IBHJ", "IBHK", "IBHL"}
CLO_AAA_FUNDS = {"CLOA"}
CLO_MEZZ_FUNDS = {"BCLO"}
LOAN_FUNDS = {"SRLN"}


def rating_to_notch(symbol):
    """Map S&P/Fitch/Moody's/KBRA/DBRS rating string -> unified 1..22 integer notch (<=10 IG, >=11 HY)."""
    if not symbol:
        return None
    s = re.sub(r"\s+|\(.*?\)|u$|pi$|\*.*$", "", str(symbol).strip(), flags=re.I).upper()
    if s == "AAA":
        return 1
    if s in NOTCH_MAP:
        return NOTCH_MAP[s]
    # DBRS 'high'/'low' syntax (e.g., BBB (low))
    raw_u = str(symbol).strip().upper()
    m = re.match(r"^(AAA|AA|A|BBB|BB|B|CCC|CC|C|D)\s*\((HIGH|LOW)\)", raw_u)
    if m:
        base, mod = m.group(1), m.group(2)
        return NOTCH_MAP.get(base + ("+" if mod == "HIGH" else "-"))
    return None


def classify_funds(fund_set):
    """Given the set of ETFs holding a CUSIP on a given date, infer (tier, is_fallen_angel)."""
    fs = set(fund_set)
    is_fa = 1 if (fs & FA_FUNDS) else 0
    if fs & CLO_AAA_FUNDS:
        return "CLO_AAA", is_fa
    if fs & CLO_MEZZ_FUNDS:
        return "CLO_BBB_B", is_fa
    if fs & LOAN_FUNDS and not (fs & (IG_AAA_A_FUNDS | IG_BBB_FUNDS | IG_BROAD_FUNDS | HY_BB_FUNDS | HY_BROAD_FUNDS | FA_FUNDS)):
        return "LOAN", is_fa
    # Most specific IG / HY rating buckets first
    if fs & IG_AAA_A_FUNDS:
        return "IG_AAA_A", is_fa
    if fs & IG_BBB_FUNDS:
        return "IG_BBB", is_fa
    if fs & HY_BB_FUNDS:
        return "HY_BB", is_fa
    if fs & HY_BROAD_FUNDS:
        return ("HY_FA" if is_fa else "HY_B_CCC"), is_fa
    if is_fa:
        return "HY_FA", 1
    if fs & IG_BROAD_FUNDS:
        return "IG", is_fa
    return None, is_fa


def compute_etf_ratings(store):
    """Build daily ETF-implied rating tiers from etf_hold across all available snapshot dates."""
    store.db.executescript(SCHEMA)
    rows = store.q(
        "SELECT asof, cusip, issuer, fund FROM etf_hold "
        "WHERE cusip IS NOT NULL AND length(cusip)>=9 AND coalesce(value,0)>0 "
        "AND coalesce(asset_class, 'Fixed Income') IN ('Fixed Income', 'Bond')"
    )
    if not rows:
        return {"dates": 0, "bonds_rated": 0}
    df = pd.DataFrame(rows)
    out = []
    for (asof, cusip), g in df.groupby(["asof", "cusip"]):
        funds = sorted(set(g["fund"]))
        tier, is_fa = classify_funds(funds)
        if not tier:
            continue
        issuer = str(g["issuer"].iloc[0] or "")
        out.append((asof, cusip, cusip[:6], issuer, tier, is_fa, ",".join(funds)))
    if out:
        store.x("INSERT OR REPLACE INTO bond_rating_tier VALUES(?,?,?,?,?,?,?)", out, many=True)
    return {"dates": int(df["asof"].nunique()), "bonds_rated": len(out)}


def _transition_kind(prev_tier, new_tier, prev_fa, new_fa):
    if prev_tier.startswith("IG") and new_tier.startswith("HY"):
        return "fallen_angel"
    if prev_tier.startswith("HY") and new_tier.startswith("IG"):
        return "rising_star"
    if not prev_fa and new_fa:
        return "fallen_angel_entry"
    if prev_tier == "HY_BB" and new_tier == "HY_B_CCC":
        return "downgrade_to_b_ccc"
    if prev_tier == "HY_B_CCC" and new_tier == "HY_BB":
        return "upgrade_to_bb"
    if prev_tier == "IG_AAA_A" and new_tier == "IG_BBB":
        return "downgrade_to_bbb"
    if prev_tier == "IG_BBB" and new_tier == "IG_AAA_A":
        return "upgrade_to_a"
    return None


def _tier_covered(tier, fund_set):
    if tier == "IG_AAA_A":
        return bool(fund_set & IG_AAA_A_FUNDS)
    if tier == "IG_BBB":
        return bool(fund_set & IG_BBB_FUNDS)
    if tier == "IG":
        return bool(fund_set & IG_BROAD_FUNDS)
    if tier == "HY_BB":
        return bool(fund_set & HY_BB_FUNDS)
    if tier == "HY_FA":
        return bool(fund_set & FA_FUNDS)
    if tier == "HY_B_CCC":
        return bool(fund_set & HY_BROAD_FUNDS)
    return True


def detect_rating_transitions(store):
    """Detect daily CUSIP-level rating bucket transitions across consecutive snapshots and link them to the KG.
    Only fires a transition when both the old and new tier's ETF families were ingested on both dates,
    preventing false migrations when a new ETF (e.g. HYBB) is first added to the universe."""
    store.db.executescript(SCHEMA)
    rows = store.q("SELECT asof, cusip, cusip6, issuer, tier, is_fallen_angel FROM bond_rating_tier ORDER BY cusip, asof")
    if not rows:
        return {"transitions": 0}
    funds_on = {}
    for r in store.q("SELECT DISTINCT asof, fund FROM etf_hold"):
        funds_on.setdefault(r["asof"], set()).add(r["fund"])
    # Map cusip6 -> issuer:{cik} when issuer_ref exists
    has_ref = store.q("SELECT name FROM sqlite_master WHERE type='table' AND name='issuer_ref'")
    c6_to_cik = ({r["cusip6"]: r["cik"] for r in store.q("SELECT cusip6, cik FROM issuer_ref WHERE cik IS NOT NULL")}
                 if has_ref else {})
    store.x("DELETE FROM rating_transition")
    last_by_cusip = {}
    trans = []
    for r in rows:
        c = r["cusip"]
        prev = last_by_cusip.get(c)
        if prev and (prev["tier"] != r["tier"] or prev["is_fallen_angel"] != r["is_fallen_angel"]):
            kind = _transition_kind(prev["tier"], r["tier"], prev["is_fallen_angel"], r["is_fallen_angel"])
            f_prev, f_cur = funds_on.get(prev["asof"], set()), funds_on.get(r["asof"], set())
            covered = (
                _tier_covered(prev["tier"], f_prev) and _tier_covered(prev["tier"], f_cur)
                and _tier_covered(r["tier"], f_prev) and _tier_covered(r["tier"], f_cur)
            )
            if kind == "fallen_angel_entry" and not (f_prev & FA_FUNDS):
                covered = False
            if kind and covered:
                trans.append((r["asof"], c, r["cusip6"], r["issuer"], prev["tier"], r["tier"], kind))
                eid = f"event:rating:{r['asof']}:{c}:{kind}"
                ev_type = "rating_downgrade" if kind in ("fallen_angel", "fallen_angel_entry", "downgrade_to_b_ccc", "downgrade_to_bbb") else "rating_upgrade"
                direction = "negative" if ev_type == "rating_downgrade" else "positive"
                store.node(eid, "event", f"{r['issuer']} ({c}): {kind} ({prev['tier']} -> {r['tier']})",
                           event_type=ev_type, credit_direction=direction, date=r["asof"], extractor="etf_ratings")
                cik = c6_to_cik.get(r["cusip6"])
                if cik:
                    store.edge(f"issuer:{cik}", "affected_by", eid, confidence=0.95, valid_time=r["asof"], source_doc=eid)
        last_by_cusip[c] = r
    if trans:
        store.x("INSERT OR REPLACE INTO rating_transition VALUES(?,?,?,?,?,?,?)", trans, many=True)
    return {"transitions": len(trans)}


# ---------------------------------------------------------------- SEC Rule 17g-7(b) Historical NRSRO ROCR XML parser
def _strip_ns(root):
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.rsplit("}", 1)[-1]
    return root


def parse_nrsro_xml(raw, agency=None):
    """Parse SEC Rule 17g-7(b) ROCR XML into rows with statutory lag (365d issuer-paid / 730d unsolicited).

    Handles standard SEC ROCR hierarchy: ROCR -> OD (obligor) / ISD (instrument) -> INRD / ORD (rating action).
    """
    root = _strip_ns(ET.fromstring(raw))
    ag = agency or root.findtext(".//RAN") or root.findtext(".//AgencyName") or "NRSRO"
    rows = []

    def _emit(cusip, lei, issuer, actions, default_lag=365):
        for act in actions:
            r_sym = (act.findtext("R") or act.findtext("Rating") or "").strip()
            rad = (act.findtext("RAD") or act.findtext("RatingActionDate") or "").strip()[:10]
            rac = (act.findtext("RAC") or act.findtext("RatingActionClassification") or "ACTION").strip().upper()
            ip_txt = (act.findtext("IP") or act.findtext("IssuerPaid") or "true").strip().lower()
            lag_days = 365 if ip_txt in ("true", "1", "y", "yes", "") else 730
            if not (rad and r_sym and (cusip or lei or issuer)):
                continue
            try:
                known = (pd.Timestamp(rad) + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%d")
            except ValueError:
                continue
            rows.append((ag, cusip or "", lei or "", issuer or "", r_sym, rating_to_notch(r_sym), rac, rad, known))

    # Instrument-level sections (ISD / IND / Instrument)
    for tag in ("ISD", "IND", "Instrument"):
        for sec in root.iter(tag):
            cusip = (sec.findtext("CUSIP") or sec.findtext("CUSIP9") or "").strip()
            lei = (sec.findtext("LEI") or "").strip()
            issuer = (sec.findtext("OBLIGOR") or sec.findtext("ISSUERNAME") or sec.findtext("IN") or "").strip()
            acts = list(sec.findall("INRD")) + list(sec.findall("IND")) + list(sec.findall("RatingAction"))
            _emit(cusip, lei, issuer, acts)
    # Obligor-level sections (OD / OSC / Obligor)
    for tag in ("OD", "OSC", "Obligor"):
        for ob in root.iter(tag):
            cusip = (ob.findtext("CUSIP") or "").strip()
            lei = (ob.findtext("LEI") or "").strip()
            issuer = (ob.findtext("OBLIGOR") or ob.findtext("OSCNAME") or ob.findtext("NAME") or "").strip()
            acts = list(ob.findall("ORD")) + list(ob.findall("RatingAction"))
            _emit(cusip, lei, issuer, acts)
    return rows


def ingest_nrsro_dir(store, directory=None):
    """Ingest any SEC Rule 17g-7(b) ROCR XML or ZIP files dropped into data/snapshots/nrsro/."""
    store.db.executescript(SCHEMA)
    d = Path(directory) if directory else (SNAP / "nrsro")
    if not d.exists():
        return {"files": 0, "rows": 0}
    files, total = 0, 0
    for p in sorted(d.iterdir()):
        if p.suffix.lower() == ".xml":
            rows = parse_nrsro_xml(p.read_bytes())
            if rows:
                store.x("INSERT OR REPLACE INTO nrsro_ratings VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
                total += len(rows)
            files += 1
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p) as z:
                for nm in z.namelist():
                    if nm.lower().endswith(".xml"):
                        rows = parse_nrsro_xml(z.read(nm))
                        if rows:
                            store.x("INSERT OR REPLACE INTO nrsro_ratings VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
                            total += len(rows)
                        files += 1
    return {"files": files, "rows": total}


def ingest_ratings(store, offline=False):
    etf_res = compute_etf_ratings(store)
    tr_res = detect_rating_transitions(store)
    nrsro_res = ingest_nrsro_dir(store)
    return {"etf_tiers": etf_res, "transitions": tr_res, "nrsro": nrsro_res}


# ---------------------------------------------------------------- analytics for agents & API
def rating_summary(store, top_fa=20):
    """Latest complete ETF-implied rating bucket distribution, active Fallen Angels, and recent transitions."""
    store.db.executescript(SCHEMA)
    # Pick the latest date with the broadest coverage among the last 3 snapshot dates
    cand = store.q(
        "SELECT asof, count(*) n FROM bond_rating_tier GROUP BY asof ORDER BY asof DESC LIMIT 3")
    if not cand:
        return {"note": "no rating tiers computed yet; run ingest --only ratings"}
    latest = max(cand, key=lambda r: (r["n"], r["asof"]))["asof"]
    dist = store.q(
        "SELECT tier, count(*) bonds, sum(is_fallen_angel) fallen_angels "
        "FROM bond_rating_tier WHERE asof=? GROUP BY tier ORDER BY bonds DESC", (latest,))
    fa = store.q(
        "SELECT r.cusip, r.cusip6, r.issuer, r.tier, r.funds, "
        "round(avg(coalesce(h.ytw, h.ytm)), 2) ytw_pct, round(avg(h.price), 2) price "
        "FROM bond_rating_tier r "
        "LEFT JOIN etf_hold h ON h.cusip=r.cusip AND h.asof=r.asof "
        "WHERE r.asof=? AND r.is_fallen_angel=1 "
        "GROUP BY r.cusip ORDER BY max(h.weight) DESC LIMIT ?", (latest, top_fa))
    trans = store.q(
        "SELECT asof, cusip, issuer, prev_tier, new_tier, kind "
        "FROM rating_transition ORDER BY asof DESC LIMIT 25")
    nrsro_cnt = store.q("SELECT count(*) n, min(action_date) first, max(action_date) last FROM nrsro_ratings")[0]
    return {
        "as_of": latest,
        "tier_distribution": dist,
        "top_fallen_angels": fa,
        "recent_transitions": trans,
        "nrsro_historical": nrsro_cnt,
    }
