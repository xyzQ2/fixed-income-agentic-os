"""Point-in-time issuer credit fundamentals from SEC EDGAR companyfacts XBRL API (100% free, no key).

Every metric is keyed by `(cik, period_end, filed)` and queries filter strictly on `filed <= as_of`,
guaranteeing zero look-ahead bias (financials are only usable after the SEC filing date, never the
fiscal period end date). Computes Net Leverage, Interest Coverage, Cash / ST-Debt, and FCF / Debt.
"""
import json, time

import pandas as pd

from .data import ISSUERS, SEC_UA, fetch

SCHEMA = """
CREATE TABLE IF NOT EXISTS issuer_fundamentals(
  cik INTEGER, ticker TEXT, name TEXT, period_end TEXT, filed TEXT,
  total_debt REAL, st_debt REAL, cash REAL, net_debt REAL,
  ltm_ebitda REAL, ltm_interest REAL, ltm_fcf REAL,
  net_leverage REAL, interest_coverage REAL, cash_st_debt REAL, fcf_to_debt REAL,
  PRIMARY KEY(cik, period_end, filed)
);
CREATE INDEX IF NOT EXISTS issuer_fund_cf ON issuer_fundamentals(cik, filed);
CREATE TABLE IF NOT EXISTS issuer_shares(
  cik INTEGER, period_end TEXT, filed TEXT, shares_out REAL,
  PRIMARY KEY(cik, period_end, filed)
);
CREATE INDEX IF NOT EXISTS issuer_shares_cf ON issuer_shares(cik, filed);
CREATE TABLE IF NOT EXISTS refi_events(
  cik INTEGER, ticker TEXT, issuer TEXT, filed TEXT, form TEXT, items TEXT,
  accession TEXT, kind TEXT, url TEXT,
  PRIMARY KEY(cik, accession)
);
CREATE INDEX IF NOT EXISTS refi_ev_cf ON refi_events(cik, filed);
"""

FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

# Priority-ordered US-GAAP tags for balance-sheet (instant) and income/cashflow (duration) metrics
BS_TAGS = {
    "lt_debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermNotesPayable",
    ],
    "st_debt": [
        "LongTermDebtCurrent",
        "DebtCurrent",
        "ShortTermBorrowings",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "CommercialPaper",
    ],
    "total_debt_direct": [
        "DebtLongtermAndShorttermCombinedAmount",
        "DebtAndCapitalLeaseObligations",
        "LongTermDebt",
        "NotesAndLoansPayable",
    ],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
        "Cash",
    ],
    "st_inv": [
        "ShortTermInvestments",
        "MarketableSecuritiesCurrent",
    ],
}

FLOW_TAGS = {
    "ebit": ["OperatingIncomeLoss"],
    "da": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
    "interest": [
        "InterestExpense",
        "InterestExpenseDebt",
        "InterestAndDebtExpense",
        "InterestExpenseNonoperating",
    ],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
}


def _extract_usgaap(facts_dict, tag_list, is_flow=False):
    """Extract USD facts for the first matching tags -> list of (end, start, filed, val, days, priority)."""
    out = []
    for prio, tag in enumerate(tag_list):
        node = facts_dict.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        items = units.get("USD") or []
        for it in items:
            form = str(it.get("form") or "")
            if form not in FORMS:
                continue
            end, filed, val = it.get("end"), it.get("filed"), it.get("val")
            if not (end and filed) or val is None:
                continue
            start = it.get("start")
            if is_flow:
                if not start:
                    continue
                try:
                    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
                except ValueError:
                    continue
                # Keep standalone quarterly (~90d), YTD (~180d / ~270d), or full annual (~365d) observations
                if not ((75 <= days <= 105) or (165 <= days <= 195) or (255 <= days <= 285) or (330 <= days <= 385)):
                    continue
            else:
                days = 0
            out.append((end[:10], (start or "")[:10], filed[:10], float(val), days, prio))
    return out


def _pick_best(cands):
    """Select best XBRL fact: highest tag priority (smallest prio), then latest filing <= filed_cut."""
    if not cands:
        return None
    cands.sort(key=lambda r: (r[5], -int(r[2].replace("-", ""))))
    return cands[0]


def _ltm_at(flow_rows, period_end, filed_cut):
    """Compute strictly PIT LTM sum as of (period_end, filed_cut).

    Priority:
      1. Exact-period annual 10-K (~365d) ending at `period_end`.
      2. Standard SEC XBRL interim formula: LTM = FY_prior + YTD_cur - YTD_prior
         (handles Q1/Q2/Q3 10-Q filings cleanly without skipping Q4 or dropping YTD cash-flow D&A).
      3. Continuous non-overlapping 4-quarter sum spanning 345..385 total days ending at `period_end`.
    """
    elig = [r for r in flow_rows if r[2] <= filed_cut and r[0] <= period_end]
    if not elig:
        return None

    # 1. Exact-period annual (10-K) observation for this period_end
    ann = [r for r in elig if r[0] == period_end and r[4] >= 330]
    if ann:
        return _pick_best(ann)[3]

    # 2. Standard SEC interim formula: FY_prior + YTD_cur - YTD_prior
    #    Match YTD_cur ending at period_end (Q1: ~90d, Q2: ~180d, Q3: ~270d) against the prior fiscal year
    #    whose end is within +/-10 days of YTD_cur.start - 1 day, and prior-year YTD of matching duration.
    ytd_cands = [r for r in elig if r[0] == period_end and 75 <= r[4] <= 285 and r[1]]
    if ytd_cands:
        # Prefer longest YTD window ending at period_end (e.g. 270d 9M YTD over 90d standalone Q3), then best prio
        ytd_cands.sort(key=lambda r: (-r[4], r[5], -int(r[2].replace("-", ""))))
        fy_rows = [r for r in elig if 330 <= r[4] <= 385 and r[1]]
        for ytd_cur in ytd_cands:
            ytd_start_ts = pd.Timestamp(ytd_cur[1])
            ytd_end_ts = pd.Timestamp(ytd_cur[0])
            ytd_days = ytd_cur[4]
            # Find prior FY ending right before ytd_cur starts (preferring same tag priority)
            fy_match = [
                f for f in fy_rows
                if abs((ytd_start_ts - pd.Timestamp(f[0])).days) <= 10
            ]
            if not fy_match:
                continue
            fy_match.sort(key=lambda r: (0 if r[5] == ytd_cur[5] else 1, r[5], -int(r[2].replace("-", ""))))
            fy_prior = fy_match[0]
            fy_start_ts = pd.Timestamp(fy_prior[1])
            # Find prior-year YTD starting near FY_prior.start with same duration (+/-12d) ending ~1y before period_end
            ytd_prev_match = [
                p for p in elig
                if p[1]
                and abs(p[4] - ytd_days) <= 12
                and abs((pd.Timestamp(p[1]) - fy_start_ts).days) <= 10
                and 345 <= (ytd_end_ts - pd.Timestamp(p[0])).days <= 385
            ]
            if ytd_prev_match:
                ytd_prev_match.sort(key=lambda r: (0 if r[5] == ytd_cur[5] else 1, r[5], -int(r[2].replace("-", ""))))
                ytd_prior = ytd_prev_match[0]
                return fy_prior[3] + ytd_cur[3] - ytd_prior[3]

    # 3. Fallback: 4 distinct continuous non-overlapping standalone quarters covering 345..385 total days
    q_rows = [r for r in elig if 75 <= r[4] <= 105 and r[1]]
    if not q_rows:
        return None
    pe_ts = pd.Timestamp(period_end)
    cut_lo = (pe_ts - pd.Timedelta(days=385)).strftime("%Y-%m-%d")
    by_end = {}
    for r in q_rows:
        if r[0] < cut_lo:
            continue
        cur = by_end.get(r[0])
        if cur is None or (r[5], -int(r[2].replace("-", ""))) < (cur[5], -int(cur[2].replace("-", ""))):
            by_end[r[0]] = r
    ends = sorted(by_end, reverse=True)[:4]
    if len(ends) < 4 or ends[0] != period_end:
        return None
    picked = [by_end[e] for e in ends]
    earliest_start = min(pd.Timestamp(r[1]) for r in picked)
    total_span = (pe_ts - earliest_start).days
    # Reject if gaps or double-counted quarters break a continuous ~1-year window
    if not (345 <= total_span <= 385):
        return None
    # Verify adjacent quarters do not overlap or skip a quarter (gap <= 15 days)
    picked_asc = sorted(picked, key=lambda r: r[1])
    for a, b in zip(picked_asc, picked_asc[1:]):
        gap = (pd.Timestamp(b[1]) - pd.Timestamp(a[0])).days
        if not (-5 <= gap <= 15):
            return None
    return sum(r[3] for r in picked)


def parse_companyfacts(raw, cik, ticker=None, name=None):
    """Pure parser: SEC EDGAR companyfacts JSON bytes -> list of PIT issuer_fundamentals tuples."""
    data = json.loads(raw)
    entity_name = name or data.get("entityName") or ""
    gaap = data.get("facts", {}).get("us-gaap", {})
    if not gaap:
        return []

    bs = {k: _extract_usgaap(gaap, tags, is_flow=False) for k, tags in BS_TAGS.items()}
    fl = {k: _extract_usgaap(gaap, tags, is_flow=True) for k, tags in FLOW_TAGS.items()}

    # Collect distinct (period_end, filed) anchors from balance-sheet debt/cash filings
    anchors = sorted({(r[0], r[2]) for k in ("lt_debt", "total_debt_direct", "cash") for r in bs[k]})
    if not anchors:
        return []

    def bs_pick(kind, end, filed):
        cands = [r for r in bs[kind] if r[0] == end and r[2] <= filed]
        if not cands:
            return None, None
        cands.sort(key=lambda r: (r[5], -int(r[2].replace("-", ""))))
        return cands[0][3], cands[0][5]

    rows = []
    # Retain full multi-year PIT history (2018-present) rather than truncating comparative filing tuples
    hist_anchors = [(pe, fl_d) for pe, fl_d in anchors if pe >= "2018-01-01"] or anchors[-48:]
    for period_end, filed in hist_anchors:
        lt, _ = bs_pick("lt_debt", period_end, filed)
        st, _ = bs_pick("st_debt", period_end, filed)
        td_dir, _ = bs_pick("total_debt_direct", period_end, filed)
        if lt is not None or st is not None:
            total_debt = (lt or 0.0) + (st or 0.0)
        else:
            total_debt = td_dir
        cash_base, cash_prio = bs_pick("cash", period_end, filed)
        # Do not add short-term investments if matched cash tag already includes them (priority 1)
        st_inv, _ = (None, None) if cash_prio == 1 else bs_pick("st_inv", period_end, filed)
        cash = (cash_base or 0.0) + (st_inv or 0.0) if (cash_base is not None or st_inv is not None) else None
        if total_debt is None and cash is None:
            continue
        net_debt = (total_debt - cash) if (total_debt is not None and cash is not None) else None

        ebit = _ltm_at(fl["ebit"], period_end, filed)
        da = _ltm_at(fl["da"], period_end, filed)
        # Only compute LTM EBITDA when both EBIT and D&A are available (do not mislabel EBIT as EBITDA)
        ltm_ebitda = (ebit + abs(da)) if (ebit is not None and da is not None) else None
        ltm_int = _ltm_at(fl["interest"], period_end, filed)
        ltm_int = abs(ltm_int) if ltm_int is not None else None
        cfo = _ltm_at(fl["cfo"], period_end, filed)
        capex = _ltm_at(fl["capex"], period_end, filed)
        # Strictly require both CFO and CapEx (do not mislabel raw CFO as Free Cash Flow)
        ltm_fcf = (cfo - abs(capex)) if (cfo is not None and capex is not None) else None

        net_lev = round(net_debt / ltm_ebitda, 2) if (net_debt is not None and ltm_ebitda and ltm_ebitda > 0) else None
        int_cov = round(ltm_ebitda / ltm_int, 2) if (ltm_ebitda is not None and ltm_int and ltm_int > 0) else None
        cash_st = round(cash / st, 2) if (cash is not None and st and st > 0) else None
        fcf_debt = round(ltm_fcf / total_debt, 3) if (ltm_fcf is not None and total_debt and total_debt > 0) else None

        rows.append((
            int(cik), ticker or "", entity_name, period_end, filed,
            total_debt, st, cash, net_debt, ltm_ebitda, ltm_int, ltm_fcf,
            net_lev, int_cov, cash_st, fcf_debt,
        ))
    return rows


def parse_company_shares(raw, cik):
    """Pure parser: extract strictly PIT common shares outstanding from SEC EDGAR companyfacts XBRL."""
    data = json.loads(raw)
    facts = data.get("facts", {})
    sources = [
        (facts.get("dei", {}), "EntityCommonStockSharesOutstanding", 0),
        (facts.get("us-gaap", {}), "CommonStockSharesOutstanding", 1),
    ]
    by_anchor = {}
    for ns, tag, prio in sources:
        node = ns.get(tag)
        if not node:
            continue
        items = node.get("units", {}).get("shares") or []
        for it in items:
            if str(it.get("form") or "") not in FORMS:
                continue
            end, filed, val = it.get("end"), it.get("filed"), it.get("val")
            if not (end and filed) or not val or float(val) <= 0:
                continue
            key = (end[:10], filed[:10])
            cur = by_anchor.get(key)
            if cur is None or prio < cur[0]:
                by_anchor[key] = (prio, float(val))
    anchors = [k for k in sorted(by_anchor) if k[0] >= "2018-01-01"] or sorted(by_anchor)[-48:]
    return [(int(cik), end, filed, by_anchor[(end, filed)][1]) for end, filed in anchors]


def shares_as_of(store, cik, as_of="9999-12-31"):
    """Return latest strictly PIT shares outstanding filed ON OR BEFORE `as_of`."""
    store.executescript(SCHEMA)
    rows = store.q(
        "SELECT shares_out, filed, period_end FROM issuer_shares WHERE cik=? AND filed<=? "
        "ORDER BY filed DESC, period_end DESC LIMIT 1", (int(cik), str(as_of)[:10]))
    return rows[0] if rows else None


def ingest_fundamentals(store, offline=False, limit=60):
    """Fetch & parse SEC EDGAR companyfacts XBRL for top linked HY/IG issuers + curated ISSUERS."""
    store.executescript(SCHEMA)
    h = {"User-Agent": SEC_UA}
    targets = {}
    for cik, name, _, _ in ISSUERS:
        targets[int(cik)] = ("", name)
    has_ref = store.has_table("issuer_ref")
    if has_ref:
        # Prioritize largest HY issuers first, then largest IG issuers
        for cls, k in (("HY", int(limit * 0.7)), ("IG", int(limit * 0.3))):
            col = "hy_mv" if cls == "HY" else "ig_mv"
            for r in store.q(
                f"SELECT cik, max(ticker) ticker, max(sec_name) name FROM issuer_ref "
                f"WHERE cik IS NOT NULL AND cls=? GROUP BY cik ORDER BY sum({col}) DESC LIMIT ?",
                (cls, k)):
                targets[int(r["cik"])] = (r["ticker"] or "", r["name"] or "")
        # Also include all multi-bond TMT (Communications & Technology) issuers with CIKs for refinancing RV
        if store.has_table("bond_spread_hist"):
            for r in store.q(
                "SELECT i.cik, max(i.ticker) ticker, max(i.sec_name) name FROM issuer_ref i "
                "JOIN bond_spread_hist b ON substr(b.cusip,1,6)=i.cusip6 "
                "WHERE i.cik IS NOT NULL AND b.sector IN ('Communications', 'Technology') "
                "GROUP BY i.cik HAVING count(DISTINCT b.cusip) >= 2 ORDER BY avg(b.spread_bp) DESC LIMIT 45"
            ):
                targets[int(r["cik"])] = (r["ticker"] or "", r["name"] or "")
        # Fill missing tickers for curated ISSUERS if present in issuer_ref
        for cik in list(targets):
            if not targets[cik][0]:
                r = store.q("SELECT max(ticker) t FROM issuer_ref WHERE cik=? AND ticker IS NOT NULL", (cik,))
                if r and r[0]["t"]:
                    targets[cik] = (r[0]["t"], targets[cik][1])

    ok, total_rows, share_rows = 0, 0, 0
    for cik, (ticker, name) in targets.items():
        snap = f"xbrl/CIK{cik:010d}.json"
        try:
            if not offline:
                time.sleep(0.12)  # SEC fair-access: < 10 req/s
            raw = fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", snap, offline, h)
            rows = parse_companyfacts(raw, cik, ticker=ticker, name=name)
            if rows:
                store.x("INSERT OR REPLACE INTO issuer_fundamentals VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows, many=True)
                ok += 1
                total_rows += len(rows)
            sh = parse_company_shares(raw, cik)
            if sh:
                store.x("INSERT OR REPLACE INTO issuer_shares VALUES(?,?,?,?)", sh, many=True)
                share_rows += len(sh)
        except (RuntimeError, ValueError, KeyError):
            continue
    return {"ciks_parsed": ok, "fundamental_snapshots": total_rows, "share_snapshots": share_rows}


REFI_8K_ITEMS = ("1.01", "2.03", "2.04", "3.03")


def parse_sec_refi_8k(raw, cik, ticker="", name=""):
    """Extract real SEC Form 8-K debt refinancing / credit facility events (Items 1.01, 2.03, 2.04, 3.03)."""
    data = json.loads(raw)
    entity = data.get("name") or name or ""
    rec = (data.get("filings") or {}).get("recent") or {}
    forms = rec.get("form") or []
    dates = rec.get("filingDate") or []
    items_l = rec.get("items") or []
    accs = rec.get("accessionNumber") or []
    rows = []
    for form, dt, its, acc in zip(forms, dates, items_l, accs):
        if str(form) != "8-K" or not dt or str(dt) < "2022-01-01":
            continue
        it_list = [str(x).strip() for x in (its if isinstance(its, list) else str(its or "").split(",")) if str(x).strip()]
        matched = [x for x in it_list if x in REFI_8K_ITEMS]
        if not matched:
            continue
        kind = "debt_issuance_refi" if "2.03" in matched else ("debt_acceleration_stress" if "2.04" in matched else "credit_agreement_101")
        acc_clean = str(acc).replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_clean}/{acc}-index.htm"
        rows.append((int(cik), ticker or "", entity, str(dt)[:10], str(form), ",".join(it_list), str(acc), kind, url))
    return rows


def ingest_tmt_refi_8k(store, offline=False, limit=50):
    """Ingest real SEC EDGAR 8-K refinancing & credit-facility filing histories for multi-bond TMT issuers."""
    store.executescript(SCHEMA)
    if not store.has_table("issuer_ref") or not store.has_table("bond_spread_hist"):
        return {"ciks": 0, "refi_events": 0}
    h = {"User-Agent": SEC_UA}
    cands = store.q(
        "SELECT i.cik, max(i.ticker) ticker, max(i.name) name FROM issuer_ref i "
        "JOIN bond_spread_hist b ON substr(b.cusip,1,6)=i.cusip6 "
        "WHERE i.cik IS NOT NULL AND b.sector IN ('Communications', 'Technology') "
        "GROUP BY i.cik HAVING count(DISTINCT b.cusip) >= 2 ORDER BY avg(b.spread_bp) DESC LIMIT ?",
        (int(limit),),
    )
    ok, total = 0, 0
    for r in cands:
        cik = int(r["cik"])
        snap = f"edgar_sub/CIK{cik:010d}.json"
        try:
            if not offline:
                time.sleep(0.12)
            raw = fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", snap, offline, h)
            rows = parse_sec_refi_8k(raw, cik, ticker=r["ticker"] or "", name=r["name"] or "")
            if rows:
                store.x("INSERT OR REPLACE INTO refi_events VALUES(?,?,?,?,?,?,?,?,?)", rows, many=True)
                ok += 1
                total += len(rows)
        except (RuntimeError, ValueError, KeyError):
            continue
    return {"ciks": ok, "refi_events": total}


# ---------------------------------------------------------------- strictly PIT queries & credit screens
def fundamentals_as_of(store, cik, as_of="9999-12-31"):
    """Return an issuer's latest fundamentals filed ON OR BEFORE `as_of` (strict PIT, zero look-ahead).

    Deduplicates by fiscal `period_end` (keeping the latest filing <= `as_of` per fiscal period) and
    orders by `period_end DESC` so comparative prior-year balance-sheet rows in a 10-Q never corrupt QoQ deltas.
    """
    store.executescript(SCHEMA)
    raw_rows = store.q(
        "SELECT * FROM issuer_fundamentals WHERE cik=? AND filed<=? "
        "ORDER BY period_end DESC, filed DESC", (int(cik), str(as_of)[:10]))
    if not raw_rows:
        return None
    by_pe = []
    seen_pe = set()
    for r in raw_rows:
        if r["period_end"] not in seen_pe:
            seen_pe.add(r["period_end"])
            by_pe.append(r)
        if len(by_pe) >= 2:
            break
    cur = by_pe[0]
    prev = by_pe[1] if len(by_pe) > 1 else None
    sh = shares_as_of(store, cik, as_of=as_of)
    out = {
        "cik": cur["cik"], "ticker": cur["ticker"], "name": cur["name"],
        "period_end": cur["period_end"], "filed": cur["filed"],
        "total_debt_mm": round(cur["total_debt"] / 1e6, 1) if cur["total_debt"] is not None else None,
        "st_debt_mm": round(cur["st_debt"] / 1e6, 1) if cur["st_debt"] is not None else None,
        "cash_mm": round(cur["cash"] / 1e6, 1) if cur["cash"] is not None else None,
        "net_debt_mm": round(cur["net_debt"] / 1e6, 1) if cur["net_debt"] is not None else None,
        "ltm_ebitda_mm": round(cur["ltm_ebitda"] / 1e6, 1) if cur["ltm_ebitda"] is not None else None,
        "ltm_fcf_mm": round(cur["ltm_fcf"] / 1e6, 1) if cur["ltm_fcf"] is not None else None,
        "shares_out": sh["shares_out"] if sh else None,
        "net_leverage": cur["net_leverage"],
        "interest_coverage": cur["interest_coverage"],
        "cash_st_debt": cur["cash_st_debt"],
        "fcf_to_debt": cur["fcf_to_debt"],
    }
    if prev and cur["net_leverage"] is not None and prev["net_leverage"] is not None:
        gap_days = (pd.Timestamp(cur["period_end"]) - pd.Timestamp(prev["period_end"])).days
        if 45 <= gap_days <= 185:
            out["leverage_chg_qoq"] = round(cur["net_leverage"] - prev["net_leverage"], 2)
    return out


def leverage_screen(store, cls=None, top=15):
    """Cross-sectional credit fundamental screen: highest net leverage, lowest interest coverage, worst deterioration."""
    store.executescript(SCHEMA)
    join_ref = ""
    where_cls = ""
    args = ()
    if cls and store.has_table("issuer_ref"):
        join_ref = "JOIN (SELECT DISTINCT cik, cls FROM issuer_ref WHERE cik IS NOT NULL) r ON r.cik=f.cik "
        where_cls = "WHERE r.cls=? "
        args = (cls.upper(),)
    # Pick latest fiscal period_end (and latest filing for that period) per issuer
    raw = store.q(
        f"SELECT f.* FROM issuer_fundamentals f {join_ref}{where_cls}"
        f"ORDER BY f.cik, f.period_end DESC, f.filed DESC", args)
    if not raw:
        return {"note": "no XBRL fundamentals ingested yet; run ingest --only fundamentals"}
    latest_rows = []
    deltas = {}
    by_cik = {}
    for r in raw:
        by_cik.setdefault(int(r["cik"]), []).append(r)
    for cik, clist in by_cik.items():
        dedup = []
        seen_pe = set()
        for r in clist:
            if r["period_end"] not in seen_pe:
                seen_pe.add(r["period_end"])
                dedup.append(r)
        if dedup:
            latest_rows.append(dedup[0])
            if len(dedup) >= 2 and dedup[0]["net_leverage"] is not None and dedup[1]["net_leverage"] is not None:
                gap_days = (pd.Timestamp(dedup[0]["period_end"]) - pd.Timestamp(dedup[1]["period_end"])).days
                if 45 <= gap_days <= 185:
                    deltas[cik] = round(dedup[0]["net_leverage"] - dedup[1]["net_leverage"], 2)
    df = pd.DataFrame(latest_rows)
    df["lev_chg"] = df["cik"].map(deltas)
    fmt = lambda z: [{
        "cik": int(r.cik), "ticker": r.ticker, "name": r.name, "filed": r.filed, "period_end": r.period_end,
        "total_debt_bn": round(r.total_debt / 1e9, 2) if pd.notna(r.total_debt) else None,
        "net_leverage": None if pd.isna(r.net_leverage) else round(float(r.net_leverage), 2),
        "lev_chg": None if pd.isna(r.lev_chg) else float(r.lev_chg),
        "interest_coverage": None if pd.isna(r.interest_coverage) else round(float(r.interest_coverage), 2),
        "cash_st_debt": None if pd.isna(r.cash_st_debt) else round(float(r.cash_st_debt), 2),
        "fcf_to_debt": None if pd.isna(r.fcf_to_debt) else round(float(r.fcf_to_debt), 3),
    } for r in z.itertuples()]
    valid_lev = df[df["net_leverage"].notna() & (df["net_leverage"] > 0) & (df["net_leverage"] < 30)]
    valid_cov = df[df["interest_coverage"].notna() & (df["interest_coverage"] > 0) & (df["interest_coverage"] < 50)]
    valid_chg = df[df["lev_chg"].notna()]
    return {
        "issuers_covered": len(df),
        "highest_net_leverage": fmt(valid_lev.nlargest(top, "net_leverage")),
        "lowest_interest_coverage": fmt(valid_cov.nsmallest(top, "interest_coverage")),
        "largest_leverage_increase": fmt(valid_chg.nlargest(top, "lev_chg")),
    }
