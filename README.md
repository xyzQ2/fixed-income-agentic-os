# Fixed-Income Agentic Research OS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25852504.svg)](https://doi.org/10.5281/zenodo.25852504)
[![SSRN](https://img.shields.io/badge/SSRN-7890999-0e5e66.svg)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7890999)
[![Tests](https://img.shields.io/badge/offline%20tests-72%20passing-2f7a4e.svg)](tests/test_agentos.py)

An institutional-grade agentic research platform for a fixed-income & credit desk at an asset manager, hedge fund, or regulated bank. A five-agent research pod monitors full US Treasury, SOFR repo/OIS swap, primary dealer, HY/IG/CLO/CMBS credit-spread, and FINRA TRACE data alongside SEC EDGAR 8-K/N-PORT/XBRL filings and live news catalysts. Agents maintain a bitemporal knowledge graph, generate and test net-of-cost investment hypotheses in a constrained declarative DSL, run cross-sectional Merton and curve-RV screens, audit candidates for fundamental value traps, and queue structured Trade Memos for named human PM sign-off.

**Working Paper:** [Zenodo (DOI: 10.5281/zenodo.25852504)](https://zenodo.org/records/25852504) · [SSRN (Abstract #7890999)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7890999) · [PDF](paper/fi_agentos_whitepaper.pdf) · [LaTeX](paper/fi_agentos_whitepaper.tex)
**Design write-up:** [Design write-up](docs/index.html)
**Interactive architecture:** [Interactive architecture diagram](docs/architecture.html) ([source spec](docs/architecture.archify.json))
**Full technical architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)

> Research platform built on public and desk-accessible data (replacing public adapters with licensed institutional feeds such as FINRA TRACE BTDS, ICE/BVAL, live dealer runs, and Street Adjusted EBITDA requires no changes to the statistical gates or governance kernel). Not investment advice. No agent in the system has a trading, order-routing, or external-write tool.
>
> Proprietary: all rights reserved. See [LICENSE](LICENSE).

## Interface & Architecture Previews

![Interactive institutional architecture diagram: 5-agent pod, PIT data layer, net-of-cost quant & RV engine, tamper-evident SHA-256 audit, and RBAC human gate](docs/img/ui-architecture.png?v=20261231b)
![Overview: pending human review queue, 9 synced exploratory PM Trade Memos, desk figures, latest credit brief, and agentic audit metrics](docs/img/ui-overview.png?v=20261231b)
![Portfolio and regimes: borrow-adjusted 7-sleeve ERC multi-desk blotter, PIT macro regimes, orthogonal sleeves, TMT refinancing RV, and single-name credit curves](docs/img/ui-portfolio.png?v=20261231b)
![Alpha, RV and funding: live SOFR & DTCC swap spreads with 1W/1M deltas, Primary Dealer HY inventory deltas, interactive monthly credit spread changes by rating tier & HY overall, iBonds 2027–2032 HY term structure, ETF-implied rating tiers, BSM-Merton structural credit, net-of-cost HYG curve RV, PIT SEC XBRL leverage screen, and 30-day 144A primary supply](docs/img/ui-alpha.png?v=20261231b)
![Signals and markets: live hypothesis readings, forward signal ledger, full market snapshot, 14-day theme pressure, and interactive spreads over time & LLM/model mispriced dislocations explorer](docs/img/ui-signals.png?v=20261231b)
![Credit: issuer lookup with PIT SEC XBRL fundamentals, automated Value-Trap Risk scoring, rating tiers, fund holdings across 36 ETFs & N-PORT, 8-K filings, and live news catalysts](docs/img/ui-credit.png?v=20261231b)
![Hypotheses: submitted specs, t-statistics vs Bonferroni hurdle, net-of-cost gates, and approval status](docs/img/ui-trials.png?v=20261231b)
![Research runs: 5-agent pod launcher, run history, and live hash-chained audited decision trace](docs/img/ui-run.png?v=20261231b)
![Knowledge graph: force-directed bitemporal graph of issuers, sectors, themes, rating transitions, typed credit events, and market series](docs/img/ui-kg.png?v=20261231b)

## What the System Does

| Capability | What It Does |
|---|---|
| **Net-of-cost predictive & RV signals** | Builds **294+ point-in-time daily/weekly features** across 43 FRED series (11 UST tenors, TIPS real yields, breakevens, Fed liquidity, BB/B/CCC OAS [trailing 3y window on FRED], SLOOS — with ALFRED initial-release vintages for revised macro series), Treasury.gov same-day par curves, NY Fed SOFR/repo dispersion & Primary Dealer inventory, US Treasury OFR Financial Stress Index (official 2-business-day lag), DTCC credit & USD SOFR OIS swaps, 7 FINRA TRACE datasets (195 series), 18–24 year dividend-reinvested ETF total returns, and fixed-panel 8-K counts. Evaluates hypotheses with **per-series PIT publication-lag calendars** (1d market / 2d OFR & daily TRACE / 5d weekly macro / 7d Primary Dealers / 22d monthly securitized TRACE / 30d quarterly SLOOS), a **fixed calendar OOS split (`2021-01-01`)** for long-history series, **dynamic par-bond duration & convexity** (DV01-neutral 2s10s), default-adjusted credit carry, **VIX-scaled stress transaction costs** (with sensitivity multipliers), **daily-tranched P&L + Newey-West HAC t-stats**, **Bonferroni & online alpha-spending FWER hurdles**, **Deflated Sharpe Ratio (DSR)**, **CSCV PBO**, regime breakdowns, and marginal Sharpe contribution. |
| **Cross-sectional credit alpha & ratings** | Tracks **36 daily bond, HY, Fallen Angel, CLO, CMBS, and Senior Loan ETFs** (SEC Rule 6c-11) using **Yield-to-Worst (YTW)** spreads over the full Treasury curve with automated call-risk flagging (`YTM - YTW > 25 bps`), persistent daily spread history (`bond_spread_hist`), a 2027–2032 HY maturity ladder (`IBHG`–`IBHL`), daily **ETF-implied rating tiers & Fallen Angel detection** (subject to month-end index rebalance cadence), SEC Rule 17g-7(b) historical NRSRO ROCR XML parsing with statutory lag, an exact **Black-Scholes-Merton (1974) / KMV structural credit solver** (solving asset value, asset vol, Distance-to-Default, model-implied 1Y risk-neutral PD, and Merton implied spread vs live bond spreads using PIT SEC XBRL shares + ST/LT debt, with transparent `equity_stress_proxy` fallback where XBRL inputs are absent), **cheap/rich curve RV** net of a 45 bp spread bid-ask hurdle (`spread_bp`), and strictly point-in-time **SEC EDGAR XBRL fundamentals** (`filed`-date indexed, interim LTM via exact `FY_prior + YTD_cur - YTD_prior`). |
| **Bitemporal knowledge & catalyst layer** | Links issuers, sectors, macro themes, rating migrations, typed credit events, and market series in a bitemporal graph (`valid_time` + immutable `known_time`) queryable `as_of` any historical date. Material credit-distress 8-K items (Items `1.03`, `2.04`, `2.06`, `3.01`, `4.02` separated from routine Item `5.02` executive departures), daily rating transitions, and live news/social feeds (Finnhub, Massive/Polygon, GDELT, Google News, X API v2) power experimental deterministic **Value-Trap Screening Audits** (failing closed to `UNKNOWN` when US-GAAP XBRL / 8-K coverage is absent, e.g., foreign IFRS issuers) while staying strictly excluded from historical backtests. |
| **Tradable multi-signal portfolio & PIT regimes** | Restricts live autonomous hypothesis discovery to **21 liquid tradable instruments** (12 Treasury rates, curve slopes `1s3s/2s5s/3s5s/5s7s/5s10s/2s10s`, and DV01-neutral curve boxes `BOX_1S3S_5S10S`, `BOX_2S5S_5S10S`, `BOX_3S5S_5S7S` + 9 liquid credit/CDX/curve/basis/loan ETFs with self-financing modified-duration-matched UST hedges), computes exact DV01-neutral **carry + roll-down decay** (`CR_DECAY_*`), upgrades Gate 5 to **non-overlapping daily MTM Newey-West HAC (`oos_hac_t_above_1.5`)**, detects strictly PIT **macro regimes** (vol 1990–2026; curve 1976–2026), and combines orthogonal IS-qualified sleeves in `agentos/portfolio.py` (`GET /api/portfolio`, `python3 -m agentos portfolio`) via monthly expanding-window **ERC risk parity** with a unified **net key-rate DV01 + CS01 ladder** and **50 bp/yr short-ETF borrow in the base case** (`+0.53` OOS SR, `HAC +1.33`, `PSR 0.903`, `DSR_139 0.099`, contemporaneous daily `beta_HY 0.108` / weekly `0.177`, `-382 bp` MDD; exploratory, frozen `2026-12-31` for forward tracking; rolling-cutoff perturbation check). |
| **HY/IG Credit Desk, Preliminary FINRA TRACE & Unified Recommendations** | `agentos/credit_desk.py` (`GET /api/credit-desk`, `python3 -m agentos credit-desk`) and `agentos/trace_pricing.py` (`GET /api/trace-studies`, `--only trace`) construct **1,284 performing pari-passu corporate credit curves** (CS01-neutral net spread carry + curvature roll-down normalized per $1 gross balance-sheet notional), ingest **91,028 end-of-day FINRA TRACE corporate bond closes** (`89,255` daily G-spreads across `83` CUSIPs `2021–2026`, including matured 2022–2026 bonds, via disk-cached SandBase API), run a **preliminary dynamically tenor-rolled FINRA TRACE curve diagnostic** across five HY ladders (`CHTR`, `SIRI`, `IRM`, `OUT`, `LUMN`, `1,434` days, `28` monthly rolls, contractual coupon carry minus lagged SOFR funding: `+0.42` daily SR / `DSR 0.045` at `40 bp` TC, turning negative at `-0.05` SR under `149 bp` institutional HY cash TC and `-0.24` SR with `50 bp/yr` borrow), and evaluate TMT refinancing dynamics (`n=131` TRACE `[-10,0]` anchors, `p=0.374`, non-significant). `agentos/recommendations.py` (`GET /api/recommendations`, `POST /api/recommendations/sync`, `python3 -m agentos recommendations --sync`) applies a provisional TRACE filter (`POST` `-1.47`, `HPP` `-0.03` funded) and queues **9 deduplicated RBAC-gated exploratory PM Trade Memos**. |
| **Autonomous 5-agent hedge-fund pod & live ledger** | Runs **Data & Market-Anomaly**, **Catalyst & Knowledge**, **Quant Alpha Researcher** (in-sample only), **Independent Model-Risk Evaluator** (holdout-only, two-pass direct-disclosure barrier), and **Trade Structuring & PM Brief** agents. Emits structured **Trade Memos** with Walk-Forward Proof Cards (including tranched net Sharpe, HAC t-stats, DSR, and CSCV PBO) queued for server-bound RBAC, revocable human PM approval, and records an **append-only forward live paper-trading signal ledger** (`signal_ledger` / `GET /api/ledger`) accumulating true out-of-time performance past LLM training cutoffs. |

### How One Research Cycle Runs (`--pod`)

1. **Data & Market-Anomaly Agent** audits live market plumbing: SOFR repo dispersion, SOFR OIS swap spreads, Primary Dealer HY inventory, daily rating migrations / Fallen Angels, 30-day 144A primary supply, and cross-sectional Merton/curve-RV dislocations.
2. **Catalyst & Knowledge Agent** converts live Finnhub, Massive/Polygon, GDELT, X, and RSS headlines into typed credit events in the bitemporal knowledge graph and audits candidate issuers for fundamental value traps (LME/uptiering, leverage spikes, weak interest coverage, 8-K distress).
3. **Quant Alpha Researcher Agent** reviews trial memory, queries the Thompson-sampling family allocator, inspects cross-sectional alpha radar, and runs in-sample walk-forward tests. Every specification tested anywhere in the registry raises the Bonferroni significance hurdle.
4. **Independent Model-Risk Evaluator Agent** runs each submission **once** on the held-out test set and applies **7 binding gates**: Bonferroni-deflated in-sample significance, anchored in-sample walk-forward stability, holdout sample size, holdout sign match, **holdout non-overlapping daily MTM HAC `t >= 1.5`** (`oos_hac_t_above_1.5`), **positive holdout tranched & daily MTM net-of-cost Sharpe**, and non-redundancy (`|corr| < 0.7`, strictly in-sample). Computes DSR, CSCV PBO, max drawdown, regime stress splits, and marginal Sharpe contribution. A second evaluator pass—blind to holdout results—writes the only text feedback the researcher ever sees.
5. **Trade Structuring & PM Brief Agent** writes the daily IG/HY credit brief and emits structured **Trade Memos** (leg structure, DV01 hedge ratio, Walk-Forward Proof Card, live value-trap audit, kill criteria) queued for human PM sign-off.
6. **Human PM / Model-Risk Reviewer** approves, rejects (note required), or revokes signals and Trade Memos via the RBAC-protected Web UI and API.

## Institutional Controls (Informed by SR 11-7 / SR 26-2 Model-Risk Principles)

> **Regulatory scope note:** On April 17, 2026, the Federal Reserve, OCC, and FDIC issued **SR 26-2** (*Revised Guidance on Model Risk Management*), superseding SR 11-7 while explicitly placing generative and agentic AI outside formal MRM guidance scope (expecting enterprise risk management and internal controls instead). `fi-agentos` implements software controls *informed by* SR 11-7 / SR 26-2 principles; software controls alone do not constitute regulatory compliance or independent supervisory validation.

- **Zero LLM-generated execution code.** Hypotheses are declarative JSON checked against strict whitelists at both the tool schema and trust boundary (`research.validate()`). Agents have no shell, filesystem, or trading tools.
- **Structural holdout isolation, daily tranching & overfitting discipline.** Only Pass 1 of the evaluator sees holdout data (once per spec); Pass 2 is blind to OOS metrics, restricting feedback leakage to at most the single binary promotion bit per submission (`|corr| >= 0.95` near-copies are refused). Long-history series share a **fixed calendar OOS split (`2021-01-01`)** covering the 2022 rate shock and 2023–2026 credit cycle. Every test raises the Bonferroni hurdle (with an online alpha-spending FWER hurdle also reported); CSCV PBO, Deflated Sharpe Ratio, **Newey-West HAC t-stats**, and **daily-tranched net Sharpe** (with dynamic par-bond duration/convexity, DV01-neutral 2s10s, default-adjusted credit carry, and VIX-scaled stress transaction costs) are reported on every Proof Card.
- **Strict point-in-time (PIT) hygiene & forward verification.** Per-series publication lags (`PUB_LAG_BDAYS`: 1d daily closes, 2d OFR FSI & daily FINRA TRACE, 5d weekly macro, 7d NY Fed Primary Dealers, 22d monthly securitized TRACE, 30d quarterly Fed SLOOS) plus ALFRED initial-release-only vintages (`output_type=4`) for revised macro series; SEC EDGAR XBRL fundamentals (exact `FY_prior + YTD_cur - YTD_prior` LTM) & share counts filter strictly on `filed <= as_of`; SEC Rule 17g-7 NRSRO historical ratings enforce statutory 365-day / 730-day `known_date` lags; live news/social/X items carry immutable `known_time` and never enter historical backtests; and `signal_ledger` accumulates out-of-time forward calls marked against subsequent closes.
- **Tamper-evident SHA-256 hash-chained append-only audit log with completeness checks.** Every model turn, exact tool input/output, crash recovery, and human decision is stored in an append-only audit table with database mutation triggers **and** a SHA-256 hash chain (`audit_chain` + `GET /api/audit/verify` / `python3 -m agentos verify-audit`). Verification fails closed if any row is tampered with **or** unchained, and Postgres audit writes serialize via `pg_advisory_xact_lock` + pre-drawn `nextval()` IDs. True external WORM immutability (protecting against privileged DBAs) requires enterprise S3 Object Lock archival in VPC deployment.
- **Server-bound RBAC, revocable approvals & crash recovery.** Optional Bearer-token RBAC (`viewer` / `reviewer` / `admin` via `AGENTOS_API_TOKENS`) uses constant-time `hmac.compare_digest` verification and binds approval/revocation/memo actor identity server-side to the authenticated principal (rejecting client-supplied reviewer mismatch with `403`). Includes compare-and-set approvals, revocable approvals (`POST /api/trials/{id}/revoke`), startup orphan-run recovery (`aborted_on_restart`), strict host allow-listing, security response headers (`nosniff`, `DENY`, `no-store`), and same-site `application/json` write enforcement.
- **Model-agnostic & truly portable enterprise storage.** Native support for **Google Gemini** (`gemini-3.1-pro-preview`), **Claude API**, **Amazon Bedrock**, **Google Vertex AI**, **Microsoft Foundry**, any **OpenAI-compatible** on-prem endpoint (vLLM), and offline **replay cassettes**. All modules use portable store abstractions (`executescript`, `has_table`, `table_columns`, standard ISO cutoffs) compatible with both zero-config SQLite locally and the full **Postgres + TimescaleDB** backend (`AGENTOS_DB_URL` + `migrate-pg`, with optional `pgvector` schema hook).

## Quick Start

Requires Python 3.11 or later.

```bash
git clone <repo-url> && cd fi-agentos
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Ingest data (all sources, or target a single subsystem with --only)
python3 -m agentos ingest
python3 -m agentos ingest --only rates   # fred | rates | etf | finra | dtcc | nport | refdata | ratings | fundamentals | social | equity

# 2. Run the full offline test suite (72 tests incl. dynamic TRACE, BSM residual, WAL & rolling perturbation checks)
python3 -m pytest -q

# 3. Inspect the multi-desk ERC portfolio, credit desk curves/N-PORT study, and queue PM Trade Memos
python3 -m agentos portfolio
python3 -m agentos credit-desk
python3 -m agentos recommendations --sync

# 4. Launch the Web UI & REST API at http://127.0.0.1:8765
python3 -m agentos serve --port 8765
```

### Running Live 5-Agent Pod Cycles & Weekly Scheduling

```bash
# Option A: Google Gemini (put AGENTOS_PROVIDER=gemini and GEMINI_API_KEY=... in .env)
python3 -m agentos cycle --pod --submissions 3

# Option B: Claude API (put ANTHROPIC_API_KEY=... in .env)
AGENTOS_PROVIDER=anthropic python3 -m agentos cycle --pod --submissions 3

# Replay a recorded cassette offline at zero cost
AGENTOS_PROVIDER=replay AGENTOS_CASSETTE=cassettes/demo_cycle3.jsonl AGENTOS_DB=/tmp/replay.db \
  python3 -m agentos cycle --offline

# Schedule an automated weekly Sunday 09:00 pod run via macOS launchd
python3 -m agentos schedule --action install --cadence sunday --mode cycle --hour 9 --minute 0
python3 -m agentos schedule --action status

# Verify the SHA-256 audit hash chain, mark the live signal ledger, or migrate SQLite -> Postgres/TimescaleDB
python3 -m agentos verify-audit
python3 -m agentos ledger
python3 -m agentos migrate-pg --pg-url postgresql+psycopg://user:pass@host:5432/agentos
```

## Configuration (`.env` / Environment Variables)

All secrets stay in a local, git-ignored `.env` file.

| Variable | Default | Purpose |
|---|---|---|
| `AGENTOS_PROVIDER` | `anthropic` | `gemini`, `anthropic`, `bedrock`, `vertex`, `foundry`, `openai_compat`, or `replay` |
| `AGENTOS_MODEL` | provider default | e.g. `gemini-3.1-pro-preview`, `claude-opus-5-5` |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | none | Google Gemini API key (when `AGENTOS_PROVIDER=gemini`) |
| `ANTHROPIC_API_KEY` | none | Claude API key (when `AGENTOS_PROVIDER=anthropic`) |
| `AWS_REGION`, `VERTEX_PROJECT_ID`, `FOUNDRY_RESOURCE` | none | Cloud-hosted Claude settings |
| `OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_API_KEY` | none | On-prem vLLM or OpenAI-compatible `/chat/completions` endpoint |
| `FRED_API_KEY` | none | Free FRED API key (official JSON API for all 43 FRED series) |
| `FINRA_CLIENT_ID`, `FINRA_CLIENT_SECRET` | none | Free FINRA API credentials for 7 TRACE fixed-income aggregate datasets |
| `OPENFIGI_API_KEY` | none | Optional free OpenFIGI key (10x faster CUSIP-to-issuer mapping) |
| `FINNHUB_API_KEY`, `MASSIVE_API_KEY` / `POLYGON_API_KEY`, `X_BEARER_TOKEN` | none | Optional live news & credit-desk social catalyst feeds (PIT, live-only) |
| `AGENTOS_DB` / `AGENTOS_DB_URL` | `data/agentos.db` | SQLite file path, or `postgresql+psycopg://...` for Postgres/TimescaleDB |
| `AGENTOS_API_TOKENS` | open localhost | Optional RBAC tokens: `tok1:alice:admin,tok2:bob:reviewer,tok3:carol:viewer` |
| `AGENTOS_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Hostname allow-list blocking DNS-rebinding attacks |
| `SEC_USER_AGENT` | generic | SEC EDGAR fair-access contact string |

## Data Sources

All data is snapshotted to `data/snapshots/` for deterministic offline replay and testing:

- **Rates, Curves, Funding & Stress:** 43 FRED series (all 11 nominal UST tenors, TIPS real yields `DFII5`–`DFII30`, breakevens, `IORB`/`RRPONTSYD`/`WRESBAL`, HY rating-tier OAS `BB`/`B`/`CCC`, HY effective yield & total return, Fed SLOOS `DRTSCILM`, `STLFSI4`); same-day 3:30 PM ET **Treasury.gov** daily par curve; **NY Fed Markets Data API** (`SOFR`, repo `p99 - p01` dispersion, volume, 30d/90d/180d compounded SOFR, `BGCR`/`TGCR`/`EFFR`/`OBFR`, weekly **Primary Dealer** HY/IG/UST net positions); **US Treasury OFR Financial Stress Index** (daily back to 2000); and **DTCC `CFTC_CUMULATIVE_RATES`** trade-derived spot USD SOFR OIS swap curve (1Y–30Y) & live swap spreads.
- **Credit, Derivatives & TRACE:** **DTCC CFTC & SEC SBSDR** daily credit swaps (CDX IG 5Y, CDX HY price, index & single-name CDS volume); **FINRA TRACE** (7 datasets, 195 daily/monthly series: corporate & 144A market breadth and sentiment with derived net customer buying, corporate/agency capped institutional block volume, Treasury daily D2C vs ATS aggregates, and securitized ABS/MBS/TBA capped volume); **Federal Register** daily financial-regulatory rule flow.
- **36 Daily Bond, HY, CLO, CMBS & Loan ETFs + Long History:** SEC Rule 6c-11 daily holdings from **BlackRock iShares** (19 bond/HY/Fallen Angel/iBonds 2027–2032 ladder + `CLOA` AAA CLO, `BCLO` BBB–B CLO, `CMBS`, `EMHY`, `EMB` — capturing YTW, YTC, mod/real duration, effective date, and 144A flags), **SPDR** (`SPBO`/`SPSB`/`SPIB`/`SPLB`/`JNK`/`SJNK`/`SRLN` Senior Loans + full inception-to-date NAV/flow history), **VanEck** (`ANGL` Fallen Angels daily holdings + NAV/premium-discount back to 2012), and **Vanguard** month-end; plus **14–24 year dividend-reinvested ETF total-return panels across 16 curve & basis ETFs** (`VCSH`, `VCIT`, `VCLT`, `IEI`, `SJNK`, `SHYG`, `FALN`, `ANGL`, `BKLN`, `HYG`, `JNK`, `LQD`, `HYGH`, `SHY`, `IEF`, `TLT`) and **90+ parent equity histories** for Merton divergence and TMT refinancing event studies.
- **Ratings, Filings, Fundamentals & Live Catalysts:** Daily **ETF-implied rating tiers & Fallen Angel transitions** (subject to month-end index rebalance cadence); **SEC Rule 17g-7(b) NRSRO ROCR XML** historical parser (statutory 12m/24m lag); **SEC N-PORT** quarterly fund cash, redemptions, and active weights vs USIG/USHY; **OpenFIGI + SEC** free issuer reference linking 4,451 issuers to CIK/SIC/equity tickers; **SEC EDGAR `companyfacts` XBRL** PIT quarterly credit ratios (**6,771** snapshots across **96 CIKs**, `filed`-date indexed, exact interim LTM & LTM FCF) plus **370 real Form 8-K Items `1.01/2.03/2.04/3.03` TMT debt-refinancing filings**; and live PIT news/social catalysts (**Finnhub**, **Massive/Polygon**, **GDELT 2.0**, **Google News RSS**, **X API v2**).

## Honest Limitations & Enterprise VPC Path

- Cash HY/IG index OAS backtests use dynamic par-bond duration/convexity, default-drag carry, and VIX-scaled transaction cost models (`TARGET_META`), while `ETF_HY_XS_UST` and `ETF_IG_XS_UST` use real 18–24 year dividend-reinvested ETF excess returns; CUSIP-level real-time TRACE prints require a licensed BTDS/144A-BTDS feed. Note also that FRED limits public ICE BofA OAS series (`BAMLH0A0HYM2`, `BAMLC0A0CM`, etc.) to a trailing 3-year window (`2023-12-26` onward in our snapshot), whereas `BAA10Y` spans `1986–2026`.
- Pretrained LLMs have seen public market history prior to their knowledge cutoff; the fixed `2021-01-01` holdout guards against search overfitting, while the immutable `signal_ledger` accumulates true out-of-time forward performance going forward.
- Cross-sectional bond spread history (`bond_spread_hist`) builds daily from scheduled snapshots; full multi-year cross-sectional backtesting requires either accumulated snapshots or a licensed historical bond pricing feed (ICE/BVAL/TRACE BTDS), and SEC Rule 17g-7 NRSRO ROCR XML files must be downloaded into `data/snapshots/nrsro/` to populate `nrsro_ratings`.
- The fixed 8-K event panel is constructed from surviving large issuers (survivorship bias), and issuer linkage maps CUSIP6 to parent CIK/ticker without a licensed LEI/guarantor/OpCo-HoldCo legal-entity hierarchy.
- DWS (`HYLB`), Invesco (`BKLN`/`PHB`), and Schwab (`SCYB`) block unauthenticated direct CSV downloads via WAF (kept un-scraped; covered via SEC N-PORT and total-return history).
- Firm-VPC production deployment adds corporate SSO/OIDC/SAML in front of the API, external WORM object-lock archival (e.g., S3 Object Lock) beyond DB-level triggers, and OpenTelemetry tracing.

## Repository Layout

```text
agentos/
  data.py            FRED (API + CSV), SEC EDGAR 8-K, news RSS, snapshots, theme seeds
  rates.py           Treasury.gov par curve, NY Fed SOFR & Primary Dealers, OFR FSI, DTCC SOFR swaps
  etf.py             36 ETFs (iShares YTW/144A/iBonds/CLO/CMBS, SPDR, VanEck, Vanguard), spread history, 18y TR
  credit.py          DTCC CDS, SEC N-PORT, 7 FINRA TRACE datasets, Federal Register, unified credit_intel
  refdata.py         CUSIP6 -> OpenFIGI -> SEC CIK/SIC/8-K/news issuer master
  ratings.py         Daily ETF-implied rating buckets, Fallen Angel detector, SEC 17g-7 NRSRO XML parser
  fundamentals.py    Strictly PIT SEC EDGAR companyfacts XBRL credit ratios & leverage screens
  social.py          PIT live Finnhub, Massive/Polygon, GDELT 2.0, and X API v2 catalyst feeds
  research.py        Declarative DSL, 21 tradable targets, curve boxes & carry/roll decay, exact convexity, HAC, DSR, PBO, PIT regimes
  portfolio.py       Expanding-window ERC risk-parity multi-signal composite, vol targeting, live credit sleeve
  credit_desk.py     Performing corporate credit curves (DV01-neutral roll & CUSIPs), TMT refi RV, 6y SEC N-PORT bond study
  recommendations.py Unified 4-archetype institutional Trade Recommendation Engine (deduplicated RBAC-gated PM memos)
  cross_sectional.py Merton equity-to-credit lead-lag (verified BSM solver), cheap/rich curve RV, forced-flow & alpha radar
  llm.py             Model-agnostic adapter (Gemini, Claude, Bedrock, Vertex, Foundry, OpenAI-compat, replay)
  kernel.py          Per-agent tool grants, turn/token caps, error recovery, audit logging
  agents.py          5-agent pod (Anomaly, Knowledge/Catalyst, Researcher, 2-pass Evaluator, Trade Structuring/Brief)
  store.py           SQLite WAL store with BEGIN IMMEDIATE SHA-256 hash-chained append-only audit & Trade Memos
  storage_pg.py      Postgres + TimescaleDB + pgvector + WORM audit backend & SQLite migrator
  schedule.py        macOS launchd / cron scheduler (weekly Sunday pod or weekday ingest)
  api.py             FastAPI service, RBAC auth, revocable human gate, portfolio/credit-desk/recommendations APIs
  static/            Zero-build single-page web UI (Overview, Portfolio & Regimes, Hypotheses, Signals, Alpha/RV, Credit, Runs, KG)
tests/               72 offline unit, integration & formal zero-look-ahead regression tests (zero API cost)
cassettes/           Recorded live model turns for deterministic replay
docs/                Design write-up, interactive architecture diagram, and UI screenshots
```

## Citation

If you reference this platform or working paper, please cite:

```bibtex
@misc{hassan2026fiagentos,
  author       = {Farooq Hassan},
  title        = {Governance-First Agentic Research for Fixed Income: Holdout Isolation, Net-of-Cost Gates, and Credit-Desk Diagnostics},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo / SSRN},
  doi          = {10.5281/zenodo.25852504},
  url          = {https://zenodo.org/records/25852504},
  note         = {SSRN Working Paper 7890999: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7890999}
}
```

## License

Copyright (c) 2026 xyzQ2. All rights reserved. Proprietary software published for review only. Bundled third-party components keep their own licences, listed in [LICENSE](LICENSE).
