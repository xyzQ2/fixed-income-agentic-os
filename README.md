# Fixed-Income Agentic Research OS

An institutional-grade agentic research platform for a fixed-income & credit desk at an asset manager, hedge fund, or regulated bank. A five-agent research pod monitors full US Treasury, SOFR repo/OIS swap, primary dealer, HY/IG/CLO/CMBS credit-spread, and FINRA TRACE data alongside SEC EDGAR 8-K/N-PORT/XBRL filings and live news catalysts. Agents maintain a bitemporal knowledge graph, generate and test net-of-cost investment hypotheses in a constrained declarative DSL, run cross-sectional Merton and curve-RV screens, audit candidates for fundamental value traps, and queue structured Trade Memos for named human PM sign-off.

**Design write-up:** [Design write-up](docs/index.html)
**Interactive architecture:** [Interactive architecture diagram](docs/architecture.html) ([source spec](docs/architecture.archify.json))
**Full technical architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)

> Research platform built on public and desk-accessible data. Not investment advice. No agent in the system has a trading, order-routing, or external-write tool.
>
> Proprietary: all rights reserved. See [LICENSE](LICENSE).

## Interface & Architecture Previews

![Interactive institutional architecture diagram: 5-agent pod, PIT data layer, net-of-cost quant & RV engine, hash-chained WORM audit, and RBAC human gate](docs/img/ui-architecture.png)
![Overview: pending human review queue with t-stat vs hurdle strip, desk figures, latest credit brief, and agentic audit metrics](docs/img/ui-overview.png)
![Alpha, RV and funding: live SOFR repo dispersion & OIS swap spreads, Primary Dealer HY inventory, iBonds 2027–2032 HY term structure, ETF-implied rating tiers & Fallen Angels, Merton equity-to-credit divergence, net-of-cost HYG curve RV, PIT SEC XBRL leverage screen, and 30-day 144A primary supply](docs/img/ui-alpha.png)
![Credit: issuer lookup with PIT SEC XBRL fundamentals, automated Value-Trap Risk scoring, rating tiers, fund holdings across 36 ETFs & N-PORT, 8-K filings, and live news catalysts](docs/img/ui-credit.png)
![Hypotheses: submitted specs, t-statistics vs Bonferroni hurdle, net-of-cost gates, and approval status](docs/img/ui-trials.png)
![Signals and markets: live hypothesis readings, full 11-tenor UST curve & macro snapshot, and 14-day theme pressure](docs/img/ui-signals.png)
![Research runs: 5-agent pod launcher, run history, and live hash-chained audited decision trace](docs/img/ui-run.png)
![Knowledge graph: force-directed bitemporal graph of issuers, sectors, themes, rating transitions, typed credit events, and market series](docs/img/ui-kg.png)

## What the System Does

| Capability | What It Does |
|---|---|
| **Net-of-cost predictive & RV signals** | Builds **295+ point-in-time daily/weekly features** across 43 FRED series (11 UST tenors, TIPS real yields, breakevens, Fed liquidity, BB/B/CCC OAS, SLOOS), Treasury.gov same-day par curves, NY Fed SOFR/repo dispersion & Primary Dealer inventory, US Treasury OFR Financial Stress Index, DTCC credit & USD SOFR OIS swaps, 7 FINRA TRACE datasets (195 series), 18–24 year dividend-reinvested ETF total returns, and fixed-panel 8-K counts. Evaluates hypotheses with realistic duration, carry/SOFR financing, bid-ask costs, **Deflated Sharpe Ratio (DSR)**, **CSCV Probability of Backtest Overfitting (PBO)**, regime breakdowns, and marginal Sharpe contribution. |
| **Cross-sectional credit alpha & ratings** | Tracks **36 daily bond, HY, Fallen Angel, CLO, CMBS, and Senior Loan ETFs** (SEC Rule 6c-11) using **Yield-to-Worst (YTW)** spreads over the full Treasury curve with automated call-risk flagging (`YTM - YTW > 25 bps`), persistent daily spread history (`bond_spread_hist`), a 2027–2032 HY maturity ladder (`IBHG`–`IBHL`), 0-day-lag **ETF-implied rating tiers & Fallen Angel detection**, SEC Rule 17g-7(b) historical NRSRO ROCR XML parsing with statutory lag, **Merton equity-to-credit lead-lag** across 60 listed parent equities, **cheap/rich curve RV** net of 45 bp cash bid-ask, and strictly point-in-time **SEC EDGAR XBRL fundamentals** (`filed`-date indexed). |
| **Bitemporal knowledge & catalyst layer** | Links issuers, sectors, macro themes, rating migrations, typed credit events, and market series in a bitemporal graph (`valid_time` + immutable `known_time`) queryable `as_of` any historical date. Deterministic 8-K item codes, daily rating transitions, and live news/social feeds (Finnhub, Massive/Polygon, GDELT, Google News, X API v2) power automated **Value-Trap Audits** (LME/uptiering, covenant breach, leverage spikes, 8-K distress) while staying strictly excluded from historical backtests. |
| **Autonomous 5-agent hedge-fund pod** | Runs **Data & Market-Anomaly**, **Catalyst & Knowledge**, **Quant Alpha Researcher** (in-sample only), **Independent Model-Risk Evaluator** (holdout-only, two-pass leakage isolation), and **Trade Structuring & PM Brief** agents. Emits structured **Trade Memos** with Walk-Forward Proof Cards and stop/kill criteria queued for RBAC-authenticated, revocable human PM approval. |

### How One Research Cycle Runs (`--pod`)

1. **Data & Market-Anomaly Agent** audits live market plumbing: SOFR repo dispersion, SOFR OIS swap spreads, Primary Dealer HY inventory, daily rating migrations / Fallen Angels, 30-day 144A primary supply, and cross-sectional Merton/curve-RV dislocations.
2. **Catalyst & Knowledge Agent** converts live Finnhub, Massive/Polygon, GDELT, X, and RSS headlines into typed credit events in the bitemporal knowledge graph and audits candidate issuers for fundamental value traps (LME/uptiering, leverage spikes, weak interest coverage, 8-K distress).
3. **Quant Alpha Researcher Agent** reviews trial memory, queries the Thompson-sampling family allocator, inspects cross-sectional alpha radar, and runs in-sample walk-forward tests. Every specification tested anywhere in the registry raises the Bonferroni significance hurdle.
4. **Independent Model-Risk Evaluator Agent** runs each submission **once** on the held-out test set and applies **7 binding gates**: Bonferroni-deflated in-sample significance, anchored in-sample walk-forward stability, holdout sample size, holdout sign match, holdout `t >= 1.5`, **positive holdout net-of-cost Sharpe**, and non-redundancy (`|corr| < 0.7`). Computes DSR, CSCV PBO, max drawdown, regime stress splits, and marginal Sharpe contribution. A second evaluator pass—blind to holdout results—writes the only text feedback the researcher ever sees.
5. **Trade Structuring & PM Brief Agent** writes the daily IG/HY credit brief and emits structured **Trade Memos** (leg structure, DV01 hedge ratio, Walk-Forward Proof Card, live value-trap audit, kill criteria) queued for human PM sign-off.
6. **Human PM / Model-Risk Reviewer** approves, rejects (note required), or revokes signals and Trade Memos via the RBAC-protected Web UI and API.

## Institutional Controls (SR 11-7 Aligned)

- **Zero LLM-generated execution code.** Hypotheses are declarative JSON checked against strict whitelists at both the tool schema and trust boundary (`research.validate()`). Agents have no shell, filesystem, or trading tools.
- **Structural holdout & overfitting discipline.** Only the evaluator sees holdout data, once per specification; re-spelled or `|corr| >= 0.95` near-copy specs are refused. Every test raises the Bonferroni hurdle, and CSCV PBO + Deflated Sharpe Ratio quantify overfitting risk alongside realistic bid-ask transaction costs and carry/SOFR financing.
- **Strict point-in-time (PIT) hygiene.** FRED and market series lag 1 business day; SEC EDGAR XBRL fundamentals filter strictly on `filed <= as_of` (never fiscal `period_end`); SEC Rule 17g-7 NRSRO historical ratings enforce statutory 365-day / 730-day `known_date` lags; live news/social/X items carry immutable `known_time` and never enter historical backtests.
- **Cryptographic hash-chained WORM audit log.** Every model turn, exact tool input/output, and human decision is stored in an append-only audit table with database mutation triggers **and** a SHA-256 hash chain (`audit_chain` + `GET /api/audit/verify` / `python3 -m agentos verify-audit`).
- **RBAC, revocable approvals & CSRF/DNS-rebinding defenses.** Optional Bearer-token RBAC (`viewer` / `reviewer` / `admin` via `AGENTOS_API_TOKENS`), compare-and-set approvals, revocable approvals (`POST /api/trials/{id}/revoke`), strict host allow-listing, and same-site `application/json` write enforcement.
- **Model-agnostic & enterprise-storage ready.** Native support for **Google Gemini** (`gemini-3.1-pro-preview`), **Claude API**, **Amazon Bedrock**, **Google Vertex AI**, **Microsoft Foundry**, any **OpenAI-compatible** on-prem endpoint (vLLM), and offline **replay cassettes**. Ships with zero-config SQLite locally and a SQLAlchemy **Postgres + TimescaleDB + pgvector** backend (`AGENTOS_DB_URL`) with one-command migration (`migrate-pg`).

## Quick Start

Requires Python 3.11 or later.

```bash
git clone <repo-url> && cd fi-agentos
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Ingest data (all sources, or target a single subsystem with --only)
python3 -m agentos ingest
python3 -m agentos ingest --only rates   # fred | rates | etf | finra | dtcc | nport | refdata | ratings | fundamentals | social | equity

# 2. Run the full offline test suite (44 tests, zero LLM API calls)
python3 -m pytest -q

# 3. Launch the Web UI & REST API at http://127.0.0.1:8765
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

# Verify the SHA-256 audit hash chain or migrate SQLite -> Postgres/TimescaleDB
python3 -m agentos verify-audit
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
- **36 Daily Bond, HY, CLO, CMBS & Loan ETFs + Long History:** SEC Rule 6c-11 daily holdings from **BlackRock iShares** (19 bond/HY/Fallen Angel/iBonds 2027–2032 ladder + `CLOA` AAA CLO, `BCLO` BBB–B CLO, `CMBS`, `EMHY`, `EMB` — capturing YTW, YTC, mod/real duration, effective date, and 144A flags), **SPDR** (`SPBO`/`SPSB`/`SPIB`/`SPLB`/`JNK`/`SJNK`/`SRLN` Senior Loans + full inception-to-date NAV/flow history), **VanEck** (`ANGL` Fallen Angels daily holdings + NAV/premium-discount back to 2012), and **Vanguard** month-end; plus **18–24 year dividend-reinvested ETF total-return panels** (`HYG`, `JNK`, `LQD`, `TLT`, `IEF`, `SHY`, `ANGL`, `HYGH`, `BKLN`) and **60 parent equity histories** for Merton divergence.
- **Ratings, Filings, Fundamentals & Live Catalysts:** Daily 0-day-lag **ETF-implied rating tiers & Fallen Angel transitions**; **SEC Rule 17g-7(b) NRSRO ROCR XML** historical parser (statutory 12m/24m lag); **SEC N-PORT** quarterly fund cash, redemptions, and active weights vs USIG/USHY; **OpenFIGI + SEC** free issuer reference linking 3,500+ issuers to CIK/SIC/equity tickers; **SEC EDGAR `companyfacts` XBRL** PIT quarterly credit ratios (`filed`-date indexed); and live PIT news/social catalysts (**Finnhub**, **Massive/Polygon**, **GDELT 2.0**, **Google News RSS**, **X API v2**).

## Honest Limitations

- Cash HY/IG index OAS backtests use realistic duration/carry/cost approximations (`TARGET_META`), while `ETF_HY_XS_UST` and `ETF_IG_XS_UST` use real 18–24 year dividend-reinvested ETF excess returns; CUSIP-level real-time TRACE prints require a licensed BTDS/144A-BTDS feed.
- Pretrained LLMs have seen public market history prior to their knowledge cutoff; the holdout guards against search overfitting, whereas live forward accumulation is the ultimate check on novel alpha.
- The fixed 8-K event panel is constructed from surviving large issuers (survivorship bias); cross-sectional ETF/XBRL coverage grows daily via scheduled snapshots.
- DWS (`HYLB`), Invesco (`BKLN`/`PHB`), and Schwab (`SCYB`) block unauthenticated direct CSV downloads via WAF (kept un-scraped; covered via SEC N-PORT and total-return history).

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
  research.py        Declarative DSL, net-of-cost P&L, walk-forward, Bonferroni, DSR, CSCV PBO, regime splits
  cross_sectional.py Merton equity-to-credit lead-lag, cheap/rich curve RV, forced-flow & alpha radar
  llm.py             Model-agnostic adapter (Gemini, Claude, Bedrock, Vertex, Foundry, OpenAI-compat, replay)
  kernel.py          Per-agent tool grants, turn/token caps, error recovery, audit logging
  agents.py          5-agent pod (Anomaly, Knowledge/Catalyst, Researcher, 2-pass Evaluator, Trade Structuring/Brief)
  store.py           SQLite store with SHA-256 hash-chained append-only audit & Trade Memos
  storage_pg.py      Postgres + TimescaleDB + pgvector + WORM audit backend & SQLite migrator
  schedule.py        macOS launchd / cron scheduler (weekly Sunday pod or weekday ingest)
  api.py             FastAPI service, RBAC auth, revocable human gate, Trade Memos, audit verification
  static/            Zero-build single-page web UI (Overview, Hypotheses, Signals, Alpha/RV, Credit, Runs, KG)
tests/               44 offline unit & integration tests (zero API cost)
cassettes/           Recorded live model turns for deterministic replay
docs/                Design write-up, interactive architecture diagram, and UI screenshots
```

## License

Copyright (c) 2026 xyzQ2. All rights reserved. Proprietary software published for review only. Bundled third-party components keep their own licences, listed in [LICENSE](LICENSE).
