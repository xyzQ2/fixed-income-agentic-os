# Fixed-Income Agentic OS: Architecture, Controls, and Institutional Design

## 1. Purpose

A fixed-income and credit research desk at an asset manager, hedge fund, or regulated bank answers four operational questions daily:

| Capability | Question It Answers | What the System Does |
|---|---|---|
| **Net-of-cost macro & RV signals** | Which observable rate, funding, curve, flow, or credit conditions predict excess returns net of carry and bid-ask costs? | **300 point-in-time daily/weekly features** (`621,768` observations, `1954–2026`) from FRED (43 series), Treasury.gov, NY Fed (SOFR/repo dispersion & Primary Dealer inventory with 1W/1M deltas), OFR Financial Stress Index (official 2-business-day lag), DTCC credits & SOFR OIS swaps, FINRA TRACE (7 aggregate datasets + `91,028` end-of-day corporate CUSIP closes), 18–24y ETF total returns, and fixed-panel 8-Ks. Evaluated with dynamic par-bond duration/convexity, DV01-neutral curve/box carry+roll, VIX-scaled costs, daily tranching, Newey-West HAC `t`-stats, Final-`N` Bonferroni, online alpha-spending FWER, DSR, and CSCV PBO. |
| **Cross-sectional credit alpha & ratings** | Which issuers and bonds are mispriced relative to equity stress, curve peers, forced flows, or deteriorating fundamentals? | **36 daily bond/HY/CLO/CMBS/Loan ETFs** parsed on **Yield-to-Worst (YTW)** with call-risk flags (`YTM - YTW > 25 bps`), persistent daily `bond_spread_hist`, 2027–2032 iBonds HY term ladder, daily ETF-implied rating tiers & Fallen Angel detection (reflecting month-end index rebalances), SEC Rule 17g-7 NRSRO historical parser, exact **BSM-Merton (1974) structural credit**, **HYG curve RV** net of 45 bp spread bid-ask, **1,284 performing pari-passu corporate curves** (front-leg roll cancellation), **546,722 SEC N-PORT cash-bond rows**, and strictly PIT **SEC EDGAR XBRL fundamentals**. |
| **Bitemporal knowledge & catalyst audit** | How do issuers, sectors, themes, ratings, filings, and live catalysts interact—and is a cheap bond a value trap? | Bitemporal graph (`valid_time` + immutable `known_time`) queryable `as_of` any past date. Material credit-distress 8-K items (Items `1.03/2.04/2.06/3.01/4.02` separated from routine Item `5.02`), daily rating migrations, and live Finnhub/Massive/GDELT/X/RSS headlines power an experimental deterministic **Value-Trap Audit** (failing closed to `UNKNOWN` for foreign IFRS issuers) while staying strictly excluded from historical backtests. |
| **Autonomous 5-agent pod, ERC portfolio & governance** | What should we test next, does it survive holdout & costs, and how is it structured for a PM? | Five specialized agents on one audited kernel (`Anomaly`, `Catalyst/KG`, `Quant Researcher` [IS only], `Two-Pass Model-Risk Evaluator` [OOS isolated in Pass 1; Pass 2 blind to OOS], `Trade Structuring & PM Brief`), paired with an exploratory expanding-window **7-sleeve ERC portfolio** (`+0.53` OOS SR net of 50 bp/yr short-ETF borrow; `DSR_139 0.099`; frozen `2026-12-31` below deployable bar) and 9 deduplicated **PM Trade Memos** surfaced on the interactive Web UI for named RBAC sign-off. |

**No agent has a trading, order-routing, or external-write tool.**

## 2. Build Sequence & Status

Building the agent loop before statistical and point-in-time controls merely automates overfitting. The platform was built in four institutional layers:

1. **Phase 1 — Point-in-Time Data Layer Expansion.** Disk-snapshotted ingestion across 43 FRED series (official JSON API + CSV), same-day Treasury.gov par curves, NY Fed SOFR/repo dispersion & Primary Dealer inventory, US Treasury OFR Financial Stress Index (2000–present), DTCC `CFTC_CUMULATIVE_RATES` spot USD SOFR OIS swaps & swap spreads, 7 FINRA TRACE datasets (195 series), 36 daily ETFs with YTW/ModDur/Effective Date/144A capture (including CLO, CMBS, Senior Loans, Fallen Angels, and iBonds HY ladder), 18–24y ETF total-return panels, and macOS `launchd` scheduling. *Done.*
2. **Phase 2 — Ratings, PIT Fundamentals & Catalyst Feeds.** Daily ETF-implied rating buckets with coverage-guarded Fallen Angel / Rising Star transition detection, SEC Rule 17g-7(b) NRSRO ROCR XML parser with statutory 365d/730d lag, strictly PIT SEC EDGAR `companyfacts` XBRL credit ratios (`filed <= as_of`), and live PIT Finnhub, Massive/Polygon, GDELT 2.0, and X API v2 ingestion. *Done.*
3. **Phase 3 — Net-of-Cost RV & Cross-Sectional Alpha Engine.** Upgraded `research.py` to tradable duration/carry/financing/bid-ask P&L, Deflated Sharpe Ratio (DSR), CSCV Probability of Backtest Overfitting (PBO), regime stress breakdowns, marginal Sharpe contribution, and binding `oos_net_sharpe_positive` holdout gating; added `cross_sectional.py` for Merton equity-to-credit lead-lag, cheap/rich curve RV net of cash bid-ask, and unified alpha radar. *Done.*
4. **Phase 4 — 5-Agent Hedge-Fund Pod, Trade Memos & Enterprise Storage.** Added Data & Market-Anomaly Agent, deterministic Value-Trap Audit, structured Trade Memos with Walk-Forward Proof Cards, native Google Gemini provider support, SHA-256 cryptographic hash-chained audit verification, optional RBAC Bearer auth & revocable approvals, and SQLAlchemy Postgres + TimescaleDB + pgvector + WORM storage adapter. *Done.*

## 3. System Architecture

Open the interactive diagram in [`docs/architecture.html`](docs/architecture.html) (source spec: [`docs/architecture.archify.json`](docs/architecture.archify.json)).

```mermaid
flowchart LR
  subgraph Sources[Public & Desk Data Sources]
    MKT[FRED 43 · Treasury.gov<br/>NY Fed SOFR & Dealers · OFR FSI]
    CRD[DTCC Credits & SOFR Swaps<br/>FINRA TRACE 7 Datasets · 36 ETFs]
    FIL[SEC EDGAR 8-K · N-PORT · XBRL<br/>17g-7 NRSRO · Finnhub · Massive · X]
  end
  MKT & CRD & FIL --> ING[Ingestion & Ratings<br/>Disk Snapshots · PIT Lag · YTW · 144A]
  ING --> DB[(SQLite / Postgres + TimescaleDB<br/>Series · Spreads · XBRL · Bitemporal KG<br/>Trials · Trade Memos · Hash-Chained Audit)]
  subgraph Kernel[5-Agent Pod Kernel: Tool Grants · Caps · Hash-Chained Audit · No Trading Tools]
    AN[Anomaly Agent]
    K[Catalyst & KG Agent]
    R[Quant Alpha Researcher<br/>IS Only]
    E[Model-Risk Evaluator<br/>OOS Once + 2nd Pass]
    B[Trade Structuring & PM Brief<br/>Trade Memos + Proof Cards]
  end
  DB <--> AN & K & R & B
  R -- submit JSON spec --> E
  E -- OOS once, 7 gates --> ENG[Quant & Cross-Sectional Engine<br/>Net-of-Cost P&L · DSR · CSCV PBO<br/>Merton Lead-Lag · Curve RV · Trap Audit]
  R -- IS backtest + alpha radar --> ENG
  AN & K & R & E & B -.-> LLM[Model-Agnostic LLM Adapter<br/>Gemini · Claude · Bedrock · Vertex · Foundry · vLLM]
  B --> API[FastAPI + RBAC Web UI<br/>Memos · Alpha Radar · KG · Audit Verify]
  HUM[PM / Model Risk] -- RBAC approve / revoke --> API
  API --> DB
```

### Module Map

| Module | Role |
|---|---|
| `agentos/data.py` | FRED (43 series via API/CSV), SEC EDGAR 8-K fixed-panel event series, Google News RSS, theme seeds, snapshot fallback tracking. |
| `agentos/rates.py` | Same-day Treasury.gov par curve, NY Fed SOFR/repo dispersion/averages & Primary Dealer positions, OFR Financial Stress Index, DTCC `CFTC_CUMULATIVE_RATES` spot USD SOFR OIS swaps & swap spreads. |
| `agentos/etf.py` | 36 daily/monthly ETFs (iShares YTW/YTC/ModDur/Effective Date/144A + CLO/CMBS/iBonds ladder, SPDR + SRLN flows, VanEck ANGL + prem/disc, Vanguard), daily `bond_spread_hist`, 30d new-issue tracker, 18–24y ETF total returns. |
| `agentos/credit.py` | DTCC CFTC/SEC CDS, SEC N-PORT fund holdings/cash/positioning, 7 FINRA TRACE datasets (195 series), Federal Register counts, derived credit spreads, unified `credit_intel()`. |
| `agentos/refdata.py` | Free CUSIP6 → OpenFIGI → SEC CIK/SIC/8-K/news issuer master (3,500+ issuers). |
| `agentos/ratings.py` | Coverage-guarded daily ETF-implied rating tiers & Fallen Angel / Rising Star detector + SEC Rule 17g-7(b) NRSRO ROCR XML parser with statutory lag. |
| `agentos/fundamentals.py` | Strictly point-in-time (`filed <= as_of`) SEC EDGAR `companyfacts` XBRL parser & credit leverage/coverage screen. |
| `agentos/social.py` | Live PIT catalyst ingestion (Finnhub, Massive/Polygon, GDELT 2.0, X API v2) with immutable `known_time`. |
| `agentos/research.py` | Declarative hypothesis DSL & validator, net-of-cost P&L engine (`TARGET_META`), anchored walk-forward, Bonferroni hurdle, Deflated Sharpe Ratio (DSR), CSCV PBO, regime splits, marginal Sharpe, Thompson allocator. |
| `agentos/cross_sectional.py` | Real parent equity histories (60 issuers), Merton equity-to-credit lead-lag, cheap/rich HYG curve RV net of 45 bp bid-ask, forced-flow & alpha radar. |
| `agentos/llm.py` | Provider-neutral adapter (Google Gemini, Claude API, Bedrock, Vertex, Foundry, OpenAI-compat, record/replay cassettes). |
| `agentos/kernel.py` | Minimal audited tool loop enforcing per-agent tool grants, turn/token caps, and refusal handling. |
| `agentos/agents.py` | 5-agent Hedge-Fund Pod (`anomaly_agent`, `knowledge_agent`, `researcher_agent`, 2-pass `evaluator_verdict`, `briefing_agent`), `value_trap_audit`, `build_trade_memo`, `run_cycle`, `reevaluate`, `agency_report`. |
| `agentos/portfolio.py` | Expanding-window multi-desk ERC portfolio over 21 liquid tradable instruments, 50 bp/yr short-ETF borrow base case, contemporaneous daily & weekly HY beta, deduplicated-universe `DSR_139`, PIT macro regime attribution, and live net key-rate DV01 + CS01 blotter. |
| `agentos/credit_desk.py` & `trace_pricing.py` | 1,284 performing pari-passu single-name credit curves (front-leg roll cancellation normalized per $1 gross notional), TMT refinancing RV & 546,722-row N-PORT cash-bond studies, disk-cached SandBase daily FINRA TRACE ingestion (`91,028` closes, `89,255` daily G-spreads), and preliminary dynamic tenor-rolled TRACE TC/borrow stress diagnostics (contractual coupon carry minus lagged SOFR funding). |
| `agentos/recommendations.py` | Deduplicated 4-archetype PM Trade Memo engine (`MACRO_RATES_BOX_ERC`, `CREDIT_ETF_CURVE`, `SINGLE_NAME_CURVE`, `TMT_REFI_RV_PAIR`) with provisional TRACE backtest filtering (`POST` & `HPP` blocked) and DB sync. |
| `agentos/store.py` & `storage_pg.py` | Local SQLite store with SHA-256 hash-chained append-only audit + enterprise Postgres/TimescaleDB/pgvector adapter & migrator. |
| `agentos/schedule.py` & `api.py` | Weekly Sunday / weekday `launchd` scheduler, FastAPI REST API (`/api/portfolio`, `/api/credit-desk`, `/api/trace-studies`, `/api/spreads-analytics`, `/api/memos`), optional Bearer RBAC, revocable approvals, and zero-build interactive D3 Web UI (`static/index.html`). |

### Agents & Tool Grants

| Agent | Tools | Key Constraint |
|---|---|---|
| **Data & Anomaly** (`--pod`) | `market_snapshot`, `credit_intel` | Read-only live scan of SOFR dispersion, swap spreads, Primary Dealer inventory, Fallen Angels, 144A supply, and Merton/curve RV dislocations. |
| **Catalyst & Knowledge** | `list_entities`, `next_documents`, `add_events` | Extracts typed credit events across Finnhub/Massive/GDELT/X/RSS into known issuers & themes only; live-only, never backtested. |
| **Quant Alpha Researcher** | `list_universe`, `kg_context`, `trial_history`, `suggest_families`, `credit_intel`, `backtest_in_sample`, `submit_hypothesis` | Sees in-sample results and live context only. Every IS test increments trial count `N` and raises the Bonferroni hurdle. |
| **Model-Risk Evaluator (Pass 1)** | `record_verdict` | Sole agent with holdout access. Evaluates net-of-cost OOS Sharpe, DSR, CSCV PBO, drawdown, and regimes. Can veto a pass; cannot promote a gate failure. |
| **Model-Risk Evaluator (Pass 2)** | `record_feedback` | Blind to holdout statistics and holdout gate details. Writes the only feedback returned to the researcher (structural leakage prevention). |
| **Trade Structuring & PM Brief** | `credit_intel`, `live_signals`, `market_snapshot`, `theme_pressure`, `recent_research`, `value_trap_audit`, `emit_trade_memo`, `write_brief` | Audits single-name ideas for value traps, emits structured Trade Memos with Walk-Forward Proof Cards, labels unapproved signals clearly, and makes no automated orders. |

### Binding Evaluation Gates (`research.evaluate`)

Every hypothesis sent to holdout must clear **all 7 binding statistical & economic gates**:

1. **Trial-adjusted IS significance:** IS `t >= z(1 - 0.05 / 2N)` across all `N` distinct specifications ever tested.
2. **Anchored walk-forward stability:** Re-optimised out-of-fold IS walk-forward has positive pooled `t` and `>= 60%` positive folds (fails closed when history is too short).
3. **Holdout sample size:** At least 20 non-overlapping OOS observations.
4. **Holdout sign consistency:** OOS rank IC matches the hypothesised direction (`> 0`).
5. **Holdout net-return significance (`oos_hac_t_above_1.5`):** Non-overlapping daily MTM Newey-West HAC `t >= 1.50` (`L=5`; daily-tranched HAC with `L=2h` also reported).
6. **Net-of-cost profitability:** Positive holdout annualized net Sharpe across both daily-tranched and exact daily MTM portfolios after duration mapping, carry/SOFR financing, turnover, and VIX-scaled transaction costs (`oos_net_sharpe_positive`, failing closed if MTM Sharpe is `None`).
7. **Non-redundancy:** `|corr| < 0.7` with every approved or pending signal (computed strictly in-sample).

Additionally, `evaluate()` computes and attaches **Deflated Sharpe Ratio (DSR)**, **CSCV Probability of Backtest Overfitting (PBO)**, **online alpha-spending FWER hurdles**, **max drawdown (bp)**, **regime stress splits**, and **marginal Sharpe delta** onto Proof Cards for human PM review.

## 4. Controls for a Regulated Firm

| Risk | Implemented Control |
|---|---|
| Code injection / unsafe execution | Declarative JSON DSL validated against whitelists; zero shell, code-exec, or trading tools; ungranted calls return `PermissionError`. |
| Overfitting, phase luck & p-hacking | Every IS test registered; Bonferroni hurdle rises with `N`; fixed calendar OOS split (`2021-01-01`) for long-history series; holdout used once per spec; `|corr| >= 0.95` near-copies refused; two-pass evaluator structurally blocks direct OOS metric disclosure (bounding feedback leakage to `<= 1` bit per submission); CSCV PBO, DSR, Newey-West HAC t-stats, and daily-tranched net Sharpe (with dynamic duration/convexity, default-adjusted carry & VIX-scaled TC) enforced. |
| Look-ahead & revision bias | Per-series PIT publication lags (`PUB_LAG_BDAYS`: 1d market, 2d OFR FSI & daily TRACE, 5d weekly macro, 7d Primary Dealers, 22d monthly securitized TRACE, 30d quarterly SLOOS) + ALFRED initial-release-only vintages (`output_type=4`) for revised macro series; SEC XBRL fundamentals (exact `FY_prior + YTD_cur - YTD_prior` LTM) & share counts strictly filtered on `filed <= as_of`; SEC 17g-7 NRSRO ratings enforce 365d/730d statutory lags; live news/X carry immutable `known_time` and never enter backtests; `signal_ledger` tracks out-of-time forward calls. |
| Unauthorized / spoofed / irreversible actions | Constant-time Bearer RBAC (`viewer`/`reviewer`/`admin`) with server-side actor identity binding when RBAC is enabled (blocks reviewer mismatch with `403`); compare-and-set approvals; **revocable approvals** (`POST /api/trials/{id}/revoke`); startup orphan-run crash recovery (`aborted_on_restart`); TrustedHost middleware + security headers (`nosniff`, `DENY`, `no-store`) + same-site `application/json` write guard. |
| Explainability & MRM audit (SR 11-7 / SR 26-2 principles) | Append-only database triggers + **tamper-evident SHA-256 cryptographic hash chain** (`verify_audit_chain()` / `/api/audit/verify`) checking both hash continuity and 100% row coverage; Postgres `pg_advisory_xact_lock` / `nextval()` serialized audit writes; record/replay cassettes reproduce model decisions deterministically. Informed by SR 11-7 / SR 26-2 (April 17, 2026) principles (noting SR 26-2 places GenAI/agentic AI outside formal MRM scope while expecting enterprise internal controls). |
| Vendor lock-in & storage portability | Single adapter serves Google Gemini, Claude API, Bedrock, Vertex, Foundry, and on-prem vLLM; portable `Store` / `PostgresStore` abstraction (`executescript`, `has_table`, `table_columns`, SQL upsert translation, full-schema migrator); weekly Sunday `launchd` scheduling isolates research quota from weekday production workloads. |

## 5. Verification & Institutional Feed Upgrade Path

- **Offline test suite (`tests/test_agentos.py`):** **72 tests passing** (distinct from independent institutional model validation) covering DSL injection resistance, per-series PIT publication lags (incl. 2d OFR FSI and weekend/holiday-dated series alignment), fixed calendar OOS split (`2021-01-01`), `h+1` embargo & strictly in-sample redundancy isolation, two-pass evaluator direct-disclosure blocking, YTW/call-risk/144A parsing, NY Fed/Treasury/DTCC SOFR swap & FINRA parsers, coverage-guarded rating transitions, SEC 17g-7 statutory lags, exact SEC XBRL interim LTM (`FY + YTD_cur - YTD_prior`), non-double-counted debt/cash & LTM FCF (`6,771` PIT snapshots), exact closed-form par-bond duration/convexity (DV01-neutral 2s10s & curve boxes), linear-curve front-leg roll-down cancellation, short-ETF borrow-fee stress monotonicity, contemporaneous HY beta alignment, funded daily FINRA TRACE G-spread event (`[-10,0]` anchors) & dynamic tenor-rolled curve backtests, verified BSM-Merton equation residuals, rolling-cutoff code perturbation leakage checks across multiple historical dates, fail-closed `UNKNOWN` foreign-IFRS Value-Trap audits & Item 5.02 separation, deduplicated Trade Memos, forward live signal ledger, WAL concurrent `BEGIN IMMEDIATE` SHA-256 audit chain continuity + coverage checks, orphan-run crash recovery, portable `PostgresStore`, server-bound RBAC + revocable approvals, and Gemini / OpenAI-compat roundtrips.
- **Public-data boundary & firm-VPC upgrade path:** Replacing free/public adapters with licensed institutional feeds—FINRA TRACE BTDS/144A-BTDS, ICE/BVAL pricing, live dealer axes, Street Adjusted EBITDA & covenant databases, ultimate-parent LEI/guarantor legal-entity hierarchy, corporate SSO/OIDC, external AWS S3 Object Lock WORM archive, and OpenTelemetry tracing—requires zero changes to the statistical gates or governance kernel.
