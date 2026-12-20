# Fixed-Income Agentic OS: Architecture, Controls, and Institutional Design

## 1. Purpose

A fixed-income and credit research desk at an asset manager, hedge fund, or regulated bank answers four operational questions daily:

| Capability | Question It Answers | What the System Does |
|---|---|---|
| **Net-of-cost macro & RV signals** | Which observable rate, funding, curve, flow, or credit conditions predict excess returns net of carry and bid-ask costs? | **295+ point-in-time daily/weekly features** from FRED (43 series), Treasury.gov, NY Fed (SOFR/repo dispersion & Primary Dealer inventory), OFR Financial Stress Index, DTCC credits & SOFR OIS swaps, FINRA TRACE (7 datasets, 195 series), 18–24y ETF total returns, and fixed-panel 8-Ks. Evaluated with duration/carry/financing/bid-ask P&L, Deflated Sharpe Ratio (DSR), CSCV PBO, regime breakdowns, and marginal Sharpe contribution. |
| **Cross-sectional credit alpha & ratings** | Which issuers and bonds are mispriced relative to equity stress, curve peers, forced flows, or deteriorating fundamentals? | **36 daily bond/HY/CLO/CMBS/Loan ETFs** parsed on **Yield-to-Worst (YTW)** with call-risk flags (`YTM - YTW > 25 bps`), persistent daily `bond_spread_hist`, 2027–2032 iBonds HY term ladder, 0-day-lag ETF-implied rating tiers & Fallen Angel detection, SEC Rule 17g-7 NRSRO historical parser, **Merton equity-to-credit divergence** (60 listed parents), **cheap/rich curve RV** net of 45 bp cash bid-ask, and strictly PIT **SEC EDGAR XBRL fundamentals**. |
| **Bitemporal knowledge & catalyst audit** | How do issuers, sectors, themes, ratings, filings, and live catalysts interact—and is a cheap bond a value trap? | Bitemporal graph (`valid_time` + immutable `known_time`) queryable `as_of` any past date. Deterministic 8-K items, daily rating migrations, and live Finnhub/Massive/GDELT/X/RSS headlines power an automated **Value-Trap Audit** (LME/uptiering, covenant breach, leverage spikes, 8-K distress) while staying strictly excluded from historical backtests. |
| **Autonomous 5-agent pod & governance** | What should we test next, does it survive holdout & costs, and how is it structured for a PM? | Five specialized agents on one audited kernel: Anomaly, Catalyst/Knowledge, Quant Researcher (IS only), Two-Pass Model-Risk Evaluator (OOS only), and Trade Structuring & PM Brief. Emits structured **Trade Memos** with Walk-Forward Proof Cards queued for RBAC-authenticated, revocable human PM sign-off. |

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
| `agentos/store.py` & `storage_pg.py` | Local SQLite store with SHA-256 hash-chained append-only audit + enterprise Postgres/TimescaleDB/pgvector WORM adapter & migrator. |
| `agentos/schedule.py` & `api.py` | Weekly Sunday / weekday `launchd` scheduler, FastAPI REST API, optional Bearer RBAC, revocable approvals, Trade Memo queue, zero-build Web UI (`static/index.html`). |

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
5. **Holdout significance:** OOS `t >= 1.5`.
6. **Net-of-cost profitability:** Positive holdout annualized net Sharpe after duration mapping, carry/SOFR financing, turnover, and realistic bid-ask transaction costs (`oos_net_sharpe_positive`).
7. **Non-redundancy:** `|corr| < 0.7` with every approved or pending signal.

Additionally, `evaluate()` computes and attaches **Deflated Sharpe Ratio (DSR)**, **CSCV Probability of Backtest Overfitting (PBO)**, **max drawdown (bp)**, **regime stress splits** (VIX > 25 vs calm; rising vs falling 10Y yields), and **marginal Sharpe delta** against the existing book.

## 4. Controls for a Regulated Firm

| Risk | Implemented Control |
|---|---|
| Code injection / unsafe execution | Declarative JSON DSL validated against whitelists; zero shell, code-exec, or trading tools; ungranted calls return `PermissionError`. |
| Overfitting, phase luck & p-hacking | Every IS test registered; Bonferroni hurdle rises with `N`; fixed calendar OOS split (`2021-01-01`) for long-history series; holdout used once per spec; `|corr| >= 0.95` near-copies refused; two-pass evaluator prevents free-text holdout leakage; CSCV PBO, DSR, Newey-West HAC t-stats, and phase-invariant daily-tranched net Sharpe (with dynamic duration/convexity, default-adjusted carry & VIX-scaled TC) enforced. |
| Look-ahead & revision bias | Per-series PIT publication lags (`PUB_LAG_BDAYS`: 1d market, 5d weekly macro, 7d Primary Dealers, 30d quarterly SLOOS) + ALFRED initial-release-only vintages (`output_type=4`) for revised macro series; SEC XBRL fundamentals & share counts strictly filtered on `filed <= as_of`; SEC 17g-7 NRSRO ratings enforce 365d/730d statutory lags; live news/X carry immutable `known_time` and never enter backtests; `signal_ledger` tracks out-of-time forward calls. |
| Unauthorized / spoofed / irreversible actions | Constant-time Bearer RBAC (`viewer`/`reviewer`/`admin`) with server-side actor identity binding (blocks reviewer spoofing with `403`); compare-and-set approvals; **revocable approvals** (`POST /api/trials/{id}/revoke`); startup orphan-run crash recovery (`aborted_on_restart`); TrustedHost middleware + security headers (`nosniff`, `DENY`, `no-store`) + same-site `application/json` write guard. |
| Explainability & SR 11-7 audit | Append-only audit triggers + **SHA-256 cryptographic hash chain** (`verify_audit_chain()` / `/api/audit/verify`) checking both hash continuity and 100% row coverage; Postgres WORM trigger + `pg_advisory_xact_lock` / `nextval()` serialized audit writes; record/replay cassettes reproduce model decisions deterministically. |
| Vendor lock-in & storage portability | Single adapter serves Google Gemini, Claude API, Bedrock, Vertex, Foundry, and on-prem vLLM; portable `Store` / `PostgresStore` abstraction (`executescript`, `has_table`, `table_columns`, SQL upsert translation, full-schema migrator); weekly Sunday `launchd` scheduling isolates research quota from weekday production workloads. |

## 5. Verification & Remaining Production Path

- **Offline test suite (`tests/test_agentos.py`):** **50 tests passing** covering DSL injection resistance, per-series PIT publication lags, fixed calendar OOS split (`2021-01-01`), embargo/holdout isolation, two-pass evaluator leakage prevention, re-evaluation, YTW/call-risk/144A parsing, VanEck/SPDR/Treasury/NY Fed/DTCC SOFR swap parsers, 7 FINRA datasets, coverage-guarded rating transitions, SEC 17g-7 statutory lags, PIT XBRL ratios & shares, dynamic duration/convexity/VIX-scaled TC/tranched Sharpe/Newey-West HAC t-stats/DSR/CSCV PBO, exact Black-Scholes-Merton (1974) Distance-to-Default solver & curve RV screens, value-trap audits, Trade Memos, forward live signal ledger, SHA-256 audit chain continuity + coverage checks, orphan-run crash recovery, portable `PostgresStore` + SQL translation + migrator, spoof-proof RBAC + revocable approvals + security headers, and Google Gemini / OpenAI-compat roundtrips.
- **Remaining firm-VPC deployment items:** Licensed CUSIP-level TRACE BTDS / ICE pricing feeds, ultimate-parent LEI/guarantor legal-entity hierarchy, corporate SSO/OIDC identity provider, external S3 Object Lock WORM archive, and OpenTelemetry tracing in firm VPC.
