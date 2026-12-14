# Fixed-Income Agentic Research OS

A working prototype of an agentic research system for the fixed-income desk of an asset manager or regulated bank. Agents watch Treasury, curve and credit-spread data alongside SEC filings and news. They maintain a knowledge graph of issuers, themes and events, and they generate, test and evaluate investment hypotheses on their own. Statistical gates and a held-out test set constrain them, and a named human approves every signal before it counts.

**Read the write-up:** [Design write-up](https://xyzq2.github.io/fixed-income-agentic-os/) ([source](docs/index.html))
**See the architecture:** [Interactive architecture diagram](https://xyzq2.github.io/fixed-income-agentic-os/architecture.html) ([source](docs/architecture.html))
**Full design document:** [ARCHITECTURE.md](ARCHITECTURE.md), covering plan, purpose, structure, controls, evidence of agency and roadmap

> Research prototype built on public data. It is not investment advice. No agent in the system has a trading, order or external-write tool.
>
> Proprietary: all rights reserved. See [LICENSE](LICENSE). The repository is visible for review only; no permission is granted to use, copy, modify or distribute it.

## Screenshots

![Overview: a hypothesis awaiting review, desk figures, the latest brief and agent activity](docs/img/ui-overview.png)
![Hypotheses: t-statistics against the hurdle, gates and status](docs/img/ui-trials.png)
![Signals and markets: today's signal, FRED market snapshot and theme pressure](docs/img/ui-signals.png)
![Research runs: run list and the audited decision trace](docs/img/ui-run.png)
![Knowledge graph of issuers, themes, events and series](docs/img/ui-kg.png)
![Credit: issuer lookup, largest issuers, positioning vs benchmark, fund cash and flows](docs/img/ui-credit.png)

## What the system does

| Capability | What it does |
|---|---|
| **Predictive signals** | Builds point-in-time features from 12 FRED rates, curve and credit-spread series and from four event-count series derived from SEC 8-K filings (debt issuance, distress, management change). Each hypothesis becomes a signed signal with in-sample and holdout evidence and a live reading. |
| **Knowledge layer** | Links issuers, sectors, macro themes, typed credit events and market series in a bitemporal graph. Every link records when it was true and when the system first learned it, and the graph can be queried as of a past date. Backtests use market series only. 8-K item codes produce events deterministically; a model extracts typed events from news headlines. |
| **Autonomous research** | A researcher agent reads past results and the knowledge graph, decides where to search, and tests ideas on in-sample data only. It then submits its best hypotheses. A separate evaluator agent alone sees the held-out data and applies binding gates. A human reviewer approves or rejects in the web UI. |

### How one research cycle runs

1. **Knowledge agent** reads new filings and headlines, classifies them into typed credit events and links them to issuers and themes.
2. **Researcher agent** reviews the trial history and the graph, asks a Thompson-sampling allocator which hypothesis families look promising, and runs in-sample backtests. It submits only hypotheses that clear the significance hurdle. The hurdle rises with every specification tested anywhere in the registry.
3. **Evaluator agent** runs each submission once on the holdout period and applies six gates: trial-adjusted significance, an anchored walk-forward check inside the in-sample period, holdout sample size, same sign, holdout t above 1.5, and no duplication of existing signals. It records a binding verdict and critique. A second pass, which never sees holdout results, writes the only feedback the researcher receives.
4. **Briefing agent** writes a desk brief covering market state, live signals, theme pressure from news and caveats.
5. **Human reviewer** approves or rejects each hypothesis that passed, with their name and a note recorded in the audit trail.

Every model turn, every tool call with the exact output the model saw, and every human decision is written to an audit table that the database refuses to update or delete. The web UI shows this as a live decision trace.

### Why it is agentic, not a pipeline

The agents receive goals, not scripts. With the same tools, they took different paths in different runs: two cycles chose to submit nothing because no idea cleared the bar, and one cycle submitted two. The researcher reads its own history and does not repeat tested specifications. It designed a falsification test on its own initiative. The evaluator flagged two submissions as the same underlying factor. Section 6 of [ARCHITECTURE.md](ARCHITECTURE.md) ties each claim to audit records.

## Controls

- **The model never writes code.** Hypotheses are declarative JSON checked against whitelists of series, transforms, windows and horizons.
- **Holdout discipline is structural.** Only the evaluator sees holdout data, and each specification is tested on it once. Re-spelled or near-copy specifications are refused: an always-true filter, a nudged threshold or a flipped sign. The researcher learns only whether a submission was promoted, never holdout statistics or which holdout gate failed. If the evaluator fails, the hypothesis is not promoted.
- **Point-in-time features.** FRED series and filings are lagged one business day, matching when the data is published.
- **Every test counts against the hurdle.** The Bonferroni hurdle uses the number of distinct specifications ever tested, not only those submitted.
- **Per-agent tool grants, plus turn and token caps.** A call to a tool that was not granted fails.
- **A human approval gate.** No signal reaches approved status without a named reviewer. Reviews are compare-and-set. The server answers only its own host name and accepts writes only as same-site JSON, so another web page cannot approve a signal or start a cycle through the reviewer's browser. The approval page loads no third-party script.
- **Model-agnostic.** The adapter supports the Claude API, Amazon Bedrock, Google Vertex AI, Microsoft Foundry and any OpenAI-compatible on-premises endpoint. Recorded runs can be replayed without a model.

## Quick start

Requires Python 3.11 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 -m agentos ingest            # download public data (FRED, SEC EDGAR, news RSS) into data/
python3 -m pytest -q                 # tests: use the downloaded data and a scripted model, no API calls
python3 -m agentos serve --port 8765 # web UI at http://127.0.0.1:8765
```

To run a live research cycle, set credentials for your model provider, then start a cycle from the UI's **Research runs** page or from the command line:

```bash
export ANTHROPIC_API_KEY=...         # or: ant auth login
python3 -m agentos cycle --submissions 3
python3 -m agentos agency            # agency evidence computed from the audit trail
```

The three recorded cycles cost USD 0.19 to 0.44 each on Claude Opus 5.5, about USD 1 in total. To replay a recorded cycle without a model or API key:

```bash
AGENTOS_PROVIDER=replay AGENTOS_CASSETTE=cassettes/demo_cycle3.jsonl AGENTOS_DB=/tmp/replay.db \
  python3 -m agentos cycle --offline
```

After a fix to the evaluation pipeline, re-score every holdout result no person has decided yet. Each is re-scored once, with its original hurdle, and the earlier results stay in the audit trail:

```bash
python3 -m agentos reevaluate --reason "what changed in the pipeline"
```

A replay re-issues the recorded model decisions, and the tool results come from your local data. `demo.jsonl` and `demo_cycle2.jsonl` predate the two-pass evaluator and some later controls, and are kept as the record of those runs.

## Configuration

All configuration is by environment variable. The repository contains no credentials.

| Variable | Default | Purpose |
|---|---|---|
| `AGENTOS_PROVIDER` | `anthropic` | `anthropic`, `bedrock`, `vertex`, `foundry`, `openai_compat`, or `replay` |
| `AGENTOS_MODEL` | `claude-opus-5-5` | Model id for the chosen provider |
| `ANTHROPIC_API_KEY` | none | Claude API credentials |
| `AWS_REGION`, `VERTEX_PROJECT_ID`, `VERTEX_REGION`, `FOUNDRY_RESOURCE` | none | Settings for cloud-hosted Claude |
| `OPENAI_COMPAT_BASE_URL`, `OPENAI_COMPAT_API_KEY` | none | Any OpenAI-style `/chat/completions` endpoint, such as vLLM on premises |
| `AGENTOS_RECORD` | off | Path of a `.jsonl` cassette that records every model turn |
| `AGENTOS_CASSETTE` | none | Cassette to use with `AGENTOS_PROVIDER=replay` |
| `AGENTOS_SCHEDULE_MIN` | off | Run a cycle every N minutes without a human prompt |
| `AGENTOS_DB` | `data/agentos.db` | SQLite database path |
| `AGENTOS_SNAPSHOTS` | `data/snapshots` | Folder for downloaded data |
| `AGENTOS_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Host names the web server answers to. Add a name only for a trusted network. |
| `SEC_USER_AGENT` | generic | SEC fair-access contact string. Set it to your organisation's contact before ingesting. |
| `OPENFIGI_API_KEY` | none | Optional free OpenFIGI key: maps issuers 10 times faster. Without it, the first issuer mapping takes about 15 minutes; later runs map only new issuers. |
| `FINRA_CLIENT_ID`, `FINRA_CLIENT_SECRET` | none | FINRA API credentials for TRACE market aggregates. Put them in a local `.env` (git-ignored); without them FINRA is skipped. |

On the first-party Claude API, the adapter enables server-side refusal fallback. The audit trail records which model served each turn.

## Data

The repository does not include market data. `ingest` downloads it from public sources at run time:

- **FRED.** US Treasury yields, curve spreads, the fed funds rate and breakevens. Some series are third-party data republished by FRED under their owners' terms: ICE BofA option-adjusted spreads, Moody's corporate yields and Cboe VIX. Check those terms before you redistribute any of them.
- **SEC EDGAR.** 8-K filing histories for a fixed panel of large issuers. Requests follow the SEC fair-access policy.
- **News RSS.** Recent headlines, used for live event typing only and never for backtests.
- **DTCC public swap data.** Daily CFTC and SEC credit files from mid-2024 (DTCC keeps about 2.5 years). They give the CDX IG 5Y spread, the CDX HY price, index and single-name CDS volume, and new trading by reference entity. Large notionals are capped, trade direction is not public and terminations are mostly missing, so the change in CDS outstanding per issuer is not available from free data.
- **SEC N-PORT.** Quarterly bond-level holdings, cash and monthly creations and redemptions. IG: USIG (benchmark proxy for the ICE BofA US Corporate index), LQD, IGIB, VCIT and the active funds PIGIX and VFIDX. HY: USHY (benchmark proxy for the ICE BofA US High Yield index), the ETFs HYG, JNK, SJNK, SHYG, HYLB, ANGL and FALN, and the active funds VWEHX (Vanguard), PHIYX (PIMCO), PRHYX (T. Rowe Price), AHITX (American Funds), OHYFX (JPMorgan), FAGIX and SPHIX (Fidelity), LHYAX (Lord Abbett) and MWHYX (MetWest). Fund series ids come from the SEC's `company_tickers_mf.json`. Used for fund flows, cash cover of redemptions, active weights against each fund's benchmark (USIG or USHY) and evaluated bond-price changes. Filed about 60 days after quarter end and dated by filing date.
- **ETF issuer websites.** Full holdings as each issuer publishes them (SEC Rule 6c-11): iShares daily (LQD, USIG, IGSB, IGIB, QLTA, LQDB, HYG, USHY, SHYG, FALN) with par, price, yield, duration, sector and shares outstanding; SPDR daily (SPBO, SPSB, SPIB, SPLB, JNK, SJNK) plus NAV and shares-outstanding history back to inception; Vanguard month-end (VCIT, VCSH, VCLT, VTC). Gives daily ETF flows, issuer-level ETF buying and selling, and per-bond spread over the Treasury curve. iShares serves only the latest day, so run `ingest` every business day to build its history.
- **FINRA TRACE aggregates.** Daily corporate market breadth (advances, declines, volume, 52-week highs and lows), 144A breadth and market sentiment (customer buy, customer sell, inter-dealer, affiliate) for investment grade, high yield and all securities, from the FINRA API (`fixedIncomeMarket` group, about 3 years of history, credentials needed). Derived: customer net buying and advances minus declines. All become research features; the snapshot shows five headline series.
- **Issuer reference (free).** Every corporate bond held by those funds is grouped by issuer (first six CUSIP characters). OpenFIGI maps one bond per issuer to its Bloomberg issuer ticker; the SEC's `company_tickers.json` maps that ticker to a CIK, which gives the SEC industry (SIC), the last year of 8-K filings and the equity ticker. Subsidiaries map to the listed parent (Ford Motor Credit to Ford). Private HY issuers have no listed parent and stay unlinked. Index membership is the issuer's weight in USIG (IG) and USHY (HY). Headlines are tagged to issuers by name, and the largest 20 HY and 10 IG issuers get their own news query each run. Linked issuers are context for agents and the Credit tab, not research features: the EDGAR count features keep their fixed issuer panel. No licensed CUSIP master is used.
- **Federal Register.** Daily count of final and proposed rules from the Fed, OCC, FDIC, SEC and Treasury.
- **Derived.** CDX-cash basis (CDX IG minus IG OAS) and the 60-day correlation of S&P 500 returns with IG OAS changes.

Market-wide daily series are backtestable features. Issuer- and bond-level detail (CDS by entity, holdings by bond) is live context for the agents through the `credit_intel` tool. Every in-sample backtest also runs an anchored walk-forward optimisation of the feature window inside the in-sample period; the evaluator requires it to hold up (`walk_forward_holds`) before the single holdout look. Each approved or pending signal is mapped to a trade idea (instrument and direction) for a human. No agent can place an order.

## Limitations

- Index-level spreads only, with no bond-level prices, returns or transaction costs. FRED keeps only about three years of the ICE spread series.
- Fund positioning comes from N-PORT, published about 60 days after quarter end; ETF holdings are daily but iShares history starts at the first ingest. These are live context, too short to backtest.
- Issuer links rely on OpenFIGI's issuer ticker matching an SEC ticker. Private HY issuers and some foreign banks stay unlinked, and headline tagging by name can mis-tag a headline.
- Statistical deflation is Bonferroni on the trial count. The roadmap adds PBO/CSCV and a deflated Sharpe ratio.
- The model was trained on data covering most of the holdout period (2011 onwards). The holdout guards against overfitting from searching many hypotheses, not against what the model already knows about market history. A forward test on data after the model's cutoff is the real check.
- The 8-K issuer panel is chosen from today's large issuers, so firms that defaulted or were acquired are missing (survivorship bias).
- Database triggers keep the audit trail append-only, but anyone with write access to the database file can remove them. Production needs WORM storage or a hash chain.
- The human gate records whatever reviewer name is entered, and approvals cannot be revoked. There is no authentication, so run the service only on a trusted network until single sign-on is added.
- Bedrock, Vertex and Foundry are implemented but not yet exercised live. The OpenAI-compatible path is tested against a mock server.
- The web UI loads its fonts from Google Fonts. The d3 library is bundled.

## Repository layout

```
agentos/
  data.py       ingestion (FRED, EDGAR 8-K, news RSS), snapshots, issuer and theme seeds
  store.py      SQLite: series, documents, bitemporal graph, trial registry, runs, audit
  research.py   hypothesis DSL and validator, point-in-time backtest, holdout, deflation, allocator
  llm.py        model-agnostic adapter with record and replay
  kernel.py     tool registry, agent loop, caps, audit
  agents.py     knowledge, researcher, evaluator and briefing agents, orchestrator, agency report
  api.py        FastAPI service, human approval endpoint, scheduler
  static/       single-page web UI (no build step)
tests/          offline tests
cassettes/      recorded live model turns
docs/           design write-up, interactive architecture diagram and its source spec
```

## License

Copyright (c) 2026 xyzQ2. All rights reserved. This is proprietary software, published for review only. No licence is granted to use, copy, modify, distribute or deploy any part of it without written permission. Bundled third-party components keep their own licences, listed in [LICENSE](LICENSE).
