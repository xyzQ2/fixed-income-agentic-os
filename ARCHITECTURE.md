# Fixed-Income Agentic OS: plan, purpose, structure, agency proof

## 1. Purpose

A fixed-income desk at an asset manager or regulated bank has three research needs. Today, analysts meet them by hand:

| Capability | Question it answers | What the prototype does |
|---|---|---|
| **Predictive signals** | Which observable conditions predict moves in rates, curve and credit spreads? | Point-in-time features from 12 FRED bond/macro series and four series derived from 8-K filings. Each hypothesis becomes a signed signal with in-sample and out-of-sample (OOS) evidence and a live reading. |
| **Knowledge layer** | How do issuers, sectors, macro themes and events relate right now? | A bitemporal graph of issuers, sectors, themes, typed credit events and series. Events come from SEC 8-K item codes (deterministic) and from news headlines (extracted by an LLM). |
| **Autonomous research** | What should we test next, and is the result real? | A Research agent proposes hypotheses in a constrained DSL, explores in-sample and submits. An independent Evaluator agent sees the holdout, applies deflated statistical gates and writes a critique. A human approves before any signal counts as approved. |

The system produces research only. **No agent has a trading, order or external-write tool.** Its output is a registry of tested hypotheses, approved signals and a daily signal brief for portfolio managers (PMs).

## 2. Plan (build order and status)

A practitioner's rule of thumb holds that if you build the agent loop first, it just automates overfitting. The prototype was built in this order:

1. **Point-in-time data and entity seeds.** FRED CSV, EDGAR submissions and news RSS are all snapshotted to disk. 8-K counts are lagged one business day. The EDGAR event panel is fixed to issuers whose history reaches 2010, so coverage doesn't drift. *Done.*
2. **Honest evaluation harness.** The hypothesis DSL is validated against whitelists. Labels are forward changes in basis points. Samples are non-overlapping, and IS/OOS splits carry an embargo. Every distinct in-sample spec is logged in a trial registry, and the significance hurdle is Bonferroni-deflated by the trial count. The OOS check runs once per spec. Signals redundant with approved or pending ones are rejected. *Done.*
3. **Event extraction.** 8-K item codes map to typed events, which can be backtested. Typed events extracted by the LLM from headlines are live-only. *Done.*
4. **Knowledge graph.** Edges are bitemporal: `valid_time` records when something was true (empty for static seeds) and `known_time` when the system first learned it. Reloading a known fact keeps its first `known_time`, and `/api/kg?as_of=` shows only what was known by a given time. Backtests use market series only, never the graph. *Done.*
5. **Agent loop.** It combines a kernel, four agents, an orchestrator, a scheduler, the API and UI, and a human gate. *Done.*
6. **Next steps** (needs licensed data or production infrastructure). See section 8.

## 3. Structure

Open the interactive diagram in [`docs/architecture.html`](docs/architecture.html); its source spec is `docs/architecture.archify.json`. The Mermaid version below renders on GitHub and GitLab.

```mermaid
flowchart LR
  subgraph Sources[Public sources]
    FRED[FRED bond & macro series]; EDGAR[SEC EDGAR 8-K]; NEWS[News RSS]
  end
  FRED & EDGAR & NEWS --> ING[Ingestion<br/>snapshots · PIT lag]
  ING --> DB[(SQLite store<br/>series · docs · bitemporal KG<br/>trial registry · audit)]
  subgraph Kernel[Agent kernel: tool loop · caps · audit · no trading tools]
    K[Knowledge agent] ; R[Research agent] ; E[Evaluator agent] ; B[Briefing agent]
  end
  DB <--> K & R & B
  R -- submit spec --> E
  E -- OOS once, gates --> ENG[Research engine<br/>DSL · backtest · deflation · allocator]
  R -- IS backtest --> ENG
  K & R & E & B -.-> LLM[LLM adapter<br/>Claude API · Bedrock · Vertex · Foundry · on-prem]
  B --> API[FastAPI + web UI]
  HUM[PM / model risk] -- approve / reject --> API
  API --> DB
```

### Components

| Module | Role |
|---|---|
| `agentos/data.py` | Ingests FRED, EDGAR 8-Ks and news RSS. Builds the issuer universe, theme taxonomy and the map from 8-K items to event types. Writes disk snapshots so the system can run offline and be replayed. |
| `agentos/store.py` | SQLite holding time series, documents, graph nodes and bitemporal edges, the trial registry, runs, and an audit log that database triggers keep append-only. |
| `agentos/research.py` | Validates the hypothesis DSL, runs the point-in-time backtest, splits IS/OOS with an embargo, computes non-overlapping IC/t, the deflated hurdle and redundancy, and runs the Thompson allocator. |
| `agentos/llm.py` | Model-agnostic adapter. It keeps each provider's native transcript and gives the kernel normalized turns. It can record and replay cassettes. |
| `agentos/kernel.py` | Tool registry and tool-use loop. Enforces turn and token caps and tool grants per agent, returns tool errors to the model, and audits every step. |
| `agentos/agents.py` | The four agents, the orchestrator (`run_cycle`) and `agency_report`. |
| `agentos/api.py` + `static/` | REST API, background cycles, scheduler, human review endpoint and the web UI. |

### Agents

| Agent | Tools (all read-only except its own registry/KG writes) | Effort | Key constraint |
|---|---|---|---|
| Knowledge | `list_entities`, `next_documents`, `add_events` | low | Typed events only. Issuers and themes must come from the known entity list. Confidence is scored per event. |
| Research | `list_universe`, `kg_context`, `trial_history`, `suggest_families`, `backtest_in_sample`, `submit_hypothesis` | high | Sees in-sample results only. Every look counts as a trial. Limited submissions per cycle. |
| Evaluator | `record_verdict` | low | Sees OOS. Can veto a statistical pass but never promote a failure. Its critique goes to the model-risk file and never reaches the researcher. |
| Evaluator (IS feedback) | `record_feedback` | low | Sees only IS stats and which gates passed. It writes the only text the researcher receives. |
| Briefer | `live_signals`, `market_snapshot`, `theme_pressure`, `recent_research`, `write_brief` | medium | Labels pending signals as not human-approved and news pressure as live-only. Makes no trade recommendations. |

### Hypothesis DSL (the LLM never writes executable code)

```json
{"target": "DGS2", "horizon": 20, "feature": "DGS2", "transform": "change", "window": 60,
 "direction": 1, "regime": {"feature": "VIXCLS", "transform": "level_z", "window": 250, "op": ">", "threshold": 1.0}}
```

The `regime` field is optional or `null`. The API's strict tool schema enforces every field, and `research.validate()` re-checks it at the trust boundary.

### Hypothesis lifecycle

`explored` (IS only) → `submitted` → `rejected` (failed gates) | `vetoed` (gates passed, evaluator objects) | `pending_approval` → `approved` | `rejected_by_human` (named reviewer, audited)

After a fix to the evaluation pipeline, `python3 -m agentos reevaluate --reason "..."` re-scores every submitted trial no person has decided, once and in id order, with its original hurdle. The previous results go to the audit first, the researcher is not involved, and a failed evaluator means not promoted.

### Evaluation gates (`research.evaluate`), all binding

1. IS t-stat ≥ Bonferroni hurdle `z(1 − 0.05 / 2N)`, where N is the number of distinct specs ever tested. N comes from the registry, so it includes failures.
2. OOS sample of at least 20 non-overlapping observations.
3. OOS IC has the hypothesised sign.
4. OOS t ≥ 1.5.
5. |corr| < 0.7 with every approved or pending signal (a proxy for marginal contribution).

## 4. Controls for a regulated firm

| Risk | Control in the prototype |
|---|---|
| Code injection or unsafe execution | Hypotheses are declarative JSON checked against whitelists. Agents have no shell, code or network tools. Every tool is granted to a named agent, and a call to an ungranted tool returns `PermissionError`. |
| Overfitting and p-hacking | Every IS look is registered. The hurdle is deflated by the trial count. Only the evaluator sees the holdout, and each spec is tested on it once. Validation is exact (no `60.0` for `60`, no extra keys), and a submission whose signal correlates 0.95 or more with an earlier submission on the same target is refused, which blocks always-true filters, nudged thresholds and flipped signs. The researcher learns only whether a submission was promoted. Samples are non-overlapping and the IS/OOS split has an embargo. **Limit:** the model was trained on data covering most of the holdout period (2011 onwards), so the holdout guards against search overfitting, not against the model's prior knowledge. Forward testing after the model's cutoff is the real check. |
| Look-ahead | FRED features are lagged one business day, because FRED publishes a day's close the next morning, and filings are usable from the next business day. Event panels have fixed coverage, but the panel is chosen from today's issuers, so firms that defaulted or were acquired are missing (survivorship bias). KG edges keep the time they were first learned. News extracted by the LLM is never used in backtests, because the model's pretraining already knows what happened in past periods. |
| Unapproved use | Signals reach `approved` only through `POST /api/trials/{id}/review`, and the review is audited. The update is compare-and-set, so of two simultaneous reviews one wins and the other gets 409. The server answers only requests addressed to its own host name, which blocks DNS-rebinding pages. It accepts writes only as same-site `application/json`, which blocks forms and no-cors requests from other sites; this does not depend on the FastAPI version's body parsing. The UI loads no third-party script. **Prototype limit:** the reviewer name is self-asserted, the API has no authentication, and an approval cannot be revoked. Production needs SSO/RBAC (roadmap). |
| Explainability / SR 11-7 model risk | An audit row records every model turn (text, tool calls, stop reason, tokens) and every tool call (input, the exact output the model saw, error). Database triggers block updates and deletes; anyone with write access to the file can still remove them, so production needs WORM storage or a hash chain. A tool call cut off by the output limit is not executed. Downloads that fail and fall back to a saved copy are listed in the audit. The record/replay cassettes reproduce a run's model decisions exactly. |
| Vendor or model lock-in | One adapter serves the Claude API, Bedrock, Vertex, Foundry and any OpenAI-style on-prem endpoint. The kernel and audit layers are provider-neutral. Tested so far: the Claude API (live) and the OpenAI-compatible path (mock HTTP). Bedrock, Vertex and Foundry are wired but not yet exercised. |
| Model refusals | The kernel stops an agent on `stop_reason == "refusal"` and audits it. On the first-party API, server-side fallback re-routes refused requests, and every audited turn records the model that actually served it. |
| Cost | Each agent has a turn cap and a token budget. Prompt caching is on. Cycles run one at a time and the API clamps submission and document counts. |
| Data licensing | Only public, no-key sources are used. SEC's fair-access rate limit is respected, and the User-Agent is configurable. |

## 5. Why a self-hosted loop rather than a hosted agent platform

The firm must own the loop to enforce per-call audit, tool grants, holdout separation and human gates, and to run in its own VPC against whichever model endpoint compliance has approved. The kernel is about 70 lines. Hosted agent platforms are a reasonable later option for the parts that don't touch the holdout.

## 6. Proof that it is agentic

"Agentic" is defined here operationally. The **model**, not the code, decides the sequence of actions toward a goal. It uses tools, memory and feedback to change course, and runs without a human prompt. Each criterion below links to evidence produced by the code and by recorded live runs (the recorded model turns in `cassettes/`, plus the audit table and `python -m agentos agency` on a local database; the database itself is not committed).

| Criterion | What happened | Evidence (audit row ids) |
|---|---|---|
| Goal-directed | Each agent receives only a goal and its granted tools. It gets no list of steps. | Goal rows #2, #12, #30 (cycle 1); #40, #47, #75 (cycle 2); evaluator goals #64, #69 |
| Chooses its own actions | The tools were the same in all three cycles, but the researcher took three different paths. Cycle 1 explored 6 specs and stopped. Cycle 2 explored 5 and submitted 2. Cycle 3 explored 6 and stopped. | Researcher tool sequences in `python -m agentos agency` |
| Memory across cycles | Cycle 2 began by reading cycle 1's six trials and repeated none of them. Cycle 3 read all 11 trials and decided that "any new work needs to avoid repeating" the two pending signals. | #49, #94, #97. The registry holds 17 distinct specs with 0 duplicates. |
| Plans and adapts on evidence | When 2Y momentum showed t=3.36, the researcher ran a control on the 10Y (t=1.55) to isolate the policy channel. It then derived the implication for the curve (t=3.71). | #58 → #60 → #62 |
| Knows when not to act | Cycles 1 and 3 ended with zero submissions because no spec cleared the deflated hurdle. This kept the holdout unused. | #29, #110 |
| Independent critique | The evaluator promoted both specs, with conditions. It caught that the researcher had under-counted trials, flagged regime dependence, and judged the two specs to be a single factor. The researcher then corrected its count and planned robustness checks. | #66, #71, #74 |
| Runs without a prompt | With AGENTOS_SCHEDULE_MIN set, cycles start on a timer. A human is needed only to approve signals. | `api.py` scheduler |
| Bounded autonomy | Tools are granted per agent. Turn and token caps apply, a refusal stops the agent, and the model cannot override the gates. | `kernel.py`; tests 4 and 5 |

### Contrast with a fixed pipeline

A pipeline runs the same steps in the same order every time. Here the code fixes only the order of agents within a cycle (knowledge, then research, then briefing). Inside each agent, nothing in the code decides which tool comes next, which spec to try, whether to submit, or when to stop. The three live runs above made different decisions from the same tools because their memory differed.

### Mechanics proven by tests (`tests/test_agentos.py`, offline, scripted LLM)

- **Tool errors and ungranted tools.** These go back to the model as `is_error` results. The loop does not crash, and the model can correct itself. `agency_report` counts errors returned and errors followed by a successful retry separately.
- **Gate enforcement.** The evaluator said "promote" on a spec that failed the gates, and the code kept the spec `rejected`.
- **Holdout discipline.** A spec is evaluated on the holdout only once, re-spelled and near-copy specs are refused, and a failed evaluator call still uses up the holdout and counts as not promoted. Nothing holdout-derived except the promoted / not-promoted result reaches the researcher, through its submission replies, its trial history or the feedback pass.

**Why two evaluator passes.** An instruction telling the evaluator not to reveal holdout results is not a control: in a live run, its feedback to the researcher cited a holdout hit rate (audit #68). So the only text the researcher receives is written by a second pass that never sees holdout data.
- **Revision.** `agency_report` detects a revised spec submitted after a rejection.
- **Human gate.** Approval requires a named reviewer, only `pending_approval` can be approved, and approved signals appear in the live signals.
- **Model-agnostic.** The OpenAI-compatible adapter round-trips tool calls through a mock HTTP endpoint, and malformed arguments or a length cut-off go back to the model instead of crashing the run.

## 7. Results so far (honest)

- **Three live cycles on the Claude API (Opus 5.5 requested, server-side fallback on; these three runs predate per-turn model logging; the later re-evaluation logs `claude-opus-5-5` on every turn), about US$1 in API cost for the cycles plus US$0.16 for the re-evaluation** (output ≈34k tokens; most input was served from cache).
- **17 distinct hypotheses tested.** As trials accumulated, the deflated hurdle rose from t = 1.96 to t = 2.97.
- **One signal is pending human approval: #9, front-end policy momentum.** The 2Y yield's 60-day change predicts the 2Y's change over the next 20 business days: in-sample t = 3.43 (1976–2011); holdout IC 0.22, t = 3.20, n = 196 (2011–2026); hurdle 2.84 at 11 specifications. The evaluator recommends approval with conditions (holdout split excluding 2022 and the zero-lower-bound years, decay monitoring, small size).
- **#11 was folded into #9.** The same input predicting 2s10s flattening is the same bet with the sign flipped, so the redundancy gate keeps it out of the queue. All figures use the one-day FRED publication lag. When that lag was introduced, undecided holdout results were re-scored once with their original hurdles (run `32ede304ba`); the earlier figures are kept in the audit trail.
- **Dead ends** (all with |t| below the hurdle): VIX → credit spreads or the curve, curve slope → Baa spreads, 8-K distress and issuance counts → Baa spreads, breakevens → 10Y, and credit-spread mean reversion and momentum. The registry keeps every one of these trials.
- **Knowledge graph:** 206 nodes and 259 edges, including 151 typed events (99 from 8-K item codes and 52 extracted from news by the LLM).
- **Caveats.** The targets are index-level proxies, not bond-level excess returns. FRED keeps only about 3 years of ICE OAS history. No transaction costs are modelled. Front-end momentum is a known effect, so it confirms the system works but is not novel alpha. In the live runs the evaluator never had to veto, and the researcher never had a rejection to revise. The offline tests cover both paths.

## 8. Roadmap to production

- **Data.** Replace public index proxies with bond-level data: TRACE, ICE/Bloomberg pricing and CDS. Targets become duration-matched excess returns, with downgrade and default labels. Use ALFRED vintages for revised macro data.
- **Entity master.** Map CUSIP/ISIN to issuer, ultimate parent (via LEI) and guarantor structure. Add supplier/peer edges to capture contagion.
- **Evaluation.** Add purged and embargoed combinatorial cross-validation, the probability of backtest overfitting (PBO via CSCV), deflated Sharpe, transaction costs and capacity, stability across regimes (HMM states), and marginal contribution measured against the existing signal book.
- **Knowledge layer.** Postgres with pgvector, or a graph database. Add embedding-backed theme nodes with LLM-scored, versioned exposures and graph-RAG retrieval.
- **Text without look-ahead.** Anonymise entities and dates, or use models whose cutoff predates the test window, before LLM-extracted text features may enter backtests.
- **Platform.** SSO/RBAC on the API, an approval workflow linked to the model-risk inventory, Postgres-backed audit with WORM retention, OpenTelemetry tracing, and deployment in the firm's VPC against an approved model endpoint.
