"""Compile the Fixed-Income Agentic Research OS working paper to a publication-grade PDF via Playwright Chromium."""
import base64, glob
from pathlib import Path
from playwright.sync_api import sync_playwright

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
HTML_PATH = PAPER_DIR / "fi_agentos_whitepaper.html"
PDF_PATH = PAPER_DIR / "fi_agentos_whitepaper.pdf"

def img_b64(name):
    data = (FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")

f1 = img_b64("fig1_architecture.png")
f2 = img_b64("fig2_ablation_funnel.png")
f3 = img_b64("fig3_cost_and_phase.png")
f4 = img_b64("fig4_cross_sectional_merton.png")
f5 = img_b64("fig5_portfolio_and_regimes.png")
f6 = img_b64("fig6_credit_desk_and_tmt.png")

html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Governance-First Agentic Research for Fixed Income: Holdout Isolation, Net-of-Cost Gates, and Credit-Desk Diagnostics</title>
<style>
  @page {
    size: letter;
    margin: 0.82in 0.82in 0.82in 0.82in;
  }
  @page :first {
    margin-top: 0.62in;
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
    font-size: 10.0pt;
    line-height: 1.46;
    color: #1A232E;
    margin: 0;
    padding: 0;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }
  .kicker {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.7pt;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #0E5E66;
    margin: 0 0 5pt 0;
  }
  h1.title {
    font-family: "Palatino Linotype", Palatino, Georgia, serif;
    font-size: 17.6pt;
    line-height: 1.20;
    font-weight: 700;
    color: #0F2A2F;
    margin: 0 0 9pt 0;
    letter-spacing: -0.015em;
  }
  .author {
    font-size: 10.6pt;
    font-weight: 700;
    color: #1A232E;
    margin: 0 0 2pt 0;
  }
  .meta {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.1pt;
    color: #4A5866;
    margin: 0 0 2pt 0;
  }
  .rule-heavy {
    border: none;
    border-top: 1.5pt solid #0F2A2F;
    margin: 9pt 0 9pt 0;
  }
  .abstract-box {
    background: #F6F8F9;
    border-left: 3pt solid #0E5E66;
    padding: 9pt 12pt;
    margin: 7pt 0 7pt 0;
  }
  .abstract-title {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.1pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #0F2A2F;
    margin: 0 0 4pt 0;
  }
  .abstract-box p {
    font-size: 8.75pt;
    line-height: 1.36;
    margin: 0 0 4.5pt 0;
    text-align: justify;
  }
  .abstract-box p:last-child { margin-bottom: 0; }
  .keywords {
    font-size: 8.4pt;
    color: #334E58;
    margin: 5pt 0 4pt 0;
  }
  h2 {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 11.7pt;
    font-weight: 700;
    color: #0F2A2F;
    border-bottom: 0.7pt solid #D5DBDF;
    padding-bottom: 2.5pt;
    margin: 15pt 0 6.5pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }
  h3 {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.9pt;
    font-weight: 700;
    color: #0E5E66;
    margin: 10pt 0 3.5pt 0;
    break-after: avoid;
    page-break-after: avoid;
  }
  p {
    margin: 0 0 6.5pt 0;
    text-align: justify;
    hyphens: auto;
  }
  ul, ol {
    margin: 2.5pt 0 7.5pt 0;
    padding-left: 15pt;
  }
  li {
    margin: 0 0 3.5pt 0;
    text-align: justify;
  }
  code {
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 8.1pt;
    background: #F1F4F5;
    padding: 0.4pt 2.8pt;
    border-radius: 2pt;
    color: #0F2A2F;
  }
  .eq-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 7pt 0 8pt 0;
    padding: 5.5pt 9pt;
    background: #FAFBFB;
    border-top: 0.5pt solid #E3E8EB;
    border-bottom: 0.5pt solid #E3E8EB;
    break-inside: avoid;
  }
  .eq-body {
    flex: 1;
    text-align: center;
    font-family: "Palatino Linotype", Palatino, Georgia, serif;
    font-size: 9.5pt;
    color: #1A232E;
  }
  .eq-num {
    font-size: 8.8pt;
    color: #4A5866;
    margin-left: 10pt;
    flex-shrink: 0;
  }
  .frac {
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    margin: 0 2pt;
    font-size: 8.6pt;
    line-height: 1.14;
  }
  .frac .num { border-bottom: 0.6pt solid #1A232E; padding: 0 2pt 1pt 2pt; }
  .frac .den { padding: 1pt 2pt 0 2pt; }
  .callout {
    background: #F4F7F7;
    border: 0.75pt solid #0E5E66;
    border-radius: 3pt;
    margin: 9pt 0 10pt 0;
    overflow: hidden;
    break-inside: avoid;
  }
  .callout-hdr {
    background: #0F2A2F;
    color: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.3pt;
    font-weight: 700;
    padding: 4pt 10pt;
  }
  .callout-body {
    padding: 7pt 10pt;
    font-size: 9.1pt;
    line-height: 1.42;
    text-align: justify;
  }
  figure {
    margin: 9pt 0 10pt 0;
    padding: 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  figure img {
    display: block;
    width: 100%;
    height: auto;
    border: 0.5pt solid #E1E6E9;
    border-radius: 2pt;
    padding: 2.5pt;
    background: #FFFFFF;
  }
  figcaption {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.9pt;
    line-height: 1.36;
    color: #3B4954;
    margin-top: 4.5pt;
    text-align: justify;
  }
  figcaption b { color: #0F2A2F; }
  .tbl-wrap {
    margin: 8pt 0 10pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .tbl-cap {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.0pt;
    line-height: 1.34;
    color: #1A232E;
    margin-bottom: 3.5pt;
  }
  .tbl-cap b { color: #0F2A2F; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.45pt;
    line-height: 1.30;
  }
  thead th {
    background: #EEF3F4;
    color: #0F2A2F;
    font-weight: 700;
    text-align: left;
    padding: 4pt 4.5pt;
    border-top: 1.1pt solid #0F2A2F;
    border-bottom: 0.8pt solid #0F2A2F;
  }
  tbody td {
    padding: 3.6pt 4.5pt;
    border-bottom: 0.45pt solid #DCE2E5;
    vertical-align: top;
  }
  tbody tr:last-child td { border-bottom: 1.0pt solid #0F2A2F; }
  .num-col { text-align: right; white-space: nowrap; }
  .ctr { text-align: center; }
  .hl-row td { background: #F0F7F7; font-weight: 600; }
  .bad { color: #A23B33; font-weight: 700; }
  .ok { color: #0E5E66; font-weight: 700; }
  .warn { color: #B07D2B; font-weight: 700; }
  .tbl-note {
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.1pt;
    color: #4A5866;
    margin-top: 2.5pt;
    line-height: 1.34;
  }
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 7pt;
    margin: 8pt 0 9pt 0;
    break-inside: avoid;
  }
  .kpi {
    background: #F6F8F9;
    border: 0.6pt solid #D5DBDF;
    border-top: 2pt solid #0E5E66;
    border-radius: 2pt;
    padding: 5.5pt 7.5pt;
  }
  .kpi b {
    display: block;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 12.2pt;
    color: #0F2A2F;
    line-height: 1.15;
  }
  .kpi span {
    display: block;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.1pt;
    color: #4A5866;
    margin-top: 2pt;
    line-height: 1.24;
  }
  .refs p {
    font-size: 7.7pt;
    line-height: 1.24;
    padding-left: 15pt;
    text-indent: -15pt;
    margin: 0 0 1.9pt 0;
    text-align: left;
  }
  .math { font-style: italic; }
</style>
</head>
<body>

<div class="kicker">Working Paper &nbsp;|&nbsp; Quantitative Fixed Income &amp; AI Governance</div>
<h1 class="title">Governance-First Agentic Research for Fixed Income:<br>Holdout Isolation, Net-of-Cost Gates, and Credit-Desk Diagnostics</h1>
<div class="author">Farooq Hassan</div>
<div class="meta">Independent Quantitative Systems Research &nbsp;|&nbsp; <code>fi-agentos</code> Reference Implementation (<code>github.com/xyzQ2/fixed-income-agentic-os</code>)</div>
<div class="meta">December 31, 2026 &nbsp;|&nbsp; Working Paper &nbsp;|&nbsp; JEL Classification: G12, G17, C53, C58, C63 &nbsp;|&nbsp; arXiv: q-fin.CP, q-fin.GN, cs.MA</div>
<hr class="rule-heavy">

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>We present <code>fi-agentos</code>, a five-agent fixed-income research system that restricts LLMs to a whitelist-validated JSON hypothesis language, separates in-sample search from holdout evaluation via a two-pass barrier (bounding feedback leakage to at most one bit per submission), and logs all actions in a tamper-evident SHA-256 hash chain with RBAC PM sign-off. Its controls are informed by Federal Reserve SR 11-7 and April 2026 successor SR 26-2 (which places generative/agentic AI outside formal MRM scope) and do not constitute regulatory compliance.</p>
  <p>In a retrospective evaluation over 300 fixed-income series (621,768 observations, 1954–2026), Claude and Gemini explored 105 specifications against 500 random valid DSL controls. Of the LLM specs, 21 (20.0%) passed a naive signed IS <i>t</i> &ge; 2.0 screen versus 1.8% of random specs (8.1&times; among valid-history specs; 3.8&times; two-sided), and 4 survived Final-<i>N</i> Bonferroni correction. Zero passed all seven current binding gates requiring net-of-cost, daily MTM Newey–West HAC holdout performance (<i>t</i><sub>HAC</sub> &ge; 1.50); the strongest legacy candidate relied on an untradable yield index and failed on liquid ETFs and CDX. Because the holdout was reused during development and overlaps LLM pretraining, these retrospective tests can reject strategies but cannot certify them. An exploratory seven-sleeve portfolio, frozen for prospective tracking, reaches a +0.53 out-of-sample Sharpe after borrow costs but falls below our deployable bar (HAC <i>t</i> = 1.33, DSR<sub>139</sub> = 0.099).</p>
</div>

<div class="keywords"><b>Keywords:</b> Agentic AI, Fixed-Income Research, FINRA TRACE Daily Pricing, Model Risk Management (SR 26-2 / SR 11-7), Curve Decay &amp; Credit Basis, SEC N-PORT, Equal Risk Contribution.</div>

<div class="kpi-strip">
  <div class="kpi"><b>105 &rarr; 0 Solo</b><span>0/105 clear current 7 gates (MTM HAC &ge; 1.50) &middot; 8.1&times; valid-IS enrichment</span></div>
  <div class="kpi"><b>91,028 TRACE Closes</b><span>83 CUSIPs (2021–2026) &middot; 546k N-PORT &middot; Funded &sect;9.4</span></div>
  <div class="kpi"><b>+0.53 OOS ERC Base</b><span>50bp borrow base (PSR 0.903, DSR<sub>139</sub> 0.099; exploratory, frozen)</span></div>
  <div class="kpi"><b>72 / 72 Tests</b><span>Offline suite + code-audit regressions &middot; 0 trading tools</span></div>
</div>

<h2>1. Introduction</h2>
<p>Large language model (LLM) agents capable of iterative tool use, hypothesis generation, and synthesis have rapidly attracted interest across quantitative finance (Wang et al., 2023; Yang et al., 2024; Xiao et al., 2024; Li et al., 2025). On an institutional fixed-income and credit desk—where daily research spans U.S. Treasury curve positioning, SOFR funding and swap spreads, primary dealer balance-sheet capacity, investment-grade (IG) and high-yield (HY) option-adjusted spreads (OAS), cross-sectional issuer relative value, and covenant or liability-management exercise (LME) risk—the breadth of structured and unstructured feeds exceeds what any human team can continuously reconcile.</p>
<p>Yet deploying general-purpose coding or trading agents onto a credit desk without hard architectural controls is actively hazardous. Four systemic failure modes undermine naive agentic quantitative research:</p>
<ol>
  <li><b>Automated p-hacking at machine speed.</b> Because an LLM can propose and evaluate dozens of feature–transform–horizon combinations in minutes, conventional in-sample significance thresholds (<i>t</i> &ge; 2.0) guarantee pervasive false discoveries (Harvey, Liu &amp; Zhu, 2016; Bailey &amp; L&oacute;pez de Prado, 2014). As our control experiment confirms, frontier LLMs generate signed in-sample <i>t</i> &ge; 2.0 hits at 8.1&times; the valid-history random-search null rate (21.4% vs. 2.6%; 3.8&times; two-sided, or 11.1&times; unconditional, partly reflecting pretraining memorization), making formal multiple-testing controls <i>more</i> necessary, not less.</li>
  <li><b>Holdout contamination via natural-language feedback.</b> Even when an architecture nominally hides out-of-sample data from a researcher agent, permitting an evaluator agent to inspect holdout metrics and write free-text critique back to the researcher leaks OOS sign, magnitude, and failure causes across iterations—motivating structural two-pass session isolation rather than prompt-based confidentiality rules.</li>
  <li><b>Fixed-income economic unreality.</b> Equity-centric LLM benchmarks routinely score directional calls in gross basis points or zero-cost returns. In cash credit and rates, omitting time-varying par-bond duration, second-order convexity, financing vs. yield carry, expected default/migration drag, and volatility-dependent bid–ask spreads (Bessembinder et al., 2018) routinely turns economically unprofitable turnover into apparent alpha.</li>
  <li><b>Point-in-time (PIT) lags and pretraining memorization.</b> Macro releases (such as the Federal Reserve SLOOS, NY Fed Primary Dealer inventories, or the U.S. Treasury OFR Financial Stress Index), corporate XBRL filings, and NRSRO rating actions arrive with non-trivial publication lags. Equally fundamentally, pretrained LLMs have absorbed pre-cutoff historical regimes during training (Lopez-Lira, Tang &amp; Zhu, 2025), making historical backtests necessary to reject bad ideas but insufficient to certify forward alpha.</li>
</ol>
<p><b>Regulatory Positioning (SR 26-2 and SR 11-7).</b> On April 17, 2026, the Federal Reserve, OCC, and FDIC jointly issued <b>SR 26-2</b> (<i>Revised Guidance on Model Risk Management</i>), superseding <b>SR 11-7</b> after fifteen years (Federal Reserve &amp; OCC, 2011; Federal Reserve, FDIC &amp; OCC, 2026). Crucially, SR 26-2 explicitly places generative AI and agentic AI models <i>outside the formal scope</i> of bank MRM guidance due to their rapidly evolving nature, while emphasizing that institutions must govern such tools through broader enterprise risk management frameworks and internal controls. Accordingly, <code>fi-agentos</code> is designed with <i>architectural controls informed by SR 11-7 and SR 26-2 principles</i>—role separation, effective challenge, tamper-evident auditability, human PM sign-off, and forward outcome tracking—while stating explicitly that software controls alone do not constitute regulatory compliance or independent supervisory validation.</p>
<p><b>Contributions.</b> We present an end-to-end fixed-income research OS designed to reject false discoveries programmatically while documenting its empirical behavior on public market data: (1) a five-agent research pod with zero code execution, zero order authority, and an interactive desk UI (funding/dealer-inventory 1W/1M deltas, monthly rating-tier spread moves, mispriced-spread scanner, and RBAC Trade Memo review); (2) a two-pass evaluator structurally blocking direct OOS metric disclosure through free-text critique (bounding leakage to &le;1 bit per submission); (3) a numerically validated fixed-income economic engine with official per-series PIT lags (including 2-business-day OFR lag and weekend-dated FRED preservation), exact semi-annual par-bond duration and convexity, DV01-neutral curve/box carry+roll, zeroed multi-leg parallel convexity, leg-notional-weighted VIX-stressed costs, non-overlapping daily MTM Newey–West HAC inference, Final-<i>N</i> Bonferroni, online alpha-spending FWER, DSR, and CSCV PBO; (4) a cross-sectional credit layer featuring full-history SEC XBRL interim LTM fundamentals (with explicit GAAP non-recurring item caveats), convergence-verified BSM-Merton (1974) structural credit, fail-closed <code>UNKNOWN</code> foreign-IFRS screening, and 1,284 performing pari-passu corporate curves with front-leg roll-down cancellation; and (5) a two-part empirical study showing why <b>0 of 105 standalone rules</b> pass all seven current binding gates against 500 Random-DSL controls, alongside an exploratory borrow-adjusted ERC portfolio (+0.53 OOS SR, frozen below our deployable bar) and preliminary funded FINRA TRACE credit-curve and TMT refinancing diagnostics.</p>

<h2>2. Related Work and Comparative Positioning</h2>
<p>Table 1 positions <code>fi-agentos</code> against representative LLM-finance frameworks based on their published specifications and reference repositories (a qualitative capability comparison, not a head-to-head benchmark on identical data).</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 1.</b> Qualitative capability comparison of <code>fi-agentos</code> against representative published LLM-finance frameworks.</div>
  <table>
    <thead>
      <tr>
        <th>System / Framework</th>
        <th>Asset Focus</th>
        <th class="ctr">No LLM Code Exec</th>
        <th class="ctr">Two-Pass OOS Wall</th>
        <th class="ctr">FWER / DSR / PBO</th>
        <th class="ctr">FI Dur./Carry &amp; VIX TC</th>
        <th class="ctr">PIT Lags &amp; Bitemp. KG</th>
        <th class="ctr">Hash Chain &amp; RBAC</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Alpha-GPT (Wang et al., 2023)</td><td>Equities</td><td class="ctr">Partial</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td></tr>
      <tr><td>FinMem (Yu et al., 2024)</td><td>Single Equities</td><td class="ctr">Yes</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td></tr>
      <tr><td>FinRobot (Yang et al., 2024)</td><td>Equities / Macro</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td></tr>
      <tr><td>TradingAgents (Xiao et al., 2024)</td><td>Equities</td><td class="ctr">Yes</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td></tr>
      <tr><td>R&amp;D-Agent-Quant (Li et al., 2025)</td><td>Equities</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">Partial</td><td class="ctr">No</td><td class="ctr">No</td><td class="ctr">No</td></tr>
      <tr class="hl-row"><td><b><code>fi-agentos</code> (Ours)</b></td><td><b>Rates &amp; Credit</b></td><td class="ctr ok">Yes (DSL)</td><td class="ctr ok">Yes (&le;1 bit)</td><td class="ctr ok">All + HAC</td><td class="ctr ok">Yes</td><td class="ctr ok">Yes</td><td class="ctr ok">Yes (SHA-256)</td></tr>
    </tbody>
  </table>
</div>

<p>Multi-agent financial frameworks (Wang et al., 2023; Yu et al., 2024; Yang et al., 2024; Xiao et al., 2024; Li et al., 2025) predominantly target equities and often allow arbitrary code generation or multi-round feedback without formal multiple-testing control. Crucially, Lopez-Lira, Tang &amp; Zhu (2025) document the <i>memorization problem</i>: within an LLM's pretraining window, parametric recall is observationally confounded with forecasting skill, and neither prompt rules nor anonymization reliably suppress it. Historical backtesting of LLM-generated hypotheses can eliminate poor ideas, but only post-cutoff forward tracking establishes true out-of-time performance. Our system integrates Harvey, Liu &amp; Zhu (2016) multiple-testing hurdles, Bailey &amp; L&oacute;pez de Prado (2014) DSR, Bailey et al. (2017) CSCV PBO, L&oacute;pez de Prado (2018) embargoed splits, Newey &amp; West (1987) HAC inference, corporate bond illiquidity stress (Bessembinder et al., 2018), and Merton (1974) / KMV (Crosbie &amp; Bohn, 2003) structural credit into one audited fixed-income runtime.</p>

<h2>3. System Architecture and Five-Agent Research Pod</h2>
<p><code>fi-agentos</code> enforces separation of duties across three trust zones (Figure 1): a disk-snapshotted PIT data and bitemporal knowledge substrate, a five-agent research pod running atop an 81-line audited micro-kernel and deterministic quantitative engine, and a governance perimeter implementing tamper-evident SHA-256 hash-chained logging, server-bound RBAC human PM sign-off, and forward paper-trading tracking.</p>

<figure>
  <img src="__FIG1__" alt="Three-layer architecture of Fixed-Income Agentic Research OS">
  <figcaption><b>Figure 1.</b> Three-layer architecture of the Fixed-Income Agentic Research OS (<code>fi-agentos</code>). All five agents operate exclusively through whitelisted declarative tools on an 81-line audited micro-kernel; no agent possesses shell, filesystem, code-execution, or order-routing capabilities.</figcaption>
</figure>

<h3>3.1 Audited Micro-Kernel and Five-Agent Role Separation</h3>
<p>Every LLM turn executes through <code>agentos/kernel.py</code>, enforcing per-agent tool grants (<code>PermissionError</code> on ungranted calls), hard turn and token caps, truncated-output rejection on <code>max_tokens</code>, structured error return for autonomous self-recovery, and provider neutrality (<code>agentos/llm.py</code>) across Google Gemini, Anthropic Claude, AWS Bedrock, Vertex AI, Microsoft Foundry, OpenAI-compatible on-prem endpoints (vLLM), and offline record/replay cassettes. Table 2 specifies each pod role's grants and invariants.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 2.</b> Five-agent research pod role separation, tool grants, budgets, and hard architectural invariants.</div>
  <table>
    <thead>
      <tr>
        <th style="width:18%;">Agent</th>
        <th style="width:31%;">Granted Tools</th>
        <th style="width:12%;" class="ctr">Turns / Tok</th>
        <th>Binding Architectural Constraint</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><b>1. Anomaly</b></td><td><code>market_snapshot</code>, <code>credit_intel</code></td><td class="ctr">6 / 100k</td><td>Read-only scan of SOFR dispersion, swap spreads, Primary Dealer HY, Fallen Angels, 144A supply, Merton &amp; Curve RV.</td></tr>
      <tr><td><b>2. Catalyst / KG</b></td><td><code>list_entities</code>, <code>next_documents</code>, <code>add_events</code></td><td class="ctr">12 / 250k</td><td>Extracts typed credit events (22-class taxonomy) into existing issuer/theme nodes; strictly live-only, never backtested.</td></tr>
      <tr><td><b>3. Quant Researcher</b></td><td><code>list_universe</code>, <code>kg_context</code>, <code>trial_history</code>, <code>suggest_families</code>, <code>credit_intel</code>, <code>backtest_in_sample</code>, <code>submit_hypothesis</code></td><td class="ctr">30 / 600k</td><td>Sees in-sample data only. Every distinct IS test increments <i>N</i> and updates deflated hurdles. Guided by Beta–Bernoulli Thompson sampling (Thompson, 1933).</td></tr>
      <tr><td><b>4a. Evaluator (Pass 1)</b></td><td><code>record_verdict</code></td><td class="ctr">3 / 60k</td><td>Sole agent with OOS holdout visibility and all 7 gates. Can veto a pass; <i>cannot</i> promote a gate failure (enforced in code).</td></tr>
      <tr><td><b>4b. Evaluator (Pass 2)</b></td><td><code>record_feedback</code></td><td class="ctr">3 / 40k</td><td><b>Blind to OOS statistics and holdout gate flags.</b> Writes the only natural-language feedback returned to the Researcher.</td></tr>
      <tr><td><b>5. Structuring &amp; Brief</b></td><td><code>credit_intel</code>, <code>live_signals</code>, <code>market_snapshot</code>, <code>theme_pressure</code>, <code>recent_research</code>, <code>value_trap_audit</code>, <code>portfolio_summary</code>, <code>credit_desk_summary</code>, <code>sync_desk_memos</code>, <code>emit_trade_memo</code>, <code>write_brief</code></td><td class="ctr">10 / 180k</td><td>Runs deterministic Value-Trap screening, syncs deduplicated 4-archetype PM Trade Memos with Proof Cards and kill criteria; zero order tools.</td></tr>
    </tbody>
  </table>
</div>

<h3>3.2 Two-Pass Holdout Isolation and Bounded Information Leakage</h3>
<p>This design responds to an observed failure: in Run <code>0c307aa939</code> (December 7, 2026), a single-pass evaluator disclosed holdout behavior in its free-text critique despite a prompt instructing it not to. To enforce isolation structurally rather than via prompts, <code>evaluator_verdict()</code> splits evaluation into two independent LLM sessions: <b>Pass 1 (<code>evaluator</code>)</b> sees the full evaluation bundle (IS, OOS, 7 gates, DSR, PBO, regimes) and writes a binding <code>promote</code>/<code>reject</code> verdict plus an internal critique visible only to human reviewers (persisting the holdout record to DB <i>before</i> the LLM call so timeouts cannot free a spec for re-use); <b>Pass 2 (<code>evaluator_is</code>)</b> receives <i>only</i> IS statistics, IS gate flags, and a single binary outcome (<code>promoted_to_human_review</code> vs. <code>not_promoted</code>) via <code>researcher_view()</code>, stripping all four holdout gate keys and masking veto-vs-gate-failure.</p>
<p><b>Leakage Bound.</b> We deliberately do <i>not</i> claim zero information leakage: because the binary promotion outcome depends on OOS data, Pass 2 structurally blocks direct OOS metric disclosure through the natural-language feedback channel while <i>bounding holdout leakage to at most one binary bit per submission</i>. Across repeated submissions, rejection frequencies or correlated specs could still reveal cumulative holdout information; <code>same_signal()</code> and Gate 7 <code>redundancy()</code> correlate signals strictly in-sample (<code>&lt;= cut &minus; 1 BDay</code>, zero OOS overlap) and refuse near-duplicates with |&rho;| &ge; 0.95 against previously submitted specs on the same target, though moderately correlated variants (|&rho;| &lt; 0.95) remain an inherent limitation of iterative search.</p>

<h2>4. Point-in-Time Data Substrate and Bitemporal Knowledge Graph</h2>
<p>All feeds are disk-snapshotted under <code>data/snapshots/</code> for deterministic offline replay in a portable SQLite / Postgres + TimescaleDB schema. As of December 31, 2026, <code>data/agentos.db</code> stores <b>300 time series</b> (<code>1954-07-01</code> to <code>2026-12-30</code>, <b>621,768 observations</b>), <b>16 multi-decade ETF TR panels</b>, <b>91,028 daily FINRA TRACE corporate bond closes</b> (83 CUSIPs, 89,255 daily G-spreads), <b>546,722 SEC N-PORT bond rows (76 month-ends, 2020–2026)</b>, <b>146,730 bond spreads</b>, <b>120,364 DTCC CDS rows</b>, <b>96 PIT XBRL CIKs</b>, and <b>370 TMT 8-K refinancings</b> (Table 3).</p>

<div class="tbl-wrap" style="break-inside: auto;">
  <div class="tbl-cap"><b>Table 3.</b> Production point-in-time data substrate inventory (as of December 31, 2026) and exact publication-lag controls.</div>
  <table style="font-size: 7.3pt;">
    <thead>
      <tr>
        <th style="width:17%;">Data Layer</th>
        <th style="width:25%;">Sources</th>
        <th style="width:15%;">DB Volume</th>
        <th style="width:12%;" class="ctr">PIT Lag</th>
        <th>Anti-Lookahead &amp; Coverage Notes</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><b>Rates, Curves &amp; Macro</b></td><td>43 FRED series (11 UST tenors, TIPS, breakevens, BB/B/CCC OAS, SLOOS), Treasury.gov</td><td>621,768 rows (300 sids)</td><td class="ctr">1d / 5d / 30d</td><td>ALFRED initial-release vintages (<code>output_type=4</code>); 5d weekly macro, 30d SLOOS; calendar-union <code>ffill</code> preserves Saturday <code>ICSA</code> &amp; weekend <code>DRTSCILM</code>. FRED caps ICE BofA OAS to trailing 3y (<code>2023-12-26</code>+); <code>BAA10Y</code> spans 1986–2026.</td></tr>
      <tr><td><b>OFR Stress, Funding &amp; Swaps</b></td><td>U.S. Treasury OFR FSI (2000–2026), NY Fed SOFR, repo dispersion, Primary Dealers; DTCC swaps</td><td>1,144 swaps; 9,685 UST</td><td class="ctr"><b>2d (OFR)</b> / 1d / 7d</td><td><b>OFR FSI lagged 2 bdays</b> (<code>PUB_LAG_BDAYS</code>); Primary Dealers lagged 7 bdays; cadence-matched <code>ffill</code> limits.</td></tr>
      <tr><td><b>Credit, CDS &amp; Daily TRACE</b></td><td>DTCC CFTC/SBSDR CDS; 7 FINRA TRACE aggregates; <b>SandBase daily FINRA TRACE</b> (83 CUSIPs + bond detail)</td><td>120,364 CDS; <b>91,028 TRACE</b></td><td class="ctr">2d / 22d / EOD</td><td>Daily TRACE aggregates lagged 2 bdays; <b>89,255 daily CUSIP G-spreads (<code>2021-01-04</code>–<code>2026-12-30</code>)</b> vs. 11-tenor UST curve; includes matured 2022–2026 bonds.</td></tr>
      <tr><td><b>36 ETFs, 16 TR &amp; SEC N-PORT</b></td><td>Rule 6c-11 holdings; 14–24y TR (<code>VCSH</code>/<code>VCIT</code>/<code>VCLT</code>/<code>SJNK</code>/<code>ANGL</code>/<code>BKLN</code>/<code>HYG</code>/<code>LQD</code>); 216 N-PORT XMLs</td><td>242,543 holds; 546,722 N-PORT</td><td class="ctr">1d / Filing</td><td>YTW over UST curve; <b>76 month-ends (2020–2026)</b> evaluated cash-bond prices; powers 6 dur-matched ETF indices &amp; 1,284 performing curves.</td></tr>
      <tr><td><b>Hybrid Credit Ratings</b></td><td>Daily ETF-implied tiers (<code>QLTA</code>, <code>LQDB</code>, <code>HYBB</code>, <code>FALN</code>/<code>ANGL</code>, <code>CLOA</code>/<code>BCLO</code>); SEC 17g-7 XML</td><td>101,817 tiers; 99 trans.</td><td class="ctr">Daily (month-end) / 365–730d</td><td>Coverage-guarded migrations (reflects ETF month-end rebalance cadence, not instant agency actions); statutory 365d/730d <code>known_date</code> on NRSRO XML.</td></tr>
      <tr><td><b>PIT XBRL &amp; TMT 8-K Refi</b></td><td>SEC EDGAR <code>companyfacts</code> (debt, cash, EBITDA, LTM FCF, shares) + 8-K Items 1.01/2.03/2.04</td><td>6,771 fund. (96 CIKs); 370 8-Ks</td><td class="ctr">Filing date</td><td>Strict <code>filed &lt;= as_of</code> (2018–2026 full PIT history); exact interim LTM = FY<sub>prior</sub> + YTD<sub>cur</sub> &minus; YTD<sub>prior</sub> with <code>period_end</code> dedup &amp; CapEx-required FCF; 89,492 parent equity closes.</td></tr>
      <tr><td><b>Bitemporal KG &amp; Feeds</b></td><td>SEC 8-K (18,301), News RSS (6,362), Finnhub (1,191), Polygon (204), GDELT, X</td><td>26,058 docs; 3,158 nodes</td><td class="ctr">Immutable <code>known_time</code></td><td>Edges store <code>valid_time</code> &amp; <code>known_time</code>; queryable <code>as_of</code>; live catalysts strictly excluded from backtests.</td></tr>
    </tbody>
  </table>
</div>

<h2>5. Declarative DSL, Fixed-Income Economics, and Statistical Inference</h2>

<h3>5.1 Whitelist-Validated Hypothesis Grammar</h3>
<p>The Quant Researcher never generates executable code. Every hypothesis is a declarative JSON specification checked at both the tool-schema boundary and <code>research.validate()</code>:</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math">&Hscr;</span> = (target &isin; <span class="math">&Tscr;</span>, &nbsp;<i>h</i> &isin; {5, 10, 20, 60}, &nbsp;feature &isin; <span class="math">&Fscr;</span>, &nbsp;&tau; &isin; {<code>level</code>, <code>level_z</code>, <code>change</code>, <code>change_z</code>}, &nbsp;<i>w</i> &isin; {5, 20, 60, 120, 250}, &nbsp;<i>d</i> &isin; {&plusmn;1}, &nbsp;<span class="math">&Rscr;</span>)
  </div>
  <div class="eq-num">(1)</div>
</div>
<p>where |<span class="math">&Tscr;</span>| = 19 targets and |<span class="math">&Fscr;</span>| = 294 PIT-lagged features in the legacy 105-trial retrospective audit (expanded in the live engine to <b>21 liquid tradable targets</b> across <b>300 PIT-lagged series</b>, adding UST curve boxes, credit curve/basis ETFs, and leveraged loans while excluding untradable yield indices under <code>tradable_only=True</code>), and <span class="math">&Rscr;</span> is an optional single-condition regime gate. Each canonical spec hashes to a 12-character <code>spec_hash</code> governing one-shot OOS consumption and global trial accounting.</p>

<h3>5.2 Dynamic Par-Bond Duration, Convexity, Carry, and VIX-Scaled Costs</h3>
<p>For non-ETF yield or spread targets with lagged semi-annual par yield <i>y</i><sub><i>t</i></sub><sup>par</sup> (decimal), effective tenor <i>T</i> (years), and directional position <i>p</i><sub><i>t</i></sub> = sign(<i>s</i><sub><i>t</i></sub>) &isin; {&minus;1, 0, +1} (where <i>p</i><sub><i>t</i></sub> = &minus;1 denotes long bond / long credit risk when yields or spreads are predicted to fall), the engine computes time-varying semi-annual par-bond modified duration:</p>
<div class="eq-row">
  <div class="eq-body">
    <i>D</i><sub>mod</sub>(<i>y</i>, <i>T</i>) = <span class="frac"><span class="num">1 &minus; (1 + <i>y</i> / 2)<sup>&minus;2<i>T</i></sup></span><span class="den"><i>y</i></span></span>,
    &emsp; <i>C</i><sub>par</sub>(<i>y</i>, <i>T</i>) = <span class="frac"><span class="num">2</span><span class="den"><i>y</i></span></span>[<i>D</i><sub>mod</sub>(<i>y</i>, <i>T</i>) &minus; <i>T</i>(1 + <i>y</i> / 2)<sup>&minus;2<i>T</i>&minus;1</sup>],
    &emsp; <i>y</i> &isin; [0.0025, 0.30].
  </div>
  <div class="eq-num">(2)</div>
</div>
<p>For credit OAS indices, <i>y</i><sub><i>t</i></sub><sup>par</sup> sums lagged matched-maturity Treasury yield (<code>DGS5</code> for HY, <code>DGS10</code> for IG) and lagged OAS. For the 2s10s slope (<code>T10Y2Y</code>), we size positions <b>DV01-neutrally</b> per $1 of 10Y notional hedged by <i>D</i><sub>mod,10</sub>/<i>D</i><sub>mod,2</sub> of 2Y notional so parallel curve shifts cancel, yielding slope sensitivity <i>D</i><sub><i>t</i></sub> = <i>D</i><sub>mod,10</sub> (with single-bond parallel convexity zeroed for all multi-leg curves/boxes and leg-notional-weighted one-way TC of 9.0 bp on <code>T10Y2Y</code> and 8.5–11.5 bp on boxes and levered credit ETF curves). Over holding horizon <i>h</i> business days with realized yield/spread change &Delta;<i>y</i><sub><i>t,t+h</i></sub> (in bp, so &Delta;<i>y</i>/10<sup>4</sup> in decimal), a second-order Taylor price expansion gives realized <b>modeled net-of-cost return in basis points</b>:</p>
<div class="eq-row">
  <div class="eq-body">
    <i>r</i><sub><i>t</i></sub><sup>net</sup> &nbsp;=&nbsp; <i>p</i><sub><i>t</i></sub> &middot; &Delta;<i>y</i><sub><i>t,t+h</i></sub> &middot; <i>D</i><sub><i>t</i></sub>
    &nbsp;&minus;&nbsp; <i>p</i><sub><i>t</i></sub> &middot; <span class="frac"><span class="num">1</span><span class="den">2</span></span> <i>C</i><sub>par,<i>t</i></sub> <span class="frac"><span class="num">(&Delta;<i>y</i><sub><i>t,t+h</i></sub>)<sup>2</sup></span><span class="den">10,000</span></span>
    &nbsp;&minus;&nbsp; <i>p</i><sub><i>t</i></sub> &middot; <i>C</i><sub><i>t,h</i></sub>
    &nbsp;&minus;&nbsp; |<i>p</i><sub><i>t</i></sub> &minus; <i>p</i><sub><i>t&minus;h</i></sub>| &middot; TC<sub><i>t</i></sub>.
  </div>
  <div class="eq-num">(3)</div>
</div>
<p><b>Numerical Validation Against Exact Bond Repricing.</b> Validating Eqs. (2)–(3) against exact semi-annual par-bond full repricing across <i>T</i> &isin; {2, 5, 10, 30} years, <i>y</i><sub>0</sub> &isin; {2%, 5%, 8%}, and shocks &Delta;<i>y</i> &isin; {&plusmn;25, &plusmn;100} bp yields a maximum absolute error of <b>0.47 bp</b> for &plusmn;25 bp moves across all tenors, and <b>1.67 bp</b> for &plusmn;100 bp shocks across all tenors <i>T</i> &le; 10 years (at <i>T</i>=30y and <i>y</i><sub>0</sub>=2%, an extreme 100 bp jump leaves a 32.15 bp pure cubic-term error on a ~2,400 bp move, or ~1.3% relative error).</p>
<p>Carry <i>C</i><sub><i>t,h</i></sub> captures Treasury financing (<i>y</i><sub><i>t&minus;1</i></sub> &minus; <i>f</i><sub><i>t&minus;1</i></sub>) &middot; 100 &middot; (<i>h</i>/252) vs. lagged SOFR/EFFR, 2s10s slope carry, and credit spread carry net of modeled annualized default/downgrade drag &delta;<sub>def</sub> (15 bp/yr IG, 45 bp/yr BB, 120 bp/yr broad HY, 160 bp/yr B, 400 bp/yr CCC). Modeled one-way transaction costs scale with lagged VIX stress (Bessembinder et al., 2018) and an explicit sensitivity multiplier <i>m</i><sub>TC</sub> (default 1.0):</p>
<div class="eq-row">
  <div class="eq-body">
    TC<sub><i>t</i></sub> &nbsp;=&nbsp; <i>m</i><sub>TC</sub> &middot; TC<sub>base</sub> &middot; clip(1 + <span class="frac"><span class="num">max(0, VIX<sub><i>t&minus;1</i></sub> &minus; 20)</span><span class="den">20</span></span>, &nbsp;1.0, &nbsp;<i>c</i><sub>max</sub>),
  </div>
  <div class="eq-num">(4)</div>
</div>
<p>with TC<sub>base</sub> &isin; [1.5, 60] bp and <i>c</i><sub>max</sub> &isin; [2.0&times;, 4.0&times;]. We distinguish explicitly between these <i>modeled</i> index cost/drag assumptions (swept across 0&times;–2.0&times; in Section 8) and <i>observed</i> total returns on dividend-reinvested ETF excess targets (<code>ETF_HY_XS_UST</code>, <code>ETF_IG_XS_UST</code>).</p>

<h3>5.3 Exact Statistical Estimator Definitions and Gate Reconciliation</h3>
<p>To reconcile binding promotion gates with supplementary diagnostics cleanly, we state every estimator explicitly:</p>
<ol>
  <li><b>Non-Overlapping Spearman Rank-IC <i>t</i>-Statistic (<i>t</i><sub>IS</sub>, <i>t</i><sub>OOS</sub>):</b> Subsamples joint signal–label rows at stride <i>h</i> (<code>iloc[::h]</code>), yielding <i>n</i> non-overlapping <i>h</i>-day observations. Given Spearman correlation &rho;&#770;<sub><i>S</i></sub>, <i>t</i> = &rho;&#770;<sub><i>S</i></sub> &radic;[(<i>n</i> &minus; 2) / max(10<sup>&minus;9</sup>, 1 &minus; &rho;&#770;<sub><i>S</i></sub><sup>2</sup>)]. This tests <i>gross directional rank predictability</i> independent of transaction costs; it enters Gate 1 (IS deflation), Gate 4 (OOS sign match), and the legacy Gate 5 benchmark reported in Section 8.</li>
  <li><b>Non-Overlapping Net Sharpe (SR<sup>net</sup>) and Daily-Tranched Net Sharpe (SR<sup>tranched</sup>):</b> For each calendar offset <i>o</i> &isin; {0, &hellip;, <i>h</i>&minus;1}, cohort <i>o</i> rebalances on <code>iloc[o::h]</code>, earning net return vector <i>r</i><sup>(<i>o</i>)</sup> via Eq. (3) and annualized Sharpe SR<sup>(<i>o</i>)</sup> = (<i>r&#772;</i><sup>(<i>o</i>)</sup> / <i>s</i>(<i>r</i><sup>(<i>o</i>)</sup>))&radic;(252/<i>h</i>). Gate 6 requires both daily-tranched SR<sup>tranched</sup> = (1/<i>h</i>)&Sigma;<sub><i>o</i></sub> SR<sup>(<i>o</i>)</sup> &gt; 0 and exact daily MTM Sharpe SR<sup>MTM</sup> &gt; 0. Daily tranching substantially reduces sensitivity to arbitrary calendar rebalancing phase selection (though it does not eliminate finite-sample uncertainty or regime dependence).</li>
  <li><b>Newey–West HAC <i>t</i>-Statistic (<i>t</i><sub>HAC</sub>):</b> Computed over the non-overlapping exact daily MTM portfolio return series <i>x</i><sub><i>t</i></sub> (<code>daily_mtm_returns</code>, with inactive regime days held flat at 0.0 and Bartlett lag <i>L</i> = 5; supplementary overlapping cohort diagnostics use <i>L</i> = 2<i>h</i> to avoid the 1/3 Bartlett variance attenuation caused by setting <i>L</i> = <i>h</i> &minus; 1 on MA(<i>h</i> &minus; 1) overlaps; Newey &amp; West, 1987):
  <div class="eq-row">
    <div class="eq-body">
      &Omega;&#770;<sub>NW</sub> = &gamma;&#770;<sub>0</sub> + 2 &Sigma;<sub>&ell;=1..<i>L</i></sub> (1 &minus; <span class="frac"><span class="num">&ell;</span><span class="den"><i>L</i> + 1</span></span>) &gamma;&#770;<sub>&ell;</sub>,
      &emsp;&emsp; <i>t</i><sub>HAC</sub> = <span class="frac"><span class="num"><i>x&#772;</i></span><span class="den">&radic;(&Omega;&#770;<sub>NW</sub> / <i>n</i>)</span></span>.
    </div>
    <div class="eq-num">(5)</div>
  </div>
  Unlike <i>t</i><sub>OOS</sub> (gross rank IC), <i>t</i><sub>HAC</sub> tests whether <i>net-of-cost portfolio returns</i> have a statistically non-zero mean after serial correlation and trading friction. In our Section 8 retrospective audit under legacy Gate 5 (<i>t</i><sub>OOS</sub> &ge; 1.50), <code>T#105</code> cleared gross rank IC (1.94) while failing daily MTM HAC (<i>t</i><sub>HAC</sub> = 0.26) because transaction costs erased net profitability; accordingly, the hardened live engine (Table 4) upgrades Gate 5 directly to binding daily MTM <code>oos_hac_t_above_1.5</code> (<i>t</i><sub>HAC</sub> &ge; 1.50) and fails closed on Gate 6 whenever daily MTM Sharpe is absent.</li>
  <li><b>Multiple-Testing Protocols (Running Bonferroni, Final-<i>N</i> Bonferroni, and Online &alpha;-Spending):</b> The testing family encompasses every distinct canonical <code>spec_hash</code> ever tested across all runs, providers, and prompts (<i>N</i> = 105). Because sequential evaluation against a running hurdle &alpha;/<i>k</i> inflates cumulative FWER to ~26% over 105 looks, we report three complementary hurdles: (a) running Bonferroni <i>z</i>(1 &minus; &alpha;/2<i>k</i>) for online exploration feedback, (b) <b>Final-<i>N</i> fixed-horizon Bonferroni</b> <i>z</i>(1 &minus; &alpha;/2<i>N</i>) = 3.49 at <i>N</i> = 105 (controlling FWER &le; 5% under arbitrary dependence across the completed 105-spec family), and (c) <b>Online Alpha-Spending FWER</b> (<code>research.alpha_spending_hurdle(k)</code>) allocating &alpha;<sub><i>k</i></sub> = 6&alpha; / (&pi;<sup>2</sup><i>k</i><sup>2</sup>) so &Sigma;<sub><i>k</i>=1..&infin;</sub> &alpha;<sub><i>k</i></sub> = 0.05, rigorously holding sequential FWER &le; 5% without knowing final <i>N</i> in advance.</li>
  <li><b>Supplementary Proof-Card Diagnostics (DSR &amp; CSCV PBO):</b> Bailey &amp; L&oacute;pez de Prado (2014) DSR and Bailey et al. (2017) CSCV PBO (6 chronological blocks, 20 balanced splits across lookback windows) are computed alongside regime splits and marginal Sharpe delta onto human-review Proof Cards rather than hard-coded as automated gates—preventing agents from optimizing directly against a single composite return threshold while equipping human PMs with full second-line statistical inference.</li>
</ol>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 4.</b> The seven binding deterministic promotion gates enforced by <code>research.evaluate()</code>, including daily-tranched Newey–West HAC <i>t</i> &ge; 1.50 as binding Gate 5. DSR, CSCV PBO, and online &alpha;-spending hurdles are attached to every Proof Card for human PM / second-line review.</div>
  <table>
    <thead>
      <tr>
        <th style="width:4%;" class="ctr">#</th>
        <th style="width:27%;">Gate Identifier</th>
        <th style="width:8%;" class="ctr">Scope</th>
        <th style="width:25%;">Binding Rule</th>
        <th>Model Risk Mitigated</th>
      </tr>
    </thead>
    <tbody>
      <tr><td class="ctr">1</td><td><code>is_significant_after_deflation</code></td><td class="ctr">IS</td><td><i>t</i><sub>IS</sub> &ge; <i>z</i>(1 &minus; 0.05 / 2<i>N</i>)</td><td>Multiple-testing inflation across logged trial registry.</td></tr>
      <tr><td class="ctr">2</td><td><code>walk_forward_holds</code></td><td class="ctr">IS</td><td>5-fold WF: <i>t</i><sub>pool</sub> &gt; 0, &ge;60% pos.</td><td>Regime-specific IS luck; fails closed on short history.</td></tr>
      <tr><td class="ctr">3</td><td><code>oos_sample_size</code></td><td class="ctr">OOS</td><td><i>n</i><sub>OOS</sub> &ge; 20 periods</td><td>Small-sample holdout noise.</td></tr>
      <tr><td class="ctr">4</td><td><code>oos_same_sign</code></td><td class="ctr">OOS</td><td>IC<sub>OOS</sub> &gt; 0</td><td>Sign inversion / regime break out-of-sample.</td></tr>
      <tr><td class="ctr">5</td><td><code>oos_hac_t_above_1.5</code>*</td><td class="ctr">OOS</td><td><i>t</i><sub>HAC</sub> &ge; 1.50 (daily MTM, <i>L</i>=5)</td><td>Weak net-of-cost holdout returns &amp; phase luck (upgraded from legacy single-phase <i>t</i><sub>OOS</sub>).</td></tr>
      <tr><td class="ctr">6</td><td><code>oos_net_sharpe_positive</code></td><td class="ctr">OOS</td><td>SR<sub>OOS</sub><sup>tranched</sup> &gt; 0 &and; SR<sub>OOS</sub><sup>MTM</sup> &gt; 0</td><td>Cost/carry erosion across daily-tranched and exact daily MTM portfolios (fails closed).</td></tr>
      <tr><td class="ctr">7</td><td><code>not_redundant</code></td><td class="ctr">IS Book</td><td>max<sub><i>j</i></sub> |&rho;<sub>IS</sub>(<i>s</i>, <i>s</i><sub><i>j</i></sub>)| &lt; 0.70</td><td>Duplicate factor concentration across pending/approved book (strictly in-sample).</td></tr>
    </tbody>
  </table>
</div>

<h2>6. Cross-Sectional Credit Alpha and Experimental Value-Trap Screening</h2>

<h3>6.1 Exact Black–Scholes–Merton (1974) Solver and Selection Diagnostics</h3>
<p>For listed corporate issuers linked via OpenFIGI and SEC CIK (4,451 issuers in <code>issuer_ref</code>), <code>agentos/cross_sectional.py</code> solves the coupled BSM-Merton (1974) / Moody's KMV nonlinear equations (Merton, 1974; Crosbie &amp; Bohn, 2003) for asset value <i>V</i><sub><i>A</i></sub> and asset volatility &sigma;<sub><i>A</i></sub>:</p>
<div class="eq-row">
  <div class="eq-body">
    <i>E</i> = <i>V</i><sub><i>A</i></sub>&Phi;(<i>d</i><sub>1</sub>) &minus; <i>De</i><sup>&minus;<i>rT</i></sup>&Phi;(<i>d</i><sub>2</sub>),
    &emsp; &sigma;<sub><i>E</i></sub> = <span class="frac"><span class="num"><i>V</i><sub><i>A</i></sub></span><span class="den"><i>E</i></span></span>&Phi;(<i>d</i><sub>1</sub>)&sigma;<sub><i>A</i></sub>,
    &emsp; <i>DD</i> = <i>d</i><sub>2</sub>, &nbsp; PD<sub>1Y</sub><sup>RN</sup> = &Phi;(&minus;<i>DD</i>), &nbsp; <i>s</i><sub>BSM</sub> = &minus;<span class="frac"><span class="num">1</span><span class="den"><i>T</i></span></span> ln(1 &minus; LGD &middot; PD<sub>1Y</sub><sup>RN</sup>).
  </div>
  <div class="eq-num">(6)</div>
</div>
<p>Inputs are strictly PIT: spot market cap <i>E</i> (price &times; PIT XBRL <code>shares_out</code>), 60d realized equity volatility &sigma;<sub><i>E</i></sub>, 1Y UST rate <i>r</i> (4.77% in late Dec 2026), and KMV default barrier <i>D</i> = ST Debt + 0.5 &middot; LT Debt (<code>filed &lt;= as_of</code>). Throughout, PD<sub>1Y</sub><sup>RN</sup> is a <i>model-implied risk-neutral 1-year default probability</i> (not an observed physical default frequency), and <i>s</i><sub>BSM</sub> is a reduced-form constant-LGD (60%) spread mapping; every solver iterate explicitly verifies coupled BSM equation residuals (&lt;10<sup>&minus;4</sup> on <i>E</i>, &lt;10<sup>&minus;3</sup> on &sigma;<sub><i>E</i></sub>) before accepting convergence.</p>
<p><b>Solved vs. Proxy-Fallback Selection Analysis.</b> Across the full late-December 2026 database, <b>99 issuers</b> overlap equity history and non-call-flagged bond spreads (aggregated deterministically across all financing CUSIP6s per CIK): exact BSM converged on <b>56 issuers</b> while <b>43 issuers</b> fell back transparently to <code>equity_stress_proxy</code>. The 56 BSM-solved issuers are systematically more high-yield tilted (<b>42.9% HY</b>, median bond spread <b>140.3 bp</b>, median 60d equity volatility <b>43.0%</b>) than the 43 fallback issuers (<b>20.9% HY</b>, median spread <b>109.0 bp</b>, median volatility <b>32.9%</b>), reflecting IG financial institutions and foreign IFRS filers lacking standard US-GAAP debt/share tags.</p>

<h3>6.2 Point-in-Time XBRL LTM Fundamentals and Fail-Closed Screening</h3>
<p><code>value_trap_audit()</code> implements an <i>experimental deterministic screening mechanism</i> combining strictly PIT SEC XBRL ratios, material credit-distress 8-K filings, and live LME/covenant news keywords. Three domain-specific accounting and filing controls govern the screen:</p>
<ol>
  <li><b>Exact SEC XBRL Interim LTM Formula &amp; GAAP Non-Recurring Caveat:</b> Because SEC 10-Q filings omit standalone Q4 rows and report cash-flow D&amp;A year-to-date (YTD), <code>fundamentals.py</code> computes interim LTM strictly via LTM = FY<sub>prior</sub> + YTD<sub>cur</sub> &minus; YTD<sub>prior</sub> (incorporating <code>DepreciationAmortizationAndAccretionNet</code> and <code>InterestExpenseNonoperating</code> tags, avoiding debt/cash double-counting, requiring explicit CapEx for LTM FCF, and retaining full 2018–2026 PIT history: 6,771 snapshots across 96 CIKs) with fiscal <code>period_end</code> deduplication (yielding 2.10&times; net leverage and 11.32&times; interest coverage for Intel, +$12.02B GAAP LTM EBITDA for Boeing, and 6.99&times; net leverage for Charter). <i>Public-data accounting caveat:</i> unadjusted SEC XBRL GAAP operating income includes non-recurring items stripped out of paid Street Adjusted EBITDA feeds—specifically, Boeing's Q4 2025 ~$9.6B divestiture gain (leaving recurring EBITDA near ~$2.4B, ~10&times; leverage, and ~1&times; coverage) and Charter's Q3 2026 $6.326B non-cash franchise impairment plus partial-quarter Cox contribution after its August 19, 2026 close.</li>
  <li><b>Fail-Closed <code>UNKNOWN</code> for Foreign IFRS Issuers:</b> Foreign private issuers (e.g., Stellantis <code>STLA</code>, Nissan <code>NSANY</code>) file Forms 20-F/6-K under IFRS and have zero US-GAAP XBRL or 8-K rows. Rather than defaulting to <code>LOW</code>, <code>value_trap_audit()</code> fails closed to <code>UNKNOWN</code> (<code>coverage_status="unknown_no_usgaap_8k"</code>).</li>
  <li><b>Material Distress 8-K Separation:</b> The distress screen isolates material credit-distress 8-K items (Items 1.03 bankruptcy, 2.04 acceleration, 2.06 impairment, 3.01 delisting, 4.02 non-reliance) from routine Item 5.02 executive departures and checks low-price/wide-spread distress on the <i>same bond</i> (<code>price &lt; 70 AND spread &ge; 500 bp</code>), yielding a discriminating distribution across the unified <i>N</i> = 56 BSM-solved cohort of <b>31 <code>LOW</code> (55.4%) / 7 <code>MODERATE</code> (12.5%) / 18 <code>HIGH</code> (32.1%)</b> (Table 5 and Figure 2A).</li>
</ol>

<figure>
  <img src="__FIG4__" alt="BSM-Merton Value-Trap screening and HYG curve RV spread-hurdle sensitivity">
  <figcaption><b>Figure 2.</b> Cross-sectional credit snapshot (late December 2026). <b>A:</b> Exact convergence-verified BSM-Merton (1974) Distance-to-Default vs. live bond YTW spread (excluding call-risk-flagged issues) across the unified <i>N</i> = 56 solved cohort (31 <code>LOW</code>, 7 <code>MODERATE</code>, 18 <code>HIGH</code>; 52 plotted inside the zoomed [0.8, 10.5] &times; [0, 520 bp] window, with full cohort counts in the legend). <b>B:</b> <code>HYG</code> curve RV sensitivity (<i>N</i> = 1,120 bonds not flagged as call-risk, <code>YTM &minus; YTW &le; 25 bp</code>) across round-trip spread hurdles from 0 to 100 spread bp (top axis: approx. price points at 3.32y median duration).</figcaption>
</figure>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 5.</b> Representative outputs from the unified <i>N</i> = 56 BSM-Merton (1974) and experimental Value-Trap screening cohort (late December 2026, <i>r</i><sub><i>f</i></sub> = 4.77%, unadjusted SEC XBRL GAAP LTM and material 8-K distress filter).</div>
  <table>
    <thead>
      <tr>
        <th>Issuer</th>
        <th>Screen Role</th>
        <th class="num-col">BSM <i>DD</i></th>
        <th class="num-col">RN 1Y PD</th>
        <th class="num-col">Bond Sp.</th>
        <th>PIT XBRL Ratio (GAAP)</th>
        <th class="ctr">Screen Risk</th>
        <th>Triggered Screening Flags</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><b>Skydance / Para. (<code>SKYD</code>)</b></td><td>Bearish BSM</td><td class="num-col">1.53</td><td class="num-col">6.35%</td><td class="num-col">399.2 bp</td><td>$13.67B Net Debt</td><td class="ctr bad">HIGH</td><td>1 material distress 8-K, 1 catalyst hit</td></tr>
      <tr><td><b>Charter (<code>CHTR</code>)</b></td><td>Bearish BSM</td><td class="num-col">2.09</td><td class="num-col">1.81%</td><td class="num-col">242.8 bp</td><td>6.99&times; Net Lev.*</td><td class="ctr bad">HIGH</td><td>Lev. +2.63&times; QoQ ($6.33B impairment), 0.29&times; Cash/ST</td></tr>
      <tr><td><b>Intel (<code>INTC</code>)</b></td><td>Bearish BSM</td><td class="num-col">2.38</td><td class="num-col">0.88%</td><td class="num-col">162.6 bp</td><td>2.10&times; Net Lev.</td><td class="ctr ok">LOW</td><td>11.32&times; Int. Cov., 5.72&times; Cash/ST (3 Item 5.02 notes)</td></tr>
      <tr><td><b>Boeing (<code>BA</code>)</b></td><td>BSM + Fund.</td><td class="num-col">5.94</td><td class="num-col">0.00%</td><td class="num-col">110.3 bp</td><td>2.10&times; GAAP Lev.*</td><td class="ctr bad">HIGH</td><td>+$12.02B GAAP EBITDA (incl. $9.6B gain); 2 catalyst hits</td></tr>
      <tr><td><b>PG&amp;E (<code>PCG</code>)</b></td><td>Bullish Catch-up</td><td class="num-col">5.70</td><td class="num-col">0.00%</td><td class="num-col">140.5 bp</td><td>0.90&times; Cash/ST</td><td class="ctr ok">LOW</td><td>Zero distress flags; wide vs. BSM implied</td></tr>
      <tr><td><b>OneMain (<code>OMF</code>)</b></td><td>Bullish Catch-up</td><td class="num-col">4.24</td><td class="num-col">0.001%</td><td class="num-col">226.0 bp</td><td>$21.56B Net Debt</td><td class="ctr bad">HIGH</td><td>2 live catalyst keyword hits</td></tr>
      <tr><td><b>Stellantis (<code>STLA</code>)</b></td><td>Curve RV Cheap</td><td class="num-col">—</td><td class="num-col">—</td><td class="num-col">&gt;285 bp net</td><td>Foreign IFRS</td><td class="ctr warn">UNKNOWN</td><td>Fail-closed: no US-GAAP XBRL or 8-K coverage</td></tr>
    </tbody>
  </table>
  <div class="tbl-note">*Unadjusted GAAP XBRL LTM figures reflect non-recurring items: Boeing includes a ~$9.6B Q4 2025 divestiture gain (recurring EBITDA ~$2.4B, ~10&times; leverage, ~1&times; coverage); Charter includes a $6.326B Q3 2026 non-cash franchise impairment and ~6 weeks of post-close Cox EBITDA.</div>
</div>

<h3>6.3 HYG Curve RV Spread-Hurdle Sensitivity</h3>
<p>In <code>curve_rv_screen()</code>, the round-trip hurdle <code>tc_bp</code> is defined explicitly in <b>spread basis points</b> (<code>tc_hurdle_unit="spread_bp"</code>), benchmarking each bond not flagged as call-risk (<code>YTM &minus; YTW &le; 25 bp</code>; most HY bonds carry call schedules, so this filter isolates issues trading to maturity rather than strictly non-callable bonds) against its <code>(sector, rating_tier, duration_bucket)</code> peer median. Across <i>N</i> = 1,120 such <code>HYG</code> bonds on 2026-12-24 (median modified duration 3.32 years), Figure 2B maps the sensitivity curve from 0 to 100 spread bp: the deadband absorbs <b>24.7%</b> at 15 bp (~0.50 price pts), <b>34.2%</b> at 25 bp (~0.83 pts), <b>47.2%</b> (529 bonds) at the baseline 45 bp (~1.49 pts), <b>55.0%</b> at 60 bp (~1.99 pts), and <b>68.0%</b> at 100 bp (~3.32 pts).</p>

<h2>7. Institutional Governance Controls and Auditability</h2>
<p>Four software-layer defense-in-depth controls operationalize governance principles informed by SR 11-7 and SR 26-2 across local SQLite and Enterprise Postgres + TimescaleDB deployments:</p>
<ol>
  <li><b>Tamper-Evident SHA-256 Hash-Chained Append-Only Audit Log.</b> Every goal, raw LLM turn, exact tool I/O, re-evaluation record, crash recovery, and human review inserts into <code>audit</code> (guarded by <code>BEFORE UPDATE</code> / <code>BEFORE DELETE</code> triggers) and chains into <code>audit_chain</code>:
  <div class="eq-row">
    <div class="eq-body">
      <i>h</i><sub><i>i</i></sub> &nbsp;=&nbsp; SHA-256(<i>h</i><sub><i>i&minus;1</i></sub> &parallel; <i>i</i> &parallel; run_id<sub><i>i</i></sub> &parallel; agent<sub><i>i</i></sub> &parallel; kind<sub><i>i</i></sub> &parallel; payload<sub><i>i</i></sub> &parallel; ts<sub><i>i</i></sub>),
      &emsp;&emsp; <i>h</i><sub>0</sub> = <code>"GENESIS"</code>.
    </div>
    <div class="eq-num">(7)</div>
  </div>
  <code>verify_audit_chain()</code> checks both cryptographic hash continuity and 100% row coverage, failing closed on tampered or unchained rows (transparently reporting 204 pre-chain legacy rows alongside 281 verified chained rows in our production DB, tip hash prefix <code>9c1aabd871bee8e6</code>). Local SQLite enables WAL mode with <code>BEGIN IMMEDIATE</code> write serialization inside <code>audit()</code>; on Postgres (<code>storage_pg.py</code>), audit inserts serialize via <code>pg_advisory_xact_lock</code> + pre-drawn <code>nextval()</code> IDs. Because database triggers alone cannot stop a privileged DBA, we explicitly classify the current implementation as <i>tamper-evident append-only logging</i>, reserving strict WORM immutability for VPC deployment with external AWS S3 Object Lock archival.</li>
  <li><b>Server-Bound RBAC and Revocable Human PM Gate.</b> When optional Bearer-token RBAC (<code>viewer</code> / <code>reviewer</code> / <code>admin</code>) is enabled, credentials verify via constant-time <code>hmac.compare_digest</code> and actor identity binds server-side (rejecting reviewer mismatch with HTTP <code>403</code>). Approvals use compare-and-set updates, rejections require a rationale, approved signals remain revocable (<code>/revoke</code>), startup recovers orphaned runs (<code>aborted_on_restart</code>), and <code>TrustedHostMiddleware</code> + same-site JSON enforcement guard against DNS rebinding and CSRF.</li>
  <li><b>Forward Paper-Trading Signal Ledger (<code>signal_ledger</code>).</b> To address LLM pretraining memorization (Lopez-Lira et al., 2025), every cycle logs append-only forward paper calls and marks matured entries to market after <i>h</i> business days. Currently the ledger holds 2 abstaining entries for <code>T#9</code> (2026-12-21 and 2026-12-28, both |<i>z</i>| &lt; 0.50) and <b>0 ERC portfolio entries yet</b>—an active operational control awaiting prospective post-freeze accumulation, not yet a demonstrated alpha track record.</li>
  <li><b>Offline Software Verification Suite.</b> <code>tests/test_agentos.py</code> passes <b>72 of 72 deterministic offline tests</b> (zero LLM API calls), verifying DSL injection defenses, weekend-dated FRED preservation (<code>ICSA</code>/<code>DRTSCILM</code>), exact semi-annual par-bond convexity vs. finite differences, strict <i>h</i>+1 embargo and IS-only redundancy, contemporaneous daily/weekly HY beta alignment, borrow-adjusted sleeve consistency, funded coupon-carry TRACE backtests and pre-filing anchors, XBRL no-double-count and strict-FCF accounting, convergence-verified BSM-Merton residuals, fail-closed <code>UNKNOWN</code> foreign-IFRS and same-bond distress screening, two-pass direct-disclosure blocking, WAL multi-thread SHA-256 hash-chain integrity, RBAC anti-spoofing, 1W/1M funding deltas, <code>/api/spreads-analytics</code>, and rolling-cutoff perturbation checks. Automated software tests verify implementation correctness and are explicitly <i>distinct from independent institutional model validation</i>.</li>
</ol>

<h2>8. Retrospective Empirical Evaluation, Control Arm, and Sensitivity Analysis</h2>
<p>We evaluate all <b>105 distinct specifications</b> explored autonomously across <b>8 completed production runs</b> (December 7–27, 2026; 26 specs from Anthropic Claude, 79 specs from Google Gemini 3.1 Pro). <b>Holdout-Reuse Disclosure:</b> <code>T#9</code> was first promoted in Cycle 2 under a 70/30 split whose holdout included 2021–2026 (<code>OOS t = 3.20</code>); the fixed <code>2021-01-01</code> split, two-day OFR publication lag, and two-pass evaluator were introduced afterward, and all 105 specifications were then re-scored on the unified split. The holdout was therefore reused across development cycles, early trials may reflect leaked OOS feedback from Run <code>0c307aa939</code>, and 2021–2026 overlaps LLM pretraining windows; we accordingly classify this benchmark strictly as a <b>retrospective chronological evaluation</b> that can reject weak ideas but cannot certify forward alpha.</p>

<h3>8.1 Autonomous LLM Exploration vs. Random-DSL Null Control and Provider Comparison</h3>
<p>To construct a control arm, we sampled <b>500 random valid DSL specifications</b> uniformly across available features, targets, transforms, windows, horizons, and directions on the identical 294-series PIT panel. Figure 3 and Table 6 compare autonomous LLM exploration against the random-DSL control and break down Claude vs. Gemini behavior.</p>

<figure>
  <img src="__FIG2__" alt="Autonomous LLM vs Random-DSL null control and multiple-testing hurdles">
  <figcaption><b>Figure 3.</b> Retrospective empirical evaluation on 1954–2026 fixed-income data (2-business-day OFR lag, DV01-neutral 2s10s). <b>A:</b> Pass rates of autonomous LLM exploration (<i>N</i> = 105) vs. 500 Random Valid DSL controls across naive, Final-<i>N</i> Bonferroni, online &alpha;-spending FWER, all 7 engineering gates, and deployable (HAC &amp; DSR) criteria. <b>B:</b> Multiple-testing hurdle trajectories (<i>k</i> = 1&hellip;105) with Claude (<i>n</i> = 26) vs. Gemini 3.1 Pro (<i>n</i> = 72 valid) trials.</figcaption>
</figure>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 6.</b> Retrospective evaluation funnel across 105 autonomous LLM specs vs. 500 Random Valid DSL controls, with Claude vs. Gemini breakdown (2d OFR lag, fixed <code>2021-01-01</code> split).</div>
  <table>
    <thead>
      <tr>
        <th>Evaluation Stage / Criterion</th>
        <th class="num-col">All LLM (<i>N</i>=105)</th>
        <th class="num-col">Claude (<i>n</i>=26)</th>
        <th class="num-col">Gemini 3.1 (<i>n</i>=79)</th>
        <th class="num-col">Random DSL (<i>M</i>=500)</th>
        <th class="num-col">LLM / Null</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Valid IS history (<i>n</i><sub>IS</sub> &ge; 20)</td><td class="num-col">98 (93.3%)</td><td class="num-col">26 (100.0%)</td><td class="num-col">72 (91.1%)</td><td class="num-col">342 (68.4%)</td><td class="num-col">1.4&times;</td></tr>
      <tr><td>Naive two-sided (|<i>t</i><sub>IS</sub>| &ge; 2.00)</td><td class="num-col">24 (22.9%)</td><td class="num-col">7 (26.9%)</td><td class="num-col">17 (21.5%)</td><td class="num-col">22 (4.4%)</td><td class="num-col">5.2&times;</td></tr>
      <tr class="hl-row"><td><b>Naive signed (<i>t</i><sub>IS</sub> &ge; 2.00, hypothesized dir.)</b></td><td class="num-col"><b>21 (20.0%)</b></td><td class="num-col"><b>7 (26.9%)</b></td><td class="num-col"><b>14 (17.7%)</b></td><td class="num-col"><b>9 (1.8%)</b></td><td class="num-col"><b>11.1&times;</b></td></tr>
      <tr><td>Running Bonferroni (<i>t</i> &ge; <i>z</i><sub>1&minus;0.05/2<i>k</i></sub>, seq. unadj.)</td><td class="num-col">6 (5.7%)</td><td class="num-col">4 (15.4%)</td><td class="num-col">2 (2.5%)</td><td class="num-col">—</td><td class="num-col">—</td></tr>
      <tr><td><b>Final-<i>N</i> Bonferroni (<i>N</i>=105, <i>t</i> &ge; 3.49)</b></td><td class="num-col"><b>4 (3.8%)</b></td><td class="num-col"><b>2 (7.7%)</b></td><td class="num-col"><b>2 (2.5%)</b></td><td class="num-col"><b>1 (0.2%)</b></td><td class="num-col"><b>19.0&times;</b></td></tr>
      <tr><td><b>Online &alpha;-Spending FWER (&le; 5%)</b></td><td class="num-col"><b>2 (1.9%)</b></td><td class="num-col"><b>2 (7.7%)</b></td><td class="num-col"><b>0 (0.0%)</b></td><td class="num-col"><b>0 (0.0%)</b></td><td class="num-col">—</td></tr>
      <tr><td>All 7 Gates (Legacy Gate 5: gross <i>t</i><sub>OOS</sub> &ge; 1.50)</td><td class="num-col">1 (0.95%)*</td><td class="num-col">0 (0.0%)</td><td class="num-col">1 (1.3%)*</td><td class="num-col">0 (0.0%)</td><td class="num-col">—</td></tr>
      <tr class="hl-row"><td><b>All 7 Current Gates (Table 4: HAC <i>t</i> &ge; 1.50)</b></td><td class="num-col ok"><b>0 (0.0%)</b></td><td class="num-col"><b>0 (0.0%)</b></td><td class="num-col"><b>0 (0.0%)</b></td><td class="num-col"><b>0 (0.0%)</b></td><td class="num-col">—</td></tr>
      <tr><td>Deployable (7 Gates + HAC <i>t</i> &ge; 1.96 + DSR &ge; 0.95)</td><td class="num-col ok"><b>0 (0.0%)</b></td><td class="num-col">0 (0.0%)</td><td class="num-col">0 (0.0%)</td><td class="num-col">0 (0.0%)</td><td class="num-col">—</td></tr>
    </tbody>
  </table>
  <div class="tbl-note">*<code>T#105</code> cleared only the legacy gross-IC Gate 5 benchmark (<i>t</i><sub>OOS</sub> = 1.94) and fails current Gate 5 (MTM <i>t</i><sub>HAC</sub> = 0.26 vs. 1.50), DSR (0.010), 1.5&times; TC (&minus;0.08), &alpha;-spending (4.69), and liquid credit ETFs/CDX. Conditional on valid IS history (98 LLM vs. 342 Random), naive enrichment is <b>8.1&times;</b> signed (21.4% vs. 2.6%) and <b>3.8&times;</b> two-sided (24.5% vs. 6.4%); pretraining memorization may contribute to this enrichment. At <i>M</i>=500 Bonferroni hurdle (<i>t</i> &ge; 3.89), Random DSL yields 0/500 survivors.</div>
</div>

<div class="callout">
  <div class="callout-hdr">Central Empirical Finding: Substantial In-Sample Enrichment, Yet 105 &rarr; 0 Under Current Gates</div>
  <div class="callout-body">Frontier LLMs are <i>not</i> random searchers: autonomous exploration surfaces signed in-sample <i>t</i> &ge; 2.0 hits at <b>20.0%</b> overall (11.1&times; the 1.8% Random-DSL rate, or <b>8.1&times;</b> signed / <b>3.8&times;</b> two-sided among valid-history specs; note that parametric pretraining memorization may explain part of this enrichment), with Claude concentrating more tightly (26.9% hit rate, median IS <i>t</i> = 0.94 across 21 families) and Gemini 3.1 Pro searching more broadly (17.7% hit rate across 39 families and 15 targets). Yet once Final-<i>N</i> Bonferroni deflation, retrospective 2021–2026 OOS validation, fixed-income transaction costs, and current Gate 5 (HAC <i>t</i> &ge; 1.50) are applied, <b>zero of 105 specifications pass all seven binding gates</b>. Starting from the legacy gross-IC 7-gate baseline (1 survivor, <code>T#105</code>), dropping Bonferroni increases survivors to 2 and dropping OOS statistical gates increases survivors to 3.</div>
</div>

<h3>8.2 Why the Legacy Gross-IC Survivor (<code>T#105</code>) Fails Current Gates and Deployment</h3>
<p>Table 7 audits the four formally submitted trials plus both Final-<i>N</i> Bonferroni <code>OFR_FSI_CREDIT</code> candidates (<code>T#104</code>, <code>T#105</code>) under the hardened engine (2d OFR lag, DV01-neutral <code>T10Y2Y</code>). While <code>T#105</code> cleared the legacy gross-IC Gate 5 benchmark (IS <i>t</i> = 3.90, WF <i>t</i> = 4.66, OOS <i>t</i> = 1.94, net SR = +0.09), it <b>fails current binding Gate 5 (<code>oos_hac_t_above_1.5</code>)</b> and fails four independent deployment checks:</p>
<ol>
  <li><b>Weak net-return inference:</b> Tranched and daily MTM net Sharpe is only +0.11 with Newey–West <b>daily MTM HAC <i>t</i> = 0.26</b> (failing current Gate 5 at 1.50) and <b>OOS DSR = 0.010</b> (far below the ~1.7 net Sharpe required for DSR &ge; 0.95 at <i>N</i> = 105). Under a pure-noise null across 4 Final-<i>N</i> candidates, at least one clears <i>t</i><sub>OOS</sub> &ge; 1.50 roughly 24% of the time by chance.</li>
  <li><b>Fails sequential FWER control:</b> Under online &alpha;-spending (&alpha;<sub><i>k</i></sub> = 6&alpha;/&pi;<sup>2</sup><i>k</i><sup>2</sup>, two-sided hurdle <b><i>t</i> = 4.69</b> at <i>k</i> = 105), <code>T#105</code> fails in-sample deflation.</li>
  <li><b>Fragile to transaction-cost scaling:</b> Under 1.5&times; modeled transaction costs (Figure 4A), <code>T#105</code>'s tranched net Sharpe flips negative to <b>&minus;0.08</b> (and <b>&minus;0.26</b> at 2.0&times; TC).</li>
  <li><b>Untradable stale-index artifact:</b> <code>BAA10Y</code> is a Moody's seasoned Baa yield-index spread, not a tradable instrument, and slow-moving index quotes can create spurious 5-day serial predictability. Re-testing the exact <code>T#105</code> signal (2d OFR lag, <i>h</i> = 5) on liquid tradable credit targets fails completely: <code>ETF_IG_XS_UST</code> (IS <i>t</i> = 1.46, OOS <i>t</i> = 0.92, HAC <i>t</i> = 0.78), <code>ETF_HY_XS_UST</code> (IS <i>t</i> = 0.44, OOS <i>t</i> = 0.58), and <code>CDX_IG_5Y</code> (IS <i>t</i> = 0.05, OOS <i>t</i> = &minus;0.83).</li>
</ol>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 7.</b> Hardened retrospective audit of submitted trials (<code>T#9</code>, <code>T#11</code>, <code>T#21</code>, <code>T#68</code>) and Final-<i>N</i> Bonferroni <code>OFR_FSI_CREDIT</code> candidates (<code>T#104</code>, <code>T#105</code>) with 2d OFR lag and DV01-neutral <code>T10Y2Y</code>.</div>
  <table>
    <thead>
      <tr>
        <th>Trial</th>
        <th>Specification (Feature &rarr; Target, <i>h</i>)</th>
        <th class="num-col">IS (<i>n</i>, yr)</th>
        <th class="num-col">IS <i>t</i></th>
        <th class="num-col">OOS <i>n</i></th>
        <th class="num-col">OOS <i>t</i></th>
        <th class="num-col">Gross SR</th>
        <th class="num-col">Net SR</th>
        <th class="num-col">Tr. SR</th>
        <th class="num-col">HAC <i>t</i></th>
        <th class="num-col">DSR</th>
        <th class="ctr">Phase Range</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>T#9</code>&dagger;</td><td><code>DGS2(chg,60)</code> &rarr; <code>DGS2</code>, 20d</td><td class="num-col">578 (1976)</td><td class="num-col">3.92</td><td class="num-col">78</td><td class="num-col">0.85</td><td class="num-col">+0.37</td><td class="num-col">+0.11</td><td class="num-col">+0.27</td><td class="num-col">+0.71</td><td class="num-col">0.012</td><td class="ctr">[+0.02, +0.84]</td></tr>
      <tr><td><code>T#11</code>&Dagger;</td><td><code>DGS2(chg,60)</code> &rarr; <code>T10Y2Y</code>, 20d</td><td class="num-col">578 (1976)</td><td class="num-col">3.93</td><td class="num-col">78</td><td class="num-col">1.22</td><td class="num-col">+0.31</td><td class="num-col bad">&minus;0.25</td><td class="num-col bad">&minus;0.04</td><td class="num-col bad">&minus;0.04</td><td class="num-col">0.001</td><td class="ctr">[&minus;0.30, +0.24]</td></tr>
      <tr><td><code>T#21</code></td><td><code>HY_FLOW(chgz,20)</code> &rarr; <code>BAA10Y</code>, 20d</td><td class="num-col">157 (2008)</td><td class="num-col">3.41</td><td class="num-col">78</td><td class="num-col bad">&minus;1.15</td><td class="num-col">&minus;0.04</td><td class="num-col bad">&minus;0.94</td><td class="num-col bad">&minus;1.10</td><td class="num-col bad">&minus;3.89</td><td class="num-col">0.000</td><td class="ctr">[&minus;1.56, &minus;0.43]</td></tr>
      <tr><td><code>T#68</code></td><td><code>OFR_CRD(lvlz,250)</code> &rarr; <code>BAA10Y</code>, 20d</td><td class="num-col">261 (2000)</td><td class="num-col">2.88</td><td class="num-col">78</td><td class="num-col bad">&minus;1.42</td><td class="num-col">&minus;0.13</td><td class="num-col bad">&minus;0.17</td><td class="num-col">+0.03</td><td class="num-col">+0.12</td><td class="num-col">0.001</td><td class="ctr">[&minus;0.26, +0.30]</td></tr>
      <tr><td><code>T#104</code></td><td><code>OFR_CRD(chgz,250)</code> &rarr; <code>BAA10Y</code>, 5d</td><td class="num-col">995 (2000)</td><td class="num-col">3.85</td><td class="num-col">312</td><td class="num-col">1.45</td><td class="num-col">+0.31</td><td class="num-col bad">&minus;0.10</td><td class="num-col bad">&minus;0.01</td><td class="num-col bad">&minus;0.03</td><td class="num-col">0.003</td><td class="ctr">—</td></tr>
      <tr class="hl-row"><td><b><code>T#105</code>*</b></td><td><code>OFR_CRD(chgz,250)</code> &rarr; <code>BAA10Y</code>, 5d</td><td class="num-col">995 (2000)</td><td class="num-col">3.90</td><td class="num-col">312</td><td class="num-col ok">1.94</td><td class="num-col">+0.57</td><td class="num-col">+0.09</td><td class="num-col">+0.11</td><td class="num-col">+0.26</td><td class="num-col">0.010</td><td class="ctr">—</td></tr>
    </tbody>
  </table>
  <div class="tbl-note">OOS window: <code>2021-01-01</code> to <code>2026-12-29</code>. HAC <i>t</i> reports non-overlapping daily MTM Newey–West HAC (<i>L</i>=5); DSR adjusts for <i>N</i>=105 trials. &dagger;Submitted pending human review; never approved for live deployment. &Dagger;Scored under DV01-neutral 2s10s carry+roll (<code>CR_DECAY_2S10S</code>) and leg-notional-weighted 9.0 bp TC. *Cleared legacy gross-IC Gate 5 benchmark only; fails current binding Gate 5 (MTM HAC <i>t</i> = 0.26 vs. 1.50), DSR, 1.5&times; TC, &alpha;-spending, and tradable credit ETFs/CDX.</div>
</div>

<h3>8.3 Transaction-Cost Sensitivity, Calendar Phase Dispersion, and OOS Power</h3>
<p>Figure 4 contrasts rates vs. credit transaction-cost sensitivity and quantifies calendar phase dispersion under the hardened engine (exact par convexity, DV01-neutral 2s10s carry+roll, and leg-notional-weighted 9.0 bp curve TC). Across 0&times; &rarr; 1.0&times; &rarr; 1.5&times; &rarr; 2.0&times; TC scaling, liquid Treasury trades (<code>T#9</code> 2Y UST: +0.32 &rarr; +0.27 &rarr; +0.24 &rarr; +0.22; <code>T#17</code> <code>DFF&rarr;2s10s</code>: +0.20 &rarr; +0.15 &rarr; +0.13 &rarr; +0.10; <code>T#11</code> <code>DGS2&rarr;2s10s</code>: +0.07 &rarr; &minus;0.04 &rarr; &minus;0.10 &rarr; &minus;0.15) exhibit markedly flatter cost slopes than cash credit spread strategies (<code>T#105</code>: +0.50 &rarr; +0.11 &rarr; &minus;0.08 &rarr; &minus;0.26; <code>T#68</code>: +0.27 &rarr; +0.03 &rarr; &minus;0.09 &rarr; &minus;0.20; <code>T#21</code>: &minus;0.19 &rarr; &minus;1.10 &rarr; &minus;1.54 &rarr; &minus;1.94). Varying default-drag multipliers (1.5&times;) has minor incremental impact on balanced long/short strategies relative to bid–ask turnover costs. Note also that gross-to-net changes combine both carry/financing and transaction costs.</p>
<p>Across all <i>h</i> = 20 starting calendar offsets of <code>iloc[::20]</code> (Figure 4B), single-phase OOS net Sharpe spans &Delta; = 0.82 on <code>T#9</code> ([+0.02, +0.84]), &Delta; = 0.41 on <code>T#17</code> ([&minus;0.08, +0.33]), &Delta; = 0.54 crossing zero on <code>T#11</code> ([&minus;0.30, +0.24]), &Delta; = 0.55 crossing zero on <code>T#68</code> ([&minus;0.26, +0.30]), and &Delta; = 1.13 on <code>T#21</code> ([&minus;1.56, &minus;0.43]).</p>
<p><b>Finite-Sample OOS Power Caveat.</b> Importantly, OOS attrition alone does not prove every rejected in-sample candidate was pure noise. A genuine signal with true IS <i>t</i> = 4.0 over 44 years (<i>n</i><sub>IS</sub> = 578, <i>h</i> = 20) yields a non-centrality parameter of only &lambda; = 4.0&radic;(78/578) = 1.47 over a 6-year fixed OOS window (<i>n</i><sub>OOS</sub> = 78), giving only <b>48.8% statistical power</b> to clear <i>t</i><sub>OOS</sub> &ge; 1.50 (41.5% at true IS <i>t</i> = 3.5). Over 20y IS / 6y OOS at <i>h</i> = 5 (<i>n</i><sub>OOS</sub> = 307), power rises to <b>74.8%</b> at true IS <i>t</i> = 4.0. Strict OOS gates deliberately accept elevated Type II error to suppress Type I false discoveries.</p>

<figure>
  <img src="__FIG3__" alt="Transaction-cost sensitivity curves and calendar phase dispersion">
  <figcaption><b>Figure 4.</b> <b>A:</b> Daily-tranched OOS net Sharpe sensitivity across 0.0&times;, 1.0&times; (base VIX-scaled), 1.5&times;, and 2.0&times; transaction costs for key rates and credit trials. <b>B:</b> Distribution of non-overlapping OOS net Sharpe across all <i>h</i> = 20 starting calendar offsets vs. the daily-tranched cohort mean (crimson diamond).</figcaption>
</figure>

<h3>8.4 Operational Telemetry (Distinct from Research Alpha)</h3>
<p>Across 8 production runs (4 Claude runs: 68–250 s, 15k–540k input tokens; 3 Gemini 3.1 Pro 5-agent pod runs: 782–1,028 s, 809k–859k input tokens; plus 1 re-evaluation run), <code>agency_report()</code> records <b>288 autonomous tool choices</b>, <b>110 in-sample explorations</b>, <b>26 memory/KG reads</b>, <b>7 Thompson allocator calls</b>, <b>2 post-rejection revisions</b>, <b>2/2 (100%) autonomous error recoveries</b>, and <b>0 refusals</b>. Clean operational execution and tool-error recovery validate <i>system reliability</i>, not investment alpha.</p>

<h2>9. Exploratory Multi-Signal Portfolio Extension and Dynamic FINRA TRACE Credit Studies</h2>
<p>Sections 1–8 establish our primary result: <b>0 of 105 standalone autonomous rules</b> clear the current seven binding promotion gates. In this section we document an <i>exploratory system extension</i>—combining multi-sleeve risk parity with daily FINRA TRACE credit-curve and refinancing analytics—explicitly framed as a frozen prototype for prospective forward tracking rather than certified out-of-sample alpha, because sleeve curation and duration-matched hedge design took place in 2026 after 2021–2026 market history was observable.</p>

<h3>9.1 Microstructure Split and Duration-Matched Credit ETF Design</h3>
<p>Stratifying the <b>21 long-history IS <i>t</i> &ge; 2.0 candidates</b> (selected strictly in-sample on 1976–2020) by instrument liquidity under our reconciled DV01-neutral carry+roll and leg-notional-weighted TC engine reveals a clear microstructure divergence:</p>
<ul>
  <li><b>Liquid Treasury Rates &amp; 2s10s Curve (<i>n</i> = 4: <code>T#9</code>, <code>T#11</code>, <code>T#17</code>, <code>T#90</code>):</b> <b>3 of 4 (75.0%)</b> remain positive on daily-tranched net Sharpe out-of-sample (2021–2026), averaging <b>+0.10 daily-tranched net Sharpe</b> (+0.25 mean OOS MTM HAC <i>t</i>: <code>T#9 +0.27</code>, <code>T#17 +0.15</code>, <code>T#90 +0.02</code>, <code>T#11 &minus;0.04</code> at 9.0 bp DV01-neutral TC).</li>
  <li><b>Illiquid Cash Corporate Credit Indices (<i>n</i> = 17: <code>BAA10Y</code>, <code>AAA10Y</code>):</b> Only <b>47.1%</b> are positive out-of-sample, averaging <b>&minus;0.15 OOS net Sharpe</b> (&minus;0.68 mean MTM HAC <i>t</i>) as 18–60 bp VIX-scaled bid–ask costs and default drag erase short-horizon predictability.</li>
</ul>
<p>Scoring <code>T10Y2Y</code> with DV01-neutral carry+roll (<code>CR_DECAY_2S10S</code>), zeroed multi-leg parallel convexity, and leg-notional-weighted TC (9.0 bp on <code>T10Y2Y</code>; 8.5–11.0 bp on boxes) yields &minus;0.01 OOS MTM Sharpe on standalone <code>T#11</code> (Table 7). In parallel, constructing <b>self-financing modified-duration-matched credit ETF hedges</b> analytically from fund durations (zero OLS return fitting: <code>HYG &minus; 0.29&middot;IEF &minus; 0.71&middot;SHY</code>, <code>LQD &minus; 0.90&middot;IEF &minus; 0.10&middot;TLT</code>, <code>1.59&middot;SJNK_XS &minus; HYG_XS</code>, <code>2.03&middot;VCIT_XS &minus; VCLT_XS</code>, <code>ANGL &minus; HYG &minus; 0.30&middot;(IEF&minus;SHY)</code>, and <code>ETF_LOAN_XS_CASH = BKLN &minus; DFF</code>) expands the live tradable universe to <b>21 liquid instruments</b> (<code>tradable_only=True</code>). Because the 6-sleeve credit catalog and hedge ratios were specified in 2026 on public ETF feeds, all Section 9 backtests are treated strictly as retrospective exploratory diagnostics.</p>

<h3>9.2 Exploratory Expanding-Window Multi-Desk ERC Portfolio (Frozen Below Deployable Threshold)</h3>
<p><code>agentos/portfolio.py</code> (<code>GET /api/portfolio</code>, <code>python3 -m agentos portfolio</code>) constructs an expanding-window Equal Risk Contribution (ERC) composite over exact 1-day MTM daily-tranched returns, separating <i>tactical walk-forward sleeves</i> (selected strictly in-sample on 5-fold WF pooled <i>t</i> &ge; 1.50, &ge;60% positive folds, IS HAC <i>t</i> &ge; 1.75—note that <code>T#9</code> enters via its IS HAC <i>t</i> = 2.27 rather than OOS Gate 5, where its OOS MTM HAC is 0.71) from <i>structural carry/roll-down premia</i> (screened gross of borrow at IS Sharpe &ge; 0.35, IS HAC &ge; 1.00, split-half IS stability &ge; 0.20). <b>Borrow-Cutoff &amp; Memo-Inclusion Disclosure:</b> Because sleeve eligibility was screened before deducting short-ETF borrow fees, all three short credit-ETF sleeves fall below the 0.35 IS Sharpe cutoff once 50 bp/yr borrow is applied—<code>SJNK&minus;HYG</code> drops from 0.43 to <b>0.29 IS</b> (+0.59 OOS), <code>VCIT&minus;VCLT</code> from 0.38 to <b>0.28 IS</b> (+0.23 OOS), and <code>ANGL&minus;HYG</code> from 0.40 to <b>0.34 IS</b> (&minus;0.11 OOS; Figure 6A). Moreover, <code>ANGL&minus;HYG</code> remains queued inside the frozen IS-selected ERC memo set despite its negative borrow-adjusted OOS Sharpe because ERC sleeve membership is fixed strictly in-sample without OOS pruning, whereas single-name <code>HPP</code> (&minus;0.03 funded TRACE SR) is excluded by a separate provisional single-name diagnostic. All parameter estimation stops at <code>2020-12-30</code>, weights re-estimate monthly via PSD-projected expanding ERC with 60d vol targeting (shifted 2 bdays), and <code>live_blotter</code> nets all legs into a <b>key-rate DV01 + CS01 ladder</b>.</p>
<p><b>Rolling-Cutoff Code Perturbation Check, Contemporaneous Credit Beta &amp; Full-Universe DSR.</b> Perturbing post-cutoff data (<i>x</i> &rarr; 0.5<i>x</i> + 3.0) across three rolling cutoffs (<code>2019-01-01</code>, <code>2021-01-01</code>, <code>2023-01-01</code>) yields exact <b>0.0 float-bit drift</b> on all pre-cutoff signals, weights, and returns (verifying code-level causality, <i>not</i> absence of human hindsight in 2026 sleeve selection). Leading with realistic <b>50 bp/yr short-ETF borrow fees in the base case</b> across all three short-ETF sleeves (36.8% combined ERC weight), the 7-sleeve book achieves <b>+0.53 OOS Sharpe</b> (HAC <i>t</i> = +1.33, Probabilistic Sharpe Ratio <b>PSR = 0.903</b>, deduplicated full-universe <b>DSR<sub>139</sub> = 0.099</b> across all <i>N</i> = 139 distinct specs in the trial registry plus canonical catalog; gross of borrow: +0.67 SR, HAC +1.67, PSR 0.947, DSR<sub>139</sub> = 0.171). <b>By our own Section 8 deployable criteria (HAC <i>t</i> &ge; 1.96 and DSR &ge; 0.95), this exploratory portfolio does not qualify as statistically validated</b>—its rules are frozen as of <code>2026-12-31</code> in the public repository (<code>https://github.com/xyzQ2/fixed-income-agentic-os</code>; <code>signal_ledger</code> currently holds 2 <code>T#9</code> abstaining entries and <b>0 ERC entries yet</b>). The common IS window where all 7 sleeves exist simultaneously (<code>2012-07-05</code> to <code>2020-12-30</code>, 2,215 days) prints <b>+0.59 IS Sharpe</b> (HAC <i>t</i> = +1.62, +1.41%/yr, 2.40% vol, &minus;836 bp MDD) vs. +0.73 across the full rates-dominated 1976–2020 window. Measuring credit exposure contemporaneously against forward 1-day <code>ETF_HY_XS_UST</code> returns shows <b>moderate positive HY credit beta at both daily (&beta; = 0.108, &rho; = +0.260) and weekly (&beta; = 0.177, &rho; = +0.425, <i>n</i> = 314 weeks) frequencies</b>, reflecting net long high-yield and leveraged-loan carry.</p>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 8.</b> Exploratory expanding-window 7-sleeve ERC performance (leading with 50 bp/yr short-ETF borrow fees and leg-notional-weighted multi-leg TC), common-window IS, execution-delay check, and deduplicated full-universe DSR<sub>139</sub> (<i>N</i> = 139 distinct candidates).</div>
  <table>
    <thead>
      <tr>
        <th>Portfolio / Stress Scenario</th>
        <th class="num-col">Sleeves</th>
        <th class="num-col">IS SR (Common / Full)</th>
        <th class="num-col">OOS SR (6y)</th>
        <th class="num-col">OOS HAC <i>t</i></th>
        <th class="num-col">PSR / DSR<sub>139</sub></th>
        <th class="num-col">OOS Ret / Vol</th>
        <th class="num-col">OOS MDD</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hl-row"><td><b>7-Sleeve ERC Base (1.0&times; TC + 50 bp/yr Borrow)</b>*</td><td class="num-col">7</td><td class="num-col">+0.59 / +0.73</td><td class="num-col ok"><b>+0.53</b></td><td class="num-col">+1.33</td><td class="num-col">0.903 / 0.099</td><td class="num-col">+1.37% / 2.57%</td><td class="num-col ok">&minus;382 bp</td></tr>
      <tr><td>Reference: <b>Gross of Short-ETF Borrow (0 bp)</b></td><td class="num-col">7</td><td class="num-col">+0.63 / +0.76</td><td class="num-col ok">+0.67</td><td class="num-col">+1.67</td><td class="num-col">0.947 / 0.171</td><td class="num-col">+1.72% / 2.57%</td><td class="num-col">&minus;381 bp</td></tr>
      <tr><td>Adversarial: <b>+1 Extra BDay Delay (<i>t</i>+2) + 50 bp Borrow</b></td><td class="num-col">7</td><td class="num-col">—</td><td class="num-col ok">+0.52</td><td class="num-col">+1.30</td><td class="num-col">0.897 / 0.094</td><td class="num-col">+1.34% / 2.57%</td><td class="num-col">&minus;392 bp</td></tr>
      <tr><td>Adversarial: <b>1.5&times; TC + 50 bp/yr Borrow</b></td><td class="num-col">7</td><td class="num-col">—</td><td class="num-col ok">+0.50</td><td class="num-col">+1.25</td><td class="num-col">0.888 / 0.085</td><td class="num-col">+1.28% / 2.57%</td><td class="num-col">&minus;385 bp</td></tr>
      <tr><td>Adversarial: <b>2.0&times; TC + 50 bp/yr Borrow</b></td><td class="num-col">7</td><td class="num-col">—</td><td class="num-col ok">+0.46</td><td class="num-col">+1.16</td><td class="num-col">0.871 / 0.072</td><td class="num-col">+1.19% / 2.57%</td><td class="num-col">&minus;388 bp</td></tr>
      <tr><td>Adversarial: <b>1.0&times; TC + 75 bp/yr Borrow</b></td><td class="num-col">7</td><td class="num-col">—</td><td class="num-col ok">+0.47</td><td class="num-col">+1.16</td><td class="num-col">0.872 / 0.073</td><td class="num-col">+1.20% / 2.57%</td><td class="num-col">&minus;383 bp</td></tr>
      <tr><td>Tactical Rates/Curve Only (no structural carry/ETF)</td><td class="num-col">2</td><td class="num-col">— / +0.65</td><td class="num-col warn">+0.27</td><td class="num-col">+0.71</td><td class="num-col">0.750 / 0.026</td><td class="num-col">+0.96% / 3.49%</td><td class="num-col">&minus;637 bp</td></tr>
      <tr><td>Legacy Gross-IC Solo Survivor (<code>T#105</code>, <code>BAA10Y</code>)</td><td class="num-col">1</td><td class="num-col">— / +0.38</td><td class="num-col bad">+0.11</td><td class="num-col">+0.26</td><td class="num-col">0.608 / 0.010</td><td class="num-col">&minus;0.26 SR at 2&times; TC</td><td class="num-col">—</td></tr>
    </tbody>
  </table>
  <div class="tbl-note">*Base case deducts 50 bp/yr short-ETF borrow (<code>50/252</code> bp/day per active short credit-ETF exposure) from all three short-ETF sleeves (36.8% combined ERC weight: short <code>HYG</code> and <code>VCLT</code>); note those three sleeves fall below the 0.35 gross IS screen after borrow (0.29, 0.28, 0.34). Common IS window: <code>2012-07-05</code>–<code>2020-12-30</code> (all 7 sleeves active; HAC <i>t</i> = +1.62). Contemporaneous OOS HY beta vs. forward <code>ETF_HY_XS_UST</code>: &beta; = 0.108 (&rho; = +0.260) daily, &beta; = 0.177 (&rho; = +0.425, <i>n</i> = 314) weekly. PSR is unadjusted (<i>N</i> = 1); DSR<sub>139</sub> adjusts across all <i>N</i> = 139 distinct screened candidates (105 DB trials + 34 unique catalog specs). Frozen <code>2026-12-31</code> at <code>github.com/xyzQ2/fixed-income-agentic-os</code> (0 ERC ledger entries yet); HAC <i>t</i> = 1.33 &lt; 1.96 and DSR<sub>139</sub> = 0.099 &lt; 0.95.</div>
</div>

<figure>
  <img src="__FIG5__" alt="Exploratory 7-sleeve ERC borrow-adjusted OOS equity curve and PIT macro regime attribution">
  <figcaption><b>Figure 5.</b> <b>A:</b> Exact daily MTM OOS cumulative net return (2021–2026) comparing the 7-Sleeve ERC Base (1&times; TC + 50 bp/yr short-ETF borrow: +0.53 SR / &minus;382 bp MDD), Gross of Borrow (+0.67), +1 BDay Delay + 50 bp Borrow (+0.52), 2&times; TC + 50 bp Borrow (+0.46), and Tactical Rates Only (+0.27). <b>B:</b> PIT macro regime attribution (50 bp borrow base): volatility regimes span <b>1990–2026</b> (37 years; pre-1990 tagged <code>unknown</code>), while curve regimes span <b>1976–2026</b> (50 years).</figcaption>
</figure>

<h3>9.3 PIT Macro Regime Attribution and Distressed-Gated Live Credit Sleeve</h3>
<p><code>research.detect_regimes()</code> classifies every trading day strictly point-in-time across monetary policy cycle, curve slope (1976–2026, 50 years), and volatility stress (1990–2026, 37 years, using lagged <code>VIXCLS</code> &amp; 2d-lagged <code>OFR_FSI</code>; pre-1990 observations are explicitly tagged <code>unknown</code> and excluded from volatility attribution). Under the 50 bp/yr borrow-adjusted base case (Figure 5B), the exploratory ERC book stays positive across all three volatility states in OOS (calm +0.20, elevated +0.98, crisis +0.81) and both steep (+0.99) and inverted (+0.85) curves (flat &minus;0.22), with live net key-rate DV01 netting opposing legs (<code>1Y +27.7%</code>, <code>2Y &minus;21.7%</code>, <code>3Y &minus;27.7%</code>, <code>5Y &minus;27.7%</code>, <code>10Y +43.7%</code>; <code>IG_BELLY +20.1% / IG_LONG &minus;20.1%</code>; <code>HY_FRONT +22.1% / HY_BROAD &minus;35.1%</code>; <code>FA +13.0%</code>; <code>LOAN +13.5%</code>).</p>
<p><b>Live Cross-Sectional Credit Sleeve (Prospective Tracking Only).</b> <code>live_credit_sleeve()</code> pairs BSM-Merton cross-sectional <code>spread_per_dd</code> ranking and <code>HYG</code> curve RV with hardened <code>value_trap_audit()</code> gating. Market-implied credit distress (<code>avg_sp &ge; 1,000 bp</code>, or <code>price &lt; 70 AND spread &ge; 500 bp</code> on the same bond—avoiding false positives on low-coupon 30Y IG bonds like <code>PCG</code> or <code>CXT</code>) escalates distressed names such as <code>XRX</code> and <code>IHRT</code> to <code>HIGH</code> trap risk.</p>

<h3>9.4 Preliminary Credit Desk Prototype: Funded FINRA TRACE Curves and TMT Refinancing Study</h3>
<p>To test single-name credit-curve and refinancing mechanics directly on end-of-day corporate bond prints, <code>agentos/trace_pricing.py</code> (disk-cached under <code>data/snapshots/sandbase_trace/</code>) ingests <b>91,028 end-of-day FINRA TRACE corporate bond closes</b> via the SandBase API (<b>89,255 daily matched-maturity G-spreads</b> across 83 CUSIPs, <code>2021-01-04</code> to <code>2026-12-30</code>, including matured 2022–2026 bonds, plus 6 FINRA bond-detail verifications) alongside <b>546,722 SEC N-PORT rows (76 month-ends)</b>. All results in this subsection are explicitly <i>preliminary exploratory diagnostics</i> subject to the issuer-selection, financing, cost, and multiple-testing caveats documented below:</p>
<ol>
  <li><b>Preliminary Dynamically Tenor-Rolled, Self-Financing FINRA TRACE Curve Prototype (Fails Realistic HY Costs &amp; DSR):</b> Static bond pairs suffer from tenor drift and bond-level survivorship bias. As an initial mitigation, <code>trace_dynamic_tenor_rolled_curve_backtest()</code> dynamically rolls front ([0.75y, 4.0y]) and back ([4.5y, 10.0y], gap &ge; 1.5y) bonds monthly across five high-yield ladders (33 CUSIPs across <code>CHTR</code>, <code>SIRI</code>, <code>IRM</code>, <code>OUT</code>, and distressed/LME <code>LUMN</code>, <code>2021-02</code>–<code>2026-12</code>, <b>1,434 trading days</b> preserving continuous month-boundary returns on unrolled pairs, 28 executed rolls) using dynamic CS01 weights. Each leg earns exact contractual coupon current yield <code>(coupon / P<sub>prev</sub>) &middot; (&Delta;t / 365)</code> minus lagged overnight <code>SOFR</code>/<code>DFF</code> financing—eliminating both YTM pull-to-par double-counting and unfunded net-long cash interest. <i>Key methodological disclosures:</i> (a) <b>Issuer survivorship remains:</b> this 5-issuer sample is not drawn from the complete November-2020 N-PORT HY universe and includes no Chapter 11 bankrupt issuer. (b) <b>Early calls &amp; new issuance (<code>SIRI</code> audit):</b> after <code>SIRI</code>'s 2022 note (<code>82967NAY4</code>) was called in August 2021, the strategy sat in <b>cash for 12 months</b> (<code>2021-09</code>–<code>2022-08</code>) until <code>SIRI</code>'s August-2021-issued 2026 note (<code>82967NBL1</code>) aged into &le;4.0y in September 2022 (zero redeemed or stale bonds; 2–3 post-2020 new issues enter PIT across <code>CHTR</code>, <code>SIRI</code>, and <code>OUT</code>). (c) <b>Bid–ask bounce &amp; horizon checks:</b> daily basket returns exhibit negative lag-1 autocorrelation (<b>AC(1) = &minus;0.328</b>, typical of TRACE bid–ask bounce), lifting HAC(<i>L</i>=5) <i>t</i> = +1.62 above simple daily <i>t</i> = +1.01; at optimistic 40 bp dealer roll TC, weekly returns print SR +0.67 (<i>t</i> = +1.62) and monthly returns print SR +0.82 (<i>t</i> = +1.99). (d) <b>Negative net returns under Section 6.3 HY cash costs &amp; DSR failure:</b> even at 40 bp TC, self-financing return is modest at +1.08%/yr (+0.42 daily SR, daily DSR = 0.045; +0.23 SR / &minus;374 bp MDD with +50 bp borrow; unfiltered incl. LME <code>LUMN</code>: +0.38 daily SR, &minus;425 bp MDD). Applying our Section 6.3 institutional HY cash round-trip price cost of <b>149 bp</b> (45 spread bp &times; 3.32y) turns the basket <b>negative at &minus;0.14%/yr (&minus;0.05 daily SR, weekly SR &minus;0.07, monthly SR &minus;0.08 / <i>t</i> = &minus;0.20, daily DSR = 0.002, &minus;546 bp MDD)</b>—and <b>&minus;0.24 daily SR (&minus;718 bp MDD)</b> with 50 bp/yr borrow (Figure 6C, Table 9A).</li>
  <li><b>TMT Refinancing Event Studies (Null / Non-Significant Result Across Overlapping Panels):</b> Using strictly pre-filing anchors (<code>[-10, 0]</code>) and full 2018–2026 PIT XBRL CapEx-deducted FCF across <b><i>n</i> = 131 daily FINRA TRACE TMT 8-K refinancings</b> (83-CUSIP panel; Figure 6B, Table 9A), Positive-FCF Leveraged TMT (<i>n</i> = 73 with 60d) shows +11.8 bp pre-20d widening and &minus;1.2 bp +60d G-spread change (50.7% tightened) vs. +24.7 bp widening for Negative-FCF TMT (<i>n</i> = 24)—a <b>&minus;25.9 bp contrast that is <i>not statistically significant</i></b> (Welch <b><i>t</i> = &minus;0.90, <i>p</i> = 0.374</b>; Mann–Whitney <i>p</i> = 0.799). Overlapping coupon-adjusted N-PORT (<i>n</i> = 127, <i>p</i> = 0.837 pts / <i>p</i> = 0.685 ex-HYG) and 8-K equity (<i>n</i> = 157, <i>p</i> = 0.476) panels are likewise non-significant. We classify PIT cash-flow screening strictly as a directional risk filter.</li>
  <li><b>Provisional Single-Name Curves &amp; Unified PM Trade Memos (<code>agentos/recommendations.py</code>):</b> Across 1,284 performing pari-passu curves (computed with exact representative-CUSIP durations and front-leg roll-down cancellation normalized per $1 gross notional), <code>recommendations.py</code> applies a provisional static-pair funded TRACE diagnostic—blocking <code>HPP</code> 1s3s (&minus;0.03 funded TRACE SR) into <code>blocked_by_trace_backtest</code>—and queues <b>9 deduplicated <code>pending_approval</code> exploratory memos</b> across four archetypes (Table 9B; surfaced on the Web UI Overview tab for named PM review, noting that <code>SVC</code> and <code>RITM</code> lack historical TRACE coverage and all Section 9 memos remain exploratory/prospective only).</li>
</ol>

<figure>
  <img src="__FIG6__" alt="Borrow-Adjusted 7-Sleeve ERC, Non-Significant TRACE TMT Refinancing Cycle, and Funded TRACE TC Stress">
  <figcaption><b>Figure 6.</b> Exploratory credit-desk diagnostics on end-of-day FINRA TRACE (91,028 closes, 2021–2026). <b>A:</b> Exploratory 7-sleeve ERC IS vs. OOS Sharpe <b>net of 50 bp/yr short-ETF borrow</b> on the three short credit ETF sleeves (dashed gold line marks the 0.35 gross IS screen; *<code>SJNK-HYG</code> 0.29 IS / +0.59 OOS, <code>VCIT-VCLT</code> 0.28 / +0.23, <code>ANGL-HYG</code> 0.34 / &minus;0.11; composite +0.53 SR). <b>B:</b> Daily FINRA TRACE TMT refinancing G-spread changes (<i>n</i> = 131, strictly pre-filing <code>[-10, 0]</code> anchors; &minus;25.9 bp 60d contrast, Welch <i>p</i> = 0.374, <i>not statistically significant</i>). <b>C:</b> Preliminary 5-issuer funded coupon-carry TRACE steepener TC &amp; borrow stress (1,434 days, AC1 = &minus;0.328) from 40 bp roll TC (+0.42 daily / +0.67 weekly) turning negative at Section 6.3 149 bp HY cash TC (&minus;0.05 / &minus;0.07) and +50 bp borrow (&minus;0.24 / &minus;0.26).</figcaption>
</figure>

<div class="tbl-wrap">
  <div class="tbl-cap"><b>Table 9.</b> Preliminary credit-desk TRACE diagnostics and exploratory queued memos: (A) Funded coupon-carry dynamic tenor-rolled FINRA TRACE TC/borrow stress (5 HY ladders, 2021–2026) and non-significant TMT refinancing event studies; (B) Deduplicated RBAC-gated exploratory PM Trade Memos (borrow-adjusted ETF Sharpes; provisional funded TRACE filter).</div>
  <table>
    <thead>
      <tr>
        <th style="width:28%;">A. Preliminary FINRA TRACE Credit Studies</th>
        <th>Scope / Cost Assumption</th>
        <th class="num-col">Ann. Ret / Daily SR</th>
        <th class="num-col">Weekly / Monthly SR</th>
        <th class="num-col">Simple <i>t</i> / HAC(5)</th>
        <th class="num-col">Daily DSR / MDD (or <i>p</i>)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><b>Dynamic TRACE Basket (40 bp TC, SOFR funded)</b></td><td>5 HY ladders (PIT-gated), 28 rolls, 1,434d</td><td class="num-col">+1.08% / +0.42</td><td class="num-col">+0.67 / +0.82 (<i>t</i>=+1.99)</td><td class="num-col">+1.01 / +1.62</td><td class="num-col">0.045 / &minus;285 bp</td></tr>
      <tr><td>Dynamic TRACE Basket (40 bp TC + 50 bp bor.)</td><td>5 HY ladders (PIT-gated), +50 bp/yr borrow</td><td class="num-col">+0.58% / +0.23</td><td class="num-col">+0.37 / +0.45</td><td class="num-col">+0.54 / +0.87</td><td class="num-col">0.015 / &minus;374 bp</td></tr>
      <tr class="hl-row"><td><b>Dynamic TRACE Basket (149 bp &sect;6.3 HY TC)</b></td><td>5 HY ladders at &sect;6.3 149 bp cash round-trip</td><td class="num-col bad">&minus;0.14% / &minus;0.05</td><td class="num-col bad">&minus;0.07 / &minus;0.08 (<i>t</i>=&minus;0.20)</td><td class="num-col bad">&minus;0.12 / &minus;0.18</td><td class="num-col bad">0.002 / &minus;546 bp</td></tr>
      <tr><td>Dynamic TRACE Basket (149 bp TC + 50 bp bor.)</td><td>&sect;6.3 149 bp HY TC + 50 bp/yr short borrow</td><td class="num-col bad">&minus;0.64% / &minus;0.24</td><td class="num-col bad">&minus;0.26 / &minus;0.37</td><td class="num-col bad">&minus;0.56 / &minus;0.84</td><td class="num-col bad">0.0005 / &minus;718 bp</td></tr>
      <tr><td>FINRA TRACE TMT Refi G-Spread (n.s.)</td><td>+60d Pos-FCF (<i>n</i>=73) vs. Neg-FCF (<i>n</i>=24)</td><td class="num-col">&minus;1.2 vs. +24.7 bp</td><td class="num-col">&minus;25.9 bp diff (n.s.)</td><td class="num-col">Welch &minus;0.90</td><td class="num-col"><i>p</i>=0.374 (MW 0.799)</td></tr>
      <tr><td>SEC N-PORT / 8-K TMT Refi (overlapping, n.s.)</td><td>+1q N-PORT (<i>n</i>=127) / +60d Eq. (<i>n</i>=157)</td><td class="num-col">&minus;0.52 pts / +0.82%</td><td class="num-col">Shared issuers</td><td class="num-col">&minus;0.21 / +0.72</td><td class="num-col"><i>p</i>=0.837 / <i>p</i>=0.476</td></tr>
    </tbody>
  </table>
  <table style="margin-top:5pt;">
    <thead>
      <tr>
        <th style="width:20%;">B. Queued PM Memo Archetype</th>
        <th>Representative Trade / Legs</th>
        <th class="num-col">Borrow-Adj. Metric</th>
        <th class="ctr">Risk / FINRA Detail</th>
        <th class="ctr">Status</th>
      </tr>
    </thead>
    <tbody>
      <tr class="hl-row"><td><b><code>MACRO_RATES_BOX_ERC</code> (1)</b></td><td>7-Sleeve Net-DV01 Rebalance (<code>1Y +28%, 2Y &minus;22%, 5Y &minus;28%, 10Y +44%</code>)</td><td class="num-col">+0.53 SR (50bp bor.)</td><td class="ctr">&beta;<sub>HY</sub>=0.108d / 0.177w</td><td class="ctr warn">Exploratory / Frozen</td></tr>
      <tr><td><b><code>CREDIT_ETF_CURVE</code> (4)</b></td><td><code>1.59&middot;SJNK_XS&minus;HYG_XS</code>; <code>2.03&middot;VCIT_XS&minus;VCLT_XS</code>; <code>BKLN&minus;DFF</code>; <code>ANGL&minus;HYG</code></td><td class="num-col">+0.59 / +0.23 / +0.42 / &minus;0.11</td><td class="ctr">50bp borrow on shorts</td><td class="ctr warn">Exploratory / Frozen</td></tr>
      <tr><td><b><code>SINGLE_NAME_CURVE</code> (3)</b></td><td><code>LGIH</code> 2s5s (<code>B/B2</code>); <code>SVC</code> 1s3s &amp; <code>RITM</code> 1s3s (no TRACE hist.)</td><td class="num-col">+106–161 bp/yr gross</td><td class="ctr">LOW trap; static filter*</td><td class="ctr warn">Exploratory / Provisional</td></tr>
      <tr><td><b><code>TMT_REFI_RV_PAIR</code> (1)</b></td><td>Long <code>DLX</code> (<code>B-/B3</code>, +48.8 bp cheap vs. TMT peers, FCF +$214M) vs. <code>LUMN</code>/HYG</td><td class="num-col">+48.8 bp cheap</td><td class="ctr">LOW/MOD vs HIGH</td><td class="ctr warn">Prospective / Unbacktested</td></tr>
    </tbody>
  </table>
  <div class="tbl-note">All 9 queued memos reside in <code>trade_memos</code> as <code>pending_approval</code> for RBAC human PM sign-off (zero order authority) and are strictly exploratory/prospective. *The <code>HPP</code> 1s3s exclusion (&minus;0.03 funded TRACE SR) uses a provisional static-pair TRACE diagnostic; <code>SVC</code> and <code>RITM</code> lack historical TRACE coverage. TRACE DSR uses daily returns (<i>N</i>=168 reference; monthly 40 bp SR +0.82 / <i>t</i>=+1.99 still fails DSR; monthly 149 bp SR is &minus;0.08 / <i>t</i>=&minus;0.20). Daily TRACE basket exhibits AC(1) = &minus;0.328; unfiltered 40 bp basket incl. LME <code>LUMN</code> is +0.38 daily SR (HAC +1.35, &minus;425 bp MDD).</div>
</div>

<h2>10. Reproducibility, Public-Data Scope, and Limitations</h2>
<p><b>Reproducibility Specification &amp; Freeze Reference.</b> All deterministic results were generated from the public <code>fi-agentos</code> repository (<code>https://github.com/xyzQ2/fixed-income-agentic-os</code>; frozen working-paper ruleset date <code>2026-12-31</code>; <code>signal_ledger</code> currently holds 2 <code>T#9</code> abstaining entries and 0 ERC entries yet) on Python 3.11 (<code>pandas</code>, <code>numpy</code>, <code>scipy</code>, <code>fastapi</code>, <code>sqlalchemy</code>, <code>pytest</code>), evaluating <code>data/agentos.db</code> (300 series, 621,768 observations, <code>1954-07-01</code> to <code>2026-12-30</code>, 91,028 end-of-day FINRA TRACE bond closes across 83 CUSIPs <code>2021-01-04</code>–<code>2026-12-30</code>, 546,722 SEC N-PORT bond rows across 76 month-ends <code>2020-11-30</code>–<code>2026-10-31</code>, 6,771 PIT XBRL snapshots across 96 CIKs, and 370 TMT 8-K refinancing filings) and local offline snapshots under <code>data/snapshots/</code>. Live pod cycles used <code>claude-opus-5-5</code> and <code>gemini-3.1-pro-preview</code>. Deterministic verification runs offline at zero cost via <code>python3 -m pytest -q</code> (<b>72/72 passing</b>, including code-audit regression and rolling-cutoff perturbation checks), <code>python3 -m agentos portfolio</code>, <code>python3 -m agentos credit-desk</code>, <code>python3 -m agentos recommendations --sync</code>, and the interactive Web UI (<code>python3 -m agentos serve</code>).</p>
<p><b>Public-Data Scope (Untested Against Licensed Feeds).</b> All empirical tests in this paper use strictly public or free-tier feeds (FRED, Treasury.gov, NY Fed, DTCC, SEC EDGAR, daily Rule 6c-11 ETF disclosures, and free-tier SandBase TRACE sampling). We did not test licensed institutional feeds (such as full-universe FINRA TRACE BTDS/144A-BTDS, ICE/BVAL pricing, live dealer axe inventories, Street Adjusted EBITDA, or prime-brokerage borrow quotes). They may improve statistical power and cost measurement, but whether they would change any empirical result reported here is an open question.</p>
<p><b>Generative AI Disclosure.</b> In accordance with arXiv authorship transparency norms, the author discloses substantial use of frontier generative AI assistants (Anthropic Claude and Google Gemini models) during software engineering, manuscript drafting, figure generation, and pre-submission technical critique. All quantitative outputs, database queries, statistical tests, and the 72-test verification suite were executed and verified deterministically against real historical data by the author, who retains full responsibility for the paper's contents and claims.</p>
<p><b>Limitations.</b> Six explicit boundaries govern institutional interpretation:</p>
<ol>
  <li><b>Retrospective Split, Holdout Reuse &amp; Pretraining Memorization:</b> Both the 105-trial re-scoring and the 2021–2026 ERC walk-forward evaluation are <i>retrospective chronological validations</i> on data prior to LLM knowledge cutoffs (Lopez-Lira et al., 2025), and the 2021–2026 holdout was reused after Cycle 2 hardening and Run <code>0c307aa939</code>. While ERC weights and eligibility pass rolling-cutoff code perturbation checks, the 6-sleeve structural credit ETF catalog and hedges were curated in 2026; true post-cutoff verification awaits accumulation in <code>signal_ledger</code> (currently 2 <code>T#9</code> abstentions, 0 ERC entries).</li>
  <li><b>Data Provenance &amp; Redistribution Rights:</b> Cash OAS backtests rely on modeled duration/convexity, default drag, and VIX-scaled costs; FRED restricts public ICE BofA OAS series to a trailing 3-year window (<code>2023-12-26</code> onward). End-of-day corporate bond TRACE closes in Section 9.4 were obtained via the third-party SandBase API for local research and cannot be redistributed under FINRA/vendor terms; firm-wide institutional execution requires direct FINRA TRACE BTDS/144A-BTDS and ICE/BVAL licensing.</li>
  <li><b>Cross-Sectional Coverage, GAAP One-Offs &amp; Selection Bias:</b> Daily CUSIP spreads accumulate forward from deployment; BSM exact solves skew toward US-GAAP corporates (42.9% HY vs. 20.9% HY in proxy fallback); unadjusted SEC XBRL GAAP EBITDA reflects non-recurring divestiture gains and non-cash impairments (Table 5); and foreign IFRS filers fail closed to <code>UNKNOWN</code> until 20-F/IFRS XBRL parsers are added.</li>
  <li><b>Entity Hierarchy &amp; 8-K Survivorship:</b> Fixed 8-K panels carry survivorship bias, and CUSIP6-to-parent-CIK mapping lacks a full LEI/OpCo–HoldCo/guarantor hierarchy required for structural subordination analysis.</li>
  <li><b>Software Controls &ne; Formal MRM Validation:</b> Automated software tests (72/72) and tamper-evident DB hash chains (281 chained rows, 204 pre-chain legacy rows) are engineering controls, not independent model validation or SR 26-2 supervisory certification. Real-world short credit ETF borrow fees are built into the Table 8 base case (+0.53 OOS SR at 50 bp/yr, +0.47 at 75 bp/yr), and single-name curves require verifying bond seniority (1L vs. senior unsecured) and intraday TRACE liquidity prior to execution.</li>
  <li><b>Enterprise VPC Path:</b> Firm-VPC production deployment adds corporate OIDC/SAML SSO, external WORM object storage (AWS S3 Object Lock) protecting against privileged DBAs, and OpenTelemetry tracing.</li>
</ol>

<h2>11. Conclusion</h2>
<p>Deploying autonomous AI agents onto an institutional fixed-income and credit desk requires treating statistical discipline, bond-market microstructure, and governance boundaries as <i>hard architectural primitives</i>. By confining LLM search to a declarative JSON DSL over 21 liquid tradable instruments, enforcing two-pass direct-disclosure isolation (&le;1 bit per submission) with strictly in-sample redundancy checks, modeling exact semi-annual par-bond duration and convexity, DV01-neutral curve/box carry+roll, leg-notional-weighted VIX-stressed costs, short-ETF borrow fees, and modified-duration-matched credit ETF hedges, verifying code-level leakage freedom across rolling cutoffs, and wrapping every action in tamper-evident SHA-256 hash-chained logging with RBAC human PM sign-off, <code>fi-agentos</code> implements concrete enterprise governance controls informed by SR 11-7 and SR 26-2.</p>
<p>Our empirical evaluation across 105 real LLM-explored specifications—benchmarked against 500 random valid DSL controls—delivers a disciplined primary result: frontier LLMs generate signed in-sample <i>t</i> &ge; 2.0 hits at 8.1&times; the valid-history random null rate (<b>21.4% vs. 2.6%</b>; 20.0% vs. 1.8% unconditional), yet <b>zero of 105 standalone rules clear all seven current binding promotion gates</b> (requiring net-of-cost daily MTM HAC <i>t</i> &ge; 1.50), and cash corporate credit index turnover collapses under bid–ask friction (&minus;0.15 mean OOS Sharpe). In our exploratory Section 9 extension frozen on <code>2026-12-31</code> for prospective forward tracking, an expanding-window 7-sleeve ERC book delivers +0.53 OOS Sharpe net of 50 bp/yr short-ETF borrow fees (HAC <i>t</i> = 1.33, PSR = 0.903, deduplicated full-universe DSR<sub>139</sub> = 0.099; contemporaneous daily &beta;<sub>HY</sub> = 0.108, weekly &beta;<sub>HY</sub> = 0.177)—below our own deployable bar—while preliminary self-financing FINRA TRACE single-name diagnostics show that steepener returns (+0.42 daily SR at 40 bp roll TC) turn negative under Section 6.3 HY cash round-trip costs (&minus;0.05 SR at 149 bp TC, &minus;0.24 SR with borrow) and TMT refinancing G-spread contrasts remain statistically non-significant (<i>p</i> = 0.374). Taken together, these results show that the controls can systematically reject weak strategies on real fixed-income data. They do not show that the exploratory recommendations are profitable or that the architecture has been independently validated.</p>

<h2>References</h2>
<div class="refs">
  <p>Bailey, D. H., &amp; L&oacute;pez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. <i>The Journal of Portfolio Management</i>, 40(5), 94–107.</p>
  <p>Bailey, D. H., Borwein, J. M., L&oacute;pez de Prado, M., &amp; Zhu, Q. J. (2017). The Probability of Backtest Overfitting. <i>Journal of Computational Finance</i>, 20(4), 39–69.</p>
  <p>Bessembinder, H., Jacobsen, S., Maxwell, W., &amp; Venkataraman, K. (2018). Capital Commitment and Illiquidity in Corporate Bonds. <i>The Journal of Finance</i>, 73(4), 1615–1661.</p>
  <p>Board of Governors of the Federal Reserve System &amp; Office of the Comptroller of the Currency (2011). <i>Supervisory Guidance on Model Risk Management (SR 11-7 / OCC 2011-12)</i>. Federal Reserve Board, April 2011.</p>
  <p>Board of Governors of the Federal Reserve System, Federal Deposit Insurance Corporation, &amp; Office of the Comptroller of the Currency (2026). <i>Revised Guidance on Model Risk Management (SR 26-2)</i>. Federal Reserve Board, April 17, 2026.</p>
  <p>Crosbie, P., &amp; Bohn, J. (2003). <i>Modeling Default Risk</i>. Moody's KMV Technical Report.</p>
  <p>Harvey, C. R., Liu, Y., &amp; Zhu, H. (2016). &hellip;and the Cross-Section of Expected Returns. <i>The Review of Financial Studies</i>, 29(1), 5–68.</p>
  <p>Li, Y., Yang, X., Yang, X., Xu, M., Wang, X., Liu, W., &amp; Bian, J. (2025). R&amp;D-Agent-Quant: A Multi-Agent Framework for Data-Centric Factors and Model Joint Optimization. <i>arXiv preprint arXiv:2505.15155</i>.</p>
  <p>L&oacute;pez de Prado, M. (2018). <i>Advances in Financial Machine Learning</i>. John Wiley &amp; Sons.</p>
  <p>Lopez-Lira, A., Tang, Y., &amp; Zhu, M. (2025). The Memorization Problem: Can We Trust LLMs' Economic Forecasts? <i>arXiv preprint arXiv:2504.14765</i>.</p>
  <p>Merton, R. C. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates. <i>The Journal of Finance</i>, 29(2), 449–470.</p>
  <p>Newey, W. K., &amp; West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. <i>Econometrica</i>, 55(3), 703–708.</p>
  <p>Thompson, W. R. (1933). On the Likelihood that One Unknown Probability Exceeds Another in View of the Evidence of Two Samples. <i>Biometrika</i>, 25(3/4), 285–294.</p>
  <p>Wang, S., Yuan, H., Zhou, L., Ni, L. M., Shum, H.-Y., &amp; Guo, J. (2023). Alpha-GPT: Human-AI Interactive Alpha Discovery for Quantitative Investment. <i>arXiv preprint arXiv:2308.00016</i>.</p>
  <p>Xiao, Y., Sun, E., Luo, D., &amp; Wang, W. (2024). TradingAgents: Multi-Agents LLM Financial Trading Framework. <i>arXiv preprint arXiv:2412.20138</i>.</p>
  <p>Yang, H., Zhang, B., Wang, N., Guo, C., Zhang, X., Lin, L., et al. (2024). FinRobot: An Open-Source AI Agent Platform for Financial Applications using Large Language Models. <i>arXiv preprint arXiv:2405.14767</i>.</p>
  <p>Yu, Y., Li, H., Chen, Z., Jiang, Y., Li, Y., Zhang, D., et al. (2024). FinMem: A Performance-Enhanced LLM Trading Agent with Layered Memory and Character Design. <i>Proceedings of the AAAI Symposium Series</i>, 3(1), 595–597.</p>
</div>

</body>
</html>
"""

html = (html
    .replace("__FIG1__", f1)
    .replace("__FIG2__", f2)
    .replace("__FIG3__", f3)
    .replace("__FIG4__", f4)
    .replace("__FIG5__", f5)
    .replace("__FIG6__", f6)
)
HTML_PATH.write_text(html, encoding="utf-8")

header_tpl = """
<div style="width:100%; font-family:-apple-system,Helvetica,Arial,sans-serif; font-size:7.4pt; color:#6B7A85; padding:0 0.82in; display:flex; justify-content:space-between; border-bottom:0.4pt solid #DCE2E5; padding-bottom:4pt; margin-top:4pt;">
  <span>Governance-First Agentic Research for Fixed Income (fi-agentos)</span>
  <span>Working Paper &nbsp;|&nbsp; December 2026</span>
</div>
"""
footer_tpl = """
<div style="width:100%; font-family:-apple-system,Helvetica,Arial,sans-serif; font-size:7.6pt; color:#4A5866; padding:0 0.82in; display:flex; justify-content:space-between;">
  <span>Farooq Hassan &nbsp;&middot;&nbsp; Research Prototype (Zero Trading Authority)</span>
  <span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span>
</div>
"""

cands = sorted(glob.glob('/Users/qboy/Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell'))
if not cands:
    cands = sorted(glob.glob('/Users/qboy/Library/Caches/ms-playwright/chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium'))

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=cands[-1]) if cands else p.chromium.launch()
    page = browser.new_page()
    page.goto(HTML_PATH.as_uri(), wait_until="networkidle")
    page.pdf(
        path=str(PDF_PATH),
        format="Letter",
        print_background=True,
        display_header_footer=True,
        header_template=header_tpl,
        footer_template=footer_tpl,
        margin={"top": "0.82in", "bottom": "0.78in", "left": "0.78in", "right": "0.78in"},
    )
    browser.close()

print("COMPILED WORKING PAPER PDF:", PDF_PATH, "size_bytes=", PDF_PATH.stat().st_size)
