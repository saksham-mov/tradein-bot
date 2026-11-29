export function StrategyGuide() {
  return (
    <section
      id="strategy-guide"
      aria-label="QuantLab X v3 Architecture, Strategies S1-S6, and Methodological Honesty Charter"
      className="bg-white border border-slate-200 rounded-lg p-5"
    >
      <h2 className="text-sm font-semibold text-slate-900">
        QuantLab X v3 — Systematic Strategies (S1–S6), Purged Intelligence Stack &amp; Honesty Charter
      </h2>
      <p className="mt-1.5 text-sm text-slate-600 max-w-4xl leading-relaxed">
        QuantLab X runs strictly in paper-only USD mode using read-only public Binance &amp; Coin Metrics feeds. No real orders or broker credentials exist anywhere in the codebase. Every strategy executes on closed-bar next-open pricing with empirical slippage and fees.
      </p>

      <div className="mt-4 pt-4 border-t border-slate-200 grid grid-cols-1 md:grid-cols-2 gap-6 text-sm text-slate-700">
        <div>
          <h3 className="text-xs font-semibold text-slate-900">Six Research &amp; Paper Strategies (S1–S6)</h3>
          <ol className="mt-2 space-y-1.5 list-decimal list-inside text-xs text-slate-600 leading-relaxed">
            <li>
              <strong>S1 Daily Vol-Targeted TSMOM (Default · 20% Cap):</strong> Weekly-rebalanced bidirectional time-series momentum with 25% dead-band, Half-Kelly &amp; worst-case leverage caps, and purged walk-forward parameter selection.
            </li>
            <li>
              <strong>S2 Cross-Sectional Momentum (Crypto &amp; NSE):</strong> Weekly top/bottom quartile ranking skipping the 1-day reversal; auto-marked DEAD if fees absorb &gt;40% of gross edge.
            </li>
            <li>
              <strong>S3 Meta-Labeling &amp; GBDT Intelligence:</strong> Alpha158 + AFML fractional-diff + derivatives features vetted by Factor Tearsheets (Graveyard pruning), GBDT + Pinball Quantiles, Platt/Isotonic calibration, and Adaptive Conformal Inference (ACI).
            </li>
            <li>
              <strong>S4 Pairs Stat-Arb &amp; Cascade Detector:</strong> OLS cointegration refit monthly with OU half-life cap and zero price stop-loss (Chan rule), plus Derivatives Liquidation Cascade detector (blocked when OI rises).
            </li>
            <li>
              <strong>S5 Carry &amp; S6 Market Making (Sim-Only):</strong> 8h perpetual funding carry with &le;2x leverage ceiling, plus exact-FIFO queue S6 simulation showing negative EV under retail 10bp/1bp fees.
            </li>
          </ol>
        </div>

        <div>
          <h3 className="text-xs font-semibold text-slate-900">Closed Findings &amp; Do-Not-Build Rules (CONTRIBUTING.md)</h3>
          <ul className="mt-2 space-y-1.5 list-disc list-inside text-xs text-slate-600 leading-relaxed">
            <li>
              <strong>Strict F1–F8 Audit Closures:</strong> Persistent SQLite SHA-256 ledger logs both <code className="font-mono">TRADE</code> and <code className="font-mono">NO_TRADE</code> vetoes, enforces -2% daily / -10% drawdown halts, runs 120-config CSCV PBO &amp; DSR across cumulative trials <code className="font-mono">N</code>, and verifies Chan look-ahead truncation invariance.
            </li>
            <li>
              <strong>Permitted Hypothesis Charter:</strong> Prohibits RL agents, deep sequence networks, tick imbalance bars, CME-gap fade folklore, DCA/martingale bots, and hand-tuned weights without OOS IC proof.
            </li>
            <li>
              <strong>Strict Evidence Tiers (L1–L4):</strong> <code className="font-mono">L4</code> strictly requires &ge;14 continuous UTC forward paper days; when validation gates fail, the verdict displays <strong>NO DEMONSTRATED EDGE</strong>.
            </li>
          </ul>
        </div>
      </div>
    </section>
  );
}

