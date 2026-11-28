export function StrategyGuide() {
  return (
    <section
      id="strategy-guide"
      aria-label="Understanding the engines, queue simulation, and 10-year ML lab"
      className="bg-white border border-slate-200 rounded-lg p-5"
    >
      <h2 className="text-sm font-semibold text-slate-900">
        Bidirectional engines, queue &amp; latency simulation, and 10-year ML pipeline
      </h2>
      <p className="mt-1.5 text-sm text-slate-600 max-w-4xl leading-relaxed">
        The system supports both <strong>Long (Buy)</strong> and <strong>Short (Sell)</strong>{' '}
        paper trading, automatically trains on up to 10 years of real BTCUSDT history, and models
        realistic feed/order latency plus order-book FIFO queue position. All execution is strictly
        simulated on read-only market data and never connects to real exchange accounts.
      </p>

      <div className="mt-4 pt-4 border-t border-slate-200 grid grid-cols-1 md:grid-cols-2 gap-6 text-sm text-slate-700">
        <div>
          <h3 className="text-xs font-semibold text-slate-900">Execution &amp; strategy engines</h3>
          <ol className="mt-2 space-y-1.5 list-decimal list-inside text-xs text-slate-600 leading-relaxed">
            <li>
              <strong>Auto 10Y AI + HFT Hybrid (Long &amp; Short, Default):</strong> Trains Random
              Forest, Boosted Stumps, and Logistic models on 10 years of real BTCUSDT data (both
              upside and downside moves) and pairs them with live L2 ML-HFT microstructure signals.
            </li>
            <li>
              <strong>Market Maker (HftBacktest-Style Queue + Latency):</strong> Quotes two-sided
              Bid/Ask maker limits skewed by inventory and ML-HFT alpha, waits through simulated
              feed and order wire latency (default 45 ms + 65 ms), and depletes FIFO queue-ahead
              volume from real Binance trades before filling.
            </li>
            <li>
              <strong>Nautilus-Style OMS &amp; Pre-Trade Risk:</strong> Enforces an explicit order
              state machine (PENDING_SUBMIT &rarr; IN_BOOK &rarr; FILLED / CANCELED), spread caps,
              collateral checks, cooldowns, and per-trade/session stop-loss kill switches.
            </li>
          </ol>
        </div>

        <div>
          <h3 className="text-xs font-semibold text-slate-900">Latency realism &amp; caveats</h3>
          <ul className="mt-2 space-y-1.5 list-disc list-inside text-xs text-slate-600 leading-relaxed">
            <li>
              Real network delay from home or cloud browsers to exchange matching engines is tens to
              hundreds of milliseconds—you are not competing with co-located microsecond hardware.
            </li>
            <li>
              Modeling feed latency, order latency, and FIFO queue position gives an honest test of
              whether a strategy survives queue churn and adverse selection instead of assuming
              unrealistic 0 ms fills.
            </li>
            <li>
              For offline research on recorded tick + L2 depth data, dedicated Rust/Python engines
              such as <strong>nkaz001/hftbacktest</strong> and{' '}
              <strong>nautechsystems/nautilus_trader</strong> provide nanosecond event replay.
            </li>
          </ul>
        </div>
      </div>
    </section>
  );
}
