import { useState } from 'react';
import { ShieldCheck, ShieldAlert } from 'lucide-react';
import type { BacktestVsPaperDiffReport, LedgerAggregateReport } from '../quant/types';

interface LedgerViewProps {
  ledger: LedgerAggregateReport | null;
  diff: BacktestVsPaperDiffReport | null;
  onResetHalt: (note: string) => Promise<void>;
}

export function LedgerView({ ledger, diff, onResetHalt }: LedgerViewProps) {
  const [resetting, setResetting] = useState(false);

  if (!ledger) {
    return (
      <section className="bg-white border border-slate-200 rounded-lg p-6 text-xs text-slate-600">
        Loading persistent SQLite ledger...
      </section>
    );
  }

  const handleReset = async () => {
    setResetting(true);
    try {
      await onResetHalt('Operator UI manual drawdown halt reset');
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="space-y-4">
      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Aggregate Ledger Equity</div>
          <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
            ${ledger.markedEquityUsd.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
          <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
            Initial ${ledger.initialCapitalUsd.toFixed(0)} · Peak ${ledger.peakEquityUsd.toFixed(2)}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Cumulative Realized P&amp;L &amp; Fees</div>
          <div
            className={`mt-1 text-2xl font-bold font-mono tabular-nums ${
              ledger.totalRealizedPnlUsd >= 0 ? 'text-emerald-700' : 'text-red-600'
            }`}
          >
            {ledger.totalRealizedPnlUsd >= 0 ? '+' : '-'}$
            {Math.abs(ledger.totalRealizedPnlUsd).toFixed(2)}
          </div>
          <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
            Fees &amp; Slip: ${ledger.totalFeesPaidUsd.toFixed(2)} · {ledger.totalFills} fills
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Aggregate Sharpe &amp; L4 Clock</div>
          <div className="mt-1 text-2xl font-bold font-mono tabular-nums text-slate-900">
            {ledger.aggregateSharpe !== null ? ledger.aggregateSharpe.toFixed(2) : 'N/A'}
          </div>
          <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
            Forward Days: {ledger.forwardDaysElapsed}/{ledger.l4RequiredDays} ({ledger.l4Met ? 'L4 MET' : 'L4 NOT MET'})
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-500">Integrity &amp; Circuit Breaker</span>
              {ledger.hashChainValid ? (
                <ShieldCheck className="w-4 h-4 text-emerald-600" aria-hidden="true" />
              ) : (
                <ShieldAlert className="w-4 h-4 text-red-600" aria-hidden="true" />
              )}
            </div>
            <div className="mt-1 text-sm font-bold font-mono text-slate-900">
              SHA-256 Chain: {ledger.hashChainValid ? 'VALID' : 'CORRUPT'}
            </div>
            <div className="mt-1 text-xs font-mono tabular-nums text-slate-600">
              DD -{ledger.currentDrawdownPct.toFixed(2)}% · {ledger.vetoedDecisions} risk vetoes
            </div>
          </div>

          {ledger.drawdownHaltActive || ledger.dailyLossHaltActive ? (
            <button
              type="button"
              onClick={handleReset}
              disabled={resetting}
              className="mt-2 px-2.5 py-1 text-xs font-semibold text-white bg-red-600 hover:bg-red-700 disabled:opacity-50 rounded cursor-pointer"
            >
              {resetting ? 'Resetting...' : 'Manual Reset Drawdown Halt'}
            </button>
          ) : null}
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Hash-Chained Closed-Bar Decisions &amp; Risk Vetoes (TRADE + NO_TRADE)
            </h3>
            <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
              {ledger.totalDecisions} logged · {ledger.noTradeDecisions} NO_TRADE/HOLD · Latest Hash:{' '}
              {ledger.latestHash.slice(0, 16)}...
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <th className="py-2 px-3">Date (UTC)</th>
                <th className="py-2 px-3">Strat · Sym</th>
                <th className="py-2 px-3">Action</th>
                <th className="py-2 px-3 text-right">Target W</th>
                <th className="py-2 px-3 text-right">Approved W</th>
                <th className="py-2 px-3 text-right">EV (bps)</th>
                <th className="py-2 px-3">Veto Reason</th>
                <th className="py-2 px-3">SHA-256 Prefix</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {ledger.recentDecisions.map((d) => (
                <tr key={d.id} className="hover:bg-slate-50/70">
                  <td className="py-2 px-3 whitespace-nowrap text-slate-700">
                    {new Date(d.bar_open_time).toISOString().slice(0, 10)}
                  </td>
                  <td className="py-2 px-3 whitespace-nowrap font-sans font-medium text-slate-900">
                    {d.strategy_id} · {d.symbol}
                  </td>
                  <td
                    className={`py-2 px-3 font-semibold ${
                      d.action === 'NO_TRADE'
                        ? 'text-amber-700'
                        : d.action === 'BUY' || d.action === 'COVER'
                          ? 'text-emerald-700'
                          : 'text-slate-800'
                    }`}
                  >
                    {d.action}
                  </td>
                  <td className="py-2 px-3 text-right">{(d.target_weight * 100).toFixed(1)}%</td>
                  <td className="py-2 px-3 text-right">{(d.approved_weight * 100).toFixed(1)}%</td>
                  <td className="py-2 px-3 text-right">
                    {d.ev_bps !== null ? `${d.ev_bps >= 0 ? '+' : ''}${d.ev_bps.toFixed(1)}` : '—'}
                  </td>
                  <td className="py-2 px-3 font-sans text-slate-600 min-w-[200px]">
                    {d.veto_reason || 'Approved'}
                  </td>
                  <td className="py-2 px-3 text-slate-500">{d.hash.slice(0, 12)}...</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-4 border-b border-slate-200">
          <h3 className="text-sm font-semibold text-slate-900">Persistent Execution Fills</h3>
        </div>
        {ledger.recentFills.length === 0 ? (
          <div className="p-6 text-xs text-slate-500 text-center">
            No persistent fills recorded yet (EV / risk vetoes blocked negative-EV orders, or live paper sessions have not closed yet).
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-sans font-semibold">
                  <th className="py-2 px-3">Timestamp</th>
                  <th className="py-2 px-3">Strat · Sym</th>
                  <th className="py-2 px-3">Side</th>
                  <th className="py-2 px-3">Type</th>
                  <th className="py-2 px-3 text-right">Price</th>
                  <th className="py-2 px-3 text-right">Fee + Slip</th>
                  <th className="py-2 px-3 text-right">Realized P&amp;L</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {ledger.recentFills.map((f) => (
                  <tr key={f.id}>
                    <td className="py-2 px-3 whitespace-nowrap text-slate-600">{f.ts.slice(0, 19).replace('T', ' ')}</td>
                    <td className="py-2 px-3 font-sans font-medium text-slate-900">
                      {f.strategy_id} · {f.symbol}
                    </td>
                    <td className="py-2 px-3">{f.side}</td>
                    <td className="py-2 px-3">{f.liquidity}</td>
                    <td className="py-2 px-3 text-right">${f.price.toFixed(2)}</td>
                    <td className="py-2 px-3 text-right">${(f.fee_usd + f.slippage_usd).toFixed(3)}</td>
                    <td
                      className={`py-2 px-3 text-right font-semibold ${
                        f.realized_pnl_usd >= 0 ? 'text-emerald-700' : 'text-red-600'
                      }`}
                    >
                      {f.realized_pnl_usd >= 0 ? '+' : '-'}${Math.abs(f.realized_pnl_usd).toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {diff ? (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Backtest-vs-Paper Implementation Shortfall Diff (Chan 6-Step Attribution)
              </h3>
              <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
                {diff.overlappingBars} overlapping closed bars · Signal Matches {diff.signalMatches}/{diff.overlappingBars} · Mean EV {diff.meanExpectedEvBps.toFixed(1)} bps vs Realized Cost {diff.meanRealizedCostBps.toFixed(1)} bps
              </p>
            </div>
            <span className="text-xs font-mono text-slate-700">
              {diff.diagnosticOrder.join(' → ')}
            </span>
          </div>
          {diff.rows.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-sans font-semibold">
                    <th className="py-2 px-3">Date (UTC)</th>
                    <th className="py-2 px-3">Paper Action</th>
                    <th className="py-2 px-3">Backtest Action</th>
                    <th className="py-2 px-3 text-right">Paper W</th>
                    <th className="py-2 px-3 text-right">BT Weight</th>
                    <th className="py-2 px-3">Status</th>
                    <th className="py-2 px-3">Attribution Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {diff.rows.map((r) => (
                    <tr key={r.dateIso}>
                      <td className="py-1.5 px-3 text-slate-700">{r.dateIso}</td>
                      <td className="py-1.5 px-3 text-slate-900">{r.paperAction}</td>
                      <td className="py-1.5 px-3 text-slate-900">{r.backtestAction}</td>
                      <td className="py-1.5 px-3 text-right">{(r.paperWeight * 100).toFixed(1)}%</td>
                      <td className="py-1.5 px-3 text-right">{(r.backtestWeight * 100).toFixed(1)}%</td>
                      <td className={`py-1.5 px-3 font-semibold ${r.match ? 'text-emerald-700' : 'text-amber-700'}`}>
                        {r.match ? 'MATCH' : 'DIVERGENCE'}
                      </td>
                      <td className="py-1.5 px-3 font-sans text-slate-600">{r.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="p-4 text-xs text-slate-500">
              Run the daily closed-bar sync (`npm run audit`) across multiple days to build overlapping S1 backtest-vs-paper attribution rows.
            </div>
          )}
        </section>
      ) : null}
    </div>
  );
}

