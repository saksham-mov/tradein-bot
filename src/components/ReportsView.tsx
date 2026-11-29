import { IntelligenceView } from './IntelligenceView';
import type {
  CascadeStrategyReport,
  IntelligenceReport,
  PortfolioCombinedReport,
  S6MmComparisonReport,
  SummaryVerdictsArtifact,
  SweepHeatmapReport,
} from '../quant/types';

interface ReportsViewProps {
  summary: SummaryVerdictsArtifact | null;
  auditBattery: Array<{
    strategyId: string;
    symbol: string;
    evidenceLevel: string;
    status: string;
    audit: {
      a1ShiftTest: { baseSharpe: number; shiftedPlus1Sharpe: number; decayRatio: number; pass: boolean };
      a2MonkeyTest: { trials: number; strategySharpe: number; monkeyP95Sharpe: number; strategyPercentile: number; beatsP95: boolean };
      a3CostSweep: { survives1_5x: boolean; survives2_0x: boolean };
      a4Split70_30: { first70Sharpe: number; last30Sharpe: number; degradationPct: number };
      a5TradeQuality: { tradeCount: number; maxSingleTradeSharePct: number; winRatePct: number; highWinRateFlag: boolean };
      a7DataIntegrityPass: boolean;
    };
  }> | null;
  s6: S6MmComparisonReport | null;
  portfolio: PortfolioCombinedReport | null;
  intelligence: IntelligenceReport | null;
  sweep: SweepHeatmapReport | null;
  cascade: CascadeStrategyReport | null;
  onRunAudit: () => void;
  runningAudit: boolean;
}

export function ReportsView({
  summary,
  auditBattery,
  s6,
  portfolio,
  intelligence,
  sweep,
  cascade,
  onRunAudit,
  runningAudit,
}: ReportsViewProps) {
  if (!summary) {
    return (
      <section className="bg-white border border-slate-200 rounded-lg p-8 text-center space-y-3">
        <h2 className="text-base font-semibold text-slate-900">
          Phase A–C Quantitative Reports Not Generated Yet
        </h2>
        <p className="text-xs text-slate-600 max-w-lg mx-auto">
          Run the reproducible real-data evaluation pipeline (S1 Daily TSMOM, S2 XS-Momentum, S3 Meta-Labeling, S4 Pairs Stat-Arb, S5 Funding Carry, S6 MM Queue Study, S7 Correlation Matrix, plus Alpha158/GBDT/ACI/Sweep) to populate backend verdicts.
        </p>
        <button
          type="button"
          onClick={onRunAudit}
          disabled={runningAudit}
          className="px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md cursor-pointer"
        >
          {runningAudit ? 'Fetching Real Data & Running Audit...' : 'Run Phase A–C Audit Pipeline'}
        </button>
      </section>
    );
  }

  return (
    <div className="space-y-4">
      {/* 1. Strategy Scorecard (S1-S6) */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Phase C Multi-Strategy Out-of-Sample Scorecard (USD · Next-Open Execution)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
              Generated {summary.generatedAtIso.slice(0, 19).replace('T', ' ')} UTC · Cumulative Trials N={summary.honestTotalTrialsN} · Combined DSR={' '}
              {portfolio ? `${(portfolio.combinedDsrProb * 100).toFixed(1)}%` : '—'}
            </p>
          </div>
          <span className="text-xs font-mono font-semibold text-slate-900">
            Verdict: {summary.headlineVerdict}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <th className="py-2.5 px-3">Strategy</th>
                <th className="py-2.5 px-3">Asset / Pair</th>
                <th className="py-2.5 px-3">Tier</th>
                <th className="py-2.5 px-3">Status</th>
                <th className="py-2.5 px-3 text-right">OOS Sharpe</th>
                <th className="py-2.5 px-3 text-right">95% Boot CI</th>
                <th className="py-2.5 px-3 text-right">NW t-stat</th>
                <th className="py-2.5 px-3 text-right">Trades</th>
                <th className="py-2.5 px-3 text-right">Return %</th>
                <th className="py-2.5 px-3 text-right">Max DD</th>
                <th className="py-2.5 px-3 text-right">DSR Prob</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {summary.strategies.map((s) => (
                <tr key={`${s.id}-${s.symbol}`} className="hover:bg-slate-50/70">
                  <td className="py-2 px-3 font-sans font-semibold text-slate-900">{s.id}</td>
                  <td className="py-2 px-3 text-slate-800 whitespace-nowrap">{s.symbol}</td>
                  <td className="py-2 px-3 font-semibold text-slate-900">{s.evidenceLevel}</td>
                  <td
                    className={`py-2 px-3 font-semibold ${
                      s.status === 'VALIDATED'
                        ? 'text-emerald-700'
                        : s.status === 'DEAD'
                          ? 'text-red-600'
                          : 'text-amber-700'
                    }`}
                  >
                    {s.status}
                  </td>
                  <td className="py-2 px-3 text-right">{s.oosSharpe.toFixed(2)}</td>
                  <td className="py-2 px-3 text-right text-slate-600 whitespace-nowrap">
                    [{s.bootstrapCi[0].toFixed(2)}, {s.bootstrapCi[1].toFixed(2)}]
                  </td>
                  <td className="py-2 px-3 text-right">{s.oosTStat.toFixed(2)}</td>
                  <td className="py-2 px-3 text-right">{s.trades}</td>
                  <td
                    className={`py-2 px-3 text-right ${
                      s.returnPct >= 0 ? 'text-emerald-700' : 'text-red-600'
                    }`}
                  >
                    {s.returnPct >= 0 ? '+' : ''}
                    {s.returnPct.toFixed(1)}%
                  </td>
                  <td className="py-2 px-3 text-right text-red-600">-{s.maxDdPct.toFixed(1)}%</td>
                  <td className="py-2 px-3 text-right">{(s.dsrProb * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <IntelligenceView intelligence={intelligence} sweep={sweep} cascade={cascade} />

      {/* 2. Phase A Audit Battery + S6 MM Haircut Study */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="p-4 border-b border-slate-200">
            <h3 className="text-sm font-semibold text-slate-900">
              Phase A Overfitting &amp; Robustness Battery (A1–A7)
            </h3>
            <p className="text-xs text-slate-600 mt-0.5">
              A1 +1-bar shift test · A2 1,000 random-monkey baseline · A3 1.5x/2.0x cost stress · A4 70/30 chronological split
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                  <th className="py-2 px-3">Strat · Asset</th>
                  <th className="py-2 px-3 text-right">A1 +1d Sharpe</th>
                  <th className="py-2 px-3 text-right">A2 Monkey %</th>
                  <th className="py-2 px-3">1.5x / 2.0x Cost</th>
                  <th className="py-2 px-3 text-right">A4 70/30 Deg</th>
                  <th className="py-2 px-3 text-right">Max Trd %</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {(auditBattery ?? []).map((row) => (
                  <tr key={`${row.strategyId}-${row.symbol}`}>
                    <td className="py-2 px-3 font-sans font-medium text-slate-900 whitespace-nowrap">
                      {row.strategyId} · {row.symbol}
                    </td>
                    <td className="py-2 px-3 text-right">
                      {row.audit.a1ShiftTest.shiftedPlus1Sharpe.toFixed(2)}
                    </td>
                    <td
                      className={`py-2 px-3 text-right font-semibold ${
                        row.audit.a2MonkeyTest.beatsP95 ? 'text-emerald-700' : 'text-slate-600'
                      }`}
                    >
                      {row.audit.a2MonkeyTest.strategyPercentile.toFixed(0)}%{' '}
                      {row.audit.a2MonkeyTest.beatsP95 ? '(>p95)' : ''}
                    </td>
                    <td className="py-2 px-3 whitespace-nowrap">
                      {row.audit.a3CostSweep.survives1_5x ? 'PASS' : 'FAIL'} /{' '}
                      {row.audit.a3CostSweep.survives2_0x ? 'PASS' : 'FAIL'}
                    </td>
                    <td className="py-2 px-3 text-right">
                      {row.audit.a4Split70_30.degradationPct.toFixed(0)}%
                    </td>
                    <td className="py-2 px-3 text-right">
                      {row.audit.a5TradeQuality.maxSingleTradeSharePct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="p-4 border-b border-slate-200">
            <h3 className="text-sm font-semibold text-slate-900">
              S6 Market Making Sensitivity Study (Simulation Only — F5 Fixed)
            </h3>
            <p className="text-xs text-red-700 mt-0.5 font-medium">
              Experimental — Not Statistically Validated
            </p>
          </div>
          {s6 ? (
            <div className="p-4 space-y-3">
              <p className="text-xs text-slate-600 leading-relaxed">{s6.warning}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-600 font-sans font-semibold">
                      <th className="py-2 pr-2">Mode</th>
                      <th className="py-2 px-2 text-right">Fee</th>
                      <th className="py-2 px-2 text-right">Fills</th>
                      <th className="py-2 px-2 text-right">Net P&amp;L</th>
                      <th className="py-2 pl-2 text-right">EV/Fill</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {s6.scenarios.map((sc) => (
                      <tr key={sc.label}>
                        <td className="py-2 pr-2 font-sans text-slate-800">{sc.label}</td>
                        <td className="py-2 px-2 text-right">{sc.makerFeeBps.toFixed(1)}bp</td>
                        <td className="py-2 px-2 text-right">{sc.fills}</td>
                        <td
                          className={`py-2 px-2 text-right font-semibold ${
                            sc.netPnlUsd >= 0 ? 'text-emerald-700' : 'text-red-600'
                          }`}
                        >
                          {sc.netPnlUsd >= 0 ? '+' : '-'}${Math.abs(sc.netPnlUsd).toFixed(2)}
                        </td>
                        <td className="py-2 pl-2 text-right">
                          {sc.evPerFillBps >= 0 ? '+' : ''}
                          {sc.evPerFillBps.toFixed(1)}bp
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </section>
      </div>

      {/* 3. S7 Portfolio Correlation & Findings F1-F8 Closure Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-4">
          <h3 className="text-sm font-semibold text-slate-900">
            S7 Combined Portfolio Correlation Matrix &amp; Honest DSR
          </h3>
          {portfolio ? (
            <div className="mt-2 space-y-3">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums bg-slate-50 border border-slate-200 rounded p-3">
                <div>
                  <div className="text-slate-500 font-sans">Combined Sharpe</div>
                  <div className="font-bold text-slate-900 mt-0.5">{portfolio.combinedSharpe.toFixed(2)}</div>
                </div>
                <div>
                  <div className="text-slate-500 font-sans">Combined Return</div>
                  <div className="font-bold text-slate-900 mt-0.5">
                    {portfolio.combinedReturnPct >= 0 ? '+' : ''}
                    {portfolio.combinedReturnPct.toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-slate-500 font-sans">Max Drawdown</div>
                  <div className="font-bold text-red-600 mt-0.5">-{portfolio.combinedMaxDrawdownPct.toFixed(1)}%</div>
                </div>
                <div>
                  <div className="text-slate-500 font-sans">DSR (N={portfolio.honestTotalTrialsN})</div>
                  <div className="font-bold text-slate-900 mt-0.5">{(portfolio.combinedDsrProb * 100).toFixed(1)}%</div>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-[11px] font-mono tabular-nums">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-600">
                      <th className="py-1.5 pr-2">Strategy</th>
                      {portfolio.strategiesIncluded.slice(0, 6).map((n) => (
                        <th key={n} className="py-1.5 px-1.5 text-right whitespace-nowrap">
                          {n.replace('USDT', '')}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {portfolio.strategiesIncluded.slice(0, 6).map((rName) => (
                      <tr key={rName}>
                        <td className="py-1.5 pr-2 font-semibold text-slate-800 whitespace-nowrap">
                          {rName.replace('USDT', '')}
                        </td>
                        {portfolio.strategiesIncluded.slice(0, 6).map((cName) => {
                          const v = portfolio.correlationMatrix[rName]?.[cName] ?? 0;
                          return (
                            <td key={cName} className="py-1.5 px-1.5 text-right text-slate-700">
                              {v.toFixed(2)}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </section>

        <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-4">
          <h3 className="text-sm font-semibold text-slate-900">
            Audit Findings F1–F8 Closure Verification
          </h3>
          <div className="mt-2 divide-y divide-slate-100 text-xs">
            {Object.entries(summary.findingsClosed).map(([id, item]) => (
              <div key={id} className="py-2 flex items-start gap-2.5">
                <span className="font-mono font-bold text-slate-900 shrink-0 w-7">{id}</span>
                <span className="font-mono text-[11px] font-semibold text-emerald-700 shrink-0">
                  {item.status}
                </span>
                <span className="text-slate-600">{item.summary}</span>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
