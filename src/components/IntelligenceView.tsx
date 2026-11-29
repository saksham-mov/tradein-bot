import { useState } from 'react';
import type {
  CascadeStrategyReport,
  IntelligenceReport,
  SweepHeatmapReport,
} from '../quant/types';

interface IntelligenceViewProps {
  intelligence: IntelligenceReport | null;
  sweep: SweepHeatmapReport | null;
  cascade: CascadeStrategyReport | null;
}

type FactorFilter = 'ALL' | 'SHIPPED' | 'GRAVEYARD';

function CalibrationCurveSvg({ report }: { report: IntelligenceReport['calibration'] }) {
  const width = 340;
  const height = 210;
  const padL = 38;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const toX = (p: number) => padL + Math.max(0, Math.min(1, p)) * plotW;
  const toY = (f: number) => padT + (1 - Math.max(0, Math.min(1, f))) * plotH;

  const pts = [...report.bins].sort((a, b) => a.predMean - b.predMean);
  const polyPoints = pts.map((b) => `${toX(b.predMean).toFixed(1)},${toY(b.empiricalFreq).toFixed(1)}`).join(' ');

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full h-[210px] block"
      role="img"
      aria-label="Probability calibration curve comparing predicted win probability vs observed frequency"
    >
      {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
        const y = toY(tick);
        const x = toX(tick);
        return (
          <g key={tick}>
            <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e2e8f0" strokeWidth={1} />
            <line x1={x} y1={padT} x2={x} y2={height - padB} stroke="#f1f5f9" strokeWidth={1} />
            <text
              x={padL - 6}
              y={y + 3}
              textAnchor="end"
              fill="#64748b"
              fontSize={10}
              fontFamily="JetBrains Mono, monospace"
            >
              {(tick * 100).toFixed(0)}%
            </text>
            <text
              x={x}
              y={height - 10}
              textAnchor="middle"
              fill="#64748b"
              fontSize={10}
              fontFamily="JetBrains Mono, monospace"
            >
              {(tick * 100).toFixed(0)}%
            </text>
          </g>
        );
      })}

      {/* Ideal diagonal */}
      <line
        x1={toX(0)}
        y1={toY(0)}
        x2={toX(1)}
        y2={toY(1)}
        stroke="#94a3b8"
        strokeWidth={1.5}
        strokeDasharray="4 4"
      />

      {/* Empirical calibration curve */}
      {pts.length >= 2 ? (
        <polyline fill="none" stroke="#0f172a" strokeWidth={2} points={polyPoints} />
      ) : null}

      {pts.map((b) => (
        <g key={b.binIndex}>
          <circle
            cx={toX(b.predMean)}
            cy={toY(b.empiricalFreq)}
            r={Math.max(3, Math.min(6, Math.sqrt(b.count) * 0.45))}
            fill="#2563eb"
            stroke="#ffffff"
            strokeWidth={1.5}
          >
            <title>
              Pred {(b.predMean * 100).toFixed(1)}% · Actual {(b.empiricalFreq * 100).toFixed(1)}% (n={b.count})
            </title>
          </circle>
        </g>
      ))}
    </svg>
  );
}

export function IntelligenceView({ intelligence, sweep, cascade }: IntelligenceViewProps) {
  const [factorFilter, setFactorFilter] = useState<FactorFilter>('ALL');

  if (!intelligence && !sweep && !cascade) {
    return null;
  }

  const filteredFactors = (intelligence?.factorTearsheets ?? []).filter((row) =>
    factorFilter === 'ALL' ? true : row.status === factorFilter
  );

  return (
    <div className="space-y-4">
      {/* 1. Calibration Curve + ACI Conformal Quantile Forecasts */}
      {intelligence ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-4">
            <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Probability Calibration Curve ({intelligence.calibration.method === 'isotonic_pav' ? 'Isotonic PAV' : 'Platt Scaling'})
                </h3>
                <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
                  Cal N={intelligence.calibration.calibrationSamples} · ECE {intelligence.calibration.ece.toFixed(3)} · Brier{' '}
                  {intelligence.calibration.brierScore.toFixed(4)}
                </p>
              </div>
              <span
                className={`text-xs font-mono font-semibold ${
                  intelligence.calibration.within05Tolerance ? 'text-emerald-700' : 'text-amber-700'
                }`}
              >
                {intelligence.calibration.within05Tolerance ? 'Within ±0.05' : `MaxDev ${intelligence.calibration.maxAbsDeviationFromDiag.toFixed(3)}`}
              </span>
            </div>

            <div className="mt-2">
              <CalibrationCurveSvg report={intelligence.calibration} />
            </div>
            <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500">
              <span>X: Predicted P(up) · Y: Empirical OOS frequency</span>
              <span className="font-mono">Dashed = perfect calibration</span>
            </div>
          </section>

          <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Adaptive Conformal Quantile Band &amp; Coverage Counter
                </h3>
                <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
                  As-of {intelligence.latestForecast.asOfDateIso} · Calibrated P(up) {(intelligence.latestForecast.pUpCalibrated * 100).toFixed(1)}%
                </p>
              </div>
              <div className="text-right text-xs font-mono tabular-nums">
                <div className="text-slate-500 font-sans">90% ACI Coverage</div>
                <div
                  className={`font-bold ${
                    intelligence.latestForecast.aciEmpiricalCoveragePct >= 85
                      ? 'text-emerald-700'
                      : 'text-amber-700'
                  }`}
                >
                  {intelligence.latestForecast.aciEmpiricalCoveragePct.toFixed(1)}% ({intelligence.latestForecast.aciSampleCount} OOS days)
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono tabular-nums">
              <div>
                <div className="text-slate-500 font-sans">Conformal Lower</div>
                <div className="mt-1 text-base font-semibold text-red-600">
                  {intelligence.latestForecast.conformalLowerPct.toFixed(2)}%
                </div>
                <div className="text-[11px] text-slate-500">q05: {intelligence.latestForecast.q05RetPct.toFixed(2)}%</div>
              </div>
              <div>
                <div className="text-slate-500 font-sans">Median Next-Day (q50)</div>
                <div className="mt-1 text-base font-semibold text-slate-900">
                  {intelligence.latestForecast.q50RetPct >= 0 ? '+' : ''}
                  {intelligence.latestForecast.q50RetPct.toFixed(2)}%
                </div>
                <div className="text-[11px] text-slate-500">Pinball GBDT head</div>
              </div>
              <div>
                <div className="text-slate-500 font-sans">Conformal Upper</div>
                <div className="mt-1 text-base font-semibold text-emerald-700">
                  +{intelligence.latestForecast.conformalUpperPct.toFixed(2)}%
                </div>
                <div className="text-[11px] text-slate-500">q95: +{intelligence.latestForecast.q95RetPct.toFixed(2)}%</div>
              </div>
              <div>
                <div className="text-slate-500 font-sans">Champion vs Challenger</div>
                <div className="mt-1 text-sm font-semibold text-slate-900">
                  IC {intelligence.championChallenger.championOosIc.toFixed(3)} / {intelligence.championChallenger.challengerOosIc.toFixed(3)}
                </div>
                <div className="text-[11px] text-slate-600 font-sans">
                  {intelligence.championChallenger.promoted ? 'Challenger promoted' : 'Champion retained'}
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-slate-100">
              <div className="flex items-center justify-between text-[11px] text-slate-500 mb-2">
                <span>Recent 45 OOS Days Conformal Interval Hit / Miss Strip</span>
                <span className="font-mono">Green = realized return inside band · Red = miss</span>
              </div>
              <div className="flex items-center gap-1 h-5">
                {intelligence.recentAciHistory.map((b) => (
                  <div
                    key={b.timestampMs}
                    title={`${new Date(b.timestampMs).toISOString().slice(0, 10)} [${b.conformalLower}%, ${b.conformalUpper}%] · α=${b.alphaState}`}
                    className={`flex-1 h-full rounded-[2px] ${
                      b.covered === null
                        ? 'bg-slate-200'
                        : b.covered
                          ? 'bg-emerald-500'
                          : 'bg-red-500'
                    }`}
                  />
                ))}
              </div>
            </div>
          </section>
        </div>
      ) : null}

      {/* 2. Risk Sizing + Monte Carlo Bust Gauge + Drift Sentinels */}
      {intelligence ? (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
          <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
            <div className="pb-2 border-b border-slate-100 flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Half-Kelly Sizing &amp; 90-Day Monte Carlo Bust Gauge ({intelligence.monteCarloBust.paths.toLocaleString()} Paths)
              </h3>
              <span className="text-xs font-mono tabular-nums text-slate-700 font-semibold">
                Cap {(intelligence.riskSizing.bindingCapFraction * 100).toFixed(1)}%
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
              <div>
                <div className="text-slate-500 font-sans">Trailing 6m Half-Kelly</div>
                <div className="mt-1 font-bold text-slate-900">
                  {(intelligence.riskSizing.halfKellyFraction * 100).toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500">
                  μ {intelligence.riskSizing.trailing6mMeanAnnPct.toFixed(0)}% · σ {intelligence.riskSizing.trailing6mVolAnnPct.toFixed(0)}%
                </div>
              </div>
              <div>
                <div className="text-slate-500 font-sans">Worst-Case Lev Cap</div>
                <div className="mt-1 font-bold text-slate-900">
                  {(intelligence.riskSizing.worstCaseLeverageCap * 100).toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500">
                  1d loss -{intelligence.riskSizing.worstHistoricalDailyLossPct.toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-slate-500 font-sans">P(90d DD &ge; 10%)</div>
                <div
                  className={`mt-1 font-bold ${
                    intelligence.monteCarloBust.probDrawdown10Pct > 25 ? 'text-amber-700' : 'text-emerald-700'
                  }`}
                >
                  {intelligence.monteCarloBust.probDrawdown10Pct.toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500">
                  P(DD&ge;20%): {intelligence.monteCarloBust.probDrawdown20Pct.toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-slate-500 font-sans">90d Median [P05, P95]</div>
                <div className="mt-1 font-bold text-slate-900">
                  {intelligence.monteCarloBust.medianHorizonReturnPct >= 0 ? '+' : ''}
                  {intelligence.monteCarloBust.medianHorizonReturnPct.toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500">
                  [{intelligence.monteCarloBust.p05HorizonReturnPct.toFixed(1)}%, +{intelligence.monteCarloBust.p95HorizonReturnPct.toFixed(1)}%]
                </div>
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span>
                Discretized z-Bet Size:{' '}
                <strong className="font-mono text-slate-900">
                  {(intelligence.riskSizing.discretizedMetaBetSize * 100).toFixed(0)}%
                </strong>{' '}
                · Hard DD Stop: <strong className="font-mono text-slate-900">-10.0%</strong>
              </span>
              <span className="font-mono">
                P(90d Loss): {intelligence.monteCarloBust.probLossAtHorizon.toFixed(1)}%
              </span>
            </div>
          </section>

          <section className="xl:col-span-6 bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="pb-2 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  ADWIN / PSI / KS Drift Sentinels &amp; MDI/MDA Pruning
                </h3>
                <p className="text-xs text-slate-600 mt-0.5">{intelligence.drift.retrainReason}</p>
              </div>
              <span
                className={`text-xs font-mono font-semibold ${
                  intelligence.drift.psiAlertLevel === 'NORMAL'
                    ? 'text-emerald-700'
                    : intelligence.drift.psiAlertLevel === 'MONITOR'
                      ? 'text-amber-700'
                      : 'text-red-600'
                }`}
              >
                PSI {intelligence.drift.maxPsi.toFixed(2)} ({intelligence.drift.psiAlertLevel}) · KS {intelligence.drift.maxKs.toFixed(2)}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-600 font-sans font-semibold">
                    <th className="py-1.5 pr-2">Feature</th>
                    <th className="py-1.5 px-2 text-right">PSI</th>
                    <th className="py-1.5 px-2 text-right">KS</th>
                    <th className="py-1.5 px-2 text-right">MDI</th>
                    <th className="py-1.5 px-2 text-right">MDA Drop</th>
                    <th className="py-1.5 pl-2 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {intelligence.drift.topFeatures.slice(0, 6).map((f) => (
                    <tr key={f.feature}>
                      <td className="py-1.5 pr-2 text-slate-900 font-medium">{f.feature}</td>
                      <td className="py-1.5 px-2 text-right">{f.psi.toFixed(2)}</td>
                      <td className="py-1.5 px-2 text-right">{f.ksStat.toFixed(2)}</td>
                      <td className="py-1.5 px-2 text-right">{(f.mdiImportance * 100).toFixed(1)}%</td>
                      <td className="py-1.5 px-2 text-right">{f.mdaImportance.toFixed(4)}</td>
                      <td
                        className={`py-1.5 pl-2 text-right font-semibold ${
                          f.pruneFlag ? 'text-amber-700' : 'text-emerald-700'
                        }`}
                      >
                        {f.pruneFlag ? 'PRUNE' : 'KEEP'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      ) : null}

      {/* 3. Alpha158 + AFML Factor Tearsheet & Factor Graveyard */}
      {intelligence ? (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Alpha158, AFML Fractional-Diff, Derivatives &amp; On-Chain Factor Tearsheet + Graveyard
              </h3>
              <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
                {intelligence.shippedFeatureCount} Shipped · {intelligence.graveyardFeatureCount} Graveyard (bar: |RankIC| &ge; 0.02 &amp; |ICIR| &ge; 0.12)
              </p>
            </div>
            <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md text-xs">
              {(['ALL', 'SHIPPED', 'GRAVEYARD'] as FactorFilter[]).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFactorFilter(f)}
                  className={`px-2.5 py-1 font-medium rounded cursor-pointer transition-colors ${
                    factorFilter === f ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {f === 'ALL'
                    ? `All (${intelligence.factorTearsheets.length})`
                    : f === 'SHIPPED'
                      ? `Shipped (${intelligence.shippedFeatureCount})`
                      : `Graveyard (${intelligence.graveyardFeatureCount})`}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto max-h-[300px] overflow-y-auto">
            <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-600 font-sans font-semibold">
                <tr>
                  <th className="py-2 px-3">Feature</th>
                  <th className="py-2 px-3">Family</th>
                  <th className="py-2 px-3">Disposition</th>
                  <th className="py-2 px-3 text-right">IC</th>
                  <th className="py-2 px-3 text-right">Rank-IC</th>
                  <th className="py-2 px-3 text-right">ICIR</th>
                  <th className="py-2 px-3 text-right">Q5–Q1 bps</th>
                  <th className="py-2 px-3 text-right">Turnover</th>
                  <th className="py-2 px-3">Audit Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredFactors.map((row) => (
                  <tr key={row.name} className="hover:bg-slate-50/70">
                    <td className="py-1.5 px-3 font-semibold text-slate-900 whitespace-nowrap">{row.name}</td>
                    <td className="py-1.5 px-3 font-sans text-slate-600">{row.family}</td>
                    <td
                      className={`py-1.5 px-3 font-semibold ${
                        row.status === 'SHIPPED' ? 'text-emerald-700' : 'text-slate-500'
                      }`}
                    >
                      {row.status}
                    </td>
                    <td className="py-1.5 px-3 text-right">{row.ic.toFixed(3)}</td>
                    <td className="py-1.5 px-3 text-right">{row.rankIc.toFixed(3)}</td>
                    <td className="py-1.5 px-3 text-right">{row.icir.toFixed(2)}</td>
                    <td
                      className={`py-1.5 px-3 text-right ${
                        row.q5MinusQ1Bps >= 0 ? 'text-emerald-700' : 'text-red-600'
                      }`}
                    >
                      {row.q5MinusQ1Bps >= 0 ? '+' : ''}
                      {row.q5MinusQ1Bps.toFixed(1)}
                    </td>
                    <td className="py-1.5 px-3 text-right">{(row.dailyTurnover * 100).toFixed(1)}%</td>
                    <td className="py-1.5 px-3 font-sans text-slate-600">{row.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {/* 4. Vectorized 120-Config Sweep Heatmap + CSCV PBO + Information Bars + S4 Cascade */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {sweep ? (
          <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="pb-2 border-b border-slate-100 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Pre-Registered 120-Config TSMOM Sweep, CSCV PBO &amp; Chan Look-Ahead Invariant
                </h3>
                <p className="text-xs text-slate-600 mt-0.5 font-mono tabular-nums">
                  {sweep.totalConfigsEvaluated} configs · Total Trials N={sweep.cumulativeTrialsN} · CSCV PBO{' '}
                  {(sweep.cscvPbo * 100).toFixed(1)}% ({sweep.pboPass ? 'PASS <=5%' : 'FAIL >5%'}) · Best DSR{' '}
                  {(sweep.bestDsrProb * 100).toFixed(1)}%
                </p>
              </div>
              <span className="text-xs font-mono font-semibold text-emerald-700">
                Chan Truncation: {sweep.chanTruncationInvariantPass ? 'PASS' : 'FAIL'} · Params {sweep.paramBudgetCount}/5 (
                {sweep.dataPointsPerParam} bars/param)
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-600 font-sans font-semibold">
                    <th className="py-1.5 pr-2">Fast LB \ Dead-Band</th>
                    {[0.1, 0.2, 0.3].map((db) => (
                      <th key={db} className="py-1.5 px-2 text-right">
                        ±{Math.round(db * 100)}% Band
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {[7, 14, 21, 30, 45].map((flb) => (
                    <tr key={flb}>
                      <td className="py-1.5 pr-2 font-semibold text-slate-900">{flb}d Fast</td>
                      {[0.1, 0.2, 0.3].map((db) => {
                        const cell = sweep.heatmapCells.find(
                          (c) => c.fastLb === flb && Math.abs(c.deadBand - db) < 0.01
                        );
                        const sr = cell?.sharpe ?? 0;
                        const bgClass =
                          sr >= 1.0
                            ? 'bg-emerald-50 text-emerald-800'
                            : sr >= 0.4
                              ? 'bg-slate-50 text-slate-900'
                              : 'bg-red-50/70 text-red-700';
                        return (
                          <td key={db} className={`py-1.5 px-2 text-right ${bgClass}`}>
                            SR {sr.toFixed(2)} (DSR {((cell?.dsrProb ?? 0) * 100).toFixed(0)}%)
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        ) : null}

        <section className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
          {cascade ? (
            <div className="space-y-2 pb-3 border-b border-slate-100">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">{cascade.name}</h3>
                <span className="text-xs font-mono font-semibold text-amber-700">{cascade.verdict}</span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
                <div>
                  <div className="text-slate-500 font-sans">OI-Flush Triggers</div>
                  <div className="font-bold text-slate-900 mt-0.5">{cascade.cascadeTriggers}</div>
                </div>
                <div>
                  <div className="text-slate-500 font-sans">Rising-OI Blocked</div>
                  <div className="font-bold text-slate-900 mt-0.5">{cascade.blockedRisingOiCount}</div>
                </div>
                <div>
                  <div className="text-slate-500 font-sans">Status</div>
                  <div className="font-bold text-slate-900 mt-0.5">{cascade.status}</div>
                </div>
              </div>
              <p className="text-xs text-slate-600 leading-relaxed">{cascade.note}</p>
            </div>
          ) : null}

          {intelligence ? (
            <div className="space-y-2">
              <h3 className="text-sm font-semibold text-slate-900">
                Information Bars Summary (1m BTCUSDT Volume &amp; Dollar Bars)
              </h3>
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-600 font-sans font-semibold">
                    <th className="py-1.5 pr-2">Bar Type</th>
                    <th className="py-1.5 px-2 text-right">Threshold</th>
                    <th className="py-1.5 px-2 text-right">Bars</th>
                    <th className="py-1.5 px-2 text-right">Mean Dur</th>
                    <th className="py-1.5 pl-2 text-right">Kurtosis</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {intelligence.informationBars.map((ib) => (
                    <tr key={ib.barType}>
                      <td className="py-1.5 pr-2 font-sans font-medium text-slate-900 capitalize">
                        {ib.barType} Bars
                      </td>
                      <td className="py-1.5 px-2 text-right">{ib.thresholdLabel}</td>
                      <td className="py-1.5 px-2 text-right">{ib.outputBars}</td>
                      <td className="py-1.5 px-2 text-right">{ib.meanDurationMinutes}m</td>
                      <td className="py-1.5 pl-2 text-right">{ib.returnKurtosis.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}
