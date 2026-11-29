import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadRealHistoricalUniverse } from '../src/quant/dataPipeline';
import { buildFullIntelligenceReport } from '../src/quant/decisionEngine';
import { PersistentLedger } from '../src/quant/ledger';
import {
  buildCombinedPortfolioReport,
  evaluateCascadeOvershootStrategy,
  evaluateS1Tsmom,
  evaluateS2CrossSectional,
  evaluateS3MetaLabelOverlay,
  evaluateS4PairsStatArb,
  evaluateS5FundingCarry,
  runS6MarketMakingComparison,
} from '../src/quant/strategies';
import { computeMonteCarloBustGauge, runVectorizedTsmomSweep } from '../src/quant/sweepEngine';
import type {
  BacktestVsPaperDiffReport,
  CascadeStrategyReport,
  EvidenceLevel,
  IntelligenceReport,
  StrategyEvaluationResult,
  SummaryVerdictsArtifact,
  SweepHeatmapReport,
} from '../src/quant/types';

function rankLevel(lv: EvidenceLevel): number {
  return lv === 'L4' ? 4 : lv === 'L3' ? 3 : lv === 'L2' ? 2 : 1;
}

function writeJson(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2), 'utf8');
}

function writeMarkdownReports(params: {
  rootDir: string;
  summary: SummaryVerdictsArtifact;
  allStrategies: StrategyEvaluationResult[];
  s6Report: ReturnType<typeof runS6MarketMakingComparison>;
  portfolio: ReturnType<typeof buildCombinedPortfolioReport>;
  ledgerReport: ReturnType<PersistentLedger['getAggregateReport']>;
  intelligence: IntelligenceReport;
  sweep: SweepHeatmapReport;
  cascade: CascadeStrategyReport;
  diff: BacktestVsPaperDiffReport;
}): void {
  const { rootDir, summary, allStrategies, s6Report, portfolio, ledgerReport, intelligence, sweep, cascade, diff } = params;
  const stratDir = path.join(rootDir, 'STRATEGY_REPORTS');
  fs.mkdirSync(stratDir, { recursive: true });

  // 1. AUDIT_REPORT.md
  const aLines: string[] = [
    '# QuantLab X — Phase A Audit Battery & F1–F8 Remediation Report',
    '',
    `- **Generated**: ${summary.generatedAtIso}`,
    `- **Headline Verdict**: **${summary.headlineVerdict}** (Highest Evidence Tier: \`${summary.highestEvidenceLevel}\`)`,
    `- **Honest Trial Count (DSR N)**: \`${summary.honestTotalTrialsN}\``,
    `- **L4 14-Day Forward Paper Requirement**: \`${summary.forwardDaysLogged} / ${summary.l4RequiredDays} UTC days\` (${summary.l4Met ? 'MET' : 'NOT YET MET'})`,
    '',
    '## Audit Findings Closure (F1–F8)',
    '',
    '| ID | Status | Summary |',
    '|---|---|---|',
    ...Object.entries(summary.findingsClosed).map(
      ([id, f]) => `| **${id}** | \`${f.status}\` | ${f.summary} |`
    ),
    '',
    '## Phase A Battery (A1–A7) Across Strategies & Assets',
    '',
    '| Strategy | Asset / Pair | Level | OOS Sharpe | 95% Boot CI | A1 Shift Ratio | A2 Monkey P95 | Survives 1.5x | Survives 2.0x | Trades | Max Single Share | DSR Prob |',
    '|---|---|---|---:|---|---:|---|---|---|---:|---:|---:|',
    ...allStrategies.map((s) => {
      const a = s.audit;
      return `| ${s.strategyId} | ${s.symbol} | ${s.evidenceLevel} | ${s.sharpe.toFixed(2)} | [${s.bootstrapSharpeCi[0].toFixed(2)}, ${s.bootstrapSharpeCi[1].toFixed(2)}] | ${(a.a1ShiftTest.decayRatio * 100).toFixed(0)}% | ${a.a2MonkeyTest.beatsP95 ? `YES (${a.a2MonkeyTest.strategyPercentile.toFixed(0)}%)` : `NO (p95=${a.a2MonkeyTest.monkeyP95Sharpe.toFixed(2)})`} | ${a.a3CostSweep.survives1_5x ? 'YES' : 'NO'} | ${a.a3CostSweep.survives2_0x ? 'YES' : 'NO'} | ${s.trades} | ${a.a5TradeQuality.maxSingleTradeSharePct.toFixed(1)}% | ${(s.dsrProb * 100).toFixed(1)}% |`;
    }),
    '',
    '## A7 Data Integrity Audit',
    '',
    '| Dataset | Source | Bars | Start | End | Bad OHLC | Gaps | Status |',
    '|---|---|---:|---|---|---:|---:|---|',
    ...summary.dataIntegritySummary.map(
      (d) =>
        `| ${d.symbol} | ${d.source} | ${d.barCount} | ${d.startIso} | ${d.endIso} | ${d.badOhlcBars} | ${d.gapCount} | ${d.clean ? 'CLEAN' : 'FLAGGED'} |`
    ),
    '',
    '## S6 Simulation-Only Market Making Cost & Haircut Sensitivity (F5 Fixed)',
    '',
    `> ${s6Report.warning}`,
    '',
    '| Scenario | Maker Fee (bps) | Adverse Haircut | Fills | Net PnL ($) | EV/Fill (bps) | Win Rate |',
    '|---|---:|---:|---:|---:|---:|---:|',
    ...s6Report.scenarios.map(
      (sc) =>
        `| ${sc.label} | ${sc.makerFeeBps.toFixed(1)} | ${sc.adverseSelectionHaircutPct}% | ${sc.fills} | ${sc.netPnlUsd >= 0 ? '+' : '-'}$${Math.abs(sc.netPnlUsd).toFixed(2)} | ${sc.evPerFillBps >= 0 ? '+' : ''}${sc.evPerFillBps.toFixed(2)} | ${sc.winRatePct.toFixed(1)}% |`
    ),
    '',
  ];
  fs.writeFileSync(path.join(rootDir, 'AUDIT_REPORT.md'), aLines.join('\n'), 'utf8');

  // Helper to emit per-strategy Markdown reports
  const writeStratReport = (
    filename: string,
    title: string,
    subset: StrategyEvaluationResult[],
    description: string,
    knownWeaknesses: string[],
    killCriteria: string[]
  ) => {
    const lines: string[] = [
      `# ${title}`,
      '',
      description,
      '',
      '## Out-of-Sample Walk-Forward Results',
      '',
      '| Asset / Pair | Status | Evidence Tier | OOS Bars | Trades | Total Ret % | OOS Sharpe | 95% Boot CI | Max DD % | NW t-stat | DSR Prob |',
      '|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|',
      ...subset.map(
        (s) =>
          `| ${s.symbol} | **${s.status}** (${s.verdict}) | \`${s.evidenceLevel}\` | ${s.nBarsOos} | ${s.trades} | ${s.totalReturnPct >= 0 ? '+' : ''}${s.totalReturnPct.toFixed(2)}% | ${s.sharpe.toFixed(3)} | [${s.bootstrapSharpeCi[0].toFixed(2)}, ${s.bootstrapSharpeCi[1].toFixed(2)}] | -${s.maxDrawdownPct.toFixed(2)}% | ${s.oosTStat.toFixed(2)} | ${(s.dsrProb * 100).toFixed(1)}% |`
      ),
      '',
    ];

    for (const s of subset) {
      lines.push(`### ${s.symbol} — Fold & Audit Breakdown`, '');
      for (const n of s.notes) lines.push(`- ${n}`);
      if (s.folds.length > 0) {
        lines.push(
          '',
          '| Fold | Train Window | Test Window | Purged Bars | Selected Config | OOS Return | OOS Sharpe | Trades |',
          '|---:|---|---|---:|---|---:|---:|---:|',
          ...s.folds.map(
            (f) =>
              `| ${f.foldIndex} | ${f.trainStartIso}..${f.trainEndIso} | ${f.testStartIso}..${f.testEndIso} | ${f.purgedBars} | ${f.selectedParamLabel} | ${f.oosReturnPct >= 0 ? '+' : ''}${f.oosReturnPct.toFixed(2)}% | ${f.oosSharpe.toFixed(2)} | ${f.trades} |`
          )
        );
      }
      lines.push('');
    }

    lines.push('## Known Weaknesses', ...knownWeaknesses.map((w) => `- ${w}`), '');
    lines.push('## Kill Criteria', ...killCriteria.map((k) => `- ${k}`), '');
    fs.writeFileSync(path.join(stratDir, filename), lines.join('\n'), 'utf8');
  };

  writeStratReport(
    'S1_TSMOM.md',
    'S1: Daily Vol-Targeted Time-Series Momentum',
    allStrategies.filter((s) => s.strategyId === 'S1'),
    'Multi-horizon (1/3/6m) daily time-series momentum executed strictly at next-bar open with weekly rebalance, 0.25 dead-band, 20% single-asset cap, and causal 2-state HMM volatility damper.',
    [
      'Crypto bidirectional momentum suffers whipsaw drawdowns during sharp V-shaped reversals and sideways ranges.',
      'NSE equities are tested long-only (no retail shorting) and exclude delisted tickers (survivorship limitation).',
    ],
    [
      'Retire immediately if rolling 90-day OOS Sharpe drops below 0 or loses edge at 1.5x transaction cost.',
      'Halt trading if portfolio drawdown reaches 10% (manual reset required) or daily loss reaches 2%.',
    ]
  );

  writeStratReport(
    'S2_XSMOM.md',
    'S2: Weekly Cross-Sectional Momentum',
    allStrategies.filter((s) => s.strategyId === 'S2'),
    'Weekly rebalanced cross-sectional rank (14/21/30d return skipping last 1d) on top liquid Binance USDT pairs (long top quartile / short bottom quartile) and NSE top-10 (long-only top quartile).',
    [
      'Current Binance top-volume universe carries survivorship bias by construction.',
      'Shorting illiquid altcoins exposes the portfolio to synchronous short-squeeze spikes.',
    ],
    [
      'Prompt C.2 mandatory kill switch: Automatically marked DEAD if transaction costs absorb > 40% of gross profits or net OOS return <= 0.',
    ]
  );

  writeStratReport(
    'S3_METALABEL.md',
    'S3: Triple-Barrier Meta-Labeling Overlay on S1',
    allStrategies.filter((s) => s.strategyId === 'S3'),
    'Casual regularized logistic secondary model trained exclusively on purged folds using triple-barrier (+2σ profit-take / -2σ stop / 10-bar expiry) labels to scale S1 conviction proportionally to 2*P(win) - 1.',
    [
      'Meta-labeling shrinks sample trade count further and cannot invent edge where base S1 directional timing lacks robustness.',
    ],
    [
      'Do not deploy if S3 fails to beat base S1 OOS Sharpe cleanly after accounting for additional trial degrees of freedom.',
    ]
  );

  writeStratReport(
    'S4_PAIRS.md',
    'S4: Pairs Statistical Arbitrage (OLS Cointegration + OU Half-Life)',
    allStrategies.filter((s) => s.strategyId === 'S4'),
    'Monthly rolling OLS log-price hedge ratio tested strictly on training data for ADF unit-root rejection (p < 0.05) and Ornstein-Uhlenbeck half-life <= 20 days; enters |z| > 2, exits < 0.5, hard stops at |z| > 3.5.',
    [
      'Crypto pair relationships break structurally during idiosyncratic token rallies (regime shifts).',
      'Retires automatically on any fold failing ADF + half-life <= 20d criteria.',
    ],
    [
      'Automatic retirement triggered if fewer than 20% of monthly folds pass training cointegration gates.',
    ]
  );

  writeStratReport(
    'S5_CARRY.md',
    'S5: Delta-Neutral Perpetual Funding Carry',
    allStrategies.filter((s) => s.strategyId === 'S5'),
    'Historical study over real Binance FAPI 8-hour BTCUSDT perpetual funding rates: holds 1x long spot + 1x short perp only while 7-day rolling funding yield remains strictly positive above round-trip spot+perp entry costs.',
    [
      'Concentrated CEX counterparty/custody risk, auto-deleveraging (ADL), and rapid funding flip during sharp spot liquidations.',
      'Low independent trade-switch count (<30 switches) prevents blind parametric statistical generalization.',
    ],
    [
      'Exit perp leg if 7-day trailing average funding drops below 0 or margin headroom falls below 2x leverage cap.',
    ]
  );

  // 3. HONEST_STATUS.md (Prompt §8: per-strategy gate level, calibration status, DSR with trial count N, biggest weakness)
  const s1Btc = allStrategies.find((s) => s.strategyId === 'S1' && s.symbol === 'BTCUSDT');
  const honestLines: string[] = [
    '# QuantLab X v3 — Honest Quantitative Status Assessment',
    '',
    `- **Dataset Version**: \`${summary.datasetVersion ?? intelligence.datasetVersion}\``,
    `- **Headline Verdict**: **${summary.headlineVerdict}**`,
    `- **Highest Evidence Tier Reached**: \`${summary.highestEvidenceLevel}\``,
    `- **Cumulative DSR Trial Count (N)**: \`${summary.honestTotalTrialsN}\` (includes ${sweep.totalConfigsEvaluated} sweep configs)`,
    `- **L4 Live Forward Paper Streak**: \`${ledgerReport.forwardDaysElapsed} / ${ledgerReport.l4RequiredDays} days\` (**${ledgerReport.l4Met ? 'MET' : 'NOT MET'}**)`,
    '',
    '## Plain-Language Assessment',
    '',
    summary.headlineVerdict === 'PROMISING RESEARCH RESULT'
      ? `One or more strategies (led by S1 Daily TSMOM on ${s1Btc?.symbol ?? 'crypto'}) achieved positive out-of-sample risk-adjusted performance (Sharpe ${s1Btc?.sharpe.toFixed(2) ?? 'N/A'}) at L3 offline validation. However, real capital should NOT rely on this yet because L4 (at least 14 continuous wall-clock days of forward paper trading strictly matching expectations) is NOT YET MET (${ledgerReport.forwardDaysElapsed}/14 days logged).`
      : 'Across the audited Phase C universe, NO strategy satisfies all out-of-sample significance, monkey baseline (95th pct), 1.5x/2.0x cost survival, and cumulative Deflated Sharpe thresholds together. The honest verdict is NO DEMONSTRATED EDGE.',
    '',
    '## Calibration, Uncertainty, Sweep & Drift Status',
    '',
    `- **Calibration Status**: \`${intelligence.calibration.method}\` ECE=${intelligence.calibration.ece.toFixed(4)}, Brier=${intelligence.calibration.brierScore.toFixed(4)}, Max Bin Deviation=${intelligence.calibration.maxAbsDeviationFromDiag.toFixed(4)} (${intelligence.calibration.within05Tolerance ? 'within ±0.05 tolerance' : 'deviates >0.05 — monitor'})`,
    `- **ACI Conformal Intervals**: Empirical coverage \`${intelligence.latestForecast.aciEmpiricalCoveragePct}%\` vs \`${intelligence.latestForecast.aciTargetCoveragePct}%\` target over ${intelligence.latestForecast.aciSampleCount} OOS bars`,
    `- **Vectorized Sweep & PBO**: ${sweep.totalConfigsEvaluated} configs, CSCV PBO=${sweep.cscvPbo.toFixed(3)} (${sweep.pboPass ? 'PASS' : 'FAIL (>0.05)'}), Best Naive Sharpe=${sweep.bestNaiveSharpe.toFixed(2)}, Deflated DSR Prob (N=${sweep.cumulativeTrialsN})=${(sweep.bestDsrProb * 100).toFixed(1)}%`,
    `- **Chan Truncation Invariant & Budget**: Truncation=${sweep.chanTruncationInvariantPass ? 'PASS' : 'FAIL'}, Free Params=${sweep.paramBudgetCount}/5 (${sweep.dataPointsPerParam} bars/param)`,
    `- **Half-Kelly & Worst-Case Leverage Cap**: Half-Kelly=${(intelligence.riskSizing.halfKellyFraction * 100).toFixed(1)}%, Worst 1d Loss=-${intelligence.riskSizing.worstHistoricalDailyLossPct}%, Worst-Case Cap=${(intelligence.riskSizing.worstCaseLeverageCap * 100).toFixed(1)}%, Binding Cap=${(intelligence.riskSizing.bindingCapFraction * 100).toFixed(1)}%`,
    `- **Monte Carlo Bust Risk (90d, 1000 paths)**: P(DD>=10%)=${intelligence.monteCarloBust.probDrawdown10Pct}%, P(DD>=20%)=${intelligence.monteCarloBust.probDrawdown20Pct}%, Median 90d Ret=${intelligence.monteCarloBust.medianHorizonReturnPct}%`,
    `- **Derivs Cascade Overshoot**: ${cascade.status} (${cascade.verdict}) — ${cascade.note}`,
    `- **Backtest-vs-Paper Diff**: ${diff.signalMatches}/${diff.overlappingBars} aligned signals; mean expected EV ${diff.meanExpectedEvBps} bps vs realized cost ${diff.meanRealizedCostBps} bps`,
    `- **Drift Sentinels**: ADWIN=${intelligence.drift.adwinDetected ? 'TRIGGERED' : 'STABLE'}, Max PSI=${intelligence.drift.maxPsi} (${intelligence.drift.psiAlertLevel})`,
    `- **Portfolio Summary (S7)**: Combined Sharpe \`${portfolio.combinedSharpe.toFixed(2)}\`, Combined Return \`${portfolio.combinedReturnPct >= 0 ? '+' : ''}${portfolio.combinedReturnPct.toFixed(2)}%\`, Max DD \`-${portfolio.combinedMaxDrawdownPct.toFixed(2)}%\`, Honest Combined DSR (\`N=${portfolio.honestTotalTrialsN}\`) = \`${(portfolio.combinedDsrProb * 100).toFixed(1)}%\`.`,
    `- **Live Desk Persistence (B2/F2)**: \`${ledgerReport.totalDecisions}\` hash-chained decisions (\`${ledgerReport.noTradeDecisions}\` NO_TRADE/HOLD, \`${ledgerReport.vetoedDecisions}\` risk vetoes), \`${ledgerReport.totalFills}\` fills, Chain Integrity: \`${ledgerReport.hashChainValid ? 'VALID' : 'CORRUPTED'}\`.`,
    '',
    '## Biggest Remaining Weaknesses',
    '',
    '- Short forward wall-clock history (`< 14` continuous UTC days logged) prevents L4 validation.',
    '- Binance Futures Open Interest REST archive is capped at trailing 30 days until the daily archive cron (`syncDerivsArchive.ts`) accumulates multi-month history.',
    '- NSE cross-sectional & single-name backtests rely on current surviving symbols (survivorship limitation).',
    '',
  ];
  fs.writeFileSync(path.join(rootDir, 'HONEST_STATUS.md'), honestLines.join('\n'), 'utf8');
}

export async function runFullQuantPipeline(): Promise<{
  summary: SummaryVerdictsArtifact;
  s1: StrategyEvaluationResult[];
  s2: StrategyEvaluationResult[];
  s3: StrategyEvaluationResult[];
  s4: StrategyEvaluationResult[];
  s5: StrategyEvaluationResult;
  s6: ReturnType<typeof runS6MarketMakingComparison>;
  portfolio: ReturnType<typeof buildCombinedPortfolioReport>;
  intelligence: IntelligenceReport;
  sweep: SweepHeatmapReport;
  cascade: CascadeStrategyReport;
  diff: BacktestVsPaperDiffReport;
  ledgerReport: ReturnType<PersistentLedger['getAggregateReport']>;
}> {
  const rootDir = process.cwd();
  const ledger = new PersistentLedger(path.join(rootDir, 'data_store', 'paper_trader.sqlite'));

  try {
    const initialLedger = ledger.getAggregateReport();
    const initialForwardDays = initialLedger.forwardDaysElapsed;

    const universe = await loadRealHistoricalUniverse();

    // Honest cumulative trial count across ALL Phase C + ML + Sweep variants inspected
    const mlTrials = 9; // 3 model families x 3 configs in mlPipeline
    const s1Trials = 3 * universe.s1Assets.length;
    const s2Trials = 3 * (universe.s2NseUniverse.length >= 5 ? 2 : 1);
    const s3Trials = 2 * 2;
    const s4Trials = Math.max(1, universe.s4Pairs.length);
    const s5Trials = 1;
    const s6Trials = 3;
    const baseTrialsN = s1Trials + s2Trials + s3Trials + s4Trials + s5Trials + s6Trials + mlTrials;

    const btcAssetForSweep = universe.s1Assets.find((a) => a.symbol === 'BTCUSDT') ?? universe.s1Assets[0];
    const sweep = runVectorizedTsmomSweep(btcAssetForSweep.bars, btcAssetForSweep.costBpsPerSide, baseTrialsN);
    const honestTotalTrialsN = sweep.cumulativeTrialsN;

    // Evaluate S1 across all assets
    const s1Evaluations = universe.s1Assets.map((asset) =>
      evaluateS1Tsmom(asset, honestTotalTrialsN, Math.max(1, initialForwardDays))
    );
    const s1Results = s1Evaluations.map((e) => e.evalResult);

    // Evaluate S2 cross-sectional crypto & NSE
    const s2Results: StrategyEvaluationResult[] = [];
    if (universe.s2CryptoUniverse.length >= 5) {
      s2Results.push(
        evaluateS2CrossSectional(
          universe.s2CryptoUniverse,
          'crypto',
          12,
          honestTotalTrialsN,
          Math.max(1, initialForwardDays)
        )
      );
    }
    if (universe.s2NseUniverse.length >= 5) {
      s2Results.push(
        evaluateS2CrossSectional(
          universe.s2NseUniverse,
          'nse',
          30,
          honestTotalTrialsN,
          Math.max(1, initialForwardDays)
        )
      );
    }

    // Funding rate daily map for S3 overlay
    const fundingDailyMap = new Map<number, number>();
    for (const f of universe.s5Funding.fundingRates) {
      const dayTs = Math.floor(f.fundingTime / 86400000) * 86400000;
      fundingDailyMap.set(dayTs, (fundingDailyMap.get(dayTs) ?? 0) + f.fundingRate);
    }

    // Evaluate S3 Meta-Labeling overlay on BTCUSDT and ETHUSDT
    const s3Results: StrategyEvaluationResult[] = [];
    for (const sym of ['BTCUSDT', 'ETHUSDT']) {
      const assetIdx = universe.s1Assets.findIndex((a) => a.symbol === sym);
      if (assetIdx >= 0) {
        s3Results.push(
          evaluateS3MetaLabelOverlay(
            universe.s1Assets[assetIdx],
            s1Evaluations[assetIdx],
            fundingDailyMap,
            honestTotalTrialsN,
            Math.max(1, initialForwardDays)
          )
        );
      }
    }

    // Evaluate S4 Pairs Stat-Arb
    const s4Results = universe.s4Pairs.map((pair) =>
      evaluateS4PairsStatArb(pair, honestTotalTrialsN, Math.max(1, initialForwardDays))
    );

    // Evaluate S5 Funding Carry
    const s5Result = evaluateS5FundingCarry(
      universe.s5Funding,
      honestTotalTrialsN,
      Math.max(1, initialForwardDays)
    );

    // Evaluate S6 MM Study + Derivatives Cascade Overshoot Detector
    const s6Report = runS6MarketMakingComparison();
    const cascade = evaluateCascadeOvershootStrategy(
      btcAssetForSweep.bars,
      universe.s5Funding.fundingRates,
      universe.derivsMetrics
    );

    // Compute Intelligence Stack (Alpha158 Tearsheets, GBDT Calibration, ACI, ADWIN/PSI/KS Drift, Half-Kelly, MC Bust Gauge)
    const btcEvalObj = s1Evaluations.find((e) => e.evalResult.symbol === 'BTCUSDT') ?? s1Evaluations[0];
    const monteCarloBust = computeMonteCarloBustGauge(
      btcEvalObj.evalResult.dailyReturns.map((d) => d.ret),
      90,
      1000
    );
    const intelligence = buildFullIntelligenceReport({
      datasetVersion: universe.datasetVersion,
      btcBars: btcAssetForSweep.bars,
      btc1mBars: universe.btc1mBars,
      fundingRates: universe.s5Funding.fundingRates,
      derivsMetrics: universe.derivsMetrics,
      onChainMetrics: universe.onChainMetrics,
      monteCarloBust,
    });

    // Sync ONLY the single latest closed BTCUSDT bar into PersistentLedger (idempotent — zero backdating)
    const btcAssetIdx = universe.s1Assets.findIndex((a) => a.symbol === 'BTCUSDT');
    if (btcAssetIdx >= 0) {
      const btcAsset = universe.s1Assets[btcAssetIdx];
      const btcEval = s1Evaluations[btcAssetIdx];
      const latestBar = btcAsset.bars[btcAsset.bars.length - 1];
      const lastW = btcEval.oosWeights[btcEval.oosWeights.length - 1] ?? 0;
      const probWin = intelligence.latestForecast.pUpCalibrated;
      const q50Bps = intelligence.latestForecast.q50RetPct * 100;
      const evBps = Number((Math.sign(lastW) * q50Bps - btcAsset.costBpsPerSide * 2).toFixed(2));
      ledger.recordClosedBarDecision({
        sessionId: `daily-s1-btc-${new Date(latestBar.openTime).toISOString().slice(0, 10)}`,
        strategyId: 'S1',
        symbol: 'BTCUSDT',
        bar: latestBar,
        targetWeight: Number(lastW.toFixed(4)),
        probWin,
        evBps,
        quarterKellyCap: intelligence.riskSizing.bindingCapFraction,
        costBpsPerSide: btcAsset.costBpsPerSide,
      });
    }

    const backtestByDate = new Map<string, { weight: number; action: string }>();
    if (btcAssetIdx >= 0) {
      const btcBarsList = universe.s1Assets[btcAssetIdx].bars;
      const btcWs = s1Evaluations[btcAssetIdx].oosWeights;
      for (let i = Math.max(0, btcBarsList.length - 45); i < btcBarsList.length; i++) {
        const dIso = new Date(btcBarsList[i].openTime).toISOString().slice(0, 10);
        const w = btcWs[i] ?? 0;
        backtestByDate.set(dIso, {
          weight: w,
          action: Math.abs(w) < 1e-4 ? 'NO_TRADE' : w > 0 ? 'BUY' : 'SHORT',
        });
      }
    }
    const diff = ledger.computeBacktestVsPaperDiff(backtestByDate, 24.0);

    const ledgerReport = ledger.getAggregateReport();
    const actualForwardDays = ledgerReport.forwardDaysElapsed;

    const allStrategies: StrategyEvaluationResult[] = [
      ...s1Results,
      ...s2Results,
      ...s3Results,
      ...s4Results,
      s5Result,
    ];

    const portfolio = buildCombinedPortfolioReport(allStrategies, honestTotalTrialsN);

    let highestLevel: EvidenceLevel = 'L1';
    for (const s of allStrategies) {
      if (rankLevel(s.evidenceLevel) > rankLevel(highestLevel)) {
        highestLevel = s.evidenceLevel;
      }
    }

    const anyL3OrHigher = allStrategies.some(
      (s) => s.verdict === 'PROMISING RESEARCH RESULT' && (s.evidenceLevel === 'L3' || s.evidenceLevel === 'L4')
    );
    const headlineVerdict: SummaryVerdictsArtifact['headlineVerdict'] = anyL3OrHigher
      ? 'PROMISING RESEARCH RESULT'
      : 'NO DEMONSTRATED EDGE';

    const s1Btc = s1Results.find((s) => s.symbol === 'BTCUSDT') ?? s1Results[0];

    const warnings: string[] = [
      `L4 forward 14-day paper requirement is ${ledgerReport.l4Met ? 'MET' : 'NOT MET'} (${actualForwardDays}/${ledgerReport.l4RequiredDays} real UTC days recorded).`,
      `Honest DSR cumulative trial count N=${honestTotalTrialsN} across all Phase C strategies + ML families.`,
      s6Report.warning,
    ];
    if (headlineVerdict === 'NO DEMONSTRATED EDGE') {
      warnings.unshift(
        'HONEST VERDICT: NO DEMONSTRATED EDGE passes all statistical gates (OOS t-stat, monkey p95, 1.5x/2x cost survival, and DSR) across real multi-asset data.'
      );
    }

    const summary: SummaryVerdictsArtifact = {
      datasetVersion: universe.datasetVersion,
      generatedAtIso: new Date().toISOString(),
      headlineVerdict,
      highestEvidenceLevel: highestLevel,
      defaultStrategyId: 'S1',
      defaultStrategyStatus: s1Btc ? `${s1Btc.status} (${s1Btc.evidenceLevel})` : 'EXPERIMENTAL (L2)',
      honestTotalTrialsN,
      forwardDaysLogged: actualForwardDays,
      l4RequiredDays: ledgerReport.l4RequiredDays,
      l4Met: ledgerReport.l4Met,
      warnings,
      strategies: [
        ...allStrategies.map((s) => ({
          id: s.strategyId,
          name: s.name,
          symbol: s.symbol,
          evidenceLevel: s.evidenceLevel,
          status: s.status,
          verdict: s.verdict,
          oosSharpe: s.sharpe,
          bootstrapCi: s.bootstrapSharpeCi,
          oosTStat: s.oosTStat,
          trades: s.trades,
          returnPct: s.totalReturnPct,
          maxDdPct: s.maxDrawdownPct,
          survives1_5xCost: s.audit.a3CostSweep.survives1_5x,
          beatsMonkeyP95: s.audit.a2MonkeyTest.beatsP95,
          dsrProb: s.dsrProb,
        })),
        {
          id: 'S6',
          name: s6Report.name,
          symbol: 'BTCUSDT_MM_SIM',
          evidenceLevel: 'L1',
          status: 'EXPERIMENTAL',
          verdict: 'NO DEMONSTRATED EDGE',
          oosSharpe: 0,
          bootstrapCi: [0, 0],
          oosTStat: 0,
          trades: s6Report.scenarios[2]?.fills ?? 0,
          returnPct: 0,
          maxDdPct: 0,
          survives1_5xCost: false,
          beatsMonkeyP95: false,
          dsrProb: 0,
        },
      ],
      dataIntegritySummary: [
        ...universe.s1Assets.map((a) => a.integrity),
        universe.s5Funding.integrity,
      ],
      findingsClosed: {
        F1: {
          status: 'CLOSED',
          summary:
            'Default live desk strategy switched from tick scalping to S1 Daily TSMOM (20% max weight). Legacy tick/MM modes explicitly isolated as Experimental Sim-Only.',
        },
        F2: {
          status: 'CLOSED',
          summary:
            'Persistent SQLite ledger (node:sqlite) tracks all sessions, hash-chained decisions, risk vetoes, fills, and bootstrap CIs across restarts.',
        },
        F3: {
          status: 'CLOSED',
          summary:
            'Hardcoded online/factor weights zeroed; compositeAlpha suppressed whenever online OOS IC lower 95% <= 0; GBDT factor tearsheets enforce |RankIC|>=0.02 gate.',
        },
        F4: {
          status: 'CLOSED',
          summary:
            'True purged + embargoed rolling walk-forward folds with mandatory next-bar open execution and Chan truncation invariance enforced by unit tests.',
        },
        F5: {
          status: 'CLOSED',
          summary:
            'Removed ±0.01 queue fudge; added 40% pessimistic adverse-selection haircut mode; S6 study explicitly compares 0bp vs 1bp vs 1bp+40% haircut.',
        },
        F6: {
          status: 'CLOSED',
          summary:
            'Default trade size reduced from 100% to 20% equity cap with Half-Kelly + worst-case leverage cap + B4 -2% daily / -10% manual-reset halts.',
        },
        F7: {
          status: 'CLOSED',
          summary:
            'Backend Express API serves results/*.json and SQLite ledger; Verdict-first UI places gate verdicts, tearsheets, calibration, ACI, and bust risk on homepage.',
        },
        F8: {
          status: 'CLOSED',
          summary:
            'Live ML & S1 TSMOM bars exclude unclosed forming candles; historical feeds enforce complete-bar truncation and integrity checks (A7).',
        },
      },
    };

    const resultsDir = path.join(rootDir, 'results');
    writeJson(path.join(resultsDir, 'summary_verdicts.json'), summary);
    writeJson(
      path.join(resultsDir, 'audit_battery.json'),
      allStrategies.map((s) => ({
        strategyId: s.strategyId,
        symbol: s.symbol,
        evidenceLevel: s.evidenceLevel,
        status: s.status,
        audit: s.audit,
      }))
    );
    writeJson(path.join(resultsDir, 's1_tsmom.json'), s1Results);
    writeJson(path.join(resultsDir, 's2_xsmom.json'), s2Results);
    writeJson(path.join(resultsDir, 's3_metalabel.json'), s3Results);
    writeJson(path.join(resultsDir, 's4_pairs.json'), s4Results);
    writeJson(path.join(resultsDir, 's5_carry.json'), s5Result);
    writeJson(path.join(resultsDir, 's6_mm_research.json'), s6Report);
    writeJson(path.join(resultsDir, 'portfolio_combined.json'), portfolio);
    writeJson(path.join(resultsDir, 'intelligence_report.json'), intelligence);
    writeJson(path.join(resultsDir, 'sweep_report.json'), sweep);
    writeJson(path.join(resultsDir, 'cascade_detector.json'), cascade);
    writeJson(path.join(resultsDir, 'paper_backtest_diff.json'), diff);

    writeMarkdownReports({
      rootDir,
      summary,
      allStrategies,
      s6Report,
      portfolio,
      ledgerReport,
      intelligence,
      sweep,
      cascade,
      diff,
    });

    return {
      summary,
      s1: s1Results,
      s2: s2Results,
      s3: s3Results,
      s4: s4Results,
      s5: s5Result,
      s6: s6Report,
      portfolio,
      intelligence,
      sweep,
      cascade,
      diff,
      ledgerReport,
    };
  } finally {
    ledger.close();
  }
}

const isCli =
  typeof process !== 'undefined' &&
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isCli) {
  runFullQuantPipeline()
    .then((out) => {
      console.log(
        `[QuantLab X] Pipeline finished: verdict=${out.summary.headlineVerdict}, level=${out.summary.highestEvidenceLevel}, trialsN=${out.summary.honestTotalTrialsN}, forwardDays=${out.summary.forwardDaysLogged}/${out.summary.l4RequiredDays}`
      );
      process.exit(0);
    })
    .catch((err) => {
      console.error('[QuantLab X] Pipeline error:', err);
      process.exit(1);
    });
}
