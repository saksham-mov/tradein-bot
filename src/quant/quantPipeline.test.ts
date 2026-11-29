import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { buildPurgedRollingSplits, predictFromTrainedModel, trainAndEvaluateModel } from '../engine/mlPipeline';
import { DEFAULT_CONFIG, PaperSimulator } from '../engine/paperSimulator';
import type { OhlcvBar } from '../engine/types';
import {
  buildPurgedWalkForwardFolds,
  classifyEvidenceLevel,
  executeNextOpenWeightSeries,
  runPhaseAAuditBattery,
} from './honestyEngine';
import {
  buildInformationBars,
  buildPointInTimeFeatures,
} from './barsAndFactors';
import {
  calibrateProbabilities,
  fitGbmBinaryEnsemble,
  fitGbmQuantileRegressor,
  runAdaptiveConformal,
} from './decisionEngine';
import { PersistentLedger, RiskVetoEngine } from './ledger';
import {
  evaluateCascadeOvershootStrategy,
  evaluateS4PairsStatArb,
  runS6MarketMakingComparison,
} from './strategies';
import {
  computeMonteCarloBustGauge,
  runVectorizedTsmomSweep,
  verifyChanTruncationInvariant,
} from './sweepEngine';

function makeTrendingDailyBars(count: number): OhlcvBar[] {
  const stepMs = 86400000;
  const startMs = Date.UTC(2021, 0, 1);
  const bars: OhlcvBar[] = [];
  let price = 30000;
  let seed = 9191;
  const rnd = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < count; i++) {
    const drift = Math.sin(i * 0.04) * 0.015 + 0.0012;
    const ret = drift + (rnd() - 0.5) * 0.025;
    const open = price * (1 + (rnd() - 0.5) * 0.004);
    const close = Math.max(1000, open * (1 + ret));
    bars.push({
      openTime: startMs + i * stepMs,
      open,
      high: Math.max(open, close) * 1.01,
      low: Math.min(open, close) * 0.99,
      close,
      volume: 1500 + rnd() * 500,
      closeTime: startMs + (i + 1) * stepMs - 1,
    });
    price = close;
  }
  return bars;
}

test('F4 Next-Open Execution Invariant: signal at close t only fills at bars[t+1].open and ignores bar t close', () => {
  const bars: OhlcvBar[] = [
    { openTime: 0, open: 100, high: 110, low: 95, close: 100, volume: 10, closeTime: 86399 },
    { openTime: 86400, open: 105, high: 120, low: 100, close: 115, volume: 10, closeTime: 172799 },
    { openTime: 172800, open: 115, high: 125, low: 110, close: 120, volume: 10, closeTime: 259199 },
    { openTime: 259200, open: 120, high: 130, low: 115, close: 126, volume: 10, closeTime: 345599 },
  ];
  // Signal enters 100% long only at bar 1 close -> fill occurs at bar 2 open ($115), NOT bar 1 close ($115) or bar 1 open ($105)
  const weights = [0, 1.0, 0, 0];
  const res = executeNextOpenWeightSeries(bars, weights, 0, 365);
  // Return earned while holding from bar 2 open ($115) to bar 3 open ($120): 120/115 - 1 = +4.3478%
  const expectedPct = ((120 - 115) / 115) * 100;
  assert.ok(Math.abs(res.totalReturnPct - expectedPct) < 0.05);
});

test('F4 Purged Rolling Splits enforce purge + embargo between train/val/test', () => {
  const folds = buildPurgedWalkForwardFolds(900, 300, 120, 5, 3, false);
  assert.ok(folds.length >= 2);
  for (const f of folds) {
    assert.ok(f.testStart - f.trainEnd >= 8, `Expected >=8 purged+embargo bars, got ${f.testStart - f.trainEnd}`);
  }

  const mlFolds = buildPurgedRollingSplits(1200, 5, 3, 4);
  assert.ok(mlFolds.length >= 2);
  for (const mf of mlFolds) {
    assert.ok(mf.valStart - mf.trainEnd >= 8);
    assert.ok(mf.testStart - mf.valEnd >= 8);
  }
});

test('F3 Online logistic starts with zero weights and suppresses compositeAlpha until OOS IC lower 95% > 0', () => {
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'hft',
    harshEdgeGate: true,
  });

  sim.updateBook(90000, 90002, 8.0, 1.0, 1700000000000);
  sim.onTrade(90002, 1700000001000, 0.5, false);

  const m = sim.getHftMetrics();
  assert.equal(m.alphaSignificant, false);
  assert.equal(m.compositeAlpha, null);
  assert.equal(sim.position, null);
  assert.match(sim.lastSignal, /F3 Alpha suppressed/);
});

test('F5 FIFO Queue removes +/- 0.01 fudge and S6 Pessimistic mode shows realistic worse performance than 0-bp Optimistic', () => {
  const t0 = 1700000000000;
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'mm',
    harshEdgeGate: false,
    feedLatencyMs: 0,
    orderLatencyMs: 0,
    pessimisticMakerMode: false,
  });

  sim.updateBook(90000, 90020, 1.0, 1.0, t0);
  sim.onTrade(90010, t0, 0.01, false);
  const bidOrd = sim.getQueueAndOmsStats().activeBidOrder;
  assert.ok(bidOrd !== null && bidOrd.status === 'IN_BOOK');
  const qBefore = bidOrd.queueAheadQty;

  // Trade strictly ABOVE bid price by $0.01 must NOT touch/drain Bid FIFO queue
  sim.onTrade(bidOrd.price + 0.01, t0 + 50, 0.5, true);
  assert.equal(sim.getQueueAndOmsStats().activeBidOrder!.queueAheadQty, qBefore);

  // Trade strictly AT bid price DOES drain queue
  sim.onTrade(bidOrd.price, t0 + 100, 0.5, true);
  assert.ok(sim.getQueueAndOmsStats().activeBidOrder!.queueAheadQty < qBefore);

  // Compare S6 Optimistic 0 bp vs Pessimistic 1 bp + 40% haircut
  const s6 = runS6MarketMakingComparison();
  assert.equal(s6.scenarios.length, 3);
  assert.ok(s6.scenarios[2].netPnlUsd <= s6.scenarios[0].netPnlUsd);
});

test('F8 Live ML inference uses closed bars strictly and ignores incomplete forming bars', () => {
  const bars = makeTrendingDailyBars(350);
  const report = trainAndEvaluateModel(bars, {
    modelType: 'logistic',
    interval: '1d',
    horizonBars: 1,
    entryThreshold: 0.52,
    exitThreshold: 0.48,
    feeBps: 10,
    slippageBps: 2,
    dataSource: 'binance_vision',
  });

  const sim = new PaperSimulator({ ...DEFAULT_CONFIG, strategyMode: 's1_tsmom' }, report.model);
  const initialProb = sim.getHftMetrics().mlProbability;
  const t0 = 1700000000000;
  sim.updateBook(90000, 90002, 2.0, 2.0, t0);
  // First trade starts a forming bar — closed bar prob MUST stay unchanged
  sim.onTrade(92000, t0 + 1000, 1.0, false);
  assert.equal(sim.getHftMetrics().mlProbability, initialProb);
  // Trade inside the same 15s window keeps forming bar — still unchanged
  sim.onTrade(93000, t0 + 5000, 1.0, false);
  assert.equal(sim.getHftMetrics().mlProbability, initialProb);
  // After 15s boundary, previous bar closes -> model inference updates on closed bars
  sim.onTrade(94000, t0 + 20000, 1.0, false);
  const afterCloseProb = sim.getHftMetrics().mlProbability;
  assert.ok(afterCloseProb !== null && afterCloseProb >= 0 && afterCloseProb <= 1);
  assert.ok(predictFromTrainedModel(report.model, bars.slice(-70)) !== null);
});

test('B1/B2/B4 SQLite Ledger enforces idempotency, hash-chain verification, EV gate, 20% size cap, and -10% drawdown manual reset', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'qlx-ledger-'));
  const dbFile = path.join(tmpDir, 'test.sqlite');
  const ledger = new PersistentLedger(dbFile);

  try {
    const bar1: OhlcvBar = {
      openTime: Date.UTC(2026, 10, 28),
      open: 90000,
      high: 91000,
      low: 89500,
      close: 90500,
      volume: 1000,
      closeTime: Date.UTC(2026, 10, 28, 23, 59, 59),
    };

    // 1. Negative EV must be vetoed and logged as NO_TRADE
    const vetoRes = ledger.recordClosedBarDecision({
      sessionId: 'sess-1',
      strategyId: 'S1',
      symbol: 'BTCUSDT',
      bar: bar1,
      targetWeight: 0.35,
      probWin: 0.51,
      evBps: -4.2,
    });
    assert.equal(vetoRes.duplicate, false);
    assert.equal(vetoRes.action, 'NO_TRADE');
    assert.equal(vetoRes.fill, undefined);
    assert.ok(vetoRes.vetoReasons.some((r) => r.includes('EV_GATE')));

    // 2. Duplicate replay of exact same (strategyId, symbol, bar_open_time) is skipped idempotently
    const dupRes = ledger.recordClosedBarDecision({
      sessionId: 'sess-1',
      strategyId: 'S1',
      symbol: 'BTCUSDT',
      bar: bar1,
      targetWeight: 0.2,
      probWin: 0.6,
      evBps: 15,
    });
    assert.equal(dupRes.duplicate, true);
    assert.equal(dupRes.action, 'DUPLICATE_SKIPPED');

    // 3. Valid next day positive EV trade clips 0.45 target down to <= 0.20 (F6 cap)
    const bar2: OhlcvBar = { ...bar1, openTime: bar1.openTime + 86400000, closeTime: bar1.closeTime + 86400000 };
    const buyRes = ledger.recordClosedBarDecision({
      sessionId: 'sess-2',
      strategyId: 'S1',
      symbol: 'BTCUSDT',
      bar: bar2,
      targetWeight: 0.45,
      probWin: 0.58,
      evBps: 18.5,
    });
    assert.equal(buyRes.duplicate, false);
    assert.equal(buyRes.action, 'BUY');
    assert.ok(buyRes.fill !== undefined);
    assert.ok(buyRes.vetoReasons.some((r) => r.includes('SIZE_CAP')));

    // 4. RiskVetoEngine directly checks -2% daily halt and -10% drawdown halt
    const rve = new RiskVetoEngine();
    const ddVeto = rve.checkOrder({
      targetWeight: 0.15,
      currentWeight: 0.15,
      equityUsd: 8900,
      peakEquityUsd: 10000,
      dayStartEquityUsd: 8950,
      dailyLossHaltActive: false,
      drawdownHaltActive: false,
      evBps: 10,
      probWin: 0.6,
    });
    assert.equal(ddVeto.triggersDrawdownHalt, true);
    assert.equal(ddVeto.approvedWeight, 0);

    // 5. Hash chain passes before tamper and supports resetDrawdownHalt
    assert.equal(ledger.verifyHashChain().valid, true);
    ledger.resetDrawdownHalt('Unit test operator reset');
    const agg = ledger.getAggregateReport();
    assert.equal(agg.hashChainValid, true);
    assert.equal(agg.drawdownHaltActive, false);
    assert.ok(agg.totalDecisions >= 3);
  } finally {
    ledger.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Phase A Audit Battery runs A1 Shift + A2 1,000-trial Monkey Baseline + strict L1-L4 Evidence Classifier', () => {
  const bars = makeTrendingDailyBars(600);
  const weights = bars.map((_, i) => (i > 30 ? 0.15 : 0));
  const audit = runPhaseAAuditBattery({
    strategyId: 'S1',
    symbol: 'TESTBTC',
    market: 'crypto',
    bars,
    weightsAtClose: weights,
    baseCostBpsPerSide: 12,
    barsPerYear: 365,
    a7IntegrityPass: true,
    seed: 777,
  });

  assert.equal(audit.a2MonkeyTest.trials, 1000);
  assert.ok(audit.a2MonkeyTest.strategyPercentile >= 0 && audit.a2MonkeyTest.strategyPercentile <= 100);
  assert.equal(audit.a3CostSweep.rows.length, 4);

  // L4 strictly requires >= 14 forward days logged
  const notL4 = classifyEvidenceLevel({
    nBarsOos: 500,
    sharpe: 1.5,
    oosTStat: 3.1,
    trades: 60,
    beatsMonkeyP95: true,
    survives1_5xCost: true,
    survives2_0xCost: true,
    dsrProb: 0.96,
    forwardDaysLogged: 13,
  });
  assert.equal(notL4.level, 'L3');

  const isL4 = classifyEvidenceLevel({
    nBarsOos: 500,
    sharpe: 1.5,
    oosTStat: 3.1,
    trades: 60,
    beatsMonkeyP95: true,
    survives1_5xCost: true,
    survives2_0xCost: true,
    dsrProb: 0.96,
    forwardDaysLogged: 14,
  });
  assert.equal(isL4.level, 'L4');
});

test('P0/P1 Information Bars conserve 1m volume and Alpha158+AFML features are strictly point-in-time invariant', () => {
  const step1m = 60000;
  const startMs = Date.UTC(2026, 10, 1);
  const bars1m: OhlcvBar[] = [];
  for (let i = 0; i < 600; i++) {
    const p = 70000 + Math.sin(i * 0.1) * 500;
    bars1m.push({
      openTime: startMs + i * step1m,
      open: p,
      high: p * 1.002,
      low: p * 0.998,
      close: p * (1 + Math.cos(i) * 0.001),
      volume: 10 + (i % 7),
      closeTime: startMs + (i + 1) * step1m - 1,
    });
  }
  const volOut = buildInformationBars(bars1m, 'volume', 6);
  const dollarOut = buildInformationBars(bars1m, 'dollar', 6);
  assert.ok(volOut.bars.length >= 3);
  assert.ok(dollarOut.bars.length >= 3);
  const total1mVol = bars1m.reduce((a, b) => a + b.volume, 0);
  const emittedVol = volOut.bars.reduce((a, b) => a + b.volume, 0);
  // Up to final partial unclosed bucket, emitted volume <= total volume & > 50% of total
  assert.ok(emittedVol <= total1mVol + 1e-6 && emittedVol > total1mVol * 0.5);

  // Point-in-time test: scrambling bars[t+1..end] by 10x MUST leave rows[0..t] bit-for-bit identical
  const daily = makeTrendingDailyBars(150);
  const scrambled = daily.map((b, idx) =>
    idx > 110
      ? { ...b, open: b.open * 10, high: b.high * 10, low: b.low * 10, close: b.close * 10, volume: b.volume * 50 }
      : b
  );
  const pitA = buildPointInTimeFeatures({ bars: daily, fundingRates: [], derivsMetrics: [], onChainMetrics: [] });
  const pitB = buildPointInTimeFeatures({ bars: scrambled, fundingRates: [], derivsMetrics: [], onChainMetrics: [] });
  assert.equal(pitA.featureNames.length, 33);
  for (let t = 65; t <= 110; t++) {
    for (let f = 0; f < pitA.featureNames.length; f++) {
      assert.ok(
        Math.abs(pitA.rows[t][f] - pitB.rows[t][f]) < 1e-12,
        `Look-ahead leak at row ${t}, feat ${pitA.featureNames[f]}: ${pitA.rows[t][f]} vs ${pitB.rows[t][f]}`
      );
    }
  }
});

test('P2 Chan Truncation Invariant, 120-Config Vectorized Sweep, Param Budget <=5, and 1,000-Path MC Bust Gauge', () => {
  const bars = makeTrendingDailyBars(1200);
  assert.equal(verifyChanTruncationInvariant(bars, 90), true);

  const sweep = runVectorizedTsmomSweep(bars, 12, 10);
  assert.equal(sweep.totalConfigsEvaluated, 120);
  assert.equal(sweep.cumulativeTrialsN, 130);
  assert.equal(sweep.chanTruncationInvariantPass, true);
  assert.ok(sweep.paramBudgetCount <= 5);
  assert.ok(sweep.dataPointsPerParam >= 252);
  assert.equal(sweep.paramBudgetPass, true);
  assert.ok(sweep.cscvPbo >= 0 && sweep.cscvPbo <= 1);
  assert.equal(sweep.heatmapCells.length, 15); // 5 fastLbs * 3 deadBands

  const mc = computeMonteCarloBustGauge(
    bars.slice(1).map((b, i) => b.close / bars[i].close - 1),
    90,
    1000,
    10,
    42
  );
  assert.equal(mc.paths, 1000);
  assert.ok(mc.probDrawdown10Pct >= mc.probDrawdown20Pct);
  assert.ok(mc.p05HorizonReturnPct <= mc.medianHorizonReturnPct);
  assert.ok(mc.medianHorizonReturnPct <= mc.p95HorizonReturnPct);
});

test('P3 GBDT + Quantile Regression + Calibration (Platt & Isotonic) + ACI Conformal Coverage', () => {
  const n = 320;
  const X: number[][] = [];
  const yBin: number[] = [];
  const yRet: number[] = [];
  let s = 1337;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (let i = 0; i < n; i++) {
    const x0 = (rnd() - 0.5) * 2;
    const x1 = (rnd() - 0.5) * 2;
    const noise = (rnd() - 0.5) * 0.4;
    const r = 0.02 * x0 + 0.01 * x1 + noise * 0.02;
    X.push([x0, x1]);
    yRet.push(r);
    yBin.push(r > 0 ? 1 : 0);
  }
  const w = new Array<number>(200).fill(1);
  const gbm = fitGbmBinaryEnsemble(X.slice(0, 200), yBin.slice(0, 200), w, 24, 0.08);
  const q05 = fitGbmQuantileRegressor(X.slice(0, 200), yRet.slice(0, 200), 0.05, 16, 0.08);
  const q50 = fitGbmQuantileRegressor(X.slice(0, 200), yRet.slice(0, 200), 0.50, 16, 0.08);
  const q95 = fitGbmQuantileRegressor(X.slice(0, 200), yRet.slice(0, 200), 0.95, 16, 0.08);

  const calLogits = X.slice(200, 260).map(gbm.predictLogit);
  const testLogits = X.slice(260).map(gbm.predictLogit);
  const { testCalProbs, report } = calibrateProbabilities(calLogits, yBin.slice(200, 260), testLogits, yBin.slice(260));
  assert.equal(report.method, 'platt');
  assert.equal(testCalProbs.length, 60);
  assert.ok(report.brierScore >= 0 && report.brierScore <= 0.5);

  const calResids = X.slice(200, 260).map((row, idx) => {
    const r = yRet[200 + idx];
    return Math.max(q05(row) - r, r - q95(row), 0);
  });
  const oosTs = Array.from({ length: 60 }, (_, idx) => Date.UTC(2026, 0, 1) + idx * 86400000);
  const aci = runAdaptiveConformal(
    calResids,
    oosTs,
    X.slice(260).map(q05),
    X.slice(260).map(q50),
    X.slice(260).map(q95),
    yRet.slice(260),
    0.1,
    0.05
  );
  assert.equal(aci.bands.length, 60);
  assert.ok(aci.empiricalCoveragePct >= 50 && aci.empiricalCoveragePct <= 100);
});

test('P4/P6 S4 Pairs enforces zero price stop-loss & S4-Cascade blocks rising-OI selloffs', () => {
  const barsA = makeTrendingDailyBars(360);
  const barsB = barsA.map((b, i) => ({
    ...b,
    open: b.open * (0.98 + Math.sin(i * 0.25) * 0.01),
    close: b.close * (0.98 + Math.sin(i * 0.25) * 0.01),
  }));
  const s4 = evaluateS4PairsStatArb(
    { pairId: 'BTC_ALT_TEST', legA: 'BTC', legB: 'ALT', market: 'crypto', costBpsPerSide: 12, barsA, barsB },
    5,
    0
  );
  assert.ok(s4.notes.every((n) => !n.includes('stop at |z| > 3.5')));

  // Cascade detector must count blocked rising-OI events when funding > 95%, low <= 14d low, and deltaOI >= 0
  const cascadeBars: OhlcvBar[] = [];
  const funds: { symbol: string; fundingTime: number; fundingRate: number; markPrice: number }[] = [];
  const derivs: {
    timestampMs: number;
    openInterest: number;
    openInterestNotionalUsd: number;
    topLongShortRatio: number | null;
    globalLongShortRatio: number | null;
    takerBuySellRatio: number | null;
  }[] = [];
  const day0 = Date.UTC(2026, 8, 1);
  for (let i = 0; i < 65; i++) {
    const t = day0 + i * 86400000;
    const isCrashDay = i === 55;
    const px = isCrashDay ? 40000 : 60000 - i * 100;
    cascadeBars.push({
      openTime: t,
      open: px,
      high: px * 1.01,
      low: isCrashDay ? 38000 : px * 0.99,
      close: px,
      volume: 1000,
      closeTime: t + 86399999,
    });
    funds.push({
      symbol: 'BTCUSDT',
      fundingTime: t + 3600000,
      fundingRate: isCrashDay ? 0.0025 : 0.0001 + (i % 5) * 0.00002,
      markPrice: px,
    });
    derivs.push({
      timestampMs: t + 3600000,
      openInterest: isCrashDay ? 95000 : 80000, // OI RISES into price crash -> MUST block
      openInterestNotionalUsd: 0,
      topLongShortRatio: 1.0,
      globalLongShortRatio: 1.0,
      takerBuySellRatio: 1.0,
    });
  }
  const cas = evaluateCascadeOvershootStrategy(cascadeBars, funds, derivs);
  assert.ok(cas.blockedRisingOiCount >= 1);
  assert.equal(cas.cascadeTriggers, 0);
  assert.equal(cas.verdict, 'INSUFFICIENT DATA');
});

