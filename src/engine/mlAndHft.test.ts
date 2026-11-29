import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeCausalFeaturesAt,
  predictFromTrainedModel,
  trainAndEvaluateModel,
} from './mlPipeline';
import { DEFAULT_CONFIG, PaperSimulator } from './paperSimulator';
import type { OhlcvBar } from './types';

function makeTestBars(count: number): OhlcvBar[] {
  const stepMs = 86400000;
  const startMs = 1600000000000;
  const bars: OhlcvBar[] = [];
  let price = 40000;
  let seed = 42;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < count; i++) {
    const open = price;
    const ret = Math.sin(i * 0.12) * 0.012 + (nextRand() - 0.49) * 0.02;
    const close = Math.max(5000, open * (1 + ret));
    const high = Math.max(open, close) * 1.008;
    const low = Math.min(open, close) * 0.992;
    bars.push({
      openTime: startMs + i * stepMs,
      open,
      high,
      low,
      close,
      volume: 1000 + i * 2 + nextRand() * 500,
      closeTime: startMs + (i + 1) * stepMs - 1,
    });
    price = close;
  }
  return bars;
}

test('causal feature computation has zero lookahead leakage', () => {
  const bars = makeTestBars(200);
  const f1 = computeCausalFeaturesAt(bars, 100);
  assert.ok(f1 !== null);
  assert.equal(f1.length, 12);

  const mutated = bars.map((b, i) =>
    i > 100
      ? { ...b, close: b.close * 3, high: b.high * 3, low: b.low * 3, volume: b.volume * 10 }
      : b
  );
  const f2 = computeCausalFeaturesAt(mutated, 100);
  assert.deepEqual(f1, f2);
});

test('5-year ML training produces calibrated model, backtest report, and live predictions', () => {
  const bars = makeTestBars(1825);

  const reportBoosted = trainAndEvaluateModel(bars, {
    modelType: 'boosted_stumps',
    interval: '1d',
    horizonBars: 1,
    entryThreshold: 0.52,
    exitThreshold: 0.48,
    feeBps: 10,
    slippageBps: 2,
    dataSource: 'binance_vision',
  });

  assert.equal(reportBoosted.totalBars, 1825);
  assert.ok(reportBoosted.trainSamples > reportBoosted.testSamples);
  assert.ok(reportBoosted.rocAuc >= 0 && reportBoosted.rocAuc <= 1);
  assert.equal(reportBoosted.featureImportances.length, 12);
  assert.equal(reportBoosted.equityCurve.length, reportBoosted.testSamples);
  assert.equal(reportBoosted.tradeCount, reportBoosted.longTrades + reportBoosted.shortTrades);

  const liveProb = predictFromTrainedModel(reportBoosted.model, bars.slice(-80));
  assert.ok(liveProb !== null && liveProb >= 0 && liveProb <= 1);

  const reportLogistic = trainAndEvaluateModel(bars, {
    modelType: 'logistic',
    interval: '1d',
    horizonBars: 1,
    entryThreshold: 0.52,
    exitThreshold: 0.48,
    feeBps: 10,
    slippageBps: 2,
    dataSource: 'binance_vision',
  });
  const logProb = predictFromTrainedModel(reportLogistic.model, bars.slice(-80));
  assert.ok(logProb !== null && logProb >= 0 && logProb <= 1);
});

test('HFT engine computes OBI, micro-price, TFI, cooldown, and opens/exits on microstructure shifts', () => {
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'hft',
    harshEdgeGate: false,
    hftEntryAlpha: 0.25,
    hftExitAlpha: -0.15,
    hftCooldownMs: 500,
    perTradeTakeProfit: 50,
    perTradeStopLoss: 50,
  });

  sim.updateBook(90000, 90002, 8.0, 1.0);
  assert.ok(sim.obi !== null && sim.obi > 0.7);
  assert.ok(sim.microPrice !== null && sim.microPrice > 90001);
  assert.ok(sim.microSkewBps !== null && sim.microSkewBps > 0);

  sim.onTrade(90002, 1700000001000, 0.5, false);
  assert.ok(sim.tfi !== null && sim.tfi > 0.5);
  assert.ok(sim.compositeAlpha !== null && sim.compositeAlpha >= 0.25);
  assert.ok(sim.position !== null);
  assert.equal(sim.position.side, 'long');
  assert.equal(sim.trades.length, 1);
  assert.equal(sim.trades[0].side, 'BUY (paper)');

  sim.updateBook(89998, 90000, 0.5, 9.0);
  sim.onTrade(89998, 1700000001200, 2.5, true);
  assert.equal(sim.position, null);
  assert.equal(sim.trades.length, 2);
  assert.equal(sim.trades[1].side, 'SELL (paper)');

  sim.updateBook(90000, 90002, 9.0, 0.5);
  sim.onTrade(90002, 1700000001300, 4.0, false);
  assert.equal(sim.position, null);
  assert.equal(sim.cooldownSkips, 1);
});

test('Hybrid ML + HFT engine gates entries using trained model probability', () => {
  const bars = makeTestBars(300);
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

  const lastClose = bars[bars.length - 1].close;

  const simProbe = new PaperSimulator(
    {
      ...DEFAULT_CONFIG,
      strategyMode: 'hybrid',
      hftEntryAlpha: 0.2,
    },
    report.model
  );
  simProbe.updateBook(lastClose - 1, lastClose + 1, 9.0, 0.5);
  simProbe.onTrade(lastClose, 1700000001000, 1.0, false);
  const prob = simProbe.getHftMetrics().mlProbability!;
  assert.ok(prob > 0 && prob < 1);

  // With harshEdgeGate: true and < 40 online OOS ticks, F3 suppresses unvalidated microstructure alpha
  const simGated = new PaperSimulator(
    {
      ...DEFAULT_CONFIG,
      strategyMode: 'hybrid',
      harshEdgeGate: true,
      hftEntryAlpha: 0.2,
    },
    report.model
  );
  simGated.updateBook(lastClose - 1, lastClose + 1, 9.0, 0.5);
  simGated.onTrade(lastClose, 1700000001000, 1.0, false);
  assert.equal(simGated.position, null);
  assert.equal(simGated.getHftMetrics().compositeAlpha, null);

  const simBlocked = new PaperSimulator(
    {
      ...DEFAULT_CONFIG,
      strategyMode: 'hybrid',
      harshEdgeGate: false,
      hftEntryAlpha: 0.2,
      mlEntryProb: Math.min(0.9999, prob + 0.1),
    },
    report.model
  );
  simBlocked.updateBook(lastClose - 1, lastClose + 1, 9.0, 0.5);
  simBlocked.onTrade(lastClose, 1700000001000, 1.0, false);
  assert.equal(simBlocked.position, null);
  assert.match(simBlocked.lastSignal, /ML regime filter holding/);

  const simAllowed = new PaperSimulator(
    {
      ...DEFAULT_CONFIG,
      strategyMode: 'hybrid',
      harshEdgeGate: false,
      hftEntryAlpha: 0.2,
      mlEntryProb: Math.max(0.01, prob - 0.1),
    },
    report.model
  );
  simAllowed.updateBook(lastClose - 1, lastClose + 1, 9.0, 0.5);
  simAllowed.onTrade(lastClose, 1700000001000, 1.0, false);
  assert.ok(simAllowed.position !== null);
  assert.equal(simAllowed.trades[0].side, 'BUY (paper)');
});

test('Random Forest 5Y ML pipeline trains calibrated trees and predicts live bars', () => {
  const bars = makeTestBars(1000);
  const reportRf = trainAndEvaluateModel(bars, {
    modelType: 'random_forest',
    interval: '1d',
    horizonBars: 1,
    entryThreshold: 0.52,
    exitThreshold: 0.48,
    feeBps: 10,
    slippageBps: 2,
    dataSource: 'binance_vision',
  });

  assert.equal(reportRf.modelType, 'random_forest');
  assert.ok(reportRf.model.forest && reportRf.model.forest.length === 20);
  assert.ok(reportRf.rocAuc >= 0 && reportRf.rocAuc <= 1);
  assert.equal(reportRf.featureImportances.length, 12);

  const rfProb = predictFromTrainedModel(reportRf.model, bars.slice(-80));
  assert.ok(rfProb !== null && rfProb >= 0 && rfProb <= 1);
});

test('ML-HFT computes Level-2 L5 OBI, Depth Ratio, VOI, Rise Ratio, and fits online rolling learner', () => {
  const sim = new PaperSimulator({ ...DEFAULT_CONFIG, strategyMode: 'hft' });

  sim.updateDepth(
    [
      [90000, 5.0],
      [89999, 4.0],
      [89998, 3.0],
      [89997, 2.5],
      [89996, 2.0],
    ],
    [
      [90001, 0.5],
      [90002, 0.6],
      [90003, 0.8],
      [90004, 1.0],
      [90005, 1.2],
    ]
  );

  assert.ok(sim.obiL5 !== null && sim.obiL5 > 0.5);
  assert.ok(sim.depthRatio !== null && sim.depthRatio > 0.5);

  for (let i = 0; i < 15; i++) {
    sim.updateBook(90000 + i * 0.5, 90001 + i * 0.5, 4.0 + i * 0.2, 1.0);
  }

  const metrics = sim.getHftMetrics();
  assert.ok(metrics.voi !== null && metrics.voi > 0);
  assert.ok(metrics.riseRatio !== null && metrics.riseRatio > 0.8);
  assert.ok(metrics.onlineMlProb !== null && metrics.onlineMlProb > 0 && metrics.onlineMlProb < 1);
  assert.ok(metrics.onlineSamples >= 5);
});

test('Market Maker mode models feed/order latency, FIFO queue depletion, and passive Maker fills', () => {
  const t0 = 1700000000000;
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'mm',
    harshEdgeGate: false,
    directionMode: 'both',
    feedLatencyMs: 50,
    orderLatencyMs: 70, // 120ms total simulated wire delay
    mmHalfSpreadBps: 1.0,
    perTradeTakeProfit: 50,
    perTradeStopLoss: 50,
  });

  // Initial BBO with 1.0 BTC queue ahead on bid and ask
  sim.updateBook(90000, 90020, 1.0, 1.0, t0);
  sim.onTrade(90010, t0, 0.1, false);

  // Quotes should be in-flight (PENDING_SUBMIT) before 120ms elapses
  let qo = sim.getQueueAndOmsStats();
  assert.ok(qo.activeBidOrder !== null);
  assert.equal(qo.activeBidOrder.status, 'PENDING_SUBMIT');
  assert.equal(sim.position, null);

  // Trade hits bid price while order is STILL in-flight (t0 + 40ms < t0 + 120ms) -> must NOT fill!
  sim.onTrade(89980, t0 + 40, 2.0, true);
  assert.equal(sim.position, null);

  // Advance past 120ms latency -> orders transition to IN_BOOK with FIFO queueAheadQty
  sim.updateBook(90000, 90020, 0.8, 0.8, t0 + 150);
  qo = sim.getQueueAndOmsStats();
  assert.equal(qo.activeBidOrder?.status, 'IN_BOOK');

  // Partial sell trade at bid price reduces queue ahead without immediate fill
  const bidPrice = qo.activeBidOrder!.price;
  sim.onTrade(bidPrice, t0 + 180, 0.3, true);
  assert.equal(sim.position, null);
  assert.ok((sim.getQueueAndOmsStats().activeBidOrder?.queueAheadQty ?? 1) < 0.8);

  // Trade crosses / sweeps remaining queue on Bid -> triggers passive MAKER Long fill!
  sim.onTrade(bidPrice - 5, t0 + 220, 1.0, true);
  const filledPos = sim.position as { side: 'long' | 'short' } | null;
  assert.ok(filledPos !== null);
  assert.equal(filledPos.side, 'long');
  assert.equal(sim.trades[0].liquidity, 'MAKER');
  assert.equal(sim.trades[0].latencyMs, 120);
  assert.equal(sim.getQueueAndOmsStats().makerFills, 1);
});

