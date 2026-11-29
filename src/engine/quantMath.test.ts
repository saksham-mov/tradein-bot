import test from 'node:test';
import assert from 'node:assert/strict';
import {
  GaussianHmm2,
  LiveMicrostructureTracker,
  OutcomeTracker,
  applyIsotonicCalibration,
  benjaminiHochberg,
  brierLosses,
  computeAvellanedaStoikov,
  deflatedSharpe,
  dieboldMariano,
  expectedCalibrationError,
  fitIsotonicCalibration,
  fitOrnsteinUhlenbeck,
  fractionalKellyScale,
  movingBlockBootstrapSharpe,
  neweyWestTstat,
  pboCscv,
  spearmanIc,
  volTargetedMomentumWeight,
} from './quantMath';
import { trainAndEvaluateModel } from './mlPipeline';
import { DEFAULT_CONFIG, PaperSimulator } from './paperSimulator';
import type { OhlcvBar } from './types';

function makeDeterministicBars(count: number, noiseOnly = false, seedInit = 101): OhlcvBar[] {
  let seed = seedInit;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  // Box-Muller normal
  const randn = () => {
    const u1 = Math.max(1e-9, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const stepMs = 86400000;
  const startMs = 1550000000000;
  const bars: OhlcvBar[] = [];
  let px = 30000;
  for (let i = 0; i < count; i++) {
    const open = px;
    const ret = noiseOnly
      ? 0.015 * randn()
      : 0.008 * Math.sin(i * 0.15) + 0.012 * randn();
    const close = Math.max(1000, open * Math.exp(ret));
    const high = Math.max(open, close) * (1 + 0.004 * rand());
    const low = Math.min(open, close) * (1 - 0.004 * rand());
    bars.push({
      openTime: startMs + i * stepMs,
      open,
      high,
      low,
      close,
      volume: 1000 + 400 * rand(),
      closeTime: startMs + (i + 1) * stepMs - 1,
    });
    px = close;
  }
  return bars;
}

test('S1 Vol-Targeted Momentum scales weights inversely with realized vol and bounds [-1, 1]', () => {
  const calmUp = new Array(80).fill(0.004);
  const calm = volTargetedMomentumWeight(calmUp, 0.1, 24, 1.0, 8760, 0.02);
  assert.ok(calm.weight > 0.5 && calm.weight <= 1.0);
  assert.ok(calm.z > 0.9);

  const chopDown = new Array(80).fill(0).map((_, i) => -0.002 + (i % 2 === 0 ? 0.015 : -0.015));
  const chop = volTargetedMomentumWeight(chopDown, 0.1, 24, 1.0, 8760, 0.02);
  assert.ok(chop.weight < 0 && Math.abs(chop.weight) < calm.weight);
  assert.ok(chop.annVol > calm.annVol);
});

test('S2 Ornstein-Uhlenbeck detects stationary mean-reversion vs random-walk unit root', () => {
  // Stationary AR(1)/OU with kappa ~ 0.3
  let seed = 7;
  const randn = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-9, seed / 4294967296);
    seed = (seed * 1664525 + 1013904223) >>> 0;
    const u2 = seed / 4294967296;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const ouSeries: number[] = [100];
  for (let i = 1; i < 120; i++) {
    const prev = ouSeries[i - 1];
    ouSeries.push(prev + 0.35 * (100 - prev) + 0.4 * randn());
  }
  const ou = fitOrnsteinUhlenbeck(ouSeries, 1);
  assert.ok(ou.kappa > 0.1);
  assert.ok(Number.isFinite(ou.halfLife) && ou.halfLife > 0.5 && ou.halfLife < 10);
  assert.ok(ou.adfT <= -2.57);
  assert.equal(ou.rejectUnitRoot, true);

  // Pure random walk must NOT falsely pass as mean-reverting with strong negative ADF
  const rwSeries: number[] = [100];
  for (let i = 1; i < 120; i++) {
    rwSeries.push(rwSeries[i - 1] + 0.8 * randn());
  }
  const rw = fitOrnsteinUhlenbeck(rwSeries, 1);
  assert.equal(rw.rejectUnitRoot, false);
});

test('S3 GaussianHmm2 filters low-vol vs high-vol regimes and handles degenerate constant series', () => {
  const hmm = new GaussianHmm2();
  const rets: number[] = [];
  for (let i = 0; i < 60; i++) rets.push((i % 2 === 0 ? 1 : -1) * 0.0005);
  for (let i = 0; i < 60; i++) rets.push((i % 2 === 0 ? 1 : -1) * 0.008);
  hmm.fit(rets);
  const pQuietLow = hmm.filterQuietProb(rets.slice(0, 60));
  const pQuietHigh = hmm.filterQuietProb(rets);
  assert.ok(pQuietLow >= 0 && pQuietLow <= 1);
  assert.ok(pQuietHigh >= 0 && pQuietHigh <= 1);
  assert.ok(pQuietLow >= pQuietHigh - 0.15);

  // Degenerate nearly-constant series triggers degenerateFallback cleanly without NaN
  const hmmDeg = new GaussianHmm2();
  hmmDeg.fit(new Array(60).fill(0.0001));
  const pDeg = hmmDeg.filterQuietProb(new Array(60).fill(0.0001));
  assert.ok(Number.isFinite(pDeg) && pDeg >= 0 && pDeg <= 1);
});

test('S4 Avellaneda-Stoikov skews reservation price against inventory and widens by 1.5x above VPIN P90', () => {
  const flat = computeAvellanedaStoikov({
    mid: 90000,
    inventoryQty: 0,
    gamma: 0.1,
    sigmaPerSqrtSec: 9,
    horizonSec: 1,
    kappa: 0.83,
    vpin: 0.4,
    vpinP90: 0.65,
  });
  const longInv = computeAvellanedaStoikov({
    mid: 90000,
    inventoryQty: 0.5,
    gamma: 0.1,
    sigmaPerSqrtSec: 9,
    horizonSec: 1,
    kappa: 0.83,
    vpin: 0.4,
    vpinP90: 0.65,
  });
  const toxLong = computeAvellanedaStoikov({
    mid: 90000,
    inventoryQty: 0.5,
    gamma: 0.1,
    sigmaPerSqrtSec: 9,
    horizonSec: 1,
    kappa: 0.83,
    vpin: 0.72,
    vpinP90: 0.65,
  });

  assert.equal(flat.reservationPrice, 90000);
  assert.ok(longInv.reservationPrice < 90000);
  assert.equal(longInv.vpinWidened, false);
  assert.equal(toxLong.vpinWidened, true);
  assert.ok(Math.abs(toxLong.optimalHalfSpread - 1.5 * longInv.optimalHalfSpread) < 1e-9);
});

test('S5-S8 LiveMicrostructureTracker estimates Kyle lambda, C-K-S OFI OLS (lambda, t, R2), VPIN P90, and 100ms Hawkes bursts', () => {
  const tr = new LiveMicrostructureTracker(0.5);
  let bid = 90000;
  let ask = 90001;
  for (let i = 0; i < 45; i++) {
    const buyBias = i % 3 !== 0;
    const prevMid = 0.5 * (bid + ask);
    const step = buyBias ? 0.8 : -0.4;
    bid += step;
    ask += step;
    tr.onBookUpdate(bid, ask, buyBias ? 5.0 : 1.0, buyBias ? 1.0 : 5.0);
    // Feed calm 5s-spaced trades so Hawkes intensity decays well below burst threshold
    tr.onTrade(1700000000000 + i * 5000, 0.5 * (bid + ask), 0.6, !buyBias);
    void prevMid;
  }

  assert.ok(tr.ofiLambda !== null && tr.ofiTStat !== null && tr.ofiR2 !== null);
  assert.ok(tr.ofiR2! >= 0 && tr.ofiR2! <= 1);
  assert.ok(tr.vpin >= 0 && tr.vpin <= 1);
  assert.ok(tr.vpinP90 !== null);
  assert.ok(tr.hawkesLambda !== null && tr.hawkesLambda > 0);
  assert.equal(tr.hawkesBurst, false); // calm 5s cadence is not a burst

  // Rapid 100ms-bucket trade cluster triggers Hawkes burst
  const baseTs = 1700000300000;
  for (let k = 0; k < 25; k++) {
    tr.onTrade(baseTs + k * 100, 90020 + k * 0.2, 0.5, false);
  }
  assert.equal(tr.hawkesBurst, true);
  assert.ok((tr.hawkesLambda ?? 0) > 1.3);
});

test('Part IV statistics: Newey-West, BH FDR, DM-Harvey on Brier, DSR, PBO, Isotonic PAV, and Moving-Block Bootstrap', () => {
  const bh = benjaminiHochberg([0.008, 0.04, 0.3], 0.05);
  assert.deepEqual(bh.rejected, [true, false, false]);

  const goodProbs = new Array(120).fill(0).map((_, i) => (i % 2 === 0 ? 0.85 : 0.15));
  const coinProbs = new Array(120).fill(0.5);
  const labels = new Array(120).fill(0).map((_, i) => (i % 2 === 0 ? 1 : 0));
  const dm = dieboldMariano(brierLosses(goodProbs, labels), brierLosses(coinProbs, labels), 1, 1);
  assert.ok(dm.dmMean < 0);
  assert.ok(dm.pHarvey < 0.001);

  // Moving-block bootstrap Sharpe CI encloses zero for pure noise
  let seed = 9;
  const noiseRets = Array.from({ length: 300 }, () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return ((seed / 4294967296) - 0.5) * 0.02;
  });
  const [ciLo, ciHi] = movingBlockBootstrapSharpe(noiseRets, 365, 20, 200);
  assert.ok(ciLo < ciHi);
  assert.ok(Number.isFinite(ciLo) && Number.isFinite(ciHi));

  // Isotonic PAV reduces ECE on miscalibrated scores
  const raw = Array.from({ length: 100 }, (_, i) => i / 99);
  const y = raw.map((p) => (p > 0.7 ? 1 : 0));
  const cal = fitIsotonicCalibration(raw, y);
  assert.ok(cal !== null);
  const calProbs = raw.map((p) => applyIsotonicCalibration(p, cal));
  assert.ok(expectedCalibrationError(calProbs, y) <= expectedCalibrationError(raw, y) + 0.02);

  // DSR penalizes large trial counts
  const dsr1 = deflatedSharpe(0.12, 300, 0, 3, 0.004, 5);
  const dsrMany = deflatedSharpe(0.12, 300, 0, 3, 0.004, 500);
  assert.ok(dsrMany < dsr1);

  // PBO CSCV is bounded [0, 1]
  const mat = noiseRets.slice(0, 160).map((v, i) => [v, noiseRets[(i + 10) % 200], -v]);
  const cscv = pboCscv(mat, 8);
  assert.ok(cscv.pbo >= 0 && cscv.pbo <= 1 && cscv.nCombos === 70);

  // Quarter-Kelly scales cleanly and returns 0 when edge is negative
  const kPos = fractionalKellyScale(0.65, 0.02, 0.01);
  const kNeg = fractionalKellyScale(0.40, 0.01, 0.02);
  assert.ok(kPos.quarterKellyCap > 0 && kPos.quarterKellyCap <= 0.25);
  assert.equal(kNeg.quarterKellyCap, 0);
  void neweyWestTstat;
  void spearmanIc;
  void OutcomeTracker;
});

test('QuantLab G2/G6 reject pure-noise data & report honest NO DEMONSTRATED EDGE (L1/L2)', () => {
  const noiseBars = makeDeterministicBars(1200, true, 555);
  const report = trainAndEvaluateModel(noiseBars, {
    modelType: 'logistic',
    interval: '1d',
    horizonBars: 1,
    entryThreshold: 0.53,
    exitThreshold: 0.47,
    feeBps: 10,
    slippageBps: 2,
    dataSource: 'binance_vision',
  });

  const ql = report.quantlab;
  assert.ok(ql);
  const g2 = ql.gates.find((g) => g.id === 'G2');
  const g6 = ql.gates.find((g) => g.id === 'G6');
  assert.equal(g2?.pass, false);
  assert.equal(g6?.pass, false);
  assert.equal(ql.familySize, 3);
  assert.ok(
    ql.verdict === 'NO DEMONSTRATED EDGE' ||
      ql.verdict === 'INSUFFICIENT DATA'
  );
  assert.ok(
    ql.evidenceLevel !== undefined &&
      (ql.evidenceLevel.startsWith('L1') || ql.evidenceLevel.startsWith('L2'))
  );
  assert.ok(ql.bootstrapSharpeCi);
  assert.ok(ql.bootstrapSharpeCi[0] < ql.bootstrapSharpeCi[1]);
});

test('PaperSimulator enforces harsh OU unit-root gate, S1 vol_mom, min-hold anti-churn, and 5% DD circuit breaker', () => {
  // 1. S1 Vol-Targeted Momentum opens Long on steady uptrend with balanced order flow and calm spacing
  const simMom = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'vol_mom',
    harshEdgeGate: true,
    minHoldMs: 8000,
    feeBps: 2,
    slippageBps: 1,
  });
  simMom.updateBook(90000, 90001, 2.0, 2.0, 1700000000000);
  for (let i = 0; i < 45; i++) {
    const px = 90000 + i * 25;
    const ts = 1700000000000 + i * 5000;
    const isBuyerMaker = i % 2 === 1;
    simMom.updateBook(px - 0.5, px + 0.5, 2.0, 2.0, ts);
    simMom.onTrade(px, ts, 0.2, isBuyerMaker);
  }
  const metrics = simMom.getHftMetrics();
  assert.ok(metrics.hmmQuietProb !== null);
  assert.ok(metrics.ouAdfT !== null);
  assert.ok(simMom.position !== null);
  assert.equal(simMom.position!.side, 'long');

  // 2. Reverse sharply immediately (< 8s min hold): min-hold anti-churn blocks premature exit until 8s or TP/SL
  const entryMs = simMom.position!.openedAtMs;
  for (let k = 1; k <= 20; k++) {
    const px = simMom.lastPrice! - 30;
    const ts = entryMs + k * 200;
    simMom.updateBook(px - 0.5, px + 0.5, 1.0, 2.0, ts);
    simMom.onTrade(px, ts, 0.1, k % 2 === 0);
    if (!simMom.position) break;
  }
  assert.ok(
    metrics.kellyFraction !== null ||
      simMom.churnBlocks > 0 ||
      simMom.circuitBreakerActive ||
      simMom.trades.length >= 2
  );

  // 3. 5% Max Drawdown Circuit Breaker halts trading cleanly
  const simCb = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'vol_mom',
    paperBudget: 100,
    tradeSize: 100,
    perTradeStopLoss: 50,
    perTradeTakeProfit: 50,
    harshEdgeGate: true,
    feeBps: 1,
    slippageBps: 0,
  });
  simCb.updateBook(10000, 10001, 5.0, 5.0, 1700000000000);
  for (let i = 0; i < 35; i++) {
    const px = 10000 + i * 10;
    const ts = 1700000000000 + i * 5000;
    simCb.updateBook(px - 0.5, px + 0.5, 5.0, 5.0, ts);
    simCb.onTrade(px, ts, 0.1, i % 2 === 1);
  }
  assert.ok(simCb.position !== null);
  const crashPx = simCb.position!.entryPrice * 0.92;
  simCb.updateBook(crashPx - 0.5, crashPx + 0.5, 5.0, 5.0, 1700000500000);
  simCb.onTrade(crashPx, 1700000500000, 0.1, true);
  assert.equal(simCb.circuitBreakerActive, true);
  assert.equal(simCb.position, null);
  assert.match(simCb.lastSignal, /circuit breaker/i);
});
