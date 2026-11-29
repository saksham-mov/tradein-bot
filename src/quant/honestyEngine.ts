import {
  computeReturnStats,
  deflatedSharpe,
  movingBlockBootstrapSharpe,
  neweyWestTstat,
} from '../engine/quantMath';
import type { OhlcvBar } from '../engine/types';
import type {
  AuditBatteryResult,
  EvidenceLevel,
  MarketClass,
} from './types';

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface PurgedWalkForwardFold {
  foldIndex: number;
  trainStart: number;
  trainEnd: number; // exclusive after purge/embargo
  purgedBars: number;
  testStart: number;
  testEnd: number; // exclusive
}

/**
 * Chronological rolling walk-forward with purge & embargo boundary (matching quantlab/validation/purged.py).
 * Drops `horizon + embargo` bars before `testStart` so label windows [t, t+horizon] never leak into OOS.
 */
export function buildPurgedWalkForwardFolds(
  totalBars: number,
  trainBars: number,
  testBars: number,
  horizon = 1,
  embargo = 2,
  expanding = false
): PurgedWalkForwardFold[] {
  const gap = Math.max(1, horizon + embargo);
  const folds: PurgedWalkForwardFold[] = [];
  let cursor = trainBars + gap;
  let foldIndex = 0;

  while (cursor + 30 <= totalBars) {
    const testStart = cursor;
    const testEnd = Math.min(totalBars, testStart + testBars);
    const rawTrainEnd = testStart - gap;
    const rawTrainStart = expanding ? 0 : Math.max(0, rawTrainEnd - trainBars);
    if (rawTrainEnd - rawTrainStart >= Math.min(120, Math.floor(trainBars * 0.5))) {
      folds.push({
        foldIndex,
        trainStart: rawTrainStart,
        trainEnd: rawTrainEnd,
        purgedBars: gap,
        testStart,
        testEnd,
      });
      foldIndex++;
    }
    cursor = testEnd;
  }
  return folds;
}

export interface NextOpenExecutionResult {
  dailyReturns: { timestampMs: number; ret: number; weight: number }[];
  totalReturnPct: number;
  annualizedReturnPct: number;
  grossReturnPct: number;
  totalCostPct: number;
  costShareOfGrossPct: number;
  sharpe: number;
  sharpePerBar: number;
  oosTStat: number;
  maxDrawdownPct: number;
  trades: number;
  winRatePct: number;
  profitFactor: number;
  maxSingleTradeSharePct: number;
  tradePnls: number[];
}

/**
 * HARD CONTRACT Backtest Engine:
 * Target weight decided strictly at bar[t].close fills at bar[t+1].open.
 * Never fills at bar[t].close. Throws explicitly if bar alignment invariant is broken.
 */
export function executeNextOpenWeightSeries(
  bars: OhlcvBar[],
  targetWeightAtClose: number[], // same length as bars; value at t applies from bar t+1 open to bar t+1 close + close-to-close thereafter
  costBpsPerSide: number,
  barsPerYear: number,
  options?: { deadBand?: number; minTradeThreshold?: number }
): NextOpenExecutionResult {
  if (bars.length !== targetWeightAtClose.length) {
    throw new Error('Contract violation: bars and targetWeightAtClose lengths must match.');
  }
  if (bars.length < 3) {
    return {
      dailyReturns: [],
      totalReturnPct: 0,
      annualizedReturnPct: 0,
      grossReturnPct: 0,
      totalCostPct: 0,
      costShareOfGrossPct: 0,
      sharpe: 0,
      sharpePerBar: 0,
      oosTStat: 0,
      maxDrawdownPct: 0,
      trades: 0,
      winRatePct: 0,
      profitFactor: 0,
      maxSingleTradeSharePct: 0,
      tradePnls: [],
    };
  }

  const deadBand = options?.deadBand ?? 0;
  const costRate = Math.max(0, costBpsPerSide) / 10000;
  let equity = 100.0;
  let grossEquity = 100.0;
  let peakEquity = 100.0;
  let maxDd = 0;
  let currentWeight = 0;
  let currentRoundTripPnl = 0;
  let activeTradeOpen = false;
  let totalCostFrac = 0;

  const dailyReturns: { timestampMs: number; ret: number; weight: number }[] = [];
  const rawBarRets: number[] = [];
  const tradePnls: number[] = [];

  for (let t = 0; t < bars.length - 1; t++) {
    const signalBarIdx = t;
    const fillBarIdx = t + 1;
    if (fillBarIdx !== signalBarIdx + 1) {
      throw new Error('Contract violation: fillBarIdx must equal signalBarIdx + 1.');
    }

    const desiredRaw = Number.isFinite(targetWeightAtClose[signalBarIdx])
      ? targetWeightAtClose[signalBarIdx]
      : 0;
    const desired = Math.max(-1.0, Math.min(1.0, desiredRaw));
    const fillBar = bars[fillBarIdx];
    const prevClose = bars[signalBarIdx].close;
    const nextOpen = fillBar.open;
    const nextClose = fillBar.close;

    // 1. Overnight gap earned while holding previous weight from bar[t].close to bar[t+1].open
    const gapRet = prevClose > 0 ? (nextOpen - prevClose) / prevClose : 0;
    const prevHeldGapContrib = currentWeight * gapRet;

    // 2. Check rebalance at bar[t+1].open subject to deadBand
    const diff = desired - currentWeight;
    const shouldTrade =
      Math.abs(diff) > 1e-6 &&
      (Math.abs(desired) < 1e-6 ? Math.abs(currentWeight) > 1e-6 : Math.abs(diff) >= deadBand);

    let turnoverCost = 0;
    if (shouldTrade) {
      const turnover = Math.abs(diff);
      turnoverCost = turnover * costRate;
      totalCostFrac += turnoverCost;

      const flippingOrClosing =
        activeTradeOpen &&
        (Math.abs(desired) < 1e-6 || Math.sign(desired) !== Math.sign(currentWeight));
      if (flippingOrClosing) {
        tradePnls.push(currentRoundTripPnl);
        currentRoundTripPnl = 0;
        activeTradeOpen = false;
      }
      if (Math.abs(desired) >= 1e-6 && !activeTradeOpen) {
        activeTradeOpen = true;
      }
      currentWeight = desired;
    }

    // 3. Intraday move earned at new weight from bar[t+1].open to bar[t+1].close
    const intradayRet = nextOpen > 0 ? (nextClose - nextOpen) / nextOpen : 0;
    const intradayContrib = currentWeight * intradayRet;

    const grossBarRet = prevHeldGapContrib + intradayContrib;
    const netBarRet = grossBarRet - turnoverCost;

    if (activeTradeOpen) {
      currentRoundTripPnl += netBarRet;
    }

    equity = Math.max(0.01, equity * (1 + netBarRet));
    grossEquity = Math.max(0.01, grossEquity * (1 + grossBarRet));
    if (equity > peakEquity) peakEquity = equity;
    const dd = peakEquity > 0 ? ((peakEquity - equity) / peakEquity) * 100 : 0;
    if (dd > maxDd) maxDd = dd;

    rawBarRets.push(netBarRet);
    dailyReturns.push({
      timestampMs: fillBar.openTime,
      ret: netBarRet,
      weight: currentWeight,
    });
  }

  if (activeTradeOpen) {
    tradePnls.push(currentRoundTripPnl);
  }

  const totalReturnPct = ((equity - 100) / 100) * 100;
  const grossReturnPct = ((grossEquity - 100) / 100) * 100;
  const totalCostPct = totalCostFrac * 100;
  const costShareOfGrossPct =
    grossReturnPct > 0.1
      ? Math.min(200, (Math.max(0, grossReturnPct - totalReturnPct) / grossReturnPct) * 100)
      : totalCostPct > 0
        ? 100
        : 0;

  const stats = computeReturnStats(rawBarRets, barsPerYear);
  const nw = neweyWestTstat(rawBarRets, 5);
  const oosTStat = Number.isFinite(nw.t)
    ? nw.t
    : stats.sharpePerBar * Math.sqrt(Math.max(1, rawBarRets.length));

  const wins = tradePnls.filter((p) => p > 0);
  const losses = tradePnls.filter((p) => p <= 0);
  const grossPos = wins.reduce((a, b) => a + b, 0);
  const grossNeg = Math.abs(losses.reduce((a, b) => a + b, 0));
  const profitFactor = grossNeg > 1e-8 ? grossPos / grossNeg : grossPos > 0 ? 9.99 : 0;
  const winRatePct = tradePnls.length > 0 ? (wins.length / tradePnls.length) * 100 : 0;
  const maxWin = wins.length > 0 ? Math.max(...wins) : 0;
  const maxSingleTradeSharePct = grossPos > 1e-8 ? (maxWin / grossPos) * 100 : 0;
  const years = Math.max(0.25, rawBarRets.length / barsPerYear);
  const annualizedReturnPct = (Math.pow(Math.max(0.01, equity / 100), 1 / years) - 1) * 100;

  return {
    dailyReturns,
    totalReturnPct,
    annualizedReturnPct,
    grossReturnPct,
    totalCostPct,
    costShareOfGrossPct,
    sharpe: stats.sharpe,
    sharpePerBar: stats.sharpePerBar,
    oosTStat,
    maxDrawdownPct: maxDd,
    trades: tradePnls.length,
    winRatePct,
    profitFactor,
    maxSingleTradeSharePct,
    tradePnls,
  };
}

/**
 * Runs Phase A Regression Audit Battery (A1-A5 + A7 check) on a strategy's OOS weights & bars.
 */
export function runPhaseAAuditBattery(params: {
  strategyId: string;
  symbol: string;
  market: MarketClass;
  bars: OhlcvBar[];
  weightsAtClose: number[];
  baseCostBpsPerSide: number;
  barsPerYear: number;
  a7IntegrityPass: boolean;
  seed?: number;
}): AuditBatteryResult {
  const {
    strategyId,
    symbol,
    bars,
    weightsAtClose,
    baseCostBpsPerSide,
    barsPerYear,
    a7IntegrityPass,
  } = params;

  const baseBt = executeNextOpenWeightSeries(bars, weightsAtClose, baseCostBpsPerSide, barsPerYear);

  // A1: +1-bar shift test (deliberately delay entry signal by +1 bar -> momentum/signal should decay or degrade)
  const shiftedPlus1 = [0, ...weightsAtClose.slice(0, weightsAtClose.length - 1)];
  const shiftBt = executeNextOpenWeightSeries(bars, shiftedPlus1, baseCostBpsPerSide, barsPerYear);
  const decayRatio =
    Math.abs(baseBt.sharpe) > 0.05
      ? (baseBt.sharpe - shiftBt.sharpe) / Math.max(0.1, Math.abs(baseBt.sharpe))
      : 0;

  // A2: 1,000-trial random-entry monkey baseline preserving average exposure & switch rate
  const trials = 1000;
  const rand = mulberry32(params.seed ?? 421337);
  const nonZeroWeights = weightsAtClose.filter((w) => Math.abs(w) > 1e-6);
  const avgAbsW =
    nonZeroWeights.length > 0
      ? nonZeroWeights.reduce((a, b) => a + Math.abs(b), 0) / nonZeroWeights.length
      : 0.15;
  const fracLong =
    nonZeroWeights.length > 0
      ? nonZeroWeights.filter((w) => w > 0).length / nonZeroWeights.length
      : 0.5;
  const avgSwitchProb =
    weightsAtClose.length > 1
      ? Math.min(0.35, Math.max(0.02, (baseBt.trades * 2) / weightsAtClose.length))
      : 0.05;

  const monkeySharpes: number[] = [];
  const randWeights = new Array<number>(bars.length).fill(0);

  for (let m = 0; m < trials; m++) {
    let w = 0;
    for (let t = 0; t < bars.length; t++) {
      if (t === 0 || rand() < avgSwitchProb) {
        const u = rand();
        if (u < 0.25) w = 0;
        else if (u < 0.25 + 0.75 * fracLong) w = avgAbsW;
        else w = -avgAbsW;
      }
      randWeights[t] = w;
    }
    const rBt = executeNextOpenWeightSeries(bars, randWeights, baseCostBpsPerSide, barsPerYear);
    monkeySharpes.push(rBt.sharpe);
  }
  monkeySharpes.sort((a, b) => a - b);
  const p95Idx = Math.min(trials - 1, Math.floor(0.95 * trials));
  const monkeyP95 = monkeySharpes[p95Idx];
  const monkeyMean = monkeySharpes.reduce((a, b) => a + b, 0) / trials;
  let beatCount = 0;
  for (const s of monkeySharpes) if (baseBt.sharpe > s) beatCount++;
  const strategyPercentile = (beatCount / trials) * 100;

  // A3: Cost Sensitivity Sweep: 0x, 1x, 1.5x, 2x
  const multipliers = [0, 1, 1.5, 2];
  const rows = multipliers.map((mult) => {
    const bt =
      mult === 1
        ? baseBt
        : executeNextOpenWeightSeries(bars, weightsAtClose, baseCostBpsPerSide * mult, barsPerYear);
    return {
      multiplier: mult,
      bpsPerSide: Number((baseCostBpsPerSide * mult).toFixed(1)),
      totalReturnPct: Number(bt.totalReturnPct.toFixed(2)),
      sharpe: Number(bt.sharpe.toFixed(3)),
      trades: bt.trades,
    };
  });
  const row1_5 = rows.find((r) => r.multiplier === 1.5)!;
  const row2_0 = rows.find((r) => r.multiplier === 2)!;

  // A4: First 70% vs Last 30% Split Stability
  const splitIdx = Math.floor(bars.length * 0.7);
  const firstBt = executeNextOpenWeightSeries(
    bars.slice(0, splitIdx),
    weightsAtClose.slice(0, splitIdx),
    baseCostBpsPerSide,
    barsPerYear
  );
  const lastBt = executeNextOpenWeightSeries(
    bars.slice(splitIdx),
    weightsAtClose.slice(splitIdx),
    baseCostBpsPerSide,
    barsPerYear
  );

  return {
    strategyId,
    symbol,
    a1ShiftTest: {
      baseSharpe: Number(baseBt.sharpe.toFixed(3)),
      shiftedPlus1Sharpe: Number(shiftBt.sharpe.toFixed(3)),
      decayRatio: Number(decayRatio.toFixed(3)),
      pass: baseBt.sharpe <= 0 ? true : shiftBt.sharpe <= baseBt.sharpe + 0.05,
      note: 'Shifts signal by +1 bar; if performance stays high or rises on lag, investigate slow decay vs bug.',
    },
    a2MonkeyTest: {
      trials,
      strategySharpe: Number(baseBt.sharpe.toFixed(3)),
      monkeyMeanSharpe: Number(monkeyMean.toFixed(3)),
      monkeyP95Sharpe: Number(monkeyP95.toFixed(3)),
      strategyPercentile: Number(strategyPercentile.toFixed(1)),
      beatsP95: baseBt.sharpe > monkeyP95,
    },
    a3CostSweep: {
      costModelBpsPerSide: baseCostBpsPerSide,
      rows,
      survives1_5x: row1_5.totalReturnPct > 0 && row1_5.sharpe > 0,
      survives2_0x: row2_0.totalReturnPct > 0 && row2_0.sharpe > 0,
    },
    a4Split70_30: {
      first70Sharpe: Number(firstBt.sharpe.toFixed(3)),
      last30Sharpe: Number(lastBt.sharpe.toFixed(3)),
      first70ReturnPct: Number(firstBt.totalReturnPct.toFixed(2)),
      last30ReturnPct: Number(lastBt.totalReturnPct.toFixed(2)),
      degradationPct: Number(
        (firstBt.sharpe > 0.05 ? ((firstBt.sharpe - lastBt.sharpe) / firstBt.sharpe) * 100 : 0).toFixed(1)
      ),
    },
    a5TradeQuality: {
      tradeCount: baseBt.trades,
      minTrades30Pass: baseBt.trades >= 30,
      maxSingleTradeSharePct: Number(baseBt.maxSingleTradeSharePct.toFixed(1)),
      concentrationOk: baseBt.maxSingleTradeSharePct <= 30,
      winRatePct: Number(baseBt.winRatePct.toFixed(1)),
      highWinRateFlag: baseBt.winRatePct > 70,
    },
    a7DataIntegrityPass: a7IntegrityPass,
  };
}

/**
 * Classifies strict Evidence Gate L1-L4 (Phase B3).
 */
export function classifyEvidenceLevel(params: {
  nBarsOos: number;
  sharpe: number;
  oosTStat: number;
  trades: number;
  beatsMonkeyP95: boolean;
  survives1_5xCost: boolean;
  survives2_0xCost: boolean;
  dsrProb: number;
  forwardDaysLogged: number;
}): {
  level: EvidenceLevel;
  verdict: 'PROMISING RESEARCH RESULT' | 'NO DEMONSTRATED EDGE' | 'INSUFFICIENT DATA';
  status: 'VALIDATED' | 'EXPERIMENTAL' | 'DEAD' | 'INSUFFICIENT_DATA';
} {
  if (params.nBarsOos < 120 || params.trades < 5) {
    return { level: 'L1', verdict: 'INSUFFICIENT DATA', status: 'INSUFFICIENT_DATA' };
  }

  const l2Pass =
    params.sharpe > 0.5 &&
    params.oosTStat > 2.0 &&
    params.trades >= 30 &&
    params.beatsMonkeyP95 &&
    params.survives1_5xCost;

  const l3Pass = l2Pass && params.dsrProb > 0.90 && params.survives2_0xCost;
  const l4Pass = l3Pass && params.forwardDaysLogged >= 14;

  const level: EvidenceLevel = l4Pass ? 'L4' : l3Pass ? 'L3' : l2Pass ? 'L2' : 'L1';

  if (l3Pass) {
    return { level, verdict: 'PROMISING RESEARCH RESULT', status: 'VALIDATED' };
  }
  if (l2Pass) {
    return { level, verdict: 'NO DEMONSTRATED EDGE', status: 'EXPERIMENTAL' };
  }
  return { level, verdict: 'NO DEMONSTRATED EDGE', status: 'EXPERIMENTAL' };
}

export function computeBootstrapCiAndDsr(
  dailyRets: number[],
  sharpePerBar: number,
  totalTrialsN: number,
  barsPerYear: number,
  varSrTrials = 0.0025
): { ci: [number, number]; dsrProb: number } {
  const ci = movingBlockBootstrapSharpe(dailyRets, barsPerYear, 24, 500);
  const stats = computeReturnStats(dailyRets, barsPerYear);
  const dsr = deflatedSharpe(
    sharpePerBar,
    dailyRets.length,
    stats.skew,
    stats.kurtNonExcess,
    Math.max(1e-6, varSrTrials),
    Math.max(2, totalTrialsN)
  );
  return {
    ci,
    dsrProb: Number.isFinite(dsr) ? dsr : 0,
  };
}
