import { computeReturnStats, deflatedSharpe, pboCscv } from '../engine/quantMath';
import type { OhlcvBar } from '../engine/types';
import { executeNextOpenWeightSeries } from './honestyEngine';
import type { MonteCarloBustGauge, SweepConfigResult, SweepHeatmapReport } from './types';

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

/**
 * Pure causal weight matrix generator for a single TSMOM config so Chan Truncation Test can verify:
 * weights(bars[0..T])[t] === weights(bars[0..T-N])[t] for every t < T-N.
 */
export function generateCausalTsmomWeightSeries(
  bars: OhlcvBar[],
  fastLb: number,
  slowLb: number,
  targetVolAnnual: number,
  deadBandFrac: number,
  rebalDays = 7
): number[] {
  const n = bars.length;
  const closes = bars.map((b) => b.close);
  const sigmaTargetDaily = targetVolAnnual / Math.sqrt(365);
  const weights = new Array<number>(n).fill(0);
  const maxPos = 0.2;
  let lastRebalW = 0;

  for (let t = Math.max(slowLb, 30) + 2; t < n; t++) {
    // 30d causal realized vol
    let sumR = 0;
    let sumR2 = 0;
    const vw = 30;
    for (let k = t - vw + 1; k <= t; k++) {
      const r = Math.log(Math.max(1e-8, closes[k]) / Math.max(1e-8, closes[k - 1]));
      sumR += r;
      sumR2 += r * r;
    }
    const meanR = sumR / vw;
    const volDaily = Math.max(0.0025, Math.sqrt(Math.max(1e-10, sumR2 / vw - meanR * meanR)));

    const rFast = Math.log(Math.max(1e-8, closes[t]) / Math.max(1e-8, closes[t - fastLb]));
    const rSlow = Math.log(Math.max(1e-8, closes[t]) / Math.max(1e-8, closes[t - slowLb]));
    const sigFast = Math.tanh(rFast / (1.5 * volDaily * Math.sqrt(fastLb)));
    const sigSlow = Math.tanh(rSlow / (1.5 * volDaily * Math.sqrt(slowLb)));
    const signal = 0.5 * (sigFast + sigSlow);

    const volScale = Math.min(1.0, Math.max(0.05, sigmaTargetDaily / volDaily));
    const cand = Math.max(-maxPos, Math.min(maxPos, signal * volScale * maxPos * 2.0));
    if (t % rebalDays === 0) {
      if (
        (Math.abs(cand) < 1e-4 && Math.abs(lastRebalW) > 1e-4) ||
        Math.abs(cand - lastRebalW) >= deadBandFrac * maxPos
      ) {
        lastRebalW = cand;
      }
    }
    weights[t] = lastRebalW;
  }
  return weights;
}

/**
 * Chan Look-Ahead Truncation Test (Algorithmic Trading / Quant Trading):
 * Verifies full-history causal positions up to T-N exactly equal truncated-history positions.
 */
export function verifyChanTruncationInvariant(bars: OhlcvBar[], truncateBars = 90): boolean {
  if (bars.length <= truncateBars + 100) return false;
  const full = generateCausalTsmomWeightSeries(bars, 21, 120, 0.15, 0.25, 7);
  const truncated = generateCausalTsmomWeightSeries(
    bars.slice(0, bars.length - truncateBars),
    21,
    120,
    0.15,
    0.25,
    7
  );
  for (let i = 0; i < truncated.length; i++) {
    if (Math.abs(full[i] - truncated[i]) > 1e-12) return false;
  }
  return true;
}

/**
 * Vectorized Pre-Registered Parameter Sweep Engine + CSCV PBO + Deflated Sharpe (P2).
 * Evaluates 120 configs across (fastLb x slowLb x deadBand x targetVol), increments honest trial N.
 */
export function runVectorizedTsmomSweep(
  bars: OhlcvBar[],
  costBpsPerSide = 12,
  priorTrialsN = 0
): SweepHeatmapReport {
  const fastLbs = [7, 14, 21, 30, 45];
  const slowLbs = [60, 90, 120, 180];
  const deadBands = [0.1, 0.2, 0.3];
  const targetVols = [0.12, 0.18];

  const results: SweepConfigResult[] = [];
  const sharpePerBarList: number[] = [];
  const evalMatrixRows: number[][] = []; // [config][barIdx] daily returns for CSCV PBO

  for (const fastLb of fastLbs) {
    for (const slowLb of slowLbs) {
      for (const deadBand of deadBands) {
        for (const targetVol of targetVols) {
          const weights = generateCausalTsmomWeightSeries(bars, fastLb, slowLb, targetVol, deadBand, 7);
          const bt = executeNextOpenWeightSeries(bars, weights, costBpsPerSide, 365);
          results.push({
            configId: `f${fastLb}_s${slowLb}_db${Math.round(deadBand * 100)}_v${Math.round(targetVol * 100)}`,
            fastLb,
            slowLb,
            targetVol,
            deadBand,
            rebalDays: 7,
            oosSharpe: Number(bt.sharpe.toFixed(3)),
            totalReturnPct: Number(bt.totalReturnPct.toFixed(2)),
            maxDdPct: Number(bt.maxDrawdownPct.toFixed(2)),
            trades: bt.trades,
          });
          sharpePerBarList.push(bt.sharpePerBar);
          evalMatrixRows.push(bt.dailyReturns.map((d) => d.ret));
        }
      }
    }
  }

  const totalConfigsEvaluated = results.length;
  const cumulativeTrialsN = priorTrialsN + totalConfigsEvaluated;

  const meanSr = sharpePerBarList.reduce((a, b) => a + b, 0) / Math.max(1, sharpePerBarList.length);
  const varSrTrials = Math.max(
    1e-5,
    sharpePerBarList.reduce((a, s) => a + (s - meanSr) ** 2, 0) / Math.max(1, sharpePerBarList.length - 1)
  );

  // Build T x N matrix expected by cscvPbo(M, 16)
  const nBars = evalMatrixRows[0]?.length ?? 0;
  const maxT = Math.min(nBars, 2000);
  const offset = Math.max(0, nBars - maxT);
  const M: number[][] = [];
  for (let t = 0; t < maxT; t++) {
    const row = new Array<number>(evalMatrixRows.length);
    for (let c = 0; c < evalMatrixRows.length; c++) {
      row[c] = evalMatrixRows[c][offset + t] ?? 0;
    }
    M.push(row);
  }
  const cscv = pboCscv(M, 10);
  const pbo = Number.isFinite(cscv.pbo) ? cscv.pbo : 0.5;

  const sortedBySharpe = [...results].sort((a, b) => b.oosSharpe - a.oosSharpe);
  const bestConfig = sortedBySharpe[0];
  const bestIdx = results.indexOf(bestConfig);
  const bestRets = evalMatrixRows[bestIdx] ?? [];
  const bestStats = computeReturnStats(bestRets, 365);
  const bestDsrProb = deflatedSharpe(
    bestStats.sharpePerBar,
    bestRets.length,
    bestStats.skew,
    bestStats.kurtNonExcess,
    varSrTrials,
    cumulativeTrialsN
  );

  // Heatmap aggregated across (fastLb x deadBand) keeping best slowLb=120, targetVol=0.18
  const heatmapCells: SweepHeatmapReport['heatmapCells'] = [];
  for (const fastLb of fastLbs) {
    for (const deadBand of deadBands) {
      const subset = results.filter((r) => r.fastLb === fastLb && r.deadBand === deadBand);
      const bestCell = subset.reduce((a, b) => (b.oosSharpe > a.oosSharpe ? b : a), subset[0]);
      const cIdx = results.indexOf(bestCell);
      const cRets = evalMatrixRows[cIdx] ?? [];
      const cStats = computeReturnStats(cRets, 365);
      const cellDsr = deflatedSharpe(
        cStats.sharpePerBar,
        cRets.length,
        cStats.skew,
        cStats.kurtNonExcess,
        varSrTrials,
        cumulativeTrialsN
      );
      heatmapCells.push({
        fastLb,
        deadBand,
        sharpe: bestCell.oosSharpe,
        dsrProb: Number((Number.isFinite(cellDsr) ? cellDsr : 0).toFixed(4)),
      });
    }
  }

  const chanTruncationInvariantPass = verifyChanTruncationInvariant(bars, 90);
  const paramBudgetCount = 4; // fastLb, slowLb, targetVol, deadBand (rebalance cadence fixed weekly)
  const dataPointsPerParam = Math.round(bars.length / paramBudgetCount);

  return {
    strategyFamily: 'S1_TSMOM_GRID',
    totalConfigsEvaluated,
    cumulativeTrialsN,
    cscvPbo: Number(pbo.toFixed(4)),
    pboPass: pbo <= 0.05,
    bestNaiveSharpe: bestConfig?.oosSharpe ?? 0,
    bestDsrProb: Number((Number.isFinite(bestDsrProb) ? bestDsrProb : 0).toFixed(4)),
    chanTruncationInvariantPass,
    paramBudgetCount,
    dataPointsPerParam,
    paramBudgetPass: paramBudgetCount <= 5 && dataPointsPerParam >= 252,
    topConfigs: sortedBySharpe.slice(0, 8),
    heatmapCells,
  };
}

/**
 * QuantStats-style Monte Carlo Bust-Probability Gauge (Sec. 6):
 * Block-bootstraps 1,000 90-day equity paths from empirical OOS daily returns.
 */
export function computeMonteCarloBustGauge(
  dailyRets: number[],
  horizonDays = 90,
  paths = 1000,
  blockLen = 10,
  seed = 90210
): MonteCarloBustGauge {
  if (dailyRets.length < 30) {
    return {
      paths,
      horizonDays,
      probDrawdown10Pct: 0,
      probDrawdown20Pct: 0,
      probLossAtHorizon: 50,
      medianHorizonReturnPct: 0,
      p05HorizonReturnPct: 0,
      p95HorizonReturnPct: 0,
    };
  }

  const rand = mulberry32(seed);
  const maxStart = Math.max(1, dailyRets.length - blockLen);
  let dd10Count = 0;
  let dd20Count = 0;
  let lossCount = 0;
  const endRets: number[] = [];

  for (let p = 0; p < paths; p++) {
    let eq = 1.0;
    let peak = 1.0;
    let maxDd = 0;
    let d = 0;
    while (d < horizonDays) {
      const start = Math.floor(rand() * maxStart);
      for (let k = 0; k < blockLen && d < horizonDays; k++, d++) {
        const r = dailyRets[start + k] ?? 0;
        eq = Math.max(0.01, eq * (1 + r));
        if (eq > peak) peak = eq;
        const dd = (peak - eq) / peak;
        if (dd > maxDd) maxDd = dd;
      }
    }
    const totRetPct = (eq - 1) * 100;
    endRets.push(totRetPct);
    if (maxDd >= 0.10) dd10Count++;
    if (maxDd >= 0.20) dd20Count++;
    if (totRetPct < 0) lossCount++;
  }

  endRets.sort((a, b) => a - b);
  return {
    paths,
    horizonDays,
    probDrawdown10Pct: Number(((dd10Count / paths) * 100).toFixed(1)),
    probDrawdown20Pct: Number(((dd20Count / paths) * 100).toFixed(1)),
    probLossAtHorizon: Number(((lossCount / paths) * 100).toFixed(1)),
    medianHorizonReturnPct: Number(endRets[Math.floor(0.5 * (paths - 1))].toFixed(2)),
    p05HorizonReturnPct: Number(endRets[Math.floor(0.05 * (paths - 1))].toFixed(2)),
    p95HorizonReturnPct: Number(endRets[Math.floor(0.95 * (paths - 1))].toFixed(2)),
  };
}
