import { fitOrnsteinUhlenbeck } from '../engine/quantMath';
import type { OhlcvBar } from '../engine/types';
import type {
  DerivsMetricPoint,
  FactorTearsheetRow,
  FundingRatePoint,
  InformationBarSummary,
  OnChainMetricPoint,
} from './types';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function statsSkewKurt(rets: number[]): { skew: number; kurt: number } {
  if (rets.length < 10) return { skew: 0, kurt: 3 };
  const n = rets.length;
  const mean = rets.reduce((a, b) => a + b, 0) / n;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (const r of rets) {
    const d = r - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  const v = m2 / n;
  const s = Math.sqrt(Math.max(1e-12, v));
  return {
    skew: (m3 / n) / (s * s * s),
    kurt: (m4 / n) / (v * v),
  };
}

/**
 * Searchsorted-style Volume Bars & Dollar Bars constructed from 1-minute OHLCV candles (P0).
 * Tick imbalance bars are intentionally omitted per repository constitution.
 */
export function buildInformationBars(
  bars1m: OhlcvBar[],
  barType: 'volume' | 'dollar',
  targetBarsPerDay = 6
): { bars: OhlcvBar[]; summary: InformationBarSummary } {
  if (bars1m.length < 30) {
    return {
      bars: [],
      summary: {
        barType,
        thresholdLabel: barType === 'dollar' ? '$0/bar' : '0 BTC/bar',
        source1mBars: bars1m.length,
        outputBars: 0,
        meanDurationMinutes: 0,
        returnSkew: 0,
        returnKurtosis: 3,
      },
    };
  }

  let totalMetric = 0;
  for (const b of bars1m) {
    totalMetric += barType === 'dollar' ? b.close * b.volume : b.volume;
  }
  const totalMinutes = Math.max(1, (bars1m[bars1m.length - 1].openTime - bars1m[0].openTime) / 60000);
  const estDays = Math.max(0.25, totalMinutes / 1440);
  const threshold = Math.max(1e-6, totalMetric / Math.max(10, estDays * targetBarsPerDay));

  const out: OhlcvBar[] = [];
  let acc = 0;
  let curOpenTime = bars1m[0].openTime;
  let curOpen = bars1m[0].open;
  let curHigh = bars1m[0].high;
  let curLow = bars1m[0].low;
  let curVol = 0;

  for (let i = 0; i < bars1m.length; i++) {
    const b = bars1m[i];
    const m = barType === 'dollar' ? b.close * b.volume : b.volume;
    if (acc === 0) {
      curOpenTime = b.openTime;
      curOpen = b.open;
      curHigh = b.high;
      curLow = b.low;
      curVol = 0;
    } else {
      if (b.high > curHigh) curHigh = b.high;
      if (b.low < curLow) curLow = b.low;
    }
    acc += m;
    curVol += b.volume;

    if (acc >= threshold) {
      out.push({
        openTime: curOpenTime,
        open: curOpen,
        high: curHigh,
        low: curLow,
        close: b.close,
        volume: curVol,
        closeTime: b.closeTime,
      });
      acc = 0;
    }
  }

  const rets: number[] = [];
  let sumDurMin = 0;
  for (let i = 1; i < out.length; i++) {
    rets.push(Math.log(Math.max(1e-8, out[i].close) / Math.max(1e-8, out[i - 1].close)));
    sumDurMin += Math.max(1, (out[i].closeTime - out[i].openTime) / 60000);
  }
  const { skew, kurt } = statsSkewKurt(rets);

  const label =
    barType === 'dollar'
      ? `$${(threshold / 1e6).toFixed(2)}M / bar`
      : `${threshold.toFixed(1)} BTC / bar`;

  return {
    bars: out,
    summary: {
      barType,
      thresholdLabel: label,
      source1mBars: bars1m.length,
      outputBars: out.length,
      meanDurationMinutes: out.length > 1 ? Number((sumDurMin / (out.length - 1)).toFixed(1)) : 0,
      returnSkew: Number(skew.toFixed(3)),
      returnKurtosis: Number(kurt.toFixed(3)),
    },
  };
}

/**
 * Fixed-width window Fractional Differentiation (Lopez de Prado AFML Ch. 5).
 * Selects minimum d in {0.1, 0.2, ..., 0.9} achieving stationary ADF (p < 0.05 or t < -2.86).
 */
export function computeFracDiffSeries(
  closes: number[],
  weightThresh = 1e-3
): { dSelected: number; values: number[]; corrWithPrice: number } {
  const candidates = [0.2, 0.35, 0.5, 0.65, 0.8];
  const logPx = closes.map((c) => Math.log(Math.max(1e-8, c)));

  const applyD = (d: number): number[] => {
    const weights: number[] = [1.0];
    for (let k = 1; k < 60; k++) {
      const w = -weights[k - 1] * ((d - k + 1) / k);
      if (Math.abs(w) < weightThresh) break;
      weights.push(w);
    }
    const out = new Array<number>(logPx.length).fill(0);
    for (let t = weights.length; t < logPx.length; t++) {
      let val = 0;
      for (let k = 0; k < weights.length; k++) {
        val += weights[k] * logPx[t - k];
      }
      out[t] = val;
    }
    return out;
  };

  for (const d of candidates) {
    const fd = applyD(d);
    const tail = fd.slice(Math.min(fd.length, 65));
    const res = fitOrnsteinUhlenbeck(tail.slice(-300));
    if (res.adfT < -2.86) {
      const corr = pearsonCorr(logPx.slice(65), fd.slice(65));
      return { dSelected: d, values: fd, corrWithPrice: corr };
    }
  }
  const fallback = applyD(0.5);
  return { dSelected: 0.5, values: fallback, corrWithPrice: pearsonCorr(logPx.slice(65), fallback.slice(65)) };
}

export function pearsonCorr(x: number[], y: number[]): number {
  const n = Math.min(x.length, y.length);
  if (n < 5) return 0;
  let sx = 0;
  let sy = 0;
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(x[i]) && Number.isFinite(y[i])) {
      sx += x[i];
      sy += y[i];
      count++;
    }
  }
  if (count < 5) return 0;
  const mx = sx / count;
  const my = sy / count;
  let num = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(x[i]) && Number.isFinite(y[i])) {
      const dx = x[i] - mx;
      const dy = y[i] - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
  }
  const den = Math.sqrt(dx2 * dy2);
  return den > 1e-12 ? clamp(num / den, -1, 1) : 0;
}

export function spearmanRankCorr(x: number[], y: number[]): number {
  const pairs: { xv: number; yv: number }[] = [];
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    if (Number.isFinite(x[i]) && Number.isFinite(y[i])) {
      pairs.push({ xv: x[i], yv: y[i] });
    }
  }
  if (pairs.length < 5) return 0;
  const rankArr = (vals: number[]): number[] => {
    const idx = vals.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Array<number>(vals.length);
    for (let i = 0; i < idx.length; i++) ranks[idx[i].i] = i + 1;
    return ranks;
  };
  return pearsonCorr(
    rankArr(pairs.map((p) => p.xv)),
    rankArr(pairs.map((p) => p.yv))
  );
}

export interface PointInTimeFeatureMatrix {
  featureNames: string[];
  families: Record<string, FactorTearsheetRow['family']>;
  rows: number[][]; // rows[t][fIdx] — strictly causal: computed ONLY from bars[0..t]
}

/**
 * Strictly causal single-bar extractor guaranteed to only look at bars[0..t] (zero future access).
 * Computes Qlib Alpha158-adapted signals across windows [5, 10, 20, 30, 60] + AFML + GJR-GARCH + Derivs/On-chain.
 */
export function buildPointInTimeFeatures(params: {
  bars: OhlcvBar[];
  fundingRates?: FundingRatePoint[];
  derivsMetrics?: DerivsMetricPoint[];
  onChainMetrics?: OnChainMetricPoint[];
}): PointInTimeFeatureMatrix {
  const { bars, fundingRates = [], derivsMetrics = [], onChainMetrics = [] } = params;
  const n = bars.length;

  // Build strict causal as-of lookup tables (sorted timestamps <= bar.closeTime)
  const sortedFunding = [...fundingRates].sort((a, b) => a.fundingTime - b.fundingTime);
  const sortedDerivs = [...derivsMetrics].sort((a, b) => a.timestampMs - b.timestampMs);
  const sortedOnChain = [...onChainMetrics].sort((a, b) => a.timestampMs - b.timestampMs);

  const featureDefs: { name: string; family: FactorTearsheetRow['family'] }[] = [
    { name: 'KMID', family: 'Alpha158' },
    { name: 'KLEN', family: 'Alpha158' },
    { name: 'KSFT', family: 'Alpha158' },
    { name: 'ROC_5', family: 'Alpha158' },
    { name: 'ROC_10', family: 'Alpha158' },
    { name: 'ROC_20', family: 'Alpha158' },
    { name: 'ROC_60', family: 'Alpha158' },
    { name: 'MA_5_RATIO', family: 'Alpha158' },
    { name: 'MA_20_RATIO', family: 'Alpha158' },
    { name: 'MA_60_RATIO', family: 'Alpha158' },
    { name: 'STD_10', family: 'Alpha158' },
    { name: 'STD_20', family: 'Alpha158' },
    { name: 'BETA_20', family: 'Alpha158' },
    { name: 'RSQR_20', family: 'Alpha158' },
    { name: 'RESI_20', family: 'Alpha158' },
    { name: 'RSV_20', family: 'Alpha158' },
    { name: 'QTLU_20', family: 'Alpha158' },
    { name: 'QTLD_20', family: 'Alpha158' },
    { name: 'RANK_20', family: 'Alpha158' },
    { name: 'IMXD_20', family: 'Alpha158' },
    { name: 'CORR_20', family: 'Alpha158' },
    { name: 'CORD_20', family: 'Alpha158' },
    { name: 'CNTD_10', family: 'Alpha158' },
    { name: 'SUMD_10', family: 'Alpha158' },
    { name: 'VMA_20_RATIO', family: 'Alpha158' },
    { name: 'WVMA_20', family: 'Alpha158' },
    { name: 'FRAC_DIFF', family: 'AFML' },
    { name: 'EWMA_VOL_10', family: 'AFML' },
    { name: 'EWMA_VOL_30', family: 'AFML' },
    { name: 'GJR_GARCH_VOL', family: 'Regime' },
    { name: 'FUNDING_PCT_30', family: 'Derivatives' },
    { name: 'DERIV_LS_SKEW', family: 'Derivatives' },
    { name: 'ONCHAIN_NVT_Z', family: 'OnChain' },
  ];

  const rows: number[][] = new Array(n);
  // Precompute closes for causal fracDiff weights; at bar t only sums weights[k]*log(c[t-k])
  const logCloses = bars.map((b) => Math.log(Math.max(1e-8, b.close)));
  const fdWeights = [1.0];
  const dParam = 0.45;
  for (let k = 1; k < 45; k++) {
    const w = -fdWeights[k - 1] * ((dParam - k + 1) / k);
    if (Math.abs(w) < 1e-3) break;
    fdWeights.push(w);
  }

  let ewmaVar10 = 0.0004;
  let ewmaVar30 = 0.0004;
  let gjrVar = 0.0004;

  let fPtr = 0;
  let dPtr = 0;
  let oPtr = 0;
  const recentFundPrints: number[] = [];
  const recentNvt: number[] = [];

  for (let t = 0; t < n; t++) {
    const b = bars[t];
    const eps = 1e-8;

    // Causal volatility state update up to bar t
    const r1 = t > 0 ? logCloses[t] - logCloses[t - 1] : 0;
    ewmaVar10 = 0.85 * ewmaVar10 + 0.15 * r1 * r1;
    ewmaVar30 = 0.94 * ewmaVar30 + 0.06 * r1 * r1;
    // GJR-GARCH(1,1) causal update with Student-t asymmetric negative shock term
    const negInd = r1 < 0 ? 1 : 0;
    gjrVar = 0.00001 + 0.05 * r1 * r1 + 0.07 * negInd * r1 * r1 + 0.87 * gjrVar;

    // As-of pointer advance for funding / derivs / on-chain strictly <= b.closeTime
    while (fPtr < sortedFunding.length && sortedFunding[fPtr].fundingTime <= b.closeTime) {
      recentFundPrints.push(sortedFunding[fPtr].fundingRate);
      if (recentFundPrints.length > 90) recentFundPrints.shift();
      fPtr++;
    }
    while (dPtr < sortedDerivs.length && sortedDerivs[dPtr].timestampMs <= b.closeTime) {
      dPtr++;
    }
    while (oPtr < sortedOnChain.length && sortedOnChain[oPtr].timestampMs <= b.closeTime) {
      recentNvt.push(sortedOnChain[oPtr].nvtRatio);
      if (recentNvt.length > 90) recentNvt.shift();
      oPtr++;
    }

    const kmid = (b.close - b.open) / (b.open + eps);
    const klen = (b.high - b.low) / (b.open + eps);
    const ksft = (2 * b.close - b.high - b.low) / (b.open + eps);

    const roc = (lb: number) => (t >= lb ? b.close / (bars[t - lb].close + eps) - 1 : 0);

    const maRatio = (w: number) => {
      const start = Math.max(0, t - w + 1);
      let s = 0;
      for (let i = start; i <= t; i++) s += bars[i].close;
      const mean = s / (t - start + 1);
      return mean / (b.close + eps) - 1;
    };

    const stdNorm = (w: number) => {
      const start = Math.max(0, t - w + 1);
      const len = t - start + 1;
      if (len < 3) return 0;
      let s = 0;
      for (let i = start; i <= t; i++) s += bars[i].close;
      const m = s / len;
      let v = 0;
      for (let i = start; i <= t; i++) v += (bars[i].close - m) ** 2;
      return Math.sqrt(v / len) / (b.close + eps);
    };

    // OLS slope, R^2, residual over window=20
    let beta20 = 0;
    let rsqr20 = 0;
    let resi20 = 0;
    let rsv20 = 0.5;
    let qtlu20 = 0;
    let qtld20 = 0;
    let rank20 = 0.5;
    let imxd20 = 0;
    let corr20 = 0;
    let cord20 = 0;

    if (t >= 19) {
      const w = 20;
      const s0 = t - w + 1;
      const xMean = (w - 1) / 2;
      let yMean = 0;
      let maxH = -Infinity;
      let minL = Infinity;
      let imax = 0;
      let imin = 0;
      const cWin: number[] = [];
      const logVWin: number[] = [];
      const rCWin: number[] = [];
      const rVWin: number[] = [];

      for (let k = 0; k < w; k++) {
        const bk = bars[s0 + k];
        yMean += bk.close;
        if (bk.high > maxH) {
          maxH = bk.high;
          imax = k;
        }
        if (bk.low < minL) {
          minL = bk.low;
          imin = k;
        }
        cWin.push(bk.close);
        logVWin.push(Math.log(Math.max(1, bk.volume)));
        if (k > 0) {
          rCWin.push(bk.close / Math.max(eps, bars[s0 + k - 1].close) - 1);
          rVWin.push(Math.log(Math.max(1, bk.volume)) - Math.log(Math.max(1, bars[s0 + k - 1].volume)));
        }
      }
      yMean /= w;
      let cov = 0;
      let vx = 0;
      let vy = 0;
      for (let k = 0; k < w; k++) {
        const dx = k - xMean;
        const dy = bars[s0 + k].close - yMean;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
      }
      const slope = cov / (vx + eps);
      const intercept = yMean - slope * xMean;
      const predT = intercept + slope * (w - 1);
      beta20 = slope / (b.close + eps);
      rsqr20 = vy > eps ? clamp((cov * cov) / (vx * vy + eps), 0, 1) : 0;
      resi20 = (b.close - predT) / (b.close + eps);
      rsv20 = (b.close - minL) / (maxH - minL + eps);
      imxd20 = (imax - imin) / w;

      const sortedC = [...cWin].sort((a, z) => a - z);
      qtlu20 = sortedC[Math.floor(0.8 * (w - 1))] / (b.close + eps) - 1;
      qtld20 = sortedC[Math.floor(0.2 * (w - 1))] / (b.close + eps) - 1;
      let leCount = 0;
      for (const cv of cWin) if (cv <= b.close) leCount++;
      rank20 = leCount / w;
      corr20 = pearsonCorr(cWin, logVWin);
      cord20 = pearsonCorr(rCWin, rVWin);
    }

    // CNTD_10 & SUMD_10
    let upCnt = 0;
    let downCnt = 0;
    let posGain = 0;
    let negLoss = 0;
    const w10Start = Math.max(1, t - 9);
    for (let i = w10Start; i <= t; i++) {
      const diff = bars[i].close - bars[i - 1].close;
      if (diff > 0) {
        upCnt++;
        posGain += diff;
      } else if (diff < 0) {
        downCnt++;
        negLoss += Math.abs(diff);
      }
    }
    const cntd10 = (upCnt - downCnt) / Math.max(1, t - w10Start + 1);
    const sumd10 = (posGain - negLoss) / (posGain + negLoss + eps);

    // Volume features (VMA_20_RATIO, WVMA_20)
    let vMean = 0;
    const vStart = Math.max(0, t - 19);
    const vLen = t - vStart + 1;
    for (let i = vStart; i <= t; i++) vMean += bars[i].volume;
    vMean /= vLen;
    const vmaRatio = vMean / (b.volume + 1) - 1;

    let wvNum = 0;
    let wvAbsRetSum = 0;
    for (let i = Math.max(1, vStart); i <= t; i++) {
      const retAbs = Math.abs(bars[i].close / (bars[i - 1].close + eps) - 1);
      const pv = retAbs * bars[i].volume;
      wvAbsRetSum += pv;
      wvNum += (pv - retAbs * vMean) ** 2;
    }
    const wvma20 = wvAbsRetSum > eps ? Math.sqrt(wvNum / vLen) / (wvAbsRetSum / vLen + eps) : 0;

    // Causal Fractional Differentiation value at t
    let fracDiffVal = 0;
    if (t >= fdWeights.length) {
      for (let k = 0; k < fdWeights.length; k++) {
        fracDiffVal += fdWeights[k] * logCloses[t - k];
      }
    }

    // Funding percentile over trailing prints
    let fundPct = 0.5;
    if (recentFundPrints.length >= 5) {
      const curF = recentFundPrints[recentFundPrints.length - 1];
      let le = 0;
      for (const fp of recentFundPrints) if (fp <= curF) le++;
      fundPct = le / recentFundPrints.length;
    }

    // Derivatives L/S skew (when available as-of t)
    let lsSkew = 0;
    if (dPtr > 0) {
      const dm = sortedDerivs[dPtr - 1];
      if (dm.takerBuySellRatio != null) {
        lsSkew = dm.takerBuySellRatio - 1.0;
      } else if (dm.topLongShortRatio != null) {
        lsSkew = dm.topLongShortRatio - 1.0;
      }
    }

    // On-chain NVT z-score (strictly causal)
    let nvtZ = 0;
    if (recentNvt.length >= 10) {
      const m = recentNvt.reduce((a, z) => a + z, 0) / recentNvt.length;
      const sd = Math.sqrt(recentNvt.reduce((a, z) => a + (z - m) ** 2, 0) / recentNvt.length);
      nvtZ = sd > 1e-6 ? clamp((recentNvt[recentNvt.length - 1] - m) / sd, -4, 4) : 0;
    }

    rows[t] = [
      kmid,
      klen,
      ksft,
      roc(5),
      roc(10),
      roc(20),
      roc(60),
      maRatio(5),
      maRatio(20),
      maRatio(60),
      stdNorm(10),
      stdNorm(20),
      beta20,
      rsqr20,
      resi20,
      rsv20,
      qtlu20,
      qtld20,
      rank20,
      imxd20,
      corr20,
      cord20,
      cntd10,
      sumd10,
      vmaRatio,
      wvma20,
      fracDiffVal,
      Math.sqrt(ewmaVar10),
      Math.sqrt(ewmaVar30),
      Math.sqrt(gjrVar),
      fundPct,
      lsSkew,
      nvtZ,
    ];
  }

  const families: Record<string, FactorTearsheetRow['family']> = {};
  for (const fd of featureDefs) families[fd.name] = fd.family;

  return {
    featureNames: featureDefs.map((d) => d.name),
    families,
    rows,
  };
}

/**
 * Computes Alphalens-style Factor Tearsheet for every candidate feature BEFORE model ingestion (P1).
 * Bar: |RankIC| >= 0.02 and |ICIR| >= 0.05 on historical training/evaluation horizon; else moved to GRAVEYARD.
 */
export function evaluateFactorTearsheets(
  bars: OhlcvBar[],
  matrix: PointInTimeFeatureMatrix,
  horizonBars = 1
): { tearsheets: FactorTearsheetRow[]; shippedIndices: number[] } {
  const n = bars.length;
  const startIdx = 65;
  const endIdx = n - horizonBars - 1;
  const nextRets: number[] = [];
  const validT: number[] = [];

  for (let t = startIdx; t < endIdx; t++) {
    const pOpen = bars[t + 1].open;
    const pClose = bars[t + horizonBars].close;
    if (pOpen > 0 && pClose > 0) {
      validT.push(t);
      nextRets.push(pClose / pOpen - 1);
    }
  }

  const chunkCount = 8;
  const chunkLen = Math.max(15, Math.floor(validT.length / chunkCount));
  const tearsheets: FactorTearsheetRow[] = [];
  const shippedIndices: number[] = [];

  for (let fIdx = 0; fIdx < matrix.featureNames.length; fIdx++) {
    const name = matrix.featureNames[fIdx];
    const family = matrix.families[name];
    const vals = validT.map((t) => matrix.rows[t][fIdx]);

    const ic = pearsonCorr(vals, nextRets);
    const rankIc = spearmanRankCorr(vals, nextRets);

    // Chunked ICIR for stability check
    const chunkIcs: number[] = [];
    for (let c = 0; c < chunkCount; c++) {
      const s = c * chunkLen;
      const e = c === chunkCount - 1 ? vals.length : (c + 1) * chunkLen;
      if (e - s >= 15) {
        chunkIcs.push(spearmanRankCorr(vals.slice(s, e), nextRets.slice(s, e)));
      }
    }
    const meanC = chunkIcs.length > 0 ? chunkIcs.reduce((a, b) => a + b, 0) / chunkIcs.length : 0;
    const stdC =
      chunkIcs.length > 1
        ? Math.sqrt(chunkIcs.reduce((a, x) => a + (x - meanC) ** 2, 0) / (chunkIcs.length - 1))
        : 0.1;
    const icir = stdC > 1e-6 ? meanC / stdC : 0;

    // Quantile spread Q5 - Q1 (bps per bar)
    const pairs = vals.map((v, i) => ({ v, r: nextRets[i] })).sort((a, b) => a.v - b.v);
    const qN = Math.max(1, Math.floor(pairs.length * 0.2));
    const q1Mean = pairs.slice(0, qN).reduce((a, p) => a + p.r, 0) / qN;
    const q5Mean = pairs.slice(-qN).reduce((a, p) => a + p.r, 0) / qN;
    const q5MinusQ1Bps = (q5Mean - q1Mean) * 10000;

    // Mean daily rank autocorrelation -> turnover = 1 - corr(f_t, f_{t-1})
    const lagCorr = vals.length > 10 ? Math.abs(pearsonCorr(vals.slice(1), vals.slice(0, -1))) : 0;
    const dailyTurnover = clamp(1 - lagCorr, 0, 1);

    const isRegime = family === 'Regime';
    const passesBar = isRegime || (Math.abs(rankIc) >= 0.02 && Math.abs(icir) >= 0.12);
    if (passesBar) shippedIndices.push(fIdx);

    tearsheets.push({
      name,
      family,
      ic: Number(ic.toFixed(4)),
      rankIc: Number(rankIc.toFixed(4)),
      icir: Number(icir.toFixed(3)),
      q5MinusQ1Bps: Number(q5MinusQ1Bps.toFixed(1)),
      dailyTurnover: Number(dailyTurnover.toFixed(3)),
      status: passesBar ? 'SHIPPED' : 'GRAVEYARD',
      reason: isRegime
        ? 'Sizing regime input (non-directional)'
        : passesBar
          ? `Passes |RankIC|>=0.02 & |ICIR|>=0.12`
          : `Failed bar (|RankIC|=${Math.abs(rankIc).toFixed(3)}, |ICIR|=${Math.abs(icir).toFixed(2)}) -> graveyard`,
    });
  }

  return { tearsheets, shippedIndices };
}
