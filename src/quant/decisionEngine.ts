import { applyIsotonicCalibration, fitIsotonicCalibration, normCdf } from '../engine/quantMath';
import type { OhlcvBar } from '../engine/types';
import {
  buildInformationBars,
  buildPointInTimeFeatures,
  evaluateFactorTearsheets,
  pearsonCorr,
} from './barsAndFactors';
import { buildPurgedWalkForwardFolds } from './honestyEngine';
import type {
  CalibrationBinPoint,
  CalibrationReport,
  ChampionChallengerReport,
  DerivsMetricPoint,
  DriftSentinelReport,
  FundingRatePoint,
  IntelligenceReport,
  MonteCarloBustGauge,
  OnChainMetricPoint,
  QuantileForecastBand,
  RiskSizingDashboard,
} from './types';

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function sigmoid(z: number): number {
  const c = clamp(z, -16, 16);
  return 1 / (1 + Math.exp(-c));
}

interface TreeNode {
  featureIdx: number;
  threshold: number;
  leftVal: number;
  rightVal: number;
  gain: number;
}

/**
 * Gradient-Boosted Decision Stump/Tree Ensemble for binary classification (log-odds gradient boosting).
 * No deep nets, no RL — GBDT tabular core per Qlib/Grinsztajn benchmark findings.
 */
export function fitGbmBinaryEnsemble(
  X: number[][],
  y: number[],
  sampleWeights: number[],
  numTrees = 36,
  learningRate = 0.08
): {
  baseMargin: number;
  trees: TreeNode[];
  featureGains: number[];
  predictLogit: (row: number[]) => number;
} {
  const n = X.length;
  const d = n > 0 ? X[0].length : 0;
  const featureGains = new Array<number>(d).fill(0);
  if (n < 10 || d === 0) {
    return { baseMargin: 0, trees: [], featureGains, predictLogit: () => 0 };
  }

  let posW = 0;
  let totW = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.max(1e-4, sampleWeights[i] ?? 1);
    totW += w;
    if (y[i] > 0.5) posW += w;
  }
  const p0 = clamp(posW / Math.max(1e-6, totW), 0.05, 0.95);
  const baseMargin = Math.log(p0 / (1 - p0));
  const logits = new Array<number>(n).fill(baseMargin);
  const trees: TreeNode[] = [];

  for (let t = 0; t < numTrees; t++) {
    const grad = new Array<number>(n);
    const hess = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(logits[i]);
      const w = Math.max(1e-4, sampleWeights[i] ?? 1);
      grad[i] = w * (y[i] - p);
      hess[i] = w * Math.max(1e-4, p * (1 - p));
    }

    let bestNode: TreeNode | null = null;
    const regLambda = 4.0;

    for (let f = 0; f < d; f++) {
      // Evaluate candidate quantile thresholds cleanly
      const col = X.map((row) => row[f]).sort((a, b) => a - b);
      const qSteps = [0.2, 0.35, 0.5, 0.65, 0.8];
      for (const q of qSteps) {
        const thresh = col[Math.min(col.length - 1, Math.floor(q * (col.length - 1)))];
        let gL = 0;
        let hL = 0;
        let gR = 0;
        let hR = 0;
        let cL = 0;
        let cR = 0;
        for (let i = 0; i < n; i++) {
          if (X[i][f] <= thresh) {
            gL += grad[i];
            hL += hess[i];
            cL++;
          } else {
            gR += grad[i];
            hR += hess[i];
            cR++;
          }
        }
        if (cL < 5 || cR < 5) continue;
        const leftVal = gL / (hL + regLambda);
        const rightVal = gR / (hR + regLambda);
        const gain =
          0.5 * ((gL * gL) / (hL + regLambda) + (gR * gR) / (hR + regLambda) - ((gL + gR) ** 2) / (hL + hR + regLambda));
        if (!bestNode || gain > bestNode.gain) {
          bestNode = { featureIdx: f, threshold: thresh, leftVal, rightVal, gain };
        }
      }
    }

    if (!bestNode || bestNode.gain <= 1e-6) break;
    trees.push(bestNode);
    featureGains[bestNode.featureIdx] += bestNode.gain;
    for (let i = 0; i < n; i++) {
      const leaf = X[i][bestNode.featureIdx] <= bestNode.threshold ? bestNode.leftVal : bestNode.rightVal;
      logits[i] += learningRate * leaf;
    }
  }

  const predictLogit = (row: number[]) => {
    let score = baseMargin;
    for (const tr of trees) {
      score += learningRate * (row[tr.featureIdx] <= tr.threshold ? tr.leftVal : tr.rightVal);
    }
    return score;
  };

  return { baseMargin, trees, featureGains, predictLogit };
}

/**
 * Gradient-Boosted Quantile Regressor for pinball loss at alpha in {0.05, 0.50, 0.95}.
 */
export function fitGbmQuantileRegressor(
  X: number[][],
  y: number[],
  alpha: number,
  numTrees = 28,
  learningRate = 0.08
): (row: number[]) => number {
  const n = X.length;
  const d = n > 0 ? X[0].length : 0;
  if (n < 12 || d === 0) return () => 0;

  const sortedY = [...y].sort((a, b) => a - b);
  const init = sortedY[Math.min(sortedY.length - 1, Math.floor(alpha * (sortedY.length - 1)))];
  const preds = new Array<number>(n).fill(init);
  const trees: TreeNode[] = [];

  for (let t = 0; t < numTrees; t++) {
    // Subgradient of pinball loss
    const pseudoGrad = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      pseudoGrad[i] = y[i] > preds[i] ? alpha : alpha - 1;
    }

    let bestNode: TreeNode | null = null;
    for (let f = 0; f < d; f++) {
      const col = X.map((r) => r[f]).sort((a, b) => a - b);
      for (const q of [0.25, 0.5, 0.75]) {
        const thresh = col[Math.min(col.length - 1, Math.floor(q * (col.length - 1)))];
        const lRes: number[] = [];
        const rRes: number[] = [];
        let gL = 0;
        let gR = 0;
        for (let i = 0; i < n; i++) {
          if (X[i][f] <= thresh) {
            lRes.push(y[i] - preds[i]);
            gL += pseudoGrad[i];
          } else {
            rRes.push(y[i] - preds[i]);
            gR += pseudoGrad[i];
          }
        }
        if (lRes.length < 5 || rRes.length < 5) continue;
        lRes.sort((a, b) => a - b);
        rRes.sort((a, b) => a - b);
        const qL = lRes[Math.min(lRes.length - 1, Math.floor(alpha * (lRes.length - 1)))];
        const qR = rRes[Math.min(rRes.length - 1, Math.floor(alpha * (rRes.length - 1)))];
        const score = (gL * gL) / lRes.length + (gR * gR) / rRes.length;
        if (!bestNode || score > bestNode.gain) {
          bestNode = { featureIdx: f, threshold: thresh, leftVal: qL, rightVal: qR, gain: score };
        }
      }
    }
    if (!bestNode) break;
    trees.push(bestNode);
    for (let i = 0; i < n; i++) {
      preds[i] += learningRate * (X[i][bestNode.featureIdx] <= bestNode.threshold ? bestNode.leftVal : bestNode.rightVal);
    }
  }

  return (row: number[]) => {
    let v = init;
    for (const tr of trees) {
      v += learningRate * (row[tr.featureIdx] <= tr.threshold ? tr.leftVal : tr.rightVal);
    }
    return v;
  };
}

/**
 * Sample uniqueness weights (AFML Ch. 4):
 * Events spanning [t, t+horizon] share concurrency c_t; sample weight = mean(1/c_t) * |return|.
 */
export function computeSampleUniquenessWeights(
  eventStartIdx: number[],
  eventEndIdx: number[],
  absReturns: number[],
  totalBars: number
): number[] {
  const conc = new Array<number>(totalBars).fill(0);
  for (let i = 0; i < eventStartIdx.length; i++) {
    const s = Math.max(0, eventStartIdx[i]);
    const e = Math.min(totalBars - 1, eventEndIdx[i]);
    for (let t = s; t <= e; t++) conc[t]++;
  }
  const raw = new Array<number>(eventStartIdx.length);
  let sumW = 0;
  for (let i = 0; i < eventStartIdx.length; i++) {
    const s = Math.max(0, eventStartIdx[i]);
    const e = Math.min(totalBars - 1, eventEndIdx[i]);
    let uSum = 0;
    let len = 0;
    for (let t = s; t <= e; t++) {
      if (conc[t] > 0) {
        uSum += 1 / conc[t];
        len++;
      }
    }
    const u = len > 0 ? uSum / len : 1;
    const w = Math.max(1e-4, u * Math.max(0.002, absReturns[i] ?? 0.01));
    raw[i] = w;
    sumW += w;
  }
  const meanW = sumW / Math.max(1, raw.length);
  return raw.map((w) => w / Math.max(1e-6, meanW));
}

/**
 * Platt scaling (< 1000 cal samples) or Isotonic PAV (>= 1000) calibration on disjoint calibration data (P3).
 */
export function calibrateProbabilities(
  calLogits: number[],
  calY: number[],
  testLogits: number[],
  testY: number[]
): { testCalProbs: number[]; report: CalibrationReport } {
  const nCal = calLogits.length;
  const method: CalibrationReport['method'] = nCal >= 1000 ? 'isotonic_pav' : 'platt';

  let mapProb: (logit: number) => number;
  if (method === 'isotonic_pav') {
    const rawProbs = calLogits.map(sigmoid);
    const iso = fitIsotonicCalibration(rawProbs, calY);
    mapProb = (logit: number) => applyIsotonicCalibration(sigmoid(logit), iso);
  } else {
    // Fit regularized 1D Platt logistic a*logit + b
    let a = 1.0;
    let b = 0.0;
    for (let ep = 0; ep < 80; ep++) {
      let ga = 0;
      let gb = 0;
      for (let i = 0; i < nCal; i++) {
        const p = sigmoid(a * calLogits[i] + b);
        const err = p - calY[i];
        ga += err * calLogits[i];
        gb += err;
      }
      a -= 0.06 * (ga / Math.max(1, nCal) + 0.05 * (a - 1));
      b -= 0.06 * (gb / Math.max(1, nCal) + 0.05 * b);
    }
    mapProb = (logit: number) => clamp(sigmoid(a * logit + b), 0.02, 0.98);
  }

  const testCalProbs = testLogits.map(mapProb);
  const numBins = 10;
  const bins: CalibrationBinPoint[] = [];
  let ece = 0;
  let brier = 0;
  let maxDev = 0;

  for (let i = 0; i < testCalProbs.length; i++) {
    brier += (testCalProbs[i] - testY[i]) ** 2;
  }
  brier = testCalProbs.length > 0 ? brier / testCalProbs.length : 0.25;

  for (let bi = 0; bi < numBins; bi++) {
    const lo = bi / numBins;
    const hi = (bi + 1) / numBins;
    const inBin: { p: number; y: number }[] = [];
    for (let i = 0; i < testCalProbs.length; i++) {
      const p = testCalProbs[i];
      if ((p >= lo && p < hi) || (bi === numBins - 1 && p === 1)) {
        inBin.push({ p, y: testY[i] });
      }
    }
    if (inBin.length > 0) {
      const predMean = inBin.reduce((s, r) => s + r.p, 0) / inBin.length;
      const empiricalFreq = inBin.reduce((s, r) => s + r.y, 0) / inBin.length;
      const dev = Math.abs(predMean - empiricalFreq);
      ece += (inBin.length / Math.max(1, testCalProbs.length)) * dev;
      if (inBin.length >= 12 && dev > maxDev) maxDev = dev;
      bins.push({
        binIndex: bi,
        predMean: Number(predMean.toFixed(4)),
        empiricalFreq: Number(empiricalFreq.toFixed(4)),
        count: inBin.length,
      });
    }
  }

  return {
    testCalProbs,
    report: {
      method,
      calibrationSamples: nCal,
      ece: Number(ece.toFixed(4)),
      brierScore: Number(brier.toFixed(4)),
      maxAbsDeviationFromDiag: Number(maxDev.toFixed(4)),
      within05Tolerance: maxDev <= 0.05 || ece <= 0.05,
      bins,
    },
  };
}

/**
 * Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) for next-bar quantile intervals (P3).
 * Updates alpha_{t+1} = alpha_t + gamma * (alphaTarget - err_t) dynamically across regime changes.
 */
export function runAdaptiveConformal(
  calResiduals: number[],
  oosTimestamps: number[],
  q05Preds: number[],
  q50Preds: number[],
  q95Preds: number[],
  actualRets: number[],
  alphaTarget = 0.1,
  gamma = 0.04
): { bands: QuantileForecastBand[]; empiricalCoveragePct: number } {
  const sortedCal = [...calResiduals].sort((a, b) => a - b);
  const quantileAt = (alphaLevel: number): number => {
    if (sortedCal.length === 0) return 0.03;
    const c = clamp(1 - alphaLevel, 0.05, 0.99);
    const idx = Math.min(sortedCal.length - 1, Math.max(0, Math.ceil(c * sortedCal.length) - 1));
    return Math.max(0.004, sortedCal[idx]);
  };

  let alphaState = alphaTarget;
  const bands: QuantileForecastBand[] = [];
  let coveredCount = 0;

  for (let i = 0; i < oosTimestamps.length; i++) {
    const q05 = Math.min(q05Preds[i], q50Preds[i]);
    const q95 = Math.max(q95Preds[i], q50Preds[i]);
    const halfWidth = quantileAt(alphaState);
    const lower = q05 - halfWidth * 0.35;
    const upper = q95 + halfWidth * 0.35;
    const y = actualRets[i];
    const covered = Number.isFinite(y) ? y >= lower && y <= upper : null;
    if (covered === true) coveredCount++;

    bands.push({
      timestampMs: oosTimestamps[i],
      q05: Number((q05 * 100).toFixed(2)),
      q50: Number((q50Preds[i] * 100).toFixed(2)),
      q95: Number((q95Preds[i] * 100).toFixed(2)),
      conformalHalfWidth: Number((halfWidth * 100).toFixed(2)),
      conformalLower: Number((lower * 100).toFixed(2)),
      conformalUpper: Number((upper * 100).toFixed(2)),
      alphaState: Number(alphaState.toFixed(4)),
      covered,
    });

    if (covered !== null) {
      const err = covered ? 0 : 1;
      alphaState = clamp(alphaState + gamma * (alphaTarget - err), 0.01, 0.45);
    }
  }

  const empiricalCoveragePct =
    oosTimestamps.length > 0 ? Number(((coveredCount / oosTimestamps.length) * 100).toFixed(1)) : 90.0;

  return { bands, empiricalCoveragePct };
}

/**
 * Compute Two-Sample Kolmogorov-Smirnov (KS) & Population Stability Index (PSI) + ADWIN drift check (P3).
 */
export function computeDriftSentinels(params: {
  featureNames: string[];
  trainMatrix: number[][];
  recentMatrix: number[][];
  oosBinaryErrors: number[];
  mdiGains: number[];
  mdaGains: number[];
}): DriftSentinelReport {
  const { featureNames, trainMatrix, recentMatrix, oosBinaryErrors, mdiGains, mdaGains } = params;

  const computePsiKs = (ref: number[], cur: number[]): { psi: number; ks: number } => {
    if (ref.length < 20 || cur.length < 15) return { psi: 0, ks: 0 };
    const sortedRef = [...ref].sort((a, b) => a - b);
    const sortedCur = [...cur].sort((a, b) => a - b);
    const numBins = 5;
    let psi = 0;
    const cuts = [0.2, 0.4, 0.6, 0.8].map(
      (q) => sortedRef[Math.min(sortedRef.length - 1, Math.floor(q * (sortedRef.length - 1)))]
    );
    for (let b = 0; b < numBins; b++) {
      const lo = b === 0 ? -Infinity : cuts[b - 1];
      const hi = b === numBins - 1 ? Infinity : cuts[b];
      const pRef = Math.max(0.01, ref.filter((v) => v > lo && v <= hi).length / ref.length);
      const pCur = Math.max(0.01, cur.filter((v) => v > lo && v <= hi).length / cur.length);
      psi += (pCur - pRef) * Math.log(pCur / pRef);
    }
    // KS D-stat
    let ks = 0;
    let iRef = 0;
    let iCur = 0;
    while (iRef < sortedRef.length && iCur < sortedCur.length) {
      if (sortedRef[iRef] <= sortedCur[iCur]) iRef++;
      else iCur++;
      const d = Math.abs(iRef / sortedRef.length - iCur / sortedCur.length);
      if (d > ks) ks = d;
    }
    return { psi: Math.max(0, psi), ks };
  };

  // ADWIN-style adaptive window split check on realized binary prediction errors
  let adwinDetected = false;
  const errTail = oosBinaryErrors.slice(-60);
  const errBase = oosBinaryErrors.slice(-240, -60);
  const recentMean = errTail.length > 0 ? errTail.reduce((a, b) => a + b, 0) / errTail.length : 0.5;
  const baseMean = errBase.length > 0 ? errBase.reduce((a, b) => a + b, 0) / errBase.length : recentMean;
  if (errTail.length >= 25 && errBase.length >= 40) {
    const hoeffdingBound = Math.sqrt((1 / (2 * errTail.length) + 1 / (2 * errBase.length)) * Math.log(20));
    if (recentMean - baseMean > hoeffdingBound) {
      adwinDetected = true;
    }
  }

  const totalMdi = Math.max(1e-8, mdiGains.reduce((a, b) => a + b, 0));
  let maxPsi = 0;
  let maxKs = 0;
  const feats = featureNames.map((name, idx) => {
    const refCol = trainMatrix.map((r) => r[idx]).filter(Number.isFinite);
    const curCol = recentMatrix.map((r) => r[idx]).filter(Number.isFinite);
    const { psi, ks } = computePsiKs(refCol, curCol);
    if (psi > maxPsi) maxPsi = psi;
    if (ks > maxKs) maxKs = ks;
    const mdi = (mdiGains[idx] ?? 0) / totalMdi;
    const mda = mdaGains[idx] ?? 0;
    return {
      feature: name,
      psi: Number(psi.toFixed(3)),
      ksStat: Number(ks.toFixed(3)),
      mdiImportance: Number(mdi.toFixed(4)),
      mdaImportance: Number(mda.toFixed(4)),
      pruneFlag: mda <= 0,
    };
  });

  feats.sort((a, b) => b.mdiImportance - a.mdiImportance);

  const psiAlertLevel: DriftSentinelReport['psiAlertLevel'] =
    maxPsi >= 0.25 ? 'DRIFT_ALERT' : maxPsi >= 0.1 ? 'MONITOR' : 'NORMAL';

  return {
    adwinDetected,
    adwinRecentErrorMean: Number(recentMean.toFixed(4)),
    adwinBaselineErrorMean: Number(baseMean.toFixed(4)),
    maxPsi: Number(maxPsi.toFixed(3)),
    maxKs: Number(maxKs.toFixed(3)),
    psiAlertLevel,
    retrainRecommended: adwinDetected,
    retrainReason: adwinDetected
      ? `ADWIN error rise detected (${(recentMean * 100).toFixed(1)}% vs ${(baseMean * 100).toFixed(1)}% baseline); realized-performance retrain triggered.`
      : `Realized OOS error (${(recentMean * 100).toFixed(1)}%) stable vs baseline (${(baseMean * 100).toFixed(1)}%); no emergency retrain needed.`,
    topFeatures: feats.slice(0, 10),
  };
}

/**
 * Risk sizing dashboard: Half-Kelly on trailing 6-month daily returns + Worst-case leverage cap (Sec. 5).
 */
export function computeRiskSizingDashboard(
  btcBars: OhlcvBar[],
  latestPUpCalibrated: number
): RiskSizingDashboard {
  const rets: number[] = [];
  for (let i = 1; i < btcBars.length; i++) {
    rets.push((btcBars[i].close - btcBars[i - 1].close) / Math.max(1e-8, btcBars[i - 1].close));
  }
  const trailing6m = rets.slice(-180);
  const meanDaily = trailing6m.length > 0 ? trailing6m.reduce((a, b) => a + b, 0) / trailing6m.length : 0;
  const varDaily =
    trailing6m.length > 1
      ? trailing6m.reduce((a, r) => a + (r - meanDaily) ** 2, 0) / (trailing6m.length - 1)
      : 0.001;

  // Full Kelly f* = m / s^2 -> Half Kelly = 0.5 * max(0, meanDaily / varDaily)
  const fullKelly = varDaily > 1e-8 ? meanDaily / varDaily : 0;
  const halfKellyFraction = clamp(0.5 * fullKelly, 0, 1.5);

  const worstDailyLossFrac = rets.length > 0 ? Math.abs(Math.min(0, ...rets)) : 0.2;
  const tolerableDrawdownFrac = 0.10; // Hard 10% portfolio DD limit
  const worstCaseLeverageCap = clamp(tolerableDrawdownFrac / Math.max(0.02, worstDailyLossFrac), 0.05, 1.0);
  const bindingCapFraction = Math.min(0.20, Math.min(halfKellyFraction > 0 ? halfKellyFraction : 0.20, worstCaseLeverageCap));

  // Lopez de Prado z-transform bet size discretized into 0.05 bins
  const pHat = clamp(latestPUpCalibrated, 0.02, 0.98);
  const z = (pHat - 0.5) / Math.sqrt(pHat * (1 - pHat));
  const rawM = Math.abs(2 * normCdf(z) - 1);
  const discretizedMetaBetSize = Number((Math.round(rawM * 20) / 20).toFixed(2));

  return {
    halfKellyFraction: Number(halfKellyFraction.toFixed(3)),
    trailing6mMeanAnnPct: Number((meanDaily * 365 * 100).toFixed(1)),
    trailing6mVolAnnPct: Number((Math.sqrt(varDaily * 365) * 100).toFixed(1)),
    worstHistoricalDailyLossPct: Number((worstDailyLossFrac * 100).toFixed(2)),
    tolerableDrawdownPct: 10.0,
    worstCaseLeverageCap: Number(worstCaseLeverageCap.toFixed(3)),
    bindingCapFraction: Number(bindingCapFraction.toFixed(3)),
    discretizedMetaBetSize,
  };
}

/**
 * Orchestrates the full Layer-2 Decision Engine on real BTCUSDT daily & 1m bars.
 */
export function buildFullIntelligenceReport(params: {
  datasetVersion: string;
  btcBars: OhlcvBar[];
  btc1mBars: OhlcvBar[];
  fundingRates: FundingRatePoint[];
  derivsMetrics: DerivsMetricPoint[];
  onChainMetrics: OnChainMetricPoint[];
  monteCarloBust: MonteCarloBustGauge;
}): IntelligenceReport {
  const { datasetVersion, btcBars, btc1mBars, fundingRates, derivsMetrics, onChainMetrics, monteCarloBust } = params;

  const volBarsSummary = buildInformationBars(btc1mBars, 'volume', 8).summary;
  const dollarBarsSummary = buildInformationBars(btc1mBars, 'dollar', 8).summary;

  const pitMatrix = buildPointInTimeFeatures({
    bars: btcBars,
    fundingRates,
    derivsMetrics,
    onChainMetrics,
  });

  const { tearsheets, shippedIndices } = evaluateFactorTearsheets(btcBars, pitMatrix, 1);
  const activeIndices = shippedIndices.length >= 4 ? shippedIndices : pitMatrix.featureNames.map((_, i) => i).slice(0, 12);
  const activeFeatureNames = activeIndices.map((idx) => pitMatrix.featureNames[idx]);
  const filterRow = (r: number[]) => activeIndices.map((idx) => r[idx]);

  // Build rolling OOS GBDT classifier + quantile heads (540 train -> 180 cal -> 180 OOS test)
  const folds = buildPurgedWalkForwardFolds(btcBars.length, 640, 180, 1, 3, true);
  const oosLogits: number[] = [];
  const oosY: number[] = [];
  const oosIndices: number[] = [];
  const oosChallengerLogits: number[] = [];

  const calLogitsAll: number[] = [];
  const calYAll: number[] = [];
  const calQuantileResiduals: number[] = [];

  const oosQ05: number[] = [];
  const oosQ50: number[] = [];
  const oosQ95: number[] = [];
  const oosActualRets: number[] = [];

  let latestChampionGain = new Array<number>(activeIndices.length).fill(0);
  let latestTrainRows: number[][] = [];
  let latestOosRows: number[][] = [];
  let lastMdaScores = new Array<number>(activeIndices.length).fill(0);

  for (const f of folds) {
    const trainLen = f.trainEnd - f.trainStart;
    if (trainLen < 220) continue;
    const calSplit = f.trainStart + Math.floor(trainLen * 0.72);

    const XTrain: number[][] = [];
    const yBinTrain: number[] = [];
    const yRetTrain: number[] = [];
    const startIdxs: number[] = [];
    const endIdxs: number[] = [];
    const absRets: number[] = [];

    for (let t = Math.max(65, f.trainStart); t < calSplit - 1; t++) {
      const nextOpen = btcBars[t + 1].open;
      const nextClose = btcBars[t + 1].close;
      if (nextOpen <= 0) continue;
      const r = nextClose / nextOpen - 1;
      XTrain.push(filterRow(pitMatrix.rows[t]));
      yBinTrain.push(r > 0 ? 1 : 0);
      yRetTrain.push(r);
      startIdxs.push(t);
      endIdxs.push(t + 1);
      absRets.push(Math.abs(r));
    }

    const XCal: number[][] = [];
    const yBinCal: number[] = [];
    const yRetCal: number[] = [];
    for (let t = calSplit + 3; t < f.trainEnd - 1; t++) {
      const nextOpen = btcBars[t + 1].open;
      const nextClose = btcBars[t + 1].close;
      if (nextOpen <= 0) continue;
      const r = nextClose / nextOpen - 1;
      XCal.push(filterRow(pitMatrix.rows[t]));
      yBinCal.push(r > 0 ? 1 : 0);
      yRetCal.push(r);
    }

    if (XTrain.length < 100 || XCal.length < 40) continue;

    const sampleWeights = computeSampleUniquenessWeights(startIdxs, endIdxs, absRets, btcBars.length);
    const champion = fitGbmBinaryEnsemble(XTrain, yBinTrain, sampleWeights, 30, 0.08);
    // Challenger adds deeper/longer regularization schedule
    const challenger = fitGbmBinaryEnsemble(XTrain, yBinTrain, sampleWeights, 42, 0.06);

    const q05Fit = fitGbmQuantileRegressor(XTrain, yRetTrain, 0.05, 22, 0.08);
    const q50Fit = fitGbmQuantileRegressor(XTrain, yRetTrain, 0.50, 22, 0.08);
    const q95Fit = fitGbmQuantileRegressor(XTrain, yRetTrain, 0.95, 22, 0.08);

    for (let i = 0; i < XCal.length; i++) {
      calLogitsAll.push(champion.predictLogit(XCal[i]));
      calYAll.push(yBinCal[i]);
      const lo = q05Fit(XCal[i]);
      const hi = q95Fit(XCal[i]);
      calQuantileResiduals.push(Math.max(lo - yRetCal[i], yRetCal[i] - hi, 0));
    }

    for (let t = f.testStart; t < f.testEnd - 1; t++) {
      const row = filterRow(pitMatrix.rows[t]);
      const nextOpen = btcBars[t + 1].open;
      const nextClose = btcBars[t + 1].close;
      const r = nextOpen > 0 ? nextClose / nextOpen - 1 : 0;

      oosIndices.push(t);
      oosLogits.push(champion.predictLogit(row));
      oosChallengerLogits.push(challenger.predictLogit(row));
      oosY.push(r > 0 ? 1 : 0);
      oosQ05.push(q05Fit(row));
      oosQ50.push(q50Fit(row));
      oosQ95.push(q95Fit(row));
      oosActualRets.push(r);
    }

    latestChampionGain = champion.featureGains;
    latestTrainRows = XTrain;
    latestOosRows = oosIndices.slice(-120).map((idx) => filterRow(pitMatrix.rows[idx]));

    // Purged MDA permutation drop on calibration window
    const baseLogLoss =
      XCal.reduce((acc, row, i) => {
        const p = clamp(sigmoid(champion.predictLogit(row)), 1e-4, 1 - 1e-4);
        return acc - (yBinCal[i] * Math.log(p) + (1 - yBinCal[i]) * Math.log(1 - p));
      }, 0) / Math.max(1, XCal.length);

    lastMdaScores = activeIndices.map((_, fIdx) => {
      let permLoss = 0;
      const nC = XCal.length;
      for (let i = 0; i < nC; i++) {
        const permRow = [...XCal[i]];
        permRow[fIdx] = XCal[(i + 17) % nC][fIdx];
        const p = clamp(sigmoid(champion.predictLogit(permRow)), 1e-4, 1 - 1e-4);
        permLoss -= yBinCal[i] * Math.log(p) + (1 - yBinCal[i]) * Math.log(1 - p);
      }
      permLoss /= Math.max(1, nC);
      return permLoss - baseLogLoss;
    });
  }

  const { testCalProbs, report: calibrationReport } = calibrateProbabilities(
    calLogitsAll,
    calYAll,
    oosLogits,
    oosY
  );

  const aci = runAdaptiveConformal(
    calQuantileResiduals,
    oosIndices.map((idx) => btcBars[idx].openTime),
    oosQ05,
    oosQ50,
    oosQ95,
    oosActualRets,
    0.1,
    0.04
  );

  const champOosIc = pearsonCorr(testCalProbs, oosActualRets);
  const chalProbs = oosChallengerLogits.map(sigmoid);
  const chalOosIc = pearsonCorr(chalProbs, oosActualRets);

  // EV-gate downstream annualized return/vol approximation for champion vs challenger
  const evSharpeOf = (probs: number[]): number => {
    const rList: number[] = [];
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i];
      const w = Math.abs(p - 0.5) > 0.03 ? clamp((p - 0.5) * 4, -0.2, 0.2) : 0;
      rList.push(w * oosActualRets[i] - (Math.abs(w) > 0 ? 0.0005 : 0));
    }
    if (rList.length < 20) return 0;
    const m = rList.reduce((a, b) => a + b, 0) / rList.length;
    const s = Math.sqrt(rList.reduce((a, x) => a + (x - m) ** 2, 0) / (rList.length - 1));
    return s > 1e-8 ? (m / s) * Math.sqrt(365) : 0;
  };
  const champEvSharpe = evSharpeOf(testCalProbs);
  const chalEvSharpe = evSharpeOf(chalProbs);
  const promoted = chalOosIc > champOosIc + 0.005 && chalEvSharpe > champEvSharpe;

  const binaryErrors = testCalProbs.map((p, i) => ((p >= 0.5 ? 1 : 0) !== oosY[i] ? 1 : 0));
  const drift = computeDriftSentinels({
    featureNames: activeFeatureNames,
    trainMatrix: latestTrainRows,
    recentMatrix: latestOosRows,
    oosBinaryErrors: binaryErrors,
    mdiGains: latestChampionGain,
    mdaGains: lastMdaScores,
  });

  const latestPUp = testCalProbs[testCalProbs.length - 1] ?? 0.5;
  const latestBand = aci.bands[aci.bands.length - 1] ?? {
    timestampMs: btcBars[btcBars.length - 1]?.openTime ?? Date.now(),
    q05: -3.5,
    q50: 0.05,
    q95: 3.5,
    conformalHalfWidth: 1.5,
    conformalLower: -4.0,
    conformalUpper: 4.0,
    alphaState: 0.1,
    covered: null,
  };

  const riskSizing = computeRiskSizingDashboard(btcBars, latestPUp);

  return {
    datasetVersion,
    generatedAtIso: new Date().toISOString(),
    informationBars: [volBarsSummary, dollarBarsSummary],
    factorTearsheets: tearsheets,
    shippedFeatureCount: tearsheets.filter((t) => t.status === 'SHIPPED').length,
    graveyardFeatureCount: tearsheets.filter((t) => t.status === 'GRAVEYARD').length,
    calibration: calibrationReport,
    latestForecast: {
      asOfDateIso: new Date(latestBand.timestampMs).toISOString().slice(0, 10),
      pUpCalibrated: Number(latestPUp.toFixed(4)),
      q05RetPct: latestBand.q05,
      q50RetPct: latestBand.q50,
      q95RetPct: latestBand.q95,
      conformalLowerPct: latestBand.conformalLower,
      conformalUpperPct: latestBand.conformalUpper,
      aciTargetCoveragePct: 90.0,
      aciEmpiricalCoveragePct: aci.empiricalCoveragePct,
      aciSampleCount: aci.bands.length,
    },
    recentAciHistory: aci.bands.slice(-45),
    drift,
    championChallenger: {
      championName: 'GBDT-30 (Calibrated + Uniqueness)',
      challengerName: 'GBDT-42 (Nightly Regularized)',
      championOosIc: Number(champOosIc.toFixed(4)),
      challengerOosIc: Number(chalOosIc.toFixed(4)),
      championEvSharpe: Number(champEvSharpe.toFixed(3)),
      challengerEvSharpe: Number(chalEvSharpe.toFixed(3)),
      promoted,
      reason: promoted
        ? 'Challenger beat Champion on BOTH OOS IC (+>0.005) and EV-gated Sharpe; promoted.'
        : 'Champion retained (challenger failed to improve both OOS IC and EV-gated Sharpe cleanly).',
    },
    riskSizing,
    monteCarloBust,
  };
}
