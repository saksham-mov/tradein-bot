import {
  applyIsotonicCalibration,
  benjaminiHochberg,
  brierLosses,
  computeRegimeIcs,
  computeReturnStats,
  deflatedSharpe,
  dieboldMariano,
  expectedCalibrationError,
  fitIsotonicCalibration,
  movingBlockBootstrapSharpe,
  neweyWestTstat,
  pboCscv,
  spearmanIc,
} from './quantMath';
import type {
  BacktestEquityPoint,
  CostSensitivityRow,
  FeatureImportance,
  HoldoutEvalResult,
  MlInterval,
  MlModelType,
  MlTrainingReport,
  OhlcvBar,
  QuantLabGateDetail,
  QuantLabValidationReport,
  TrainedMlModel,
  TrainedStump,
  TrainedTreeNode,
} from './types';

export const FEATURE_META: { name: string; label: string }[] = [
  { name: 'ret1', label: '1-Bar Momentum' },
  { name: 'ret3', label: '3-Bar Return' },
  { name: 'ret6', label: '6-Bar Return' },
  { name: 'ret12', label: '12-Bar Return' },
  { name: 'zscore20', label: '20-Bar Z-Score' },
  { name: 'zscore50', label: '50-Bar Z-Score' },
  { name: 'vol20', label: '20-Bar Volatility' },
  { name: 'volRatio', label: 'Vol Regime (5/20)' },
  { name: 'rsi14', label: 'RSI-14 Centered' },
  { name: 'hlRange', label: 'Normalized Range' },
  { name: 'volumeZ', label: '20-Bar Volume Z' },
  { name: 'bodyImbalance', label: 'Candle Pressure' },
];

const FEATURE_WARMUP = 55;
const TEN_YEARS_MS = 10 * 365 * 24 * 60 * 60 * 1000;

export function intervalToMs(interval: MlInterval): number {
  return interval === '4h' ? 4 * 60 * 60 * 1000 : 24 * 60 * 60 * 1000;
}

/**
 * Fetches up to 10 years of real historical BTCUSDT OHLCV bars from Binance public data-api
 * (starting from BTCUSDT exchange inception Aug 2017 through present).
 */
export async function fetchTenYearKlines(
  interval: MlInterval,
  onProgress?: (pct: number, message: string) => void
): Promise<{ bars: OhlcvBar[]; dataSource: 'binance_vision' }> {
  const endMs = Date.now();
  const startMs = endMs - TEN_YEARS_MS;
  const stepMs = intervalToMs(interval);
  const binanceInceptionMs = Date.UTC(2017, 7, 17); // 2017-08-17
  const effectiveSpanMs = Math.max(stepMs, endMs - Math.max(startMs, binanceInceptionMs));
  const expectedBars = Math.ceil(effectiveSpanMs / stepMs);
  const bars: OhlcvBar[] = [];

  let cursor = startMs;
  let page = 0;

  while (cursor < endMs - stepMs) {
    page += 1;
    const url = `https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=${interval}&startTime=${cursor}&endTime=${endMs}&limit=1000`;
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Binance historical API returned HTTP ${res.status}`);
    }
    const rows = (await res.json()) as unknown[][];
    if (!Array.isArray(rows) || rows.length === 0) {
      break;
    }

    for (const row of rows) {
      bars.push({
        openTime: Number(row[0]),
        open: Number(row[1]),
        high: Number(row[2]),
        low: Number(row[3]),
        close: Number(row[4]),
        volume: Number(row[5]),
        closeTime: Number(row[6]),
      });
    }

    const lastOpen = Number(rows[rows.length - 1][0]);
    if (lastOpen <= cursor) break;
    cursor = lastOpen + stepMs;

    const pct = Math.min(72, Math.round((bars.length / expectedBars) * 72));
    onProgress?.(pct, `Fetched ${bars.length.toLocaleString()} real BTCUSDT ${interval} candles...`);

    if (rows.length < 1000 || page > 30) {
      break;
    }
  }

  if (bars.length < 300) {
    throw new Error('Insufficient real historical bars returned from Binance.');
  }

  return { bars, dataSource: 'binance_vision' };
}

/**
 * Computes strictly causal quantitative features at bar index `idx` using ONLY bars[0..idx].
 */
export function computeCausalFeaturesAt(bars: OhlcvBar[], idx: number): number[] | null {
  if (idx < FEATURE_WARMUP || idx >= bars.length) return null;

  const c = bars[idx].close;
  if (!(c > 0)) return null;

  const ret1 = Math.log(c / Math.max(1e-8, bars[idx - 1].close));
  const ret3 = Math.log(c / Math.max(1e-8, bars[idx - 3].close));
  const ret6 = Math.log(c / Math.max(1e-8, bars[idx - 6].close));
  const ret12 = Math.log(c / Math.max(1e-8, bars[idx - 12].close));

  // 20-bar price Z-score
  let sum20 = 0;
  for (let k = idx - 19; k <= idx; k++) sum20 += bars[k].close;
  const mean20 = sum20 / 20;
  let sq20 = 0;
  for (let k = idx - 19; k <= idx; k++) {
    const d = bars[k].close - mean20;
    sq20 += d * d;
  }
  const std20 = Math.sqrt(sq20 / 20);
  const zscore20 = std20 > 0 ? (c - mean20) / std20 : 0;

  // 50-bar price Z-score
  let sum50 = 0;
  for (let k = idx - 49; k <= idx; k++) sum50 += bars[k].close;
  const mean50 = sum50 / 50;
  let sq50 = 0;
  for (let k = idx - 49; k <= idx; k++) {
    const d = bars[k].close - mean50;
    sq50 += d * d;
  }
  const std50 = Math.sqrt(sq50 / 50);
  const zscore50 = std50 > 0 ? (c - mean50) / std50 : 0;

  // 20-bar and 5-bar return volatility
  const rets20: number[] = [];
  for (let k = idx - 19; k <= idx; k++) {
    rets20.push(Math.log(bars[k].close / Math.max(1e-8, bars[k - 1].close)));
  }
  const rMean20 = rets20.reduce((a, b) => a + b, 0) / 20;
  const vol20 = Math.sqrt(rets20.reduce((a, r) => a + (r - rMean20) ** 2, 0) / 20);

  const rets5 = rets20.slice(15);
  const rMean5 = rets5.reduce((a, b) => a + b, 0) / 5;
  const vol5 = Math.sqrt(rets5.reduce((a, r) => a + (r - rMean5) ** 2, 0) / 5);
  const volRatio = vol20 > 1e-8 ? vol5 / vol20 : 1;

  // RSI-14 centered around 0 in [-1, 1]
  let gains = 0;
  let losses = 0;
  for (let k = idx - 13; k <= idx; k++) {
    const diff = bars[k].close - bars[k - 1].close;
    if (diff > 0) gains += diff;
    else losses -= diff;
  }
  const rs = losses > 1e-8 ? gains / losses : gains > 0 ? 100 : 1;
  const rsi = 100 - 100 / (1 + rs);
  const rsi14 = (rsi - 50) / 50;

  // High-Low normalized range
  const bar = bars[idx];
  const hlSpan = Math.max(0, bar.high - bar.low);
  const hlRange = hlSpan / c;

  // 20-bar volume Z-score
  let vSum = 0;
  for (let k = idx - 19; k <= idx; k++) vSum += bars[k].volume;
  const vMean = vSum / 20;
  let vSq = 0;
  for (let k = idx - 19; k <= idx; k++) {
    const d = bars[k].volume - vMean;
    vSq += d * d;
  }
  const vStd = Math.sqrt(vSq / 20);
  const volumeZ = vStd > 0 ? Math.max(-4, Math.min(4, (bar.volume - vMean) / vStd)) : 0;

  // Candle body pressure
  const bodyImbalance = hlSpan > 1e-8 ? (bar.close - bar.open) / hlSpan : 0;

  return [
    ret1,
    ret3,
    ret6,
    ret12,
    zscore20,
    zscore50,
    vol20,
    volRatio,
    rsi14,
    hlRange,
    volumeZ,
    bodyImbalance,
  ];
}

function sigmoid(z: number): number {
  const clamped = Math.max(-25, Math.min(25, z));
  return 1 / (1 + Math.exp(-clamped));
}

function computeRocAuc(probs: number[], labels: number[]): number {
  const pairs = probs.map((p, i) => ({ p, y: labels[i] }));
  pairs.sort((a, b) => a.p - b.p);
  let nPos = 0;
  let nNeg = 0;
  for (const l of labels) {
    if (l === 1) nPos++;
    else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;

  let rankSum = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i;
    while (j + 1 < pairs.length && pairs[j + 1].p === pairs[i].p) {
      j++;
    }
    const avgRank = (i + 1 + (j + 1)) / 2;
    for (let k = i; k <= j; k++) {
      if (pairs[k].y === 1) rankSum += avgRank;
    }
    i = j + 1;
  }
  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

function trainLogisticRegression(
  X: number[][],
  y: number[],
  l2 = 0.02,
  epochs = 160,
  lr = 0.12
): { weights: number[]; bias: number } {
  const n = X.length;
  const d = X[0].length;
  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;
    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = X[i];
      for (let j = 0; j < d; j++) z += weights[j] * row[j];
      const err = sigmoid(z) - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) gradW[j] += err * row[j];
    }
    const step = lr / (1 + epoch * 0.015);
    bias -= step * (gradB / n);
    for (let j = 0; j < d; j++) {
      weights[j] -= step * (gradW[j] / n + l2 * weights[j]);
    }
  }
  return { weights, bias };
}

function trainBoostedStumps(
  X: number[][],
  y: number[],
  numLearners = 24
): TrainedStump[] {
  const n = X.length;
  const d = X[0].length;
  const sampleWeights = new Array<number>(n).fill(1 / n);
  const stumps: TrainedStump[] = [];

  // Candidate thresholds from quantiles on standardized features
  const thresholds = [-1.5, -0.9, -0.45, 0, 0.45, 0.9, 1.5];

  for (let m = 0; m < numLearners; m++) {
    let bestErr = Infinity;
    let bestFeat = 0;
    let bestThresh = 0;
    let bestPolarity: 1 | -1 = 1;

    for (let j = 0; j < d; j++) {
      for (const thresh of thresholds) {
        let errPos = 0;
        let errNeg = 0;
        for (let i = 0; i < n; i++) {
          const predPos = X[i][j] >= thresh ? 1 : 0;
          if (predPos !== y[i]) errPos += sampleWeights[i];
          else errNeg += sampleWeights[i];
        }
        if (errPos < bestErr) {
          bestErr = errPos;
          bestFeat = j;
          bestThresh = thresh;
          bestPolarity = 1;
        }
        if (errNeg < bestErr) {
          bestErr = errNeg;
          bestFeat = j;
          bestThresh = thresh;
          bestPolarity = -1;
        }
      }
    }

    const eps = 1e-6;
    const clippedErr = Math.max(eps, Math.min(0.499, bestErr));
    const alpha = 0.5 * Math.log((1 - clippedErr) / clippedErr);
    stumps.push({
      featureIndex: bestFeat,
      threshold: bestThresh,
      polarity: bestPolarity,
      alpha,
    });

    let normSum = 0;
    for (let i = 0; i < n; i++) {
      const pred =
        bestPolarity === 1
          ? X[i][bestFeat] >= bestThresh
            ? 1
            : -1
          : X[i][bestFeat] < bestThresh
            ? 1
            : -1;
      const targetSigned = y[i] === 1 ? 1 : -1;
      sampleWeights[i] *= Math.exp(-alpha * targetSigned * pred);
      normSum += sampleWeights[i];
    }
    if (normSum > 0) {
      for (let i = 0; i < n; i++) sampleWeights[i] /= normSum;
    }
  }

  return stumps;
}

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

function giniImpurity(posCount: number, totalCount: number): number {
  if (totalCount <= 0) return 0;
  const p = posCount / totalCount;
  return 2 * p * (1 - p);
}

function buildDecisionTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  mtry: number,
  rand: () => number,
  featGain: number[]
): TrainedTreeNode {
  let posCount = 0;
  for (let k = 0; k < indices.length; k++) {
    if (y[indices[k]] === 1) posCount++;
  }
  const n = indices.length;
  const leafProb = n > 0 ? (posCount + 1) / (n + 2) : 0.5;

  if (depth >= maxDepth || n < 24 || posCount === 0 || posCount === n) {
    return { prob: leafProb };
  }

  const d = X[0].length;
  const candidateFeats: number[] = [];
  const allFeats = Array.from({ length: d }, (_, idx) => idx);
  for (let k = 0; k < mtry && allFeats.length > 0; k++) {
    const pick = Math.floor(rand() * allFeats.length);
    candidateFeats.push(allFeats[pick]);
    allFeats.splice(pick, 1);
  }

  const parentGini = giniImpurity(posCount, n);
  const thresholds = [-1.2, -0.6, -0.2, 0.2, 0.6, 1.2];
  let bestGain = 0.0005;
  let bestFeat = -1;
  let bestThresh = 0;

  for (const j of candidateFeats) {
    for (const thresh of thresholds) {
      let leftN = 0;
      let leftPos = 0;
      for (let k = 0; k < n; k++) {
        const idx = indices[k];
        if (X[idx][j] < thresh) {
          leftN++;
          if (y[idx] === 1) leftPos++;
        }
      }
      const rightN = n - leftN;
      if (leftN < 8 || rightN < 8) continue;
      const rightPos = posCount - leftPos;
      const weightedGini =
        (leftN / n) * giniImpurity(leftPos, leftN) +
        (rightN / n) * giniImpurity(rightPos, rightN);
      const gain = parentGini - weightedGini;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = j;
        bestThresh = thresh;
      }
    }
  }

  if (bestFeat === -1) {
    return { prob: leafProb };
  }

  featGain[bestFeat] += bestGain * n;

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let k = 0; k < n; k++) {
    const idx = indices[k];
    if (X[idx][bestFeat] < bestThresh) leftIdx.push(idx);
    else rightIdx.push(idx);
  }

  return {
    featureIndex: bestFeat,
    threshold: bestThresh,
    left: buildDecisionTree(X, y, leftIdx, depth + 1, maxDepth, mtry, rand, featGain),
    right: buildDecisionTree(X, y, rightIdx, depth + 1, maxDepth, mtry, rand, featGain),
  };
}

function trainRandomForest(
  X: number[][],
  y: number[],
  numTrees = 20
): { forest: TrainedTreeNode[]; featGain: number[] } {
  const n = X.length;
  const d = X[0].length;
  const mtry = Math.max(2, Math.round(Math.sqrt(d)));
  const rand = mulberry32(421337);
  const forest: TrainedTreeNode[] = [];
  const featGain = new Array<number>(d).fill(0);

  for (let t = 0; t < numTrees; t++) {
    const sampleSize = Math.min(n, 2200);
    const bootIndices = new Array<number>(sampleSize);
    for (let i = 0; i < sampleSize; i++) {
      bootIndices[i] = Math.floor(rand() * n);
    }
    forest.push(buildDecisionTree(X, y, bootIndices, 0, 3, mtry, rand, featGain));
  }

  return { forest, featGain };
}

function predictTreeProb(node: TrainedTreeNode, xStd: number[]): number {
  let curr: TrainedTreeNode | undefined = node;
  while (curr && curr.featureIndex !== undefined && curr.threshold !== undefined) {
    curr = xStd[curr.featureIndex] < curr.threshold ? curr.left : curr.right;
  }
  return curr?.prob ?? 0.5;
}

function predictSingleStandardized(model: TrainedMlModel, xStd: number[]): number {
  if (model.modelType === 'logistic' && model.weights) {
    let z = model.bias ?? 0;
    for (let j = 0; j < xStd.length; j++) {
      z += model.weights[j] * xStd[j];
    }
    return sigmoid(z);
  }

  if (model.modelType === 'random_forest' && model.forest && model.forest.length > 0) {
    let sum = 0;
    for (const tree of model.forest) {
      sum += predictTreeProb(tree, xStd);
    }
    return sum / model.forest.length;
  }

  if (model.modelType === 'boosted_stumps' && model.stumps) {
    let margin = 0;
    let totalAlpha = 0;
    for (const s of model.stumps) {
      const pred =
        s.polarity === 1
          ? xStd[s.featureIndex] >= s.threshold
            ? 1
            : -1
          : xStd[s.featureIndex] < s.threshold
            ? 1
            : -1;
      margin += s.alpha * pred;
      totalAlpha += s.alpha;
    }
    const normalized = totalAlpha > 0 ? (margin / totalAlpha) * 3.0 : 0;
    return sigmoid(normalized);
  }

  return 0.5;
}

export function predictFromTrainedModel(model: TrainedMlModel, bars: OhlcvBar[]): number | null {
  if (bars.length <= FEATURE_WARMUP) return null;
  const raw = computeCausalFeaturesAt(bars, bars.length - 1);
  if (!raw) return null;
  const xStd = raw.map((val, j) => {
    const std = model.featureStds[j];
    return std > 1e-8 ? (val - model.featureMeans[j]) / std : 0;
  });
  const rawProb = predictSingleStandardized(model, xStd);
  return model.calibrator ? applyIsotonicCalibration(rawProb, model.calibrator) : rawProb;
}

interface CausalSample {
  barIdx: number;
  timestampMs: number;
  features: number[];
  label: number;
  fwdReturn: number;
  vol20: number;
  open: number;
  close: number;
  nextOpen: number;
  fillBarIdx: number;
}

export interface PurgedSplitFold {
  foldIndex: number;
  trainStart: number;
  trainEnd: number;
  valStart: number;
  valEnd: number;
  testStart: number;
  testEnd: number;
  purgeGap: number;
}

/**
 * Rolling chronological walk-forward folds with explicit purge + embargo (F4).
 * Drops `horizonBars + embargo` samples before validation and before test fold so no label window overlaps OOS.
 */
export function buildPurgedRollingSplits(
  sampleCount: number,
  horizonBars: number,
  embargoBars = 2,
  nFolds = 4
): PurgedSplitFold[] {
  const purgeGap = Math.max(2, horizonBars + embargoBars);
  if (sampleCount < 220) {
    const trainEnd = Math.floor(sampleCount * 0.6);
    const valStart = Math.min(sampleCount - 40, trainEnd + purgeGap);
    const valEnd = Math.floor(sampleCount * 0.8);
    const testStart = Math.min(sampleCount - 20, valEnd + purgeGap);
    return [
      {
        foldIndex: 0,
        trainStart: 0,
        trainEnd,
        valStart,
        valEnd,
        testStart,
        testEnd: sampleCount,
        purgeGap,
      },
    ];
  }

  const minTrain = Math.max(80, Math.floor(sampleCount * 0.45));
  const oosSpan = sampleCount - minTrain - purgeGap * 2;
  const foldTestLen = Math.max(25, Math.floor(oosSpan / nFolds));
  const valLen = Math.max(25, Math.floor(minTrain * 0.2));

  const folds: PurgedSplitFold[] = [];
  for (let f = 0; f < nFolds; f++) {
    const testStart = minTrain + purgeGap * 2 + f * foldTestLen;
    if (testStart >= sampleCount - 10) break;
    const testEnd = f === nFolds - 1 ? sampleCount : Math.min(sampleCount, testStart + foldTestLen);
    const valEnd = testStart - purgeGap;
    const valStart = Math.max(60 + purgeGap, valEnd - valLen);
    const trainEnd = valStart - purgeGap;
    if (trainEnd < 50) continue;
    folds.push({
      foldIndex: f,
      trainStart: 0,
      trainEnd,
      valStart,
      valEnd,
      testStart,
      testEnd,
      purgeGap,
    });
  }
  return folds;
}

export function runBidirectionalBacktest(
  samples: CausalSample[],
  probs: number[],
  entryThreshold: number,
  exitThreshold: number,
  costRate: number,
  barsPerYear: number
) {
  const initialEquity = 100;
  let equity = initialEquity;
  let positionSide: 'flat' | 'long' | 'short' = 'flat';
  let btcQty = 0;
  let entryFill = 0;
  let entryEquity = initialEquity;
  let winTrades = 0;
  let lossTrades = 0;
  let longTrades = 0;
  let shortTrades = 0;
  let grossProfit = 0;
  let grossLoss = 0;

  const shortEntryThreshold = Math.min(0.49, Math.max(0.05, 1 - entryThreshold));
  const shortExitThreshold = Math.max(0.5, Math.min(0.95, 1 - exitThreshold));

  const firstTestPrice = samples[0].nextOpen;
  const equityCurve: BacktestEquityPoint[] = [];
  const barReturns: number[] = [];
  let prevEquity = initialEquity;
  let peakEquity = initialEquity;
  let maxDrawdown = 0;

  const closeCurrent = (fillOpenPrice: number) => {
    let closedEquity = equity;
    if (positionSide === 'long') {
      const exitFill = fillOpenPrice * (1 - costRate);
      closedEquity = btcQty * exitFill;
      longTrades++;
    } else if (positionSide === 'short') {
      const coverFill = fillOpenPrice * (1 + costRate);
      closedEquity = Math.max(0, entryEquity + btcQty * (entryFill - coverFill));
      shortTrades++;
    }
    const tradePnl = closedEquity - entryEquity;
    if (tradePnl >= 0) {
      winTrades++;
      grossProfit += tradePnl;
    } else {
      lossTrades++;
      grossLoss += Math.abs(tradePnl);
    }
    equity = closedEquity;
    positionSide = 'flat';
    btcQty = 0;
    entryFill = 0;
  };

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    // STRICT F4 INVARIANT: signal decided at bar[s.barIdx].close fills strictly at bar[s.barIdx + 1].open!
    if (s.fillBarIdx !== s.barIdx + 1) {
      throw new Error('Backtest contract violation: next-open fill index must equal signalBarIdx + 1.');
    }
    const execOpenPrice = s.nextOpen;
    const markClosePrice = s.close;
    const prob = probs[i];
    const isLast = i === samples.length - 1;

    if (positionSide === 'long') {
      if (prob <= exitThreshold || isLast) closeCurrent(execOpenPrice);
    } else if (positionSide === 'short') {
      if (prob >= shortExitThreshold || isLast) closeCurrent(execOpenPrice);
    }

    if (positionSide === 'flat' && !isLast && equity > 1) {
      if (prob >= entryThreshold) {
        entryFill = execOpenPrice * (1 + costRate);
        entryEquity = equity;
        btcQty = equity / entryFill;
        positionSide = 'long';
      } else if (prob <= shortEntryThreshold) {
        entryFill = execOpenPrice * (1 - costRate);
        entryEquity = equity;
        btcQty = equity / entryFill;
        positionSide = 'short';
      }
    }

    let markEquity = equity;
    if (positionSide === 'long') {
      markEquity = btcQty * markClosePrice * (1 - costRate);
    } else if (positionSide === 'short') {
      markEquity = Math.max(0, entryEquity + btcQty * (entryFill - markClosePrice * (1 + costRate)));
    }

    const buyHoldEquity = (markClosePrice / Math.max(1e-8, firstTestPrice)) * initialEquity;
    const r = prevEquity > 0 ? (markEquity - prevEquity) / prevEquity : 0;
    barReturns.push(r);
    prevEquity = markEquity;

    if (markEquity > peakEquity) peakEquity = markEquity;
    const dd = peakEquity > 0 ? ((peakEquity - markEquity) / peakEquity) * 100 : 0;
    if (dd > maxDrawdown) maxDrawdown = dd;

    equityCurve.push({
      timestampMs: s.timestampMs,
      strategyEquity: Number(markEquity.toFixed(2)),
      buyHoldEquity: Number(buyHoldEquity.toFixed(2)),
    });
  }

  const finalStrategyEquity = equityCurve[equityCurve.length - 1]?.strategyEquity ?? initialEquity;
  const finalBuyHoldEquity = equityCurve[equityCurve.length - 1]?.buyHoldEquity ?? initialEquity;
  const backtestReturnPct = ((finalStrategyEquity - initialEquity) / initialEquity) * 100;
  const buyHoldReturnPct = ((finalBuyHoldEquity - initialEquity) / initialEquity) * 100;
  const stats = computeReturnStats(barReturns, barsPerYear);
  const totalClosed = winTrades + lossTrades;
  const winRatePct = totalClosed > 0 ? (winTrades / totalClosed) * 100 : 0;
  const profitFactor = grossLoss > 1e-8 ? grossProfit / grossLoss : grossProfit > 0 ? 9.99 : 0;

  return {
    backtestReturnPct,
    buyHoldReturnPct,
    sharpeRatio: stats.sharpe,
    sharpePerBar: stats.sharpePerBar,
    skew: stats.skew,
    kurtNonExcess: stats.kurtNonExcess,
    maxDrawdownPct: maxDrawdown,
    winRatePct,
    profitFactor,
    tradeCount: totalClosed,
    longTrades,
    shortTrades,
    equityCurve,
    barReturns,
  };
}

function fitArchitecture(
  arch: MlModelType,
  XTrain: number[][],
  yTrain: number[],
  interval: MlInterval,
  horizonBars: number,
  featureMeans: number[],
  featureStds: number[],
  seedBars: OhlcvBar[]
): { model: TrainedMlModel; featureImportances: FeatureImportance[] } {
  const d = FEATURE_META.length;
  const featureImportances: FeatureImportance[] = [];
  let model: TrainedMlModel;

  if (arch === 'logistic') {
    const { weights, bias } = trainLogisticRegression(XTrain, yTrain);
    model = {
      modelType: arch,
      interval,
      horizonBars,
      featureMeans,
      featureStds,
      weights,
      bias,
      seedBars,
    };
    const maxAbs = Math.max(1e-6, ...weights.map((w) => Math.abs(w)));
    for (let j = 0; j < d; j++) {
      featureImportances.push({
        name: FEATURE_META[j].name,
        label: FEATURE_META[j].label,
        importance: Math.abs(weights[j]) / maxAbs,
        direction: weights[j] >= 0 ? 'positive' : 'negative',
      });
    }
  } else if (arch === 'random_forest') {
    const { forest, featGain } = trainRandomForest(XTrain, yTrain, 20);
    model = {
      modelType: arch,
      interval,
      horizonBars,
      featureMeans,
      featureStds,
      forest,
      seedBars,
    };
    const maxGain = Math.max(1e-6, ...featGain);
    for (let j = 0; j < d; j++) {
      featureImportances.push({
        name: FEATURE_META[j].name,
        label: FEATURE_META[j].label,
        importance: featGain[j] / maxGain,
        direction: 'mixed',
      });
    }
  } else {
    const stumps = trainBoostedStumps(XTrain, yTrain, 24);
    model = {
      modelType: arch,
      interval,
      horizonBars,
      featureMeans,
      featureStds,
      stumps,
      seedBars,
    };
    const rawImp = new Array<number>(d).fill(0);
    const dirSum = new Array<number>(d).fill(0);
    for (const s of stumps) {
      rawImp[s.featureIndex] += s.alpha;
      dirSum[s.featureIndex] += s.alpha * s.polarity;
    }
    const maxImp = Math.max(1e-6, ...rawImp);
    for (let j = 0; j < d; j++) {
      featureImportances.push({
        name: FEATURE_META[j].name,
        label: FEATURE_META[j].label,
        importance: rawImp[j] / maxImp,
        direction: dirSum[j] > 0.05 ? 'positive' : dirSum[j] < -0.05 ? 'negative' : 'mixed',
      });
    }
  }
  featureImportances.sort((a, b) => b.importance - a.importance);
  return { model, featureImportances };
}

function getHoldoutBarCount(totalBars: number, interval: MlInterval): number {
  const nominal = interval === '4h' ? 540 : 90; // 3 months
  if (totalBars >= nominal + 240) return nominal;
  if (totalBars >= 260) return Math.min(45, Math.floor(totalBars * 0.12));
  return 0;
}

export interface TrainOptions {
  modelType: MlModelType;
  interval: MlInterval;
  horizonBars: number;
  entryThreshold: number;
  exitThreshold: number;
  feeBps: number;
  slippageBps: number;
  dataSource?: 'binance_vision';
}

export function trainAndEvaluateModel(
  bars: OhlcvBar[],
  options: TrainOptions
): MlTrainingReport {
  const { modelType, interval, horizonBars, entryThreshold, exitThreshold, feeBps, slippageBps } =
    options;

  // Frozen 3-month holdout guard: NEVER exposed to training, tuning, or calibration
  const holdoutLockedBars = getHoldoutBarCount(bars.length, interval);
  const researchBars = holdoutLockedBars > 0 ? bars.slice(0, bars.length - holdoutLockedBars) : bars;

  const samples: CausalSample[] = [];
  for (let i = FEATURE_WARMUP; i < researchBars.length - Math.max(1, horizonBars) - 1; i++) {
    const feats = computeCausalFeaturesAt(researchBars, i);
    if (!feats) continue;
    const entryOpenNext = researchBars[i + 1].open;
    const futureClose = researchBars[i + horizonBars].close;
    const currentClose = researchBars[i].close;
    // Label horizon measured strictly forward from next-bar open when h==1 or close-to-future
    const execReturn = (futureClose - entryOpenNext) / Math.max(1e-8, entryOpenNext);
    samples.push({
      barIdx: i,
      timestampMs: researchBars[i].closeTime,
      features: feats,
      label: execReturn > 0 ? 1 : 0,
      fwdReturn: execReturn,
      vol20: feats[6],
      open: researchBars[i].open,
      close: currentClose,
      nextOpen: entryOpenNext,
      fillBarIdx: i + 1,
    });
  }

  if (samples.length < 150) {
    throw new Error('Not enough valid bars to train and evaluate the ML model.');
  }

  // True Rolling Purged + Embargoed Walk-Forward Folds (F4)
  const folds = buildPurgedRollingSplits(samples.length, horizonBars, 2, 4);
  const lastFold = folds[folds.length - 1];
  const trainSamples = samples.slice(0, lastFold.trainEnd);
  const valSamples = samples.slice(lastFold.valStart, lastFold.valEnd);
  const testSamples: CausalSample[] = [];
  for (const f of folds) {
    for (let idx = f.testStart; idx < f.testEnd; idx++) testSamples.push(samples[idx]);
  }

  const d = FEATURE_META.length;
  const standardizeWith = (rows: CausalSample[]) => {
    const means = new Array<number>(d).fill(0);
    const stds = new Array<number>(d).fill(1);
    for (let j = 0; j < d; j++) {
      let sum = 0;
      for (const s of rows) sum += s.features[j];
      const mean = sum / Math.max(1, rows.length);
      let sq = 0;
      for (const s of rows) sq += (s.features[j] - mean) ** 2;
      const std = Math.sqrt(sq / Math.max(1, rows.length));
      means[j] = mean;
      stds[j] = std > 1e-8 ? std : 1;
    }
    return {
      means,
      stds,
      transform: (row: number[]) => row.map((v, j) => (v - means[j]) / stds[j]),
    };
  };

  const finalStd = standardizeWith(trainSamples);
  const XTrain = trainSamples.map((s) => finalStd.transform(s.features));
  const yTrain = trainSamples.map((s) => s.label);
  const seedBars = researchBars.slice(-80);

  // Train selected architecture + sibling family architectures across rolling purged folds
  const allArchs: MlModelType[] = ['random_forest', 'boosted_stumps', 'logistic'];
  const fittedByArch = new Map<
    MlModelType,
    { model: TrainedMlModel; featureImportances: FeatureImportance[]; testProbsCal: number[]; barReturns: number[]; nwP: number; sharpePerBar: number; valAuc: number }
  >();

  const baseCostRate = (feeBps + slippageBps) / 10000;
  const barsPerYear = interval === '4h' ? 365 * 6 : 365;
  const trialReturnsCols: number[][] = [];
  const trialSharpesPerBar: number[] = [];
  const thresholdGrid = [entryThreshold, Math.min(0.75, entryThreshold + 0.03), Math.max(0.51, entryThreshold - 0.01)];

  for (const arch of allArchs) {
    const oosProbsAllFolds: number[] = [];
    let lastValProbs: number[] = [];
    let lastValLabels: number[] = [];
    let finalModelObj: { model: TrainedMlModel; featureImportances: FeatureImportance[] } | null = null;

    for (const f of folds) {
      const foldTrain = samples.slice(f.trainStart, f.trainEnd);
      const foldVal = samples.slice(f.valStart, f.valEnd);
      const foldTest = samples.slice(f.testStart, f.testEnd);
      const foldStd = standardizeWith(foldTrain);

      const fitted = fitArchitecture(
        arch,
        foldTrain.map((s) => foldStd.transform(s.features)),
        foldTrain.map((s) => s.label),
        interval,
        horizonBars,
        foldStd.means,
        foldStd.stds,
        seedBars
      );

      const valRaw = foldVal.map((s) => predictSingleStandardized(fitted.model, foldStd.transform(s.features)));
      const valLab = foldVal.map((s) => s.label);
      const calibrator = fitIsotonicCalibration(valRaw, valLab);
      fitted.model.calibrator = calibrator;

      lastValProbs = valRaw.map((p) => (calibrator ? applyIsotonicCalibration(p, calibrator) : p));
      lastValLabels = valLab;

      for (const s of foldTest) {
        const pRaw = predictSingleStandardized(fitted.model, foldStd.transform(s.features));
        oosProbsAllFolds.push(calibrator ? applyIsotonicCalibration(pRaw, calibrator) : pRaw);
      }

      if (f.foldIndex === folds.length - 1) {
        finalModelObj = fitted;
      }
    }

    const dirSignals = testSamples.map((s, idx) => (oosProbsAllFolds[idx] - 0.5) * s.fwdReturn);
    const nwArch = neweyWestTstat(dirSignals, horizonBars);
    const btBase = runBidirectionalBacktest(
      testSamples,
      oosProbsAllFolds,
      entryThreshold,
      exitThreshold,
      baseCostRate,
      barsPerYear
    );

    fittedByArch.set(arch, {
      model: finalModelObj!.model,
      featureImportances: finalModelObj!.featureImportances,
      testProbsCal: oosProbsAllFolds,
      barReturns: btBase.barReturns,
      nwP: Number.isFinite(nwArch.p) ? nwArch.p : 1.0,
      sharpePerBar: btBase.sharpePerBar,
      valAuc: computeRocAuc(lastValProbs, lastValLabels),
    });

    for (const th of thresholdGrid) {
      const btVar =
        th === entryThreshold
          ? btBase
          : runBidirectionalBacktest(
              testSamples,
              oosProbsAllFolds,
              th,
              Math.min(exitThreshold, th - 0.03),
              baseCostRate,
              barsPerYear
            );
      trialReturnsCols.push(btVar.barReturns);
      trialSharpesPerBar.push(btVar.sharpePerBar);
    }
  }

  const chosen = fittedByArch.get(modelType)!;
  const model = chosen.model;
  const featureImportances = chosen.featureImportances;
  const valRocAuc = chosen.valAuc;

  const testProbs = chosen.testProbsCal;
  const testLabels = testSamples.map((s) => s.label);
  const testFwdRets = testSamples.map((s) => s.fwdReturn);
  const testVols = testSamples.map((s) => s.vol20);

  let tp = 0;
  let fp = 0;
  let fn = 0;
  let correct = 0;
  for (let i = 0; i < testSamples.length; i++) {
    const pred = testProbs[i] >= 0.5 ? 1 : 0;
    const actual = testLabels[i];
    if (pred === actual) correct++;
    if (pred === 1 && actual === 1) tp++;
    if (pred === 1 && actual === 0) fp++;
    if (pred === 0 && actual === 1) fn++;
  }

  const accuracy = (correct / testSamples.length) * 100;
  const precision = tp + fp > 0 ? (tp / (tp + fp)) * 100 : 0;
  const recall = tp + fn > 0 ? (tp / (tp + fn)) * 100 : 0;
  const rocAuc = computeRocAuc(testProbs, testLabels);

  const baseBt = runBidirectionalBacktest(
    testSamples,
    testProbs,
    entryThreshold,
    exitThreshold,
    baseCostRate,
    barsPerYear
  );

  // Cost sensitivity sweep: 0.5x, 1x, 2x, 3x real transaction costs
  const costMultipliers = [0.5, 1.0, 2.0, 3.0];
  const costSensitivity: CostSensitivityRow[] = costMultipliers.map((mult) => {
    const rowBt =
      mult === 1.0
        ? baseBt
        : runBidirectionalBacktest(
            testSamples,
            testProbs,
            entryThreshold,
            exitThreshold,
            baseCostRate * mult,
            barsPerYear
          );
    return {
      multiplier: mult,
      returnPct: Number(rowBt.backtestReturnPct.toFixed(2)),
      sharpe: Number(rowBt.sharpeRatio.toFixed(2)),
      nTrades: rowBt.tradeCount,
    };
  });

  // ---- QuantLab X 8-Gate Harsh Validation ----
  const trainBaseRate = yTrain.reduce((a, b) => a + b, 0) / Math.max(1, yTrain.length);
  const baseZeroProbs = testSamples.map(() => trainBaseRate);

  let runPos = yTrain.reduce((a, b) => a + b, 0);
  let runCnt = yTrain.length;
  const baseExpandingProbs = testSamples.map((s) => {
    const p = runPos / Math.max(1, runCnt);
    runPos += s.label;
    runCnt += 1;
    return Math.max(0.02, Math.min(0.98, p));
  });

  const baseMomentumProbs = testSamples.map((s) => {
    const r1 = s.features[0];
    return 1 / (1 + Math.exp(-Math.max(-10, Math.min(10, r1 * 25))));
  });

  const modelBrier = brierLosses(testProbs, testLabels);
  const dmResults = [
    { name: 'Constant Prior', res: dieboldMariano(modelBrier, brierLosses(baseZeroProbs, testLabels), horizonBars, 1) },
    { name: 'Expanding Mean', res: dieboldMariano(modelBrier, brierLosses(baseExpandingProbs, testLabels), horizonBars, 1) },
    { name: '1-Bar Momentum', res: dieboldMariano(modelBrier, brierLosses(baseMomentumProbs, testLabels), horizonBars, 1) },
  ];
  let worstBaselineName = dmResults[0].name;
  let worstBaselineDmP = Number.isFinite(dmResults[0].res.pHarvey) ? dmResults[0].res.pHarvey : 1.0;
  let beatsAllBaselines = true;
  for (const dmr of dmResults) {
    const pH = Number.isFinite(dmr.res.pHarvey) ? dmr.res.pHarvey : 1.0;
    const meanDiff = Number.isFinite(dmr.res.dmMean) ? dmr.res.dmMean : 0;
    if (pH > worstBaselineDmP) {
      worstBaselineDmP = pH;
      worstBaselineName = dmr.name;
    }
    if (!(meanDiff < 0 && pH <= 0.05)) {
      beatsAllBaselines = false;
    }
  }

  const meanIc = spearmanIc(testProbs, testFwdRets);
  const signedRetProxy = testSamples.map((s, idx) => (testProbs[idx] - 0.5) * s.fwdReturn);
  const nwSigned = neweyWestTstat(signedRetProxy, horizonBars);
  const familyPvals = allArchs.map((a) => fittedByArch.get(a)!.nwP);
  const bh = benjaminiHochberg(familyPvals, 0.05);
  const chosenIdx = allArchs.indexOf(modelType);
  const bhRejected = bh.rejected[chosenIdx] ?? false;

  const meanTrialSr =
    trialSharpesPerBar.reduce((a, b) => a + b, 0) / Math.max(1, trialSharpesPerBar.length);
  const varSrTrials =
    trialSharpesPerBar.reduce((a, s) => a + (s - meanTrialSr) ** 2, 0) /
    Math.max(1, trialSharpesPerBar.length - 1);
  const dsrProbRaw = deflatedSharpe(
    baseBt.sharpePerBar,
    baseBt.barReturns.length,
    baseBt.skew,
    baseBt.kurtNonExcess,
    Math.max(1e-8, varSrTrials),
    trialSharpesPerBar.length
  );
  const dsrProb = Number.isFinite(dsrProbRaw) ? dsrProbRaw : 0;

  // Build T x N matrix for CSCV PBO
  const T = testSamples.length;
  const N = trialReturnsCols.length;
  const retMatrix: number[][] = [];
  for (let r = 0; r < T; r++) {
    const row = new Array<number>(N);
    for (let c = 0; c < N; c++) row[c] = trialReturnsCols[c][r] ?? 0;
    retMatrix.push(row);
  }
  const pboRes = pboCscv(retMatrix, 8);
  const pboVal = Number.isFinite(pboRes.pbo) ? pboRes.pbo : 1.0;

  const eceRaw = expectedCalibrationError(testProbs, testLabels, 10);
  const ece = Number.isFinite(eceRaw) ? eceRaw : 1.0;

  const regimeRes = computeRegimeIcs(testProbs, testFwdRets, testVols);
  model.negativeRegimes = regimeRes.negativeRegimes;

  const g1Pass = testSamples.length >= 200;
  const g2Pass = Number.isFinite(meanIc) && meanIc > 0 && Number.isFinite(nwSigned.t) && nwSigned.t >= 2.0 && bhRejected;
  const g3Pass = dsrProb >= 0.95;
  const g4Pass = pboVal <= 0.30;
  const row2x = costSensitivity.find((r) => r.multiplier === 2.0);
  const g5Pass = Boolean(row2x && row2x.sharpe > 0 && row2x.returnPct > 0);
  const g6Pass = beatsAllBaselines;
  const g7Pass = ece <= 0.05;
  const worstRegimeIc = regimeRes.icByRegime[regimeRes.worstRegime as 'low_vol' | 'mid_vol' | 'high_vol'];
  const g8Pass = regimeRes.negativeRegimes.length === 0 && Number.isFinite(worstRegimeIc) && worstRegimeIc >= -0.02;

  const gates: QuantLabGateDetail[] = [
    {
      id: 'G1',
      label: 'OOS Sample Size >= 200',
      pass: g1Pass,
      summary: `${testSamples.length} purged OOS bars (${holdoutLockedBars} holdout locked)`,
    },
    {
      id: 'G2',
      label: 'IC > 0, NW t >= 2.0 & BH FDR',
      pass: g2Pass,
      summary: `IC ${Number.isFinite(meanIc) ? meanIc.toFixed(3) : 'N/A'} · t=${Number.isFinite(nwSigned.t) ? nwSigned.t.toFixed(2) : 'N/A'} · BH(m=3)=${bhRejected ? 'PASS' : 'FAIL'}`,
    },
    {
      id: 'G3',
      label: 'Deflated Sharpe >= 0.95',
      pass: g3Pass,
      summary: `DSR=${(dsrProb * 100).toFixed(1)}% across ${trialSharpesPerBar.length} trials`,
    },
    {
      id: 'G4',
      label: 'CSCV Overfit PBO <= 0.30',
      pass: g4Pass,
      summary: `PBO=${pboVal.toFixed(2)} (${pboRes.nCombos} CSCV combos)`,
    },
    {
      id: 'G5',
      label: 'Survives 2x Costs',
      pass: g5Pass,
      summary: row2x ? `2x cost: ${row2x.returnPct >= 0 ? '+' : ''}${row2x.returnPct.toFixed(1)}% (SR ${row2x.sharpe.toFixed(2)})` : 'N/A',
    },
    {
      id: 'G6',
      label: 'Beats ALL Baselines (DM)',
      pass: g6Pass,
      summary: `Worst vs ${worstBaselineName}: p=${worstBaselineDmP.toFixed(3)}`,
    },
    {
      id: 'G7',
      label: 'Calibrated Prob (ECE <= 0.05)',
      pass: g7Pass,
      summary: `Isotonic OOS ECE=${ece.toFixed(4)}`,
    },
    {
      id: 'G8',
      label: 'No Negative-IC Regime',
      pass: g8Pass,
      summary:
        regimeRes.negativeRegimes.length > 0
          ? `Negative IC in ${regimeRes.negativeRegimes.join(', ')}`
          : `All vol regimes >= 0`,
    },
  ];

  const nGatesPassed = gates.filter((g) => g.pass).length;
  const verdict: QuantLabValidationReport['verdict'] = !g1Pass
    ? 'INSUFFICIENT DATA'
    : nGatesPassed === gates.length
      ? 'PROMISING RESEARCH RESULT'
      : 'NO DEMONSTRATED EDGE';

  const bootstrapSharpeCi = movingBlockBootstrapSharpe(baseBt.barReturns, barsPerYear, 24, 300);
  const oosRetTStat =
    baseBt.sharpePerBar * Math.sqrt(Math.max(1, baseBt.barReturns.length));
  const l2Pass =
    baseBt.sharpeRatio > 0.5 && oosRetTStat > 2.0 && baseBt.tradeCount >= 30;
  const l3Pass = l2Pass && dsrProb > 0.90 && g5Pass;
  const evidenceLevel: QuantLabValidationReport['evidenceLevel'] = l3Pass
    ? 'L3'
    : l2Pass
      ? 'L2'
      : 'L1';

  const quantlab: QuantLabValidationReport = {
    verdict,
    nGatesPassed,
    nGatesTotal: gates.length,
    familySize: allArchs.length,
    trialsCounted: trialSharpesPerBar.length,
    meanIc: Number.isFinite(meanIc) ? Number(meanIc.toFixed(4)) : 0,
    nwTStat: Number.isFinite(nwSigned.t) ? Number(nwSigned.t.toFixed(2)) : 0,
    nwPValue: Number.isFinite(nwSigned.p) ? Number(nwSigned.p.toFixed(4)) : 1,
    bhRejected,
    dsrProb: Number(dsrProb.toFixed(4)),
    pbo: Number(pboVal.toFixed(3)),
    ece: Number(ece.toFixed(4)),
    worstBaselineName,
    worstBaselineDmP: Number(worstBaselineDmP.toFixed(4)),
    icByRegime: {
      low_vol: Number.isFinite(regimeRes.icByRegime.low_vol) ? Number(regimeRes.icByRegime.low_vol.toFixed(4)) : 0,
      mid_vol: Number.isFinite(regimeRes.icByRegime.mid_vol) ? Number(regimeRes.icByRegime.mid_vol.toFixed(4)) : 0,
      high_vol: Number.isFinite(regimeRes.icByRegime.high_vol) ? Number(regimeRes.icByRegime.high_vol.toFixed(4)) : 0,
    },
    negativeRegimes: regimeRes.negativeRegimes,
    gates,
    costSensitivity,
    holdoutLockedBars,
    evidenceLevel,
    bootstrapSharpeCi,
  };

  const report: MlTrainingReport = {
    id: `${modelType}-${interval}-${Date.now()}`,
    trainedAtIso: new Date().toISOString(),
    dataSource: options.dataSource ?? 'binance_vision',
    modelType,
    interval,
    horizonBars,
    totalBars: bars.length,
    trainSamples: trainSamples.length,
    valSamples: valSamples.length,
    testSamples: testSamples.length,
    trainStartIso: new Date(trainSamples[0].timestampMs).toISOString().slice(0, 10),
    testStartIso: new Date(testSamples[0].timestampMs).toISOString().slice(0, 10),
    testEndIso: new Date(testSamples[testSamples.length - 1].timestampMs).toISOString().slice(0, 10),
    accuracy: Number(accuracy.toFixed(2)),
    rocAuc: Number(rocAuc.toFixed(3)),
    valRocAuc: Number(valRocAuc.toFixed(3)),
    precision: Number(precision.toFixed(2)),
    recall: Number(recall.toFixed(2)),
    entryThreshold,
    backtestReturnPct: Number(baseBt.backtestReturnPct.toFixed(2)),
    buyHoldReturnPct: Number(baseBt.buyHoldReturnPct.toFixed(2)),
    sharpeRatio: Number(baseBt.sharpeRatio.toFixed(2)),
    maxDrawdownPct: Number(baseBt.maxDrawdownPct.toFixed(2)),
    winRatePct: Number(baseBt.winRatePct.toFixed(2)),
    profitFactor: Number(baseBt.profitFactor.toFixed(2)),
    tradeCount: baseBt.tradeCount,
    longTrades: baseBt.longTrades,
    shortTrades: baseBt.shortTrades,
    equityCurve: baseBt.equityCurve,
    featureImportances,
    quantlab,
    model,
  };
  reportBarsCache.set(report, bars);
  return report;
}

const reportBarsCache = new WeakMap<MlTrainingReport, OhlcvBar[]>();

export function getCachedBarsForReport(report: MlTrainingReport): OhlcvBar[] | null {
  return reportBarsCache.get(report) ?? null;
}

/**
 * Single-shot evaluation on the strictly locked 3-month frozen holdout tail.
 * Throws if already evaluated on this report (no repeated peeking allowed).
 */
export function evaluateFrozenHoldoutOnce(
  bars: OhlcvBar[],
  report: MlTrainingReport,
  options: { entryThreshold: number; exitThreshold: number; feeBps: number; slippageBps: number }
): HoldoutEvalResult {
  if (report.quantlab?.holdoutResult) {
    throw new Error('Frozen 3-month holdout was already evaluated once on this model report.');
  }
  const locked = report.quantlab?.holdoutLockedBars ?? getHoldoutBarCount(bars.length, report.interval);
  if (locked <= 5 || bars.length < locked + FEATURE_WARMUP + report.horizonBars) {
    throw new Error('Insufficient bars to unlock frozen 3-month holdout.');
  }

  const startBarIdx = bars.length - locked;
  const holdoutSamples: CausalSample[] = [];
  for (let i = startBarIdx; i < bars.length - Math.max(1, report.horizonBars) - 1; i++) {
    const feats = computeCausalFeaturesAt(bars, i);
    if (!feats) continue;
    const entryOpenNext = bars[i + 1].open;
    const fut = bars[i + report.horizonBars].close;
    const execRet = (fut - entryOpenNext) / Math.max(1e-8, entryOpenNext);
    holdoutSamples.push({
      barIdx: i,
      timestampMs: bars[i].closeTime,
      features: feats,
      label: execRet > 0 ? 1 : 0,
      fwdReturn: execRet,
      vol20: feats[6],
      open: bars[i].open,
      close: bars[i].close,
      nextOpen: entryOpenNext,
      fillBarIdx: i + 1,
    });
  }
  if (holdoutSamples.length < 10) {
    throw new Error('Too few holdout samples to evaluate.');
  }

  const m = report.model;
  const probs = holdoutSamples.map((s) => {
    const xStd = s.features.map((v, j) => (v - m.featureMeans[j]) / Math.max(1e-8, m.featureStds[j]));
    const pRaw = predictSingleStandardized(m, xStd);
    return m.calibrator ? applyIsotonicCalibration(pRaw, m.calibrator) : pRaw;
  });
  const labels = holdoutSamples.map((s) => s.label);
  const rocAuc = computeRocAuc(probs, labels);
  const barsPerYear = report.interval === '4h' ? 365 * 6 : 365;
  const bt = runBidirectionalBacktest(
    holdoutSamples,
    probs,
    options.entryThreshold,
    options.exitThreshold,
    (options.feeBps + options.slippageBps) / 10000,
    barsPerYear
  );

  return {
    evaluatedAtIso: new Date().toISOString(),
    holdoutBars: holdoutSamples.length,
    startIso: new Date(holdoutSamples[0].timestampMs).toISOString().slice(0, 10),
    endIso: new Date(holdoutSamples[holdoutSamples.length - 1].timestampMs).toISOString().slice(0, 10),
    rocAuc: Number(rocAuc.toFixed(3)),
    returnPct: Number(bt.backtestReturnPct.toFixed(2)),
    buyHoldPct: Number(bt.buyHoldReturnPct.toFixed(2)),
    sharpe: Number(bt.sharpeRatio.toFixed(2)),
    nTrades: bt.tradeCount,
  };
}

/**
 * Automatically fetches up to 10 years of real BTCUSDT history, trains Boosted Stumps,
 * Random Forest, and L2 Logistic Regression, and selects the top model by validation ROC AUC.
 */
export async function autoTrainBestTenYearModel(options: {
  feeBps: number;
  slippageBps: number;
  interval?: MlInterval;
  onProgress?: (pct: number, message: string) => void;
}): Promise<MlTrainingReport> {
  const interval = options.interval ?? '1d';
  options.onProgress?.(8, 'Downloading up to 10 years of real BTCUSDT history...');
  const { bars, dataSource } = await fetchTenYearKlines(interval, options.onProgress);

  const candidates: MlModelType[] = ['random_forest', 'boosted_stumps', 'logistic'];
  let bestReport: MlTrainingReport | null = null;
  let bestValScore = -1;

  for (let i = 0; i < candidates.length; i++) {
    const modelType = candidates[i];
    const pct = 75 + Math.round(((i + 1) / candidates.length) * 20);
    options.onProgress?.(pct, `Auto-training 10Y ${modelType.replace('_', ' ')}...`);
    await new Promise((r) => setTimeout(r, 10));

    const report = trainAndEvaluateModel(bars, {
      modelType,
      interval,
      horizonBars: 1,
      entryThreshold: 0.52,
      exitThreshold: 0.47,
      feeBps: options.feeBps,
      slippageBps: options.slippageBps,
      dataSource,
    });

    const valScore = report.valRocAuc ?? report.rocAuc;
    if (valScore > bestValScore) {
      bestValScore = valScore;
      bestReport = report;
    }
  }

  options.onProgress?.(100, '10-year AI model ready.');
  return bestReport!;
}

