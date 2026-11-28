import type {
  BacktestEquityPoint,
  FeatureImportance,
  MlInterval,
  MlModelType,
  MlTrainingReport,
  OhlcvBar,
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
  return predictSingleStandardized(model, xStd);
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

  const samples: {
    barIdx: number;
    timestampMs: number;
    features: number[];
    label: number;
    close: number;
  }[] = [];

  for (let i = FEATURE_WARMUP; i < bars.length - horizonBars; i++) {
    const feats = computeCausalFeaturesAt(bars, i);
    if (!feats) continue;
    const futureClose = bars[i + horizonBars].close;
    const currentClose = bars[i].close;
    samples.push({
      barIdx: i,
      timestampMs: bars[i].closeTime,
      features: feats,
      label: futureClose > currentClose ? 1 : 0,
      close: currentClose,
    });
  }

  if (samples.length < 150) {
    throw new Error('Not enough valid bars to train and evaluate the 5-year ML model.');
  }

  const trainEnd = Math.floor(samples.length * 0.7);
  const valEnd = Math.floor(samples.length * 0.85);
  const trainSamples = samples.slice(0, trainEnd);
  const valSamples = samples.slice(trainEnd, valEnd);
  const testSamples = samples.slice(valEnd);

  const d = FEATURE_META.length;
  const featureMeans = new Array<number>(d).fill(0);
  const featureStds = new Array<number>(d).fill(1);

  for (let j = 0; j < d; j++) {
    let sum = 0;
    for (const s of trainSamples) sum += s.features[j];
    const mean = sum / trainSamples.length;
    let sq = 0;
    for (const s of trainSamples) sq += (s.features[j] - mean) ** 2;
    const std = Math.sqrt(sq / trainSamples.length);
    featureMeans[j] = mean;
    featureStds[j] = std > 1e-8 ? std : 1;
  }

  const standardize = (row: number[]) =>
    row.map((v, j) => (v - featureMeans[j]) / featureStds[j]);

  const XTrain = trainSamples.map((s) => standardize(s.features));
  const yTrain = trainSamples.map((s) => s.label);

  let model: TrainedMlModel;
  const featureImportances: FeatureImportance[] = [];

  if (modelType === 'logistic') {
    const { weights, bias } = trainLogisticRegression(XTrain, yTrain);
    model = {
      modelType,
      interval,
      horizonBars,
      featureMeans,
      featureStds,
      weights,
      bias,
      seedBars: bars.slice(-80),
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
  } else if (modelType === 'random_forest') {
    const { forest, featGain } = trainRandomForest(XTrain, yTrain, 20);
    model = {
      modelType,
      interval,
      horizonBars,
      featureMeans,
      featureStds,
      forest,
      seedBars: bars.slice(-80),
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
      modelType,
      interval,
      horizonBars,
      featureMeans,
      featureStds,
      stumps,
      seedBars: bars.slice(-80),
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

  // Compute validation ROC AUC for unbiased architecture selection
  const valProbs = valSamples.map((s) =>
    predictSingleStandardized(model, standardize(s.features))
  );
  const valLabels = valSamples.map((s) => s.label);
  const valRocAuc = computeRocAuc(valProbs, valLabels);

  // Evaluate classification metrics on out-of-sample test split
  const testProbs = testSamples.map((s) =>
    predictSingleStandardized(model, standardize(s.features))
  );
  const testLabels = testSamples.map((s) => s.label);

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

  // Out-of-sample walk-forward bidirectional (Long + Short) backtest with fees & slippage
  const costRate = (feeBps + slippageBps) / 10000;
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

  const firstTestPrice = testSamples[0].close;
  const equityCurve: BacktestEquityPoint[] = [];
  const barReturns: number[] = [];
  let prevEquity = initialEquity;
  let peakEquity = initialEquity;
  let maxDrawdown = 0;

  const closeCurrent = (price: number) => {
    let closedEquity = equity;
    if (positionSide === 'long') {
      const exitFill = price * (1 - costRate);
      closedEquity = btcQty * exitFill;
      longTrades++;
    } else if (positionSide === 'short') {
      const coverFill = price * (1 + costRate);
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

  for (let i = 0; i < testSamples.length; i++) {
    const price = testSamples[i].close;
    const prob = testProbs[i];
    const isLast = i === testSamples.length - 1;

    if (positionSide === 'long') {
      if (prob <= exitThreshold || isLast) {
        closeCurrent(price);
      }
    } else if (positionSide === 'short') {
      if (prob >= shortExitThreshold || isLast) {
        closeCurrent(price);
      }
    }

    if (positionSide === 'flat' && !isLast && equity > 1) {
      if (prob >= entryThreshold) {
        entryFill = price * (1 + costRate);
        entryEquity = equity;
        btcQty = equity / entryFill;
        positionSide = 'long';
      } else if (prob <= shortEntryThreshold) {
        entryFill = price * (1 - costRate);
        entryEquity = equity;
        btcQty = equity / entryFill;
        positionSide = 'short';
      }
    }

    let markEquity = equity;
    if (positionSide === 'long') {
      markEquity = btcQty * price * (1 - costRate);
    } else if (positionSide === 'short') {
      markEquity = Math.max(0, entryEquity + btcQty * (entryFill - price * (1 + costRate)));
    }

    const buyHoldEquity = (price / firstTestPrice) * initialEquity;

    const r = prevEquity > 0 ? (markEquity - prevEquity) / prevEquity : 0;
    barReturns.push(r);
    prevEquity = markEquity;

    if (markEquity > peakEquity) peakEquity = markEquity;
    const dd = peakEquity > 0 ? ((peakEquity - markEquity) / peakEquity) * 100 : 0;
    if (dd > maxDrawdown) maxDrawdown = dd;

    equityCurve.push({
      timestampMs: testSamples[i].timestampMs,
      strategyEquity: Number(markEquity.toFixed(2)),
      buyHoldEquity: Number(buyHoldEquity.toFixed(2)),
    });
  }

  const finalStrategyEquity = equityCurve[equityCurve.length - 1]?.strategyEquity ?? initialEquity;
  const finalBuyHoldEquity = equityCurve[equityCurve.length - 1]?.buyHoldEquity ?? initialEquity;
  const backtestReturnPct = ((finalStrategyEquity - initialEquity) / initialEquity) * 100;
  const buyHoldReturnPct = ((finalBuyHoldEquity - initialEquity) / initialEquity) * 100;

  const meanBarRet = barReturns.reduce((a, b) => a + b, 0) / barReturns.length;
  const stdBarRet = Math.sqrt(
    barReturns.reduce((a, r) => a + (r - meanBarRet) ** 2, 0) / barReturns.length
  );
  const barsPerYear = interval === '4h' ? 365 * 6 : 365;
  const sharpeRatio = stdBarRet > 1e-8 ? (meanBarRet / stdBarRet) * Math.sqrt(barsPerYear) : 0;

  const totalClosed = winTrades + lossTrades;
  const winRatePct = totalClosed > 0 ? (winTrades / totalClosed) * 100 : 0;
  const profitFactor = grossLoss > 1e-8 ? grossProfit / grossLoss : grossProfit > 0 ? 9.99 : 0;

  return {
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
    backtestReturnPct: Number(backtestReturnPct.toFixed(2)),
    buyHoldReturnPct: Number(buyHoldReturnPct.toFixed(2)),
    sharpeRatio: Number(sharpeRatio.toFixed(2)),
    maxDrawdownPct: Number(maxDrawdown.toFixed(2)),
    winRatePct: Number(winRatePct.toFixed(2)),
    profitFactor: Number(profitFactor.toFixed(2)),
    tradeCount: totalClosed,
    longTrades,
    shortTrades,
    equityCurve,
    featureImportances,
    model,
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

