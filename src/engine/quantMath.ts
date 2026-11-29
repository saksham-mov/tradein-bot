import type { OhlcvBar } from './types';

// ---------------------------------------------------------------------------
// 1. Statistical Inference & Multiple-Testing Guards (QuantLab Track A8/A9)
// ---------------------------------------------------------------------------

/** Standard normal CDF via Abramowitz-Stegun rational approximation. */
export function normCdf(x: number): number {
  if (!Number.isFinite(x)) return x > 0 ? 1 : 0;
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989422804014327 * Math.exp((-x * x) / 2);
  const p =
    d *
    t *
    (0.31938153 +
      t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x >= 0 ? 1 - p : p;
}

/** Standard normal inverse CDF (Acklam rational approximation). */
export function normInv(p: number): number {
  const clamped = Math.max(1e-12, Math.min(1 - 1e-12, p));
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.38357751867269e2, -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
    -2.549732539343734, 4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416,
  ];
  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  if (clamped < pLow) {
    const q = Math.sqrt(-2 * Math.log(clamped));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
  if (clamped <= pHigh) {
    const q = clamped - 0.5;
    const r = q * q;
    return (
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - clamped));
  return -(
    (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
  );
}

/** Newey-West (1987) HAC t-stat and two-sided p-value with Bartlett kernel. */
export function neweyWestTstat(
  raw: number[],
  lagsOverride?: number
): { mean: number; t: number; p: number; n: number } {
  const x = raw.filter((v) => Number.isFinite(v));
  const T = x.length;
  if (T < 6) {
    return {
      mean: T > 0 ? x.reduce((a, b) => a + b, 0) / T : NaN,
      t: NaN,
      p: NaN,
      n: T,
    };
  }
  const lags =
    lagsOverride !== undefined
      ? lagsOverride
      : Math.floor(4 * Math.pow(T / 100, 2 / 9));
  const mean = x.reduce((a, b) => a + b, 0) / T;
  const e = x.map((v) => v - mean);
  let s = 0;
  for (let i = 0; i < T; i++) s += e[i] * e[i];
  s /= T;
  const maxL = Math.min(lags, T - 1);
  for (let l = 1; l <= maxL; l++) {
    const w = 1 - l / (lags + 1);
    let cov = 0;
    for (let i = l; i < T; i++) cov += e[i] * e[i - l];
    s += 2 * w * (cov / T);
  }
  const variance = s / T;
  if (!(variance > 0)) return { mean, t: NaN, p: NaN, n: T };
  const t = mean / Math.sqrt(variance);
  const p = 2 * (1 - normCdf(Math.abs(t)));
  return { mean, t, p, n: T };
}

/** Benjamini-Hochberg (1995) FDR multiple-testing correction across `m` configs. */
export function benjaminiHochberg(
  pvals: number[],
  q = 0.05
): { rejected: boolean[]; critThreshold: number } {
  const clean = pvals.map((v) => (Number.isFinite(v) ? v : 1.0));
  const m = clean.length;
  if (m === 0) return { rejected: [], critThreshold: 0 };
  const order = clean.map((p, idx) => ({ p, idx })).sort((a, b) => a.p - b.p);
  let k = 0;
  for (let i = 0; i < m; i++) {
    if (order[i].p <= (q * (i + 1)) / m) {
      k = i + 1;
    }
  }
  const crit = k > 0 ? (q * k) / m : 0;
  const rejected = new Array<boolean>(m).fill(false);
  if (k > 0) {
    for (let i = 0; i < k; i++) {
      rejected[order[i].idx] = true;
    }
  }
  return { rejected, critThreshold: crit };
}

/**
 * Diebold-Mariano (1995) + Harvey-Leybourne-Newhouse (1997) finite-sample test
 * on forecast loss differentials d_t = L(model)_t - L(baseline)_t.
 * Negative `dmMean` means model achieves LOWER loss than baseline.
 */
export function dieboldMariano(
  loss1: number[],
  loss2: number[],
  horizon = 1,
  power = 1
): { dmMean: number; t: number; p: number; tHarvey: number; pHarvey: number; n: number } {
  const d: number[] = [];
  const len = Math.min(loss1.length, loss2.length);
  for (let i = 0; i < len; i++) {
    const a = loss1[i];
    const b = loss2[i];
    if (Number.isFinite(a) && Number.isFinite(b)) {
      const l1 = power === 1 ? a : Math.pow(a, power);
      const l2 = power === 1 ? b : Math.pow(b, power);
      d.push(l1 - l2);
    }
  }
  const T = d.length;
  if (T < 10) {
    return { dmMean: NaN, t: NaN, p: NaN, tHarvey: NaN, pHarvey: NaN, n: T };
  }
  const nw = neweyWestTstat(d);
  const h = Math.max(1, Math.floor(horizon));
  const adj = T > h ? Math.sqrt((T + 1 - 2 * h + (h * (h - 1)) / T) / T) : 1.0;
  const tHarvey = nw.t * adj;
  const pHarvey = Number.isFinite(tHarvey) ? 2 * (1 - normCdf(Math.abs(tHarvey))) : NaN;
  return {
    dmMean: nw.mean,
    t: nw.t,
    p: nw.p,
    tHarvey,
    pHarvey,
    n: T,
  };
}

function rankArray(arr: number[]): number[] {
  const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(arr.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avg = (i + 1 + (j + 1)) / 2;
    for (let k = i; k <= j; k++) ranks[indexed[k].i] = avg;
    i = j + 1;
  }
  return ranks;
}

/** Spearman rank IC between predictions and realized outcomes. */
export function spearmanIc(pred: number[], realized: number[]): number {
  const p: number[] = [];
  const r: number[] = [];
  const len = Math.min(pred.length, realized.length);
  for (let i = 0; i < len; i++) {
    if (Number.isFinite(pred[i]) && Number.isFinite(realized[i])) {
      p.push(pred[i]);
      r.push(realized[i]);
    }
  }
  if (p.length < 10) return NaN;
  const rp = rankArray(p);
  const rr = rankArray(r);
  const n = rp.length;
  const mp = rp.reduce((a, b) => a + b, 0) / n;
  const mr = rr.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dp = 0;
  let dr = 0;
  for (let i = 0; i < n; i++) {
    const a = rp[i] - mp;
    const b = rr[i] - mr;
    num += a * b;
    dp += a * a;
    dr += b * b;
  }
  const den = Math.sqrt(dp * dr);
  return den > 1e-12 ? num / den : NaN;
}

const EULER_GAMMA = 0.5772156649015329;

/** Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012). */
export function psr(
  srHat: number,
  srBenchmark: number,
  n: number,
  skew: number,
  kurtNonExcess: number
): number {
  if (!Number.isFinite(srHat) || n < 20) return NaN;
  const denom = 1 - skew * srHat + ((kurtNonExcess - 1) / 4) * srHat * srHat;
  if (!(denom > 0)) return NaN;
  const z = ((srHat - srBenchmark) * Math.sqrt(n - 1)) / Math.sqrt(denom);
  return normCdf(z);
}

/** Expected maximum Sharpe ratio under N skill-free trials (Bailey-LdP 2014). */
export function expectedMaxSr(varSrTrials: number, nTrials: number): number {
  if (nTrials < 2 || !(varSrTrials > 0)) return 0;
  const sd = Math.sqrt(varSrTrials);
  const z1 = normInv(1 - 1 / nTrials);
  const z2 = normInv(1 - 1 / (nTrials * Math.E));
  return sd * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2);
}

/** Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014). */
export function deflatedSharpe(
  srHatPerPeriod: number,
  n: number,
  skew: number,
  kurtNonExcess: number,
  varSrTrials: number,
  nTrials: number
): number {
  const sr0 = expectedMaxSr(varSrTrials, nTrials);
  return psr(srHatPerPeriod, sr0, n, skew, kurtNonExcess);
}

/** Probability of Backtest Overfitting via CSCV (Bailey et al. 2017). */
export function pboCscv(returnsMatrix: number[][], nSub = 8): { pbo: number; nCombos: number } {
  const T = returnsMatrix.length;
  const N = returnsMatrix[0]?.length ?? 0;
  if (T < nSub * 6 || N < 2) return { pbo: NaN, nCombos: 0 };
  const useSub = nSub % 2 === 0 ? nSub : nSub - 1;
  const blockSize = Math.floor(T / useSub);
  const half = useSub / 2;

  // Generate all half-subsets of [0..useSub-1]
  const combos: number[][] = [];
  const rec = (start: number, cur: number[]) => {
    if (cur.length === half) {
      combos.push([...cur]);
      return;
    }
    for (let i = start; i < useSub; i++) {
      cur.push(i);
      rec(i + 1, cur);
      cur.pop();
    }
  };
  rec(0, []);

  const blockMeanSr = (indices: number[]): number[] => {
    const out = new Array<number>(N).fill(0);
    for (let col = 0; col < N; col++) {
      let sum = 0;
      let count = 0;
      for (const b of indices) {
        const s = b * blockSize;
        const e = s + blockSize;
        for (let r = s; r < e; r++) {
          sum += returnsMatrix[r][col];
          count++;
        }
      }
      const mean = count > 0 ? sum / count : 0;
      let sq = 0;
      for (const b of indices) {
        const s = b * blockSize;
        const e = s + blockSize;
        for (let r = s; r < e; r++) {
          const d = returnsMatrix[r][col] - mean;
          sq += d * d;
        }
      }
      const std = count > 1 ? Math.sqrt(sq / (count - 1)) : 1;
      out[col] = std > 1e-12 ? mean / std : 0;
    }
    return out;
  };

  let badCount = 0;
  for (const isBlocks of combos) {
    const isSet = new Set(isBlocks);
    const oosBlocks: number[] = [];
    for (let b = 0; b < useSub; b++) if (!isSet.has(b)) oosBlocks.push(b);
    const srIs = blockMeanSr(isBlocks);
    const srOos = blockMeanSr(oosBlocks);
    let bestCol = 0;
    for (let j = 1; j < N; j++) if (srIs[j] > srIs[bestCol]) bestCol = j;
    // Relative rank of bestCol in OOS (0 = worst, 1 = best)
    let worseCount = 0;
    for (let j = 0; j < N; j++) {
      if (j !== bestCol && srOos[j] < srOos[bestCol]) worseCount++;
    }
    const relRank = worseCount / (N - 1);
    const lambda = 1 - relRank;
    if (lambda >= 0.5) badCount++;
  }

  return { pbo: combos.length > 0 ? badCount / combos.length : NaN, nCombos: combos.length };
}

// ---------------------------------------------------------------------------
// 2. Probability Calibration (Pool Adjacent Violators Isotonic + ECE)
// ---------------------------------------------------------------------------

export interface IsotonicCalibrator {
  thresholds: number[];
  values: number[];
}

/** Pool Adjacent Violators (PAV) isotonic calibration fitted strictly on past segment. */
export function fitIsotonicCalibration(probs: number[], labels: number[]): IsotonicCalibrator | null {
  const pairs: { p: number; y: number }[] = [];
  for (let i = 0; i < Math.min(probs.length, labels.length); i++) {
    if (Number.isFinite(probs[i]) && (labels[i] === 0 || labels[i] === 1)) {
      pairs.push({ p: probs[i], y: labels[i] });
    }
  }
  if (pairs.length < 30) return null;
  pairs.sort((a, b) => a.p - b.p);

  // PAV blocks: [sumY, weight, maxP]
  const blocks: { sumY: number; weight: number; maxP: number }[] = pairs.map((pt) => ({
    sumY: pt.y,
    weight: 1,
    maxP: pt.p,
  }));

  let i = 0;
  while (i < blocks.length - 1) {
    const v1 = blocks[i].sumY / blocks[i].weight;
    const v2 = blocks[i + 1].sumY / blocks[i + 1].weight;
    if (v1 > v2) {
      blocks[i].sumY += blocks[i + 1].sumY;
      blocks[i].weight += blocks[i + 1].weight;
      blocks[i].maxP = blocks[i + 1].maxP;
      blocks.splice(i + 1, 1);
      if (i > 0) i--;
    } else {
      i++;
    }
  }

  return {
    thresholds: blocks.map((b) => b.maxP),
    values: blocks.map((b) => Math.max(0.02, Math.min(0.98, b.sumY / b.weight))),
  };
}

export function applyIsotonicCalibration(
  prob: number,
  cal: IsotonicCalibrator | null
): number {
  if (!cal || cal.thresholds.length === 0) {
    return Math.max(0.02, Math.min(0.98, prob));
  }
  for (let i = 0; i < cal.thresholds.length; i++) {
    if (prob <= cal.thresholds[i]) return cal.values[i];
  }
  return cal.values[cal.values.length - 1];
}

export function expectedCalibrationError(
  probs: number[],
  labels: number[],
  bins = 10
): number {
  const n = Math.min(probs.length, labels.length);
  if (n === 0) return NaN;
  let ece = 0;
  let validCount = 0;
  for (let b = 0; b < bins; b++) {
    const lo = b / bins;
    const hi = (b + 1) / bins;
    let cnt = 0;
    let pSum = 0;
    let ySum = 0;
    for (let i = 0; i < n; i++) {
      const p = probs[i];
      const y = labels[i];
      if (!Number.isFinite(p) || (y !== 0 && y !== 1)) continue;
      const inBin = b === 0 ? p >= lo && p <= hi : p > lo && p <= hi;
      if (inBin) {
        cnt++;
        pSum += p;
        ySum += y;
      }
    }
    if (cnt > 0) {
      validCount += cnt;
      ece += cnt * Math.abs(pSum / cnt - ySum / cnt);
    }
  }
  return validCount > 0 ? ece / validCount : NaN;
}

export function brierLosses(probs: number[], labels: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < Math.min(probs.length, labels.length); i++) {
    if (Number.isFinite(probs[i]) && (labels[i] === 0 || labels[i] === 1)) {
      const diff = probs[i] - labels[i];
      out.push(diff * diff);
    } else {
      out.push(NaN);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 3. Real-Time Microstructure Estimators & Kalman Filter
// ---------------------------------------------------------------------------

/** Causal 1D Local-Level Kalman filter (quantlab/research/evt_kalman.py). */
export class LocalLevelKalman {
  private level = 0;
  private P = 1;
  private initialized = false;
  constructor(
    private readonly sigmaW = 1e-6,
    private readonly sigmaV = 4e-6
  ) {}

  reset(): void {
    this.level = 0;
    this.P = 1;
    this.initialized = false;
  }

  /** Update with log-price y = ln(price) and return innovation z-score. */
  update(logPrice: number): { level: number; innovationZ: number } {
    if (!Number.isFinite(logPrice)) return { level: this.level, innovationZ: 0 };
    if (!this.initialized) {
      this.level = logPrice;
      this.P = this.sigmaW + this.sigmaV;
      this.initialized = true;
      return { level: logPrice, innovationZ: 0 };
    }
    const F = this.P + this.sigmaV;
    const innov = logPrice - this.level;
    const z = F > 1e-18 ? innov / Math.sqrt(F) : 0;
    const K = this.P / Math.max(1e-18, F);
    this.level = this.level + K * innov;
    this.P = (1 - K) * this.P + this.sigmaW;
    return { level: this.level, innovationZ: z };
  }
}

/** Real-time Kyle's Lambda, VPIN (P90), Cont-Kukanov-Stoikov OFI OLS, and 100ms Hawkes intensity. */
export class LiveMicrostructureTracker {
  // 1s trade buckets for Kyle's lambda: { sec, lastPx, signedVol }
  private buckets: { sec: number; lastPx: number; signedVol: number }[] = [];
  private maxBuckets = 120;

  // VPIN volume buckets + rolling history for 90th-percentile governor
  private bucketVolumeBtc: number;
  private curBuy = 0;
  private curSell = 0;
  private vpinCdfs: number[] = [];
  private vpinHistory: number[] = [];
  private maxVpinBuckets = 40;

  // Book OFI (Cont-Kukanov-Stoikov) + rolling OLS dm = lambda * e_n + eps
  private prevBid = 0;
  private prevAsk = 0;
  private prevBidQty = 0;
  private prevAskQty = 0;
  private ofiWindow: number[] = [];
  private ofiPairs: { e: number; dm: number }[] = [];

  // S8: 100ms active-bucket Hawkes state: lambda(t) = mu + alpha * A_i
  private lastBucketDeciSec = -1;
  private hawkesMu = 0.83;
  private hawkesAlpha = 0.101;
  private hawkesBeta = 0.224;
  private hawkesR = 0;
  private hawkesHistory: number[] = [];

  public kyleLambda = 0;
  public kyleTStat = 0;
  public vpin = 0;
  public vpinP90: number | null = null;
  public bookOfi = 0;
  public ofiLambda: number | null = null;
  public ofiTStat: number | null = null;
  public ofiR2: number | null = null;
  public hawkesLambda: number | null = null;
  public hawkesBranching = 0.452;
  public hawkesBurst = false;

  constructor(bucketVolumeBtc = 0.75) {
    this.bucketVolumeBtc = bucketVolumeBtc;
  }

  reset(): void {
    this.buckets = [];
    this.curBuy = 0;
    this.curSell = 0;
    this.vpinCdfs = [];
    this.vpinHistory = [];
    this.prevBid = 0;
    this.prevAsk = 0;
    this.prevBidQty = 0;
    this.prevAskQty = 0;
    this.ofiWindow = [];
    this.ofiPairs = [];
    this.lastBucketDeciSec = -1;
    this.hawkesR = 0;
    this.hawkesHistory = [];
    this.kyleLambda = 0;
    this.kyleTStat = 0;
    this.vpin = 0;
    this.vpinP90 = null;
    this.bookOfi = 0;
    this.ofiLambda = null;
    this.ofiTStat = null;
    this.ofiR2 = null;
    this.hawkesLambda = null;
    this.hawkesBurst = false;
  }

  onBookUpdate(bid: number, ask: number, bidQty: number, askQty: number): number {
    if (this.prevBid > 0 && this.prevAsk > 0) {
      const prevMid = 0.5 * (this.prevBid + this.prevAsk);
      const mid = 0.5 * (bid + ask);
      const dm = mid - prevMid;
      const eBid =
        (bid >= this.prevBid ? bidQty : 0) - (bid <= this.prevBid ? this.prevBidQty : 0);
      const eAsk =
        (ask <= this.prevAsk ? askQty : 0) - (ask >= this.prevAsk ? this.prevAskQty : 0);
      const ofi = eBid - eAsk;
      this.ofiWindow.push(ofi);
      if (this.ofiWindow.length > 30) this.ofiWindow.shift();
      const sum = this.ofiWindow.reduce((a, b) => a + b, 0);
      this.bookOfi = sum / Math.max(1e-8, this.ofiWindow.length);

      this.ofiPairs.push({ e: ofi, dm });
      if (this.ofiPairs.length > 250) this.ofiPairs.shift();
      if (this.ofiPairs.length >= 30) {
        const n = this.ofiPairs.length;
        let mE = 0;
        let mDm = 0;
        for (const p of this.ofiPairs) {
          mE += p.e;
          mDm += p.dm;
        }
        mE /= n;
        mDm /= n;
        let cov = 0;
        let varE = 0;
        let varDm = 0;
        for (const p of this.ofiPairs) {
          cov += (p.e - mE) * (p.dm - mDm);
          varE += (p.e - mE) ** 2;
          varDm += (p.dm - mDm) ** 2;
        }
        if (varE > 1e-12) {
          const lam = cov / varE;
          let rss = 0;
          for (const p of this.ofiPairs) {
            const r = p.dm - mDm - lam * (p.e - mE);
            rss += r * r;
          }
          const se = Math.sqrt(rss / Math.max(1, n - 2) / varE);
          this.ofiLambda = lam;
          this.ofiTStat = se > 1e-12 ? lam / se : 0;
          this.ofiR2 = varDm > 1e-14 ? Math.max(0, 1 - rss / varDm) : 0;
        }
      }
    }
    this.prevBid = bid;
    this.prevAsk = ask;
    this.prevBidQty = bidQty;
    this.prevAskQty = askQty;
    return this.bookOfi;
  }

  onTrade(tsMs: number, price: number, qty: number, isBuyerMaker: boolean): void {
    const isAggBuy = !isBuyerMaker;
    const signed = isAggBuy ? qty : -qty;
    const sec = Math.floor(tsMs / 1000);

    // S8: 100ms active-bucket Hawkes intensity (ignores multiple prints inside the same 100ms bin)
    const deciSec = Math.floor(tsMs / 100);
    if (deciSec > this.lastBucketDeciSec) {
      if (this.lastBucketDeciSec >= 0) {
        const dtSec = Math.min(30, (deciSec - this.lastBucketDeciSec) * 0.1);
        this.hawkesR = Math.exp(-this.hawkesBeta * dtSec) * (this.hawkesR + 1);
      }
      this.lastBucketDeciSec = deciSec;
      const lam = this.hawkesMu + this.hawkesAlpha * this.hawkesR;
      this.hawkesLambda = lam;
      this.hawkesHistory.push(lam);
      if (this.hawkesHistory.length > 200) this.hawkesHistory.shift();
      if (this.hawkesHistory.length >= 20) {
        const sortedH = [...this.hawkesHistory].sort((a, b) => a - b);
        const p75 = sortedH[Math.floor(sortedH.length * 0.75)];
        this.hawkesBurst = lam > p75 && lam > this.hawkesMu * 1.4;
      }
    }

    // 1. Update 1-second buckets for Kyle's lambda
    const last = this.buckets[this.buckets.length - 1];
    if (!last || last.sec !== sec) {
      this.buckets.push({ sec, lastPx: price, signedVol: signed });
      if (this.buckets.length > this.maxBuckets) this.buckets.shift();
    } else {
      last.lastPx = price;
      last.signedVol += signed;
    }

    if (this.buckets.length >= 20) {
      const dps: number[] = [];
      const qs: number[] = [];
      for (let i = 1; i < this.buckets.length; i++) {
        dps.push(this.buckets[i].lastPx - this.buckets[i - 1].lastPx);
        qs.push(this.buckets[i].signedVol);
      }
      const n = dps.length;
      const mDp = dps.reduce((a, b) => a + b, 0) / n;
      const mQ = qs.reduce((a, b) => a + b, 0) / n;
      let cov = 0;
      let varQ = 0;
      for (let i = 0; i < n; i++) {
        cov += (dps[i] - mDp) * (qs[i] - mQ);
        varQ += (qs[i] - mQ) ** 2;
      }
      if (varQ > 1e-12) {
        const lam = cov / varQ;
        let rss = 0;
        for (let i = 0; i < n; i++) {
          const resid = dps[i] - mDp - lam * (qs[i] - mQ);
          rss += resid * resid;
        }
        const se = Math.sqrt(rss / Math.max(1, n - 2) / varQ);
        this.kyleLambda = lam;
        this.kyleTStat = se > 1e-12 ? lam / se : 0;
      }
    }

    // 2. Update VPIN volume-synchronized buckets & rolling 90th percentile
    if (isAggBuy) this.curBuy += qty;
    else this.curSell += qty;
    const tot = this.curBuy + this.curSell;
    if (tot >= this.bucketVolumeBtc) {
      const cdf = Math.abs(this.curBuy - this.curSell) / Math.max(1e-8, tot);
      this.vpinCdfs.push(cdf);
      if (this.vpinCdfs.length > this.maxVpinBuckets) this.vpinCdfs.shift();
      this.curBuy = 0;
      this.curSell = 0;
      this.vpin =
        this.vpinCdfs.reduce((a, b) => a + b, 0) / Math.max(1, this.vpinCdfs.length);
      this.vpinHistory.push(this.vpin);
      if (this.vpinHistory.length > 120) this.vpinHistory.shift();
      if (this.vpinHistory.length >= 10) {
        const sv = [...this.vpinHistory].sort((a, b) => a - b);
        this.vpinP90 = sv[Math.floor(sv.length * 0.9)];
      }
    }
  }
}

/** Empirical Win/Loss Outcome Tracker for EV = p*W - (1-p)*L - C. */
export class OutcomeTracker {
  private longWins: number[] = [];
  private longLosses: number[] = [];
  private shortWins: number[] = [];
  private shortLosses: number[] = [];

  record(side: 'long' | 'short', netReturnFrac: number): void {
    if (!Number.isFinite(netReturnFrac)) return;
    const absR = Math.abs(netReturnFrac);
    const won = netReturnFrac > 0;
    const arr =
      side === 'long'
        ? won
          ? this.longWins
          : this.longLosses
        : won
          ? this.shortWins
          : this.shortLosses;
    arr.push(absR);
    if (arr.length > 500) arr.shift();
  }

  private static median(arr: number[], fallback: number): number {
    if (arr.length < 5) return fallback;
    const s = [...arr].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
  }

  estimateEv(
    side: 'long' | 'short',
    probWin: number,
    roundTripCostFrac: number,
    fallbackPayoffFrac: number
  ): { ev: number; w: number; l: number; hasEmpirical: boolean } {
    const wins = side === 'long' ? this.longWins : this.shortWins;
    const losses = side === 'long' ? this.longLosses : this.shortLosses;
    const hasEmpirical = wins.length >= 5 && losses.length >= 5;
    const w = OutcomeTracker.median(wins, fallbackPayoffFrac);
    const l = OutcomeTracker.median(losses, fallbackPayoffFrac);
    const p = Math.max(0.02, Math.min(0.98, probWin));
    const ev = p * w - (1 - p) * l - roundTripCostFrac;
    return { ev, w, l, hasEmpirical };
  }
}

/** Helper to compute higher moments & annualized Sharpe for DSR / 8-gate evaluation. */
export function computeReturnStats(
  returns: number[],
  barsPerYear: number
): { sharpe: number; sharpePerBar: number; skew: number; kurtNonExcess: number; totalReturnPct: number } {
  const r = returns.filter((v) => Number.isFinite(v));
  const n = r.length;
  if (n < 5) {
    return { sharpe: 0, sharpePerBar: 0, skew: 0, kurtNonExcess: 3, totalReturnPct: 0 };
  }
  const mean = r.reduce((a, b) => a + b, 0) / n;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  let eq = 1;
  for (const x of r) {
    eq *= 1 + x;
    const d = x - mean;
    m2 += d * d;
    m3 += d * d * d;
    m4 += d * d * d * d;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;
  const stdSample = Math.sqrt((m2 * n) / Math.max(1, n - 1));
  const sharpePerBar = stdSample > 1e-12 ? mean / stdSample : 0;
  const sharpe = sharpePerBar * Math.sqrt(barsPerYear);
  const skew = m2 > 1e-16 ? m3 / Math.pow(m2, 1.5) : 0;
  const kurtNonExcess = m2 > 1e-16 ? m4 / (m2 * m2) : 3;
  return {
    sharpe,
    sharpePerBar,
    skew,
    kurtNonExcess,
    totalReturnPct: (eq - 1) * 100,
  };
}

/** Group realized volatility into low/mid/high terciles and compute per-regime Spearman IC. */
export function computeRegimeIcs(
  probs: number[],
  fwdReturns: number[],
  vols: number[]
): {
  icByRegime: Record<'low_vol' | 'mid_vol' | 'high_vol', number>;
  negativeRegimes: string[];
  worstRegime: string;
} {
  const validVols = vols.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (validVols.length < 30) {
    return {
      icByRegime: { low_vol: NaN, mid_vol: NaN, high_vol: NaN },
      negativeRegimes: [],
      worstRegime: 'low_vol',
    };
  }
  const q1 = validVols[Math.floor(validVols.length / 3)];
  const q2 = validVols[Math.floor((2 * validVols.length) / 3)];
  const groups: Record<'low_vol' | 'mid_vol' | 'high_vol', { p: number[]; r: number[] }> = {
    low_vol: { p: [], r: [] },
    mid_vol: { p: [], r: [] },
    high_vol: { p: [], r: [] },
  };
  for (let i = 0; i < probs.length; i++) {
    const v = vols[i];
    if (!Number.isFinite(v)) continue;
    const key = v <= q1 ? 'low_vol' : v <= q2 ? 'mid_vol' : 'high_vol';
    groups[key].p.push(probs[i]);
    groups[key].r.push(fwdReturns[i]);
  }
  const icByRegime = {
    low_vol: spearmanIc(groups.low_vol.p, groups.low_vol.r),
    mid_vol: spearmanIc(groups.mid_vol.p, groups.mid_vol.r),
    high_vol: spearmanIc(groups.high_vol.p, groups.high_vol.r),
  };
  const negativeRegimes = (Object.entries(icByRegime) as ['low_vol' | 'mid_vol' | 'high_vol', number][])
    .filter(([, ic]) => Number.isFinite(ic) && ic < 0)
    .map(([k]) => k);
  let worstRegime = 'low_vol';
  let worstIc = Infinity;
  for (const [k, ic] of Object.entries(icByRegime)) {
    if (Number.isFinite(ic) && ic < worstIc) {
      worstIc = ic;
      worstRegime = k;
    }
  }
  return { icByRegime, negativeRegimes, worstRegime };
}

/** Yang-Zhang volatility estimator on OHLC bars (quantlab/research/volatility.py). */
export function yangZhangVol(bars: OhlcvBar[], window = 24): number {
  if (bars.length < window + 1) return 0;
  const start = bars.length - window;
  const k = 0.34 / (1.34 + (window + 1) / (window - 1));
  const overnight: number[] = [];
  const openToClose: number[] = [];
  let rsSum = 0;
  for (let i = start; i < bars.length; i++) {
    const b = bars[i];
    const prevC = bars[i - 1].close;
    if (!(b.open > 0 && b.high > 0 && b.low > 0 && b.close > 0 && prevC > 0)) continue;
    overnight.push(Math.log(b.open / prevC));
    openToClose.push(Math.log(b.close / b.open));
    rsSum +=
      Math.log(b.high / b.close) * Math.log(b.high / b.open) +
      Math.log(b.low / b.close) * Math.log(b.low / b.open);
  }
  const n = overnight.length;
  if (n < 3) return 0;
  const meanO = overnight.reduce((a, b) => a + b, 0) / n;
  const meanC = openToClose.reduce((a, b) => a + b, 0) / n;
  const varO = overnight.reduce((a, v) => a + (v - meanO) ** 2, 0) / (n - 1);
  const varC = openToClose.reduce((a, v) => a + (v - meanC) ** 2, 0) / (n - 1);
  const varRs = rsSum / n;
  return Math.sqrt(Math.max(0, varO + k * varC + (1 - k) * varRs));
}

// ---------------------------------------------------------------------------
// 4. QuantX Playbook Strategies & Guardrails (S1, S2, S3, S4, Block Bootstrap, Kelly)
// ---------------------------------------------------------------------------

/** Strategy S1: Vol-targeted EWMA momentum z-score with 2% vol floor and [-1, 1] cap. */
export function volTargetedMomentumWeight(
  logReturns: number[],
  volTarget = 0.10,
  momSpan = 24,
  zEntry = 1.0,
  barsPerYear = 8760,
  volFloor = 0.02
): { weight: number; z: number; annVol: number } {
  if (logReturns.length < 12) return { weight: 0, z: 0, annVol: volFloor };
  const alphaMom = 2 / (momSpan + 1);
  const alphaAbs = 2 / (Math.max(momSpan * 3, 72) + 1);
  let ewmaR = logReturns[0];
  let ewmaAbs = Math.max(1e-6, Math.abs(logReturns[0]));
  for (let i = 1; i < logReturns.length; i++) {
    const r = logReturns[i];
    ewmaR = alphaMom * r + (1 - alphaMom) * ewmaR;
    ewmaAbs = alphaAbs * Math.abs(r) + (1 - alphaAbs) * ewmaAbs;
  }
  const z = ewmaR / Math.max(1e-8, ewmaAbs);
  const tail = logReturns.slice(-Math.min(logReturns.length, 168));
  const m = tail.reduce((a, b) => a + b, 0) / tail.length;
  const v = tail.reduce((a, r) => a + (r - m) ** 2, 0) / Math.max(1, tail.length - 1);
  const annVol = Math.max(volFloor, Math.sqrt(v) * Math.sqrt(barsPerYear));
  const scaled = Math.max(-1, Math.min(1, z / Math.max(1e-6, zEntry))) * (volTarget / annVol);
  return {
    weight: Math.max(-1, Math.min(1, scaled)),
    z,
    annVol,
  };
}

/** Strategy S2: Ornstein-Uhlenbeck dX = kappa*(theta - X)dt + sigma dW + ADF unit-root test. */
export function fitOrnsteinUhlenbeck(
  series: number[],
  dt = 1
): { kappa: number; theta: number; halfLife: number; adfT: number; rejectUnitRoot: boolean } {
  const n = series.length;
  if (n < 25) {
    return { kappa: 0, theta: series[n - 1] ?? 0, halfLife: Infinity, adfT: 0, rejectUnitRoot: false };
  }
  const m = n - 1;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < m; i++) {
    mx += series[i];
    my += series[i + 1] - series[i];
  }
  mx /= m;
  my /= m;
  let cov = 0;
  let varx = 0;
  for (let i = 0; i < m; i++) {
    const dx = series[i] - mx;
    const dy = series[i + 1] - series[i] - my;
    cov += dx * dy;
    varx += dx * dx;
  }
  if (varx <= 1e-16) {
    return { kappa: 0, theta: mx, halfLife: Infinity, adfT: 0, rejectUnitRoot: false };
  }
  const b = cov / varx;
  const a = my - b * mx;
  let rss = 0;
  for (let i = 0; i < m; i++) {
    const e = series[i + 1] - series[i] - (a + b * series[i]);
    rss += e * e;
  }
  const seB = Math.sqrt(rss / Math.max(1, m - 2) / varx);
  const adfT = seB > 1e-12 ? b / seB : 0;
  if (b >= 0 || 1 + b <= 0) {
    return { kappa: 0, theta: mx, halfLife: Infinity, adfT, rejectUnitRoot: false };
  }
  const kappa = -Math.log(1 + b) / Math.max(1e-9, dt);
  const theta = -a / b;
  const halfLife = Math.log(2) / Math.max(1e-12, kappa);
  return {
    kappa,
    theta,
    halfLife,
    adfT,
    rejectUnitRoot: adfT <= -2.57 && kappa > 0,
  };
}

/** Strategy S3: 2-state Gaussian HMM (scaled forward-backward EM) + degenerate-fit fallback. */
export class GaussianHmm2 {
  private pi = [0.6, 0.4];
  private A = [
    [0.95, 0.05],
    [0.05, 0.95],
  ];
  private mu = [0, 0];
  private variance = [1e-6, 4e-6];
  private quietState = 0;
  public degenerateFallback = false;
  public lastQuietProb = 0.5;

  fit(returns: number[], maxIter = 40): void {
    const x = returns.filter((r) => Number.isFinite(r));
    const T = x.length;
    if (T < 30) return;

    const meanAll = x.reduce((a, b) => a + b, 0) / T;
    const varAll = Math.max(1e-12, x.reduce((a, r) => a + (r - meanAll) ** 2, 0) / T);
    const absSorted = [...x].map((r) => Math.abs(r)).sort((a, b) => a - b);
    const medAbs = absSorted[Math.floor(T / 2)];
    let qVar = 0;
    let qCnt = 0;
    let sVar = 0;
    let sCnt = 0;
    for (const r of x) {
      if (Math.abs(r) <= medAbs) {
        qVar += (r - meanAll) ** 2;
        qCnt++;
      } else {
        sVar += (r - meanAll) ** 2;
        sCnt++;
      }
    }
    this.mu = [meanAll, meanAll * 0.5];
    this.variance = [
      Math.max(1e-10, qCnt > 2 ? qVar / qCnt : varAll * 0.4),
      Math.max(1e-10, sCnt > 2 ? sVar / sCnt : varAll * 1.8),
    ];

    const alpha: number[][] = Array.from({ length: T }, () => [0, 0]);
    const beta: number[][] = Array.from({ length: T }, () => [1, 1]);
    const c = new Array<number>(T).fill(1);

    const logNorm = (v: number, s: number) => {
      const vr = Math.max(1e-10, this.variance[s]);
      return -0.5 * (((v - this.mu[s]) ** 2) / vr + Math.log(2 * Math.PI * vr));
    };

    for (let iter = 0; iter < maxIter; iter++) {
      // E-step forward
      const b00 = Math.exp(Math.max(-40, logNorm(x[0], 0)));
      const b01 = Math.exp(Math.max(-40, logNorm(x[0], 1)));
      alpha[0][0] = this.pi[0] * b00;
      alpha[0][1] = this.pi[1] * b01;
      c[0] = Math.max(1e-30, alpha[0][0] + alpha[0][1]);
      alpha[0][0] /= c[0];
      alpha[0][1] /= c[0];
      for (let t = 1; t < T; t++) {
        const b0 = Math.exp(Math.max(-40, logNorm(x[t], 0)));
        const b1 = Math.exp(Math.max(-40, logNorm(x[t], 1)));
        alpha[t][0] = (alpha[t - 1][0] * this.A[0][0] + alpha[t - 1][1] * this.A[1][0]) * b0;
        alpha[t][1] = (alpha[t - 1][0] * this.A[0][1] + alpha[t - 1][1] * this.A[1][1]) * b1;
        c[t] = Math.max(1e-30, alpha[t][0] + alpha[t][1]);
        alpha[t][0] /= c[t];
        alpha[t][1] /= c[t];
      }
      // E-step backward
      beta[T - 1] = [1, 1];
      for (let t = T - 2; t >= 0; t--) {
        const b0 = Math.exp(Math.max(-40, logNorm(x[t + 1], 0))) * beta[t + 1][0];
        const b1 = Math.exp(Math.max(-40, logNorm(x[t + 1], 1))) * beta[t + 1][1];
        const invC = 1 / Math.max(1e-30, c[t + 1]);
        beta[t][0] = (this.A[0][0] * b0 + this.A[0][1] * b1) * invC;
        beta[t][1] = (this.A[1][0] * b0 + this.A[1][1] * b1) * invC;
      }
      // M-step
      let sumG0 = 0;
      let sumG1 = 0;
      let muNum0 = 0;
      let muNum1 = 0;
      for (let t = 0; t < T; t++) {
        const g0 = alpha[t][0] * beta[t][0];
        const g1 = alpha[t][1] * beta[t][1];
        const gs = Math.max(1e-30, g0 + g1);
        const p0 = g0 / gs;
        const p1 = g1 / gs;
        if (t === 0) {
          this.pi = [Math.max(1e-4, p0), Math.max(1e-4, p1)];
        }
        sumG0 += p0;
        sumG1 += p1;
        muNum0 += p0 * x[t];
        muNum1 += p1 * x[t];
      }
      this.mu[0] = muNum0 / Math.max(1e-6, sumG0);
      this.mu[1] = muNum1 / Math.max(1e-6, sumG1);
      let vNum0 = 0;
      let vNum1 = 0;
      for (let t = 0; t < T; t++) {
        const g0 = alpha[t][0] * beta[t][0];
        const g1 = alpha[t][1] * beta[t][1];
        const gs = Math.max(1e-30, g0 + g1);
        vNum0 += (g0 / gs) * (x[t] - this.mu[0]) ** 2;
        vNum1 += (g1 / gs) * (x[t] - this.mu[1]) ** 2;
      }
      this.variance[0] = Math.max(1e-10, vNum0 / Math.max(1e-6, sumG0));
      this.variance[1] = Math.max(1e-10, vNum1 / Math.max(1e-6, sumG1));
    }

    const occ0 = alpha.reduce((a, r) => a + r[0], 0) / T;
    const pooledSd = Math.sqrt(varAll);
    const vr = Math.max(this.variance[0], this.variance[1]) / Math.max(1e-12, Math.min(this.variance[0], this.variance[1]));
    this.degenerateFallback =
      Math.min(occ0, 1 - occ0) < 0.03 ||
      (Math.abs(this.mu[0] - this.mu[1]) < 0.05 * pooledSd && vr < 1.25);

    this.quietState = this.variance[0] <= this.variance[1] ? 0 : 1;
    this.lastQuietProb = alpha[T - 1][this.quietState];
  }

  /** Returns filtered P(quiet | r_{1:t}). */
  filterQuietProb(returns: number[]): number {
    if (returns.length < 30) return 0.5;
    if (this.degenerateFallback) {
      const tail = returns.slice(-24);
      const allVars = returns.slice(-168).map((r) => Math.abs(r)).sort((a, b) => a - b);
      const med = allVars[Math.floor(allVars.length / 2)] || 1e-6;
      const cur = Math.sqrt(tail.reduce((a, r) => a + r * r, 0) / tail.length);
      this.lastQuietProb = cur <= med * 1.4 ? 0.85 : 0.25;
      return this.lastQuietProb;
    }
    const T = returns.length;
    let a0 = this.pi[0];
    let a1 = this.pi[1];
    const logNorm = (v: number, s: number) => {
      const vr = Math.max(1e-10, this.variance[s]);
      return -0.5 * (((v - this.mu[s]) ** 2) / vr + Math.log(2 * Math.PI * vr));
    };
    const start = Math.max(0, T - 60);
    for (let t = start; t < T; t++) {
      const b0 = Math.exp(Math.max(-40, logNorm(returns[t], 0)));
      const b1 = Math.exp(Math.max(-40, logNorm(returns[t], 1)));
      const n0 = (a0 * this.A[0][0] + a1 * this.A[1][0]) * b0;
      const n1 = (a0 * this.A[0][1] + a1 * this.A[1][1]) * b1;
      const s = Math.max(1e-30, n0 + n1);
      a0 = n0 / s;
      a1 = n1 / s;
    }
    this.lastQuietProb = this.quietState === 0 ? a0 : a1;
    return this.lastQuietProb;
  }
}

/** Strategy S4: Avellaneda-Stoikov (2008) reservation price & optimal half-spread in $/sec. */
export function computeAvellanedaStoikov(params: {
  mid: number;
  inventoryQty: number;
  gamma?: number;
  sigmaPerSqrtSec: number;
  horizonSec?: number;
  kappa?: number;
  vpin?: number;
  vpinP90?: number | null;
}): { reservationPrice: number; optimalHalfSpread: number; vpinWidened: boolean } {
  const gamma = params.gamma ?? 0.1;
  const tau = params.horizonSec ?? 1.0;
  const sigma2 = params.sigmaPerSqrtSec * params.sigmaPerSqrtSec;
  const kappa = Math.max(0.05, params.kappa ?? 0.83);
  const reservationPrice = params.mid - params.inventoryQty * gamma * sigma2 * tau;
  let delta = gamma * sigma2 * tau + (1 / gamma) * Math.log(1 + gamma / kappa);
  const vpinWidened = Boolean(
    params.vpin !== undefined && params.vpinP90 !== undefined && params.vpinP90 !== null && params.vpin > params.vpinP90
  );
  if (vpinWidened) {
    delta *= 1.5; // S7 VPIN 90th-percentile toxicity widening
  }
  return { reservationPrice, optimalHalfSpread: delta, vpinWidened };
}

/** Part V Guardrail: Quarter-Kelly position scaling fraction in [0.15, 1.0]. */
export function fractionalKellyScale(
  pWin: number,
  winPayoff: number,
  lossPayoff: number
): { rawKelly: number; quarterKellyCap: number } {
  const p = Math.max(0.02, Math.min(0.98, pWin));
  const q = 1 - p;
  const b = Math.max(0.05, winPayoff / Math.max(1e-8, lossPayoff));
  const fullKelly = (b * p - q) / b;
  const quarterKellyCap = Math.max(0, Math.min(0.25, fullKelly * 0.25));
  return { rawKelly: fullKelly, quarterKellyCap };
}

/** Part IV Honesty Apparatus: Moving-Block Bootstrap 95% CI on Sharpe (preserves autocorrelation). */
export function movingBlockBootstrapSharpe(
  returns: number[],
  barsPerYear: number,
  blockSize = 24,
  nIter = 300
): [number, number] {
  const r = returns.filter((v) => Number.isFinite(v));
  const T = r.length;
  if (T < blockSize + 10) return [0, 0];
  let seed = 1337;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const nBlocks = Math.ceil(T / blockSize);
  const maxStart = T - blockSize;
  const srs: number[] = [];
  for (let it = 0; it < nIter; it++) {
    const sample: number[] = [];
    for (let b = 0; b < nBlocks && sample.length < T; b++) {
      const st = Math.floor(nextRand() * (maxStart + 1));
      for (let k = 0; k < blockSize && sample.length < T; k++) {
        sample.push(r[st + k]);
      }
    }
    const stats = computeReturnStats(sample, barsPerYear);
    srs.push(stats.sharpe);
  }
  srs.sort((a, b) => a - b);
  return [
    Number(srs[Math.floor(nIter * 0.025)].toFixed(2)),
    Number(srs[Math.floor(nIter * 0.975)].toFixed(2)),
  ];
}
