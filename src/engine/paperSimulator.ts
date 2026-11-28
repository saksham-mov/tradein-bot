import { predictFromTrainedModel } from './mlPipeline';
import type {
  ChartPoint,
  HftMetrics,
  OhlcvBar,
  Position,
  QueueAndOmsStats,
  RestingMakerOrder,
  SimulatorConfig,
  TradeExecution,
  TrainedMlModel,
} from './types';

export const DEFAULT_CONFIG: SimulatorConfig = {
  strategyMode: 'hybrid',
  directionMode: 'both',
  paperBudget: 100.0,
  tradeSize: 100.0,
  durationMinutes: 10,
  entryZ: 1.8,
  exitZ: 0.1,
  hftEntryAlpha: 0.25,
  hftExitAlpha: -0.15,
  hftCooldownMs: 400,
  mlEntryProb: 0.35,
  mlExitProb: 0.30,
  feedLatencyMs: 45,
  orderLatencyMs: 65,
  makerFeeBps: 1.0,
  mmHalfSpreadBps: 1.5,
  perTradeTakeProfit: 5.0,
  perTradeStopLoss: 5.0,
  targetProfit: 5.0,
  stopLoss: -5.0,
  maxSpreadBps: 20.0,
  feeBps: 10.0,
  slippageBps: 2.0,
};

export const WARMUP_TRADES_REQUIRED = 30;
export const ROLLING_WINDOW_SIZE = 120;
export const MAX_CHART_POINTS = 240;

export function formatUtcTime(timestampMs: number): string {
  const d = new Date(timestampMs);
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const mm = String(d.getUTCMinutes()).padStart(2, '0');
  const ss = String(d.getUTCSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

export function percentile(values: number[], p: number): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.round((sorted.length - 1) * p);
  return sorted[Math.max(0, Math.min(sorted.length - 1, idx))];
}

export function meanOf(values: number[]): number | null {
  if (values.length === 0) return null;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
  }
  return sum / values.length;
}

export function validateConfig(config: SimulatorConfig): string | null {
  if (!Number.isFinite(config.paperBudget) || config.paperBudget < 5 || config.paperBudget > 10000) {
    return 'Paper budget must be between 5 and 10,000 USDT.';
  }
  if (!Number.isFinite(config.tradeSize) || config.tradeSize < 1 || config.tradeSize > 10000) {
    return 'Trade size must be between 1 and 10,000 USDT.';
  }
  if (!Number.isFinite(config.durationMinutes) || config.durationMinutes < 1 || config.durationMinutes > 60) {
    return 'Session duration must be between 1 and 60 minutes.';
  }
  if (!Number.isFinite(config.entryZ) || config.entryZ < 0.5 || config.entryZ > 5) {
    return 'Entry |Z| must be between 0.5 and 5.0.';
  }
  if (!Number.isFinite(config.exitZ) || config.exitZ < -1 || config.exitZ > 2) {
    return 'Exit Z must be between -1.0 and 2.0.';
  }
  if (!Number.isFinite(config.hftEntryAlpha) || config.hftEntryAlpha < 0.05 || config.hftEntryAlpha > 1) {
    return 'HFT alpha entry must be between 0.05 and 1.00.';
  }
  if (!Number.isFinite(config.hftExitAlpha) || config.hftExitAlpha < -1 || config.hftExitAlpha > 0.5) {
    return 'HFT alpha exit must be between -1.00 and 0.50.';
  }
  if (!Number.isFinite(config.hftCooldownMs) || config.hftCooldownMs < 0 || config.hftCooldownMs > 10000) {
    return 'HFT cooldown must be between 0 and 10,000 ms.';
  }
  if (!Number.isFinite(config.mlEntryProb) || config.mlEntryProb < 0.2 || config.mlEntryProb > 0.9) {
    return 'ML entry threshold must be between 0.20 and 0.90.';
  }
  if (!Number.isFinite(config.feedLatencyMs) || config.feedLatencyMs < 0 || config.feedLatencyMs > 2000) {
    return 'Feed latency must be between 0 and 2,000 ms.';
  }
  if (!Number.isFinite(config.orderLatencyMs) || config.orderLatencyMs < 0 || config.orderLatencyMs > 2000) {
    return 'Order latency must be between 0 and 2,000 ms.';
  }
  if (!Number.isFinite(config.perTradeTakeProfit) || config.perTradeTakeProfit < 0.05) {
    return 'Trade target must be at least 0.05 USDT.';
  }
  if (!Number.isFinite(config.perTradeStopLoss) || config.perTradeStopLoss < 0.05) {
    return 'Trade stop must be at least 0.05 USDT.';
  }
  if (!Number.isFinite(config.targetProfit) || config.targetProfit <= 0) {
    return 'Session target must be greater than 0 USDT.';
  }
  if (!Number.isFinite(config.stopLoss) || config.stopLoss === 0) {
    return 'Session loss limit must be non-zero.';
  }
  if (!Number.isFinite(config.maxSpreadBps) || config.maxSpreadBps < 1 || config.maxSpreadBps > 100) {
    return 'Max spread must be between 1 and 100 bps.';
  }
  if (!Number.isFinite(config.feeBps) || config.feeBps < 0 || config.feeBps > 100) {
    return 'Assumed fee must be between 0 and 100 bps.';
  }
  if (!Number.isFinite(config.slippageBps) || config.slippageBps < 0 || config.slippageBps > 100) {
    return 'Assumed slippage must be between 0 and 100 bps.';
  }
  return null;
}

/**
 * Bidirectional (Long + Short) paper-trading, HFT microstructure, and
 * HftBacktest/NautilusTrader-inspired queue & latency execution simulator.
 */
export class PaperSimulator {
  readonly strategyMode: SimulatorConfig['strategyMode'];
  readonly directionMode: SimulatorConfig['directionMode'];
  readonly initialCapital: number;
  cash: number;
  readonly tradeNotional: number;
  readonly entryZ: number;
  readonly exitZ: number;
  readonly hftEntryAlpha: number;
  readonly hftExitAlpha: number;
  readonly hftCooldownMs: number;
  readonly mlEntryProb: number;
  readonly mlExitProb: number;
  readonly feedLatencyMs: number;
  readonly orderLatencyMs: number;
  readonly makerFeeRate: number;
  readonly mmHalfSpreadBps: number;
  readonly perTradeTakeProfit: number;
  readonly perTradeStopLoss: number;
  readonly feeRate: number;
  readonly slippageRate: number;
  readonly maxSpreadBps: number;

  prices: number[] = [];
  position: Position | null = null;
  lastPrice: number | null = null;
  bid: number | null = null;
  ask: number | null = null;
  bidQty: number | null = null;
  askQty: number | null = null;
  zscore: number | null = null;
  rollingMean: number | null = null;
  realizedPnl = 0;
  trades: TradeExecution[] = [];
  chartPoints: ChartPoint[] = [];
  lastSignal = 'Warming up: waiting for enough real trades';

  // HFT Microstructure & ML-HFT Level-2 LOB state
  private tradeFlowWindow: { signedQty: number; absQty: number }[] = [];
  private midChangesWindow: number[] = [];
  private prevBookBid: number | null = null;
  private prevBookAsk: number | null = null;
  private prevBookBidQty: number | null = null;
  private prevBookAskQty: number | null = null;
  private prevMidForRise: number | null = null;
  private ewmaVar = 0;
  private lastTradeForVol: number | null = null;
  private lastExecutionMs = 0;
  private trainedModel: TrainedMlModel | null = null;
  private liveBars: OhlcvBar[] = [];
  private currentLiveBar: OhlcvBar | null = null;
  private mlProb: number | null = null;

  // Online rolling-window ML-HFT logistic classifier on 6 live LOB/flow factors
  private onlineWeights: number[] = [0.6, 0.4, 0.35, 0.35, 0.25, 0.45];
  private onlineBias = 0;
  private pendingOnlineSamples: { features: number[]; midAtSample: number; tickIdx: number }[] = [];
  private liveTickCounter = 0;

  // HftBacktest-style FIFO Queue Position + Nautilus-style OMS / Pre-trade Risk Engine
  private nextOrderId = 1;
  activeBidOrder: RestingMakerOrder | null = null;
  activeAskOrder: RestingMakerOrder | null = null;
  ordersSubmitted = 0;
  makerFills = 0;
  takerFills = 0;
  latencyMisses = 0;
  riskBlocks = 0;
  lastRiskCheck = 'Ready · Pre-trade risk checks active';

  obi: number | null = null;
  obiL5: number | null = null;
  depthRatio: number | null = null;
  voi: number | null = null;
  riseRatio: number | null = null;
  microPrice: number | null = null;
  microSkewBps: number | null = null;
  tfi: number | null = null;
  ewmaVolBps: number | null = null;
  compositeAlpha: number | null = null;
  onlineMlProb: number | null = null;
  onlineSamples = 0;
  decisionLatencyUs: number | null = null;
  signalsEvaluated = 0;
  cooldownSkips = 0;

  private nextTradeId = 1;

  constructor(config: SimulatorConfig, trainedModel: TrainedMlModel | null = null) {
    this.strategyMode = config.strategyMode ?? 'hybrid';
    this.directionMode = config.directionMode ?? 'both';
    this.initialCapital = Number(config.paperBudget);
    this.cash = Number(config.paperBudget);
    this.tradeNotional = Number(config.tradeSize);
    this.entryZ = Number(config.entryZ);
    this.exitZ = Number(config.exitZ);
    this.hftEntryAlpha = Number(config.hftEntryAlpha ?? 0.25);
    this.hftExitAlpha = Number(config.hftExitAlpha ?? -0.15);
    this.hftCooldownMs = Number(config.hftCooldownMs ?? 400);
    this.mlEntryProb = Number(config.mlEntryProb ?? 0.35);
    this.mlExitProb = Number(config.mlExitProb ?? 0.3);
    this.feedLatencyMs = Number(config.feedLatencyMs ?? 45);
    this.orderLatencyMs = Number(config.orderLatencyMs ?? 65);
    this.makerFeeRate = Number(config.makerFeeBps ?? 1.0) / 10000.0;
    this.mmHalfSpreadBps = Number(config.mmHalfSpreadBps ?? 1.5);
    this.perTradeTakeProfit = Number(config.perTradeTakeProfit);
    this.perTradeStopLoss = Number(config.perTradeStopLoss);
    this.feeRate = Number(config.feeBps) / 10000.0;
    this.slippageRate = Number(config.slippageBps) / 10000.0;
    this.maxSpreadBps = Number(config.maxSpreadBps);

    this.trainedModel = trainedModel;
    if (trainedModel?.seedBars?.length) {
      this.liveBars = trainedModel.seedBars.slice(-70).map((b) => ({ ...b }));
      this.mlProb = predictFromTrainedModel(trainedModel, this.liveBars);
    }
  }

  setTrainedModel(model: TrainedMlModel | null): void {
    this.trainedModel = model;
    if (model?.seedBars?.length) {
      this.liveBars = model.seedBars.slice(-70).map((b) => ({ ...b }));
      this.mlProb = predictFromTrainedModel(model, this.liveBars);
    } else {
      this.mlProb = null;
    }
  }

  getQueueAndOmsStats(): QueueAndOmsStats {
    return {
      feedLatencyMs: this.feedLatencyMs,
      orderLatencyMs: this.orderLatencyMs,
      activeBidOrder: this.activeBidOrder ? { ...this.activeBidOrder } : null,
      activeAskOrder: this.activeAskOrder ? { ...this.activeAskOrder } : null,
      ordersSubmitted: this.ordersSubmitted,
      makerFills: this.makerFills,
      takerFills: this.takerFills,
      latencyMisses: this.latencyMisses,
      riskBlocks: this.riskBlocks,
      lastRiskCheck: this.lastRiskCheck,
    };
  }

  getHftMetrics(): HftMetrics {
    return {
      obi: this.obi,
      obiL5: this.obiL5,
      depthRatio: this.depthRatio,
      voi: this.voi,
      riseRatio: this.riseRatio,
      microPrice: this.microPrice,
      microSkewBps: this.microSkewBps,
      tfi: this.tfi,
      ewmaVolBps: this.ewmaVolBps,
      compositeAlpha: this.compositeAlpha,
      onlineMlProb: this.onlineMlProb,
      onlineSamples: this.onlineSamples,
      mlProbability: this.mlProb,
      decisionLatencyUs: this.decisionLatencyUs,
      signalsEvaluated: this.signalsEvaluated,
      cooldownSkips: this.cooldownSkips,
      queueAndOms: this.getQueueAndOmsStats(),
    };
  }

  private canOpenLong(): boolean {
    return this.directionMode === 'both' || this.directionMode === 'long';
  }

  private canOpenShort(): boolean {
    return this.directionMode === 'both' || this.directionMode === 'short';
  }

  updateDepth(
    bidsRaw: [number | string, number | string][],
    asksRaw: [number | string, number | string][]
  ): void {
    if (!Array.isArray(bidsRaw) || !Array.isArray(asksRaw) || bidsRaw.length === 0 || asksRaw.length === 0) {
      return;
    }
    const levelWeights = [0.4, 0.25, 0.15, 0.12, 0.08];
    const levels = Math.min(5, bidsRaw.length, asksRaw.length);

    let weightedBid = 0;
    let weightedAsk = 0;
    let weightedObi = 0;
    let weightSum = 0;

    for (let i = 0; i < levels; i++) {
      const bq = Number(bidsRaw[i][1]);
      const aq = Number(asksRaw[i][1]);
      if (!Number.isFinite(bq) || !Number.isFinite(aq) || bq < 0 || aq < 0) continue;
      const w = levelWeights[i] ?? 0.05;
      weightedBid += w * bq;
      weightedAsk += w * aq;
      const denom = bq + aq;
      if (denom > 0) {
        weightedObi += w * ((bq - aq) / denom);
        weightSum += w;
      }
    }

    if (weightSum > 0) {
      this.obiL5 = weightedObi / weightSum;
    }
    const depthTotal = weightedBid + weightedAsk;
    if (depthTotal > 0) {
      this.depthRatio = (weightedBid - weightedAsk) / depthTotal;
    }

    const topBid = Number(bidsRaw[0][0]);
    const topBidQty = Number(bidsRaw[0][1]);
    const topAsk = Number(asksRaw[0][0]);
    const topAskQty = Number(asksRaw[0][1]);
    if (this.bid === null && Number.isFinite(topBid) && Number.isFinite(topAsk) && topAsk >= topBid) {
      this.updateBook(topBid, topAsk, topBidQty, topAskQty);
    } else {
      this.recomputeCompositeAlpha();
    }
  }

  updateBook(
    bidRaw: number | string,
    askRaw: number | string,
    bidQtyRaw?: number | string,
    askQtyRaw?: number | string,
    timestampMs = Date.now()
  ): void {
    const bid = Number(bidRaw);
    const ask = Number(askRaw);
    if (Number.isFinite(bid) && Number.isFinite(ask) && bid > 0 && ask > 0 && ask >= bid) {
      const mid = (bid + ask) / 2.0;
      if (this.prevMidForRise !== null && mid !== this.prevMidForRise) {
        this.midChangesWindow.push(mid > this.prevMidForRise ? 1 : -1);
        if (this.midChangesWindow.length > 20) {
          this.midChangesWindow.shift();
        }
        let netDir = 0;
        for (let i = 0; i < this.midChangesWindow.length; i++) {
          netDir += this.midChangesWindow[i];
        }
        this.riseRatio = netDir / this.midChangesWindow.length;
      }
      this.prevMidForRise = mid;

      this.bid = bid;
      this.ask = ask;

      const bq = bidQtyRaw !== undefined ? Number(bidQtyRaw) : NaN;
      const aq = askQtyRaw !== undefined ? Number(askQtyRaw) : NaN;
      if (Number.isFinite(bq) && Number.isFinite(aq) && bq > 0 && aq > 0) {
        // Cont-Kukanov-Stoikov Volume Order Imbalance (VOI)
        if (
          this.prevBookBid !== null &&
          this.prevBookAsk !== null &&
          this.prevBookBidQty !== null &&
          this.prevBookAskQty !== null
        ) {
          const dBid =
            bid > this.prevBookBid
              ? bq
              : bid === this.prevBookBid
                ? bq - this.prevBookBidQty
                : 0;
          const dAsk =
            ask < this.prevBookAsk
              ? aq
              : ask === this.prevBookAsk
                ? aq - this.prevBookAskQty
                : 0;
          const rawVoi = Math.max(-1, Math.min(1, (dBid - dAsk) / (bq + aq)));
          this.voi = this.voi === null ? rawVoi : 0.65 * this.voi + 0.35 * rawVoi;
        }
        this.prevBookBid = bid;
        this.prevBookAsk = ask;
        this.prevBookBidQty = bq;
        this.prevBookAskQty = aq;

        this.bidQty = bq;
        this.askQty = aq;
        const totalQty = bq + aq;
        this.obi = (bq - aq) / totalQty;
        this.microPrice = (bid * aq + ask * bq) / totalQty;
        this.microSkewBps = mid > 0 ? ((this.microPrice - mid) / mid) * 10000.0 : 0;
        this.updateOnlineHftModel(mid);
        this.recomputeCompositeAlpha();
      }

      // Advance in-flight OMS maker orders if present
      this.advancePendingMakerOrders(timestampMs);
    }
  }

  private getCurrentFactorVector(): number[] {
    const obiPrimary = this.obiL5 ?? this.obi ?? 0;
    const depthR = this.depthRatio ?? this.obi ?? 0;
    const voiVal = this.voi ?? 0;
    const riseVal = this.riseRatio ?? 0;
    const skewNorm =
      this.microSkewBps !== null ? Math.max(-1, Math.min(1, this.microSkewBps / 1.5)) : 0;
    const tfiVal = this.tfi ?? 0;
    return [obiPrimary, depthR, voiVal, riseVal, skewNorm, tfiVal];
  }

  private updateOnlineHftModel(mid: number): void {
    this.liveTickCounter += 1;
    const x = this.getCurrentFactorVector();

    while (
      this.pendingOnlineSamples.length > 0 &&
      this.liveTickCounter - this.pendingOnlineSamples[0].tickIdx >= 5
    ) {
      const sample = this.pendingOnlineSamples.shift()!;
      if (mid !== sample.midAtSample) {
        const y = mid > sample.midAtSample ? 1 : 0;
        let z = this.onlineBias;
        for (let j = 0; j < 6; j++) z += this.onlineWeights[j] * sample.features[j];
        const pred = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
        const err = pred - y;
        const lr = 0.08;
        const l2 = 0.01;
        this.onlineBias -= lr * err;
        for (let j = 0; j < 6; j++) {
          this.onlineWeights[j] -= lr * (err * sample.features[j] + l2 * this.onlineWeights[j]);
        }
        this.onlineSamples += 1;
      }
    }

    this.pendingOnlineSamples.push({
      features: x,
      midAtSample: mid,
      tickIdx: this.liveTickCounter,
    });
    if (this.pendingOnlineSamples.length > 60) {
      this.pendingOnlineSamples.shift();
    }

    let zNow = this.onlineBias;
    for (let j = 0; j < 6; j++) zNow += this.onlineWeights[j] * x[j];
    this.onlineMlProb = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, zNow))));
  }

  private recomputeCompositeAlpha(): void {
    const obiPrimary = this.obiL5 ?? this.obi ?? 0;
    const depthR = this.depthRatio ?? obiPrimary;
    const voiVal = this.voi ?? 0;
    const riseVal = this.riseRatio ?? 0;
    const tfi = this.tfi ?? 0;
    const skewNorm =
      this.microSkewBps !== null ? Math.max(-1, Math.min(1, this.microSkewBps / 1.5)) : 0;

    const factorAlpha =
      0.28 * obiPrimary +
      0.17 * depthR +
      0.15 * voiVal +
      0.10 * riseVal +
      0.18 * tfi +
      0.12 * skewNorm;

    const blended =
      this.onlineSamples >= 25 && this.onlineMlProb !== null
        ? 0.72 * factorAlpha + 0.28 * ((this.onlineMlProb - 0.5) * 2.0)
        : factorAlpha;

    this.compositeAlpha = Math.max(-1, Math.min(1, blended));
  }

  private updateLiveBarForMl(price: number, qty: number, timestampMs: number): void {
    if (!this.trainedModel) return;
    const barWindowMs = 15000;
    if (!this.currentLiveBar) {
      this.currentLiveBar = {
        openTime: timestampMs,
        open: price,
        high: price,
        low: price,
        close: price,
        volume: qty,
        closeTime: timestampMs + barWindowMs,
      };
      this.liveBars.push(this.currentLiveBar);
      if (this.liveBars.length > 85) this.liveBars.shift();
    } else if (timestampMs < this.currentLiveBar.closeTime) {
      this.currentLiveBar.high = Math.max(this.currentLiveBar.high, price);
      this.currentLiveBar.low = Math.min(this.currentLiveBar.low, price);
      this.currentLiveBar.close = price;
      this.currentLiveBar.volume += qty;
    } else {
      this.currentLiveBar = {
        openTime: timestampMs,
        open: price,
        high: price,
        low: price,
        close: price,
        volume: qty,
        closeTime: timestampMs + barWindowMs,
      };
      this.liveBars.push(this.currentLiveBar);
      if (this.liveBars.length > 85) this.liveBars.shift();
    }

    this.mlProb = predictFromTrainedModel(this.trainedModel, this.liveBars);
  }

  spreadBps(): number | null {
    if (!this.bid || !this.ask) return null;
    const mid = (this.bid + this.ask) / 2.0;
    return mid > 0 ? ((this.ask - this.bid) / mid) * 10000.0 : null;
  }

  midPrice(): number | null {
    if (!this.bid || !this.ask) return null;
    return (this.bid + this.ask) / 2.0;
  }

  unrealizedPnl(): number {
    if (!this.position) return 0.0;
    const pos = this.position;
    if (pos.side === 'long') {
      if (!this.bid) return 0.0;
      const exitFill = this.bid * (1.0 - this.slippageRate);
      const proceeds = pos.qty * exitFill;
      const exitFee = proceeds * this.feeRate;
      const entryTotal = pos.entryValue + pos.entryFee;
      return proceeds - exitFee - entryTotal;
    }
    // Short position marked against ask cover fill
    if (!this.ask) return 0.0;
    const coverFill = this.ask * (1.0 + this.slippageRate);
    const coverCost = pos.qty * coverFill;
    const exitFee = coverCost * this.feeRate;
    return pos.entryValue - coverCost - pos.entryFee - exitFee;
  }

  equity(): number {
    if (!this.position) return this.cash;
    return Math.max(
      0,
      this.cash + this.position.entryValue + this.position.entryFee + this.unrealizedPnl()
    );
  }

  totalPnl(): number {
    return this.realizedPnl + this.unrealizedPnl();
  }

  closePosition(
    reason: string,
    timestampMs = Date.now(),
    makerLimitPrice?: number
  ): TradeExecution | null {
    if (!this.position) return null;
    const pos = this.position;
    const isMaker = makerLimitPrice !== undefined && Number.isFinite(makerLimitPrice);

    if (pos.side === 'long') {
      if (!isMaker && !this.bid) {
        this.lastSignal = 'Long open: waiting for valid bid to paper-exit';
        return null;
      }
      const exitFill = isMaker ? makerLimitPrice! : this.bid! * (1.0 - this.slippageRate);
      const feeRateUsed = isMaker ? this.makerFeeRate : this.feeRate;
      const grossProceeds = pos.qty * exitFill;
      const exitFee = grossProceeds * feeRateUsed;
      const netProceeds = grossProceeds - exitFee;
      const entryTotal = pos.entryValue + pos.entryFee;
      const pnl = netProceeds - entryTotal;

      this.cash = Math.max(0, this.cash + netProceeds);
      this.realizedPnl += pnl;
      if (isMaker) this.makerFills += 1;
      else this.takerFills += 1;
      this.ordersSubmitted += isMaker ? 0 : 1;

      const execution: TradeExecution = {
        id: this.nextTradeId++,
        timeUtc: formatUtcTime(timestampMs),
        timestampMs,
        side: 'SELL (paper)',
        positionAction: 'CLOSE_LONG',
        liquidity: isMaker ? 'MAKER' : 'TAKER',
        latencyMs: this.feedLatencyMs + this.orderLatencyMs,
        price: Number(exitFill.toFixed(2)),
        quantityBtc: Number(pos.qty.toFixed(8)),
        notionalUsdt: Number(netProceeds.toFixed(2)),
        netPnlUsdt: Number(pnl.toFixed(4)),
        reason,
      };

      this.trades.push(execution);
      this.position = null;
      this.lastExecutionMs = timestampMs;
      this.lastSignal = `Closed Long: ${reason}`;
      return execution;
    }

    // Close Short position by buying back (covering)
    if (!isMaker && !this.ask) {
      this.lastSignal = 'Short open: waiting for valid ask to paper-cover';
      return null;
    }
    const coverFill = isMaker ? makerLimitPrice! : this.ask! * (1.0 + this.slippageRate);
    const feeRateUsed = isMaker ? this.makerFeeRate : this.feeRate;
    const coverCost = pos.qty * coverFill;
    const exitFee = coverCost * feeRateUsed;
    const pnl = pos.entryValue - coverCost - pos.entryFee - exitFee;
    const returnedCollateral = Math.max(0, pos.entryValue + pos.entryFee + pnl);

    this.cash = Math.max(0, this.cash + returnedCollateral);
    this.realizedPnl += pnl;
    if (isMaker) this.makerFills += 1;
    else this.takerFills += 1;
    this.ordersSubmitted += isMaker ? 0 : 1;

    const execution: TradeExecution = {
      id: this.nextTradeId++,
      timeUtc: formatUtcTime(timestampMs),
      timestampMs,
      side: 'BUY (paper)',
      positionAction: 'CLOSE_SHORT',
      liquidity: isMaker ? 'MAKER' : 'TAKER',
      latencyMs: this.feedLatencyMs + this.orderLatencyMs,
      price: Number(coverFill.toFixed(2)),
      quantityBtc: Number(pos.qty.toFixed(8)),
      notionalUsdt: Number(coverCost.toFixed(2)),
      netPnlUsdt: Number(pnl.toFixed(4)),
      reason,
    };

    this.trades.push(execution);
    this.position = null;
    this.lastExecutionMs = timestampMs;
    this.lastSignal = `Closed Short: ${reason}`;
    return execution;
  }

  private runPreTradeRiskCheck(side: 'long' | 'short'): { ok: boolean; reason?: string } {
    if (side === 'long' && !this.canOpenLong()) {
      this.riskBlocks += 1;
      this.lastRiskCheck = 'Blocked: Long side disabled by direction filter';
      return { ok: false, reason: this.lastRiskCheck };
    }
    if (side === 'short' && !this.canOpenShort()) {
      this.riskBlocks += 1;
      this.lastRiskCheck = 'Blocked: Short side disabled by direction filter';
      return { ok: false, reason: this.lastRiskCheck };
    }
    const spread = this.spreadBps();
    if (!this.bid || !this.ask || spread === null) {
      return { ok: false, reason: 'Entry signal observed; waiting for bid/ask' };
    }
    if (spread > this.maxSpreadBps) {
      this.riskBlocks += 1;
      this.lastRiskCheck = `Blocked: Spread ${spread.toFixed(2)} bps > ${this.maxSpreadBps} bps cap`;
      return { ok: false, reason: `Entry skipped: spread ${spread.toFixed(2)} bps exceeds limit` };
    }
    const maxNotional = Math.min(this.tradeNotional, this.cash / (1.0 + this.feeRate));
    if (maxNotional < 1.0) {
      this.riskBlocks += 1;
      this.lastRiskCheck = 'Blocked: Insufficient collateral for order notional';
      return { ok: false, reason: 'Entry skipped: insufficient simulated cash' };
    }
    this.lastRiskCheck = `OK · Spread ${spread.toFixed(2)} bps · Size $${maxNotional.toFixed(0)}`;
    return { ok: true };
  }

  private tryOpenLong(
    reason: string,
    timestampMs: number,
    makerLimitPrice?: number
  ): TradeExecution | null {
    const risk = this.runPreTradeRiskCheck('long');
    if (!risk.ok) {
      this.lastSignal = risk.reason!;
      return null;
    }

    const isMaker = makerLimitPrice !== undefined && Number.isFinite(makerLimitPrice);
    const buyFill = isMaker ? makerLimitPrice! : this.ask! * (1.0 + this.slippageRate);
    const feeRateUsed = isMaker ? this.makerFeeRate : this.feeRate;
    const notional = Math.min(this.tradeNotional, this.cash / (1.0 + feeRateUsed));
    const qty = notional / buyFill;
    const entryValue = qty * buyFill;
    const entryFee = entryValue * feeRateUsed;
    const totalCost = entryValue + entryFee;
    if (totalCost > this.cash + 1e-9) {
      this.lastSignal = 'Entry skipped: insufficient simulated cash';
      return null;
    }

    this.cash = Math.max(0, this.cash - totalCost);
    this.position = {
      side: 'long',
      qty,
      entryPrice: buyFill,
      entryValue,
      entryFee,
      openedAtMs: timestampMs,
    };
    if (isMaker) this.makerFills += 1;
    else this.takerFills += 1;
    this.ordersSubmitted += isMaker ? 0 : 1;

    const execution: TradeExecution = {
      id: this.nextTradeId++,
      timeUtc: formatUtcTime(timestampMs),
      timestampMs,
      side: 'BUY (paper)',
      positionAction: 'OPEN_LONG',
      liquidity: isMaker ? 'MAKER' : 'TAKER',
      latencyMs: this.feedLatencyMs + this.orderLatencyMs,
      price: Number(buyFill.toFixed(2)),
      quantityBtc: Number(qty.toFixed(8)),
      notionalUsdt: Number(entryValue.toFixed(2)),
      netPnlUsdt: null,
      reason,
    };
    this.trades.push(execution);
    this.lastExecutionMs = timestampMs;
    this.lastSignal = isMaker ? 'Maker Long fill on Bid queue' : 'Simulated long entry opened';
    return execution;
  }

  private tryOpenShort(
    reason: string,
    timestampMs: number,
    makerLimitPrice?: number
  ): TradeExecution | null {
    const risk = this.runPreTradeRiskCheck('short');
    if (!risk.ok) {
      this.lastSignal = risk.reason!;
      return null;
    }

    const isMaker = makerLimitPrice !== undefined && Number.isFinite(makerLimitPrice);
    const sellFill = isMaker ? makerLimitPrice! : this.bid! * (1.0 - this.slippageRate);
    const feeRateUsed = isMaker ? this.makerFeeRate : this.feeRate;
    const notional = Math.min(this.tradeNotional, this.cash / (1.0 + feeRateUsed));
    const qty = notional / sellFill;
    const entryValue = qty * sellFill;
    const entryFee = entryValue * feeRateUsed;
    const totalCollateral = entryValue + entryFee;
    if (totalCollateral > this.cash + 1e-9) {
      this.lastSignal = 'Entry skipped: insufficient simulated cash';
      return null;
    }

    this.cash = Math.max(0, this.cash - totalCollateral);
    this.position = {
      side: 'short',
      qty,
      entryPrice: sellFill,
      entryValue,
      entryFee,
      openedAtMs: timestampMs,
    };
    if (isMaker) this.makerFills += 1;
    else this.takerFills += 1;
    this.ordersSubmitted += isMaker ? 0 : 1;

    const execution: TradeExecution = {
      id: this.nextTradeId++,
      timeUtc: formatUtcTime(timestampMs),
      timestampMs,
      side: 'SELL (paper)',
      positionAction: 'OPEN_SHORT',
      liquidity: isMaker ? 'MAKER' : 'TAKER',
      latencyMs: this.feedLatencyMs + this.orderLatencyMs,
      price: Number(sellFill.toFixed(2)),
      quantityBtc: Number(qty.toFixed(8)),
      notionalUsdt: Number(entryValue.toFixed(2)),
      netPnlUsdt: null,
      reason,
    };
    this.trades.push(execution);
    this.lastExecutionMs = timestampMs;
    this.lastSignal = isMaker ? 'Maker Short fill on Ask queue' : 'Simulated short entry opened';
    return execution;
  }

  private advancePendingMakerOrders(timestampMs: number): void {
    const advanceOrder = (order: RestingMakerOrder | null): RestingMakerOrder | null => {
      if (!order || order.status !== 'PENDING_SUBMIT') return order;
      if (timestampMs < order.activeAtMs) return order;

      // Post-only / latency race check: did price cross adversely while order was in-flight?
      if (order.side === 'BUY' && this.ask !== null && order.price >= this.ask) {
        this.latencyMisses += 1;
        return null;
      }
      if (order.side === 'SELL' && this.bid !== null && order.price <= this.bid) {
        this.latencyMisses += 1;
        return null;
      }

      const bookQueue =
        order.side === 'BUY' ? Math.max(0.01, this.bidQty ?? 0.4) : Math.max(0.01, this.askQty ?? 0.4);
      order.status = 'IN_BOOK';
      order.initialQueueAhead = bookQueue;
      order.queueAheadQty = bookQueue;
      order.fillProbabilityPct = 10;
      return order;
    };

    this.activeBidOrder = advanceOrder(this.activeBidOrder);
    this.activeAskOrder = advanceOrder(this.activeAskOrder);
  }

  private submitMakerQuote(
    side: 'BUY' | 'SELL',
    price: number,
    qty: number,
    timestampMs: number
  ): void {
    const totalLatency = this.feedLatencyMs + this.orderLatencyMs;
    const queueAhead =
      side === 'BUY' ? Math.max(0.01, this.bidQty ?? 0.4) : Math.max(0.01, this.askQty ?? 0.4);
    const immediateAck = totalLatency === 0;
    const order: RestingMakerOrder = {
      id: this.nextOrderId++,
      side,
      price: Number(price.toFixed(2)),
      qty,
      status: immediateAck ? 'IN_BOOK' : 'PENDING_SUBMIT',
      createdAtMs: timestampMs,
      activeAtMs: timestampMs + totalLatency,
      initialQueueAhead: queueAhead,
      queueAheadQty: queueAhead,
      fillProbabilityPct: immediateAck ? 12 : 0,
    };
    this.ordersSubmitted += 1;
    if (side === 'BUY') this.activeBidOrder = order;
    else this.activeAskOrder = order;
  }

  private processMakerFillsAndQuotes(
    tradePrice: number,
    tradeQty: number,
    isBuyerMaker: boolean,
    timestampMs: number
  ): { markerSide?: ChartPoint['markerSide']; markerPrice?: number } {
    this.advancePendingMakerOrders(timestampMs);

    let markerSide: ChartPoint['markerSide'];
    let markerPrice: number | undefined;

    // 1. Check Bid Maker Queue Fill
    if (this.activeBidOrder && this.activeBidOrder.status === 'IN_BOOK') {
      const ord = this.activeBidOrder;
      const crossedThrough = tradePrice < ord.price - 0.01;
      const touchedPassiveBid = tradePrice <= ord.price + 0.01 && isBuyerMaker;

      if (crossedThrough) {
        ord.queueAheadQty = 0;
      } else if (touchedPassiveBid) {
        ord.queueAheadQty = Math.max(0, ord.queueAheadQty * 0.92 - tradeQty);
      }

      ord.fillProbabilityPct = Math.round(
        Math.max(5, Math.min(99, (1 - ord.queueAheadQty / Math.max(0.01, ord.initialQueueAhead)) * 100))
      );

      if (ord.queueAheadQty <= 0.0001) {
        const fillPrice = ord.price;
        this.activeBidOrder = null;
        if (this.position?.side === 'short') {
          const closed = this.closePosition(
            `MM Bid Maker cover (${this.feedLatencyMs + this.orderLatencyMs}ms sim)`,
            timestampMs,
            fillPrice
          );
          if (closed) {
            markerSide = 'COVER';
            markerPrice = closed.price;
          }
        } else if (!this.position && this.canOpenLong()) {
          const opened = this.tryOpenLong(
            `MM Bid Maker queue fill (${this.feedLatencyMs + this.orderLatencyMs}ms sim)`,
            timestampMs,
            fillPrice
          );
          if (opened) {
            markerSide = 'BUY';
            markerPrice = opened.price;
          }
        }
      }
    }

    // 2. Check Ask Maker Queue Fill (only if bid didn't already mutate same tick into conflict)
    if (this.activeAskOrder && this.activeAskOrder.status === 'IN_BOOK' && !markerSide) {
      const ord = this.activeAskOrder;
      const crossedThrough = tradePrice > ord.price + 0.01;
      const touchedPassiveAsk = tradePrice >= ord.price - 0.01 && !isBuyerMaker;

      if (crossedThrough) {
        ord.queueAheadQty = 0;
      } else if (touchedPassiveAsk) {
        ord.queueAheadQty = Math.max(0, ord.queueAheadQty * 0.92 - tradeQty);
      }

      ord.fillProbabilityPct = Math.round(
        Math.max(5, Math.min(99, (1 - ord.queueAheadQty / Math.max(0.01, ord.initialQueueAhead)) * 100))
      );

      if (ord.queueAheadQty <= 0.0001) {
        const fillPrice = ord.price;
        this.activeAskOrder = null;
        if (this.position?.side === 'long') {
          const closed = this.closePosition(
            `MM Ask Maker exit (${this.feedLatencyMs + this.orderLatencyMs}ms sim)`,
            timestampMs,
            fillPrice
          );
          if (closed) {
            markerSide = 'SELL';
            markerPrice = closed.price;
          }
        } else if (!this.position && this.canOpenShort()) {
          const opened = this.tryOpenShort(
            `MM Ask Maker queue fill (${this.feedLatencyMs + this.orderLatencyMs}ms sim)`,
            timestampMs,
            fillPrice
          );
          if (opened) {
            markerSide = 'SHORT';
            markerPrice = opened.price;
          }
        }
      }
    }

    // 3. Reconcile / Refresh Two-Sided Quotes around Reservation Price (Avellaneda-Stoikov + ML-HFT skew)
    if (this.bid && this.ask) {
      const spread = this.spreadBps();
      if (spread !== null && spread > this.maxSpreadBps) {
        this.activeBidOrder = null;
        this.activeAskOrder = null;
        this.riskBlocks += 1;
        this.lastRiskCheck = `MM Quotes pulled: spread ${spread.toFixed(2)} bps > cap`;
        this.lastSignal = this.lastRiskCheck;
        return { markerSide, markerPrice };
      }

      const mid = (this.bid + this.ask) / 2.0;
      const halfSpread = this.mmHalfSpreadBps / 10000.0;
      const alphaSkewBps = (this.compositeAlpha ?? 0) * 1.2;
      const invSkewBps =
        this.position?.side === 'long' ? -1.8 : this.position?.side === 'short' ? 1.8 : 0;
      const reservationPrice = mid * (1 + (alphaSkewBps + invSkewBps) / 10000.0);

      const targetBid = Math.min(this.bid, reservationPrice * (1 - halfSpread));
      const targetAsk = Math.max(this.ask, reservationPrice * (1 + halfSpread));
      const quoteQty = Math.min(this.tradeNotional, this.cash) / Math.max(1, mid);

      const wantBid =
        (this.position === null && this.canOpenLong() && quoteQty * mid >= 1.0) ||
        this.position?.side === 'short';
      const wantAsk =
        (this.position === null && this.canOpenShort() && quoteQty * mid >= 1.0) ||
        this.position?.side === 'long';

      if (!wantBid) {
        this.activeBidOrder = null;
      } else {
        const cur = this.activeBidOrder;
        const driftBps = cur ? (Math.abs(cur.price - targetBid) / mid) * 10000 : Infinity;
        const canRequote = !cur || (driftBps > Math.max(2.5, this.mmHalfSpreadBps * 2) && timestampMs - cur.createdAtMs >= Math.max(350, this.hftCooldownMs));
        if (canRequote) {
          this.submitMakerQuote('BUY', targetBid, this.position?.side === 'short' ? this.position.qty : quoteQty, timestampMs);
        }
      }

      if (!wantAsk) {
        this.activeAskOrder = null;
      } else {
        const cur = this.activeAskOrder;
        const driftBps = cur ? (Math.abs(cur.price - targetAsk) / mid) * 10000 : Infinity;
        const canRequote = !cur || (driftBps > Math.max(2.5, this.mmHalfSpreadBps * 2) && timestampMs - cur.createdAtMs >= Math.max(350, this.hftCooldownMs));
        if (canRequote) {
          this.submitMakerQuote('SELL', targetAsk, this.position?.side === 'long' ? this.position.qty : quoteQty, timestampMs);
        }
      }

      if (!markerSide) {
        const bidTxt = this.activeBidOrder
          ? `Bid $${this.activeBidOrder.price.toFixed(1)} (Q ${this.activeBidOrder.queueAheadQty.toFixed(2)})`
          : 'Bid off';
        const askTxt = this.activeAskOrder
          ? `Ask $${this.activeAskOrder.price.toFixed(1)} (Q ${this.activeAskOrder.queueAheadQty.toFixed(2)})`
          : 'Ask off';
        this.lastSignal = `MM Quoting: ${bidTxt} · ${askTxt}`;
      }
    }

    return { markerSide, markerPrice };
  }

  onTrade(
    priceRaw: number | string,
    timestampMs = Date.now(),
    qtyRaw: number | string = 0.1,
    isBuyerMaker = false
  ): void {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const price = Number(priceRaw);
    if (!Number.isFinite(price) || price <= 0) {
      return;
    }
    const qty = Number(qtyRaw);
    const safeQty = Number.isFinite(qty) && qty > 0 ? qty : 0.1;

    // Update TFI (isBuyerMaker === false -> aggressive buy +qty; true -> aggressive sell -qty)
    const signedQty = isBuyerMaker ? -safeQty : safeQty;
    this.tradeFlowWindow.push({ signedQty, absQty: safeQty });
    if (this.tradeFlowWindow.length > 40) {
      this.tradeFlowWindow.shift();
    }
    let signedSum = 0;
    let absSum = 0;
    for (let i = 0; i < this.tradeFlowWindow.length; i++) {
      signedSum += this.tradeFlowWindow[i].signedQty;
      absSum += this.tradeFlowWindow[i].absQty;
    }
    this.tfi = absSum > 0 ? signedSum / absSum : 0;

    // EWMA short-horizon volatility (bps)
    if (this.lastTradeForVol !== null && this.lastTradeForVol > 0) {
      const retBps = ((price - this.lastTradeForVol) / this.lastTradeForVol) * 10000.0;
      this.ewmaVar = 0.92 * this.ewmaVar + 0.08 * retBps * retBps;
      this.ewmaVolBps = Math.sqrt(this.ewmaVar);
    }
    this.lastTradeForVol = price;
    this.recomputeCompositeAlpha();
    this.updateLiveBarForMl(price, safeQty, timestampMs);

    this.lastPrice = price;
    this.prices.push(price);
    if (this.prices.length > ROLLING_WINDOW_SIZE) {
      this.prices.shift();
    }

    let markerSide: ChartPoint['markerSide'];
    let markerPrice: number | undefined;

    if (this.prices.length < WARMUP_TRADES_REQUIRED && this.strategyMode === 'zscore') {
      this.rollingMean = meanOf(this.prices);
      this.zscore = null;
      this.lastSignal = `Warming up: ${this.prices.length} / ${WARMUP_TRADES_REQUIRED} real trades collected`;
      this.pushChartPoint({
        timestampMs,
        price,
        mean: this.rollingMean,
        zscore: null,
        alpha: this.compositeAlpha,
      });
      this.recordLatency(t0);
      return;
    }

    if (this.prices.length >= WARMUP_TRADES_REQUIRED) {
      const mean = meanOf(this.prices)!;
      let sqSum = 0;
      for (let i = 0; i < this.prices.length; i++) {
        const diff = this.prices[i] - mean;
        sqSum += diff * diff;
      }
      const std = Math.sqrt(sqSum / this.prices.length);
      this.rollingMean = mean;
      this.zscore = std > 0 ? (price - mean) / std : 0.0;
    } else {
      this.rollingMean = meanOf(this.prices);
      this.zscore = null;
    }

    this.signalsEvaluated += 1;

    // 1. Emergency per-trade TP / SL risk check across ALL modes (both Long & Short)
    if (this.position) {
      const netUnrealized = this.unrealizedPnl();
      let closed: TradeExecution | null = null;
      if (netUnrealized >= this.perTradeTakeProfit) {
        closed = this.closePosition('per-trade paper profit target', timestampMs);
      } else if (netUnrealized <= -Math.abs(this.perTradeStopLoss)) {
        closed = this.closePosition('per-trade paper loss limit', timestampMs);
      }

      if (closed) {
        this.activeBidOrder = null;
        this.activeAskOrder = null;
        markerSide = closed.positionAction === 'CLOSE_SHORT' ? 'COVER' : 'SELL';
        markerPrice = closed.price;
        this.pushChartPoint({
          timestampMs,
          price,
          mean: this.rollingMean,
          zscore: this.zscore,
          alpha: this.compositeAlpha,
          markerSide,
          markerPrice,
        });
        this.recordLatency(t0);
        return;
      }
    }

    // 2. Market Maker Mode (HftBacktest-style Queue Position + Feed/Order Latency)
    if (this.strategyMode === 'mm') {
      const mmRes = this.processMakerFillsAndQuotes(price, safeQty, isBuyerMaker, timestampMs);
      this.pushChartPoint({
        timestampMs,
        price,
        mean: this.rollingMean,
        zscore: this.zscore,
        alpha: this.compositeAlpha,
        markerSide: mmRes.markerSide,
        markerPrice: mmRes.markerPrice,
      });
      this.recordLatency(t0);
      return;
    }

    // 3. Directional Position Exit Logic (for Long AND Short)
    if (this.position) {
      const posSide = this.position.side;
      let closed: TradeExecution | null = null;

      if (this.strategyMode === 'zscore') {
        if (posSide === 'long' && this.zscore !== null && this.zscore >= this.exitZ) {
          closed = this.closePosition('Z-score long recovery', timestampMs);
        } else if (posSide === 'short' && this.zscore !== null && this.zscore <= -this.exitZ) {
          closed = this.closePosition('Z-score short reversion', timestampMs);
        } else {
          this.lastSignal = `Holding simulated ${posSide} position`;
        }
      } else if (this.strategyMode === 'hft') {
        if (posSide === 'long' && this.compositeAlpha !== null && this.compositeAlpha <= this.hftExitAlpha) {
          closed = this.closePosition(
            `HFT microstructure bearish shift (alpha ${this.compositeAlpha.toFixed(2)})`,
            timestampMs
          );
        } else if (
          posSide === 'short' &&
          this.compositeAlpha !== null &&
          this.compositeAlpha >= -this.hftExitAlpha
        ) {
          closed = this.closePosition(
            `HFT microstructure bullish shift (alpha ${this.compositeAlpha.toFixed(2)})`,
            timestampMs
          );
        } else {
          this.lastSignal = `Holding HFT microstructure ${posSide}`;
        }
      } else {
        // Hybrid 10Y ML + HFT exit (Long & Short)
        const alpha = this.compositeAlpha;
        if (posSide === 'long') {
          const mlDrop = this.mlProb !== null && this.mlProb <= this.mlExitProb;
          const alphaDrop = alpha !== null && alpha <= this.hftExitAlpha;
          if (mlDrop && alphaDrop) {
            closed = this.closePosition(
              `Hybrid long exit (P(up) ${(this.mlProb! * 100).toFixed(1)}%, alpha ${alpha!.toFixed(2)})`,
              timestampMs
            );
          } else if (alphaDrop) {
            closed = this.closePosition(
              `HFT order-flow long exit (alpha ${alpha!.toFixed(2)})`,
              timestampMs
            );
          } else {
            this.lastSignal = `Holding Hybrid 10Y AI + HFT long`;
          }
        } else {
          const pDown = this.mlProb !== null ? 1 - this.mlProb : null;
          const mlDrop = pDown !== null && pDown <= this.mlExitProb;
          const alphaRise = alpha !== null && alpha >= -this.hftExitAlpha;
          if (mlDrop && alphaRise) {
            closed = this.closePosition(
              `Hybrid short cover (P(down) ${(pDown! * 100).toFixed(1)}%, alpha ${alpha!.toFixed(2)})`,
              timestampMs
            );
          } else if (alphaRise) {
            closed = this.closePosition(
              `HFT order-flow short cover (alpha ${alpha!.toFixed(2)})`,
              timestampMs
            );
          } else {
            this.lastSignal = `Holding Hybrid 10Y AI + HFT short`;
          }
        }
      }

      if (closed) {
        markerSide = closed.positionAction === 'CLOSE_SHORT' ? 'COVER' : 'SELL';
        markerPrice = closed.price;
      }

      this.pushChartPoint({
        timestampMs,
        price,
        mean: this.rollingMean,
        zscore: this.zscore,
        alpha: this.compositeAlpha,
        markerSide,
        markerPrice,
      });
      this.recordLatency(t0);
      return;
    }

    // 4. Flat -> Bidirectional Entry Logic (Long on bullish/dip, Short on bearish/spike)
    if (this.strategyMode === 'zscore') {
      if (this.zscore !== null && this.zscore <= -this.entryZ && this.canOpenLong()) {
        const opened = this.tryOpenLong(
          `Z-score ${this.zscore.toFixed(2)} <= -${this.entryZ.toFixed(2)}`,
          timestampMs
        );
        if (opened) {
          markerSide = 'BUY';
          markerPrice = opened.price;
        }
      } else if (this.zscore !== null && this.zscore >= this.entryZ && this.canOpenShort()) {
        const opened = this.tryOpenShort(
          `Z-score +${this.zscore.toFixed(2)} >= +${this.entryZ.toFixed(2)}`,
          timestampMs
        );
        if (opened) {
          markerSide = 'SHORT';
          markerPrice = opened.price;
        }
      } else {
        this.lastSignal = 'Scanning bidirectional Z-score bands (Long & Short)';
      }
    } else if (this.strategyMode === 'hft') {
      const alpha = this.compositeAlpha;
      if (alpha === null || this.obi === null) {
        this.lastSignal = 'HFT engine warming up: waiting for order-book depth';
      } else if (alpha >= this.hftEntryAlpha && this.canOpenLong()) {
        if (timestampMs - this.lastExecutionMs < this.hftCooldownMs) {
          this.cooldownSkips += 1;
          this.lastSignal = `HFT signal throttled by ${this.hftCooldownMs}ms cooldown`;
        } else {
          const opened = this.tryOpenLong(
            `HFT bullish alpha +${alpha.toFixed(2)} (OBI ${this.obi.toFixed(2)}, TFI ${(this.tfi ?? 0).toFixed(2)})`,
            timestampMs
          );
          if (opened) {
            markerSide = 'BUY';
            markerPrice = opened.price;
          }
        }
      } else if (alpha <= -this.hftEntryAlpha && this.canOpenShort()) {
        if (timestampMs - this.lastExecutionMs < this.hftCooldownMs) {
          this.cooldownSkips += 1;
          this.lastSignal = `HFT signal throttled by ${this.hftCooldownMs}ms cooldown`;
        } else {
          const opened = this.tryOpenShort(
            `HFT bearish alpha ${alpha.toFixed(2)} (OBI ${this.obi.toFixed(2)}, TFI ${(this.tfi ?? 0).toFixed(2)})`,
            timestampMs
          );
          if (opened) {
            markerSide = 'SHORT';
            markerPrice = opened.price;
          }
        }
      } else {
        this.lastSignal = `Scanning L2 book (Buy >= +${this.hftEntryAlpha.toFixed(2)}, Sell <= -${this.hftEntryAlpha.toFixed(2)}): alpha ${alpha.toFixed(2)}`;
      }
    } else {
      // Hybrid 10Y Bidirectional AI + ML-HFT mode
      const alpha = this.compositeAlpha;
      const prob = this.mlProb;
      if (alpha === null || this.obi === null) {
        this.lastSignal = 'Hybrid engine waiting for live order-book depth';
      } else if (alpha >= this.hftEntryAlpha && this.canOpenLong()) {
        if (prob !== null && prob < this.mlEntryProb) {
          this.lastSignal = `ML regime filter holding Long (P(up) ${(prob * 100).toFixed(1)}% < ${(this.mlEntryProb * 100).toFixed(0)}%)`;
        } else if (timestampMs - this.lastExecutionMs < this.hftCooldownMs) {
          this.cooldownSkips += 1;
          this.lastSignal = `Hybrid signal throttled by ${this.hftCooldownMs}ms cooldown`;
        } else {
          const opened = this.tryOpenLong(
            prob === null
              ? `HFT alpha +${alpha.toFixed(2)} (10Y ML warming up)`
              : `Hybrid Long: ML P(up) ${(prob * 100).toFixed(1)}% & alpha +${alpha.toFixed(2)}`,
            timestampMs
          );
          if (opened) {
            markerSide = 'BUY';
            markerPrice = opened.price;
          }
        }
      } else if (alpha <= -this.hftEntryAlpha && this.canOpenShort()) {
        const pDown = prob !== null ? 1 - prob : null;
        if (pDown !== null && pDown < this.mlEntryProb) {
          this.lastSignal = `ML regime filter holding Short (P(down) ${(pDown * 100).toFixed(1)}% < ${(this.mlEntryProb * 100).toFixed(0)}%)`;
        } else if (timestampMs - this.lastExecutionMs < this.hftCooldownMs) {
          this.cooldownSkips += 1;
          this.lastSignal = `Hybrid signal throttled by ${this.hftCooldownMs}ms cooldown`;
        } else {
          const opened = this.tryOpenShort(
            pDown === null
              ? `HFT bearish alpha ${alpha.toFixed(2)} (10Y ML warming up)`
              : `Hybrid Short: ML P(down) ${(pDown * 100).toFixed(1)}% & alpha ${alpha.toFixed(2)}`,
            timestampMs
          );
          if (opened) {
            markerSide = 'SHORT';
            markerPrice = opened.price;
          }
        }
      } else {
        this.lastSignal =
          prob !== null
            ? `10Y AI active (P(up) ${(prob * 100).toFixed(1)}% · L&S ready); alpha ${alpha.toFixed(2)}`
            : `Scanning L2 book (Long & Short): alpha ${alpha.toFixed(2)}`;
      }
    }

    this.pushChartPoint({
      timestampMs,
      price,
      mean: this.rollingMean,
      zscore: this.zscore,
      alpha: this.compositeAlpha,
      markerSide,
      markerPrice,
    });
    this.recordLatency(t0);
  }

  private recordLatency(startMs: number): void {
    const endMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.decisionLatencyUs = Math.max(1, (endMs - startMs) * 1000);
  }

  private pushChartPoint(point: ChartPoint): void {
    this.chartPoints.push(point);
    if (this.chartPoints.length > MAX_CHART_POINTS) {
      this.chartPoints.shift();
    }
  }
}

export function checkSessionStop(
  totalPnl: number,
  targetProfit: number,
  stopLoss: number
): string | null {
  if (totalPnl >= targetProfit) {
    return 'Session profit target reached';
  }
  if (totalPnl <= -Math.abs(stopLoss)) {
    return 'Session loss limit reached';
  }
  return null;
}

export function simplifyTradeReason(
  reason: string,
  side: TradeExecution['side'],
  positionAction?: TradeExecution['positionAction']
): string {
  const lower = reason.toLowerCase();
  if (positionAction === 'OPEN_LONG') {
    if (lower.includes('maker')) return 'Maker limit fill on bid queue';
    if (lower.includes('hybrid')) return 'AI + order-flow buy signal';
    if (lower.includes('hft')) return 'Strong live buying pressure';
    if (lower.includes('z-score')) return 'Bought short-term price dip';
    return 'Opened Long position';
  }
  if (positionAction === 'OPEN_SHORT') {
    if (lower.includes('maker')) return 'Maker limit fill on ask queue';
    if (lower.includes('hybrid')) return 'AI + order-flow short signal';
    if (lower.includes('hft')) return 'Strong live selling pressure';
    if (lower.includes('z-score')) return 'Shorted short-term price spike';
    return 'Opened Short position';
  }
  if (positionAction === 'CLOSE_SHORT') {
    if (lower.includes('maker')) return 'Maker bid fill covered Short';
    if (lower.includes('profit target')) return 'Short hit profit target';
    if (lower.includes('loss limit')) return 'Short triggered stop loss';
    if (lower.includes('reversion')) return 'Price reverted down to mean';
    if (lower.includes('bullish') || lower.includes('order-flow')) return 'Buying pressure closed Short';
    if (lower.includes('session ended')) return 'Short covered when session ended';
    return reason;
  }
  if (side.startsWith('BUY')) {
    if (lower.includes('hybrid')) return 'AI + order-flow buy signal';
    if (lower.includes('hft')) return 'Strong live buying pressure';
    if (lower.includes('z-score')) return 'Bought short-term price dip';
    return 'Opened paper position';
  }
  if (lower.includes('maker')) return 'Maker ask fill exited Long';
  if (lower.includes('profit target')) return 'Hit profit target';
  if (lower.includes('loss limit')) return 'Triggered stop loss';
  if (lower.includes('recovery')) return 'Price bounced back';
  if (lower.includes('order-flow') || lower.includes('microstructure') || lower.includes('bearish')) {
    return 'Selling pressure detected';
  }
  if (lower.includes('session ended')) return 'Closed when session ended';
  return reason;
}
