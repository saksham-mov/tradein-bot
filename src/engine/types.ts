export type FeedSource = 'binance';

export type StrategyMode = 's1_tsmom' | 'vol_mom' | 'hybrid' | 'zscore' | 'hft' | 'mm';

export type TradeDirectionMode = 'both' | 'long' | 'short';

export type PositionSide = 'long' | 'short';

export type MlModelType = 'boosted_stumps' | 'random_forest' | 'logistic';

export type MlInterval = '4h' | '1d';

export type ConnectionState =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'stale'
  | 'reconnecting'
  | 'stopped';

export type OmsOrderStatus =
  | 'PENDING_SUBMIT'
  | 'IN_BOOK'
  | 'FILLED'
  | 'CANCELED'
  | 'REJECTED';

export interface RestingMakerOrder {
  id: number;
  side: 'BUY' | 'SELL';
  price: number;
  qty: number;
  status: OmsOrderStatus;
  createdAtMs: number;
  activeAtMs: number;
  initialQueueAhead: number;
  queueAheadQty: number;
  fillProbabilityPct: number;
}

export interface SimulatorConfig {
  strategyMode: StrategyMode;
  directionMode: TradeDirectionMode;
  paperBudget: number;
  tradeSize: number;
  durationMinutes: number;
  entryZ: number;
  exitZ: number;
  hftEntryAlpha: number;
  hftExitAlpha: number;
  hftCooldownMs: number;
  mlEntryProb: number;
  mlExitProb: number;
  feedLatencyMs: number;
  orderLatencyMs: number;
  makerFeeBps: number;
  mmHalfSpreadBps: number;
  perTradeTakeProfit: number;
  perTradeStopLoss: number;
  targetProfit: number;
  stopLoss: number;
  maxSpreadBps: number;
  feeBps: number;
  slippageBps: number;
  harshEdgeGate: boolean;
  minHoldMs: number;
  maxTradesPerMin: number;
  vpinToxicityCap: number;
  pessimisticMakerMode?: boolean;
  adverseSelectionHaircutFrac?: number;
}

export interface Position {
  side: PositionSide;
  qty: number;
  entryPrice: number;
  entryValue: number;
  entryFee: number;
  openedAtMs: number;
}

export interface TradeExecution {
  id: number;
  timeUtc: string;
  timestampMs: number;
  side: 'BUY (paper)' | 'SELL (paper)';
  positionAction?: 'OPEN_LONG' | 'CLOSE_LONG' | 'OPEN_SHORT' | 'CLOSE_SHORT';
  liquidity?: 'MAKER' | 'TAKER';
  latencyMs?: number;
  price: number;
  quantityBtc: number;
  notionalUsdt?: number;
  netPnlUsdt: number | null;
  reason: string;
}

export interface ChartPoint {
  timestampMs: number;
  price: number;
  mean: number | null;
  zscore: number | null;
  alpha: number | null;
  markerSide?: 'BUY' | 'SELL' | 'SHORT' | 'COVER';
  markerPrice?: number;
}

export interface QueueAndOmsStats {
  feedLatencyMs: number;
  orderLatencyMs: number;
  activeBidOrder: RestingMakerOrder | null;
  activeAskOrder: RestingMakerOrder | null;
  ordersSubmitted: number;
  makerFills: number;
  takerFills: number;
  latencyMisses: number;
  riskBlocks: number;
  lastRiskCheck: string;
}

export interface HftMetrics {
  obi: number | null;
  obiL5: number | null;
  depthRatio: number | null;
  voi: number | null;
  riseRatio: number | null;
  microPrice: number | null;
  microSkewBps: number | null;
  tfi: number | null;
  ewmaVolBps: number | null;
  compositeAlpha: number | null;
  onlineMlProb: number | null;
  onlineSamples: number;
  onlineOosIc: number | null;
  onlineIcLower95: number | null;
  alphaSignificant: boolean;
  mlProbability: number | null;
  decisionLatencyUs: number | null;
  signalsEvaluated: number;
  cooldownSkips: number;
  kyleLambda: number | null;
  kyleTStat: number | null;
  vpin: number | null;
  bookOfi: number | null;
  kalmanZ: number | null;
  evBps: number | null;
  roundTripCostBps: number | null;
  regimeLabel: string;
  harshGateStatus: string;
  churnBlocks: number;
  toxicityBlocks: number;
  ofiLambda: number | null;
  ofiTStat: number | null;
  ofiR2: number | null;
  vpinP90: number | null;
  hawkesLambda: number | null;
  hawkesBranching: number | null;
  hawkesBurst: boolean;
  hmmQuietProb: number | null;
  ouHalfLife: number | null;
  ouAdfT: number | null;
  asReservationPrice: number | null;
  asOptimalHalfSpread: number | null;
  kellyFraction: number | null;
  circuitBreakerActive: boolean;
  queueAndOms: QueueAndOmsStats;
}

export interface LatencyStats {
  queueAvgMs: number | null;
  queueP50Ms: number | null;
  queueP95Ms: number | null;
  processAvgMs: number | null;
  processP50Ms: number | null;
  processP95Ms: number | null;
  eventAgeAvgMs: number | null;
  lastFeedMessageAgeMs: number | null;
  tradeUpdatesPerSec: number;
  messagesReceived: number;
  queueSize: number;
  droppedCount: number;
}

export interface DashboardSnapshot {
  connectionState: ConnectionState;
  lastError: string;
  endReason: string;
  elapsedSec: number;
  remainingSec: number;
  lastPrice: number | null;
  bid: number | null;
  ask: number | null;
  bidQty: number | null;
  askQty: number | null;
  mid: number | null;
  spreadBps: number | null;
  zscore: number | null;
  rollingMean: number | null;
  warmupCount: number;
  warmupRequired: number;
  realizedPnl: number;
  unrealizedPnl: number;
  totalPnl: number;
  cash: number;
  markedEquity: number;
  position: Position | null;
  lastSignal: string;
  trades: TradeExecution[];
  chartPoints: ChartPoint[];
  hft: HftMetrics;
  latency: LatencyStats;
}

export interface OhlcvBar {
  openTime: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  closeTime: number;
}

export interface FeatureImportance {
  name: string;
  label: string;
  importance: number;
  direction: 'positive' | 'negative' | 'mixed';
}

export interface BacktestEquityPoint {
  timestampMs: number;
  strategyEquity: number;
  buyHoldEquity: number;
}

export interface TrainedStump {
  featureIndex: number;
  threshold: number;
  polarity: 1 | -1;
  alpha: number;
}

export interface TrainedTreeNode {
  featureIndex?: number;
  threshold?: number;
  left?: TrainedTreeNode;
  right?: TrainedTreeNode;
  prob?: number;
}

export interface QuantLabGateDetail {
  id: string;
  label: string;
  pass: boolean;
  summary: string;
}

export interface CostSensitivityRow {
  multiplier: number;
  returnPct: number;
  sharpe: number;
  nTrades: number;
}

export interface HoldoutEvalResult {
  evaluatedAtIso: string;
  holdoutBars: number;
  startIso: string;
  endIso: string;
  rocAuc: number;
  returnPct: number;
  buyHoldPct: number;
  sharpe: number;
  nTrades: number;
}

export interface QuantLabValidationReport {
  verdict: 'PROMISING RESEARCH RESULT' | 'NO DEMONSTRATED EDGE' | 'INSUFFICIENT DATA';
  nGatesPassed: number;
  nGatesTotal: number;
  familySize: number;
  trialsCounted: number;
  meanIc: number;
  nwTStat: number;
  nwPValue: number;
  bhRejected: boolean;
  dsrProb: number;
  pbo: number;
  ece: number;
  worstBaselineName: string;
  worstBaselineDmP: number;
  icByRegime: Record<'low_vol' | 'mid_vol' | 'high_vol', number>;
  negativeRegimes: string[];
  gates: QuantLabGateDetail[];
  costSensitivity: CostSensitivityRow[];
  holdoutLockedBars: number;
  holdoutResult?: HoldoutEvalResult;
  evidenceLevel?: 'L1' | 'L2' | 'L3' | 'L4';
  bootstrapSharpeCi?: [number, number];
}

export interface TrainedMlModel {
  modelType: MlModelType;
  interval: MlInterval;
  horizonBars: number;
  featureMeans: number[];
  featureStds: number[];
  weights?: number[];
  bias?: number;
  stumps?: TrainedStump[];
  forest?: TrainedTreeNode[];
  calibrator?: { thresholds: number[]; values: number[] } | null;
  negativeRegimes?: string[];
  seedBars: OhlcvBar[];
}

export interface MlTrainingReport {
  id: string;
  trainedAtIso: string;
  dataSource: 'binance_vision';
  modelType: MlModelType;
  interval: MlInterval;
  horizonBars: number;
  totalBars: number;
  trainSamples: number;
  valSamples: number;
  testSamples: number;
  trainStartIso: string;
  testStartIso: string;
  testEndIso: string;
  accuracy: number;
  rocAuc: number;
  valRocAuc?: number;
  precision: number;
  recall: number;
  entryThreshold: number;
  backtestReturnPct: number;
  buyHoldReturnPct: number;
  sharpeRatio: number;
  maxDrawdownPct: number;
  winRatePct: number;
  profitFactor: number;
  tradeCount: number;
  longTrades: number;
  shortTrades: number;
  equityCurve: BacktestEquityPoint[];
  featureImportances: FeatureImportance[];
  quantlab?: QuantLabValidationReport;
  model: TrainedMlModel;
}
