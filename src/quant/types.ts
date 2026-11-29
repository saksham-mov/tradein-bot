import type { OhlcvBar } from '../engine/types';

export type EvidenceLevel = 'L1' | 'L2' | 'L3' | 'L4';

export type MarketClass = 'crypto' | 'nse';

export interface DataIntegrityReport {
  symbol: string;
  source: string;
  interval: '1d' | '8h';
  barCount: number;
  startIso: string;
  endIso: string;
  duplicateTimestamps: number;
  nonChronological: number;
  badOhlcBars: number;
  zeroVolumeBars: number;
  gapCount: number;
  extremeMoveFlags: number;
  warnings: string[];
  clean: boolean;
}

export interface FundingRatePoint {
  symbol: string;
  fundingTime: number;
  fundingRate: number;
  markPrice: number;
}

export interface AuditBatteryResult {
  strategyId: string;
  symbol: string;
  a1ShiftTest: {
    baseSharpe: number;
    shiftedPlus1Sharpe: number;
    decayRatio: number;
    pass: boolean;
    note: string;
  };
  a2MonkeyTest: {
    trials: number;
    strategySharpe: number;
    monkeyMeanSharpe: number;
    monkeyP95Sharpe: number;
    strategyPercentile: number;
    beatsP95: boolean;
  };
  a3CostSweep: {
    costModelBpsPerSide: number;
    rows: {
      multiplier: number;
      bpsPerSide: number;
      totalReturnPct: number;
      sharpe: number;
      trades: number;
    }[];
    survives1_5x: boolean;
    survives2_0x: boolean;
  };
  a4Split70_30: {
    first70Sharpe: number;
    last30Sharpe: number;
    first70ReturnPct: number;
    last30ReturnPct: number;
    degradationPct: number;
  };
  a5TradeQuality: {
    tradeCount: number;
    minTrades30Pass: boolean;
    maxSingleTradeSharePct: number;
    concentrationOk: boolean;
    winRatePct: number;
    highWinRateFlag: boolean;
  };
  a7DataIntegrityPass: boolean;
}

export interface WalkForwardFoldSummary {
  foldIndex: number;
  trainStartIso: string;
  trainEndIso: string;
  testStartIso: string;
  testEndIso: string;
  purgedBars: number;
  selectedParamLabel: string;
  oosReturnPct: number;
  oosSharpe: number;
  trades: number;
}

export interface StrategyEvaluationResult {
  strategyId: 'S1' | 'S2' | 'S3' | 'S4' | 'S5' | 'S6';
  name: string;
  market: MarketClass;
  symbol: string;
  status: 'VALIDATED' | 'EXPERIMENTAL' | 'DEAD' | 'INSUFFICIENT_DATA';
  verdict: 'PROMISING RESEARCH RESULT' | 'NO DEMONSTRATED EDGE' | 'INSUFFICIENT DATA';
  evidenceLevel: EvidenceLevel;
  nTrialsInStrategy: number;
  nBarsOos: number;
  trades: number;
  totalReturnPct: number;
  annualizedReturnPct: number;
  sharpe: number;
  sharpePerBar: number;
  oosTStat: number;
  maxDrawdownPct: number;
  winRatePct: number;
  profitFactor: number;
  costShareOfGrossPct: number;
  bootstrapSharpeCi: [number, number];
  dsrProb: number;
  notes: string[];
  specialMetrics?: Record<string, number | string | boolean | null>;
  folds: WalkForwardFoldSummary[];
  audit: AuditBatteryResult;
  dailyReturns: { timestampMs: number; ret: number }[];
}

export interface S6MmComparisonReport {
  strategyId: 'S6';
  name: string;
  status: 'EXPERIMENTAL';
  warning: string;
  sampleTicks: number;
  scenarios: {
    label: string;
    makerFeeBps: number;
    adverseSelectionHaircutPct: number;
    fills: number;
    netPnlUsd: number;
    evPerFillBps: number;
    winRatePct: number;
  }[];
}

export interface PortfolioCombinedReport {
  strategiesIncluded: string[];
  correlationMatrix: Record<string, Record<string, number>>;
  combinedSharpe: number;
  combinedReturnPct: number;
  combinedMaxDrawdownPct: number;
  combinedBootstrapCi: [number, number];
  honestTotalTrialsN: number;
  combinedDsrProb: number;
  verdict: 'PROMISING RESEARCH RESULT' | 'NO DEMONSTRATED EDGE';
}

export interface SummaryVerdictsArtifact {
  datasetVersion?: string;
  generatedAtIso: string;
  headlineVerdict: 'PROMISING RESEARCH RESULT' | 'NO DEMONSTRATED EDGE' | 'INSUFFICIENT DATA';
  highestEvidenceLevel: EvidenceLevel;
  defaultStrategyId: 'S1';
  defaultStrategyStatus: string;
  honestTotalTrialsN: number;
  forwardDaysLogged: number;
  l4RequiredDays: number;
  l4Met: boolean;
  warnings: string[];
  strategies: {
    id: string;
    name: string;
    symbol: string;
    evidenceLevel: EvidenceLevel;
    status: string;
    verdict: string;
    oosSharpe: number;
    bootstrapCi: [number, number];
    oosTStat: number;
    trades: number;
    returnPct: number;
    maxDdPct: number;
    survives1_5xCost: boolean;
    beatsMonkeyP95: boolean;
    dsrProb: number;
  }[];
  dataIntegritySummary: DataIntegrityReport[];
  findingsClosed: Record<string, { status: 'CLOSED' | 'WAIVED_OR_PARTIAL'; summary: string }>;
}

export interface LedgerDecisionRow {
  id: number;
  session_id: string;
  symbol: string;
  bar_open_time: number;
  strategy_id: string;
  action: 'BUY' | 'SELL' | 'SHORT' | 'COVER' | 'HOLD' | 'NO_TRADE';
  prob_win: number | null;
  ev_bps: number | null;
  target_weight: number;
  approved_weight: number;
  veto_reason: string;
  prev_hash: string;
  hash: string;
  created_at: string;
}

export interface LedgerFillRow {
  id: number;
  session_id: string;
  symbol: string;
  bar_open_time: number;
  strategy_id: string;
  side: string;
  qty: number;
  price: number;
  fee_usd: number;
  slippage_usd: number;
  realized_pnl_usd: number;
  liquidity: 'TAKER' | 'MAKER' | 'NEXT_OPEN';
  ts: string;
}

export interface LedgerAggregateReport {
  initialCapitalUsd: number;
  currentCashUsd: number;
  markedEquityUsd: number;
  peakEquityUsd: number;
  currentDrawdownPct: number;
  totalRealizedPnlUsd: number;
  totalFeesPaidUsd: number;
  totalSessions: number;
  totalDecisions: number;
  noTradeDecisions: number;
  vetoedDecisions: number;
  totalFills: number;
  winRatePct: number;
  aggregateSharpe: number | null;
  bootstrapSharpeCi: [number, number] | null;
  forwardDaysElapsed: number;
  l4RequiredDays: number;
  l4Met: boolean;
  dailyLossHaltActive: boolean;
  drawdownHaltActive: boolean;
  hashChainValid: boolean;
  latestHash: string;
  recentDecisions: LedgerDecisionRow[];
  recentFills: LedgerFillRow[];
  equitySeries: { open_time: number; equity_usd: number; strategy_id: string; drawdown_pct: number }[];
}

export interface HistoricalUniverseData {
  s1Assets: {
    symbol: string;
    market: MarketClass;
    costBpsPerSide: number;
    bars: OhlcvBar[];
    integrity: DataIntegrityReport;
  }[];
  s2CryptoUniverse: {
    symbol: string;
    bars: OhlcvBar[];
    integrity: DataIntegrityReport;
  }[];
  s2NseUniverse: {
    symbol: string;
    bars: OhlcvBar[];
    integrity: DataIntegrityReport;
  }[];
  s4Pairs: {
    pairId: string;
    legA: string;
    legB: string;
    market: MarketClass;
    costBpsPerSide: number;
    barsA: OhlcvBar[];
    barsB: OhlcvBar[];
  }[];
  s5Funding: {
    symbol: string;
    spotBars: OhlcvBar[];
    fundingRates: FundingRatePoint[];
    integrity: DataIntegrityReport;
  };
  datasetVersion: string;
  btc1mBars: OhlcvBar[];
  derivsMetrics: DerivsMetricPoint[];
  onChainMetrics: OnChainMetricPoint[];
}

export interface SignalEvent {
  timestampMs: number;
  symbol: string;
  strategyId: string;
  side: 'LONG' | 'SHORT' | 'FLAT';
  targetWeight: number;
  probWin: number | null;
  uncertaintyHalfWidth: number | null;
  evBps: number | null;
  reason: string;
}

export interface OrderRequest {
  clientOrderId: string;
  timestampMs: number;
  symbol: string;
  strategyId: string;
  side: 'BUY' | 'SELL';
  orderType: 'MARKET' | 'LIMIT' | 'POST_ONLY' | 'REDUCE_ONLY';
  qty: number;
  limitPrice?: number;
}

export interface FillEvent {
  clientOrderId: string;
  timestampMs: number;
  symbol: string;
  strategyId: string;
  side: 'BUY' | 'SELL';
  qty: number;
  fillPrice: number;
  feeUsd: number;
  slippageUsd: number;
  liquidity: 'TAKER' | 'MAKER' | 'NEXT_OPEN';
}

export interface DerivsMetricPoint {
  timestampMs: number;
  openInterest: number;
  openInterestNotionalUsd: number;
  topLongShortRatio: number | null;
  globalLongShortRatio: number | null;
  takerBuySellRatio: number | null;
}

export interface OnChainMetricPoint {
  dateIso: string;
  timestampMs: number;
  marketCapUsd: number;
  txTransferUsd: number;
  nvtRatio: number;
  activeAddresses: number;
}

export interface InformationBarSummary {
  barType: 'volume' | 'dollar';
  thresholdLabel: string;
  source1mBars: number;
  outputBars: number;
  meanDurationMinutes: number;
  returnSkew: number;
  returnKurtosis: number;
}

export interface FactorTearsheetRow {
  name: string;
  family: 'Alpha158' | 'AFML' | 'Derivatives' | 'OnChain' | 'Regime';
  ic: number;
  rankIc: number;
  icir: number;
  q5MinusQ1Bps: number;
  dailyTurnover: number;
  status: 'SHIPPED' | 'GRAVEYARD';
  reason: string;
}

export interface CalibrationBinPoint {
  binIndex: number;
  predMean: number;
  empiricalFreq: number;
  count: number;
}

export interface CalibrationReport {
  method: 'platt' | 'isotonic_pav';
  calibrationSamples: number;
  ece: number;
  brierScore: number;
  maxAbsDeviationFromDiag: number;
  within05Tolerance: boolean;
  bins: CalibrationBinPoint[];
}

export interface QuantileForecastBand {
  timestampMs: number;
  q05: number;
  q50: number;
  q95: number;
  conformalHalfWidth: number;
  conformalLower: number;
  conformalUpper: number;
  alphaState: number;
  covered: boolean | null;
}

export interface DriftSentinelReport {
  adwinDetected: boolean;
  adwinRecentErrorMean: number;
  adwinBaselineErrorMean: number;
  maxPsi: number;
  maxKs: number;
  psiAlertLevel: 'NORMAL' | 'MONITOR' | 'DRIFT_ALERT';
  retrainRecommended: boolean;
  retrainReason: string;
  topFeatures: {
    feature: string;
    psi: number;
    ksStat: number;
    mdiImportance: number;
    mdaImportance: number;
    pruneFlag: boolean;
  }[];
}

export interface ChampionChallengerReport {
  championName: string;
  challengerName: string;
  championOosIc: number;
  challengerOosIc: number;
  championEvSharpe: number;
  challengerEvSharpe: number;
  promoted: boolean;
  reason: string;
}

export interface RiskSizingDashboard {
  halfKellyFraction: number;
  trailing6mMeanAnnPct: number;
  trailing6mVolAnnPct: number;
  worstHistoricalDailyLossPct: number;
  tolerableDrawdownPct: number;
  worstCaseLeverageCap: number;
  bindingCapFraction: number;
  discretizedMetaBetSize: number;
}

export interface MonteCarloBustGauge {
  paths: number;
  horizonDays: number;
  probDrawdown10Pct: number;
  probDrawdown20Pct: number;
  probLossAtHorizon: number;
  medianHorizonReturnPct: number;
  p05HorizonReturnPct: number;
  p95HorizonReturnPct: number;
}

export interface SweepConfigResult {
  configId: string;
  fastLb: number;
  slowLb: number;
  targetVol: number;
  deadBand: number;
  rebalDays: number;
  oosSharpe: number;
  totalReturnPct: number;
  maxDdPct: number;
  trades: number;
}

export interface SweepHeatmapReport {
  strategyFamily: string;
  totalConfigsEvaluated: number;
  cumulativeTrialsN: number;
  cscvPbo: number;
  pboPass: boolean;
  bestNaiveSharpe: number;
  bestDsrProb: number;
  chanTruncationInvariantPass: boolean;
  paramBudgetCount: number;
  dataPointsPerParam: number;
  paramBudgetPass: boolean;
  topConfigs: SweepConfigResult[];
  heatmapCells: {
    fastLb: number;
    deadBand: number;
    sharpe: number;
    dsrProb: number;
  }[];
}

export interface CascadeStrategyReport {
  strategyId: 'S4_CASCADE';
  name: string;
  sampleBars: number;
  cascadeTriggers: number;
  blockedRisingOiCount: number;
  meanNextDayRetBps: number;
  sharpe: number;
  beatsMonkeyP95: boolean;
  status: 'EXPERIMENTAL' | 'SHELVED';
  verdict: 'PROMISING RESEARCH RESULT' | 'NO DEMONSTRATED EDGE' | 'INSUFFICIENT DATA';
  note: string;
}

export interface BacktestVsPaperDiffReport {
  overlappingBars: number;
  signalMatches: number;
  signalMismatches: number;
  meanExpectedEvBps: number;
  meanRealizedCostBps: number;
  diagnosticOrder: string[];
  rows: {
    dateIso: string;
    paperAction: string;
    backtestAction: string;
    match: boolean;
    paperWeight: number;
    backtestWeight: number;
    note: string;
  }[];
}

export interface IntelligenceReport {
  datasetVersion: string;
  generatedAtIso: string;
  informationBars: InformationBarSummary[];
  factorTearsheets: FactorTearsheetRow[];
  shippedFeatureCount: number;
  graveyardFeatureCount: number;
  calibration: CalibrationReport;
  latestForecast: {
    asOfDateIso: string;
    pUpCalibrated: number;
    q05RetPct: number;
    q50RetPct: number;
    q95RetPct: number;
    conformalLowerPct: number;
    conformalUpperPct: number;
    aciTargetCoveragePct: number;
    aciEmpiricalCoveragePct: number;
    aciSampleCount: number;
  };
  recentAciHistory: QuantileForecastBand[];
  drift: DriftSentinelReport;
  championChallenger: ChampionChallengerReport;
  riskSizing: RiskSizingDashboard;
  monteCarloBust: MonteCarloBustGauge;
}

