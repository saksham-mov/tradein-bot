import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ExecutionsTable } from './components/ExecutionsTable';
import { LedgerView } from './components/LedgerView';
import { LiveCharts } from './components/LiveCharts';
import { MlLabView } from './components/MlLabView';
import { PersonalSetupBar } from './components/PersonalSetupBar';
import { ProfitSummaryCard } from './components/ProfitSummaryCard';
import { ReportsView } from './components/ReportsView';
import { StrategyGuide } from './components/StrategyGuide';
import { TelemetryPanel } from './components/TelemetryPanel';
import { TopBar, type WorkspaceTab } from './components/TopBar';
import { VerdictBanner } from './components/VerdictBanner';
import { createBinanceFeed, type MarketFeedHandle } from './engine/marketFeeds';
import { autoTrainBestTenYearModel } from './engine/mlPipeline';
import {
  DEFAULT_CONFIG,
  PaperSimulator,
  WARMUP_TRADES_REQUIRED,
  checkSessionStop,
  meanOf,
  percentile,
  validateConfig,
} from './engine/paperSimulator';
import type {
  ConnectionState,
  DashboardSnapshot,
  MlTrainingReport,
  SimulatorConfig,
  StrategyMode,
  TradeDirectionMode,
} from './engine/types';
import type {
  BacktestVsPaperDiffReport,
  CascadeStrategyReport,
  IntelligenceReport,
  LedgerAggregateReport,
  PortfolioCombinedReport,
  S6MmComparisonReport,
  SummaryVerdictsArtifact,
  SweepHeatmapReport,
} from './quant/types';

interface VerdictsApiPayload {
  ready: boolean;
  summary: SummaryVerdictsArtifact | null;
  auditBattery: Array<{
    strategyId: string;
    symbol: string;
    evidenceLevel: string;
    status: string;
    audit: {
      a1ShiftTest: { baseSharpe: number; shiftedPlus1Sharpe: number; decayRatio: number; pass: boolean };
      a2MonkeyTest: { trials: number; strategySharpe: number; monkeyP95Sharpe: number; strategyPercentile: number; beatsP95: boolean };
      a3CostSweep: { survives1_5x: boolean; survives2_0x: boolean };
      a4Split70_30: { first70Sharpe: number; last30Sharpe: number; degradationPct: number };
      a5TradeQuality: { tradeCount: number; maxSingleTradeSharePct: number; winRatePct: number; highWinRateFlag: boolean };
      a7DataIntegrityPass: boolean;
    };
  }> | null;
  s6: S6MmComparisonReport | null;
  portfolio: PortfolioCombinedReport | null;
  intelligence: IntelligenceReport | null;
  sweep: SweepHeatmapReport | null;
  cascade: CascadeStrategyReport | null;
  diff: BacktestVsPaperDiffReport | null;
  ledger: LedgerAggregateReport | null;
}

function createInitialSnapshot(config: SimulatorConfig): DashboardSnapshot {
  return {
    connectionState: 'idle',
    lastError: '',
    endReason: '',
    elapsedSec: 0,
    remainingSec: config.durationMinutes * 60,
    lastPrice: null,
    bid: null,
    ask: null,
    bidQty: null,
    askQty: null,
    mid: null,
    spreadBps: null,
    zscore: null,
    rollingMean: null,
    warmupCount: 0,
    warmupRequired: WARMUP_TRADES_REQUIRED,
    realizedPnl: 0,
    unrealizedPnl: 0,
    totalPnl: 0,
    cash: config.paperBudget,
    markedEquity: config.paperBudget,
    position: null,
    lastSignal: 'Ready — click Start live paper trading above',
    trades: [],
    chartPoints: [],
    hft: {
      obi: null,
      obiL5: null,
      depthRatio: null,
      voi: null,
      riseRatio: null,
      microPrice: null,
      microSkewBps: null,
      tfi: null,
      ewmaVolBps: null,
      compositeAlpha: null,
      onlineMlProb: null,
      onlineSamples: 0,
      onlineOosIc: null,
      onlineIcLower95: null,
      alphaSignificant: false,
      mlProbability: null,
      decisionLatencyUs: null,
      signalsEvaluated: 0,
      cooldownSkips: 0,
      kyleLambda: null,
      kyleTStat: null,
      vpin: null,
      bookOfi: null,
      kalmanZ: null,
      evBps: null,
      roundTripCostBps: 2 * (config.feeBps + config.slippageBps),
      regimeLabel: 'mid_vol',
      harshGateStatus: config.harshEdgeGate
        ? 'Harsh QuantLab EV & Toxicity Gates Active'
        : 'Harsh gate bypassed (raw signals)',
      churnBlocks: 0,
      toxicityBlocks: 0,
      ofiLambda: null,
      ofiTStat: null,
      ofiR2: null,
      vpinP90: null,
      hawkesLambda: null,
      hawkesBranching: null,
      hawkesBurst: false,
      hmmQuietProb: null,
      ouHalfLife: null,
      ouAdfT: null,
      asReservationPrice: null,
      asOptimalHalfSpread: null,
      kellyFraction: null,
      circuitBreakerActive: false,
      queueAndOms: {
        feedLatencyMs: config.feedLatencyMs,
        orderLatencyMs: config.orderLatencyMs,
        activeBidOrder: null,
        activeAskOrder: null,
        ordersSubmitted: 0,
        makerFills: 0,
        takerFills: 0,
        latencyMisses: 0,
        riskBlocks: 0,
        lastRiskCheck: 'Ready · Pre-trade risk checks active',
      },
    },
    latency: {
      queueAvgMs: null,
      queueP50Ms: null,
      queueP95Ms: null,
      processAvgMs: null,
      processP50Ms: null,
      processP95Ms: null,
      eventAgeAvgMs: null,
      lastFeedMessageAgeMs: null,
      tradeUpdatesPerSec: 0,
      messagesReceived: 0,
      queueSize: 0,
      droppedCount: 0,
    },
  };
}

export default function App() {
  const initialParams = useMemo(() => {
    const params = new URLSearchParams(window.location.search);
    const modeParam = params.get('mode');
    const tabParam = params.get('tab');
    const autostart = params.get('autostart') === '1';
    const strategyMode: StrategyMode =
      modeParam === 's1_tsmom' ||
      modeParam === 'zscore' ||
      modeParam === 'hybrid' ||
      modeParam === 'hft' ||
      modeParam === 'mm' ||
      modeParam === 'vol_mom'
        ? modeParam
        : DEFAULT_CONFIG.strategyMode;
    const defaultTab: WorkspaceTab =
      tabParam === 'ml'
        ? 'ml'
        : tabParam === 'ledger'
          ? 'ledger'
          : tabParam === 'desk' || autostart
            ? 'desk'
            : 'verdicts';
    return {
      strategyMode,
      tab: defaultTab,
      autostart,
    };
  }, []);

  const [activeTab, setActiveTab] = useState<WorkspaceTab>(initialParams.tab);
  const [config, setConfig] = useState<SimulatorConfig>(() => ({
    ...DEFAULT_CONFIG,
    strategyMode: initialParams.strategyMode,
  }));
  const [isRunning, setIsRunning] = useState(false);
  const [mlReport, setMlReport] = useState<MlTrainingReport | null>(null);
  const [mlAutoStatus, setMlAutoStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [mlAutoProgress, setMlAutoProgress] = useState<{ pct: number; message: string }>({
    pct: 5,
    message: 'Starting automatic 10-year AI training...',
  });
  const [snapshot, setSnapshot] = useState<DashboardSnapshot>(() =>
    createInitialSnapshot({ ...DEFAULT_CONFIG, strategyMode: initialParams.strategyMode })
  );

  const [verdicts, setVerdicts] = useState<VerdictsApiPayload | null>(null);
  const [verdictsLoading, setVerdictsLoading] = useState(true);
  const [runningAudit, setRunningAudit] = useState(false);

  const feedRef = useRef<MarketFeedHandle | null>(null);
  const simRef = useRef<PaperSimulator | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const sessionTimingRef = useRef<{
    sessionId: string;
    startPerfMs: number;
    deadlinePerfMs: number;
    queueMs: number[];
    processMs: number[];
    eventAgeMs: number[];
    tradeArrivalsMs: number[];
    config: SimulatorConfig;
  } | null>(null);

  const validationError = useMemo(() => validateConfig(config), [config]);

  const fetchBackendVerdicts = useCallback(async () => {
    try {
      const res = await fetch('/api/verdicts');
      if (res.ok) {
        const data = (await res.json()) as VerdictsApiPayload;
        setVerdicts(data);
      }
    } catch {
      // ignore transient network errors
    } finally {
      setVerdictsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchBackendVerdicts();
  }, [fetchBackendVerdicts]);

  const handleRunAudit = useCallback(async () => {
    if (runningAudit) return;
    setRunningAudit(true);
    try {
      const res = await fetch('/api/run-audit', { method: 'POST' });
      if (res.ok) {
        const data = (await res.json()) as VerdictsApiPayload;
        setVerdicts(data);
      }
    } finally {
      setRunningAudit(false);
    }
  }, [runningAudit]);

  const handleResetHalt = useCallback(async (note: string) => {
    const res = await fetch('/api/ledger/reset-halt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ operatorNote: note }),
    });
    if (res.ok) {
      const data = (await res.json()) as { ledger: LedgerAggregateReport };
      setVerdicts((prev) => (prev ? { ...prev, ledger: data.ledger } : prev));
    }
  }, []);

  const persistSessionToLedger = useCallback(
    async (sessionId: string, runConfig: SimulatorConfig, sim: PaperSimulator, reason: string) => {
      try {
        const res = await fetch('/api/ledger/record', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            sessionId,
            strategyId: runConfig.strategyMode.toUpperCase(),
            symbol: 'BTCUSDT',
            initialCapital: runConfig.paperBudget,
            endingEquity: sim.equity(),
            realizedPnl: sim.realizedPnl,
            notes: reason,
            fills: sim.trades.map((t) => ({
              timestampMs: t.timestampMs,
              side: t.positionAction ?? t.side,
              qty: t.quantityBtc,
              price: t.price,
              feeUsd: 0,
              realizedPnlUsd: t.netPnlUsdt ?? 0,
              liquidity: t.liquidity ?? 'TAKER',
            })),
          }),
        });
        if (res.ok) {
          const data = (await res.json()) as { ledger: LedgerAggregateReport };
          setVerdicts((prev) => (prev ? { ...prev, ledger: data.ledger } : prev));
        }
      } catch {
        // non-fatal background ledger sync
      }
    },
    []
  );

  const stopSession = useCallback(
    (reason: string) => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }

      const feed = feedRef.current;
      const sim = simRef.current;
      const timing = sessionTimingRef.current;

      if (
        sim &&
        sim.position &&
        ((sim.position.side === 'long' && sim.bid) || (sim.position.side === 'short' && sim.ask))
      ) {
        sim.closePosition('session ended; paper position closed', Date.now());
      }

      let feedState = {
        connectionState: 'stopped' as ConnectionState,
        lastError: '',
        messagesReceived: 0,
        droppedCount: 0,
        queueSize: 0,
        lastMessagePerfMs: null as number | null,
      };

      if (feed) {
        feed.stop();
        feedState = feed.getState();
        feedRef.current = null;
      }

      if (sim && timing) {
        const nowPerf = performance.now();
        const elapsedSec = Math.max(0, Math.floor((nowPerf - timing.startPerfMs) / 1000));
        const remainingSec = Math.max(0, Math.ceil((timing.deadlinePerfMs - nowPerf) / 1000));

        setSnapshot({
          connectionState: 'stopped',
          lastError: feedState.lastError,
          endReason: reason,
          elapsedSec,
          remainingSec,
          lastPrice: sim.lastPrice,
          bid: sim.bid,
          ask: sim.ask,
          bidQty: sim.bidQty,
          askQty: sim.askQty,
          mid: sim.midPrice(),
          spreadBps: sim.spreadBps(),
          zscore: sim.zscore,
          rollingMean: sim.rollingMean,
          warmupCount: sim.prices.length,
          warmupRequired: WARMUP_TRADES_REQUIRED,
          realizedPnl: sim.realizedPnl,
          unrealizedPnl: sim.unrealizedPnl(),
          totalPnl: sim.totalPnl(),
          cash: sim.cash,
          markedEquity: sim.equity(),
          position: sim.position ? { ...sim.position } : null,
          lastSignal: sim.lastSignal,
          trades: [...sim.trades],
          chartPoints: [...sim.chartPoints],
          hft: sim.getHftMetrics(),
          latency: {
            queueAvgMs: meanOf(timing.queueMs),
            queueP50Ms: percentile(timing.queueMs, 0.5),
            queueP95Ms: percentile(timing.queueMs, 0.95),
            processAvgMs: meanOf(timing.processMs),
            processP50Ms: percentile(timing.processMs, 0.5),
            processP95Ms: percentile(timing.processMs, 0.95),
            eventAgeAvgMs: meanOf(timing.eventAgeMs),
            lastFeedMessageAgeMs:
              feedState.lastMessagePerfMs !== null
                ? Math.max(0, nowPerf - feedState.lastMessagePerfMs)
                : null,
            tradeUpdatesPerSec: 0,
            messagesReceived: feedState.messagesReceived,
            queueSize: feedState.queueSize,
            droppedCount: feedState.droppedCount,
          },
        });

        persistSessionToLedger(timing.sessionId, timing.config, sim, reason);
      }

      simRef.current = null;
      sessionTimingRef.current = null;
      setIsRunning(false);
    },
    [persistSessionToLedger]
  );

  const startSession = useCallback(
    (overrideConfig?: SimulatorConfig) => {
      const runConfig = { ...(overrideConfig ?? config) };
      if (validateConfig(runConfig)) return;
      if (feedRef.current) {
        feedRef.current.stop();
      }
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }

      const sim = new PaperSimulator(runConfig, mlReport?.model ?? null);
      const feed = createBinanceFeed(20000);

      const startPerfMs = performance.now();
      const deadlinePerfMs = startPerfMs + runConfig.durationMinutes * 60 * 1000;
      const sessionId = `desk-${Date.now()}`;

      simRef.current = sim;
      feedRef.current = feed;
      sessionTimingRef.current = {
        sessionId,
        startPerfMs,
        deadlinePerfMs,
        queueMs: [],
        processMs: [],
        eventAgeMs: [],
        tradeArrivalsMs: [],
        config: runConfig,
      };

      setIsRunning(true);
      feed.start();

      let lastRenderPerfMs = 0;

      const processAndMaybeRender = (forceRender = false) => {
        const currentFeed = feedRef.current;
        const currentSim = simRef.current;
        const timing = sessionTimingRef.current;
        if (!currentFeed || !currentSim || !timing) return;

        const nowPerf = performance.now();
        if (nowPerf >= timing.deadlinePerfMs) {
          stopSession('Session duration reached');
          return;
        }

        const events = currentFeed.drain(5000);
        for (let i = 0; i < events.length; i++) {
          const ev = events[i];
          const procStart = performance.now();
          const qDelay = Math.max(0, procStart - ev.receivedPerfMs);
          timing.queueMs.push(qDelay);
          if (timing.queueMs.length > 3000) timing.queueMs.shift();

          if (ev.type === 'book') {
            if (ev.data.b !== undefined && ev.data.a !== undefined) {
              currentSim.updateBook(
                ev.data.b,
                ev.data.a,
                ev.data.B,
                ev.data.A,
                ev.receivedWallMs
              );
            }
          } else if (ev.type === 'depth') {
            if (ev.data.bids && ev.data.asks) {
              currentSim.updateDepth(ev.data.bids, ev.data.asks);
            }
          } else if (ev.type === 'trade') {
            if (ev.data.p !== undefined) {
              const ts = ev.data.E !== undefined ? Number(ev.data.E) : ev.receivedWallMs;
              currentSim.onTrade(
                ev.data.p,
                Number.isFinite(ts) ? ts : ev.receivedWallMs,
                ev.data.q ?? 0.1,
                Boolean(ev.data.m)
              );
              timing.tradeArrivalsMs.push(procStart);
              if (timing.tradeArrivalsMs.length > 5000) timing.tradeArrivalsMs.shift();

              if (ev.data.E !== undefined) {
                const age = ev.receivedWallMs - Number(ev.data.E);
                if (Number.isFinite(age)) {
                  timing.eventAgeMs.push(age);
                  if (timing.eventAgeMs.length > 3000) timing.eventAgeMs.shift();
                }
              }
            }
          }

          const procElapsed = Math.max(0, performance.now() - procStart);
          timing.processMs.push(procElapsed);
          if (timing.processMs.length > 3000) timing.processMs.shift();
        }

        const totalPnl = currentSim.totalPnl();
        const stopReason = checkSessionStop(
          totalPnl,
          timing.config.targetProfit,
          timing.config.stopLoss
        );
        if (stopReason) {
          stopSession(stopReason);
          return;
        }

        if (!forceRender && nowPerf - lastRenderPerfMs < 250) {
          return;
        }
        lastRenderPerfMs = nowPerf;

        const oneSecAgo = nowPerf - 1000;
        while (timing.tradeArrivalsMs.length > 0 && timing.tradeArrivalsMs[0] < oneSecAgo) {
          timing.tradeArrivalsMs.shift();
        }

        const feedState = currentFeed.getState();
        const elapsedSec = Math.max(0, Math.floor((nowPerf - timing.startPerfMs) / 1000));
        const remainingSec = Math.max(0, Math.ceil((timing.deadlinePerfMs - nowPerf) / 1000));

        setSnapshot({
          connectionState: feedState.connectionState,
          lastError: feedState.lastError,
          endReason: '',
          elapsedSec,
          remainingSec,
          lastPrice: currentSim.lastPrice,
          bid: currentSim.bid,
          ask: currentSim.ask,
          bidQty: currentSim.bidQty,
          askQty: currentSim.askQty,
          mid: currentSim.midPrice(),
          spreadBps: currentSim.spreadBps(),
          zscore: currentSim.zscore,
          rollingMean: currentSim.rollingMean,
          warmupCount: currentSim.prices.length,
          warmupRequired: WARMUP_TRADES_REQUIRED,
          realizedPnl: currentSim.realizedPnl,
          unrealizedPnl: currentSim.unrealizedPnl(),
          totalPnl,
          cash: currentSim.cash,
          markedEquity: currentSim.equity(),
          position: currentSim.position ? { ...currentSim.position } : null,
          lastSignal: currentSim.lastSignal,
          trades: [...currentSim.trades],
          chartPoints: [...currentSim.chartPoints],
          hft: currentSim.getHftMetrics(),
          latency: {
            queueAvgMs: meanOf(timing.queueMs),
            queueP50Ms: percentile(timing.queueMs, 0.5),
            queueP95Ms: percentile(timing.queueMs, 0.95),
            processAvgMs: meanOf(timing.processMs),
            processP50Ms: percentile(timing.processMs, 0.5),
            processP95Ms: percentile(timing.processMs, 0.95),
            eventAgeAvgMs: meanOf(timing.eventAgeMs),
            lastFeedMessageAgeMs:
              feedState.lastMessagePerfMs !== null
                ? Math.max(0, nowPerf - feedState.lastMessagePerfMs)
                : null,
            tradeUpdatesPerSec: timing.tradeArrivalsMs.length,
            messagesReceived: feedState.messagesReceived,
            queueSize: feedState.queueSize,
            droppedCount: feedState.droppedCount,
          },
        });
      };

      processAndMaybeRender(true);
      timerRef.current = setInterval(() => processAndMaybeRender(false), 15);
    },
    [config, mlReport, stopSession]
  );

  useEffect(() => {
    let cancelled = false;
    setMlAutoStatus('loading');
    autoTrainBestTenYearModel({
      feeBps: config.feeBps,
      slippageBps: config.slippageBps,
      interval: '1d',
      onProgress: (pct, message) => {
        if (!cancelled) {
          setMlAutoProgress({ pct, message });
        }
      },
    })
      .then((report) => {
        if (cancelled) return;
        setMlReport(report);
        setMlAutoStatus('ready');
        if (simRef.current) {
          simRef.current.setTrainedModel(report.model);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setMlAutoStatus('error');
        setMlAutoProgress({
          pct: 0,
          message: err instanceof Error ? err.message : 'Auto-ML download failed',
        });
      });

    return () => {
      cancelled = true;
    };
    // Run automatic 10Y historical training once on startup
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (initialParams.autostart) {
      startSession();
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (feedRef.current) feedRef.current.stop();
    };
  }, [initialParams.autostart, startSession]);

  const handleSetSimpleParams = (
    amount: number,
    targetProfit: number,
    stopLossPositive: number
  ) => {
    setConfig((prev) => {
      const cleanLoss = Number.isFinite(stopLossPositive) ? Math.abs(stopLossPositive) : NaN;
      // F6 Single-position cap <= 20% of budget
      const cappedTradeSize = Number.isFinite(amount)
        ? Math.max(1, Number((amount * 0.20).toFixed(2)))
        : NaN;
      const next: SimulatorConfig = {
        ...prev,
        paperBudget: amount,
        tradeSize: cappedTradeSize,
        targetProfit,
        stopLoss: Number.isFinite(cleanLoss) ? -cleanLoss : NaN,
        perTradeTakeProfit: targetProfit,
        perTradeStopLoss: cleanLoss,
      };
      if (!isRunning && snapshot.connectionState === 'idle') {
        setSnapshot((s) => ({
          ...s,
          cash: Number.isFinite(amount) ? amount : s.cash,
          markedEquity: Number.isFinite(amount) ? amount : s.markedEquity,
        }));
      }
      return next;
    });
  };

  const handleChangeConfig = (key: keyof SimulatorConfig, value: number | boolean) => {
    setConfig((prev) => {
      const next = { ...prev, [key]: value };
      if (!isRunning && snapshot.connectionState === 'idle') {
        setSnapshot((s) => ({
          ...s,
          remainingSec: Number.isFinite(next.durationMinutes) ? next.durationMinutes * 60 : 600,
          cash: Number.isFinite(next.paperBudget) ? next.paperBudget : s.cash,
          markedEquity: Number.isFinite(next.paperBudget) ? next.paperBudget : s.markedEquity,
          hft: {
            ...s.hft,
            roundTripCostBps: 2 * (next.feeBps + next.slippageBps),
            harshGateStatus: next.harshEdgeGate
              ? 'Harsh QuantLab EV & Toxicity Gates Active'
              : 'Harsh gate bypassed (raw signals)',
          },
        }));
      }
      return next;
    });
  };

  const handleChangeStrategyMode = (mode: StrategyMode) => {
    setConfig((prev) => ({ ...prev, strategyMode: mode }));
  };

  const handleChangeDirectionMode = (directionMode: TradeDirectionMode) => {
    setConfig((prev) => ({ ...prev, directionMode }));
  };

  const handleResetDefaults = () => {
    if (isRunning) return;
    setConfig(DEFAULT_CONFIG);
    setSnapshot(createInitialSnapshot(DEFAULT_CONFIG));
  };

  const handleSelectTab = (tab: WorkspaceTab) => {
    setActiveTab(tab);
  };

  const handleModelTrained = (report: MlTrainingReport) => {
    setMlReport(report);
    if (simRef.current) {
      simRef.current.setTrainedModel(report.model);
    }
  };

  const handleDeployToHybrid = () => {
    if (isRunning) {
      stopSession('Switched to Experimental Hybrid');
    }
    setConfig((prev) => ({ ...prev, strategyMode: 'hybrid' }));
    setActiveTab('desk');
  };

  const showFeedErrorBanner =
    Boolean(snapshot.lastError) && snapshot.connectionState !== 'connected';

  const activeDatasetVersion =
    verdicts?.summary?.datasetVersion ?? verdicts?.intelligence?.datasetVersion ?? 'Not synced';

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 overflow-x-hidden">
      <TopBar
        activeTab={activeTab}
        isRunning={isRunning}
        onSelectTab={handleSelectTab}
        onStart={() => {
          setActiveTab('desk');
          startSession();
        }}
        onStop={() => stopSession('Stopped by user')}
        disabledStart={Boolean(validationError)}
      />

      <VerdictBanner
        summary={verdicts?.summary ?? null}
        ledger={verdicts?.ledger ?? null}
        loading={verdictsLoading}
        runningAudit={runningAudit}
        onRunAudit={handleRunAudit}
      />

      <main
        id="verdicts"
        className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 py-4 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div
            role="tablist"
            aria-label="Workspace view"
            className="inline-flex items-center p-1 bg-slate-200/70 rounded-lg"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'verdicts'}
              onClick={() => setActiveTab('verdicts')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'verdicts'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Verdicts &amp; Intelligence
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'desk'}
              onClick={() => setActiveTab('desk')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'desk'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Live Paper Desk
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'ledger'}
              onClick={() => setActiveTab('ledger')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'ledger'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Persistent Ledger ({verdicts?.ledger?.totalDecisions ?? 0})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'ml'}
              onClick={() => setActiveTab('ml')}
              className={`px-3.5 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'ml'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              10Y Auto-ML Lab
            </button>
          </div>

          <div className="text-xs text-slate-600 font-mono tabular-nums">
            {mlReport
              ? `10Y Model: ${mlReport.totalBars.toLocaleString()} ${mlReport.interval} bars · AUC ${mlReport.rocAuc.toFixed(3)}`
              : mlAutoStatus === 'loading'
                ? `Auto-ML: Training 10Y BTCUSDT baseline (${mlAutoProgress.pct}%)...`
                : 'Auto-ML: Baseline check ready'}
          </div>
        </div>

        {activeTab === 'verdicts' ? (
          <ReportsView
            summary={verdicts?.summary ?? null}
            auditBattery={verdicts?.auditBattery ?? null}
            s6={verdicts?.s6 ?? null}
            portfolio={verdicts?.portfolio ?? null}
            intelligence={verdicts?.intelligence ?? null}
            sweep={verdicts?.sweep ?? null}
            cascade={verdicts?.cascade ?? null}
            onRunAudit={handleRunAudit}
            runningAudit={runningAudit}
          />
        ) : activeTab === 'ledger' ? (
          <LedgerView
            ledger={verdicts?.ledger ?? null}
            diff={verdicts?.diff ?? null}
            onResetHalt={handleResetHalt}
          />
        ) : activeTab === 'ml' ? (
          <MlLabView
            feeBps={config.feeBps}
            slippageBps={config.slippageBps}
            trainedReport={mlReport}
            isAutoTraining={mlAutoStatus === 'loading'}
            autoProgress={mlAutoProgress}
            isDeployedToHybrid={config.strategyMode === 'hybrid' && Boolean(mlReport)}
            onModelTrained={(rep) => {
              setMlAutoStatus('ready');
              handleModelTrained(rep);
            }}
            onDeployToHybrid={handleDeployToHybrid}
          />
        ) : (
          <>
            <PersonalSetupBar
              config={config}
              isRunning={isRunning}
              validationError={validationError}
              mlReport={mlReport}
              mlAutoStatus={mlAutoStatus}
              mlAutoProgress={mlAutoProgress}
              onSetSimpleParams={handleSetSimpleParams}
              onChangeConfig={handleChangeConfig}
              onChangeStrategyMode={handleChangeStrategyMode}
              onChangeDirectionMode={handleChangeDirectionMode}
              onOpenMlLab={() => setActiveTab('ml')}
              onResetDefaults={handleResetDefaults}
              onStartLive={() => startSession()}
              onStop={() => stopSession('Stopped by user')}
            />

            {showFeedErrorBanner ? (
              <div
                role="status"
                className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3"
              >
                <div className="text-xs text-amber-900">
                  <span className="font-semibold">Live stream notice:</span> {snapshot.lastError}
                </div>
                <button
                  type="button"
                  onClick={() => startSession()}
                  className="px-3 py-1.5 text-xs font-semibold text-amber-950 bg-white border border-amber-300 hover:bg-amber-100 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Retry live connection
                </button>
              </div>
            ) : null}

            <ProfitSummaryCard
              snapshot={snapshot}
              config={config}
              ledger={verdicts?.ledger ?? null}
            />

            <LiveCharts
              points={snapshot.chartPoints}
              strategyMode={config.strategyMode}
              entryZ={config.entryZ}
              exitZ={config.exitZ}
              hftEntryAlpha={config.hftEntryAlpha}
              hftExitAlpha={config.hftExitAlpha}
            />

            <ExecutionsTable trades={snapshot.trades} />

            <TelemetryPanel snapshot={snapshot} strategyMode={config.strategyMode} />

            <StrategyGuide />
          </>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-3 px-4 sm:px-6 text-xs text-slate-500">
        <div className="max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-2 font-mono tabular-nums">
          <span>Dataset Version: {activeDatasetVersion}</span>
          <span>Paper-only system · USD · No real orders or broker credentials</span>
        </div>
      </footer>
    </div>
  );
}
