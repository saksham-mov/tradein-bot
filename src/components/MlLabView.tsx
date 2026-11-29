import { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Lock, Play, ShieldAlert } from 'lucide-react';
import {
  evaluateFrozenHoldoutOnce,
  fetchTenYearKlines,
  getCachedBarsForReport,
  trainAndEvaluateModel,
} from '../engine/mlPipeline';
import type {
  BacktestEquityPoint,
  MlInterval,
  MlModelType,
  MlTrainingReport,
} from '../engine/types';

interface MlLabViewProps {
  feeBps: number;
  slippageBps: number;
  trainedReport: MlTrainingReport | null;
  isAutoTraining?: boolean;
  autoProgress?: { pct: number; message: string };
  isDeployedToHybrid: boolean;
  onModelTrained: (report: MlTrainingReport) => void;
  onDeployToHybrid: () => void;
}

function drawEquityCanvas(canvas: HTMLCanvasElement, curve: BacktestEquityPoint[]) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);
  const width = rect.width;
  const height = rect.height;
  ctx.clearRect(0, 0, width, height);

  if (curve.length < 2) {
    ctx.restore();
    return;
  }

  const padLeft = 52;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 22;
  const plotW = Math.max(10, width - padLeft - padRight);
  const plotH = Math.max(10, height - padTop - padBottom);

  let minV = Infinity;
  let maxV = -Infinity;
  for (const pt of curve) {
    if (pt.strategyEquity < minV) minV = pt.strategyEquity;
    if (pt.strategyEquity > maxV) maxV = pt.strategyEquity;
    if (pt.buyHoldEquity < minV) minV = pt.buyHoldEquity;
    if (pt.buyHoldEquity > maxV) maxV = pt.buyHoldEquity;
  }
  const span = Math.max(maxV - minV, 1);
  minV -= span * 0.08;
  maxV += span * 0.08;

  const toX = (i: number) => padLeft + (i / Math.max(1, curve.length - 1)) * plotW;
  const toY = (v: number) => padTop + ((maxV - v) / (maxV - minV)) * plotH;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#64748b';
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const val = maxV - frac * (maxV - minV);
    const y = padTop + frac * plotH;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(0), padLeft - 8, y);
  }

  // Buy & Hold line
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  for (let i = 0; i < curve.length; i++) {
    const x = toX(i);
    const y = toY(curve[i].buyHoldEquity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Strategy equity area
  ctx.fillStyle = 'rgba(22, 163, 74, 0.07)';
  ctx.beginPath();
  for (let i = 0; i < curve.length; i++) {
    const x = toX(i);
    const y = toY(curve[i].strategyEquity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.lineTo(toX(curve.length - 1), padTop + plotH);
  ctx.lineTo(toX(0), padTop + plotH);
  ctx.closePath();
  ctx.fill();

  // Strategy equity line
  ctx.strokeStyle = '#16a34a';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < curve.length; i++) {
    const x = toX(i);
    const y = toY(curve[i].strategyEquity);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.restore();
}

export function MlLabView({
  feeBps,
  slippageBps,
  trainedReport,
  isAutoTraining = false,
  autoProgress,
  isDeployedToHybrid,
  onModelTrained,
  onDeployToHybrid,
}: MlLabViewProps) {
  const [modelType, setModelType] = useState<MlModelType>('random_forest');
  const [interval, setInterval] = useState<MlInterval>('1d');
  const [horizonBars, setHorizonBars] = useState<number>(1);
  const [entryThreshold, setEntryThreshold] = useState<number>(0.53);
  const [exitThreshold, setExitThreshold] = useState<number>(0.47);
  const [isTraining, setIsTraining] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressText, setProgressText] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (trainedReport) {
      setModelType(trainedReport.modelType);
      setInterval(trainedReport.interval);
    }
    if (canvasRef.current && trainedReport) {
      drawEquityCanvas(canvasRef.current, trainedReport.equityCurve);
    }
  }, [trainedReport]);

  useEffect(() => {
    const onResize = () => {
      if (canvasRef.current && trainedReport) {
        drawEquityCanvas(canvasRef.current, trainedReport.equityCurve);
      }
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [trainedReport]);

  const handleTrain = async () => {
    if (isTraining) return;
    setIsTraining(true);
    setErrorMsg('');
    setProgressPct(5);
    setProgressText(`Downloading up to 10 years of BTCUSDT ${interval} candles...`);

    try {
      const { bars, dataSource } = await fetchTenYearKlines(interval, (pct, msg) => {
        setProgressPct(pct);
        setProgressText(msg);
      });

      setProgressPct(82);
      setProgressText('Computing 12 causal features and fitting model on 70% train split...');

      // Allow UI paint before synchronous matrix training
      await new Promise((r) => setTimeout(r, 20));

      const report = trainAndEvaluateModel(bars, {
        modelType,
        interval,
        horizonBars,
        entryThreshold,
        exitThreshold,
        feeBps,
        slippageBps,
        dataSource,
      });

      setProgressPct(100);
      setProgressText('Training & purged QuantLab 8-gate evaluation complete.');
      onModelTrained(report);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to train 10-year model.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleUnlockHoldout = async () => {
    if (!trainedReport || trainedReport.quantlab?.holdoutResult) return;
    setErrorMsg('');
    try {
      let bars = getCachedBarsForReport(trainedReport);
      if (!bars) {
        const fetched = await fetchTenYearKlines(trainedReport.interval);
        bars = fetched.bars;
      }
      const holdoutResult = evaluateFrozenHoldoutOnce(bars, trainedReport, {
        entryThreshold,
        exitThreshold,
        feeBps,
        slippageBps,
      });
      onModelTrained({
        ...trainedReport,
        quantlab: trainedReport.quantlab
          ? { ...trainedReport.quantlab, holdoutResult }
          : undefined,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Holdout evaluation failed.');
    }
  };

  const activeBusy = isTraining || isAutoTraining;
  const shownProgressPct = isTraining ? progressPct : isAutoTraining ? (autoProgress?.pct ?? 10) : progressPct;
  const shownProgressText = isTraining
    ? progressText
    : isAutoTraining
      ? (autoProgress?.message ?? 'Auto-training 10-year AI model...')
      : progressText;

  return (
    <div className="space-y-4">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h1 className="text-base font-semibold text-slate-900">
              10-Year Historical BTCUSDT Machine Learning Lab (Bidirectional Auto-Trained)
            </h1>
            <p className="text-xs text-slate-600 mt-0.5 max-w-3xl">
              Automatically downloads up to 10 years of real BTCUSDT history (from 2017 Binance
              inception), evaluates Random Forest, Boosted Stumps, and Logistic models on both Long
              and Short setups, and auto-deploys the top validation performer.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            {trainedReport ? (
              <button
                type="button"
                onClick={onDeployToHybrid}
                className={`inline-flex items-center gap-1.5 px-4 py-2 min-h-[40px] text-xs font-semibold rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isDeployedToHybrid
                    ? 'bg-emerald-50 text-emerald-800 border border-emerald-300'
                    : 'bg-white text-slate-900 border border-slate-300 hover:bg-slate-50'
                }`}
              >
                <CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />
                {isDeployedToHybrid ? 'Active in Hybrid Engine' : 'Use in Hybrid Engine'}
              </button>
            ) : null}

            <button
              type="button"
              onClick={handleTrain}
              disabled={activeBusy}
              className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:bg-slate-400 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
              {activeBusy ? 'Training 10Y model...' : 'Re-train 10Y model manually'}
            </button>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="ml-model-type" className="text-xs font-medium text-slate-700">
              Model architecture
            </label>
            <select
              id="ml-model-type"
              value={modelType}
              disabled={activeBusy}
              onChange={(e) => setModelType(e.target.value as MlModelType)}
              className="h-9 px-2.5 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            >
              <option value="boosted_stumps">Boosted Decision Stumps (24)</option>
              <option value="random_forest">Random Forest (20 Trees)</option>
              <option value="logistic">L2 Logistic Regression</option>
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="ml-interval" className="text-xs font-medium text-slate-700">
              10-year bar interval
            </label>
            <select
              id="ml-interval"
              value={interval}
              disabled={activeBusy}
              onChange={(e) => setInterval(e.target.value as MlInterval)}
              className="h-9 px-2.5 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            >
              <option value="1d">1d (~3,390 bars)</option>
              <option value="4h">4h (~20,300 bars)</option>
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="ml-horizon" className="text-xs font-medium text-slate-700">
              Prediction horizon
            </label>
            <select
              id="ml-horizon"
              value={horizonBars}
              disabled={isTraining}
              onChange={(e) => setHorizonBars(Number(e.target.value))}
              className="h-9 px-2.5 text-xs text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            >
              <option value={1}>1 bar forward</option>
              <option value={3}>3 bars forward</option>
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="ml-entry-thresh" className="text-xs font-medium text-slate-700">
              Backtest entry P(up)
            </label>
            <input
              id="ml-entry-thresh"
              type="number"
              min={0.5}
              max={0.8}
              step={0.01}
              value={entryThreshold}
              disabled={isTraining}
              onChange={(e) => setEntryThreshold(parseFloat(e.target.value) || 0.53)}
              className="h-9 px-2.5 text-xs font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="ml-exit-thresh" className="text-xs font-medium text-slate-700">
              Backtest exit P(up)
            </label>
            <input
              id="ml-exit-thresh"
              type="number"
              min={0.2}
              max={0.52}
              step={0.01}
              value={exitThreshold}
              disabled={isTraining}
              onChange={(e) => setExitThreshold(parseFloat(e.target.value) || 0.47)}
              className="h-9 px-2.5 text-xs font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900"
            />
          </div>
        </div>

        {activeBusy || shownProgressText ? (
          <div className="mt-4 pt-3 border-t border-slate-100">
            <div className="flex items-center justify-between text-xs text-slate-600 mb-1.5">
              <span>{shownProgressText}</span>
              <span className="font-mono tabular-nums">{shownProgressPct}%</span>
            </div>
            <div className="w-full h-1.5 bg-slate-100 rounded-sm overflow-hidden">
              <div
                className="h-full bg-slate-900 transition-all duration-200"
                style={{ width: `${shownProgressPct}%` }}
              />
            </div>
          </div>
        ) : null}

        {errorMsg ? (
          <div
            role="alert"
            className="mt-3 p-3 text-xs font-medium text-red-700 bg-red-50 border border-red-200 rounded-md"
          >
            {errorMsg}
          </div>
        ) : null}
      </div>

      {!trainedReport ? (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center">
          <h2 className="text-sm font-semibold text-slate-900">
            {isAutoTraining ? 'Auto-training 10-year AI model...' : 'Preparing 10-year AI model'}
          </h2>
          <p className="mt-1.5 text-xs text-slate-600 max-w-xl mx-auto leading-relaxed">
            The system automatically downloads up to 10 years of real BTCUSDT history and selects
            the highest-scoring model for your live paper trading engine.
          </p>
        </div>
      ) : (
        <>
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
            <span>
              Source:{' '}
              <strong className="text-slate-900">Binance Public 10Y Historical API</strong>{' '}
              · {trainedReport.totalBars.toLocaleString()} {trainedReport.interval} bars (
              {trainedReport.trainStartIso} to {trainedReport.testEndIso})
            </span>
            <span className="font-mono tabular-nums">
              Split: {trainedReport.trainSamples} train · {trainedReport.valSamples} val ·{' '}
              {trainedReport.testSamples} OOS test
            </span>
          </div>

          <section
            aria-label="Out-of-sample ML evaluation metrics"
            className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
          >
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">Out-of-sample ROC AUC</div>
              <div
                data-testid="ml-roc-auc"
                className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900"
              >
                {trainedReport.rocAuc.toFixed(3)}
              </div>
              <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                Accuracy {trainedReport.accuracy.toFixed(1)}% · Prec{' '}
                {trainedReport.precision.toFixed(1)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">OOS backtest return</div>
              <div
                data-testid="ml-backtest-return"
                className={`mt-1 text-2xl font-semibold font-mono tabular-nums ${
                  trainedReport.backtestReturnPct >= 0 ? 'text-emerald-700' : 'text-red-600'
                }`}
              >
                {trainedReport.backtestReturnPct >= 0 ? '+' : ''}
                {trainedReport.backtestReturnPct.toFixed(2)}%
              </div>
              <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                Buy &amp; Hold {trainedReport.buyHoldReturnPct >= 0 ? '+' : ''}
                {trainedReport.buyHoldReturnPct.toFixed(2)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">Annualized Sharpe</div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {trainedReport.sharpeRatio.toFixed(2)}
              </div>
              <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                Max drawdown -{trainedReport.maxDrawdownPct.toFixed(2)}%
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs font-medium text-slate-500">OOS closed trades (L &amp; S)</div>
              <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {trainedReport.tradeCount}
              </div>
              <div className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                {trainedReport.longTrades}L / {trainedReport.shortTrades}S · Win{' '}
                {trainedReport.winRatePct.toFixed(1)}% · PF {trainedReport.profitFactor.toFixed(2)}
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
            <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Out-of-sample Long + Short equity curve (final 15% unseen split)
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Bidirectional Long &amp; Short · Indexed to 100 on {trainedReport.testStartIso} ·{' '}
                    {feeBps} bps fee &amp; {slippageBps} bps slippage
                  </p>
                </div>
                <div className="flex items-center gap-3 text-xs text-slate-600">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" aria-hidden="true" />
                    ML Strategy
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-0.5 bg-slate-400 inline-block" aria-hidden="true" />
                    Buy &amp; Hold
                  </span>
                </div>
              </div>
              <div className="h-[240px] mt-3">
                <canvas
                  ref={canvasRef}
                  data-testid="ml-equity-canvas"
                  className="w-full h-full block"
                />
              </div>
            </div>

            <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-4">
              <div className="pb-3 border-b border-slate-100">
                <h2 className="text-sm font-semibold text-slate-900">
                  Feature importances (12 causal features)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Normalized contribution from{' '}
                  {trainedReport.modelType === 'boosted_stumps'
                    ? 'AdaBoost stumps'
                    : trainedReport.modelType === 'random_forest'
                      ? 'Random Forest Gini reduction'
                      : 'L2 logistic weights'}
                </p>
              </div>
              <div className="mt-3 space-y-2">
                {trainedReport.featureImportances.slice(0, 8).map((feat) => (
                  <div key={feat.name} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-700 font-medium">{feat.label}</span>
                      <span className="font-mono tabular-nums text-slate-500">
                        {(feat.importance * 100).toFixed(0)}% · {feat.direction}
                      </span>
                    </div>
                    <div className="w-full h-1.5 bg-slate-100 rounded-sm overflow-hidden">
                      <div
                        className="h-full bg-slate-800"
                        style={{ width: `${Math.max(4, Math.round(feat.importance * 100))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {trainedReport.quantlab ? (
            <section
              aria-label="QuantLab harsh statistical validation and 8-gate audit"
              data-testid="quantlab-gates-section"
              className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-slate-200">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-sm font-semibold text-slate-900">
                      QuantLab Harsh Edge Validation (Purged CV + Isotonic Calibration)
                    </h2>
                    <span
                      data-testid="quantlab-verdict-badge"
                      className={`px-2 py-0.5 text-[11px] font-semibold font-mono rounded ${
                        trainedReport.quantlab.verdict === 'PROMISING RESEARCH RESULT'
                          ? 'bg-emerald-50 text-emerald-800 border border-emerald-300'
                          : 'bg-amber-50 text-amber-900 border border-amber-300'
                      }`}
                    >
                      {trainedReport.quantlab.verdict} ({trainedReport.quantlab.nGatesPassed}/
                      {trainedReport.quantlab.nGatesTotal} gates)
                    </span>
                    <span
                      data-testid="quantlab-evidence-badge"
                      className="px-2 py-0.5 text-[11px] font-semibold font-mono rounded bg-slate-100 text-slate-800 border border-slate-300"
                    >
                      Evidence {trainedReport.quantlab.evidenceLevel ?? 'L1'}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600 mt-1">
                    Evaluates {trainedReport.quantlab.trialsCounted} model/threshold trials with
                    Newey-West HAC, Benjamini-Hochberg FDR (m={trainedReport.quantlab.familySize}),
                    Deflated Sharpe, CSCV PBO, Diebold-Mariano Brier forecast tests vs all baselines
                    {trainedReport.quantlab.bootstrapSharpeCi
                      ? `, and Moving-Block Bootstrap 95% Sharpe CI [${trainedReport.quantlab.bootstrapSharpeCi[0].toFixed(2)}, ${trainedReport.quantlab.bootstrapSharpeCi[1].toFixed(2)}]`
                      : ''}.
                  </p>
                </div>

                <button
                  type="button"
                  onClick={handleUnlockHoldout}
                  disabled={Boolean(trainedReport.quantlab.holdoutResult) || trainedReport.quantlab.holdoutLockedBars === 0}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-slate-800 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 border border-slate-300 rounded-md transition-colors cursor-pointer shrink-0"
                >
                  <Lock className="w-3.5 h-3.5" aria-hidden="true" />
                  {trainedReport.quantlab.holdoutResult
                    ? 'Frozen 3M Holdout Evaluated (Single-Shot Used)'
                    : `Evaluate Frozen 3M Holdout (${trainedReport.quantlab.holdoutLockedBars} bars)`}
                </button>
              </div>

              {trainedReport.quantlab.negativeRegimes.length > 0 ? (
                <div className="flex items-start gap-2.5 p-3 bg-amber-50 border border-amber-200 rounded-md text-xs text-amber-950">
                  <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-amber-700" aria-hidden="true" />
                  <div>
                    <strong>Negative-IC Volatility Regime Detected:</strong>{' '}
                    <span className="font-mono">
                      low={trainedReport.quantlab.icByRegime.low_vol.toFixed(3)} · mid=
                      {trainedReport.quantlab.icByRegime.mid_vol.toFixed(3)} · high=
                      {trainedReport.quantlab.icByRegime.high_vol.toFixed(3)}
                    </span>
                    . Live Harsh Gate automatically suppresses borderline entries in{' '}
                    <span className="font-mono">{trainedReport.quantlab.negativeRegimes.join(', ')}</span>.
                  </div>
                </div>
              ) : null}

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {trainedReport.quantlab.gates.map((g) => (
                  <div
                    key={g.id}
                    className={`p-3 rounded-md border text-xs ${
                      g.pass
                        ? 'bg-emerald-50/40 border-emerald-200'
                        : 'bg-slate-50 border-slate-200'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-slate-900">
                        {g.id} · {g.label}
                      </span>
                      <span
                        className={`font-mono font-bold ${
                          g.pass ? 'text-emerald-700' : 'text-red-600'
                        }`}
                      >
                        {g.pass ? 'PASS' : 'FAIL'}
                      </span>
                    </div>
                    <div className="mt-1 font-mono tabular-nums text-[11px] text-slate-600">
                      {g.summary}
                    </div>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 pt-2">
                <div className="border border-slate-200 rounded-md overflow-hidden">
                  <div className="bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-800 border-b border-slate-200">
                    Transaction Cost Stress Test (0.5x to 3.0x Real Fees + Slippage)
                  </div>
                  <table className="w-full text-xs">
                    <thead className="bg-white border-b border-slate-100 text-slate-500">
                      <tr>
                        <th className="py-2 px-3 text-left font-medium">Cost tier</th>
                        <th className="py-2 px-3 text-right font-medium">Return</th>
                        <th className="py-2 px-3 text-right font-medium">Sharpe</th>
                        <th className="py-2 px-3 text-right font-medium">Trades</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {trainedReport.quantlab.costSensitivity.map((row) => (
                        <tr key={row.multiplier}>
                          <td className="py-1.5 px-3 text-slate-800">{row.multiplier.toFixed(1)}x</td>
                          <td
                            className={`py-1.5 px-3 text-right font-medium ${
                              row.returnPct >= 0 ? 'text-emerald-700' : 'text-red-600'
                            }`}
                          >
                            {row.returnPct >= 0 ? '+' : ''}
                            {row.returnPct.toFixed(2)}%
                          </td>
                          <td className="py-1.5 px-3 text-right text-slate-700">
                            {row.sharpe.toFixed(2)}
                          </td>
                          <td className="py-1.5 px-3 text-right text-slate-600">{row.nTrades}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="border border-slate-200 rounded-md p-3.5 text-xs space-y-2 bg-slate-50/50">
                  <div className="font-semibold text-slate-800">
                    Frozen 3-Month Holdout Audit ({trainedReport.quantlab.holdoutLockedBars} bars reserved)
                  </div>
                  {trainedReport.quantlab.holdoutResult ? (
                    <div
                      data-testid="holdout-eval-result"
                      className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono tabular-nums pt-1"
                    >
                      <div>
                        <span className="text-slate-500 block">Window</span>
                        <strong className="text-slate-900">
                          {trainedReport.quantlab.holdoutResult.startIso} →{' '}
                          {trainedReport.quantlab.holdoutResult.endIso}
                        </strong>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Holdout AUC</span>
                        <strong className="text-slate-900">
                          {trainedReport.quantlab.holdoutResult.rocAuc.toFixed(3)}
                        </strong>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Strategy / B&amp;H</span>
                        <strong
                          className={
                            trainedReport.quantlab.holdoutResult.returnPct >= 0
                              ? 'text-emerald-700'
                              : 'text-red-600'
                          }
                        >
                          {trainedReport.quantlab.holdoutResult.returnPct >= 0 ? '+' : ''}
                          {trainedReport.quantlab.holdoutResult.returnPct.toFixed(2)}% /{' '}
                          {trainedReport.quantlab.holdoutResult.buyHoldPct >= 0 ? '+' : ''}
                          {trainedReport.quantlab.holdoutResult.buyHoldPct.toFixed(2)}%
                        </strong>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Holdout Sharpe</span>
                        <strong className="text-slate-900">
                          {trainedReport.quantlab.holdoutResult.sharpe.toFixed(2)}
                        </strong>
                      </div>
                      <div>
                        <span className="text-slate-500 block">Closed trades</span>
                        <strong className="text-slate-900">
                          {trainedReport.quantlab.holdoutResult.nTrades}
                        </strong>
                      </div>
                    </div>
                  ) : (
                    <p className="text-slate-600 leading-relaxed">
                      The final 3 months of real BTCUSDT candles were locked away before feature
                      standardization, model fitting, and isotonic calibration. Click{' '}
                      <strong>Evaluate Frozen 3M Holdout</strong> above only when ready for a
                      one-time honest out-of-sample check.
                    </p>
                  )}
                </div>
              </div>
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
