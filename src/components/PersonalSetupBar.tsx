import { useState } from 'react';
import { ChevronDown, ChevronUp, Play, RotateCcw, Square } from 'lucide-react';
import type {
  MlTrainingReport,
  SimulatorConfig,
  StrategyMode,
  TradeDirectionMode,
} from '../engine/types';

interface PersonalSetupBarProps {
  config: SimulatorConfig;
  isRunning: boolean;
  validationError: string | null;
  mlReport: MlTrainingReport | null;
  mlAutoStatus: 'loading' | 'ready' | 'error';
  mlAutoProgress: { pct: number; message: string };
  onSetSimpleParams: (amount: number, targetProfit: number, stopLossPositive: number) => void;
  onChangeConfig: (key: keyof SimulatorConfig, value: number | boolean) => void;
  onChangeStrategyMode: (mode: StrategyMode) => void;
  onChangeDirectionMode: (direction: TradeDirectionMode) => void;
  onOpenMlLab: () => void;
  onResetDefaults: () => void;
  onStartLive: () => void;
  onStop: () => void;
}

const PRESET_AMOUNTS = [50, 100, 500, 1000];

const DIRECTION_OPTIONS: { value: TradeDirectionMode; label: string }[] = [
  { value: 'both', label: 'Both (Buy & Sell)' },
  { value: 'long', label: 'Long only' },
  { value: 'short', label: 'Short only' },
];

export function PersonalSetupBar({
  config,
  isRunning,
  validationError,
  mlReport,
  mlAutoStatus,
  mlAutoProgress,
  onSetSimpleParams,
  onChangeConfig,
  onChangeStrategyMode,
  onChangeDirectionMode,
  onOpenMlLab,
  onResetDefaults,
  onStartLive,
  onStop,
}: PersonalSetupBarProps) {
  const [showAdvanced, setShowAdvanced] = useState(false);

  const tradingAmount = config.paperBudget;
  const targetProfit = config.targetProfit;
  const stopLossAmount = Math.abs(config.stopLoss);

  const isExperimentalMode = config.strategyMode !== 's1_tsmom';

  const engineLabel =
    config.strategyMode === 's1_tsmom'
      ? 'S1 Daily Vol-Targeted TSMOM (20% Cap · Default)'
      : config.strategyMode === 'mm'
        ? 'Experimental Sim-Only: Market Maker (Negative EV)'
        : config.strategyMode === 'vol_mom'
          ? 'Experimental Sim-Only: Tick Vol-Momentum (Negative EV)'
          : config.strategyMode === 'hft'
            ? 'Experimental Sim-Only: Microstructure L2 Alpha (Negative EV)'
            : config.strategyMode === 'hybrid'
              ? 'Experimental Sim-Only: Auto 10Y AI Hybrid (Negative EV)'
              : 'Experimental Sim-Only: OU-Gated Z-Score Reversion (Negative EV)';

  return (
    <section
      aria-label="Personal paper trading setup"
      className="bg-white border border-slate-200 rounded-lg p-5"
    >
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 flex-1">
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="my-trading-amount" className="text-xs font-semibold text-slate-800">
                My trading amount ($)
              </label>
              <div className="flex items-center gap-1">
                {PRESET_AMOUNTS.map((amt) => (
                  <button
                    key={amt}
                    type="button"
                    disabled={isRunning}
                    onClick={() => onSetSimpleParams(amt, targetProfit, stopLossAmount)}
                    className={`px-1.5 py-0.5 text-[11px] font-mono tabular-nums rounded border transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                      tradingAmount === amt
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                    }`}
                  >
                    ${amt}
                  </button>
                ))}
              </div>
            </div>
            <input
              id="my-trading-amount"
              type="number"
              min={5}
              max={10000}
              step={10}
              disabled={isRunning}
              value={Number.isFinite(tradingAmount) ? tradingAmount : ''}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                onSetSimpleParams(Number.isNaN(v) ? NaN : v, targetProfit, stopLossAmount);
              }}
              className="h-10 px-3 text-sm font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900 disabled:bg-slate-100 disabled:text-slate-500"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="my-target-profit" className="text-xs font-semibold text-slate-800">
              Target profit ($+)
            </label>
            <input
              id="my-target-profit"
              type="number"
              min={0.25}
              max={10000}
              step={0.5}
              disabled={isRunning}
              value={Number.isFinite(targetProfit) ? targetProfit : ''}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                onSetSimpleParams(tradingAmount, Number.isNaN(v) ? NaN : v, stopLossAmount);
              }}
              className="h-10 px-3 text-sm font-mono tabular-nums text-emerald-700 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900 disabled:bg-slate-100 disabled:text-slate-500"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="my-stop-loss" className="text-xs font-semibold text-slate-800">
              Stop loss ($-)
            </label>
            <input
              id="my-stop-loss"
              type="number"
              min={0.25}
              max={10000}
              step={0.5}
              disabled={isRunning}
              value={Number.isFinite(stopLossAmount) ? stopLossAmount : ''}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                onSetSimpleParams(tradingAmount, targetProfit, Number.isNaN(v) ? NaN : Math.abs(v));
              }}
              className="h-10 px-3 text-sm font-mono tabular-nums text-red-600 bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-slate-900 disabled:bg-slate-100 disabled:text-slate-500"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          {isRunning ? (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex items-center justify-center gap-2 px-5 h-10 text-sm font-semibold text-white bg-red-600 hover:bg-red-700 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
              Stop trading
            </button>
          ) : (
            <button
              type="button"
              onClick={onStartLive}
              disabled={Boolean(validationError)}
              className="inline-flex items-center justify-center gap-2 px-5 h-10 text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:bg-slate-400 disabled:cursor-not-allowed rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
              Start live paper trading
            </button>
          )}
        </div>
      </div>

      {validationError ? (
        <div
          role="alert"
          className="mt-3 p-2.5 text-xs font-medium text-red-700 bg-red-50 border border-red-200 rounded-md"
        >
          {validationError}
        </div>
      ) : null}

      <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span>
            Engine: <strong className="text-slate-900">{engineLabel}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums">
            Sim delay: {config.feedLatencyMs}ms feed + {config.orderLatencyMs}ms order
          </span>
          <span aria-hidden="true">·</span>
          <span>Live Binance BTCUSDT (paper only)</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Trading direction"
            className="inline-flex items-center p-0.5 bg-slate-100 rounded-md"
          >
            {DIRECTION_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                disabled={isRunning}
                onClick={() => onChangeDirectionMode(opt.value)}
                className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                  config.directionMode === opt.value
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onResetDefaults}
            disabled={isRunning}
            className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 rounded hover:bg-slate-100 disabled:opacity-40 cursor-pointer whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3 h-3" aria-hidden="true" />
            Reset
          </button>
          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            aria-expanded={showAdvanced}
            aria-controls="advanced-engine-drawer"
            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            Advanced settings
            {showAdvanced ? (
              <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {isExperimentalMode ? (
        <div
          role="note"
          data-testid="experimental-strategy-warning"
          className="mt-3 p-2.5 text-xs font-medium text-amber-950 bg-amber-50 border border-amber-200 rounded-md"
        >
          <strong>Experimental — Negative EV Under Retail Fees:</strong> Tick-level mean reversion, L2 microstructure, and market-making lose structurally at 10 bps taker / 1 bp maker + ~110 ms internet latency. Switch to <strong>S1 Daily Vol-Targeted TSMOM (20% Cap)</strong> for realistic paper simulation.
        </div>
      ) : null}

      {showAdvanced ? (
        <div
          id="advanced-engine-drawer"
          className="mt-4 pt-4 border-t border-slate-200 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-7 gap-3 text-xs"
        >
          <div className="col-span-2 sm:col-span-1 flex flex-col gap-1">
            <label htmlFor="adv-strategy-mode" className="font-medium text-slate-700">
              Strategy engine
            </label>
            <select
              id="adv-strategy-mode"
              value={config.strategyMode}
              disabled={isRunning}
              onChange={(e) => onChangeStrategyMode(e.target.value as StrategyMode)}
              className="h-9 px-2 text-xs text-slate-900 bg-white border border-slate-300 rounded-md"
            >
              <option value="s1_tsmom">S1 Daily Vol-Targeted TSMOM (20% Cap)</option>
              <optgroup label="Experimental Sim-Only (Negative EV Under Retail Fees)">
                <option value="hybrid">Auto 10Y AI + Microstructure Hybrid</option>
                <option value="vol_mom">Tick Vol-Targeted Momentum</option>
                <option value="mm">Avellaneda-Stoikov MM (Queue + Latency)</option>
                <option value="hft">Microstructure L2 Alpha</option>
                <option value="zscore">OU-Gated Z-Score Reversion</option>
              </optgroup>
            </select>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-trade-size" className="font-medium text-slate-700">
              Per-trade size ($)
            </label>
            <input
              id="adv-trade-size"
              type="number"
              min={1}
              max={10000}
              disabled={isRunning}
              value={Number.isFinite(config.tradeSize) ? config.tradeSize : ''}
              onChange={(e) => onChangeConfig('tradeSize', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-duration" className="font-medium text-slate-700">
              Max minutes
            </label>
            <input
              id="adv-duration"
              type="number"
              min={1}
              max={60}
              disabled={isRunning}
              value={Number.isFinite(config.durationMinutes) ? config.durationMinutes : ''}
              onChange={(e) => onChangeConfig('durationMinutes', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-feed-latency" className="font-medium text-slate-700">
              Feed latency (ms)
            </label>
            <input
              id="adv-feed-latency"
              type="number"
              min={0}
              max={2000}
              step={5}
              disabled={isRunning}
              value={Number.isFinite(config.feedLatencyMs) ? config.feedLatencyMs : ''}
              onChange={(e) => onChangeConfig('feedLatencyMs', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-order-latency" className="font-medium text-slate-700">
              Order latency (ms)
            </label>
            <input
              id="adv-order-latency"
              type="number"
              min={0}
              max={2000}
              step={5}
              disabled={isRunning}
              value={Number.isFinite(config.orderLatencyMs) ? config.orderLatencyMs : ''}
              onChange={(e) => onChangeConfig('orderLatencyMs', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-fee-bps" className="font-medium text-slate-700">
              Fee / side (bps)
            </label>
            <input
              id="adv-fee-bps"
              type="number"
              min={0}
              max={100}
              step={0.5}
              disabled={isRunning}
              value={Number.isFinite(config.feeBps) ? config.feeBps : ''}
              onChange={(e) => onChangeConfig('feeBps', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-slippage-bps" className="font-medium text-slate-700">
              Slippage (bps)
            </label>
            <input
              id="adv-slippage-bps"
              type="number"
              min={0}
              max={100}
              step={0.5}
              disabled={isRunning}
              value={Number.isFinite(config.slippageBps) ? config.slippageBps : ''}
              onChange={(e) => onChangeConfig('slippageBps', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-min-hold" className="font-medium text-slate-700">
              Min hold (sec)
            </label>
            <input
              id="adv-min-hold"
              type="number"
              min={0}
              max={300}
              step={1}
              disabled={isRunning}
              value={Number.isFinite(config.minHoldMs) ? Math.round(config.minHoldMs / 1000) : ''}
              onChange={(e) => onChangeConfig('minHoldMs', (parseFloat(e.target.value) || 0) * 1000)}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-max-tpm" className="font-medium text-slate-700">
              Max entries / min
            </label>
            <input
              id="adv-max-tpm"
              type="number"
              min={1}
              max={120}
              step={1}
              disabled={isRunning}
              value={Number.isFinite(config.maxTradesPerMin) ? config.maxTradesPerMin : ''}
              onChange={(e) => onChangeConfig('maxTradesPerMin', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="adv-vpin-cap" className="font-medium text-slate-700">
              VPIN toxicity cap
            </label>
            <input
              id="adv-vpin-cap"
              type="number"
              min={0.2}
              max={1.0}
              step={0.05}
              disabled={isRunning}
              value={Number.isFinite(config.vpinToxicityCap) ? config.vpinToxicityCap : ''}
              onChange={(e) => onChangeConfig('vpinToxicityCap', parseFloat(e.target.value))}
              className="h-9 px-2.5 font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="col-span-2 sm:col-span-2 lg:col-span-4 flex items-center justify-between gap-3 px-3 py-2 bg-slate-50 border border-slate-200 rounded-md">
            <div>
              <label htmlFor="adv-harsh-gate" className="font-semibold text-slate-900 cursor-pointer">
                Harsh QuantLab EV &amp; Anti-Churn Gate
              </label>
              <div className="text-[11px] text-slate-600">
                Requires empirical EV &gt; cost, enforces min-hold &amp; blocks toxic VPIN / negative-IC regimes
              </div>
            </div>
            <input
              id="adv-harsh-gate"
              type="checkbox"
              checked={config.harshEdgeGate}
              disabled={isRunning}
              onChange={(e) => onChangeConfig('harshEdgeGate', e.target.checked)}
              className="w-4 h-4 accent-slate-900 cursor-pointer"
            />
          </div>

          <div className="col-span-2 sm:col-span-2 lg:col-span-3 flex items-center justify-between gap-3 px-3 py-2 bg-slate-50 border border-slate-200 rounded-md">
            <div>
              <label htmlFor="adv-pessimistic-maker" className="font-semibold text-slate-900 cursor-pointer">
                Pessimistic Maker (F5 +40% Haircut)
              </label>
              <div className="text-[11px] text-slate-600">
                Exact FIFO queue + 40% adverse-selection probability haircut
              </div>
            </div>
            <input
              id="adv-pessimistic-maker"
              type="checkbox"
              checked={Boolean(config.pessimisticMakerMode)}
              disabled={isRunning}
              onChange={(e) => onChangeConfig('pessimisticMakerMode', e.target.checked)}
              className="w-4 h-4 accent-slate-900 cursor-pointer"
            />
          </div>

          {config.strategyMode === 'hybrid' && !mlReport ? (
            <div className="col-span-2 sm:col-span-3 lg:col-span-7 flex items-center justify-between gap-2 p-2.5 bg-slate-50 border border-slate-200 rounded-md text-slate-700">
              <span>
                {mlAutoStatus === 'loading'
                  ? `Automatically downloading & training 10Y BTCUSDT AI model (${mlAutoProgress.pct}%)... Live quant signals run automatically meanwhile.`
                  : '10Y AI model status: open 10Y AI Model tab to inspect or re-run.'}
              </span>
              <button
                type="button"
                onClick={onOpenMlLab}
                className="px-3 py-1 font-semibold bg-white border border-slate-300 rounded hover:bg-slate-100 cursor-pointer shrink-0"
              >
                View 10Y AI Model
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
