import { useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import type { DashboardSnapshot, StrategyMode } from '../engine/types';

interface TelemetryPanelProps {
  snapshot: DashboardSnapshot;
  strategyMode: StrategyMode;
}

function fmtMs(val: number | null): string {
  if (val === null) return '—';
  return `${val.toFixed(3)} ms`;
}

function fmtMsPair(a: number | null, b: number | null): string {
  if (a === null || b === null) return '— / —';
  return `${a.toFixed(2)} / ${b.toFixed(2)} ms`;
}

function fmtSigned(val: number | null, decimals = 3, suffix = ''): string {
  if (val === null) return '—';
  return `${val >= 0 ? '+' : ''}${val.toFixed(decimals)}${suffix}`;
}

export function TelemetryPanel({ snapshot, strategyMode }: TelemetryPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const { latency, hft } = snapshot;
  const qo = hft.queueAndOms;
  const totalSimLatency = qo.feedLatencyMs + qo.orderLatencyMs;

  const fmtQuote = (ord: typeof qo.activeBidOrder) => {
    if (!ord) return 'None resting';
    return `$${ord.price.toFixed(1)} · Q ${ord.queueAheadQty.toFixed(2)} BTC (${ord.status === 'PENDING_SUBMIT' ? 'in-flight' : `${ord.fillProbabilityPct}%`})`;
  };

  return (
    <section
      aria-label="System, Queue, and ML-HFT technical details"
      className="bg-white border border-slate-200 rounded-lg px-4 py-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs text-slate-600 flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="font-semibold text-slate-900">
            System, Queue &amp; ML-HFT telemetry
          </span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums">
            {latency.tradeUpdatesPerSec} trades/s · {hft.signalsEvaluated} ticks · Sim{' '}
            {totalSimLatency}ms · Maker/Taker {qo.makerFills}/{qo.takerFills} ·{' '}
            {hft.onlineMlProb !== null
              ? `Online HFT P(up) ${(hft.onlineMlProb * 100).toFixed(1)}%`
              : 'idle'}
          </span>
        </div>

        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          aria-controls="system-telemetry-details"
          className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer"
        >
          {expanded ? 'Hide details' : 'Show details'}
          {expanded ? (
            <ChevronUp className="w-3.5 h-3.5" aria-hidden="true" />
          ) : (
            <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
          )}
        </button>
      </div>

      {expanded ? (
        <div id="system-telemetry-details" className="mt-4 pt-3 border-t border-slate-200 space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 gap-x-4 gap-y-3 text-xs">
            <div>
              <div className="text-slate-500">L5 OBI (weighted)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtSigned(hft.obiL5 ?? hft.obi, 3)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">L5 Depth ratio</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtSigned(hft.depthRatio, 3)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">VOI (queue flow)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtSigned(hft.voi, 3)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Rise ratio</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtSigned(hft.riseRatio, 3)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Online HFT P(up)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {hft.onlineMlProb !== null
                  ? `${(hft.onlineMlProb * 100).toFixed(1)}% (${hft.onlineSamples})`
                  : '—'}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Micro-price skew</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtSigned(hft.microSkewBps, 3, ' bps')}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Trade flow imbalance</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtSigned(hft.tfi, 3)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">EWMA tick vol</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {hft.ewmaVolBps !== null ? `${hft.ewmaVolBps.toFixed(2)} bps` : '—'}
              </div>
            </div>
            <div>
              <div className="text-slate-500">10Y AI P(up)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {hft.mlProbability !== null ? `${(hft.mlProbability * 100).toFixed(1)}%` : 'Auto-loading...'}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Strategy mode</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {strategyMode.toUpperCase()}
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-slate-100 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-x-4 gap-y-3 text-xs">
            <div>
              <div className="text-slate-500">Sim wire latency (Feed / Order)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {qo.feedLatencyMs} ms / {qo.orderLatencyMs} ms
              </div>
            </div>
            <div>
              <div className="text-slate-500">Bid quote (FIFO queue)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 truncate">
                {fmtQuote(qo.activeBidOrder)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Ask quote (FIFO queue)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 truncate">
                {fmtQuote(qo.activeAskOrder)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">OMS fills / Latency misses</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {qo.makerFills}M + {qo.takerFills}T / {qo.latencyMisses} miss
              </div>
            </div>
            <div>
              <div className="text-slate-500">Pre-trade risk ({qo.riskBlocks} blocked)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 truncate">
                {qo.lastRiskCheck}
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-4 gap-x-4 gap-y-3 text-xs">
            <div>
              <div className="text-slate-500">JS queue delay (avg)</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtMs(latency.queueAvgMs)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">JS queue p50 / p95</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {fmtMsPair(latency.queueP50Ms, latency.queueP95Ms)}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Engine decision</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {hft.decisionLatencyUs !== null ? `${hft.decisionLatencyUs.toFixed(0)} µs` : '—'}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Queue depth / dropped</div>
              <div className="mt-0.5 font-mono tabular-nums font-medium text-slate-900 whitespace-nowrap">
                {latency.queueSize} / {latency.droppedCount}
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
}
