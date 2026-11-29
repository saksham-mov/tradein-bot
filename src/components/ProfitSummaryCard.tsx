import type { ConnectionState, DashboardSnapshot, SimulatorConfig } from '../engine/types';
import type { LedgerAggregateReport } from '../quant/types';

interface ProfitSummaryCardProps {
  snapshot: DashboardSnapshot;
  config: SimulatorConfig;
  ledger?: LedgerAggregateReport | null;
}

function fmtUsd(val: number | null, signed = false): string {
  if (val === null) return '—';
  const sign = signed && val > 0 ? '+' : signed && val < 0 ? '-' : '';
  const absStr = Math.abs(val).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return `${sign}$${absStr}`;
}

function getStatusDisplay(state: ConnectionState): { text: string; dotClass: string } {
  switch (state) {
    case 'connecting':
      return { text: 'Connecting', dotClass: 'bg-amber-500' };
    case 'connected':
      return { text: 'Live', dotClass: 'bg-emerald-600' };
    case 'stale':
      return { text: 'Data stale', dotClass: 'bg-amber-500' };
    case 'reconnecting':
      return { text: 'Reconnecting', dotClass: 'bg-amber-500' };
    case 'stopped':
      return { text: 'Stopped', dotClass: 'bg-slate-400' };
    default:
      return { text: 'Ready', dotClass: 'bg-slate-400' };
  }
}

export function ProfitSummaryCard({ snapshot, config, ledger }: ProfitSummaryCardProps) {
  const startAmount = config.paperBudget;
  const pnl = snapshot.totalPnl;
  const returnPct = startAmount > 0 ? (pnl / startAmount) * 100 : 0;
  const target = config.targetProfit;
  const stop = Math.abs(config.stopLoss);

  const pnlColor =
    pnl > 0.0005 ? 'text-emerald-700' : pnl < -0.0005 ? 'text-red-600' : 'text-slate-900';

  const progressRatio =
    pnl >= 0
      ? Math.min(1, pnl / Math.max(0.01, target))
      : Math.min(1, Math.abs(pnl) / Math.max(0.01, stop));

  const closedTradesCount = snapshot.trades.filter((t) => t.netPnlUsdt !== null).length;
  const status = getStatusDisplay(snapshot.connectionState);

  const positionText = snapshot.position
    ? snapshot.position.side === 'long'
      ? `Holding LONG @ $${snapshot.position.entryPrice.toFixed(0)} · ${snapshot.elapsedSec}s`
      : `Holding SHORT @ $${snapshot.position.entryPrice.toFixed(0)} · ${snapshot.elapsedSec}s`
    : `Flat (scanning L&S) · ${snapshot.elapsedSec}s elapsed`;

  return (
    <section
      aria-label="My paper profit and balance summary"
      className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
    >
      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <div className="text-xs font-medium text-slate-500">
          Session Sample P&amp;L (one sample — not a result)
        </div>
        <div className="mt-1.5 flex items-baseline gap-2">
          <span
            data-testid="kpi-total-pnl"
            className={`text-2xl font-bold font-mono tabular-nums ${pnlColor}`}
          >
            {pnl >= 0 ? '+' : '-'}${Math.abs(pnl).toFixed(2)}
          </span>
          <span className={`text-xs font-mono tabular-nums font-semibold ${pnlColor}`}>
            ({returnPct >= 0 ? '+' : ''}
            {returnPct.toFixed(2)}%)
          </span>
        </div>
        <div className="mt-2 text-xs font-mono tabular-nums text-slate-600">
          Closed {snapshot.realizedPnl >= 0 ? '+' : '-'}${Math.abs(snapshot.realizedPnl).toFixed(2)} · Open{' '}
          {snapshot.unrealizedPnl >= 0 ? '+' : '-'}${Math.abs(snapshot.unrealizedPnl).toFixed(2)}
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <div className="text-xs font-medium text-slate-500">Session Cash &amp; SQLite Aggregate</div>
        <div
          data-testid="kpi-marked-equity"
          className="mt-1.5 text-2xl font-bold font-mono tabular-nums text-slate-900"
        >
          {fmtUsd(snapshot.markedEquity)}
        </div>
        <div className="mt-2 text-xs font-mono tabular-nums text-slate-600">
          {ledger
            ? `Ledger $${ledger.markedEquityUsd.toFixed(2)} · L4 ${ledger.forwardDaysElapsed}/${ledger.l4RequiredDays}d`
            : `Started with ${fmtUsd(startAmount)} · Cash ${fmtUsd(snapshot.cash)}`}
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-500">Target &amp; stop goal</span>
            <span className="font-mono tabular-nums text-slate-700">
              {closedTradesCount} closed {closedTradesCount === 1 ? 'trade' : 'trades'}
            </span>
          </div>
          <div className="mt-2 flex items-center justify-between text-xs font-mono tabular-nums">
            <span className="text-red-600">Stop -${stop.toFixed(2)}</span>
            <span className="text-emerald-700">Target +${target.toFixed(2)}</span>
          </div>
          <div className="mt-1.5 h-2 bg-slate-100 rounded-full overflow-hidden">
            <div
              className={`h-full transition-all duration-200 ${
                pnl >= 0 ? 'bg-emerald-600' : 'bg-red-600'
              }`}
              style={{ width: `${Math.max(3, Math.round(progressRatio * 100))}%` }}
            />
          </div>
        </div>
        <div className="mt-2 text-xs text-slate-600 truncate">
          {snapshot.endReason || snapshot.lastSignal}
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-slate-500">Live BTC price</span>
          <span
            data-testid="session-status-strip"
            className="inline-flex items-center gap-1.5 font-medium text-slate-700"
          >
            <span className={`w-2 h-2 rounded-full inline-block ${status.dotClass}`} aria-hidden="true" />
            <span>{status.text}</span>
          </span>
        </div>
        <div
          data-testid="kpi-last-price"
          className="mt-1.5 text-2xl font-bold font-mono tabular-nums text-slate-900"
        >
          {fmtUsd(snapshot.lastPrice)}
        </div>
        <div className="mt-2 text-xs font-mono tabular-nums text-slate-600 truncate">
          {positionText}
        </div>
      </div>
    </section>
  );
}
