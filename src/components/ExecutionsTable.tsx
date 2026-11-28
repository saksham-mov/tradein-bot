import { useState } from 'react';
import { Download } from 'lucide-react';
import { simplifyTradeReason } from '../engine/paperSimulator';
import type { TradeExecution } from '../engine/types';

interface ExecutionsTableProps {
  trades: TradeExecution[];
}

type SideFilter = 'all' | 'long' | 'short';

function formatActionLabel(trade: TradeExecution): { label: string; isBullishSide: boolean } {
  if (trade.positionAction === 'OPEN_LONG') return { label: 'Opened Long (Buy)', isBullishSide: true };
  if (trade.positionAction === 'CLOSE_LONG') return { label: 'Closed Long (Sell)', isBullishSide: false };
  if (trade.positionAction === 'OPEN_SHORT') return { label: 'Opened Short (Sell)', isBullishSide: false };
  if (trade.positionAction === 'CLOSE_SHORT') return { label: 'Covered Short (Buy)', isBullishSide: true };
  const isBuy = trade.side.startsWith('BUY');
  return { label: isBuy ? 'Bought BTC' : 'Sold BTC', isBullishSide: isBuy };
}

export function ExecutionsTable({ trades }: ExecutionsTableProps) {
  const [filter, setFilter] = useState<SideFilter>('all');

  const filtered = trades.filter((t) => {
    if (filter === 'long') {
      return t.positionAction
        ? t.positionAction === 'OPEN_LONG' || t.positionAction === 'CLOSE_LONG'
        : t.side.startsWith('BUY');
    }
    if (filter === 'short') {
      return t.positionAction
        ? t.positionAction === 'OPEN_SHORT' || t.positionAction === 'CLOSE_SHORT'
        : t.side.startsWith('SELL');
    }
    return true;
  });

  const displayRows = [...filtered].reverse().slice(0, 50);

  const handleDownloadCsv = () => {
    if (trades.length === 0) return;
    const headers = [
      'time_utc',
      'action',
      'execution_type',
      'btc_price',
      'amount_usdt',
      'profit_loss_usdt',
      'summary',
    ];
    const lines = [
      headers.join(','),
      ...trades.map((t) => {
        const { label } = formatActionLabel(t);
        return [
          t.timeUtc,
          label,
          t.liquidity ?? 'TAKER',
          t.price.toFixed(2),
          (t.notionalUsdt ?? t.price * t.quantityBtc).toFixed(2),
          t.netPnlUsdt === null ? '' : t.netPnlUsdt.toFixed(4),
          `"${simplifyTradeReason(t.reason, t.side, t.positionAction).replace(/"/g, '""')}"`,
        ].join(',');
      }),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `my-btc-paper-trades-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      id="executions"
      aria-label="Simplified trading logs"
      className="bg-white border border-slate-200 rounded-lg overflow-hidden"
    >
      <div className="p-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Trading logs</h2>
          <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
            Showing {displayRows.length} of {filtered.length} trades
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Filter trading logs by direction"
            className="inline-flex items-center p-1 bg-slate-100 rounded-lg"
          >
            <button
              type="button"
              onClick={() => setFilter('all')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filter === 'all'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              All ({trades.length})
            </button>
            <button
              type="button"
              onClick={() => setFilter('long')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filter === 'long'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Longs
            </button>
            <button
              type="button"
              onClick={() => setFilter('short')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                filter === 'short'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Shorts
            </button>
          </div>

          <button
            type="button"
            onClick={handleDownloadCsv}
            disabled={trades.length === 0}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Download CSV
          </button>
        </div>
      </div>

      {displayRows.length === 0 ? (
        <div className="p-8 text-center text-sm text-slate-500">
          {trades.length === 0
            ? 'No trades yet. Click "Start live paper trading" above to stream live Binance BTCUSDT Long & Short paper trades.'
            : 'No trades match the selected filter.'}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-600">
                <th className="py-2.5 px-4 whitespace-nowrap">Time (UTC)</th>
                <th className="py-2.5 px-4 whitespace-nowrap">Action</th>
                <th className="py-2.5 px-4 whitespace-nowrap">Fill</th>
                <th className="py-2.5 px-4 text-right whitespace-nowrap">BTC Price</th>
                <th className="py-2.5 px-4 text-right whitespace-nowrap">Amount</th>
                <th className="py-2.5 px-4 text-right whitespace-nowrap">Money Made</th>
                <th className="py-2.5 px-4">Summary</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {displayRows.map((trade) => {
                const { label, isBullishSide } = formatActionLabel(trade);
                const usdValue = trade.notionalUsdt ?? trade.price * trade.quantityBtc;
                const pnlClass =
                  trade.netPnlUsdt === null
                    ? 'text-slate-400'
                    : trade.netPnlUsdt >= 0
                      ? 'text-emerald-700 font-semibold'
                      : 'text-red-600 font-semibold';
                const fillText = trade.liquidity
                  ? `${trade.liquidity === 'MAKER' ? 'Maker' : 'Taker'}${trade.latencyMs !== undefined ? ` · ${trade.latencyMs}ms` : ''}`
                  : 'Taker';
                return (
                  <tr key={trade.id} className="hover:bg-slate-50/80 transition-colors">
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-600 whitespace-nowrap">
                      {trade.timeUtc}
                    </td>
                    <td
                      className={`py-2.5 px-4 font-semibold whitespace-nowrap ${
                        isBullishSide ? 'text-emerald-700' : 'text-red-600'
                      }`}
                    >
                      {label}
                    </td>
                    <td className="py-2.5 px-4 font-mono tabular-nums text-slate-600 whitespace-nowrap">
                      {fillText}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900 whitespace-nowrap">
                      $
                      {trade.price.toLocaleString('en-US', {
                        minimumFractionDigits: 2,
                        maximumFractionDigits: 2,
                      })}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      ${usdValue.toFixed(2)}
                    </td>
                    <td
                      className={`py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap ${pnlClass}`}
                    >
                      {trade.netPnlUsdt === null
                        ? 'Open'
                        : `${trade.netPnlUsdt >= 0 ? '+' : '-'}$${Math.abs(trade.netPnlUsdt).toFixed(2)}`}
                    </td>
                    <td className="py-2.5 px-4 text-slate-700 min-w-[180px]">
                      {simplifyTradeReason(trade.reason, trade.side, trade.positionAction)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
