import { Play, Square } from 'lucide-react';

export type WorkspaceTab = 'verdicts' | 'desk' | 'ledger' | 'ml';

interface TopBarProps {
  activeTab: WorkspaceTab;
  isRunning: boolean;
  onSelectTab: (tab: WorkspaceTab) => void;
  onStart: () => void;
  onStop: () => void;
  disabledStart?: boolean;
}

export function TopBar({
  activeTab,
  isRunning,
  onSelectTab,
  onStart,
  onStop,
  disabledStart,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-20 bg-white/95 backdrop-blur-sm border-b border-slate-200">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
        <a
          href="#verdicts"
          onClick={(e) => {
            e.preventDefault();
            onSelectTab('verdicts');
          }}
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900 rounded"
        >
          QuantLab X
        </a>

        <nav
          aria-label="Primary navigation"
          className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600"
        >
          <button
            type="button"
            onClick={() => onSelectTab('verdicts')}
            className={`hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 py-1 cursor-pointer ${
              activeTab === 'verdicts' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Verdicts
          </button>
          <button
            type="button"
            onClick={() => onSelectTab('desk')}
            className={`hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 py-1 cursor-pointer ${
              activeTab === 'desk' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Paper Desk
          </button>
          <button
            type="button"
            onClick={() => onSelectTab('ledger')}
            className={`hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 py-1 cursor-pointer ${
              activeTab === 'ledger' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            Ledger
          </button>
          <button
            type="button"
            onClick={() => onSelectTab('ml')}
            className={`hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 py-1 cursor-pointer ${
              activeTab === 'ml' ? 'text-slate-900 font-semibold underline' : ''
            }`}
          >
            10Y Auto-ML
          </button>
        </nav>

        <div className="flex items-center shrink-0">
          {isRunning ? (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] text-sm font-semibold text-white bg-red-600 hover:bg-red-700 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-red-600 focus-visible:ring-offset-2"
            >
              <Square className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
              Stop trading
            </button>
          ) : (
            <button
              type="button"
              onClick={onStart}
              disabled={disabledStart}
              className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:bg-slate-400 disabled:cursor-not-allowed rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-slate-900 focus-visible:ring-offset-2"
            >
              <Play className="w-3.5 h-3.5 fill-current" aria-hidden="true" />
              Start live trading
            </button>
          )}
        </div>
      </div>
    </header>
  );
}

