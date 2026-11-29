import { RefreshCw } from 'lucide-react';
import type { LedgerAggregateReport, SummaryVerdictsArtifact } from '../quant/types';

interface VerdictBannerProps {
  summary: SummaryVerdictsArtifact | null;
  ledger: LedgerAggregateReport | null;
  loading: boolean;
  runningAudit: boolean;
  onRunAudit: () => void;
}

export function VerdictBanner({
  summary,
  ledger,
  loading,
  runningAudit,
  onRunAudit,
}: VerdictBannerProps) {
  const verdict = summary?.headlineVerdict ?? 'LOADING AUDIT...';
  const isPromising = summary?.headlineVerdict === 'PROMISING RESEARCH RESULT';
  const forwardDays = ledger?.forwardDaysElapsed ?? summary?.forwardDaysLogged ?? 0;
  const requiredDays = ledger?.l4RequiredDays ?? summary?.l4RequiredDays ?? 14;
  const l4Met = ledger?.l4Met ?? summary?.l4Met ?? false;

  return (
    <section
      aria-label="Authoritative backend research verdict"
      data-testid="authoritative-verdict-bar"
      className={`border-b ${
        isPromising
          ? 'bg-emerald-50/70 border-emerald-200 text-emerald-950'
          : 'bg-amber-50/90 border-amber-200 text-amber-950'
      }`}
    >
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="font-bold tracking-tight uppercase">
            {loading ? 'Loading Backend Audit...' : `Authoritative Verdict: ${verdict}`}
          </span>
          {summary ? (
            <>
              <span aria-hidden="true" className="text-slate-400">
                |
              </span>
              <span className="font-mono tabular-nums">
                Tier: <strong>{summary.highestEvidenceLevel}</strong>
              </span>
              <span aria-hidden="true" className="text-slate-400">
                |
              </span>
              <span className="font-mono tabular-nums">
                DSR Trials N=<strong>{summary.honestTotalTrialsN}</strong>
              </span>
              <span aria-hidden="true" className="text-slate-400">
                |
              </span>
              <span className="font-mono tabular-nums">
                L4 Forward Paper:{' '}
                <strong>
                  {forwardDays}/{requiredDays}d ({l4Met ? 'MET' : 'NOT MET'})
                </strong>
              </span>
              <span aria-hidden="true" className="text-slate-400">
                |
              </span>
              <span className="text-slate-700">
                Default: <strong>{summary.defaultStrategyId} Daily TSMOM ({summary.defaultStrategyStatus})</strong>
              </span>
              {summary.datasetVersion ? (
                <>
                  <span aria-hidden="true" className="text-slate-400">
                    |
                  </span>
                  <span className="font-mono tabular-nums text-slate-700">
                    Dataset: <strong>{summary.datasetVersion}</strong>
                  </span>
                </>
              ) : null}
            </>
          ) : null}
          {ledger?.drawdownHaltActive ? (
            <span className="font-mono font-bold text-red-700">
              · -10% DRAWDOWN HALT ACTIVE (Manual Reset Required)
            </span>
          ) : ledger?.dailyLossHaltActive ? (
            <span className="font-mono font-bold text-amber-800">
              · -2% DAILY LOSS HALT ACTIVE
            </span>
          ) : null}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onRunAudit}
            disabled={runningAudit}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-semibold text-slate-900 bg-white border border-slate-300 hover:bg-slate-100 disabled:opacity-50 rounded transition-colors cursor-pointer whitespace-nowrap"
          >
            <RefreshCw className={`w-3 h-3 ${runningAudit ? 'animate-spin' : ''}`} aria-hidden="true" />
            {runningAudit ? 'Running Audit...' : 'Refresh Phase A–C Audit'}
          </button>
        </div>
      </div>
    </section>
  );
}
