import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { createServer as createViteServer } from 'vite';
import { PersistentLedger } from './src/quant/ledger';
import { runFullQuantPipeline } from './scripts/runQuantPipeline';

const PORT = 3000;
const ROOT_DIR = process.cwd();
const RESULTS_DIR = path.join(ROOT_DIR, 'results');
const DB_PATH = path.join(ROOT_DIR, 'data_store', 'paper_trader.sqlite');

function readJsonIfExists<T>(filePath: string): T | null {
  try {
    if (!fs.existsSync(filePath)) return null;
    return JSON.parse(fs.readFileSync(filePath, 'utf8')) as T;
  } catch {
    return null;
  }
}

function getAllAuthoritativeReports() {
  return {
    summary: readJsonIfExists(path.join(RESULTS_DIR, 'summary_verdicts.json')),
    auditBattery: readJsonIfExists(path.join(RESULTS_DIR, 'audit_battery.json')),
    s1: readJsonIfExists(path.join(RESULTS_DIR, 's1_tsmom.json')),
    s2: readJsonIfExists(path.join(RESULTS_DIR, 's2_xsmom.json')),
    s3: readJsonIfExists(path.join(RESULTS_DIR, 's3_metalabel.json')),
    s4: readJsonIfExists(path.join(RESULTS_DIR, 's4_pairs.json')),
    s5: readJsonIfExists(path.join(RESULTS_DIR, 's5_carry.json')),
    s6: readJsonIfExists(path.join(RESULTS_DIR, 's6_mm_research.json')),
    portfolio: readJsonIfExists(path.join(RESULTS_DIR, 'portfolio_combined.json')),
    intelligence: readJsonIfExists(path.join(RESULTS_DIR, 'intelligence_report.json')),
    sweep: readJsonIfExists(path.join(RESULTS_DIR, 'sweep_report.json')),
    cascade: readJsonIfExists(path.join(RESULTS_DIR, 'cascade_detector.json')),
    diff: readJsonIfExists(path.join(RESULTS_DIR, 'paper_backtest_diff.json')),
  };
}

let auditRunningPromise: Promise<unknown> | null = null;

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  // Authoritative single source of truth from results/*.json
  app.get('/api/verdicts', (_req, res) => {
    const reports = getAllAuthoritativeReports();
    const ledger = new PersistentLedger(DB_PATH);
    try {
      const ledgerSummary = ledger.getAggregateReport();
      res.json({
        ready: Boolean(reports.summary),
        ...reports,
        ledger: ledgerSummary,
      });
    } finally {
      ledger.close();
    }
  });

  app.get('/api/ledger', (_req, res) => {
    const ledger = new PersistentLedger(DB_PATH);
    try {
      res.json(ledger.getAggregateReport());
    } finally {
      ledger.close();
    }
  });

  app.post('/api/ledger/record', (req, res) => {
    const body = req.body as Record<string, unknown> | undefined;
    if (
      !body ||
      typeof body.sessionId !== 'string' ||
      typeof body.strategyId !== 'string' ||
      typeof body.symbol !== 'string' ||
      typeof body.initialCapital !== 'number' ||
      typeof body.endingEquity !== 'number' ||
      typeof body.realizedPnl !== 'number' ||
      !Array.isArray(body.fills)
    ) {
      res.status(400).json({ error: 'Invalid session payload' });
      return;
    }

    const sanitizedFills = body.fills
      .slice(0, 500)
      .filter((f): f is Record<string, unknown> => Boolean(f) && typeof f === 'object')
      .map((f) => ({
        timestampMs: Number.isFinite(Number(f.timestampMs)) ? Number(f.timestampMs) : Date.now(),
        side: typeof f.side === 'string' ? f.side.slice(0, 32) : 'UNKNOWN',
        qty: Number.isFinite(Number(f.qty)) ? Number(f.qty) : 0,
        price: Number.isFinite(Number(f.price)) ? Number(f.price) : 0,
        feeUsd: Number.isFinite(Number(f.feeUsd)) ? Number(f.feeUsd) : 0,
        realizedPnlUsd: Number.isFinite(Number(f.realizedPnlUsd)) ? Number(f.realizedPnlUsd) : 0,
        liquidity: (f.liquidity === 'MAKER' ? 'MAKER' : 'TAKER') as 'MAKER' | 'TAKER',
      }));

    const ledger = new PersistentLedger(DB_PATH);
    try {
      const out = ledger.recordLiveDeskSession({
        sessionId: body.sessionId.slice(0, 80),
        strategyId: body.strategyId.slice(0, 32),
        symbol: body.symbol.slice(0, 24),
        initialCapital: Number.isFinite(body.initialCapital) ? body.initialCapital : 100,
        endingEquity: Number.isFinite(body.endingEquity) ? body.endingEquity : 100,
        realizedPnl: Number.isFinite(body.realizedPnl) ? body.realizedPnl : 0,
        tradesCount: sanitizedFills.length,
        notes: typeof body.notes === 'string' ? body.notes.slice(0, 240) : 'Live paper session',
        fills: sanitizedFills,
      });
      res.json({ ok: true, duplicate: out.duplicate, ledger: ledger.getAggregateReport() });
    } finally {
      ledger.close();
    }
  });

  app.post('/api/ledger/reset-halt', (req, res) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const note =
      typeof body.operatorNote === 'string' && body.operatorNote.trim().length > 0
        ? body.operatorNote.trim().slice(0, 120)
        : 'Manual operator UI reset';
    const ledger = new PersistentLedger(DB_PATH);
    try {
      ledger.resetDrawdownHalt(note);
      res.json({ ok: true, ledger: ledger.getAggregateReport() });
    } finally {
      ledger.close();
    }
  });

  app.post('/api/run-audit', async (_req, res) => {
    try {
      if (!auditRunningPromise) {
        auditRunningPromise = runFullQuantPipeline().finally(() => {
          auditRunningPromise = null;
        });
      }
      await auditRunningPromise;
      const reports = getAllAuthoritativeReports();
      const ledger = new PersistentLedger(DB_PATH);
      try {
        res.json({ ok: true, ready: true, ...reports, ledger: ledger.getAggregateReport() });
      } finally {
        ledger.close();
      }
    } catch (err) {
      res.status(500).json({
        ok: false,
        error: err instanceof Error ? err.message : 'Pipeline execution failed',
      });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true, host: '0.0.0.0' },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[QuantLab X] Server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[QuantLab X] Fatal server error:', err);
  process.exit(1);
});
