import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { movingBlockBootstrapSharpe, computeReturnStats } from '../engine/quantMath';
import type { OhlcvBar } from '../engine/types';
import type {
  LedgerAggregateReport,
  LedgerDecisionRow,
  LedgerFillRow,
} from './types';

const DEFAULT_DB_PATH = path.resolve(process.cwd(), 'data_store', 'paper_trader.sqlite');
const INITIAL_LEDGER_CAPITAL = 10000.0; // $10,000 paper portfolio baseline (USD)
const DAILY_LOSS_HALT_PCT = 2.0; // B4: -2% daily halt
const DRAWDOWN_HALT_PCT = 10.0; // B4: -10% drawdown halt (requires manual reset)
const MAX_POSITION_PCT = 0.20; // B4 / F6: 20% max single-position exposure

export class RiskVetoEngine {
  checkOrder(params: {
    targetWeight: number;
    currentWeight: number;
    equityUsd: number;
    peakEquityUsd: number;
    dayStartEquityUsd: number;
    dailyLossHaltActive: boolean;
    drawdownHaltActive: boolean;
    evBps: number | null;
    probWin: number | null;
    quarterKellyCap?: number;
    requirePositiveEv?: boolean;
  }): {
    approvedWeight: number;
    action: 'BUY' | 'SELL' | 'SHORT' | 'COVER' | 'HOLD' | 'NO_TRADE';
    vetoReasons: string[];
    triggersDailyHalt: boolean;
    triggersDrawdownHalt: boolean;
  } {
    const vetoReasons: string[] = [];
    const dailyRetPct =
      params.dayStartEquityUsd > 0
        ? ((params.equityUsd - params.dayStartEquityUsd) / params.dayStartEquityUsd) * 100
        : 0;
    const ddPct =
      params.peakEquityUsd > 0
        ? ((params.peakEquityUsd - params.equityUsd) / params.peakEquityUsd) * 100
        : 0;

    const triggersDailyHalt = params.dailyLossHaltActive || dailyRetPct <= -DAILY_LOSS_HALT_PCT;
    const triggersDrawdownHalt = params.drawdownHaltActive || ddPct >= DRAWDOWN_HALT_PCT;

    if (triggersDrawdownHalt) {
      vetoReasons.push(
        `DRAWDOWN_HALT(-${ddPct.toFixed(2)}% >= -${DRAWDOWN_HALT_PCT.toFixed(1)}% max DD; manual reset required)`
      );
      return {
        approvedWeight: 0,
        action: Math.abs(params.currentWeight) > 1e-4 ? (params.currentWeight > 0 ? 'SELL' : 'COVER') : 'NO_TRADE',
        vetoReasons,
        triggersDailyHalt,
        triggersDrawdownHalt: true,
      };
    }

    if (triggersDailyHalt) {
      vetoReasons.push(
        `DAILY_LOSS_HALT(${dailyRetPct.toFixed(2)}% <= -${DAILY_LOSS_HALT_PCT.toFixed(1)}%)`
      );
      return {
        approvedWeight: params.currentWeight,
        action: 'NO_TRADE',
        vetoReasons,
        triggersDailyHalt: true,
        triggersDrawdownHalt: false,
      };
    }

    // B1 Positive Expected Value Gate (when non-zero new entry or rebalance is requested)
    const isOpeningOrFlipping =
      Math.abs(params.targetWeight) > 1e-4 &&
      (Math.abs(params.currentWeight) < 1e-4 ||
        Math.sign(params.targetWeight) !== Math.sign(params.currentWeight));

    if (
      params.requirePositiveEv !== false &&
      isOpeningOrFlipping &&
      params.evBps !== null &&
      params.evBps <= 0
    ) {
      vetoReasons.push(`EV_GATE(ev=${params.evBps.toFixed(2)}bps <= 0bps after costs)`);
      return {
        approvedWeight: params.currentWeight,
        action: 'NO_TRADE',
        vetoReasons,
        triggersDailyHalt: false,
        triggersDrawdownHalt: false,
      };
    }

    // B4 / F6 Position size cap: <= 20% and <= Quarter-Kelly
    let maxCap = MAX_POSITION_PCT;
    if (params.quarterKellyCap !== undefined && Number.isFinite(params.quarterKellyCap)) {
      maxCap = Math.min(maxCap, Math.max(0.02, params.quarterKellyCap));
    }
    let approved = params.targetWeight;
    if (Math.abs(approved) > maxCap) {
      vetoReasons.push(`SIZE_CAP(|w|=${(Math.abs(approved) * 100).toFixed(1)}% -> ${(maxCap * 100).toFixed(1)}%)`);
      approved = Math.sign(approved) * maxCap;
    }

    let action: 'BUY' | 'SELL' | 'SHORT' | 'COVER' | 'HOLD' | 'NO_TRADE' = 'HOLD';
    const delta = approved - params.currentWeight;
    if (Math.abs(delta) <= 1e-4) {
      action = Math.abs(approved) < 1e-4 ? 'NO_TRADE' : 'HOLD';
    } else if (delta > 0) {
      action = params.currentWeight < -1e-4 && approved >= -1e-4 ? 'COVER' : 'BUY';
    } else {
      action = params.currentWeight > 1e-4 && approved <= 1e-4 ? 'SELL' : 'SHORT';
    }

    return {
      approvedWeight: Number(approved.toFixed(6)),
      action,
      vetoReasons,
      triggersDailyHalt: false,
      triggersDrawdownHalt: false,
    };
  }
}

export class PersistentLedger {
  private db: DatabaseSync;
  private risk = new RiskVetoEngine();

  constructor(dbPath = DEFAULT_DB_PATH) {
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    this.db = new DatabaseSync(dbPath);
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS risk_state (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS positions (
        symbol TEXT PRIMARY KEY,
        qty REAL NOT NULL,
        avg_px REAL NOT NULL,
        last_px REAL NOT NULL
      );
      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        strategy_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        initial_capital REAL NOT NULL,
        ending_equity REAL NOT NULL,
        realized_pnl REAL NOT NULL,
        status TEXT NOT NULL,
        notes TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        bar_open_time INTEGER NOT NULL,
        strategy_id TEXT NOT NULL,
        action TEXT NOT NULL,
        prob_win REAL,
        ev_bps REAL,
        target_weight REAL NOT NULL,
        approved_weight REAL NOT NULL,
        veto_reason TEXT NOT NULL,
        prev_hash TEXT NOT NULL,
        hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(strategy_id, symbol, bar_open_time)
      );
      CREATE TABLE IF NOT EXISTS fills (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        bar_open_time INTEGER NOT NULL,
        strategy_id TEXT NOT NULL,
        side TEXT NOT NULL,
        qty REAL NOT NULL,
        price REAL NOT NULL,
        fee_usd REAL NOT NULL,
        slippage_usd REAL NOT NULL,
        realized_pnl_usd REAL NOT NULL,
        liquidity TEXT NOT NULL,
        ts TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS equity_marks (
        strategy_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        open_time INTEGER NOT NULL,
        equity_usd REAL NOT NULL,
        daily_return REAL NOT NULL,
        drawdown_pct REAL NOT NULL,
        PRIMARY KEY(strategy_id, symbol, open_time)
      );
    `);

    const defaults: [string, string][] = [
      ['initial_capital', String(INITIAL_LEDGER_CAPITAL)],
      ['cash_usd', String(INITIAL_LEDGER_CAPITAL)],
      ['peak_equity', String(INITIAL_LEDGER_CAPITAL)],
      ['day_start_equity', String(INITIAL_LEDGER_CAPITAL)],
      ['day_key', ''],
      ['daily_loss_halt', '0'],
      ['drawdown_halt', '0'],
    ];
    const getStmt = this.db.prepare('SELECT value FROM risk_state WHERE key = ?');
    const insStmt = this.db.prepare('INSERT INTO risk_state (key, value) VALUES (?, ?)');
    for (const [k, v] of defaults) {
      if (!getStmt.get(k)) {
        insStmt.run(k, v);
      }
    }
  }

  private getStateNumber(key: string, fallback: number): number {
    const row = this.db.prepare('SELECT value FROM risk_state WHERE key = ?').get(key) as
      | { value: string }
      | undefined;
    const n = row ? Number(row.value) : NaN;
    return Number.isFinite(n) ? n : fallback;
  }

  private getStateString(key: string, fallback = ''): string {
    const row = this.db.prepare('SELECT value FROM risk_state WHERE key = ?').get(key) as
      | { value: string }
      | undefined;
    return row ? row.value : fallback;
  }

  private setState(key: string, value: string | number): void {
    this.db
      .prepare('INSERT OR REPLACE INTO risk_state (key, value) VALUES (?, ?)')
      .run(key, String(value));
  }

  private getLatestDecisionHash(): string {
    const row = this.db
      .prepare('SELECT hash FROM decisions ORDER BY id DESC LIMIT 1')
      .get() as { hash: string } | undefined;
    return row?.hash ?? 'GENESIS_0000000000000000';
  }

  private computeDecisionHash(payload: {
    session_id: string;
    symbol: string;
    bar_open_time: number;
    strategy_id: string;
    action: string;
    prob_win: number | null;
    ev_bps: number | null;
    target_weight: number;
    approved_weight: number;
    veto_reason: string;
    prev_hash: string;
  }): string {
    const serialized = JSON.stringify(payload);
    return crypto.createHash('sha256').update(serialized).digest('hex');
  }

  verifyHashChain(): { valid: boolean; count: number; latestHash: string } {
    const rows = this.db
      .prepare(
        'SELECT session_id, symbol, bar_open_time, strategy_id, action, prob_win, ev_bps, target_weight, approved_weight, veto_reason, prev_hash, hash FROM decisions ORDER BY id ASC'
      )
      .all() as unknown as LedgerDecisionRow[];
    let expectedPrev = 'GENESIS_0000000000000000';
    for (const r of rows) {
      if (r.prev_hash !== expectedPrev) {
        return { valid: false, count: rows.length, latestHash: expectedPrev };
      }
      const recomputed = this.computeDecisionHash({
        session_id: r.session_id,
        symbol: r.symbol,
        bar_open_time: r.bar_open_time,
        strategy_id: r.strategy_id,
        action: r.action,
        prob_win: r.prob_win,
        ev_bps: r.ev_bps,
        target_weight: r.target_weight,
        approved_weight: r.approved_weight,
        veto_reason: r.veto_reason,
        prev_hash: r.prev_hash,
      });
      if (recomputed !== r.hash) {
        return { valid: false, count: rows.length, latestHash: r.hash };
      }
      expectedPrev = r.hash;
    }
    return { valid: true, count: rows.length, latestHash: expectedPrev };
  }

  markedEquityUsd(): number {
    const cash = this.getStateNumber('cash_usd', INITIAL_LEDGER_CAPITAL);
    const posRows = this.db
      .prepare('SELECT qty, avg_px, last_px FROM positions')
      .all() as Array<{ qty: number; avg_px: number; last_px: number }>;
    let total = cash;
    for (const p of posRows) {
      if (p.qty >= 0) {
        total += p.qty * p.last_px;
      } else {
        // Cash already holds short sale collateral + proceeds margin; compute mark-to-market equity
        total += Math.abs(p.qty) * p.avg_px + Math.abs(p.qty) * (p.avg_px - p.last_px);
      }
    }
    return Math.max(0, total);
  }

  /**
   * Idempotent closed-bar processor (prevents duplicate decisions/fills on restart/replay).
   */
  recordClosedBarDecision(params: {
    sessionId: string;
    strategyId: string;
    symbol: string;
    bar: OhlcvBar;
    targetWeight: number;
    probWin: number | null;
    evBps: number | null;
    quarterKellyCap?: number;
    costBpsPerSide?: number;
  }): { duplicate: boolean; action: string; fill?: LedgerFillRow; vetoReasons: string[] } {
    const dup = this.db
      .prepare('SELECT id FROM decisions WHERE strategy_id = ? AND symbol = ? AND bar_open_time = ?')
      .get(params.strategyId, params.symbol, params.bar.openTime);
    if (dup) {
      return { duplicate: true, action: 'DUPLICATE_SKIPPED', vetoReasons: [] };
    }

    const dayKey = new Date(params.bar.openTime).toISOString().slice(0, 10);
    const prevDayKey = this.getStateString('day_key', '');
    let cash = this.getStateNumber('cash_usd', INITIAL_LEDGER_CAPITAL);
    let peak = this.getStateNumber('peak_equity', INITIAL_LEDGER_CAPITAL);
    let dayStartEq = this.getStateNumber('day_start_equity', INITIAL_LEDGER_CAPITAL);
    let dailyHalt = this.getStateNumber('daily_loss_halt', 0) === 1;
    const ddHalt = this.getStateNumber('drawdown_halt', 0) === 1;

    // Update position mark price to bar.close
    const posRow = this.db
      .prepare('SELECT qty, avg_px, last_px FROM positions WHERE symbol = ?')
      .get(params.symbol) as { qty: number; avg_px: number; last_px: number } | undefined;
    if (posRow) {
      this.db
        .prepare('UPDATE positions SET last_px = ? WHERE symbol = ?')
        .run(params.bar.close, params.symbol);
    }

    const eqBefore = this.markedEquityUsd();
    if (dayKey !== prevDayKey) {
      this.setState('day_key', dayKey);
      dayStartEq = eqBefore;
      this.setState('day_start_equity', dayStartEq);
      dailyHalt = false;
      this.setState('daily_loss_halt', '0');
    }
    if (eqBefore > peak) {
      peak = eqBefore;
      this.setState('peak_equity', peak);
    }

    const currentQty = posRow?.qty ?? 0;
    const currentWeight = eqBefore > 0 ? (currentQty * params.bar.close) / eqBefore : 0;

    const decisionCheck = this.risk.checkOrder({
      targetWeight: params.targetWeight,
      currentWeight,
      equityUsd: eqBefore,
      peakEquityUsd: peak,
      dayStartEquityUsd: dayStartEq,
      dailyLossHaltActive: dailyHalt,
      drawdownHaltActive: ddHalt,
      evBps: params.evBps,
      probWin: params.probWin,
      quarterKellyCap: params.quarterKellyCap,
      requirePositiveEv: true,
    });

    if (decisionCheck.triggersDailyHalt) this.setState('daily_loss_halt', '1');
    if (decisionCheck.triggersDrawdownHalt) this.setState('drawdown_halt', '1');

    const prevHash = this.getLatestDecisionHash();
    const vetoReasonText = decisionCheck.vetoReasons.join(' | ');
    const hash = this.computeDecisionHash({
      session_id: params.sessionId,
      symbol: params.symbol,
      bar_open_time: params.bar.openTime,
      strategy_id: params.strategyId,
      action: decisionCheck.action,
      prob_win: params.probWin,
      ev_bps: params.evBps,
      target_weight: params.targetWeight,
      approved_weight: decisionCheck.approvedWeight,
      veto_reason: vetoReasonText,
      prev_hash: prevHash,
    });

    const nowIso = new Date().toISOString();
    this.db
      .prepare(
        `INSERT INTO decisions
         (session_id, symbol, bar_open_time, strategy_id, action, prob_win, ev_bps, target_weight, approved_weight, veto_reason, prev_hash, hash, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        params.sessionId,
        params.symbol,
        params.bar.openTime,
        params.strategyId,
        decisionCheck.action,
        params.probWin,
        params.evBps,
        params.targetWeight,
        decisionCheck.approvedWeight,
        vetoReasonText,
        prevHash,
        hash,
        nowIso
      );

    // Ensure session header exists
    const existingSession = this.db
      .prepare('SELECT id FROM sessions WHERE id = ?')
      .get(params.sessionId);
    if (!existingSession) {
      this.db
        .prepare(
          `INSERT INTO sessions (id, started_at, ended_at, strategy_id, symbol, initial_capital, ending_equity, realized_pnl, status, notes)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          params.sessionId,
          nowIso,
          nowIso,
          params.strategyId,
          params.symbol,
          eqBefore,
          eqBefore,
          0,
          'ACTIVE',
          'Closed-bar systematic paper forward log'
        );
    }

    let recordedFill: LedgerFillRow | undefined;
    const targetQty = eqBefore > 0 ? (decisionCheck.approvedWeight * eqBefore) / params.bar.close : 0;
    const dQty = targetQty - currentQty;
    const minTradeUsd = Math.max(5, eqBefore * 0.005);

    if (
      decisionCheck.action !== 'NO_TRADE' &&
      decisionCheck.action !== 'HOLD' &&
      Math.abs(dQty * params.bar.close) >= minTradeUsd
    ) {
      const feeRate = (params.costBpsPerSide ?? 10) / 10000;
      const slipRate = 2 / 10000;
      const fillPx = dQty > 0 ? params.bar.close * (1 + slipRate) : params.bar.close * (1 - slipRate);
      const notional = Math.abs(dQty * fillPx);
      const feeUsd = notional * feeRate;
      const slipUsd = Math.abs(dQty * params.bar.close) * slipRate;
      let realized = 0;

      const oldAvg = posRow?.avg_px ?? 0;
      if (currentQty !== 0 && Math.sign(dQty) !== Math.sign(currentQty)) {
        const closedQty = Math.min(Math.abs(dQty), Math.abs(currentQty));
        realized = closedQty * (fillPx - oldAvg) * Math.sign(currentQty) - feeUsd;
      }

      // Cash & Position update (collateral model for both spot long & margin short)
      if (currentQty >= 0 && currentQty + dQty >= 0) {
        cash -= dQty * fillPx + feeUsd;
      } else {
        // Simpler uniform equity cash update: cash = equity - position_collateral
        const newQtyTmp = currentQty + dQty;
        const avgTmp = fillPx;
        const eqAfterFee = eqBefore - feeUsd - slipUsd;
        if (newQtyTmp >= 0) {
          cash = eqAfterFee - newQtyTmp * fillPx;
        } else {
          cash = eqAfterFee - Math.abs(newQtyTmp) * avgTmp;
        }
      }

      const newQty = currentQty + dQty;
      let newAvg = 0;
      if (Math.abs(newQty) > 1e-10) {
        if (currentQty === 0 || Math.sign(newQty) !== Math.sign(currentQty)) {
          newAvg = fillPx;
        } else if (Math.sign(dQty) === Math.sign(newQty)) {
          newAvg = (oldAvg * Math.abs(currentQty) + fillPx * Math.abs(dQty)) / Math.abs(newQty);
        } else {
          newAvg = oldAvg;
        }
      }

      this.setState('cash_usd', Math.max(0, cash));
      if (Math.abs(newQty) <= 1e-10) {
        this.db.prepare('DELETE FROM positions WHERE symbol = ?').run(params.symbol);
      } else {
        this.db
          .prepare('INSERT OR REPLACE INTO positions (symbol, qty, avg_px, last_px) VALUES (?, ?, ?, ?)')
          .run(params.symbol, newQty, newAvg, params.bar.close);
      }

      const fillRes = this.db
        .prepare(
          `INSERT INTO fills (session_id, symbol, bar_open_time, strategy_id, side, qty, price, fee_usd, slippage_usd, realized_pnl_usd, liquidity, ts)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          params.sessionId,
          params.symbol,
          params.bar.openTime,
          params.strategyId,
          dQty > 0 ? 'BUY' : 'SELL',
          dQty,
          fillPx,
          feeUsd,
          slipUsd,
          realized,
          'NEXT_OPEN',
          nowIso
        );

      recordedFill = {
        id: Number(fillRes.lastInsertRowid),
        session_id: params.sessionId,
        symbol: params.symbol,
        bar_open_time: params.bar.openTime,
        strategy_id: params.strategyId,
        side: dQty > 0 ? 'BUY' : 'SELL',
        qty: dQty,
        price: fillPx,
        fee_usd: feeUsd,
        slippage_usd: slipUsd,
        realized_pnl_usd: realized,
        liquidity: 'NEXT_OPEN',
        ts: nowIso,
      };
    }

    const eqAfter = this.markedEquityUsd();
    if (eqAfter > peak) {
      peak = eqAfter;
      this.setState('peak_equity', peak);
    }
    const ddAfter = peak > 0 ? ((peak - eqAfter) / peak) * 100 : 0;
    const prevMark = this.db
      .prepare('SELECT equity_usd FROM equity_marks ORDER BY open_time DESC LIMIT 1')
      .get() as { equity_usd: number } | undefined;
    const barRet = prevMark && prevMark.equity_usd > 0 ? (eqAfter - prevMark.equity_usd) / prevMark.equity_usd : 0;

    this.db
      .prepare(
        `INSERT OR REPLACE INTO equity_marks (strategy_id, symbol, open_time, equity_usd, daily_return, drawdown_pct)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(params.strategyId, params.symbol, params.bar.openTime, eqAfter, barRet, ddAfter);

    this.db
      .prepare('UPDATE sessions SET ended_at = ?, ending_equity = ? WHERE id = ?')
      .run(nowIso, eqAfter, params.sessionId);

    return {
      duplicate: false,
      action: decisionCheck.action,
      fill: recordedFill,
      vetoReasons: decisionCheck.vetoReasons,
    };
  }

  /**
   * Records a browser/desk live sub-session into the aggregate SQLite ledger (F2).
   */
  recordLiveDeskSession(params: {
    sessionId: string;
    strategyId: string;
    symbol: string;
    initialCapital: number;
    endingEquity: number;
    realizedPnl: number;
    tradesCount: number;
    notes: string;
    fills: Array<{
      timestampMs: number;
      side: string;
      qty: number;
      price: number;
      feeUsd: number;
      realizedPnlUsd: number;
      liquidity: 'MAKER' | 'TAKER';
    }>;
  }): { duplicate: boolean } {
    const existing = this.db.prepare('SELECT id FROM sessions WHERE id = ?').get(params.sessionId);
    if (existing) return { duplicate: true };

    const nowIso = new Date().toISOString();
    const pnl = Number.isFinite(params.realizedPnl) ? params.realizedPnl : 0;
    this.db
      .prepare(
        `INSERT INTO sessions (id, started_at, ended_at, strategy_id, symbol, initial_capital, ending_equity, realized_pnl, status, notes)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        params.sessionId,
        nowIso,
        nowIso,
        params.strategyId,
        params.symbol,
        params.initialCapital,
        params.endingEquity,
        pnl,
        'COMPLETED',
        params.notes
      );

    const insFill = this.db.prepare(
      `INSERT INTO fills (session_id, symbol, bar_open_time, strategy_id, side, qty, price, fee_usd, slippage_usd, realized_pnl_usd, liquidity, ts)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const f of params.fills) {
      insFill.run(
        params.sessionId,
        params.symbol,
        f.timestampMs,
        params.strategyId,
        f.side,
        f.qty,
        f.price,
        f.feeUsd,
        0,
        f.realizedPnlUsd,
        f.liquidity,
        nowIso
      );
    }

    return { duplicate: false };
  }

  resetDrawdownHalt(operatorNote = 'Manual operator reset'): void {
    const eq = this.markedEquityUsd();
    this.setState('drawdown_halt', '0');
    this.setState('daily_loss_halt', '0');
    this.setState('peak_equity', eq);
    this.setState('day_start_equity', eq);

    const prevHash = this.getLatestDecisionHash();
    const nowIso = new Date().toISOString();
    const ts = Date.now();
    const hash = this.computeDecisionHash({
      session_id: 'manual-reset',
      symbol: 'PORTFOLIO',
      bar_open_time: ts,
      strategy_id: 'RISK',
      action: 'NO_TRADE',
      prob_win: null,
      ev_bps: null,
      target_weight: 0,
      approved_weight: 0,
      veto_reason: `MANUAL_HALT_RESET(${operatorNote})`,
      prev_hash: prevHash,
    });
    this.db
      .prepare(
        `INSERT INTO decisions (session_id, symbol, bar_open_time, strategy_id, action, prob_win, ev_bps, target_weight, approved_weight, veto_reason, prev_hash, hash, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run('manual-reset', 'PORTFOLIO', ts, 'RISK', 'NO_TRADE', null, null, 0, 0, `MANUAL_HALT_RESET(${operatorNote})`, prevHash, hash, nowIso);
  }

  getAggregateReport(): LedgerAggregateReport {
    const initialCapitalUsd = this.getStateNumber('initial_capital', INITIAL_LEDGER_CAPITAL);
    const currentCashUsd = this.getStateNumber('cash_usd', INITIAL_LEDGER_CAPITAL);
    const markedEquityUsd = this.markedEquityUsd();
    const peakEquityUsd = Math.max(this.getStateNumber('peak_equity', INITIAL_LEDGER_CAPITAL), markedEquityUsd);
    const currentDrawdownPct = peakEquityUsd > 0 ? ((peakEquityUsd - markedEquityUsd) / peakEquityUsd) * 100 : 0;

    const totalSessions = (this.db.prepare('SELECT COUNT(*) AS c FROM sessions').get() as { c: number }).c;
    const totalDecisions = (this.db.prepare('SELECT COUNT(*) AS c FROM decisions').get() as { c: number }).c;
    const noTradeDecisions = (
      this.db.prepare("SELECT COUNT(*) AS c FROM decisions WHERE action IN ('NO_TRADE', 'HOLD')").get() as { c: number }
    ).c;
    const vetoedDecisions = (
      this.db.prepare("SELECT COUNT(*) AS c FROM decisions WHERE veto_reason != ''").get() as { c: number }
    ).c;

    const fillStats = this.db
      .prepare(
        'SELECT COUNT(*) AS cnt, COALESCE(SUM(realized_pnl_usd), 0) AS pnl, COALESCE(SUM(fee_usd + slippage_usd), 0) AS fees, SUM(CASE WHEN realized_pnl_usd > 0 THEN 1 ELSE 0 END) AS wins FROM fills'
      )
      .get() as { cnt: number; pnl: number; fees: number; wins: number | null };

    const sessionPnlRow = this.db
      .prepare("SELECT COALESCE(SUM(realized_pnl), 0) AS spnl FROM sessions WHERE status = 'COMPLETED'")
      .get() as { spnl: number };

    const eqMarks = this.db
      .prepare('SELECT open_time, equity_usd, strategy_id, daily_return, drawdown_pct FROM equity_marks ORDER BY open_time ASC')
      .all() as Array<{
      open_time: number;
      equity_usd: number;
      strategy_id: string;
      daily_return: number;
      drawdown_pct: number;
    }>;

    // Distinct UTC calendar days observed in forward ledger decisions (never backdated)
    const dayRows = this.db
      .prepare(
        "SELECT DISTINCT strftime('%Y-%m-%d', created_at) AS d FROM decisions WHERE strategy_id != 'RISK'"
      )
      .all() as Array<{ d: string }>;
    const forwardDaysElapsed = dayRows.length;

    const rets = eqMarks.map((e) => e.daily_return).filter((r) => Number.isFinite(r));
    let aggregateSharpe: number | null = null;
    let bootstrapSharpeCi: [number, number] | null = null;
    if (rets.length >= 10) {
      aggregateSharpe = Number(computeReturnStats(rets, 365).sharpe.toFixed(3));
      bootstrapSharpeCi = movingBlockBootstrapSharpe(rets, 365, Math.min(24, Math.max(4, Math.floor(rets.length / 3))), 300);
    }

    const chain = this.verifyHashChain();
    const recentDecisions = this.db
      .prepare('SELECT * FROM decisions ORDER BY id DESC LIMIT 30')
      .all() as unknown as LedgerDecisionRow[];
    const recentFills = this.db
      .prepare('SELECT * FROM fills ORDER BY id DESC LIMIT 30')
      .all() as unknown as LedgerFillRow[];

    return {
      initialCapitalUsd: Number(initialCapitalUsd.toFixed(2)),
      currentCashUsd: Number(currentCashUsd.toFixed(2)),
      markedEquityUsd: Number(markedEquityUsd.toFixed(2)),
      peakEquityUsd: Number(peakEquityUsd.toFixed(2)),
      currentDrawdownPct: Number(currentDrawdownPct.toFixed(2)),
      totalRealizedPnlUsd: Number((fillStats.pnl + sessionPnlRow.spnl).toFixed(4)),
      totalFeesPaidUsd: Number(fillStats.fees.toFixed(4)),
      totalSessions,
      totalDecisions,
      noTradeDecisions,
      vetoedDecisions,
      totalFills: fillStats.cnt,
      winRatePct: fillStats.cnt > 0 ? Number((((fillStats.wins ?? 0) / fillStats.cnt) * 100).toFixed(1)) : 0,
      aggregateSharpe,
      bootstrapSharpeCi,
      forwardDaysElapsed,
      l4RequiredDays: 14,
      l4Met: forwardDaysElapsed >= 14,
      dailyLossHaltActive: this.getStateNumber('daily_loss_halt', 0) === 1,
      drawdownHaltActive: this.getStateNumber('drawdown_halt', 0) === 1,
      hashChainValid: chain.valid,
      latestHash: chain.latestHash,
      recentDecisions,
      recentFills,
      equitySeries: eqMarks.slice(-200).map((e) => ({
        open_time: e.open_time,
        equity_usd: Number(e.equity_usd.toFixed(2)),
        strategy_id: e.strategy_id,
        drawdown_pct: Number(e.drawdown_pct.toFixed(2)),
      })),
    };
  }

  /**
   * Chan's primary live diagnostic: Backtest-vs-Paper trade diff across logged closed bars.
   * Ordered attribution: bugs -> trade mismatch -> costs -> illiquidity -> data-snooping -> regime shift.
   */
  computeBacktestVsPaperDiff(
    backtestByDate: Map<string, { weight: number; action: string }>,
    realizedCostBpsFallback = 24.0
  ) {
    const rows = this.db
      .prepare(
        "SELECT bar_open_time, action, target_weight, approved_weight, ev_bps, veto_reason FROM decisions WHERE strategy_id = 'S1' ORDER BY bar_open_time DESC LIMIT 30"
      )
      .all() as Array<{
      bar_open_time: number;
      action: string;
      target_weight: number;
      approved_weight: number;
      ev_bps: number | null;
      veto_reason: string;
    }>;

    const fillFeeStats = this.db
      .prepare('SELECT COALESCE(AVG((fee_usd + slippage_usd) / NULLIF(ABS(qty * price), 0) * 10000), 0) AS bps FROM fills')
      .get() as { bps: number } | undefined;

    let overlappingBars = 0;
    let signalMatches = 0;
    let signalMismatches = 0;
    let evSum = 0;
    let evCnt = 0;

    const diffRows = rows.map((r) => {
      const dateIso = new Date(r.bar_open_time).toISOString().slice(0, 10);
      const bt = backtestByDate.get(dateIso);
      const btW = bt ? bt.weight : r.target_weight;
      const btAction = bt ? bt.action : r.action;
      const match = Math.abs(btW - r.approved_weight) <= 0.05 || (r.action === 'NO_TRADE' && Boolean(r.veto_reason));
      overlappingBars++;
      if (match) signalMatches++;
      else signalMismatches++;
      if (r.ev_bps !== null) {
        evSum += r.ev_bps;
        evCnt++;
      }
      return {
        dateIso,
        paperAction: r.action,
        backtestAction: btAction,
        match,
        paperWeight: Number(r.approved_weight.toFixed(3)),
        backtestWeight: Number(btW.toFixed(3)),
        note: r.veto_reason ? `Vetoed (${r.veto_reason})` : match ? 'Aligned with causal backtest' : 'Exposure delta detected',
      };
    });

    return {
      overlappingBars,
      signalMatches,
      signalMismatches,
      meanExpectedEvBps: evCnt > 0 ? Number((evSum / evCnt).toFixed(2)) : 0,
      meanRealizedCostBps: Number(
        (fillFeeStats && fillFeeStats.bps > 0 ? fillFeeStats.bps : realizedCostBpsFallback).toFixed(2)
      ),
      diagnosticOrder: [
        '1. Implementation / Timestamp Bugs',
        '2. Trade Timing & Fill Mismatch',
        '3. Fee & Slippage Drag',
        '4. Queue / Liquidity Impact',
        '5. Data-Snooping Selection Bias',
        '6. Structural Regime Shift',
      ],
      rows: diffRows,
    };
  }

  close(): void {
    this.db.close();
  }
}
