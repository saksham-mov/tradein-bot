import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { OhlcvBar } from '../engine/types';
import type {
  DataIntegrityReport,
  DerivsMetricPoint,
  FundingRatePoint,
  HistoricalUniverseData,
  MarketClass,
  OnChainMetricPoint,
} from './types';

const VALIDATED_DIR = path.resolve(process.cwd(), 'data_store', 'validated');
const DAY_MS = 24 * 60 * 60 * 1000;

function ensureDir(dir: string): void {
  fs.mkdirSync(dir, { recursive: true });
}

function cachePathFor(key: string): string {
  const safe = key.replace(/[^a-zA-Z0-9._-]/g, '_');
  return path.join(VALIDATED_DIR, `${safe}.json`);
}

function readFreshCache<T>(key: string, maxAgeMs = 12 * 60 * 60 * 1000): T | null {
  try {
    const p = cachePathFor(key);
    if (!fs.existsSync(p)) return null;
    const stat = fs.statSync(p);
    if (Date.now() - stat.mtimeMs > maxAgeMs) return null;
    const raw = fs.readFileSync(p, 'utf8');
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

function writeCache<T>(key: string, data: T): void {
  ensureDir(VALIDATED_DIR);
  fs.writeFileSync(cachePathFor(key), JSON.stringify(data), 'utf8');
}

/**
 * Audit A7: Data Integrity Check (timestamps, duplicates, OHLC consistency, volume, gaps, extreme jumps).
 * Reports problems honestly without silently interpolating or filling missing bars.
 */
export function auditBarIntegrity(
  symbol: string,
  source: string,
  bars: OhlcvBar[],
  market: MarketClass
): { cleaned: OhlcvBar[]; report: DataIntegrityReport } {
  const seen = new Set<number>();
  let duplicates = 0;
  let nonChronological = 0;
  let badOhlcBars = 0;
  let zeroVolumeBars = 0;
  let gapCount = 0;
  let extremeMoveFlags = 0;
  const warnings: string[] = [];

  const deduped: OhlcvBar[] = [];
  let prevOpen = -Infinity;

  for (const b of bars) {
    if (seen.has(b.openTime)) {
      duplicates++;
      continue;
    }
    seen.add(b.openTime);
    if (b.openTime <= prevOpen) {
      nonChronological++;
    }
    prevOpen = Math.max(prevOpen, b.openTime);

    const ohlcValid =
      Number.isFinite(b.open) &&
      Number.isFinite(b.high) &&
      Number.isFinite(b.low) &&
      Number.isFinite(b.close) &&
      b.open > 0 &&
      b.low > 0 &&
      b.high >= Math.max(b.open, b.close) - 1e-8 &&
      b.low <= Math.min(b.open, b.close) + 1e-8;

    if (!ohlcValid) {
      badOhlcBars++;
      continue;
    }
    if (!Number.isFinite(b.volume) || b.volume <= 0) {
      zeroVolumeBars++;
    }
    deduped.push(b);
  }

  deduped.sort((a, b) => a.openTime - b.openTime);

  for (let i = 1; i < deduped.length; i++) {
    const dtDays = Math.round((deduped[i].openTime - deduped[i - 1].openTime) / DAY_MS);
    if (market === 'crypto' && dtDays > 1) {
      gapCount += dtDays - 1;
    } else if (market === 'nse' && dtDays > 4) {
      gapCount += dtDays - 3;
    }
    const ret = Math.abs(deduped[i].close / Math.max(1e-8, deduped[i - 1].close) - 1);
    if (ret > 0.5) {
      extremeMoveFlags++;
    }
  }

  if (market === 'nse') {
    warnings.push(
      'NSE universe uses current constituent selection (survivorship bias disclosure); split/dividend adjustments rely on Yahoo adjclose.'
    );
  }
  if (gapCount > 0) {
    warnings.push(`${gapCount} calendar gaps detected (reported honestly, never forward-filled).`);
  }
  if (extremeMoveFlags > 0) {
    warnings.push(`${extremeMoveFlags} single-day moves > 50% detected (check splits/regime shocks).`);
  }

  const startIso = deduped.length > 0 ? new Date(deduped[0].openTime).toISOString().slice(0, 10) : 'N/A';
  const endIso =
    deduped.length > 0
      ? new Date(deduped[deduped.length - 1].openTime).toISOString().slice(0, 10)
      : 'N/A';

  const report: DataIntegrityReport = {
    symbol,
    source,
    interval: '1d',
    barCount: deduped.length,
    startIso,
    endIso,
    duplicateTimestamps: duplicates,
    nonChronological,
    badOhlcBars,
    zeroVolumeBars,
    gapCount,
    extremeMoveFlags,
    warnings,
    clean: deduped.length >= 120 && badOhlcBars === 0 && nonChronological === 0,
  };

  return { cleaned: deduped, report };
}

export async function fetchBinanceDailyBars(
  symbol: string,
  sinceMs = Date.UTC(2017, 7, 17),
  useCache = true
): Promise<OhlcvBar[]> {
  const cacheKey = `binance_1d_${symbol}`;
  if (useCache) {
    const cached = readFreshCache<OhlcvBar[]>(cacheKey);
    if (cached && cached.length > 100) return cached;
  }

  const endMs = Date.now();
  const bars: OhlcvBar[] = [];
  let cursor = sinceMs;
  let pages = 0;

  while (cursor < endMs - DAY_MS && pages < 12) {
    pages++;
    const url = `https://data-api.binance.vision/api/v3/klines?symbol=${encodeURIComponent(
      symbol
    )}&interval=1d&startTime=${cursor}&endTime=${endMs}&limit=1000`;
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Binance klines ${symbol} HTTP ${res.status}`);
    }
    const rows = (await res.json()) as unknown[][];
    if (!Array.isArray(rows) || rows.length === 0) break;

    for (const r of rows) {
      const openTime = Number(r[0]);
      const closeTime = Number(r[6]);
      // Drop incomplete/currently forming daily candle so closed-bar decisions never peek unclosed highs/lows
      if (closeTime > endMs) continue;
      bars.push({
        openTime,
        open: Number(r[1]),
        high: Number(r[2]),
        low: Number(r[3]),
        close: Number(r[4]),
        volume: Number(r[5]),
        closeTime,
      });
    }
    const lastOpen = Number(rows[rows.length - 1][0]);
    if (lastOpen <= cursor || rows.length < 1000) break;
    cursor = lastOpen + DAY_MS;
  }

  if (bars.length > 0) {
    writeCache(cacheKey, bars);
  }
  return bars;
}

export async function fetchYahooDailyBars(
  symbol: string,
  range = '8y',
  useCache = true
): Promise<OhlcvBar[]> {
  const cacheKey = `yahoo_1d_${symbol}_${range}`;
  if (useCache) {
    const cached = readFreshCache<OhlcvBar[]>(cacheKey);
    if (cached && cached.length > 100) return cached;
  }

  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
    symbol
  )}?range=${encodeURIComponent(range)}&interval=1d`;
  const res = await fetch(url, {
    headers: { 'User-Agent': 'Mozilla/5.0 QuantLabX/2.0' },
  });
  if (!res.ok) {
    throw new Error(`Yahoo chart ${symbol} HTTP ${res.status}`);
  }
  const json = (await res.json()) as {
    chart?: {
      result?: Array<{
        timestamp?: number[];
        indicators?: {
          quote?: Array<{
            open?: (number | null)[];
            high?: (number | null)[];
            low?: (number | null)[];
            close?: (number | null)[];
            volume?: (number | null)[];
          }>;
          adjclose?: Array<{ adjclose?: (number | null)[] }>;
        };
      }>;
    };
  };

  const result = json.chart?.result?.[0];
  const timestamps = result?.timestamp ?? [];
  const quote = result?.indicators?.quote?.[0];
  const adj = result?.indicators?.adjclose?.[0]?.adjclose;
  if (!quote || timestamps.length === 0) return [];

  const bars: OhlcvBar[] = [];
  for (let i = 0; i < timestamps.length; i++) {
    const t = timestamps[i] * 1000;
    const o = quote.open?.[i];
    const h = quote.high?.[i];
    const l = quote.low?.[i];
    const c = quote.close?.[i];
    const v = quote.volume?.[i] ?? 0;
    const ac = adj?.[i];
    if (
      o == null ||
      h == null ||
      l == null ||
      c == null ||
      !Number.isFinite(o) ||
      !Number.isFinite(c) ||
      c <= 0
    ) {
      continue;
    }
    // Scale OHLC by corporate-action split/dividend factor if adjclose diverges meaningfully
    const ratio = ac != null && Number.isFinite(ac) && ac > 0 ? ac / c : 1.0;
    bars.push({
      openTime: t,
      open: o * ratio,
      high: Math.max(h * ratio, o * ratio, c * ratio),
      low: Math.min(l * ratio, o * ratio, c * ratio),
      close: c * ratio,
      volume: Number.isFinite(v) && v != null ? v : 0,
      closeTime: t + DAY_MS - 1,
    });
  }

  if (bars.length > 0) {
    writeCache(cacheKey, bars);
  }
  return bars;
}

export async function fetchBinanceTopUsdtUniverse(limit = 20): Promise<string[]> {
  const cacheKey = `binance_top_usdt_${limit}`;
  const cached = readFreshCache<string[]>(cacheKey);
  if (cached && cached.length >= 10) return cached;

  const excluded = new Set([
    'USDCUSDT',
    'FDUSDUSDT',
    'TUSDUSDT',
    'BUSDUSDT',
    'USDPUSDT',
    'DAIUSDT',
    'EURUSDT',
    'AEURUSDT',
    'TRYUSDT',
    'USD1USDT',
    'USDEUSDT',
    'BFUSDUSDT',
    'PAXGUSDT',
    'WBTCUSDT',
    'BTTCUSDT',
  ]);

  const res = await fetch('https://data-api.binance.vision/api/v3/ticker/24hr');
  if (!res.ok) {
    return ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT', 'LINKUSDT', 'DOTUSDT'];
  }
  const rows = (await res.json()) as Array<{ symbol: string; quoteVolume: string; lastPrice: string }>;
  const filtered = rows
    .filter((r) => {
      if (!r.symbol.endsWith('USDT')) return false;
      if (excluded.has(r.symbol)) return false;
      if (r.symbol.includes('UPUSDT') || r.symbol.includes('DOWNUSDT')) return false;
      const qv = Number(r.quoteVolume);
      const px = Number(r.lastPrice);
      return Number.isFinite(qv) && qv > 10_000_000 && Number.isFinite(px) && px > 0;
    })
    .sort((a, b) => Number(b.quoteVolume) - Number(a.quoteVolume))
    .slice(0, limit)
    .map((r) => r.symbol);

  if (filtered.length >= 10) {
    writeCache(cacheKey, filtered);
    return filtered;
  }
  return ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT', 'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT', 'LINKUSDT', 'DOTUSDT'];
}

export async function fetchBinanceFundingHistory(
  symbol = 'BTCUSDT',
  useCache = true
): Promise<FundingRatePoint[]> {
  const cacheKey = `binance_funding_${symbol}`;
  if (useCache) {
    const cached = readFreshCache<FundingRatePoint[]>(cacheKey);
    if (cached && cached.length >= 200) return cached;
  }

  const endMs = Date.now();
  // Fetch last ~3 years (~3,285 8h funding events) via 3 backwards/forward pages
  const startMs = endMs - 3 * 365 * DAY_MS;
  const all: FundingRatePoint[] = [];
  let cursor = startMs;

  for (let p = 0; p < 5 && cursor < endMs; p++) {
    const url = `https://fapi.binance.com/fapi/v1/fundingRate?symbol=${encodeURIComponent(
      symbol
    )}&startTime=${cursor}&endTime=${endMs}&limit=1000`;
    const res = await fetch(url);
    if (!res.ok) {
      if (all.length > 0) break;
      throw new Error(`Binance funding API ${symbol} HTTP ${res.status}`);
    }
    const rows = (await res.json()) as Array<{
      symbol: string;
      fundingTime: number;
      fundingRate: string;
      markPrice: string;
    }>;
    if (!Array.isArray(rows) || rows.length === 0) break;

    for (const r of rows) {
      const fr = Number(r.fundingRate);
      const mp = Number(r.markPrice);
      if (Number.isFinite(fr)) {
        all.push({
          symbol: r.symbol,
          fundingTime: Number(r.fundingTime),
          fundingRate: fr,
          markPrice: Number.isFinite(mp) && mp > 0 ? mp : 0,
        });
      }
    }

    const lastT = Number(rows[rows.length - 1].fundingTime);
    if (lastT <= cursor || rows.length < 1000) break;
    cursor = lastT + 1;
  }

  all.sort((a, b) => a.fundingTime - b.fundingTime);
  if (all.length > 0) {
    writeCache(cacheKey, all);
  }
  return all;
}

export async function fetchBinance1mBars(
  symbol = 'BTCUSDT',
  limit = 1000,
  useCache = true
): Promise<OhlcvBar[]> {
  const cacheKey = `binance_1m_${symbol}_${limit}`;
  if (useCache) {
    const cached = readFreshCache<OhlcvBar[]>(cacheKey, 2 * 60 * 60 * 1000);
    if (cached && cached.length >= 200) return cached;
  }

  try {
    const endMs = Date.now();
    const url = `https://data-api.binance.vision/api/v3/klines?symbol=${encodeURIComponent(
      symbol
    )}&interval=1m&limit=${limit}`;
    const res = await fetch(url);
    if (!res.ok) return [];
    const rows = (await res.json()) as unknown[][];
    const bars: OhlcvBar[] = [];
    for (const r of rows) {
      const openTime = Number(r[0]);
      const closeTime = Number(r[6]);
      if (closeTime > endMs) continue; // Exclude unclosed forming bar
      bars.push({
        openTime,
        open: Number(r[1]),
        high: Number(r[2]),
        low: Number(r[3]),
        close: Number(r[4]),
        volume: Number(r[5]),
        closeTime,
      });
    }
    if (bars.length > 0) writeCache(cacheKey, bars);
    return bars;
  } catch {
    return [];
  }
}

export async function fetchBinanceDerivsHistory(
  symbol = 'BTCUSDT',
  useCache = true
): Promise<DerivsMetricPoint[]> {
  const cacheKey = `binance_derivs_${symbol}`;
  if (useCache) {
    const cached = readFreshCache<DerivsMetricPoint[]>(cacheKey);
    if (cached && cached.length >= 10) return cached;
  }

  const fetchJsonSafe = async <T>(url: string): Promise<T[]> => {
    try {
      const res = await fetch(url);
      if (!res.ok) return [];
      const data = await res.json();
      return Array.isArray(data) ? (data as T[]) : [];
    } catch {
      return [];
    }
  };

  const [oiRows, topLsRows, globalLsRows, takerRows] = await Promise.all([
    fetchJsonSafe<{ timestamp: number; sumOpenInterest: string; sumOpenInterestValue: string }>(
      `https://fapi.binance.com/futures/data/openInterestHist?symbol=${encodeURIComponent(symbol)}&period=1d&limit=30`
    ),
    fetchJsonSafe<{ timestamp: number; longShortRatio: string }>(
      `https://fapi.binance.com/futures/data/topLongShortPositionRatio?symbol=${encodeURIComponent(symbol)}&period=1d&limit=30`
    ),
    fetchJsonSafe<{ timestamp: number; longShortRatio: string }>(
      `https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol=${encodeURIComponent(symbol)}&period=1d&limit=30`
    ),
    fetchJsonSafe<{ timestamp: number; buySellRatio: string }>(
      `https://fapi.binance.com/futures/data/takerlongshortRatio?symbol=${encodeURIComponent(symbol)}&period=1d&limit=30`
    ),
  ]);

  const byDay = new Map<number, DerivsMetricPoint>();
  const dayKey = (ts: number) => Math.floor(Number(ts) / DAY_MS) * DAY_MS;

  for (const r of oiRows) {
    const d = dayKey(r.timestamp);
    byDay.set(d, {
      timestampMs: d,
      openInterest: Number(r.sumOpenInterest) || 0,
      openInterestNotionalUsd: Number(r.sumOpenInterestValue) || 0,
      topLongShortRatio: null,
      globalLongShortRatio: null,
      takerBuySellRatio: null,
    });
  }
  for (const r of topLsRows) {
    const d = dayKey(r.timestamp);
    const cur = byDay.get(d) ?? {
      timestampMs: d,
      openInterest: 0,
      openInterestNotionalUsd: 0,
      topLongShortRatio: null,
      globalLongShortRatio: null,
      takerBuySellRatio: null,
    };
    cur.topLongShortRatio = Number.isFinite(Number(r.longShortRatio)) ? Number(r.longShortRatio) : null;
    byDay.set(d, cur);
  }
  for (const r of globalLsRows) {
    const d = dayKey(r.timestamp);
    const cur = byDay.get(d) ?? {
      timestampMs: d,
      openInterest: 0,
      openInterestNotionalUsd: 0,
      topLongShortRatio: null,
      globalLongShortRatio: null,
      takerBuySellRatio: null,
    };
    cur.globalLongShortRatio = Number.isFinite(Number(r.longShortRatio)) ? Number(r.longShortRatio) : null;
    byDay.set(d, cur);
  }
  for (const r of takerRows) {
    const d = dayKey(r.timestamp);
    const cur = byDay.get(d) ?? {
      timestampMs: d,
      openInterest: 0,
      openInterestNotionalUsd: 0,
      topLongShortRatio: null,
      globalLongShortRatio: null,
      takerBuySellRatio: null,
    };
    cur.takerBuySellRatio = Number.isFinite(Number(r.buySellRatio)) ? Number(r.buySellRatio) : null;
    byDay.set(d, cur);
  }

  const list = Array.from(byDay.values()).sort((a, b) => a.timestampMs - b.timestampMs);
  if (list.length > 0) writeCache(cacheKey, list);
  return list;
}

export async function fetchCoinMetricsBtc(useCache = true): Promise<OnChainMetricPoint[]> {
  const cacheKey = 'coinmetrics_btc_community';
  if (useCache) {
    const cached = readFreshCache<OnChainMetricPoint[]>(cacheKey);
    if (cached && cached.length >= 100) return cached;
  }

  try {
    const res = await fetch('https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv');
    if (!res.ok) return [];
    const text = await res.text();
    const lines = text.trim().split('\n');
    if (lines.length < 10) return [];
    const headers = lines[0].split(',').map((h) => h.trim());
    const idxTime = headers.indexOf('time');
    const idxCap = headers.indexOf('CapMrktCurUSD');
    const idxTx = headers.indexOf('TxTfrValAdjUSD');
    const idxAdr = headers.indexOf('AdrActCnt');
    if (idxTime < 0 || idxCap < 0 || idxTx < 0) return [];

    // Keep last ~1,500 days for compact caching and full historical coverage
    const startLine = Math.max(1, lines.length - 1600);
    const out: OnChainMetricPoint[] = [];
    for (let i = startLine; i < lines.length; i++) {
      const cols = lines[i].split(',');
      const dateIso = (cols[idxTime] ?? '').slice(0, 10);
      const ts = Date.parse(`${dateIso}T00:00:00Z`);
      const cap = Number(cols[idxCap]);
      const tx = Number(cols[idxTx]);
      const adr = idxAdr >= 0 ? Number(cols[idxAdr]) : 0;
      if (!Number.isFinite(ts) || !Number.isFinite(cap) || !Number.isFinite(tx) || tx <= 0) continue;
      out.push({
        dateIso,
        timestampMs: ts,
        marketCapUsd: cap,
        txTransferUsd: tx,
        nvtRatio: cap / tx,
        activeAddresses: Number.isFinite(adr) ? adr : 0,
      });
    }
    if (out.length > 0) writeCache(cacheKey, out);
    return out;
  } catch {
    return [];
  }
}

export async function loadRealHistoricalUniverse(): Promise<HistoricalUniverseData> {
  // 1. S1 primary multi-asset daily datasets (Crypto + NSE)
  const cryptoTargets = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'];
  const nseTargets = ['E2E.NS', 'TCS.NS', 'INFY.NS'];
  const s1Assets: HistoricalUniverseData['s1Assets'] = [];

  for (const sym of cryptoTargets) {
    const raw = await fetchBinanceDailyBars(sym, Date.UTC(2017, 7, 17));
    const { cleaned, report } = auditBarIntegrity(sym, 'binance_vision', raw, 'crypto');
    s1Assets.push({ symbol: sym, market: 'crypto', costBpsPerSide: 12, bars: cleaned, integrity: report });
  }

  for (const sym of nseTargets) {
    try {
      const raw = await fetchYahooDailyBars(sym, '8y');
      const { cleaned, report } = auditBarIntegrity(sym, 'yahoo_finance', raw, 'nse');
      if (cleaned.length >= 250) {
        s1Assets.push({ symbol: sym, market: 'nse', costBpsPerSide: 30, bars: cleaned, integrity: report });
      }
    } catch {
      // Skip individual NSE symbol if transiently unavailable
    }
  }

  // 2. S2 Crypto Cross-Sectional Universe (~18 liquid coins over 2.5 years)
  const topSyms = await fetchBinanceTopUsdtUniverse(18);
  const twoHalfYearsAgo = Date.now() - Math.round(2.5 * 365) * DAY_MS;
  const s2CryptoUniverse: HistoricalUniverseData['s2CryptoUniverse'] = [];
  for (const sym of topSyms) {
    try {
      const existing = s1Assets.find((a) => a.symbol === sym);
      const raw = existing ? existing.bars.filter((b) => b.openTime >= twoHalfYearsAgo) : await fetchBinanceDailyBars(sym, twoHalfYearsAgo);
      const { cleaned, report } = auditBarIntegrity(sym, 'binance_vision', raw, 'crypto');
      if (cleaned.length >= 250) {
        s2CryptoUniverse.push({ symbol: sym, bars: cleaned, integrity: report });
      }
    } catch {
      // Continue universe construction
    }
  }

  // 3. S2 NSE Cross-Sectional Long-Only Universe
  const nseUniverseSyms = [
    'RELIANCE.NS',
    'TCS.NS',
    'INFY.NS',
    'HDFCBANK.NS',
    'ICICIBANK.NS',
    'SBIN.NS',
    'BHARTIARTL.NS',
    'ITC.NS',
    'LT.NS',
    'KOTAKBANK.NS',
  ];
  const s2NseUniverse: HistoricalUniverseData['s2NseUniverse'] = [];
  for (const sym of nseUniverseSyms) {
    try {
      const existing = s1Assets.find((a) => a.symbol === sym);
      const raw = existing ? existing.bars : await fetchYahooDailyBars(sym, '5y');
      const { cleaned, report } = auditBarIntegrity(sym, 'yahoo_finance', raw, 'nse');
      if (cleaned.length >= 250) {
        s2NseUniverse.push({ symbol: sym, bars: cleaned, integrity: report });
      }
    } catch {
      // Continue NSE universe
    }
  }

  // 4. S4 Pairs (BTC-ETH, ETH-SOL, TCS-INFY)
  const getBars = (sym: string): OhlcvBar[] =>
    s1Assets.find((a) => a.symbol === sym)?.bars ??
    s2CryptoUniverse.find((a) => a.symbol === sym)?.bars ??
    s2NseUniverse.find((a) => a.symbol === sym)?.bars ??
    [];

  const s4Pairs: HistoricalUniverseData['s4Pairs'] = [];
  if (getBars('BTCUSDT').length > 200 && getBars('ETHUSDT').length > 200) {
    s4Pairs.push({
      pairId: 'BTCUSDT/ETHUSDT',
      legA: 'ETHUSDT',
      legB: 'BTCUSDT',
      market: 'crypto',
      costBpsPerSide: 12,
      barsA: getBars('ETHUSDT'),
      barsB: getBars('BTCUSDT'),
    });
  }
  if (getBars('ETHUSDT').length > 200 && getBars('SOLUSDT').length > 200) {
    s4Pairs.push({
      pairId: 'SOLUSDT/ETHUSDT',
      legA: 'SOLUSDT',
      legB: 'ETHUSDT',
      market: 'crypto',
      costBpsPerSide: 12,
      barsA: getBars('SOLUSDT'),
      barsB: getBars('ETHUSDT'),
    });
  }
  if (getBars('TCS.NS').length > 200 && getBars('INFY.NS').length > 200) {
    s4Pairs.push({
      pairId: 'TCS.NS/INFY.NS',
      legA: 'TCS.NS',
      legB: 'INFY.NS',
      market: 'nse',
      costBpsPerSide: 30,
      barsA: getBars('TCS.NS'),
      barsB: getBars('INFY.NS'),
    });
  }

  // 5. S5 Funding Carry + 1m information bars + Derivatives OI/LS/Taker + Coin Metrics on-chain
  const btcBars = getBars('BTCUSDT');
  const [fundingRates, btc1mBars, derivsMetrics, onChainMetrics] = await Promise.all([
    fetchBinanceFundingHistory('BTCUSDT'),
    fetchBinance1mBars('BTCUSDT', 1000),
    fetchBinanceDerivsHistory('BTCUSDT'),
    fetchCoinMetricsBtc(),
  ]);

  const fundingReport: DataIntegrityReport = {
    symbol: 'BTCUSDT_PERP_FUNDING',
    source: 'binance_fapi',
    interval: '8h',
    barCount: fundingRates.length,
    startIso:
      fundingRates.length > 0
        ? new Date(fundingRates[0].fundingTime).toISOString().slice(0, 10)
        : 'N/A',
    endIso:
      fundingRates.length > 0
        ? new Date(fundingRates[fundingRates.length - 1].fundingTime).toISOString().slice(0, 10)
        : 'N/A',
    duplicateTimestamps: 0,
    nonChronological: 0,
    badOhlcBars: 0,
    zeroVolumeBars: 0,
    gapCount: 0,
    extremeMoveFlags: 0,
    warnings: ['Requires CEX perp custody; auto-deleveraging & basis blowout risks apply.'],
    clean: fundingRates.length >= 200,
  };

  const versionDigest = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        btcCount: btcBars.length,
        btcLast: btcBars[btcBars.length - 1]?.openTime ?? 0,
        fundCount: fundingRates.length,
        derivsCount: derivsMetrics.length,
        onChainCount: onChainMetrics.length,
      })
    )
    .digest('hex')
    .slice(0, 8);

  const endIso =
    btcBars.length > 0 ? new Date(btcBars[btcBars.length - 1].openTime).toISOString().slice(0, 10) : 'na';
  const datasetVersion = `QLX3-${endIso}-b${btcBars.length}-${versionDigest}`;

  return {
    s1Assets,
    s2CryptoUniverse,
    s2NseUniverse,
    s4Pairs,
    s5Funding: {
      symbol: 'BTCUSDT',
      spotBars: btcBars,
      fundingRates,
      integrity: fundingReport,
    },
    datasetVersion,
    btc1mBars,
    derivsMetrics,
    onChainMetrics,
  };
}

