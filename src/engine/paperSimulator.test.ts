import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_CONFIG,
  PaperSimulator,
  checkSessionStop,
  percentile,
  simplifyTradeReason,
  validateConfig,
} from './paperSimulator';

test('warmup requires 30 trades before computing Z-score or opening positions', () => {
  const sim = new PaperSimulator({ ...DEFAULT_CONFIG, strategyMode: 'zscore' });
  sim.updateBook(90000, 90001);

  for (let i = 0; i < 29; i++) {
    sim.onTrade(90000 + (i % 2 === 0 ? 1 : -1), 1700000000000 + i * 100);
  }

  assert.equal(sim.prices.length, 29);
  assert.equal(sim.zscore, null);
  assert.equal(sim.position, null);
  assert.equal(sim.trades.length, 0);

  sim.onTrade(90000, 1700000003000);
  assert.equal(sim.prices.length, 30);
  assert.notEqual(sim.zscore, null);
});

test('opens simulated long entry when Z-score <= -entryZ and spread is within cap', () => {
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    harshEdgeGate: false,
    paperBudget: 50,
    tradeSize: 10,
    entryZ: 1.8,
    feeBps: 10,
    slippageBps: 2,
    maxSpreadBps: 20,
  });

  sim.updateBook(90000, 90002); // ~0.22 bps spread
  for (let i = 0; i < 30; i++) {
    sim.onTrade(90000 + (i % 2 === 0 ? 5 : -5), 1700000000000 + i * 100);
  }

  // Sharp drop to push Z-score well below -1.8
  sim.updateBook(89920, 89922);
  sim.onTrade(89920, 1700000004000);

  assert.ok(sim.zscore !== null && sim.zscore <= -1.8);
  assert.ok(sim.position !== null);
  assert.equal(sim.trades.length, 1);
  assert.equal(sim.trades[0].side, 'BUY (paper)');
  assert.equal(sim.lastSignal, 'Simulated long entry opened');
  assert.ok(sim.cash < 50);
});

test('skips entry when spread exceeds maxSpreadBps', () => {
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    harshEdgeGate: false,
    maxSpreadBps: 5,
    entryZ: 1.5,
  });

  // 100 bps wide spread
  sim.updateBook(90000, 90900);
  for (let i = 0; i < 30; i++) {
    sim.onTrade(90000 + (i % 2 === 0 ? 5 : -5), 1700000000000 + i * 100);
  }

  sim.onTrade(89900, 1700000005000);
  assert.equal(sim.position, null);
  assert.equal(sim.trades.length, 0);
  assert.match(sim.lastSignal, /Entry skipped: spread .* exceeds limit/);
});

test('closes position on Z-score recovery and accounts for fees and slippage', () => {
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    harshEdgeGate: false,
    paperBudget: 100,
    tradeSize: 20,
    entryZ: 1.5,
    exitZ: 0.1,
    perTradeTakeProfit: 50,
    perTradeStopLoss: 50,
    feeBps: 10,
    slippageBps: 2,
  });

  sim.updateBook(90000, 90001);
  for (let i = 0; i < 30; i++) {
    sim.onTrade(90000 + (i % 2 === 0 ? 4 : -4), 1700000000000 + i * 100);
  }

  sim.updateBook(89950, 89951);
  sim.onTrade(89950, 1700000004000);
  assert.ok(sim.position !== null);

  // Price recovers above rolling mean -> zscore >= 0.1
  sim.updateBook(90020, 90021);
  sim.onTrade(90020, 1700000005000);

  assert.equal(sim.position, null);
  assert.equal(sim.trades.length, 2);
  assert.equal(sim.trades[1].side, 'SELL (paper)');
  assert.equal(sim.trades[1].positionAction, 'CLOSE_LONG');
  assert.equal(sim.trades[1].reason, 'Z-score long recovery');
  assert.ok(sim.realizedPnl !== 0);
});

test('closes position on per-trade take profit and stop loss limits', () => {
  const simTp = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    harshEdgeGate: false,
    paperBudget: 100,
    tradeSize: 50,
    entryZ: 1.5,
    exitZ: 5.0,
    perTradeTakeProfit: 0.25,
    perTradeStopLoss: 0.25,
  });

  simTp.updateBook(10000, 10001);
  for (let i = 0; i < 30; i++) {
    simTp.onTrade(10000 + (i % 2 === 0 ? 1 : -1), 1700000000000 + i * 100);
  }
  simTp.updateBook(9990, 9991);
  simTp.onTrade(9990, 1700000004000);
  assert.ok(simTp.position !== null);

  simTp.updateBook(10150, 10151);
  simTp.onTrade(10150, 1700000005000);
  assert.equal(simTp.position, null);
  assert.equal(simTp.trades[1].reason, 'per-trade paper profit target');

  const simSl = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    harshEdgeGate: false,
    paperBudget: 100,
    tradeSize: 50,
    entryZ: 1.5,
    exitZ: 5.0,
    perTradeTakeProfit: 5.0,
    perTradeStopLoss: 0.25,
  });
  simSl.updateBook(10000, 10001);
  for (let i = 0; i < 30; i++) {
    simSl.onTrade(10000 + (i % 2 === 0 ? 1 : -1), 1700000000000 + i * 100);
  }
  simSl.updateBook(9990, 9991);
  simSl.onTrade(9990, 1700000004000);
  assert.ok(simSl.position !== null);

  simSl.updateBook(9850, 9851);
  simSl.onTrade(9850, 1700000005000);
  assert.equal(simSl.position, null);
  assert.equal(simSl.trades[1].reason, 'per-trade paper loss limit');
});

test('supports bidirectional Short entries, profits on price drop, and respects directionMode', () => {
  const sim = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    harshEdgeGate: false,
    directionMode: 'both',
    paperBudget: 100,
    tradeSize: 50,
    entryZ: 1.5,
    exitZ: 0.1,
    perTradeTakeProfit: 50,
    perTradeStopLoss: 50,
    feeBps: 5,
    slippageBps: 0,
  });

  sim.updateBook(10000, 10001);
  for (let i = 0; i < 30; i++) {
    sim.onTrade(10000 + (i % 2 === 0 ? 1 : -1), 1700000000000 + i * 100);
  }

  // Price spikes upward -> Z >= +1.5 -> opens SHORT
  sim.updateBook(10060, 10061);
  sim.onTrade(10060, 1700000004000);
  assert.ok(sim.position !== null);
  assert.equal(sim.position.side, 'short');
  assert.equal(sim.trades[0].positionAction, 'OPEN_SHORT');

  // Price drops below entry & mean -> profitable SHORT cover
  sim.updateBook(9900, 9901);
  sim.onTrade(9900, 1700000005000);
  assert.equal(sim.position, null);
  assert.equal(sim.trades.length, 2);
  assert.equal(sim.trades[1].positionAction, 'CLOSE_SHORT');
  assert.ok(sim.realizedPnl > 0.5);
  assert.ok(Math.abs(sim.equity() - (100 + sim.realizedPnl)) < 1e-6);

  // Direction filter: long-only ignores short spike
  const simLongOnly = new PaperSimulator({
    ...DEFAULT_CONFIG,
    strategyMode: 'zscore',
    directionMode: 'long',
    entryZ: 1.5,
  });
  simLongOnly.updateBook(10000, 10001);
  for (let i = 0; i < 30; i++) {
    simLongOnly.onTrade(10000 + (i % 2 === 0 ? 1 : -1), 1700000000000 + i * 100);
  }
  simLongOnly.updateBook(10060, 10061);
  simLongOnly.onTrade(10060, 1700000004000);
  assert.equal(simLongOnly.position, null);
});

test('percentile and session stop helpers work accurately', () => {
  assert.equal(percentile([], 0.5), null);
  assert.equal(percentile([10, 20, 30, 40, 50], 0.5), 30);
  assert.equal(percentile([50, 10, 40, 20, 30], 0.95), 50);

  assert.equal(checkSessionStop(2.0, 2.0, -2.0), 'Session profit target reached');
  assert.equal(checkSessionStop(-2.0, 2.0, -2.0), 'Session loss limit reached');
  assert.equal(checkSessionStop(0.5, 2.0, -2.0), null);
  assert.equal(validateConfig(DEFAULT_CONFIG), null);
  assert.notEqual(validateConfig({ ...DEFAULT_CONFIG, paperBudget: 1 }), null);

  assert.equal(simplifyTradeReason('Z-score -1.95 <= -1.80', 'BUY (paper)', 'OPEN_LONG'), 'Bought short-term price dip');
  assert.equal(simplifyTradeReason('Z-score +1.95 >= +1.80', 'SELL (paper)', 'OPEN_SHORT'), 'Shorted short-term price spike');
  assert.equal(simplifyTradeReason('per-trade paper profit target', 'BUY (paper)', 'CLOSE_SHORT'), 'Short hit profit target');
  assert.equal(simplifyTradeReason('per-trade paper profit target', 'SELL (paper)', 'CLOSE_LONG'), 'Hit profit target');
  assert.equal(simplifyTradeReason('HFT order-flow long exit (alpha -0.26)', 'SELL (paper)', 'CLOSE_LONG'), 'Selling pressure detected');
});
