import fs from 'node:fs';
import path from 'node:path';
import {
  fetchBinanceDerivsHistory,
  fetchBinanceFundingHistory,
  fetchCoinMetricsBtc,
} from '../src/quant/dataPipeline';

async function syncDerivativesAndOnChain(): Promise<void> {
  const outDir = path.resolve(process.cwd(), 'data_store', 'raw', 'binance_metrics');
  fs.mkdirSync(outDir, { recursive: true });
  const dateStamp = new Date().toISOString().slice(0, 10);

  const [funding, derivs, onChain] = await Promise.all([
    fetchBinanceFundingHistory('BTCUSDT', false).catch(() => []),
    fetchBinanceDerivsHistory('BTCUSDT', false).catch(() => []),
    fetchCoinMetricsBtc(false).catch(() => []),
  ]);

  const snapshot = {
    syncedAtUtc: new Date().toISOString(),
    symbol: 'BTCUSDT',
    fundingCount: funding.length,
    derivsCount: derivs.length,
    onChainCount: onChain.length,
    latestFunding: funding[funding.length - 1] ?? null,
    latestDerivs: derivs[derivs.length - 1] ?? null,
    latestOnChain: onChain[onChain.length - 1] ?? null,
  };

  fs.writeFileSync(
    path.join(outDir, `btc_derivs_${dateStamp}.json`),
    JSON.stringify({ snapshot, derivs, funding: funding.slice(-90), onChain: onChain.slice(-365) }, null, 2),
    'utf8'
  );
  console.log(
    `[QuantLab X] Synced derivatives (${derivs.length} OI/LS/taker rows), funding (${funding.length} prints), on-chain (${onChain.length} days) -> ${dateStamp}`
  );
}

syncDerivativesAndOnChain().catch((err) => {
  console.error('[QuantLab X] Derivatives sync failed:', err);
  process.exit(1);
});
