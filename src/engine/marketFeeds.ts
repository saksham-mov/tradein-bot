import type { ConnectionState } from './types';

export const SYMBOL = 'BTCUSDT';
export const BINANCE_STREAM_URL =
  'wss://stream.binance.com:9443/stream?streams=btcusdt@trade/btcusdt@bookTicker/btcusdt@depth5@100ms';

export interface MarketFeedEvent {
  type: 'trade' | 'book' | 'depth';
  data: {
    p?: string | number;
    q?: string | number;
    m?: boolean;
    E?: number;
    b?: string | number;
    B?: string | number;
    a?: string | number;
    A?: string | number;
    bids?: [string | number, string | number][];
    asks?: [string | number, string | number][];
  };
  receivedPerfMs: number;
  receivedWallMs: number;
}

export interface MarketFeedHandle {
  start: () => void;
  stop: () => void;
  drain: (maxItems: number) => MarketFeedEvent[];
  getState: () => {
    connectionState: ConnectionState;
    lastError: string;
    messagesReceived: number;
    droppedCount: number;
    queueSize: number;
    lastMessagePerfMs: number | null;
  };
}

/**
 * Live read-only Binance Spot WebSocket client (trades, BBO bookTicker, L5 depth)
 * with bounded queue (20,000) and exponential backoff.
 */
export function createBinanceFeed(maxQueue = 20000): MarketFeedHandle {
  const queue: MarketFeedEvent[] = [];
  let ws: WebSocket | null = null;
  let stopped = true;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let backoffMs = 1000;

  let connectionState: ConnectionState = 'idle';
  let lastError = '';
  let messagesReceived = 0;
  let droppedCount = 0;
  let lastMessagePerfMs: number | null = null;

  function connect() {
    if (stopped) return;
    connectionState = messagesReceived > 0 ? 'reconnecting' : 'connecting';

    try {
      const socket = new WebSocket(BINANCE_STREAM_URL);
      ws = socket;

      socket.onopen = () => {
        if (stopped) {
          socket.close();
          return;
        }
        connectionState = 'connected';
        lastError = '';
        backoffMs = 1000;
      };

      socket.onmessage = (evt) => {
        if (stopped) return;
        try {
          const wrapper = JSON.parse(String(evt.data));
          const data = wrapper.data ?? wrapper;
          const stream = typeof wrapper.stream === 'string' ? wrapper.stream : '';

          let eventType: 'trade' | 'book' | 'depth' | null = null;
          if (stream.endsWith('@trade') || data?.e === 'trade') {
            eventType = 'trade';
          } else if (
            stream.includes('@depth5') ||
            (data && Array.isArray(data.bids) && Array.isArray(data.asks))
          ) {
            eventType = 'depth';
          } else if (
            stream.endsWith('@bookTicker') ||
            (data && 'b' in data && 'a' in data && 'B' in data && 'A' in data)
          ) {
            eventType = 'book';
          }
          if (!eventType) return;

          const nowPerf = performance.now();
          const nowWall = Date.now();
          messagesReceived += 1;
          lastMessagePerfMs = nowPerf;

          if (queue.length >= maxQueue) {
            droppedCount += 1;
          } else {
            queue.push({
              type: eventType,
              data,
              receivedPerfMs: nowPerf,
              receivedWallMs: nowWall,
            });
          }
        } catch (err) {
          lastError = `Message parse error: ${err instanceof Error ? err.message : String(err)}`;
        }
      };

      socket.onerror = () => {
        if (stopped) return;
        lastError =
          'Unable to connect to Binance live stream. Check network access and try again.';
      };

      socket.onclose = (evt) => {
        ws = null;
        if (stopped) {
          connectionState = 'stopped';
          return;
        }
        connectionState = 'reconnecting';
        if (!lastError && evt.code !== 1000) {
          lastError = `Stream closed (code ${evt.code}). Reconnecting in ${Math.round(backoffMs / 1000)}s...`;
        }
        reconnectTimer = setTimeout(() => {
          backoffMs = Math.min(backoffMs * 2, 20000);
          connect();
        }, backoffMs);
      };
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      connectionState = 'reconnecting';
      reconnectTimer = setTimeout(() => {
        backoffMs = Math.min(backoffMs * 2, 20000);
        connect();
      }, backoffMs);
    }
  }

  return {
    start() {
      stopped = false;
      queue.length = 0;
      messagesReceived = 0;
      droppedCount = 0;
      lastMessagePerfMs = null;
      lastError = '';
      backoffMs = 1000;
      connect();
    },
    stop() {
      stopped = true;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      if (ws) {
        try {
          ws.close(1000, 'Session stopped');
        } catch {
          // ignore close errors
        }
        ws = null;
      }
      connectionState = 'stopped';
    },
    drain(maxItems: number) {
      if (queue.length === 0) return [];
      const count = Math.min(maxItems, queue.length);
      return queue.splice(0, count);
    },
    getState() {
      const nowPerf = performance.now();
      let effectiveState = connectionState;
      if (
        connectionState === 'connected' &&
        lastMessagePerfMs !== null &&
        nowPerf - lastMessagePerfMs > 5000
      ) {
        effectiveState = 'stale';
      }
      return {
        connectionState: effectiveState,
        lastError,
        messagesReceived,
        droppedCount,
        queueSize: queue.length,
        lastMessagePerfMs,
      };
    },
  };
}
