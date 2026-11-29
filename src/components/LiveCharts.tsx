import { useEffect, useRef, useState } from 'react';
import type { ChartPoint, StrategyMode } from '../engine/types';

interface LiveChartsProps {
  points: ChartPoint[];
  strategyMode: StrategyMode;
  entryZ: number;
  exitZ: number;
  hftEntryAlpha: number;
  hftExitAlpha: number;
}

function drawPriceChart(
  canvas: HTMLCanvasElement,
  points: ChartPoint[],
  hoverIndex: number | null
) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);
  const width = rect.width;
  const height = rect.height;

  ctx.clearRect(0, 0, width, height);

  if (points.length < 2) {
    ctx.restore();
    return;
  }

  const padLeft = 64;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 22;
  const plotW = Math.max(10, width - padLeft - padRight);
  const plotH = Math.max(10, height - padTop - padBottom);

  let minVal = Infinity;
  let maxVal = -Infinity;
  for (const pt of points) {
    if (pt.price < minVal) minVal = pt.price;
    if (pt.price > maxVal) maxVal = pt.price;
    if (pt.mean !== null) {
      if (pt.mean < minVal) minVal = pt.mean;
      if (pt.mean > maxVal) maxVal = pt.mean;
    }
  }
  const span = Math.max(maxVal - minVal, 1.0);
  minVal -= span * 0.1;
  maxVal += span * 0.1;

  const toX = (i: number) =>
    padLeft + (i / Math.max(1, points.length - 1)) * plotW;
  const toY = (val: number) =>
    padTop + ((maxVal - val) / (maxVal - minVal)) * plotH;

  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#64748b';
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  const gridSteps = 4;
  for (let i = 0; i <= gridSteps; i++) {
    const frac = i / gridSteps;
    const val = maxVal - frac * (maxVal - minVal);
    const y = padTop + frac * plotH;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(1), padLeft - 8, y);
  }

  // Rolling mean line
  ctx.strokeStyle = '#94a3b8';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  let startedMean = false;
  for (let i = 0; i < points.length; i++) {
    const m = points[i].mean;
    if (m === null) continue;
    const x = toX(i);
    const y = toY(m);
    if (!startedMean) {
      ctx.moveTo(x, y);
      startedMean = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Subtle area fill under price line
  ctx.fillStyle = 'rgba(15, 23, 42, 0.04)';
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const x = toX(i);
    const y = toY(points[i].price);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.lineTo(toX(points.length - 1), padTop + plotH);
  ctx.lineTo(toX(0), padTop + plotH);
  ctx.closePath();
  ctx.fill();

  // Price line
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < points.length; i++) {
    const x = toX(i);
    const y = toY(points[i].price);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Paper execution markers
  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    if (!pt.markerSide) continue;
    const x = toX(i);
    const y = toY(pt.price);
    const isBuy = pt.markerSide === 'BUY' || pt.markerSide === 'COVER';
    ctx.fillStyle = isBuy ? '#16a34a' : '#dc2626';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (isBuy) {
      ctx.moveTo(x, y - 7);
      ctx.lineTo(x - 5.5, y + 4);
      ctx.lineTo(x + 5.5, y + 4);
    } else {
      ctx.moveTo(x, y + 7);
      ctx.lineTo(x - 5.5, y - 4);
      ctx.lineTo(x + 5.5, y - 4);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < points.length) {
    const hx = toX(hoverIndex);
    const hy = toY(points[hoverIndex].price);
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, padTop);
    ctx.lineTo(hx, padTop + plotH);
    ctx.stroke();

    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(hx, hy, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

function drawOscillatorChart(
  canvas: HTMLCanvasElement,
  points: ChartPoint[],
  strategyMode: StrategyMode,
  entryZ: number,
  exitZ: number,
  hftEntryAlpha: number,
  hftExitAlpha: number,
  hoverIndex: number | null
) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width === 0 || rect.height === 0) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);
  const width = rect.width;
  const height = rect.height;
  ctx.clearRect(0, 0, width, height);

  const isZMode = strategyMode === 'zscore';
  const validCount = points.filter((p) => (isZMode ? p.zscore !== null : p.alpha !== null)).length;
  if (validCount < 2) {
    ctx.restore();
    return;
  }

  const padLeft = 46;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 22;
  const plotW = Math.max(10, width - padLeft - padRight);
  const plotH = Math.max(10, height - padTop - padBottom);

  let minV = isZMode ? -Math.max(2.5, entryZ + 0.6) : -1.0;
  let maxV = isZMode ? Math.max(2.0, exitZ + 1.0) : 1.0;
  if (isZMode) {
    for (const pt of points) {
      if (pt.zscore !== null) {
        if (pt.zscore < minV) minV = pt.zscore - 0.3;
        if (pt.zscore > maxV) maxV = pt.zscore + 0.3;
      }
    }
  }

  const toX = (i: number) =>
    padLeft + (i / Math.max(1, points.length - 1)) * plotW;
  const toY = (val: number) =>
    padTop + ((maxV - val) / (maxV - minV)) * plotH;

  ctx.lineWidth = 1;
  ctx.fillStyle = '#64748b';
  ctx.font = '11px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  for (const level of [maxV, 0, minV]) {
    const y = toY(level);
    ctx.strokeStyle = level === 0 ? '#cbd5e1' : '#e2e8f0';
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    ctx.fillText(level.toFixed(1), padLeft - 8, y);
  }

  const entryLine = isZMode ? -entryZ : hftEntryAlpha;
  const exitLine = isZMode ? exitZ : hftExitAlpha;

  const entryY = toY(entryLine);
  ctx.strokeStyle = '#16a34a';
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(padLeft, entryY);
  ctx.lineTo(width - padRight, entryY);
  ctx.stroke();

  const exitY = toY(exitLine);
  ctx.strokeStyle = '#d97706';
  ctx.beginPath();
  ctx.moveTo(padLeft, exitY);
  ctx.lineTo(width - padRight, exitY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = '#2563eb';
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < points.length; i++) {
    const val = isZMode ? points[i].zscore : points[i].alpha;
    if (val === null) continue;
    const x = toX(i);
    const y = toY(val);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();

  if (hoverIndex !== null && hoverIndex >= 0 && hoverIndex < points.length) {
    const val = isZMode ? points[hoverIndex].zscore : points[hoverIndex].alpha;
    if (val !== null) {
      const hx = toX(hoverIndex);
      const hy = toY(val);
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, padTop);
      ctx.lineTo(hx, padTop + plotH);
      ctx.stroke();

      ctx.fillStyle = '#2563eb';
      ctx.beginPath();
      ctx.arc(hx, hy, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.restore();
}

export function LiveCharts({
  points,
  strategyMode,
  entryZ,
  exitZ,
  hftEntryAlpha,
  hftExitAlpha,
}: LiveChartsProps) {
  const priceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const oscCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);

  useEffect(() => {
    if (priceCanvasRef.current) {
      drawPriceChart(priceCanvasRef.current, points, hoverIndex);
    }
    if (oscCanvasRef.current) {
      drawOscillatorChart(
        oscCanvasRef.current,
        points,
        strategyMode,
        entryZ,
        exitZ,
        hftEntryAlpha,
        hftExitAlpha,
        hoverIndex
      );
    }
  }, [points, strategyMode, entryZ, exitZ, hftEntryAlpha, hftExitAlpha, hoverIndex]);

  useEffect(() => {
    const handleResize = () => {
      if (priceCanvasRef.current) {
        drawPriceChart(priceCanvasRef.current, points, hoverIndex);
      }
      if (oscCanvasRef.current) {
        drawOscillatorChart(
          oscCanvasRef.current,
          points,
          strategyMode,
          entryZ,
          exitZ,
          hftEntryAlpha,
          hftExitAlpha,
          hoverIndex
        );
      }
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [points, strategyMode, entryZ, exitZ, hftEntryAlpha, hftExitAlpha, hoverIndex]);

  const handlePointerMove = (
    e: React.PointerEvent<HTMLCanvasElement>,
    padLeft: number,
    padRight: number
  ) => {
    if (points.length < 2) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const plotW = Math.max(1, rect.width - padLeft - padRight);
    const relX = Math.max(0, Math.min(plotW, e.clientX - rect.left - padLeft));
    const idx = Math.round((relX / plotW) * (points.length - 1));
    setHoverIndex(idx);
  };

  const hoveredPoint =
    hoverIndex !== null && hoverIndex >= 0 && hoverIndex < points.length
      ? points[hoverIndex]
      : null;

  const isZMode = strategyMode === 'zscore';
  const hasOscPoints =
    points.filter((p) => (isZMode ? p.zscore !== null : p.alpha !== null)).length >= 2;

  return (
    <section
      id="charts"
      aria-label="Live price and oscillator charts"
      className="grid grid-cols-1 xl:grid-cols-12 gap-4"
    >
      <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Trade price &amp; 120-tick rolling mean
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {hoveredPoint
                ? `Price ${hoveredPoint.price.toFixed(2)} · Mean ${
                    hoveredPoint.mean !== null ? hoveredPoint.mean.toFixed(2) : '—'
                  }`
                : 'Solid: last trade · Dashed: rolling mean · Triangles: paper fills'}
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-slate-900 inline-block" aria-hidden="true" />
              Price
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-slate-400 inline-block" aria-hidden="true" />
              Mean
            </span>
          </div>
        </div>

        <div className="relative h-[210px] mt-2.5">
          {points.length < 2 ? (
            <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-500">
              Start a paper session to stream live BTCUSDT trades onto the price tape.
            </div>
          ) : null}
          <canvas
            ref={priceCanvasRef}
            data-testid="price-chart-canvas"
            onPointerMove={(e) => handlePointerMove(e, 64, 14)}
            onPointerLeave={() => setHoverIndex(null)}
            className="w-full h-full block"
          />
        </div>
      </div>

      <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-100">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              {isZMode
                ? 'Rolling Z-score oscillator'
                : strategyMode === 's1_tsmom' || strategyMode === 'vol_mom'
                  ? 'Vol-Targeted Momentum S1 weight'
                  : 'Quant microstructure alpha'}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {isZMode
                ? hoveredPoint && hoveredPoint.zscore !== null
                  ? `Z-score ${hoveredPoint.zscore.toFixed(3)}`
                  : `Entry <= -${entryZ.toFixed(1)} · Exit >= ${exitZ.toFixed(1)}`
                : hoveredPoint && hoveredPoint.alpha !== null
                  ? `${strategyMode === 's1_tsmom' || strategyMode === 'vol_mom' ? 'Weight' : 'Alpha'} ${hoveredPoint.alpha.toFixed(3)}`
                  : strategyMode === 's1_tsmom' || strategyMode === 'vol_mom'
                    ? 'Long >= +0.25 · Short <= -0.25 · Exit ±0.05 (20% Cap)'
                    : `Entry >= ${hftEntryAlpha.toFixed(2)} · Exit <= ${hftExitAlpha.toFixed(2)}`}
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-emerald-600 inline-block" aria-hidden="true" />
              Entry
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-0.5 bg-amber-600 inline-block" aria-hidden="true" />
              Exit
            </span>
          </div>
        </div>

        <div className="relative h-[210px] mt-2.5">
          {!hasOscPoints ? (
            <div className="absolute inset-0 flex items-center justify-center text-xs text-slate-500 text-center px-4">
              {isZMode
                ? 'Z-score plots automatically once 30 real trade observations are collected.'
                : strategyMode === 's1_tsmom' || strategyMode === 'vol_mom'
                  ? 'Vol-Targeted Momentum S1 plots after 24 real trade returns arrive.'
                  : 'Quant microstructure alpha plots as soon as live book and trade ticks arrive.'}
            </div>
          ) : null}
          <canvas
            ref={oscCanvasRef}
            data-testid="zscore-chart-canvas"
            onPointerMove={(e) => handlePointerMove(e, 46, 14)}
            onPointerLeave={() => setHoverIndex(null)}
            className="w-full h-full block"
          />
        </div>
      </div>
    </section>
  );
}
