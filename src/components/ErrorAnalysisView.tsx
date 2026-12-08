import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ExperimentResult, LAND_COVER_CLASSES } from '../engine/types';
import { pixelToCoords, renderErrorMapLayer } from '../engine/rendering';

interface ErrorAnalysisViewProps {
  result: ExperimentResult;
}

export function ErrorAnalysisView({ result }: ErrorAnalysisViewProps) {
  const { scene, errorMap, predA, predB, mcnemar, distanceBins, classGainLoss, config } = result;
  const { width, height, originEasting, originNorthing, resolutionMeters } = scene.meta;

  const [visibleCodes, setVisibleCodes] = useState({
    bothCorrect: true,
    m1Gains: true,
    m1Hurts: true,
    bothWrong: true,
  });
  const [onlyTestBlocks, setOnlyTestBlocks] = useState(true);
  const [hoverPx, setHoverPx] = useState<{ x: number; y: number }>({
    x: Math.floor(width * 0.62),
    y: Math.floor(height * 0.32),
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const imgData = useMemo(
    () => renderErrorMapLayer(errorMap, scene.blockRoles, width, height, visibleCodes, onlyTestBlocks),
    [errorMap, scene.blockRoles, width, height, visibleCodes, onlyTestBlocks]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.putImageData(imgData, 0, 0);
  }, [imgData, width, height]);

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * width)));
    const y = Math.max(0, Math.min(height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * height)));
    setHoverPx({ x, y });
  };

  const idx = hoverPx.y * width + hoverPx.x;
  const coords = pixelToCoords(hoverPx.x, hoverPx.y, originEasting, originNorthing, resolutionMeters);
  const trueCls = LAND_COVER_CLASSES[scene.labels[idx]];
  const clsA = predA[idx] === 255 ? null : LAND_COVER_CLASSES[predA[idx]];
  const clsB = predB[idx] === 255 ? null : LAND_COVER_CLASSES[predB[idx]];
  const errCode = errorMap[idx];

  const totalTest =
    mcnemar.bothCorrect + mcnemar.onlyModelBCorrect + mcnemar.onlyModelACorrect + mcnemar.bothWrong;

  const pctOfTest = (n: number) => (totalTest > 0 ? ((n / totalTest) * 100).toFixed(2) : '0.00');

  // Dynamic y-bounds for Distance-to-Boundary SVG chart
  const allAccs = distanceBins.flatMap((b) => (b.count > 0 ? [b.modelAAccuracy, b.modelBAccuracy] : []));
  const minAcc = Math.max(0, Math.floor((Math.min(...allAccs, 0.5) - 0.08) * 10) / 10);
  const maxAcc = 1.0;

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      {/* Main Split: 4-Way Error Map + Diagnostic Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] gap-6 items-start">
        {/* Left: Interactive 4-Way Spatial Error Map */}
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-slate-100">
            <div>
              <h1 className="text-base font-semibold text-slate-900">
                4-Way Spatial Disagreement &amp; Error Map
              </h1>
              <p className="text-xs text-slate-500 mt-0.5">
                Inspect exactly where {config.windowSize}×{config.windowSize} spatial context rescues noisy pixels (Teal) vs. where smoothing degrades thin features (Red).
              </p>
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none whitespace-nowrap">
              <input
                type="checkbox"
                checked={onlyTestBlocks}
                onChange={(e) => setOnlyTestBlocks(e.target.checked)}
                className="rounded border-slate-300 text-blue-700"
              />
              <span>Held-Out Test Blocks Only</span>
            </label>
          </div>

          {/* Interactive Error Category Filters */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            {[
              {
                key: 'm1Gains' as const,
                label: 'Model B Gains',
                sub: `${mcnemar.onlyModelBCorrect.toLocaleString()} px (${pctOfTest(mcnemar.onlyModelBCorrect)}%)`,
                color: '#0D9488',
              },
              {
                key: 'm1Hurts' as const,
                label: 'Model B Hurts',
                sub: `${mcnemar.onlyModelACorrect.toLocaleString()} px (${pctOfTest(mcnemar.onlyModelACorrect)}%)`,
                color: '#DC2626',
              },
              {
                key: 'bothWrong' as const,
                label: 'Both Wrong',
                sub: `${mcnemar.bothWrong.toLocaleString()} px (${pctOfTest(mcnemar.bothWrong)}%)`,
                color: '#D97706',
              },
              {
                key: 'bothCorrect' as const,
                label: 'Both Correct',
                sub: `${mcnemar.bothCorrect.toLocaleString()} px (${pctOfTest(mcnemar.bothCorrect)}%)`,
                color: '#CBD5E1',
              },
            ].map((item) => {
              const active = visibleCodes[item.key];
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() =>
                    setVisibleCodes((prev) => ({ ...prev, [item.key]: !prev[item.key] }))
                  }
                  className={`text-left p-2.5 rounded-md border transition-colors cursor-pointer ${
                    active
                      ? 'bg-slate-50 border-slate-300 text-slate-900'
                      : 'bg-white border-slate-200 text-slate-400 opacity-60'
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-medium">
                    <span
                      className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                      style={{ backgroundColor: item.color }}
                    />
                    <span className="truncate">{item.label}</span>
                  </div>
                  <div className="font-mono text-[11px] text-slate-500 tabular-nums mt-1">
                    {item.sub}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Interactive Error Map Canvas */}
          <div className="bg-slate-100 border border-slate-200 p-3 flex justify-center">
            <div
              className="relative w-full max-w-[500px] aspect-square cursor-crosshair select-none"
              onMouseMove={handleMove}
            >
              <canvas ref={canvasRef} className="w-full h-full block raster-pixelated" />
              <svg
                viewBox={`0 0 ${width} ${height}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                <rect
                  x={hoverPx.x - 1}
                  y={hoverPx.y - 1}
                  width={3}
                  height={3}
                  fill="none"
                  stroke="#0f172a"
                  strokeWidth={0.8}
                />
              </svg>
            </div>
          </div>

          {/* Live Error Probe Footer */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-100 text-xs">
            <div>
              <div className="text-[11px] text-slate-500">Coordinates (UTM 45N)</div>
              <div className="font-mono tabular-nums text-slate-900 mt-0.5">
                {coords.easting.toFixed(0)}E, {coords.northing.toFixed(0)}N
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Edge Distance</div>
              <div className="font-mono tabular-nums text-slate-900 mt-0.5">
                {scene.boundaryDistanceMeters[idx].toFixed(0)} m
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">True → M0 / M1</div>
              <div className="font-mono text-slate-900 mt-0.5">
                {trueCls.shortName} → {clsA?.shortName ?? 'NaN'} / {clsB?.shortName ?? 'NaN'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Error Class</div>
              <div
                className={`font-medium mt-0.5 ${
                  errCode === 1
                    ? 'text-teal-700'
                    : errCode === 2
                    ? 'text-rose-700'
                    : errCode === 3
                    ? 'text-amber-700'
                    : 'text-slate-600'
                }`}
              >
                {errCode === 0
                  ? 'Both Correct'
                  : errCode === 1
                  ? 'Model B Gains'
                  : errCode === 2
                  ? 'Model B Hurts'
                  : errCode === 3
                  ? 'Both Wrong'
                  : 'Masked'}
              </div>
            </div>
          </div>
        </section>

        {/* Right Column: Boundary Distance Decay Curve + Per-Class Net Gain/Loss */}
        <div className="space-y-6">
          {/* Distance-to-Boundary Accuracy Curve */}
          <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Classification Accuracy vs. Distance to Class Boundary
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Euclidean distance transform on reference labels separates mixed edge pixels (0 m) from patch interiors (&gt; 40 m).
                </p>
              </div>
            </div>

            <svg viewBox="0 0 520 230" className="w-full h-auto bg-slate-50 border border-slate-200 rounded-sm">
              {/* Horizontal Gridlines */}
              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const val = minAcc + frac * (maxAcc - minAcc);
                const y = 185 - frac * 155;
                return (
                  <g key={frac}>
                    <line x1={52} y1={y} x2={495} y2={y} stroke="#e2e8f0" strokeWidth={1} />
                    <text
                      x={45}
                      y={y + 3.5}
                      textAnchor="end"
                      fill="#64748b"
                      fontSize={9.5}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {(val * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}

              {/* Model A Dashed Line */}
              <polyline
                fill="none"
                stroke="#64748b"
                strokeWidth={2}
                strokeDasharray="5 4"
                points={distanceBins
                  .map((b, i) => {
                    const x = 85 + i * 95;
                    const y = 185 - ((b.modelAAccuracy - minAcc) / Math.max(0.01, maxAcc - minAcc)) * 155;
                    return `${x},${Math.max(25, Math.min(185, y))}`;
                  })
                  .join(' ')}
              />

              {/* Model B Solid Line */}
              <polyline
                fill="none"
                stroke="#1d4ed8"
                strokeWidth={2.4}
                points={distanceBins
                  .map((b, i) => {
                    const x = 85 + i * 95;
                    const y = 185 - ((b.modelBAccuracy - minAcc) / Math.max(0.01, maxAcc - minAcc)) * 155;
                    return `${x},${Math.max(25, Math.min(185, y))}`;
                  })
                  .join(' ')}
              />

              {/* Points & Labels */}
              {distanceBins.map((b, i) => {
                const x = 85 + i * 95;
                const yA = Math.max(25, Math.min(185, 185 - ((b.modelAAccuracy - minAcc) / Math.max(0.01, maxAcc - minAcc)) * 155));
                const yB = Math.max(25, Math.min(185, 185 - ((b.modelBAccuracy - minAcc) / Math.max(0.01, maxAcc - minAcc)) * 155));
                return (
                  <g key={b.label}>
                    <circle cx={x} cy={yA} r={3.5} fill="#64748b" stroke="#ffffff" strokeWidth={1} />
                    <circle cx={x} cy={yB} r={4} fill="#1d4ed8" stroke="#ffffff" strokeWidth={1.2} />
                    <text
                      x={x}
                      y={204}
                      textAnchor="middle"
                      fill="#334155"
                      fontSize={9.5}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {b.label}
                    </text>
                    <text
                      x={x}
                      y={218}
                      textAnchor="middle"
                      fill="#64748b"
                      fontSize={8.5}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      n={b.count}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-slate-600">
              <div className="flex items-center gap-5">
                <span className="inline-flex items-center gap-2">
                  <span className="w-5 border-t-2 border-dashed border-slate-500 inline-block" />
                  <span>Model A (Spectral-Only)</span>
                </span>
                <span className="inline-flex items-center gap-2">
                  <span className="w-5 border-t-2 border-blue-700 inline-block" />
                  <span>Model B (Spatial Context {config.windowSize}×{config.windowSize})</span>
                </span>
              </div>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                Edge Δ: {distanceBins[0] ? `${distanceBins[0].delta >= 0 ? '+' : ''}${(distanceBins[0].delta * 100).toFixed(1)} pp` : '—'}
              </span>
            </div>
          </section>

          {/* Per-Class Net Gain / Loss Table */}
          <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Per-Class Net Pixel Gains vs. Smoothing Losses (Held-Out Test)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Tests H1 directly: narrow linear features (canals, rural link roads) often experience higher &ldquo;Model B Hurts&rdquo; rates as window size k increases.
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 text-left font-medium">Class</th>
                    <th className="py-2 px-2 text-right font-medium">Test px</th>
                    <th className="py-2 px-2 text-right font-medium text-teal-700">M1 Gains</th>
                    <th className="py-2 px-2 text-right font-medium text-rose-700">M1 Hurts</th>
                    <th className="py-2 pl-2 text-right font-medium">Net Δ px</th>
                  </tr>
                </thead>
                <tbody className="font-mono tabular-nums divide-y divide-slate-100">
                  {classGainLoss.map((row) => {
                    const cls = LAND_COVER_CLASSES[row.classId];
                    const pos = row.netGain > 0;
                    const neg = row.netGain < 0;
                    return (
                      <tr key={row.classId} className="hover:bg-slate-50">
                        <td className="py-2.5 font-sans font-medium text-slate-900 whitespace-nowrap">
                          <span className="inline-flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-[2px]"
                              style={{ backgroundColor: cls.color }}
                            />
                            {cls.name}
                          </span>
                        </td>
                        <td className="py-2.5 px-2 text-right text-slate-600">
                          {row.testPixels.toLocaleString()}
                        </td>
                        <td className="py-2.5 px-2 text-right text-teal-700">
                          +{row.modelBGains.toLocaleString()}
                        </td>
                        <td className="py-2.5 px-2 text-right text-rose-700">
                          −{row.modelBHurts.toLocaleString()}
                        </td>
                        <td
                          className={`py-2.5 pl-2 text-right font-semibold ${
                            pos ? 'text-teal-700' : neg ? 'text-rose-700' : 'text-slate-600'
                          }`}
                        >
                          {row.netGain > 0 ? '+' : ''}
                          {row.netGain.toLocaleString()} ({row.netGainPct >= 0 ? '+' : ''}
                          {row.netGainPct.toFixed(1)}%)
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
