import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import {
  ExplorerLayerId,
  ExperimentResult,
  LAND_COVER_CLASSES,
} from '../engine/types';
import { LAYER_LEGEND, pixelToCoords, renderExplorerLayer } from '../engine/rendering';

interface ExplorerViewProps {
  result: ExperimentResult;
}

interface LayerGroup {
  heading: string;
  items: Array<{ id: ExplorerLayerId; label: string; meta: string }>;
}

const LAYER_GROUPS: LayerGroup[] = [
  {
    heading: 'Optical Composites',
    items: [
      { id: 'trueColor', label: 'True Color RGB', meta: 'B4 · B3 · B2' },
      { id: 'falseColor', label: 'False Color Infrared', meta: 'B8 · B4 · B3' },
    ],
  },
  {
    heading: 'Spectral Indices (Model A)',
    items: [
      { id: 'ndvi', label: 'NDVI', meta: 'Vegetation vigor' },
      { id: 'mndwi', label: 'MNDWI', meta: 'Water / canals' },
      { id: 'ndbi', label: 'NDBI', meta: 'Built-up / roads' },
      { id: 'bsi', label: 'BSI', meta: 'Bare / fallow soil' },
    ],
  },
  {
    heading: 'Spatial Context (Model B)',
    items: [
      { id: 'ndviStd', label: 'Local NDVI Std Dev', meta: 'k×k heterogeneity' },
      { id: 'sobelNdvi', label: 'Sobel Edge Magnitude', meta: '|∇NDVI| boundaries' },
      { id: 'glcmContrast', label: 'Haralick GLCM Contrast', meta: '16-level NIR texture' },
    ],
  },
  {
    heading: 'Reference Labels',
    items: [{ id: 'reference', label: 'Land-Cover Ground Truth', meta: '5 WorldCover classes' }],
  },
];

const BAND_META = [
  { key: 'b2', label: 'B2', nm: 490 },
  { key: 'b3', label: 'B3', nm: 560 },
  { key: 'b4', label: 'B4', nm: 665 },
  { key: 'b8', label: 'B8', nm: 842 },
  { key: 'b11', label: 'B11', nm: 1610 },
  { key: 'b12', label: 'B12', nm: 2190 },
] as const;

export function ExplorerView({ result }: ExplorerViewProps) {
  const { scene, features } = result;
  const { width, height, originEasting, originNorthing, resolutionMeters } = scene.meta;

  const [activeLayer, setActiveLayer] = useState<ExplorerLayerId>('ndvi');
  const [showBlocks, setShowBlocks] = useState(true);
  const [showGraticule, setShowGraticule] = useState(true);
  const [showCloudOverlay, setShowCloudOverlay] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [hoverPx, setHoverPx] = useState<{ x: number; y: number } | null>(null);
  const [pinnedPx, setPinnedPx] = useState<{ x: number; y: number }>({
    x: Math.floor(width * 0.62),
    y: Math.floor(height * 0.34),
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const imageData = useMemo(
    () => renderExplorerLayer(scene, features, activeLayer, showCloudOverlay),
    [scene, features, activeLayer, showCloudOverlay]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(imageData, 0, 0);
  }, [imageData, width, height]);

  const activePx = hoverPx ?? pinnedPx;
  const activeIdx = activePx.y * width + activePx.x;
  const isMasked = scene.bands.cloudMask[activeIdx] === 1 || Number.isNaN(scene.bands.b4[activeIdx]);
  const coords = pixelToCoords(activePx.x, activePx.y, originEasting, originNorthing, resolutionMeters);
  const trueClass = LAND_COVER_CLASSES[scene.labels[activeIdx]];
  const blockRole = scene.blockRoles[activeIdx];
  const blockRoleLabel =
    blockRole === 2 ? 'Held-Out Test Block' : blockRole === 1 ? 'Spatial Buffer (Excluded)' : 'Training Block';

  const spectralValues = isMasked
    ? null
    : [
        scene.bands.b2[activeIdx],
        scene.bands.b3[activeIdx],
        scene.bands.b4[activeIdx],
        scene.bands.b8[activeIdx],
        scene.bands.b11[activeIdx],
        scene.bands.b12[activeIdx],
      ];

  // Land-cover class area breakdown across the AOI
  const classBreakdown = useMemo(() => {
    const counts = new Array(LAND_COVER_CLASSES.length).fill(0);
    for (let i = 0; i < scene.labels.length; i++) {
      counts[scene.labels[i]]++;
    }
    const total = scene.labels.length;
    const pixelAreaHa = (resolutionMeters * resolutionMeters) / 10000;
    return LAND_COVER_CLASSES.map((cls) => ({
      cls,
      pixels: counts[cls.id],
      pct: (counts[cls.id] / total) * 100,
      hectares: counts[cls.id] * pixelAreaHa,
    }));
  }, [scene.labels, resolutionMeters]);

  const handlePointerMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * width)));
    const y = Math.max(0, Math.min(height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * height)));
    setHoverPx({ x, y });
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * width)));
    const y = Math.max(0, Math.min(height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * height)));
    setPinnedPx({ x, y });
  };

  const legend = LAYER_LEGEND[activeLayer];

  // Test block grid cells for SVG overlay (4x4 grid)
  const blockOverlayCells = useMemo(() => {
    const cells: Array<{ bx: number; by: number; role: 'train' | 'test' }> = [];
    const bw = Math.floor(width / 4);
    const bh = Math.floor(height / 4);
    for (let by = 0; by < 4; by++) {
      for (let bx = 0; bx < 4; bx++) {
        const cx = Math.min(width - 1, bx * bw + Math.floor(bw / 2));
        const cy = Math.min(height - 1, by * bh + Math.floor(bh / 2));
        const r = scene.blockRoles[cy * width + cx];
        cells.push({ bx, by, role: r === 2 ? 'test' : 'train' });
      }
    }
    return cells;
  }, [scene.blockRoles, width, height]);

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 grid grid-cols-1 lg:grid-cols-[310px_minmax(0,1fr)_320px] gap-6 items-start">
      {/* Left Column: Layer Controls & Overlays */}
      <aside className="bg-white border border-slate-200 rounded-md p-5 space-y-6">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Raster Layers</h2>
          <p className="text-xs text-slate-500 mt-1">
            Inspect raw surface reflectance, spectral indices, and {features.windowSize}×{features.windowSize} spatial context maps.
          </p>
        </div>

        <div className="space-y-5">
          {LAYER_GROUPS.map((group) => (
            <div key={group.heading} className="space-y-1.5">
              <div className="text-xs font-medium text-slate-500 pb-1 border-b border-slate-100">
                {group.heading}
              </div>
              <div className="space-y-1">
                {group.items.map((item) => {
                  const selected = activeLayer === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setActiveLayer(item.id)}
                      className={`w-full text-left px-3 py-2 rounded-md transition-colors cursor-pointer flex items-baseline justify-between gap-2 ${
                        selected
                          ? 'bg-blue-50 text-blue-900 font-medium border border-blue-200'
                          : 'text-slate-700 hover:bg-slate-50 border border-transparent'
                      }`}
                    >
                      <span className="text-xs whitespace-nowrap">{item.label}</span>
                      <span className="text-[11px] font-mono text-slate-500 truncate">{item.meta}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="pt-4 border-t border-slate-200 space-y-2.5">
          <div className="text-xs font-medium text-slate-500">Map Overlays</div>
          <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showBlocks}
              onChange={(e) => setShowBlocks(e.target.checked)}
              className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
            <span>Spatial blocks (Train / Held-Out Test)</span>
          </label>
          <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showGraticule}
              onChange={(e) => setShowGraticule(e.target.checked)}
              className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
            <span>UTM 45N coordinate grid (400 m)</span>
          </label>
          <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showCloudOverlay}
              onChange={(e) => setShowCloudOverlay(e.target.checked)}
              className="rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
            <span>Highlight NaN cloud-masked areas</span>
          </label>
        </div>

        {/* AOI Land-Cover Composition */}
        <div className="pt-4 border-t border-slate-200 space-y-2.5">
          <div className="flex items-baseline justify-between">
            <span className="text-xs font-medium text-slate-500">Study Area Class Balance</span>
            <span className="text-[11px] font-mono text-slate-400 tabular-nums">
              {((width * height * resolutionMeters * resolutionMeters) / 10000).toFixed(0)} ha
            </span>
          </div>
          <div className="space-y-2">
            {classBreakdown.map(({ cls, pct, hectares }) => (
              <div key={cls.id} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="flex items-center gap-2 text-slate-700">
                    <span
                      className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                      style={{ backgroundColor: cls.color }}
                    />
                    <span>{cls.name}</span>
                  </span>
                  <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                    {pct.toFixed(1)}% · {hectares.toFixed(1)} ha
                  </span>
                </div>
                <div className="h-1 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full"
                    style={{ width: `${pct}%`, backgroundColor: cls.color }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </aside>

      {/* Center Column: Primary Interactive Geospatial Canvas */}
      <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-100">
          <div>
            <h1 className="text-base font-semibold text-slate-900">{legend.title}</h1>
            <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
              {width}×{height} px · {resolutionMeters} m GSD · Click raster to pin pixel inspection
            </p>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
              aria-label="Zoom out"
              className="p-2 text-slate-600 hover:text-slate-900 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="px-2.5 py-1.5 text-xs font-mono tabular-nums text-slate-700 bg-slate-50 border border-slate-200 rounded-md">
              {zoom.toFixed(1)}×
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(4, Number((z + 0.5).toFixed(1))))}
              aria-label="Zoom in"
              className="p-2 text-slate-600 hover:text-slate-900 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              aria-label="Reset zoom"
              className="p-2 text-slate-600 hover:text-slate-900 hover:bg-slate-100 border border-slate-200 rounded-md cursor-pointer"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Interactive Raster Viewport */}
        <div className="overflow-auto bg-slate-100 border border-slate-200 rounded-sm flex items-center justify-center p-4 min-h-[520px]">
          <div
            className="relative cursor-crosshair select-none shrink-0"
            style={{
              width: `${520 * zoom}px`,
              height: `${520 * zoom}px`,
            }}
            onMouseMove={handlePointerMove}
            onMouseLeave={() => setHoverPx(null)}
            onClick={handleClick}
          >
            <canvas
              ref={canvasRef}
              className="w-full h-full block raster-pixelated"
            />

            {/* SVG Vector Overlays: UTM Grid, Spatial Blocks, and Crosshair */}
            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="absolute inset-0 w-full h-full pointer-events-none"
            >
              {showGraticule &&
                [40, 80, 120].map((pos) => (
                  <g key={pos}>
                    <line
                      x1={pos}
                      y1={0}
                      x2={pos}
                      y2={height}
                      stroke="rgba(15, 23, 42, 0.28)"
                      strokeWidth={0.45}
                      strokeDasharray="2 2"
                    />
                    <line
                      x1={0}
                      y1={pos}
                      x2={width}
                      y2={pos}
                      stroke="rgba(15, 23, 42, 0.28)"
                      strokeWidth={0.45}
                      strokeDasharray="2 2"
                    />
                  </g>
                ))}

              {showBlocks &&
                blockOverlayCells.map(({ bx, by, role }) => {
                  const bw = width / 4;
                  const bh = height / 4;
                  if (role !== 'test') return null;
                  return (
                    <g key={`${bx}-${by}`}>
                      <rect
                        x={bx * bw + 0.5}
                        y={by * bh + 0.5}
                        width={bw - 1}
                        height={bh - 1}
                        fill="none"
                        stroke="#0f172a"
                        strokeWidth={1.1}
                      />
                      <rect
                        x={bx * bw + 2}
                        y={by * bh + 2}
                        width={16}
                        height={6.5}
                        fill="rgba(15, 23, 42, 0.78)"
                        rx={0.8}
                      />
                      <text
                        x={bx * bw + 10}
                        y={by * bh + 6.7}
                        textAnchor="middle"
                        fill="#ffffff"
                        fontSize={4.2}
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        TEST
                      </text>
                    </g>
                  );
                })}

              {/* Pinned & Hovered Pixel Crosshair + k x k Context Window Box */}
              <rect
                x={activePx.x - Math.floor(features.windowSize / 2)}
                y={activePx.y - Math.floor(features.windowSize / 2)}
                width={features.windowSize}
                height={features.windowSize}
                fill="none"
                stroke="#ffffff"
                strokeWidth={0.9}
              />
              <rect
                x={activePx.x - Math.floor(features.windowSize / 2)}
                y={activePx.y - Math.floor(features.windowSize / 2)}
                width={features.windowSize}
                height={features.windowSize}
                fill="none"
                stroke="#0f172a"
                strokeWidth={0.45}
                strokeDasharray="1.2 1.2"
              />
              <rect
                x={activePx.x}
                y={activePx.y}
                width={1}
                height={1}
                fill="none"
                stroke="#ef4444"
                strokeWidth={0.5}
              />
            </svg>
          </div>
        </div>

        {/* Calibrated Scale Bar & Legend */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-slate-100">
          {legend.categorical ? (
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-700">
              {LAND_COVER_CLASSES.map((c) => (
                <span key={c.id} className="inline-flex items-center gap-1.5">
                  <span
                    className="w-3 h-3 rounded-[2px] border border-black/10"
                    style={{ backgroundColor: c.color }}
                  />
                  <span>{c.name}</span>
                  <span className="font-mono text-[11px] text-slate-400">({c.worldCoverCode})</span>
                </span>
              ))}
            </div>
          ) : (
            <div className="flex-1 min-w-[240px] max-w-md space-y-1">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 tabular-nums">
                <span>{legend.minLabel}</span>
                <span>
                  {legend.midLabel} ({legend.unit})
                </span>
                <span>{legend.maxLabel}</span>
              </div>
              <div
                className="h-2.5 w-full rounded-[2px] border border-slate-200"
                style={{ background: legend.gradientCss }}
              />
            </div>
          )}

          {/* Metric Scale Indicator */}
          <div className="flex items-center gap-3 text-xs font-mono text-slate-600 tabular-nums">
            <div className="flex flex-col items-end">
              <div className="w-24 h-1.5 border-x border-b border-slate-700" />
              <span className="text-[11px] mt-0.5">{Math.round(300 / zoom)} m</span>
            </div>
            <span className="text-slate-300">|</span>
            <span>Box = {features.windowSize}×{features.windowSize} window ({features.windowSize * resolutionMeters} m)</span>
          </div>
        </div>
      </section>

      {/* Right Column: Live Pixel Probe & 6-Band Spectral Signature */}
      <aside className="bg-white border border-slate-200 rounded-md p-5 space-y-5">
        <div className="flex items-center justify-between pb-3 border-b border-slate-100">
          <div className="flex items-center gap-2">
            <Crosshair className="w-4 h-4 text-blue-700" />
            <h2 className="text-sm font-semibold text-slate-900">Pixel Inspector</h2>
          </div>
          <span className="text-[11px] font-mono text-slate-500 tabular-nums">
            {hoverPx ? 'Live Hover' : 'Pinned'} ({activePx.x}, {activePx.y})
          </span>
        </div>

        {/* Georeferenced Coordinate Readout */}
        <div className="grid grid-cols-2 gap-3 text-xs">
          <div className="bg-slate-50 border border-slate-200 rounded-sm p-2.5">
            <div className="text-[11px] text-slate-500">UTM 45N Easting</div>
            <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
              {coords.easting.toFixed(0)} m E
            </div>
          </div>
          <div className="bg-slate-50 border border-slate-200 rounded-sm p-2.5">
            <div className="text-[11px] text-slate-500">UTM 45N Northing</div>
            <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
              {coords.northing.toFixed(0)} m N
            </div>
          </div>
          <div className="col-span-2 flex items-center justify-between text-[11px] font-mono text-slate-500 tabular-nums px-1">
            <span>
              {coords.lat.toFixed(5)}°N, {coords.lon.toFixed(5)}°E
            </span>
            <span>Edge dist: {scene.boundaryDistanceMeters[activeIdx].toFixed(0)} m</span>
          </div>
        </div>

        {/* Class & Spatial Block Assignment */}
        <div className="space-y-2 pt-2 border-t border-slate-100 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-500">Reference Class</span>
            <span className="inline-flex items-center gap-1.5 font-medium text-slate-900">
              <span
                className="w-2.5 h-2.5 rounded-[2px]"
                style={{ backgroundColor: trueClass.color }}
              />
              {trueClass.name}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-500">Spatial Partition</span>
            <span className="font-mono text-slate-800">{blockRoleLabel}</span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-500">Observation Status</span>
            <span className={`font-mono ${isMasked ? 'text-amber-700' : 'text-emerald-700'}`}>
              {isMasked ? '▲ Cloud Masked (NaN)' : '● Valid Surface Reflectance'}
            </span>
          </div>
        </div>

        {/* SVG 6-Band Sentinel-2 Spectral Signature */}
        <div className="pt-3 border-t border-slate-100 space-y-2">
          <div className="flex items-baseline justify-between">
            <span className="text-xs font-medium text-slate-700">6-Band Spectral Signature</span>
            <span className="text-[11px] font-mono text-slate-400">ρ (0.0 – 0.55)</span>
          </div>

          {spectralValues ? (
            <svg viewBox="0 0 280 135" className="w-full h-auto bg-slate-50 border border-slate-200 rounded-sm">
              {[0.1, 0.2, 0.3, 0.4, 0.5].map((tick) => {
                const y = 112 - (tick / 0.55) * 96;
                return (
                  <g key={tick}>
                    <line x1={32} y1={y} x2={268} y2={y} stroke="#e2e8f0" strokeWidth={0.8} />
                    <text
                      x={28}
                      y={y + 3}
                      textAnchor="end"
                      fill="#64748b"
                      fontSize={8}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {tick.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* Polyline */}
              <polyline
                fill="none"
                stroke="#1d4ed8"
                strokeWidth={1.8}
                points={spectralValues
                  .map((v, idx) => {
                    const x = 44 + idx * 43;
                    const y = 112 - Math.min(1, v / 0.55) * 96;
                    return `${x},${y}`;
                  })
                  .join(' ')}
              />

              {spectralValues.map((v, idx) => {
                const x = 44 + idx * 43;
                const y = 112 - Math.min(1, v / 0.55) * 96;
                return (
                  <g key={BAND_META[idx].key}>
                    <circle cx={x} cy={y} r={3} fill="#1d4ed8" stroke="#ffffff" strokeWidth={1} />
                    <text
                      x={x}
                      y={126}
                      textAnchor="middle"
                      fill="#475569"
                      fontSize={8.5}
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {BAND_META[idx].label}
                    </text>
                  </g>
                );
              })}
            </svg>
          ) : (
            <div className="h-[135px] bg-slate-50 border border-slate-200 rounded-sm flex items-center justify-center text-xs font-mono text-slate-500">
              Pixel masked (NaN) — excluded from inference
            </div>
          )}
        </div>

        {/* Derived Indices & Spatial Context Readout Table */}
        <div className="pt-3 border-t border-slate-100 space-y-2">
          <div className="text-xs font-medium text-slate-700">Pixel vs. Spatial Context Features</div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs font-mono tabular-nums">
            <div className="flex justify-between">
              <span className="text-slate-500">NDVI</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.ndvi[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">μ NDVI</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.ndviMean[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">MNDWI</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.mndwi[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">σ NDVI</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.ndviStd[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">NDBI</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.ndbi[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">|∇NDVI|</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.sobelNdvi[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">BSI</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.bsi[activeIdx].toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">GLCM Con</span>
              <span className="text-slate-900">{isMasked ? 'NaN' : features.glcmContrast[activeIdx].toFixed(2)}</span>
            </div>
          </div>
        </div>
      </aside>
    </div>
  );
}
