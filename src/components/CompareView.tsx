import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Play, RotateCcw, SlidersHorizontal } from 'lucide-react';
import {
  ExperimentConfig,
  ExperimentResult,
  LAND_COVER_CLASSES,
} from '../engine/types';
import { pixelToCoords, renderClassificationLayer } from '../engine/rendering';

interface CompareViewProps {
  result: ExperimentResult;
  pendingConfig: ExperimentConfig;
  isRunning: boolean;
  isImportedMode: boolean;
  onChangeConfig: (next: ExperimentConfig) => void;
  onRunExperiment: () => void;
  onResetToBenchmark: () => void;
}

export function CompareView({
  result,
  pendingConfig,
  isRunning,
  isImportedMode,
  onChangeConfig,
  onRunExperiment,
  onResetToBenchmark,
}: CompareViewProps) {
  const { scene, predA, predB, evalA, evalB, errorMap } = result;
  const { width, height, originEasting, originNorthing, resolutionMeters } = scene.meta;

  const [compareMode, setCompareMode] = useState<'swipe' | 'side-by-side'>('side-by-side');
  const [swipePct, setSwipePct] = useState(50);
  const [dimNonTest, setDimNonTest] = useState(false);
  const [hoverPx, setHoverPx] = useState<{ x: number; y: number }>({
    x: Math.floor(width * 0.65),
    y: Math.floor(height * 0.35),
  });

  const refCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const aCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const swipeARef = useRef<HTMLCanvasElement | null>(null);
  const swipeBRef = useRef<HTMLCanvasElement | null>(null);

  const imgRef = useMemo(
    () => renderClassificationLayer(scene.labels, width, height, scene.blockRoles, dimNonTest),
    [scene.labels, scene.blockRoles, width, height, dimNonTest]
  );
  const imgA = useMemo(
    () => renderClassificationLayer(predA, width, height, scene.blockRoles, dimNonTest),
    [predA, scene.blockRoles, width, height, dimNonTest]
  );
  const imgB = useMemo(
    () => renderClassificationLayer(predB, width, height, scene.blockRoles, dimNonTest),
    [predB, scene.blockRoles, width, height, dimNonTest]
  );

  useEffect(() => {
    const draw = (canvas: HTMLCanvasElement | null, data: ImageData) => {
      if (!canvas) return;
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (ctx) ctx.putImageData(data, 0, 0);
    };
    if (compareMode === 'side-by-side') {
      draw(refCanvasRef.current, imgRef);
      draw(aCanvasRef.current, imgA);
      draw(bCanvasRef.current, imgB);
    } else {
      draw(swipeARef.current, imgA);
      draw(swipeBRef.current, imgB);
    }
  }, [compareMode, imgRef, imgA, imgB, width, height]);

  const handleRasterHover = (e: React.MouseEvent<HTMLDivElement>) => {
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
  const okA = clsA !== null && clsA.id === trueCls.id;
  const okB = clsB !== null && clsB.id === trueCls.id;
  const errCode = errorMap[idx];
  const blockRole = scene.blockRoles[idx];

  const outcomeLabel =
    errCode === 255
      ? 'Cloud Masked (NaN)'
      : errCode === 0
      ? 'Both Models Correct'
      : errCode === 1
      ? 'Model B Gains (Spatial Context Fixed Spectral Error)'
      : errCode === 2
      ? 'Model B Hurts (Spatial Smoothing Misclassified Pixel)'
      : 'Both Models Incorrect';

  const deltaF1 = (evalB.macroF1 - evalA.macroF1) * 100;
  const configDirty =
    pendingConfig.windowSize !== result.config.windowSize ||
    pendingConfig.sensorNoise !== result.config.sensorNoise ||
    pendingConfig.includeCloudMask !== result.config.includeCloudMask ||
    pendingConfig.seed !== result.config.seed;

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      {/* Controlled Experiment Parameter Bar */}
      <section className="bg-white border border-slate-200 rounded-md p-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-5">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
              <SlidersHorizontal className="w-4 h-4 text-blue-700" />
              <span>Experiment Controls</span>
            </div>

            {isImportedMode ? (
              <div className="flex items-center gap-4 text-xs text-slate-600">
                <span>Viewing imported external Python study bundle (read-only parameters).</span>
                <button
                  type="button"
                  onClick={onResetToBenchmark}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Return to Live Benchmark
                </button>
              </div>
            ) : (
              <>
                {/* Window Size Segmented Control */}
                <div className="flex items-center gap-2">
                  <span className="text-xs text-slate-500 whitespace-nowrap">Window k×k</span>
                  <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
                    {([3, 5, 7, 9] as const).map((k) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => onChangeConfig({ ...pendingConfig, windowSize: k })}
                        className={`px-2.5 py-1 text-xs font-mono rounded-sm transition-colors cursor-pointer whitespace-nowrap ${
                          pendingConfig.windowSize === k
                            ? 'bg-white text-slate-900 font-semibold shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {k}×{k}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Sensor Noise Slider */}
                <div className="flex items-center gap-2.5">
                  <label htmlFor="noise-slider" className="text-xs text-slate-500 whitespace-nowrap">
                    Noise σ
                  </label>
                  <input
                    id="noise-slider"
                    type="range"
                    min={0.015}
                    max={0.055}
                    step={0.005}
                    value={pendingConfig.sensorNoise}
                    onChange={(e) =>
                      onChangeConfig({ ...pendingConfig, sensorNoise: parseFloat(e.target.value) })
                    }
                    className="w-24 accent-blue-700 cursor-pointer"
                  />
                  <span className="text-xs font-mono tabular-nums text-slate-800 w-10">
                    {pendingConfig.sensorNoise.toFixed(3)}
                  </span>
                </div>

                {/* Seed Selector */}
                <div className="flex items-center gap-2">
                  <label htmlFor="seed-select" className="text-xs text-slate-500 whitespace-nowrap">
                    Seed
                  </label>
                  <select
                    id="seed-select"
                    value={pendingConfig.seed}
                    onChange={(e) =>
                      onChangeConfig({ ...pendingConfig, seed: parseInt(e.target.value, 10) })
                    }
                    className="px-2 py-1 text-xs font-mono bg-white border border-slate-200 rounded-md text-slate-800 cursor-pointer"
                  >
                    <option value={42}>42</option>
                    <option value={108}>108</option>
                    <option value={2021}>2021</option>
                  </select>
                </div>

                {/* Cloud Mask Checkbox */}
                <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none whitespace-nowrap">
                  <input
                    type="checkbox"
                    checked={pendingConfig.includeCloudMask}
                    onChange={(e) =>
                      onChangeConfig({ ...pendingConfig, includeCloudMask: e.target.checked })
                    }
                    className="rounded border-slate-300 text-blue-700"
                  />
                  <span>Cloud Mask (NaN)</span>
                </label>

                <button
                  type="button"
                  onClick={onRunExperiment}
                  disabled={isRunning}
                  className={`inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    configDirty
                      ? 'bg-blue-700 text-white hover:bg-blue-800'
                      : 'bg-slate-900 text-white hover:bg-slate-800'
                  } disabled:opacity-50`}
                >
                  <Play className="w-3.5 h-3.5" />
                  {isRunning ? 'Training Models...' : 'Run Experiment'}
                </button>
              </>
            )}
          </div>

          {/* View Mode Switcher */}
          <div className="flex items-center gap-4">
            <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none whitespace-nowrap">
              <input
                type="checkbox"
                checked={dimNonTest}
                onChange={(e) => setDimNonTest(e.target.checked)}
                className="rounded border-slate-300 text-blue-700"
              />
              <span>Isolate Held-Out Test Blocks</span>
            </label>

            <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
              <button
                type="button"
                onClick={() => setCompareMode('side-by-side')}
                className={`px-3 py-1 text-xs font-medium rounded-sm transition-colors cursor-pointer whitespace-nowrap ${
                  compareMode === 'side-by-side'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Side-by-Side
              </button>
              <button
                type="button"
                onClick={() => setCompareMode('swipe')}
                className={`px-3 py-1 text-xs font-medium rounded-sm transition-colors cursor-pointer whitespace-nowrap ${
                  compareMode === 'swipe'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Split Swipe
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Main Comparison Stage */}
      {compareMode === 'side-by-side' ? (
        <section className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          {[
            {
              title: 'Reference Land Cover',
              subtitle: 'Ground truth / target labels (5 classes)',
              metric: `${scene.meta.width}×${scene.meta.height} px · ${resolutionMeters} m`,
              canvasRef: refCanvasRef,
            },
            {
              title: 'Model A: Spectral-Only',
              subtitle: '6 bands + 5 spectral indices (11 features)',
              metric: `Test Macro-F1: ${(evalA.macroF1 * 100).toFixed(2)}% · OA: ${(evalA.overallAccuracy * 100).toFixed(2)}%`,
              canvasRef: aCanvasRef,
            },
            {
              title: `Model B: Spectral + Spatial (${result.config.windowSize}×${result.config.windowSize})`,
              subtitle: 'Model A + NaN-aware mean/std, Sobel, GLCM (22 features)',
              metric: `Test Macro-F1: ${(evalB.macroF1 * 100).toFixed(2)}% (${deltaF1 >= 0 ? '+' : ''}${deltaF1.toFixed(2)} pp)`,
              canvasRef: bCanvasRef,
            },
          ].map((panel) => (
            <div key={panel.title} className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
              <div className="space-y-0.5">
                <h2 className="text-sm font-semibold text-slate-900">{panel.title}</h2>
                <p className="text-xs text-slate-500">{panel.subtitle}</p>
                <p className="text-xs font-mono tabular-nums text-slate-700 pt-1">{panel.metric}</p>
              </div>
              <div
                className="relative aspect-square w-full bg-slate-100 border border-slate-200 cursor-crosshair overflow-hidden"
                onMouseMove={handleRasterHover}
              >
                <canvas ref={panel.canvasRef} className="w-full h-full block raster-pixelated" />
                <svg
                  viewBox={`0 0 ${width} ${height}`}
                  className="absolute inset-0 w-full h-full pointer-events-none"
                >
                  <line
                    x1={hoverPx.x + 0.5}
                    y1={0}
                    x2={hoverPx.x + 0.5}
                    y2={height}
                    stroke="rgba(15, 23, 42, 0.45)"
                    strokeWidth={0.5}
                  />
                  <line
                    x1={0}
                    y1={hoverPx.y + 0.5}
                    x2={width}
                    y2={hoverPx.y + 0.5}
                    stroke="rgba(15, 23, 42, 0.45)"
                    strokeWidth={0.5}
                  />
                  <rect
                    x={hoverPx.x - 1}
                    y={hoverPx.y - 1}
                    width={3}
                    height={3}
                    fill="none"
                    stroke="#0f172a"
                    strokeWidth={0.7}
                  />
                </svg>
              </div>
            </div>
          ))}
        </section>
      ) : (
        /* Interactive Split Swipe Curtain View */
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-slate-100">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Interactive Curtain Comparator — Model A (Left) vs. Model B (Right)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Drag the divider slider to inspect spatial noise suppression vs. thin-feature smoothing directly on the 10 m grid.
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs font-mono tabular-nums">
              <span className="text-slate-600">Model A: {(evalA.macroF1 * 100).toFixed(2)}% F1</span>
              <span className="text-slate-300">|</span>
              <span className="text-blue-700 font-semibold">
                Model B: {(evalB.macroF1 * 100).toFixed(2)}% F1 ({deltaF1 >= 0 ? '+' : ''}
                {deltaF1.toFixed(2)} pp)
              </span>
            </div>
          </div>

          <div className="flex flex-col items-center space-y-4">
            <div
              className="relative w-full max-w-[560px] aspect-square bg-slate-100 border border-slate-200 cursor-crosshair select-none overflow-hidden"
              onMouseMove={handleRasterHover}
            >
              {/* Base Layer: Model B (Right Side) */}
              <canvas ref={swipeBRef} className="absolute inset-0 w-full h-full block raster-pixelated" />

              {/* Clipped Layer: Model A (Left Side) */}
              <div
                className="absolute inset-0 overflow-hidden"
                style={{ clipPath: `inset(0 ${100 - swipePct}% 0 0)` }}
              >
                <canvas ref={swipeARef} className="w-full h-full block raster-pixelated" />
              </div>

              {/* Divider Line */}
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-slate-900 pointer-events-none"
                style={{ left: `${swipePct}%` }}
              />

              {/* Crisp Corner Labels */}
              <div className="absolute top-3 left-3 px-2 py-1 bg-white/90 border border-slate-200 text-[11px] font-mono text-slate-900 pointer-events-none">
                Model A · Spectral-Only
              </div>
              <div className="absolute top-3 right-3 px-2 py-1 bg-white/90 border border-slate-200 text-[11px] font-mono text-slate-900 pointer-events-none">
                Model B · {result.config.windowSize}×{result.config.windowSize} Spatial Context
              </div>
            </div>

            <div className="w-full max-w-[560px] flex items-center gap-3">
              <span className="text-xs font-mono text-slate-600 whitespace-nowrap">Model A</span>
              <input
                type="range"
                min={0}
                max={100}
                value={swipePct}
                onChange={(e) => setSwipePct(Number(e.target.value))}
                aria-label="Swipe divider position between Model A and Model B"
                className="flex-1 accent-blue-700 cursor-pointer"
              />
              <span className="text-xs font-mono text-slate-600 whitespace-nowrap">Model B</span>
            </div>
          </div>
        </section>
      )}

      {/* Synchronized Pixel Comparison Readout Strip */}
      <section className="bg-white border border-slate-200 rounded-md p-4">
        <div className="grid grid-cols-1 md:grid-cols-5 gap-4 items-center text-xs">
          <div>
            <div className="text-[11px] text-slate-500">Inspected Pixel (UTM 45N)</div>
            <div className="font-mono tabular-nums text-slate-900 font-medium mt-0.5">
              {coords.easting.toFixed(0)} E, {coords.northing.toFixed(0)} N
            </div>
            <div className="text-[11px] text-slate-500 font-mono mt-0.5">
              {blockRole === 2 ? 'Held-Out Test' : blockRole === 1 ? 'Buffer Zone' : 'Train Block'} · Edge{' '}
              {scene.boundaryDistanceMeters[idx].toFixed(0)} m
            </div>
          </div>

          <div>
            <div className="text-[11px] text-slate-500">Reference Label</div>
            <div className="flex items-center gap-1.5 font-medium text-slate-900 mt-0.5">
              <span className="w-2.5 h-2.5 rounded-[2px]" style={{ backgroundColor: trueCls.color }} />
              {trueCls.name}
            </div>
          </div>

          <div>
            <div className="text-[11px] text-slate-500">Model A (Spectral-Only)</div>
            <div className="flex items-center gap-2 mt-0.5">
              {clsA ? (
                <>
                  <span className="font-medium text-slate-900">{clsA.name}</span>
                  <span className={`font-mono text-[11px] ${okA ? 'text-emerald-700' : 'text-rose-700'}`}>
                    {okA ? '✓ Match' : '✕ Error'}
                  </span>
                </>
              ) : (
                <span className="font-mono text-slate-500">Masked (NaN)</span>
              )}
            </div>
          </div>

          <div>
            <div className="text-[11px] text-slate-500">Model B (Spatial Context)</div>
            <div className="flex items-center gap-2 mt-0.5">
              {clsB ? (
                <>
                  <span className="font-medium text-slate-900">{clsB.name}</span>
                  <span className={`font-mono text-[11px] ${okB ? 'text-emerald-700' : 'text-rose-700'}`}>
                    {okB ? '✓ Match' : '✕ Error'}
                  </span>
                </>
              ) : (
                <span className="font-mono text-slate-500">Masked (NaN)</span>
              )}
            </div>
          </div>

          <div>
            <div className="text-[11px] text-slate-500">Pairwise Diagnosis</div>
            <div
              className={`font-medium mt-0.5 ${
                errCode === 1
                  ? 'text-teal-700'
                  : errCode === 2
                  ? 'text-rose-700'
                  : errCode === 3
                  ? 'text-amber-700'
                  : 'text-slate-700'
              }`}
            >
              {outcomeLabel}
            </div>
          </div>
        </div>

        {/* Shared Class Legend */}
        <div className="flex flex-wrap items-center gap-5 pt-3 mt-3 border-t border-slate-100 text-xs text-slate-600">
          {LAND_COVER_CLASSES.map((c) => (
            <span key={c.id} className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-[2px] border border-black/10" style={{ backgroundColor: c.color }} />
              <span>{c.name}</span>
            </span>
          ))}
        </div>
      </section>
    </div>
  );
}
