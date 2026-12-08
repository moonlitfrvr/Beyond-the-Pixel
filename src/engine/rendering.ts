import { ExplorerLayerId, FeatureStack, LAND_COVER_CLASSES, LandscapeScene } from './types';

function clampByte(v: number): number {
  return Math.max(0, Math.min(255, Math.round(v)));
}

function lerpColor(
  stops: Array<[number, [number, number, number]]>,
  t: number
): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (clamped >= t0 && clamped <= t1) {
      const f = (clamped - t0) / Math.max(1e-6, t1 - t0);
      return [
        clampByte(c0[0] + (c1[0] - c0[0]) * f),
        clampByte(c0[1] + (c1[1] - c0[1]) * f),
        clampByte(c0[2] + (c1[2] - c0[2]) * f),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

// Perceptually ordered scientific ramps
const NDVI_RAMP: Array<[number, [number, number, number]]> = [
  [0.0, [140, 81, 10]],
  [0.25, [216, 179, 101]],
  [0.45, [246, 232, 195]],
  [0.65, [128, 205, 193]],
  [0.82, [53, 151, 143]],
  [1.0, [1, 102, 94]],
];

const WATER_RAMP: Array<[number, [number, number, number]]> = [
  [0.0, [158, 122, 86]],
  [0.45, [226, 232, 240]],
  [0.7, [96, 165, 250]],
  [1.0, [29, 78, 216]],
];

const BUILT_RAMP: Array<[number, [number, number, number]]> = [
  [0.0, [30, 64, 175]],
  [0.45, [226, 232, 240]],
  [0.75, [239, 138, 98]],
  [1.0, [178, 24, 43]],
];

const VIRIDIS_RAMP: Array<[number, [number, number, number]]> = [
  [0.0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.5, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1.0, [253, 231, 37]],
];

export interface LayerLegendInfo {
  title: string;
  unit: string;
  minLabel: string;
  midLabel: string;
  maxLabel: string;
  gradientCss?: string;
  categorical?: boolean;
}

export const LAYER_LEGEND: Record<ExplorerLayerId, LayerLegendInfo> = {
  trueColor: {
    title: 'Sentinel-2 True Color (B4 · B3 · B2)',
    unit: 'ρ stretched [0.02–0.28]',
    minLabel: 'Low ρ',
    midLabel: 'Mid',
    maxLabel: 'High ρ',
    gradientCss: 'linear-gradient(90deg, #1e293b 0%, #64748b 50%, #f8fafc 100%)',
  },
  falseColor: {
    title: 'False Color Infrared (B8 · B4 · B3)',
    unit: 'NIR-Red-Green',
    minLabel: 'Water',
    midLabel: 'Soil/Urban',
    maxLabel: 'Dense Canopy',
    gradientCss: 'linear-gradient(90deg, #0f172a 0%, #94a3b8 45%, #dc2626 100%)',
  },
  ndvi: {
    title: 'Normalized Difference Vegetation Index (NDVI)',
    unit: 'unitless',
    minLabel: '-0.30',
    midLabel: '0.25',
    maxLabel: '+0.80',
    gradientCss: 'linear-gradient(90deg, #8c510a 0%, #d8b365 25%, #f6e8c3 45%, #80cdc1 65%, #35978f 82%, #01665e 100%)',
  },
  mndwi: {
    title: 'Modified Normalized Difference Water Index (MNDWI)',
    unit: 'unitless',
    minLabel: '-0.60',
    midLabel: '0.00',
    maxLabel: '+0.60',
    gradientCss: 'linear-gradient(90deg, #9e7a56 0%, #e2e8f0 45%, #60a5fa 70%, #1d4ed8 100%)',
  },
  ndbi: {
    title: 'Normalized Difference Built-up Index (NDBI)',
    unit: 'unitless',
    minLabel: '-0.50',
    midLabel: '0.00',
    maxLabel: '+0.50',
    gradientCss: 'linear-gradient(90deg, #1e40af 0%, #e2e8f0 45%, #ef8a62 75%, #b2182b 100%)',
  },
  bsi: {
    title: 'Bare Soil Index (BSI)',
    unit: 'unitless',
    minLabel: '-0.50',
    midLabel: '0.00',
    maxLabel: '+0.50',
    gradientCss: 'linear-gradient(90deg, #1e40af 0%, #e2e8f0 45%, #ef8a62 75%, #b2182b 100%)',
  },
  ndviStd: {
    title: 'Local NDVI Standard Deviation (Spatial Context)',
    unit: 'σ (k×k)',
    minLabel: '0.00',
    midLabel: '0.15',
    maxLabel: '0.30',
    gradientCss: 'linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)',
  },
  sobelNdvi: {
    title: 'Sobel Edge Gradient Magnitude |∇NDVI|',
    unit: 'Δ/pixel',
    minLabel: '0.00',
    midLabel: '0.20',
    maxLabel: '0.45',
    gradientCss: 'linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)',
  },
  glcmContrast: {
    title: 'Haralick GLCM Contrast (NIR 16-level)',
    unit: 'variance',
    minLabel: '0.0',
    midLabel: '12.0',
    maxLabel: '28.0',
    gradientCss: 'linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)',
  },
  reference: {
    title: 'Reference Land-Cover Labels',
    unit: 'ESA WorldCover taxonomy',
    minLabel: '',
    midLabel: '',
    maxLabel: '',
    categorical: true,
  },
};

export interface RasterBuffer {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

/** Paint a pure RGBA RasterBuffer safely onto a 2D canvas without relying on ImageData constructors */
export function paintRasterToCanvas(canvas: HTMLCanvasElement | null, buffer: RasterBuffer): void {
  if (!canvas) return;
  canvas.width = buffer.width;
  canvas.height = buffer.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(buffer.width, buffer.height);
  img.data.set(buffer.data);
  ctx.putImageData(img, 0, 0);
}

/** Render a satellite, index, texture, or reference layer onto a pure RGBA buffer */
export function renderExplorerLayer(
  scene: LandscapeScene,
  features: FeatureStack,
  layer: ExplorerLayerId,
  showCloudMaskOverlay: boolean
): RasterBuffer {
  const { width, height } = scene.meta;
  const data = new Uint8ClampedArray(width * height * 4);
  const { bands, labels } = scene;

  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    const isCloud = bands.cloudMask[i] === 1 || Number.isNaN(bands.b4[i]);

    if (layer === 'reference') {
      const rgb = LAND_COVER_CLASSES[labels[i]]?.rgb ?? [148, 163, 184];
      data[p] = rgb[0];
      data[p + 1] = rgb[1];
      data[p + 2] = rgb[2];
      data[p + 3] = 255;
      if (isCloud && showCloudMaskOverlay) {
        const x = i % width;
        const y = Math.floor(i / width);
        if ((x + y) % 4 === 0) {
          data[p] = 248;
          data[p + 1] = 250;
          data[p + 2] = 252;
        }
      }
      continue;
    }

    if (isCloud) {
      const x = i % width;
      const y = Math.floor(i / width);
      const stripe = (x + y) % 4 === 0;
      data[p] = stripe ? 203 : 241;
      data[p + 1] = stripe ? 213 : 245;
      data[p + 2] = stripe ? 225 : 249;
      data[p + 3] = 255;
      continue;
    }

    let rgb: [number, number, number] = [0, 0, 0];

    if (layer === 'trueColor') {
      const stretch = (v: number) => Math.pow(Math.max(0, Math.min(1, (v - 0.02) / 0.24)), 0.88) * 255;
      rgb = [clampByte(stretch(bands.b4[i])), clampByte(stretch(bands.b3[i])), clampByte(stretch(bands.b2[i]))];
    } else if (layer === 'falseColor') {
      const stretchNir = (v: number) => Math.pow(Math.max(0, Math.min(1, (v - 0.02) / 0.44)), 0.9) * 255;
      const stretchVis = (v: number) => Math.pow(Math.max(0, Math.min(1, (v - 0.02) / 0.24)), 0.9) * 255;
      rgb = [
        clampByte(stretchNir(bands.b8[i])),
        clampByte(stretchVis(bands.b4[i])),
        clampByte(stretchVis(bands.b3[i])),
      ];
    } else if (layer === 'ndvi') {
      rgb = lerpColor(NDVI_RAMP, (features.ndvi[i] + 0.3) / 1.1);
    } else if (layer === 'mndwi') {
      rgb = lerpColor(WATER_RAMP, (features.mndwi[i] + 0.6) / 1.2);
    } else if (layer === 'ndbi') {
      rgb = lerpColor(BUILT_RAMP, (features.ndbi[i] + 0.5) / 1.0);
    } else if (layer === 'bsi') {
      rgb = lerpColor(BUILT_RAMP, (features.bsi[i] + 0.5) / 1.0);
    } else if (layer === 'ndviStd') {
      rgb = lerpColor(VIRIDIS_RAMP, features.ndviStd[i] / 0.3);
    } else if (layer === 'sobelNdvi') {
      rgb = lerpColor(VIRIDIS_RAMP, features.sobelNdvi[i] / 0.45);
    } else if (layer === 'glcmContrast') {
      rgb = lerpColor(VIRIDIS_RAMP, features.glcmContrast[i] / 28.0);
    }

    data[p] = rgb[0];
    data[p + 1] = rgb[1];
    data[p + 2] = rgb[2];
    data[p + 3] = 255;
  }

  return { width, height, data };
}

/** Render a categorical classification prediction raster */
export function renderClassificationLayer(
  pred: Uint8Array,
  width: number,
  height: number,
  blockRoles?: Uint8Array,
  dimNonTest?: boolean
): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    const c = pred[i];
    if (c === 255) {
      const x = i % width;
      const y = Math.floor(i / width);
      const stripe = (x + y) % 4 === 0;
      data[p] = stripe ? 203 : 241;
      data[p + 1] = stripe ? 213 : 245;
      data[p + 2] = stripe ? 225 : 249;
      data[p + 3] = 255;
      continue;
    }
    const rgb = LAND_COVER_CLASSES[c]?.rgb ?? [148, 163, 184];
    const shouldDim = dimNonTest && blockRoles && blockRoles[i] !== 2;
    if (shouldDim) {
      data[p] = Math.round(rgb[0] * 0.42 + 241 * 0.58);
      data[p + 1] = Math.round(rgb[1] * 0.42 + 245 * 0.58);
      data[p + 2] = Math.round(rgb[2] * 0.42 + 249 * 0.58);
    } else {
      data[p] = rgb[0];
      data[p + 1] = rgb[1];
      data[p + 2] = rgb[2];
    }
    data[p + 3] = 255;
  }
  return { width, height, data };
}

/** Render 4-way Spatial Error Map with interactive category filter */
export function renderErrorMapLayer(
  errorMap: Uint8Array,
  blockRoles: Uint8Array,
  width: number,
  height: number,
  visibleCodes: { bothCorrect: boolean; m1Gains: boolean; m1Hurts: boolean; bothWrong: boolean },
  onlyTestBlocks: boolean
): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);

  const COLORS: Record<number, [number, number, number]> = {
    0: [226, 232, 240], // Both correct — neutral pale slate
    1: [13, 148, 136],  // Model B gains (only M0 wrong) — calibrated teal
    2: [220, 38, 38],   // Model B hurts (only M1 wrong) — vermilion red
    3: [217, 119, 6],   // Both wrong — amber
  };

  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    const code = errorMap[i];
    if (code === 255) {
      data[p] = 248;
      data[p + 1] = 250;
      data[p + 2] = 252;
      data[p + 3] = 255;
      continue;
    }

    const isTest = blockRoles[i] === 2;
    if (onlyTestBlocks && !isTest) {
      data[p] = 244;
      data[p + 1] = 246;
      data[p + 2] = 249;
      data[p + 3] = 255;
      continue;
    }

    const visible =
      (code === 0 && visibleCodes.bothCorrect) ||
      (code === 1 && visibleCodes.m1Gains) ||
      (code === 2 && visibleCodes.m1Hurts) ||
      (code === 3 && visibleCodes.bothWrong);

    if (!visible) {
      data[p] = 241;
      data[p + 1] = 245;
      data[p + 2] = 249;
      data[p + 3] = 255;
      continue;
    }

    const rgb = COLORS[code] ?? [226, 232, 240];
    data[p] = rgb[0];
    data[p + 1] = rgb[1];
    data[p + 2] = rgb[2];
    data[p + 3] = 255;
  }

  return { width, height, data };
}

/** Convert pixel (x, y) to UTM 45N coordinates and approximate WGS84 Lat/Lon */
export function pixelToCoords(
  x: number,
  y: number,
  originEasting: number,
  originNorthing: number,
  resolutionMeters: number
): { easting: number; northing: number; lat: number; lon: number } {
  const easting = originEasting + x * resolutionMeters + resolutionMeters / 2;
  const northing = originNorthing - y * resolutionMeters - resolutionMeters / 2;
  // Accurate local linear tangent approximation around Jehanabad (25.20°N, 84.99°E, UTM 45N)
  const lat = 25.1985 + (northing - 2788400) / 110780;
  const lon = 84.9882 + (easting - 297200) / 100750;
  return { easting, northing, lat, lon };
}
