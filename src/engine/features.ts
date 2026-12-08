import { BandData, FeatureStack } from './types';

const EPS = 1e-6;

/**
 * NaN-aware normalized box filter computing local mean and local standard deviation
 * inside a k x k window using integral images (summed-area tables) in O(N) time.
 * Masked/cloud pixels (NaN) are strictly excluded from both numerator and denominator.
 */
export function nanAwareLocalMeanStd(
  src: Float32Array,
  width: number,
  height: number,
  windowSize: number
): { mean: Float32Array; std: Float32Array } {
  const n = width * height;
  const mean = new Float32Array(n);
  const std = new Float32Array(n);
  const radius = Math.floor(windowSize / 2);

  // Integral tables with 1-pixel zero border: (width+1) x (height+1)
  const iw = width + 1;
  const ih = height + 1;
  const sumVal = new Float64Array(iw * ih);
  const sumSq = new Float64Array(iw * ih);
  const sumCnt = new Int32Array(iw * ih);

  for (let y = 0; y < height; y++) {
    let rowVal = 0;
    let rowSq = 0;
    let rowCnt = 0;
    for (let x = 0; x < width; x++) {
      const v = src[y * width + x];
      if (!Number.isNaN(v)) {
        rowVal += v;
        rowSq += v * v;
        rowCnt += 1;
      }
      const ii = (y + 1) * iw + (x + 1);
      const up = y * iw + (x + 1);
      sumVal[ii] = sumVal[up] + rowVal;
      sumSq[ii] = sumSq[up] + rowSq;
      sumCnt[ii] = sumCnt[up] + rowCnt;
    }
  }

  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    const r0 = y0 * iw;
    const r1 = (y1 + 1) * iw;
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (Number.isNaN(src[idx])) {
        mean[idx] = NaN;
        std[idx] = NaN;
        continue;
      }
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      const c11 = r1 + (x1 + 1);
      const c01 = r0 + (x1 + 1);
      const c10 = r1 + x0;
      const c00 = r0 + x0;

      const cnt = sumCnt[c11] - sumCnt[c01] - sumCnt[c10] + sumCnt[c00];
      if (cnt <= 0) {
        mean[idx] = NaN;
        std[idx] = NaN;
      } else {
        const sv = sumVal[c11] - sumVal[c01] - sumVal[c10] + sumVal[c00];
        const sq = sumSq[c11] - sumSq[c01] - sumSq[c10] + sumSq[c00];
        const m = sv / cnt;
        const variance = Math.max(0, sq / cnt - m * m);
        mean[idx] = m;
        std[idx] = Math.sqrt(variance);
      }
    }
  }

  return { mean, std };
}

/** NaN-aware Sobel edge gradient magnitude |∇I| = sqrt(Gx^2 + Gy^2) */
export function nanAwareSobel(src: Float32Array, width: number, height: number): Float32Array {
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const center = src[idx];
      if (Number.isNaN(center)) {
        out[idx] = NaN;
        continue;
      }
      const sample = (xx: number, yy: number) => {
        const cx = Math.min(width - 1, Math.max(0, xx));
        const cy = Math.min(height - 1, Math.max(0, yy));
        const v = src[cy * width + cx];
        return Number.isNaN(v) ? center : v;
      };
      const tl = sample(x - 1, y - 1);
      const tc = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const ml = sample(x - 1, y);
      const mr = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const bc = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      out[idx] = Math.hypot(gx, gy) / 4;
    }
  }
  return out;
}

/**
 * Fast quantized Haralick GLCM texture features (16 grey levels, distance=1,
 * averaged across 0° and 90° symmetric pairs) within a k x k sliding window.
 * Computes Contrast, Homogeneity, and Entropy.
 */
export function computeGlcmTexture(
  src: Float32Array,
  width: number,
  height: number,
  windowSize: number
): { contrast: Float32Array; homogeneity: Float32Array; entropy: Float32Array } {
  const n = width * height;
  const levels = 16;
  const quant = new Int8Array(n);

  // Determine robust 2nd-98th percentile bounds for quantization
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = src[i];
    if (!Number.isNaN(v)) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  const span = Math.max(1e-5, maxV - minV);
  for (let i = 0; i < n; i++) {
    const v = src[i];
    if (Number.isNaN(v)) {
      quant[i] = -1;
    } else {
      const q = Math.floor(((v - minV) / span) * (levels - 1));
      quant[i] = Math.min(levels - 1, Math.max(0, q));
    }
  }

  // Precompute pairwise horizontal & vertical contrast/homogeneity contributions for O(N) integral sum
  const hContrast = new Float32Array(n);
  const hHomog = new Float32Array(n);
  const hValid = new Uint8Array(n);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const q0 = quant[idx];
      if (q0 < 0) continue;
      let cSum = 0;
      let hSum = 0;
      let pairs = 0;
      if (x + 1 < width && quant[idx + 1] >= 0) {
        const diff = q0 - quant[idx + 1];
        const d2 = diff * diff;
        cSum += d2;
        hSum += 1 / (1 + d2);
        pairs++;
      }
      if (y + 1 < height && quant[idx + width] >= 0) {
        const diff = q0 - quant[idx + width];
        const d2 = diff * diff;
        cSum += d2;
        hSum += 1 / (1 + d2);
        pairs++;
      }
      if (pairs > 0) {
        hContrast[idx] = cSum / pairs;
        hHomog[idx] = hSum / pairs;
        hValid[idx] = 1;
      }
    }
  }

  // Exact normalized box averages for GLCM Contrast & Homogeneity
  const contrastSrc = new Float32Array(n);
  const homogSrc = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    contrastSrc[i] = hValid[i] ? hContrast[i] : NaN;
    homogSrc[i] = hValid[i] ? hHomog[i] : NaN;
  }
  const contrast = nanAwareLocalMeanStd(contrastSrc, width, height, windowSize).mean;
  const homogeneity = nanAwareLocalMeanStd(homogSrc, width, height, windowSize).mean;

  // Local Shannon Entropy over 16 quantized levels in windowSize x windowSize
  const entropy = new Float32Array(n);
  const radius = Math.floor(windowSize / 2);
  const hist = new Int32Array(levels);

  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (quant[idx] < 0) {
        entropy[idx] = NaN;
        continue;
      }
      hist.fill(0);
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      let cnt = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const rowOff = yy * width;
        for (let xx = x0; xx <= x1; xx++) {
          const q = quant[rowOff + xx];
          if (q >= 0) {
            hist[q]++;
            cnt++;
          }
        }
      }
      if (cnt === 0) {
        entropy[idx] = NaN;
      } else {
        let ent = 0;
        for (let k = 0; k < levels; k++) {
          if (hist[k] > 0) {
            const p = hist[k] / cnt;
            ent -= p * Math.log2(p);
          }
        }
        entropy[idx] = ent;
      }
    }
  }

  return { contrast, homogeneity, entropy };
}

/** Extract full Model A (spectral) and Model B (spatial context) feature stacks */
export function extractFeatureStack(
  bands: BandData,
  width: number,
  height: number,
  windowSize: number
): FeatureStack {
  const n = width * height;
  const ndvi = new Float32Array(n);
  const savi = new Float32Array(n);
  const mndwi = new Float32Array(n);
  const ndbi = new Float32Array(n);
  const bsi = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    if (bands.cloudMask[i] === 1 || Number.isNaN(bands.b8[i])) {
      ndvi[i] = NaN;
      savi[i] = NaN;
      mndwi[i] = NaN;
      ndbi[i] = NaN;
      bsi[i] = NaN;
      continue;
    }
    const b2 = bands.b2[i];
    const b3 = bands.b3[i];
    const b4 = bands.b4[i];
    const b8 = bands.b8[i];
    const b11 = bands.b11[i];

    ndvi[i] = (b8 - b4) / (b8 + b4 + EPS);
    savi[i] = (1.5 * (b8 - b4)) / (b8 + b4 + 0.5 + EPS);
    mndwi[i] = (b3 - b11) / (b3 + b11 + EPS);
    ndbi[i] = (b11 - b8) / (b11 + b8 + EPS);
    bsi[i] = (b11 + b4 - (b8 + b2)) / (b11 + b4 + b8 + b2 + EPS);
  }

  const ndviStats = nanAwareLocalMeanStd(ndvi, width, height, windowSize);
  const nirStats = nanAwareLocalMeanStd(bands.b8, width, height, windowSize);
  const swirStats = nanAwareLocalMeanStd(bands.b11, width, height, windowSize);
  const mndwiStats = nanAwareLocalMeanStd(mndwi, width, height, windowSize);

  const sobelNdvi = nanAwareSobel(ndvi, width, height);
  const sobelNir = nanAwareSobel(bands.b8, width, height);
  const glcm = computeGlcmTexture(bands.b8, width, height, windowSize);

  return {
    ndvi,
    savi,
    mndwi,
    ndbi,
    bsi,
    windowSize,
    ndviMean: ndviStats.mean,
    ndviStd: ndviStats.std,
    nirMean: nirStats.mean,
    nirStd: nirStats.std,
    swirMean: swirStats.mean,
    mndwiMean: mndwiStats.mean,
    sobelNdvi,
    sobelNir,
    glcmContrast: glcm.contrast,
    glcmHomogeneity: glcm.homogeneity,
    glcmEntropy: glcm.entropy,
  };
}
