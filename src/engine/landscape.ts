import { BandData, GeoMetadata, LandscapeScene } from './types';

/** Deterministic PRNG (Mulberry32) so every experiment is 100% reproducible */
export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller Gaussian sample */
function gaussianRng(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/** Smooth 2D value noise for realistic intra-field soil moisture & crop vigor variation */
function generateSmoothNoise(width: number, height: number, cellSize: number, rng: () => number): Float32Array {
  const gw = Math.ceil(width / cellSize) + 2;
  const gh = Math.ceil(height / cellSize) + 2;
  const grid = new Float32Array(gw * gh);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = rng() * 2 - 1;
  }
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const gy = y / cellSize;
    const y0 = Math.floor(gy);
    const ty = gy - y0;
    const sy = ty * ty * (3 - 2 * ty);
    for (let x = 0; x < width; x++) {
      const gx = x / cellSize;
      const x0 = Math.floor(gx);
      const tx = gx - x0;
      const sx = tx * tx * (3 - 2 * tx);
      const n00 = grid[y0 * gw + x0];
      const n10 = grid[y0 * gw + x0 + 1];
      const n01 = grid[(y0 + 1) * gw + x0];
      const n11 = grid[(y0 + 1) * gw + x0 + 1];
      const nx0 = n00 + (n10 - n00) * sx;
      const nx1 = n01 + (n11 - n01) * sx;
      out[y * width + x] = nx0 + (nx1 - nx0) * sy;
    }
  }
  return out;
}

/**
 * Physically grounded Sentinel-2 L2A Rabi-season surface reflectance profiles
 * Order: [B2 Blue, B3 Green, B4 Red, B8 NIR, B11 SWIR1, B12 SWIR2]
 */
const CLASS_REFLECTANCE_BASE: Record<number, [number, number, number, number, number, number]> = {
  // 0: Cropland (Rabi wheat/mustard/pulses — moderate-high NIR, low Red, moderate SWIR)
  0: [0.055, 0.088, 0.072, 0.365, 0.195, 0.105],
  // 1: Tree Cover (Mango orchards / groves — deeper green, high NIR, lower SWIR, higher texture)
  1: [0.038, 0.062, 0.044, 0.315, 0.132, 0.065],
  // 2: Built-up & Roads (Rural hamlets, brick/concrete, unpaved roads — higher visible & SWIR)
  2: [0.118, 0.145, 0.168, 0.215, 0.278, 0.228],
  // 3: Water (Turbid Gangetic canals / village ponds — higher green/blue, very low NIR & SWIR)
  3: [0.082, 0.104, 0.085, 0.046, 0.028, 0.021],
  // 4: Bare / Fallow Soil (Plowed alluvial soil — high red & SWIR, moderate NIR)
  4: [0.095, 0.132, 0.165, 0.242, 0.312, 0.245],
};

/** Exact 2D Chamfer-Euclidean distance to nearest class boundary (in meters) */
export function computeBoundaryDistance(
  labels: Uint8Array,
  width: number,
  height: number,
  resolutionMeters: number
): Float32Array {
  const INF = 1e6;
  const dist = new Float32Array(width * height);
  dist.fill(INF);

  // Mark pixels adjacent (4-connected) to a different land-cover class as distance 0
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const c = labels[idx];
      if (
        (x > 0 && labels[idx - 1] !== c) ||
        (x < width - 1 && labels[idx + 1] !== c) ||
        (y > 0 && labels[idx - width] !== c) ||
        (y < height - 1 && labels[idx + width] !== c)
      ) {
        dist[idx] = 0;
      }
    }
  }

  // Two-pass Chamfer 3-4-like Euclidean approximation (1.0 orthogonal, 1.4142 diagonal)
  const DIAG = Math.SQRT2;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      let d = dist[idx];
      if (d === 0) continue;
      if (x > 0) d = Math.min(d, dist[idx - 1] + 1);
      if (y > 0) d = Math.min(d, dist[idx - width] + 1);
      if (x > 0 && y > 0) d = Math.min(d, dist[idx - width - 1] + DIAG);
      if (x < width - 1 && y > 0) d = Math.min(d, dist[idx - width + 1] + DIAG);
      dist[idx] = d;
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const idx = y * width + x;
      let d = dist[idx];
      if (x < width - 1) d = Math.min(d, dist[idx + 1] + 1);
      if (y < height - 1) d = Math.min(d, dist[idx + width] + 1);
      if (x < width - 1 && y < height - 1) d = Math.min(d, dist[idx + width + 1] + DIAG);
      if (x > 0 && y < height - 1) d = Math.min(d, dist[idx + width - 1] + DIAG);
      dist[idx] = d;
    }
  }

  for (let i = 0; i < dist.length; i++) {
    dist[i] = Math.min(dist[i], 50) * resolutionMeters;
  }
  return dist;
}

/**
 * Generates a reproducible 160x160 (1.6 km x 1.6 km at 10 m) fragmented Gangetic smallholder
 * agricultural benchmark landscape anchored in Jehanabad, Bihar (EPSG:32645).
 */
export function generateSyntheticLandscape(
  seed: number,
  sensorNoise: number,
  includeCloudMask: boolean
): LandscapeScene {
  const width = 160;
  const height = 160;
  const n = width * height;
  const rng = createRng(seed);

  const labels = new Uint8Array(n); // Default 0 = Cropland
  const parcelId = new Int32Array(n);

  // 1. Voronoi-like smallholder parcels (avg ~0.35 ha = 35 pixels) for fragmented cropland & fallow
  const numParcels = 420;
  const px = new Float32Array(numParcels);
  const py = new Float32Array(numParcels);
  const pClass = new Uint8Array(numParcels);
  const pVigor = new Float32Array(numParcels);

  for (let i = 0; i < numParcels; i++) {
    px[i] = rng() * width;
    py[i] = rng() * height;
    // Slight aspect bias for rectangular Gangetic agricultural plots
    const r = rng();
    if (r < 0.74) pClass[i] = 0; // Cropland
    else if (r < 0.87) pClass[i] = 4; // Bare / Fallow plot
    else pClass[i] = 1; // Small orchard / tree grove
    pVigor[i] = (rng() - 0.5) * 0.12;
  }

  const warpX = generateSmoothNoise(width, height, 18, rng);
  const warpY = generateSmoothNoise(width, height, 18, rng);

  // Spatial hash grid (16x16 cells) for O(1) nearest-parcel lookup instead of scanning all 420 parcels
  const cellDim = 10;
  const gridW = Math.ceil(width / cellDim);
  const gridH = Math.ceil(height / cellDim);
  const cellBins: number[][] = Array.from({ length: gridW * gridH }, () => []);
  for (let i = 0; i < numParcels; i++) {
    const gx = Math.min(gridW - 1, Math.max(0, Math.floor(px[i] / cellDim)));
    const gy = Math.min(gridH - 1, Math.max(0, Math.floor(py[i] / cellDim)));
    cellBins[gy * gridW + gx].push(i);
  }

  for (let y = 0; y < height; y++) {
    const baseGy = Math.min(gridH - 1, Math.max(0, Math.floor(y / cellDim)));
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const wx = x + warpX[idx] * 2.2;
      const wy = y + warpY[idx] * 2.2;
      const baseGx = Math.min(gridW - 1, Math.max(0, Math.floor(x / cellDim)));

      let bestDist = 1e9;
      let bestP = 0;
      let found = false;

      for (let dy = -2; dy <= 2; dy++) {
        const gy = baseGy + dy;
        if (gy < 0 || gy >= gridH) continue;
        const rowOff = gy * gridW;
        for (let dx = -2; dx <= 2; dx++) {
          const gx = baseGx + dx;
          if (gx < 0 || gx >= gridW) continue;
          const bin = cellBins[rowOff + gx];
          for (let b = 0; b < bin.length; b++) {
            const i = bin[b];
            const ddx = Math.abs(wx - px[i]);
            const ddy = Math.abs(wy - py[i]) * 1.15;
            const d = ddx * ddx + ddy * ddy + 0.35 * (ddx + ddy);
            if (d < bestDist) {
              bestDist = d;
              bestP = i;
              found = true;
            }
          }
        }
      }

      if (!found) {
        for (let i = 0; i < numParcels; i++) {
          const ddx = Math.abs(wx - px[i]);
          const ddy = Math.abs(wy - py[i]) * 1.15;
          const d = ddx * ddx + ddy * ddy + 0.35 * (ddx + ddy);
          if (d < bestDist) {
            bestDist = d;
            bestP = i;
          }
        }
      }

      labels[idx] = pClass[bestP];
      parcelId[idx] = bestP;
    }
  }

  // 2. Compact rural hamlets (Built-up clusters) distributed across both train and test regions
  const hamletCenters = [
    [26, 28, 8.5],
    [102, 24, 9.0],
    [138, 62, 7.5],
    [54, 76, 9.5],
    [22, 128, 8.5],
    [108, 122, 10.0],
    [142, 140, 7.0],
    [68, 142, 6.5],
  ];
  for (const [cx, cy, rad] of hamletCenters) {
    for (let y = Math.max(0, Math.floor(cy - rad - 3)); y < Math.min(height, Math.ceil(cy + rad + 3)); y++) {
      for (let x = Math.max(0, Math.floor(cx - rad - 3)); x < Math.min(width, Math.ceil(cx + rad + 3)); x++) {
        const idx = y * width + x;
        const d = Math.hypot(x - cx, y - cy) + warpX[idx] * 2.1;
        if (d < rad) {
          labels[idx] = 2; // Built-up
        } else if (d < rad + 2.4 && rng() < 0.55) {
          labels[idx] = 1; // Village perimeter trees / orchards
        }
      }
    }
  }

  // 3. Village ponds (Ahars) — small water bodies near hamlets
  const ponds = [
    [39, 34, 4.2],
    [114, 33, 4.6],
    [65, 84, 4.4],
    [36, 134, 4.0],
    [96, 114, 4.8],
    [132, 74, 3.8],
  ];
  for (const [cx, cy, rad] of ponds) {
    for (let y = Math.max(0, Math.floor(cy - rad - 2)); y < Math.min(height, Math.ceil(cy + rad + 2)); y++) {
      for (let x = Math.max(0, Math.floor(cx - rad - 2)); x < Math.min(width, Math.ceil(cx + rad + 2)); x++) {
        const d = Math.hypot((x - cx) * 1.15, y - cy);
        if (d < rad) {
          labels[y * width + x] = 3; // Water
        }
      }
    }
  }

  // 4. Meandering river / main canal + thin 1-2 pixel irrigation pynes (critical test of smoothing!)
  for (let x = 0; x < width; x++) {
    const riverY = 52 + Math.sin(x * 0.045 + 0.5) * 14 + Math.cos(x * 0.02) * 5;
    for (let dy = -2; dy <= 2; dy++) {
      const y = Math.round(riverY + dy);
      if (y >= 0 && y < height) {
        if (Math.abs(dy) <= 1) labels[y * width + x] = 3; // 30m canal/river core
        else if (Math.abs(dy) === 2 && labels[y * width + x] === 0 && (x + y) % 3 === 0) {
          labels[y * width + x] = 4; // alluvial bank
        }
      }
    }
  }
  // Thin 1-pixel vertical irrigation pyne branches
  for (const bx of [44, 88, 126]) {
    for (let y = 0; y < height; y++) {
      const cx = Math.round(bx + Math.sin(y * 0.05 + bx) * 3.5);
      if (cx >= 0 && cx < width) {
        labels[y * width + cx] = 3;
      }
    }
  }

  // 5. Thin rural roads (1-2 pixels wide) linking hamlets — classic victim of spatial smoothing
  const drawRoad = (x0: number, y0: number, x1: number, y1: number, halfWidth: number) => {
    const steps = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)) * 2;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const rx = Math.round(x0 + (x1 - x0) * t + Math.sin(t * Math.PI * 2) * 2.5);
      const ry = Math.round(y0 + (y1 - y0) * t + Math.cos(t * Math.PI * 2) * 1.5);
      for (let dy = -halfWidth; dy <= halfWidth; dy++) {
        for (let dx = -halfWidth; dx <= halfWidth; dx++) {
          const xx = rx + dx;
          const yy = ry + dy;
          if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
            // Roads cross over cropland/bare/trees, bridge over water cleanly
            if (labels[yy * width + xx] !== 3 || (dx === 0 && dy === 0)) {
              labels[yy * width + xx] = 2;
            }
          }
        }
      }
    }
  };
  drawRoad(0, 26, 159, 28, 0); // 1-pixel (10m) east-west rural link road
  drawRoad(0, 126, 159, 124, 0); // 1-pixel southern road
  drawRoad(54, 0, 56, 159, 0); // 1-pixel north-south link road
  drawRoad(104, 0, 108, 159, 0); // 1-pixel eastern link road

  // 6. Generate 6-band Sentinel-2 surface reflectance with intra-parcel variability + texture
  const b2 = new Float32Array(n);
  const b3 = new Float32Array(n);
  const b4 = new Float32Array(n);
  const b8 = new Float32Array(n);
  const b11 = new Float32Array(n);
  const b12 = new Float32Array(n);

  const fineNoise = generateSmoothNoise(width, height, 4, rng);
  const canopyTexture = generateSmoothNoise(width, height, 2, rng);

  for (let i = 0; i < n; i++) {
    const c = labels[i];
    const base = CLASS_REFLECTANCE_BASE[c];
    const pv = pVigor[parcelId[i]] ?? 0;
    const fn = fineNoise[i] * 0.025;
    // Tree canopies and built-up hamlets have distinctive micro-spatial variance (detectable via std/GLCM)
    const texAmp = c === 1 ? 0.048 : c === 2 ? 0.042 : c === 0 ? 0.016 : 0.012;
    const tex = canopyTexture[i] * texAmp;

    // Slight spectral overlap between cropland/tree and built-up/bare creates realistic ambiguity
    const cropShift = c === 0 ? pv : 0;

    b2[i] = Math.max(0.005, base[0] + fn * 0.5 + tex * 0.4 + cropShift * 0.15);
    b3[i] = Math.max(0.005, base[1] + fn * 0.6 + tex * 0.5 + cropShift * 0.25);
    b4[i] = Math.max(0.005, base[2] + fn * 0.7 + tex * 0.5 - cropShift * 0.3);
    b8[i] = Math.max(0.005, base[3] + fn * 1.1 + tex * 1.2 + cropShift * 0.85);
    b11[i] = Math.max(0.005, base[4] + fn * 0.9 + tex * 0.8 - cropShift * 0.4);
    b12[i] = Math.max(0.005, base[5] + fn * 0.8 + tex * 0.7 - cropShift * 0.35);
  }

  // 7. Apply realistic optical sensor PSF / 20m SWIR mixed-pixel blurring
  const applyBlur = (arr: Float32Array, centerWeight: number): Float32Array => {
    const out = new Float32Array(n);
    const sideW = (1 - centerWeight) / 4;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const up = y > 0 ? arr[idx - width] : arr[idx];
        const dn = y < height - 1 ? arr[idx + width] : arr[idx];
        const lt = x > 0 ? arr[idx - 1] : arr[idx];
        const rt = x < width - 1 ? arr[idx + 1] : arr[idx];
        out[idx] = arr[idx] * centerWeight + (up + dn + lt + rt) * sideW;
      }
    }
    return out;
  };

  // 10m bands have mild PSF mixing; 20m resampled SWIR bands have stronger mixing
  const b2Blur = applyBlur(b2, 0.72);
  const b3Blur = applyBlur(b3, 0.72);
  const b4Blur = applyBlur(b4, 0.72);
  const b8Blur = applyBlur(b8, 0.72);
  const b11Blur = applyBlur(b11, 0.52);
  const b12Blur = applyBlur(b12, 0.52);

  // Add independent per-pixel atmospheric/sensor noise
  const clampRefl = (v: number) => Math.min(0.95, Math.max(0.003, v));
  for (let i = 0; i < n; i++) {
    b2Blur[i] = clampRefl(b2Blur[i] + gaussianRng(rng) * sensorNoise * 0.55);
    b3Blur[i] = clampRefl(b3Blur[i] + gaussianRng(rng) * sensorNoise * 0.65);
    b4Blur[i] = clampRefl(b4Blur[i] + gaussianRng(rng) * sensorNoise * 0.75);
    b8Blur[i] = clampRefl(b8Blur[i] + gaussianRng(rng) * sensorNoise * 1.15);
    b11Blur[i] = clampRefl(b11Blur[i] + gaussianRng(rng) * sensorNoise * 0.95);
    b12Blur[i] = clampRefl(b12Blur[i] + gaussianRng(rng) * sensorNoise * 0.85);
  }

  // 8. Optional realistic cloud/shadow mask (NaN in bands so NaN-aware convolution is tested)
  const cloudMask = new Uint8Array(n);
  if (includeCloudMask) {
    const cloudPatches = [
      [18, 62, 7.5],
      [124, 96, 8.5],
      [74, 18, 6.0],
    ];
    for (const [cx, cy, rad] of cloudPatches) {
      for (let y = Math.max(0, Math.floor(cy - rad - 2)); y < Math.min(height, Math.ceil(cy + rad + 2)); y++) {
        for (let x = Math.max(0, Math.floor(cx - rad - 2)); x < Math.min(width, Math.ceil(cx + rad + 2)); x++) {
          const idx = y * width + x;
          const d = Math.hypot((x - cx) * 0.9, (y - cy) * 1.1) + warpX[idx] * 1.8;
          if (d < rad) {
            cloudMask[idx] = 1;
            b2Blur[idx] = NaN;
            b3Blur[idx] = NaN;
            b4Blur[idx] = NaN;
            b8Blur[idx] = NaN;
            b11Blur[idx] = NaN;
            b12Blur[idx] = NaN;
          }
        }
      }
    }
  }

  // 9. Spatial Block Partitioning: 4x4 grid of 40x40 pixel (400m x 400m) blocks
  // Geographically separated test blocks with 5-pixel (50m) buffer >= max window radius (4px for k=9)
  const blockSize = 40;
  const bufferPx = 5;
  const testBlocks = new Set([1, 6, 9, 12, 14, 15]); // 6 held-out test blocks (~37.5%), 10 train blocks
  const blockIds = new Uint8Array(n);
  const blockRoles = new Uint8Array(n); // 0 = train, 1 = buffer, 2 = test

  for (let y = 0; y < height; y++) {
    const by = Math.min(3, Math.floor(y / blockSize));
    for (let x = 0; x < width; x++) {
      const bx = Math.min(3, Math.floor(x / blockSize));
      const bId = by * 4 + bx;
      const idx = y * width + x;
      blockIds[idx] = bId;
      blockRoles[idx] = testBlocks.has(bId) ? 2 : 0;
    }
  }

  // Apply 5-pixel buffer on training pixels adjacent to any test block so spatial windows never leak
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      if (blockRoles[idx] !== 0) continue;
      let nearTest = false;
      for (let dy = -bufferPx; dy <= bufferPx && !nearTest; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -bufferPx; dx <= bufferPx; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          if (blockRoles[ny * width + nx] === 2) {
            nearTest = true;
            break;
          }
        }
      }
      if (nearTest) blockRoles[idx] = 1; // Excluded buffer strip
    }
  }

  const boundaryDistanceMeters = computeBoundaryDistance(labels, width, height, 10);

  const bands: BandData = {
    b2: b2Blur,
    b3: b3Blur,
    b4: b4Blur,
    b8: b8Blur,
    b11: b11Blur,
    b12: b12Blur,
    cloudMask,
  };

  const meta: GeoMetadata = {
    datasetName: 'Jehanabad Fragmented Smallholder Benchmark (Synthetic)',
    sourceType: 'synthetic-benchmark',
    studyArea: 'Jehanabad District, Bihar, India (25.20°N, 84.99°E)',
    crs: 'EPSG:32645 (WGS 84 / UTM Zone 45N)',
    resolutionMeters: 10,
    width,
    height,
    originEasting: 297200,
    originNorthing: 2788400,
    compositePeriod: 'Simulated Rabi Season (Nov–Mar)',
    provenanceNote:
      'Physically modeled synthetic benchmark with real in-browser Random Forest training and buffered spatial validation. Import real Jehanabad Python pipeline JSON outputs to inspect Sentinel-2 / WorldCover results.',
  };

  return {
    meta,
    bands,
    labels,
    blockIds,
    blockRoles,
    boundaryDistanceMeters,
  };
}
