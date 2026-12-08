import { extractFeatureStack } from './features';
import { computeBoundaryDistance, createRng, generateSyntheticLandscape } from './landscape';
import {
  AblationEntry,
  ClassGainLoss,
  ClassMetrics,
  DistanceBinMetric,
  ExperimentConfig,
  ExperimentResult,
  FeatureGroupImportance,
  FeatureStack,
  ImportedBundlePayload,
  LAND_COVER_CLASSES,
  LandCoverId,
  LandscapeScene,
  McNemarResult,
  ModelEvaluation,
} from './types';

const NUM_CLASSES = LAND_COVER_CLASSES.length;

interface TreeNode {
  leaf: boolean;
  prediction: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

interface RandomForestModel {
  trees: TreeNode[];
  featureIndices: number[];
}

/** Build flat column-major feature arrays: 11 spectral + 11 spatial = 22 features */
function buildFeatureColumns(scene: LandscapeScene, f: FeatureStack): Float32Array[] {
  const { b2, b3, b4, b8, b11, b12 } = scene.bands;
  return [
    // Group 0: Spectral Bands (0..5)
    b2,
    b3,
    b4,
    b8,
    b11,
    b12,
    // Group 1: Spectral Indices (6..10)
    f.ndvi,
    f.savi,
    f.mndwi,
    f.ndbi,
    f.bsi,
    // Group 2: Local Mean (11..14)
    f.ndviMean,
    f.nirMean,
    f.swirMean,
    f.mndwiMean,
    // Group 3: Local Std (15..16)
    f.ndviStd,
    f.nirStd,
    // Group 4: Edge Gradient (17..18)
    f.sobelNdvi,
    f.sobelNir,
    // Group 5: GLCM Texture (19..21)
    f.glcmContrast,
    f.glcmHomogeneity,
    f.glcmEntropy,
  ];
}

const MODEL_A_FEATURES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const MODEL_B_FEATURES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];

/** Balanced class weights: w_c = N / (K * n_c) */
function computeBalancedWeights(sampleIndices: number[], labels: Uint8Array): Float64Array {
  const counts = new Float64Array(NUM_CLASSES);
  for (let i = 0; i < sampleIndices.length; i++) {
    counts[labels[sampleIndices[i]]]++;
  }
  const weights = new Float64Array(NUM_CLASSES);
  const n = sampleIndices.length;
  for (let c = 0; c < NUM_CLASSES; c++) {
    weights[c] = counts[c] > 0 ? n / (NUM_CLASSES * counts[c]) : 1.0;
  }
  return weights;
}

/** Recursive CART tree with weighted Gini impurity */
function buildTree(
  indices: number[],
  columns: Float32Array[],
  labels: Uint8Array,
  featurePool: number[],
  classWeights: Float64Array,
  rng: () => number,
  depth: number,
  maxDepth: number,
  minLeaf: number,
  maxFeatures: number
): TreeNode {
  const classW = new Float64Array(NUM_CLASSES);
  let totalW = 0;
  for (let i = 0; i < indices.length; i++) {
    const c = labels[indices[i]];
    const w = classWeights[c];
    classW[c] += w;
    totalW += w;
  }

  let bestClass = 0;
  let bestClassW = -1;
  let activeClasses = 0;
  for (let c = 0; c < NUM_CLASSES; c++) {
    if (classW[c] > 0) activeClasses++;
    if (classW[c] > bestClassW) {
      bestClassW = classW[c];
      bestClass = c;
    }
  }

  if (depth >= maxDepth || indices.length < minLeaf * 2 || activeClasses <= 1) {
    return { leaf: true, prediction: bestClass };
  }

  // Parent weighted Gini impurity
  let parentSumSq = 0;
  for (let c = 0; c < NUM_CLASSES; c++) {
    const p = classW[c] / totalW;
    parentSumSq += p * p;
  }
  const parentGini = 1 - parentSumSq;

  // Sample mtry features without replacement
  const candFeatures: number[] = [];
  const used = new Set<number>();
  const mtry = Math.min(maxFeatures, featurePool.length);
  while (candFeatures.length < mtry) {
    const pick = featurePool[Math.floor(rng() * featurePool.length)];
    if (!used.has(pick)) {
      used.add(pick);
      candFeatures.push(pick);
    }
  }

  let bestGain = 1e-6;
  let bestFeat = -1;
  let bestThresh = 0;

  const leftW = new Float64Array(NUM_CLASSES);
  const rightW = new Float64Array(NUM_CLASSES);
  const THRESH_SAMPLES = 7;

  for (let fIdx = 0; fIdx < candFeatures.length; fIdx++) {
    const feat = candFeatures[fIdx];
    const col = columns[feat];

    // Draw candidate thresholds from random observations in the node (Extra/Quantile hybrid)
    for (let t = 0; t < THRESH_SAMPLES; t++) {
      const randIdx = indices[Math.floor(rng() * indices.length)];
      const thresh = col[randIdx];
      if (Number.isNaN(thresh)) continue;

      leftW.fill(0);
      rightW.fill(0);
      let lwSum = 0;
      let rwSum = 0;
      let lCount = 0;
      let rCount = 0;

      for (let i = 0; i < indices.length; i++) {
        const pxIdx = indices[i];
        const v = col[pxIdx];
        const c = labels[pxIdx];
        const w = classWeights[c];
        if (v <= thresh) {
          leftW[c] += w;
          lwSum += w;
          lCount++;
        } else {
          rightW[c] += w;
          rwSum += w;
          rCount++;
        }
      }

      if (lCount < minLeaf || rCount < minLeaf || lwSum <= 0 || rwSum <= 0) continue;

      let lSq = 0;
      let rSq = 0;
      for (let c = 0; c < NUM_CLASSES; c++) {
        const lp = leftW[c] / lwSum;
        const rp = rightW[c] / rwSum;
        lSq += lp * lp;
        rSq += rp * rp;
      }
      const giniLeft = 1 - lSq;
      const giniRight = 1 - rSq;
      const weightedGini = (lwSum * giniLeft + rwSum * giniRight) / totalW;
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = feat;
        bestThresh = thresh;
      }
    }
  }

  if (bestFeat === -1) {
    return { leaf: true, prediction: bestClass };
  }

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  const bestCol = columns[bestFeat];
  for (let i = 0; i < indices.length; i++) {
    const pxIdx = indices[i];
    if (bestCol[pxIdx] <= bestThresh) leftIndices.push(pxIdx);
    else rightIndices.push(pxIdx);
  }

  if (leftIndices.length < minLeaf || rightIndices.length < minLeaf) {
    return { leaf: true, prediction: bestClass };
  }

  return {
    leaf: false,
    prediction: bestClass,
    featureIndex: bestFeat,
    threshold: bestThresh,
    left: buildTree(leftIndices, columns, labels, featurePool, classWeights, rng, depth + 1, maxDepth, minLeaf, maxFeatures),
    right: buildTree(rightIndices, columns, labels, featurePool, classWeights, rng, depth + 1, maxDepth, minLeaf, maxFeatures),
  };
}

function trainRandomForest(
  trainIndices: number[],
  columns: Float32Array[],
  labels: Uint8Array,
  featureIndices: number[],
  nTrees: number,
  seed: number
): RandomForestModel {
  const rng = createRng(seed);
  const classWeights = computeBalancedWeights(trainIndices, labels);
  const maxFeatures = Math.max(2, Math.floor(Math.sqrt(featureIndices.length)));
  const maxDepth = 8;
  const minLeaf = 4;
  const trees: TreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    // Bootstrap sample
    const bag: number[] = new Array(trainIndices.length);
    for (let i = 0; i < trainIndices.length; i++) {
      bag[i] = trainIndices[Math.floor(rng() * trainIndices.length)];
    }
    trees.push(buildTree(bag, columns, labels, featureIndices, classWeights, rng, 0, maxDepth, minLeaf, maxFeatures));
  }

  return { trees, featureIndices };
}

function predictSinglePixel(model: RandomForestModel, columns: Float32Array[], pxIdx: number): number {
  const votes = new Int32Array(NUM_CLASSES);
  const { trees } = model;
  for (let t = 0; t < trees.length; t++) {
    let node = trees[t];
    while (!node.leaf) {
      const v = columns[node.featureIndex!][pxIdx];
      node = v <= node.threshold! ? node.left! : node.right!;
    }
    votes[node.prediction]++;
  }
  let best = 0;
  let bestVotes = -1;
  for (let c = 0; c < NUM_CLASSES; c++) {
    if (votes[c] > bestVotes) {
      bestVotes = votes[c];
      best = c;
    }
  }
  return best;
}

function predictRaster(
  model: RandomForestModel,
  columns: Float32Array[],
  cloudMask: Uint8Array,
  nPixels: number
): Uint8Array {
  const pred = new Uint8Array(nPixels);
  for (let i = 0; i < nPixels; i++) {
    if (cloudMask[i] === 1 || Number.isNaN(columns[0][i])) {
      pred[i] = 255;
    } else {
      pred[i] = predictSinglePixel(model, columns, i);
    }
  }
  return pred;
}

function predictSubset(model: RandomForestModel, columns: Float32Array[], indices: number[]): Uint8Array {
  const out = new Uint8Array(indices.length);
  for (let i = 0; i < indices.length; i++) {
    out[i] = predictSinglePixel(model, columns, indices[i]);
  }
  return out;
}

/** Evaluate predictions on a specific list of pixel indices including Olofsson et al. (2014) Area-Weighted OA */
export function evaluatePredictions(
  labels: Uint8Array,
  preds: Uint8Array,
  evalIndices: number[],
  subsetAligned = false
): ModelEvaluation {
  const cm: number[][] = Array.from({ length: NUM_CLASSES }, () => new Array(NUM_CLASSES).fill(0));
  let total = 0;
  let correct = 0;

  for (let i = 0; i < evalIndices.length; i++) {
    const pxIdx = evalIndices[i];
    const p = subsetAligned ? preds[i] : preds[pxIdx];
    if (p === 255 || p >= NUM_CLASSES) continue;
    const t = labels[pxIdx];
    if (t >= NUM_CLASSES) continue;
    cm[t][p]++;
    total++;
    if (t === p) correct++;
  }

  const perClass: ClassMetrics[] = [];
  let sumRecall = 0;
  let sumF1 = 0;
  let activeClassCount = 0;

  // Map-area weights W_i based on predicted class counts (Olofsson et al. 2014)
  const predTotals = new Array(NUM_CLASSES).fill(0);
  for (let t = 0; t < NUM_CLASSES; t++) {
    for (let p = 0; p < NUM_CLASSES; p++) {
      predTotals[p] += cm[t][p];
    }
  }

  let areaWeightedOA = 0;
  let areaWeightedVar = 0;

  for (let c = 0; c < NUM_CLASSES; c++) {
    const tp = cm[c][c];
    let rowSum = 0;
    for (let p = 0; p < NUM_CLASSES; p++) rowSum += cm[c][p];
    const colSum = predTotals[c];

    const precision = colSum > 0 ? tp / colSum : 0; // User's accuracy U_i
    const recall = rowSum > 0 ? tp / rowSum : 0; // Producer's accuracy
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClass.push({
      classId: c as LandCoverId,
      support: rowSum,
      precision,
      recall,
      f1,
    });

    if (rowSum > 0) {
      sumRecall += recall;
      sumF1 += f1;
      activeClassCount++;
    }

    if (total > 0 && colSum > 1) {
      const Wi = colSum / total;
      areaWeightedOA += Wi * precision;
      areaWeightedVar += Wi * Wi * ((precision * (1 - precision)) / (colSum - 1));
    }
  }

  return {
    overallAccuracy: total > 0 ? correct / total : 0,
    balancedAccuracy: activeClassCount > 0 ? sumRecall / activeClassCount : 0,
    macroF1: activeClassCount > 0 ? sumF1 / activeClassCount : 0,
    areaWeightedOA,
    areaWeightedOASE: Math.sqrt(Math.max(0, areaWeightedVar)),
    confusionMatrix: cm,
    perClass,
    totalEvaluated: total,
  };
}

/** Complementary error function approximation (Abramowitz & Stegun 7.1.26) for chi2 df=1 p-value */
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1.0 / (1.0 + 0.5 * z);
  const ans =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? ans : 2.0 - ans;
}

/** Paired McNemar's test with Edwards continuity correction on held-out test pixels */
function computeMcNemar(
  labels: Uint8Array,
  predA: Uint8Array,
  predB: Uint8Array,
  testIndices: number[]
): McNemarResult {
  let bothCorrect = 0;
  let onlyModelACorrect = 0; // b (Model B hurts)
  let onlyModelBCorrect = 0; // c (Model B gains)
  let bothWrong = 0;

  for (let i = 0; i < testIndices.length; i++) {
    const idx = testIndices[i];
    const pA = predA[idx];
    const pB = predB[idx];
    if (pA === 255 || pB === 255) continue;
    const t = labels[idx];
    const okA = pA === t;
    const okB = pB === t;
    if (okA && okB) bothCorrect++;
    else if (okA && !okB) onlyModelACorrect++;
    else if (!okA && okB) onlyModelBCorrect++;
    else bothWrong++;
  }

  const b = onlyModelACorrect;
  const c = onlyModelBCorrect;
  const denom = b + c;
  const chi2 = denom > 0 ? Math.pow(Math.max(0, Math.abs(b - c) - 1), 2) / denom : 0;
  const pValue = denom > 0 ? erfc(Math.sqrt(chi2 / 2)) : 1.0;

  return {
    bothCorrect,
    onlyModelACorrect,
    onlyModelBCorrect,
    bothWrong,
    chi2,
    pValue,
  };
}

/** Spatial Block Bootstrap 95% CI for ΔMacro-F1 (resampling spatial blocks, never individual pixels) */
function computeBlockBootstrapCI(
  labels: Uint8Array,
  predA: Uint8Array,
  predB: Uint8Array,
  blockIds: Uint8Array,
  testIndices: number[],
  seed: number,
  nResamples = 400
): { meanDeltaMacroF1: number; lower95: number; upper95: number; nResamples: number } {
  // Group test pixels by block id and precompute per-block confusion matrices for speed
  const blockMap = new Map<number, { cmA: number[][]; cmB: number[][] }>();
  for (let i = 0; i < testIndices.length; i++) {
    const idx = testIndices[i];
    if (predA[idx] === 255 || predB[idx] === 255) continue;
    const bId = blockIds[idx];
    let entry = blockMap.get(bId);
    if (!entry) {
      entry = {
        cmA: Array.from({ length: NUM_CLASSES }, () => new Array(NUM_CLASSES).fill(0)),
        cmB: Array.from({ length: NUM_CLASSES }, () => new Array(NUM_CLASSES).fill(0)),
      };
      blockMap.set(bId, entry);
    }
    const t = labels[idx];
    entry.cmA[t][predA[idx]]++;
    entry.cmB[t][predB[idx]]++;
  }

  const blocks = Array.from(blockMap.values());
  if (blocks.length === 0) {
    return { meanDeltaMacroF1: 0, lower95: 0, upper95: 0, nResamples };
  }

  const macroF1FromCm = (cm: number[][]) => {
    let sumF1 = 0;
    let active = 0;
    for (let c = 0; c < NUM_CLASSES; c++) {
      let row = 0;
      let col = 0;
      for (let k = 0; k < NUM_CLASSES; k++) {
        row += cm[c][k];
        col += cm[k][c];
      }
      if (row > 0) {
        const tp = cm[c][c];
        const p = col > 0 ? tp / col : 0;
        const r = tp / row;
        sumF1 += p + r > 0 ? (2 * p * r) / (p + r) : 0;
        active++;
      }
    }
    return active > 0 ? sumF1 / active : 0;
  };

  const rng = createRng(seed + 999);
  const deltas: number[] = new Array(nResamples);
  let sumDelta = 0;

  for (let b = 0; b < nResamples; b++) {
    const aggA: number[][] = Array.from({ length: NUM_CLASSES }, () => new Array(NUM_CLASSES).fill(0));
    const aggB: number[][] = Array.from({ length: NUM_CLASSES }, () => new Array(NUM_CLASSES).fill(0));

    for (let k = 0; k < blocks.length; k++) {
      const picked = blocks[Math.floor(rng() * blocks.length)];
      for (let r = 0; r < NUM_CLASSES; r++) {
        for (let c = 0; c < NUM_CLASSES; c++) {
          aggA[r][c] += picked.cmA[r][c];
          aggB[r][c] += picked.cmB[r][c];
        }
      }
    }

    const d = macroF1FromCm(aggB) - macroF1FromCm(aggA);
    deltas[b] = d;
    sumDelta += d;
  }

  deltas.sort((a, b) => a - b);
  return {
    meanDeltaMacroF1: sumDelta / nResamples,
    lower95: deltas[Math.floor(0.025 * nResamples)],
    upper95: deltas[Math.floor(0.975 * nResamples)],
    nResamples,
  };
}

/** Stratified sampling of training pixels within Train-role blocks only */
function sampleStratifiedIndices(
  candidateIndices: number[],
  labels: Uint8Array,
  maxPerClass: number,
  seed: number
): number[] {
  const rng = createRng(seed);
  const byClass: number[][] = Array.from({ length: NUM_CLASSES }, () => []);
  for (let i = 0; i < candidateIndices.length; i++) {
    const idx = candidateIndices[i];
    byClass[labels[idx]].push(idx);
  }
  const selected: number[] = [];
  for (let c = 0; c < NUM_CLASSES; c++) {
    const arr = byClass[c];
    // Fisher-Yates shuffle partial
    const take = Math.min(arr.length, maxPerClass);
    for (let i = 0; i < take; i++) {
      const j = i + Math.floor(rng() * (arr.length - i));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
      selected.push(arr[i]);
    }
  }
  return selected;
}

/** Compute accuracy binned by Euclidean distance to nearest class boundary */
function computeDistanceBins(
  scene: LandscapeScene,
  predA: Uint8Array,
  predB: Uint8Array,
  testIndices: number[]
): DistanceBinMetric[] {
  const specs = [
    { label: '0 m (Edge)', min: 0, max: 1 },
    { label: '10–20 m', min: 1, max: 21 },
    { label: '20–40 m', min: 21, max: 41 },
    { label: '40–70 m', min: 41, max: 71 },
    { label: '> 70 m', min: 71, max: 1e6 },
  ];

  const stats = specs.map((s) => ({ ...s, count: 0, okA: 0, okB: 0 }));

  for (let i = 0; i < testIndices.length; i++) {
    const idx = testIndices[i];
    if (predA[idx] === 255 || predB[idx] === 255) continue;
    const d = scene.boundaryDistanceMeters[idx];
    const t = scene.labels[idx];
    const okA = predA[idx] === t ? 1 : 0;
    const okB = predB[idx] === t ? 1 : 0;
    for (let b = 0; b < stats.length; b++) {
      if (d >= stats[b].min && d < stats[b].max) {
        stats[b].count++;
        stats[b].okA += okA;
        stats[b].okB += okB;
        break;
      }
    }
  }

  return stats.map((s) => {
    const accA = s.count > 0 ? s.okA / s.count : 0;
    const accB = s.count > 0 ? s.okB / s.count : 0;
    return {
      label: s.label,
      minMeters: s.min,
      maxMeters: s.max,
      count: s.count,
      modelAAccuracy: accA,
      modelBAccuracy: accB,
      delta: accB - accA,
    };
  });
}

/** Per-class count of pixels where Model B gained vs hurt relative to Model A */
function computeClassGainLoss(
  labels: Uint8Array,
  predA: Uint8Array,
  predB: Uint8Array,
  testIndices: number[]
): ClassGainLoss[] {
  const counts = Array.from({ length: NUM_CLASSES }, () => ({ total: 0, gains: 0, hurts: 0 }));
  for (let i = 0; i < testIndices.length; i++) {
    const idx = testIndices[i];
    if (predA[idx] === 255 || predB[idx] === 255) continue;
    const t = labels[idx];
    const okA = predA[idx] === t;
    const okB = predB[idx] === t;
    counts[t].total++;
    if (!okA && okB) counts[t].gains++;
    else if (okA && !okB) counts[t].hurts++;
  }
  return counts.map((c, id) => ({
    classId: id as LandCoverId,
    testPixels: c.total,
    modelBGains: c.gains,
    modelBHurts: c.hurts,
    netGain: c.gains - c.hurts,
    netGainPct: c.total > 0 ? ((c.gains - c.hurts) / c.total) * 100 : 0,
  }));
}

/** Build 4-way error map raster: 0=Both right, 1=Model B gains, 2=Model B hurts, 3=Both wrong, 255=masked */
function buildErrorMap(labels: Uint8Array, predA: Uint8Array, predB: Uint8Array): Uint8Array {
  const err = new Uint8Array(labels.length);
  for (let i = 0; i < labels.length; i++) {
    if (predA[i] === 255 || predB[i] === 255) {
      err[i] = 255;
      continue;
    }
    const okA = predA[i] === labels[i];
    const okB = predB[i] === labels[i];
    if (okA && okB) err[i] = 0;
    else if (!okA && okB) err[i] = 1;
    else if (okA && !okB) err[i] = 2;
    else err[i] = 3;
  }
  return err;
}

/** Grouped permutation importance on held-out test set for Model B */
function computeGroupedPermutationImportance(
  modelB: RandomForestModel,
  baseColumns: Float32Array[],
  labels: Uint8Array,
  testIndices: number[],
  baseMacroF1: number,
  seed: number
): FeatureGroupImportance[] {
  const groups: Array<{ group: string; cols: number[] }> = [
    { group: 'Spectral Bands (B2–B12)', cols: [0, 1, 2, 3, 4, 5] },
    { group: 'Spectral Indices (NDVI–BSI)', cols: [6, 7, 8, 9, 10] },
    { group: 'Local Mean (k×k)', cols: [11, 12, 13, 14] },
    { group: 'Local Std Dev (k×k)', cols: [15, 16] },
    { group: 'Sobel Edge Gradient', cols: [17, 18] },
    { group: 'GLCM Texture (NIR)', cols: [19, 20, 21] },
  ];

  // Subsample up to 2,500 test pixels deterministically for fast exact grouped permutation
  const rng = createRng(seed + 777);
  const evalSub: number[] = [];
  const step = Math.max(1, Math.floor(testIndices.length / 2500));
  for (let i = 0; i < testIndices.length; i += step) {
    evalSub.push(testIndices[i]);
  }
  const baseSubPred = predictSubset(modelB, baseColumns, evalSub);
  const baseSubF1 = evaluatePredictions(labels, baseSubPred, evalSub, true).macroF1;
  const scaleFactor = baseSubF1 > 0 ? baseMacroF1 / baseSubF1 : 1;

  const permOrder = new Int32Array(evalSub.length);
  for (let i = 0; i < evalSub.length; i++) permOrder[i] = i;

  const results: FeatureGroupImportance[] = [];

  for (const g of groups) {
    // Shuffle permutation order
    for (let i = permOrder.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = permOrder[i];
      permOrder[i] = permOrder[j];
      permOrder[j] = tmp;
    }

    // Clone only columns in this group
    const modCols = baseColumns.slice();
    for (const cIdx of g.cols) {
      const copy = new Float32Array(baseColumns[cIdx]);
      for (let i = 0; i < evalSub.length; i++) {
        copy[evalSub[i]] = baseColumns[cIdx][evalSub[permOrder[i]]];
      }
      modCols[cIdx] = copy;
    }

    const permPred = predictSubset(modelB, modCols, evalSub);
    const permF1 = evaluatePredictions(labels, permPred, evalSub, true).macroF1;
    const drop = Math.max(0, (baseSubF1 - permF1) * scaleFactor);

    results.push({
      group: g.group,
      deltaMacroF1: drop,
      model: 'Model B',
    });
  }

  return results.sort((a, b) => b.deltaMacroF1 - a.deltaMacroF1);
}

/** Run the complete reproducible live computational experiment */
export function runLiveExperiment(config: ExperimentConfig): ExperimentResult {
  const t0 = performance.now();

  const scene = generateSyntheticLandscape(config.seed, config.sensorNoise, config.includeCloudMask);
  const { width, height } = scene.meta;
  const nPixels = width * height;
  const features = extractFeatureStack(scene.bands, width, height, config.windowSize);
  const columns = buildFeatureColumns(scene, features);

  // Separate valid pixel indices by spatial block role (Train = 0, Buffer = 1 excluded, Test = 2)
  const trainPool: number[] = [];
  const testIndices: number[] = [];
  const allValid: number[] = [];

  for (let i = 0; i < nPixels; i++) {
    if (scene.bands.cloudMask[i] === 1 || Number.isNaN(columns[0][i])) continue;
    allValid.push(i);
    if (scene.blockRoles[i] === 0) trainPool.push(i);
    else if (scene.blockRoles[i] === 2) testIndices.push(i);
  }

  // Stratified training sample from spatially separated Train blocks (240/class max -> ~1,200 training pixels)
  const trainSample = sampleStratifiedIndices(trainPool, scene.labels, 240, config.seed + 11);

  // Train Model A (Spectral-Only) and Model B (Spectral + Spatial Context) with identical RF settings
  const modelA = trainRandomForest(trainSample, columns, scene.labels, MODEL_A_FEATURES, config.nTrees, config.seed + 101);
  const modelB = trainRandomForest(trainSample, columns, scene.labels, MODEL_B_FEATURES, config.nTrees, config.seed + 101);

  const predA = predictRaster(modelA, columns, scene.bands.cloudMask, nPixels);
  const predB = predictRaster(modelB, columns, scene.bands.cloudMask, nPixels);

  const evalA = evaluatePredictions(scene.labels, predA, testIndices);
  const evalB = evaluatePredictions(scene.labels, predB, testIndices);
  const mcnemar = computeMcNemar(scene.labels, predA, predB, testIndices);
  const bootstrapCI = computeBlockBootstrapCI(scene.labels, predA, predB, scene.blockIds, testIndices, config.seed, 250);
  const errorMap = buildErrorMap(scene.labels, predA, predB);
  const distanceBins = computeDistanceBins(scene, predA, predB, testIndices);
  const classGainLoss = computeClassGainLoss(scene.labels, predA, predB, testIndices);

  // Spatial Leakage Diagnostic: Random pixel split vs Buffered spatial block split
  const rngLeak = createRng(config.seed + 505);
  const shuffledValid = allValid.slice();
  for (let i = shuffledValid.length - 1; i > 0; i--) {
    const j = Math.floor(rngLeak() * (i + 1));
    const tmp = shuffledValid[i];
    shuffledValid[i] = shuffledValid[j];
    shuffledValid[j] = tmp;
  }
  const splitCut = Math.floor(shuffledValid.length * 0.62);
  const randTrainPool = shuffledValid.slice(0, splitCut);
  const randTestIndices = shuffledValid.slice(splitCut);
  const randTrainSample = sampleStratifiedIndices(randTrainPool, scene.labels, 240, config.seed + 506);

  const randModelA = trainRandomForest(randTrainSample, columns, scene.labels, MODEL_A_FEATURES, Math.min(12, config.nTrees), config.seed + 507);
  const randModelB = trainRandomForest(randTrainSample, columns, scene.labels, MODEL_B_FEATURES, Math.min(12, config.nTrees), config.seed + 507);
  const randPredA = predictSubset(randModelA, columns, randTestIndices);
  const randPredB = predictSubset(randModelB, columns, randTestIndices);
  const randomSplitEvalA = evaluatePredictions(scene.labels, randPredA, randTestIndices, true);
  const randomSplitEvalB = evaluatePredictions(scene.labels, randPredB, randTestIndices, true);

  // Stepwise Feature-Group Ablation on the exact same spatial Train/Test split
  const ablationSpecs: Array<{ stage: string; shortLabel: string; feats: number[]; precomputed?: ModelEvaluation }> = [
    { stage: 'Stage 1: Spectral Bands Only (B2–B12)', shortLabel: 'Bands', feats: [0, 1, 2, 3, 4, 5] },
    { stage: 'Stage 2: + Spectral Indices [Model A]', shortLabel: '+ Indices (M0)', feats: MODEL_A_FEATURES, precomputed: evalA },
    { stage: 'Stage 3: + Local Mean (k×k)', shortLabel: '+ Local Mean', feats: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14] },
    { stage: 'Stage 4: + Local Std Dev (k×k)', shortLabel: '+ Local Std', feats: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] },
    { stage: 'Stage 5: + Sobel & GLCM Texture [Model B]', shortLabel: '+ Texture (M1)', feats: MODEL_B_FEATURES, precomputed: evalB },
  ];

  const ablation: AblationEntry[] = ablationSpecs.map((spec) => {
    if (spec.precomputed) {
      return {
        stage: spec.stage,
        shortLabel: spec.shortLabel,
        featureCount: spec.feats.length,
        macroF1: spec.precomputed.macroF1,
        overallAccuracy: spec.precomputed.overallAccuracy,
        balancedAccuracy: spec.precomputed.balancedAccuracy,
      };
    }
    const m = trainRandomForest(trainSample, columns, scene.labels, spec.feats, Math.min(12, config.nTrees), config.seed + 101);
    const p = predictSubset(m, columns, testIndices);
    const ev = evaluatePredictions(scene.labels, p, testIndices, true);
    return {
      stage: spec.stage,
      shortLabel: spec.shortLabel,
      featureCount: spec.feats.length,
      macroF1: ev.macroF1,
      overallAccuracy: ev.overallAccuracy,
      balancedAccuracy: ev.balancedAccuracy,
    };
  });

  // Grouped Permutation Importance on held-out Test blocks
  const permutationImportance = computeGroupedPermutationImportance(
    modelB,
    columns,
    scene.labels,
    testIndices,
    evalB.macroF1,
    config.seed
  );

  const computeTimeMs = Math.round(performance.now() - t0);

  return {
    config,
    scene,
    features,
    predA,
    predB,
    errorMap,
    evalA,
    evalB,
    randomSplitEvalA,
    randomSplitEvalB,
    mcnemar,
    bootstrapCI,
    distanceBins,
    ablation,
    permutationImportance,
    classGainLoss,
    computeTimeMs,
  };
}

/** Parse and evaluate an externally exported Python pipeline JSON bundle (real Sentinel-2 / WorldCover results) */
export function evaluateImportedBundle(payload: ImportedBundlePayload): ExperimentResult {
  const t0 = performance.now();
  const { width, height } = payload;
  const n = width * height;
  if (!width || !height || payload.labels.length !== n || payload.predA.length !== n || payload.predB.length !== n) {
    throw new Error(`Dimension mismatch: expected ${n} pixels (${width}×${height}) across bands, labels, predA, and predB.`);
  }

  const toF32 = (arr: number[]) => Float32Array.from(arr.map((v) => (v === null || v === undefined ? NaN : v)));
  const cloudMask = payload.bands.cloudMask
    ? Uint8Array.from(payload.bands.cloudMask)
    : Uint8Array.from(payload.bands.b4.map((v) => (v === null || Number.isNaN(v) ? 1 : 0)));

  const labels = Uint8Array.from(payload.labels);
  const predA = Uint8Array.from(payload.predA);
  const predB = Uint8Array.from(payload.predB);

  const blockRoles = payload.blockRoles
    ? Uint8Array.from(payload.blockRoles)
    : new Uint8Array(n).fill(2); // Treat all pixels as test if roles omitted
  const blockIds = payload.blockIds
    ? Uint8Array.from(payload.blockIds)
    : Uint8Array.from({ length: n }, (_, i) => {
        const x = i % width;
        const y = Math.floor(i / width);
        return Math.floor((y / height) * 4) * 4 + Math.floor((x / width) * 4);
      });

  const resMeters = payload.meta?.resolutionMeters ?? 10;
  const scene: LandscapeScene = {
    meta: {
      datasetName: payload.meta?.datasetName ?? 'Imported Jehanabad Study Bundle',
      sourceType: 'imported-study',
      studyArea: payload.meta?.studyArea ?? 'Jehanabad District, Bihar, India',
      crs: payload.meta?.crs ?? 'EPSG:32645',
      resolutionMeters: resMeters,
      width,
      height,
      originEasting: payload.meta?.originEasting ?? 297200,
      originNorthing: payload.meta?.originNorthing ?? 2788400,
      compositePeriod: payload.meta?.compositePeriod ?? 'Rabi 2020–2021',
      provenanceNote:
        payload.meta?.provenanceNote ?? 'Imported directly from local Python geospatial research pipeline.',
    },
    bands: {
      b2: toF32(payload.bands.b2),
      b3: toF32(payload.bands.b3),
      b4: toF32(payload.bands.b4),
      b8: toF32(payload.bands.b8),
      b11: toF32(payload.bands.b11),
      b12: toF32(payload.bands.b12),
      cloudMask,
    },
    labels,
    blockIds,
    blockRoles,
    boundaryDistanceMeters: computeBoundaryDistance(labels, width, height, resMeters),
  };

  const windowSize = ([3, 5, 7, 9].includes(payload.windowSize ?? 5) ? payload.windowSize : 5) as 3 | 5 | 7 | 9;
  const features = extractFeatureStack(scene.bands, width, height, windowSize);

  const testIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (cloudMask[i] === 0 && blockRoles[i] === 2 && predA[i] !== 255 && predB[i] !== 255) {
      testIndices.push(i);
    }
  }

  const evalA = evaluatePredictions(labels, predA, testIndices);
  const evalB = evaluatePredictions(labels, predB, testIndices);
  const mcnemar = computeMcNemar(labels, predA, predB, testIndices);
  const bootstrapCI = computeBlockBootstrapCI(labels, predA, predB, blockIds, testIndices, 42);
  const errorMap = buildErrorMap(labels, predA, predB);
  const distanceBins = computeDistanceBins(scene, predA, predB, testIndices);
  const classGainLoss = computeClassGainLoss(labels, predA, predB, testIndices);

  return {
    config: {
      windowSize,
      sensorNoise: 0,
      includeCloudMask: cloudMask.some((v) => v === 1),
      seed: 42,
      nTrees: 0,
    },
    scene,
    features,
    predA,
    predB,
    errorMap,
    evalA,
    evalB,
    randomSplitEvalA: evalA,
    randomSplitEvalB: evalB,
    mcnemar,
    bootstrapCI,
    distanceBins,
    ablation: [
      {
        stage: 'Model A: Spectral-Only (Imported)',
        shortLabel: 'Model A (M0)',
        featureCount: 11,
        macroF1: evalA.macroF1,
        overallAccuracy: evalA.overallAccuracy,
        balancedAccuracy: evalA.balancedAccuracy,
      },
      {
        stage: 'Model B: Spectral + Spatial Context (Imported)',
        shortLabel: 'Model B (M1)',
        featureCount: 22,
        macroF1: evalB.macroF1,
        overallAccuracy: evalB.overallAccuracy,
        balancedAccuracy: evalB.balancedAccuracy,
      },
    ],
    permutationImportance: [],
    classGainLoss,
    computeTimeMs: Math.round(performance.now() - t0),
  };
}
