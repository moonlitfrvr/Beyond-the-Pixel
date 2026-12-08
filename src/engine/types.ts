export type LandCoverId = 0 | 1 | 2 | 3 | 4;

export interface LandCoverClass {
  id: LandCoverId;
  worldCoverCode: number;
  name: string;
  shortName: string;
  color: string;
  rgb: [number, number, number];
  description: string;
}

export const LAND_COVER_CLASSES: LandCoverClass[] = [
  {
    id: 0,
    worldCoverCode: 40,
    name: 'Cropland',
    shortName: 'Crop',
    color: '#D4A843',
    rgb: [212, 168, 67],
    description: 'Fragmented smallholder Rabi wheat, mustard, and pulse plots (< 1 ha).',
  },
  {
    id: 1,
    worldCoverCode: 10,
    name: 'Tree Cover',
    shortName: 'Tree',
    color: '#2E6F40',
    rgb: [46, 111, 64],
    description: 'Mango orchards, village groves, and boundary tree clusters.',
  },
  {
    id: 2,
    worldCoverCode: 50,
    name: 'Built-up & Roads',
    shortName: 'Built',
    color: '#B84A39',
    rgb: [184, 74, 57],
    description: 'Compact rural hamlets, brick kilns, and narrow 10–20 m roads.',
  },
  {
    id: 3,
    worldCoverCode: 80,
    name: 'Water',
    shortName: 'Water',
    color: '#2563EB',
    rgb: [37, 99, 235],
    description: 'Linear irrigation canals (pynes), village ponds (ahars), and channels.',
  },
  {
    id: 4,
    worldCoverCode: 60,
    name: 'Bare / Fallow',
    shortName: 'Bare',
    color: '#9C8F7E',
    rgb: [156, 143, 126],
    description: 'Plowed fallow plots, uncropped soil, and dry alluvial patches.',
  },
];

export type BlockRole = 0 | 1 | 2; // 0 = Train, 1 = Buffer (excluded), 2 = Test

export interface GeoMetadata {
  datasetName: string;
  sourceType: 'synthetic-benchmark' | 'imported-study';
  studyArea: string;
  crs: string;
  resolutionMeters: number;
  width: number;
  height: number;
  originEasting: number; // UTM 45N Easting (m) at top-left
  originNorthing: number; // UTM 45N Northing (m) at top-left
  compositePeriod: string;
  provenanceNote: string;
}

export interface BandData {
  b2: Float32Array; // Blue 490nm
  b3: Float32Array; // Green 560nm
  b4: Float32Array; // Red 665nm
  b8: Float32Array; // NIR 842nm
  b11: Float32Array; // SWIR1 1610nm
  b12: Float32Array; // SWIR2 2190nm
  cloudMask: Uint8Array; // 1 = cloud/shadow masked (NaN in bands), 0 = valid
}

export interface LandscapeScene {
  meta: GeoMetadata;
  bands: BandData;
  labels: Uint8Array; // Ground truth / reference class id (0..4)
  blockIds: Uint8Array; // Spatial block id (0..15)
  blockRoles: Uint8Array; // 0 = train, 1 = buffer, 2 = test
  boundaryDistanceMeters: Float32Array; // Euclidean distance to nearest class edge (m)
}

export interface FeatureStack {
  // Spectral indices
  ndvi: Float32Array;
  savi: Float32Array;
  mndwi: Float32Array;
  ndbi: Float32Array;
  bsi: Float32Array;
  // Spatial context features (window k x k)
  windowSize: number;
  ndviMean: Float32Array;
  ndviStd: Float32Array;
  nirMean: Float32Array;
  nirStd: Float32Array;
  swirMean: Float32Array;
  mndwiMean: Float32Array;
  sobelNdvi: Float32Array;
  sobelNir: Float32Array;
  glcmContrast: Float32Array;
  glcmHomogeneity: Float32Array;
  glcmEntropy: Float32Array;
}

export interface ClassMetrics {
  classId: LandCoverId;
  support: number;
  precision: number; // User's accuracy
  recall: number; // Producer's accuracy
  f1: number;
}

export interface ModelEvaluation {
  overallAccuracy: number;
  balancedAccuracy: number;
  macroF1: number;
  areaWeightedOA: number;
  areaWeightedOASE: number;
  confusionMatrix: number[][]; // [true][pred]
  perClass: ClassMetrics[];
  totalEvaluated: number;
}

export interface McNemarResult {
  bothCorrect: number;
  onlyModelACorrect: number; // Model B hurts (b)
  onlyModelBCorrect: number; // Model B gains (c)
  bothWrong: number;
  chi2: number;
  pValue: number;
}

export interface DistanceBinMetric {
  label: string;
  minMeters: number;
  maxMeters: number;
  count: number;
  modelAAccuracy: number;
  modelBAccuracy: number;
  delta: number;
}

export interface AblationEntry {
  stage: string;
  shortLabel: string;
  featureCount: number;
  macroF1: number;
  overallAccuracy: number;
  balancedAccuracy: number;
}

export interface FeatureGroupImportance {
  group: string;
  deltaMacroF1: number;
  model: 'Model A' | 'Model B';
}

export interface ClassGainLoss {
  classId: LandCoverId;
  testPixels: number;
  modelBGains: number;
  modelBHurts: number;
  netGain: number;
  netGainPct: number;
}

export interface ExperimentConfig {
  windowSize: 3 | 5 | 7 | 9;
  sensorNoise: number; // 0.015 to 0.06
  includeCloudMask: boolean;
  seed: number;
  nTrees: number;
}

export interface ExperimentResult {
  config: ExperimentConfig;
  scene: LandscapeScene;
  features: FeatureStack;
  predA: Uint8Array; // 255 = masked
  predB: Uint8Array; // 255 = masked
  // Error code per pixel: 0 = both correct, 1 = Model B gains, 2 = Model B hurts, 3 = both wrong, 255 = masked
  errorMap: Uint8Array;
  evalA: ModelEvaluation;
  evalB: ModelEvaluation;
  randomSplitEvalA: ModelEvaluation;
  randomSplitEvalB: ModelEvaluation;
  mcnemar: McNemarResult;
  bootstrapCI: {
    meanDeltaMacroF1: number;
    lower95: number;
    upper95: number;
    nResamples: number;
  };
  distanceBins: DistanceBinMetric[];
  ablation: AblationEntry[];
  permutationImportance: FeatureGroupImportance[];
  classGainLoss: ClassGainLoss[];
  computeTimeMs: number;
}

export type ExplorerLayerId =
  | 'trueColor'
  | 'falseColor'
  | 'ndvi'
  | 'mndwi'
  | 'ndbi'
  | 'bsi'
  | 'ndviStd'
  | 'sobelNdvi'
  | 'glcmContrast'
  | 'reference';

export type NavTab = 'explorer' | 'compare' | 'metrics' | 'errors' | 'methodology';

export interface ImportedBundlePayload {
  schemaVersion: string;
  meta: Partial<GeoMetadata>;
  width: number;
  height: number;
  bands: {
    b2: number[];
    b3: number[];
    b4: number[];
    b8: number[];
    b11: number[];
    b12: number[];
    cloudMask?: number[];
  };
  labels: number[];
  predA: number[];
  predB: number[];
  blockIds?: number[];
  blockRoles?: number[];
  windowSize?: number;
}
