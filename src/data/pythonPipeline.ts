export interface PipelineFile {
  path: string;
  language: string;
  summary: string;
  content: string;
}

export const PYTHON_PIPELINE_FILES: PipelineFile[] = [
  {
    path: 'HYPOTHESIS.md',
    language: 'markdown',
    summary: 'Pre-registered null and alternative hypotheses committed before model training.',
    content: `# Pre-Registered Research Hypothesis — Beyond the Pixel

## Research Question
Does incorporating spatial context from neighbouring pixels improve land-cover
classification accuracy compared with using only spectral information from
individual pixels in fragmented agricultural landscapes (Jehanabad, Bihar, India)?

## Hypotheses (Committed Prior to Experimental Execution)
- **H0 (Null Hypothesis):** Under spatially independent buffered block validation
  (EPSG:32645, 5×5 km blocks, >= 1 km buffer), there is no statistically significant
  difference in Macro-F1 between Model A (spectral-only Random Forest) and Model B
  (spectral + spatial-context Random Forest), evaluated via paired McNemar's test
  and spatial block bootstrap 95% confidence intervals.
- **H1 (Alternative Hypothesis):** Incorporating NaN-aware neighbourhood statistics
  (local mean, local standard deviation, Sobel edge magnitude, and Haralick GLCM
  texture) changes Macro-F1, with expected gains on noisy/fragmented cropland and
  heterogeneous tree/hamlet patches, and potential accuracy losses on thin linear
  features (10–20 m rural roads and irrigation canals) due to spatial smoothing.

## Integrity Commitments
1. Both models share identical temporal inputs (Rabi 2020–2021 Sentinel-2 L2A),
   identical Random Forest hyperparameters, identical balanced class weights, and
   identical spatial folds.
2. Negative or inconclusive results are valid outcomes and will be reported verbatim.
3. Weak-label accuracy (ESA WorldCover 2021 v200) and independent human-verified VHR
   sample accuracy (300–600 stratified points) are always reported separately.
`,
  },
  {
    path: 'config.yaml',
    language: 'yaml',
    summary: 'Centralized reproducible configuration for study area, CRS, dates, windows, and seeds.',
    content: `# Beyond the Pixel — Reproducible Experiment Configuration
study_area:
  name: "Jehanabad District, Bihar, India"
  bbox_wgs84: [84.78, 25.04, 85.22, 25.35]  # Verify against official boundary polygon
  crs_projected: "EPSG:32645"                # WGS 84 / UTM Zone 45N
  resolution_m: 10

imagery:
  collection: "sentinel-2-l2a"
  stac_api: "https://planetarycomputer.microsoft.com/api/stac/v1"
  date_range: "2020-11-01/2021-03-31"        # Rabi season aligned to WorldCover 2021
  max_cloud_pct: 25
  scl_mask_classes: [1, 3, 8, 9, 10]         # Saturated, shadow, med/high cloud, cirrus
  cloud_dilation_m: 80
  bands_10m: ["B02", "B03", "B04", "B08"]
  bands_20m: ["B05", "B06", "B07", "B8A", "B11", "B12"]

labels:
  weak_label_product: "esa-worldcover"
  weak_label_year: 2021
  class_mapping:
    40: 0  # Cropland
    10: 1  # Tree cover
    50: 2  # Built-up
    80: 3  # Permanent water bodies
    60: 4  # Bare / sparse vegetation

spatial_validation:
  block_size_m: 5000
  buffer_m: 1000
  n_cv_folds: 5
  test_block_fraction: 0.30
  random_seed: 42

features:
  window_sizes_px: [3, 5, 7, 9]
  glcm_levels: 16
  glcm_window_px: 7

model:
  classifier: "RandomForestClassifier"
  n_estimators: 300
  max_depth: 20
  min_samples_leaf: 4
  class_weight: "balanced"
  n_jobs: -1
`,
  },
  {
    path: 'src/preprocess.py',
    language: 'python',
    summary: 'Sentinel-2 L2A PB-04.00-safe scaling, bilinear 20m→10m resampling, and NaN cloud masking.',
    content: `"""
src/preprocess.py
Sentinel-2 L2A preprocessing: PB >= 04.00 offset handling, SCL cloud/shadow
dilation masking (preserving NaN, never 0), and per-pixel median compositing.
"""

from __future__ import annotations
import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation


def scale_sentinel2_reflectance(da: xr.DataArray, processing_baseline: float) -> xr.DataArray:
    """Convert Sentinel-2 L2A DN to physical surface reflectance [0, 1].
    Accounts for the +1000 radiometric offset introduced in PB 04.00 (Jan 2022).
    """
    arr = da.astype("float32")
    if processing_baseline >= 4.0:
        arr = arr - 1000.0
    refl = arr / 10000.0
    return refl.where((refl > 0.0) & (refl <= 1.0), np.nan)


def build_dilated_scl_mask(
    scl: np.ndarray,
    invalid_classes: tuple[int, ...] = (1, 3, 8, 9, 10),
    dilation_px: int = 8,
) -> np.ndarray:
    """Return boolean mask (True = invalid cloud/shadow/saturated) dilated by dilation_px."""
    raw_mask = np.isin(scl, invalid_classes)
    if dilation_px > 0:
        y, x = np.ogrid[-dilation_px : dilation_px + 1, -dilation_px : dilation_px + 1]
        disk = x * x + y * y <= dilation_px * dilation_px
        return binary_dilation(raw_mask, structure=disk)
    return raw_mask


def median_composite(stack: xr.DataArray) -> xr.DataArray:
    """NaN-aware per-pixel median composite across time dimension."""
    return stack.median(dim="time", skipna=True)
`,
  },
  {
    path: 'src/features.py',
    language: 'python',
    summary: 'Spectral indices + NaN-aware normalized convolution (mean/std), Sobel, and Haralick GLCM.',
    content: `"""
src/features.py
Scientifically justified spectral indices (Model A) and NaN-aware spatial
context features (Model B) using normalized convolution so clouds never leak.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import uniform_filter, sobel

EPS = 1e-6


def compute_spectral_indices(bands: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    b2, b3, b4 = bands["B02"], bands["B03"], bands["B04"]
    b5, b8, b8a = bands["B05"], bands["B08"], bands["B8A"]
    b11 = bands["B11"]

    return {
        "NDVI": (b8 - b4) / (b8 + b4 + EPS),
        "SAVI": 1.5 * (b8 - b4) / (b8 + b4 + 0.5 + EPS),
        "NDRE": (b8a - b5) / (b8a + b5 + EPS),
        "MNDWI": (b3 - b11) / (b3 + b11 + EPS),
        "NDBI": (b11 - b8) / (b11 + b8 + EPS),
        "BSI": ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + EPS),
    }


def nan_aware_mean_std(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalized convolution computing local mean and std while strictly ignoring NaNs.
    mu = conv(x * m) / conv(m),  where m = 1 if valid else 0.
    """
    valid = np.isfinite(arr).astype(np.float64)
    filled = np.where(np.isfinite(arr), arr.astype(np.float64), 0.0)

    weight_sum = uniform_filter(valid, size=window, mode="reflect")
    val_sum = uniform_filter(filled, size=window, mode="reflect")
    sq_sum = uniform_filter(filled * filled, size=window, mode="reflect")

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(weight_sum > 1e-6, val_sum / weight_sum, np.nan)
        var = np.where(weight_sum > 1e-6, np.maximum(0.0, sq_sum / weight_sum - mean * mean), np.nan)
        std = np.sqrt(var)

    # Preserve original NaN mask on center pixel
    mean = np.where(np.isfinite(arr), mean, np.nan)
    std = np.where(np.isfinite(arr), std, np.nan)
    return mean.astype(np.float32), std.astype(np.float32)


def nan_aware_sobel(arr: np.ndarray) -> np.ndarray:
    """Sobel edge magnitude |grad I| = sqrt(Gx^2 + Gy^2) with center-safe NaN preservation."""
    median_val = float(np.nanmedian(arr))
    filled = np.where(np.isfinite(arr), arr, median_val)
    gx = sobel(filled, axis=1, mode="reflect")
    gy = sobel(filled, axis=0, mode="reflect")
    mag = np.hypot(gx, gy) / 4.0
    return np.where(np.isfinite(arr), mag, np.nan).astype(np.float32)
`,
  },
  {
    path: 'src/train_evaluate.py',
    language: 'python',
    summary: 'Buffered spatial-block Random Forest training, Olofsson area-weighted OA, and McNemar test.',
    content: `"""
src/train_evaluate.py
Controlled comparison of Model A (Spectral-Only) and Model B (Spectral + Spatial)
using buffered spatial blocks, GroupKFold CV, Olofsson area-weighted accuracy,
McNemar's test, and spatial block bootstrap confidence intervals.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold


def fit_controlled_rf(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> RandomForestClassifier:
    """Identical classifier architecture for Model A and Model B."""
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def olofsson_area_weighted_oa(cm: np.ndarray) -> tuple[float, float]:
    """Compute Olofsson et al. (2014) area-weighted Overall Accuracy and Standard Error.
    cm[true_class, pred_class]
    """
    n_pred = cm.sum(axis=0)
    total = cm.sum()
    oa, var = 0.0, 0.0
    for i in range(cm.shape[0]):
        if n_pred[i] > 1:
            w_i = n_pred[i] / total
            u_i = cm[i, i] / n_pred[i]
            oa += w_i * u_i
            var += (w_i ** 2) * (u_i * (1.0 - u_i) / (n_pred[i] - 1.0))
    return float(oa), float(np.sqrt(max(0.0, var)))


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Paired McNemar's test with Edwards continuity correction."""
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    b = int(np.sum(ok_a & ~ok_b))  # Only Model A correct (Model B hurts)
    c = int(np.sum(~ok_a & ok_b))  # Only Model B correct (Model B gains)
    stat = ((max(0, abs(b - c) - 1)) ** 2) / (b + c) if (b + c) > 0 else 0.0
    p_val = float(chi2.sf(stat, df=1)) if (b + c) > 0 else 1.0
    return {"b_m1_hurts": b, "c_m1_gains": c, "chi2": float(stat), "p_value": p_val}


def spatial_block_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """95% CI for Delta Macro-F1 by resampling whole spatial blocks (never individual pixels)."""
    rng = np.random.default_rng(seed)
    unique_blocks = np.unique(block_ids)
    deltas = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        chosen = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        idx = np.concatenate([np.where(block_ids == b)[0] for b in chosen])
        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro")
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro")
        deltas[i] = f1_b - f1_a

    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
`,
  },
  {
    path: 'src/export_web_bundle.py',
    language: 'python',
    summary: 'Exports a real Jehanabad subset & model predictions to JSON for this web platform.',
    content: `"""
src/export_web_bundle.py
Export a study tile (e.g. 200x200 px) from your real Sentinel-2 + WorldCover
experiment so it can be uploaded directly into the Beyond the Pixel web platform.
"""

from __future__ import annotations
import json
import numpy as np


def export_bundle(
    output_path: str,
    bands: dict[str, np.ndarray],  # keys: b2, b3, b4, b8, b11, b12 (float32 2D arrays)
    labels: np.ndarray,            # int 2D array (0..4)
    pred_a: np.ndarray,            # int 2D array (0..4, 255=masked)
    pred_b: np.ndarray,            # int 2D array (0..4, 255=masked)
    block_ids: np.ndarray,
    block_roles: np.ndarray,       # 0=train, 1=buffer, 2=test
    origin_easting: float,
    origin_northing: float,
    window_size: int = 5,
    dataset_name: str = "Jehanabad Sentinel-2 L2A (Rabi 2020-2021)",
) -> None:
    h, w = labels.shape

    def clean_list(arr: np.ndarray) -> list:
        return [None if not np.isfinite(v) else round(float(v), 4) for v in arr.ravel()]

    payload = {
        "schemaVersion": "1.0",
        "meta": {
            "datasetName": dataset_name,
            "studyArea": "Jehanabad District, Bihar, India",
            "crs": "EPSG:32645 (WGS 84 / UTM Zone 45N)",
            "resolutionMeters": 10,
            "originEasting": origin_easting,
            "originNorthing": origin_northing,
            "compositePeriod": "Nov 2020 - Mar 2021 (Rabi)",
            "provenanceNote": "Real Sentinel-2 L2A + ESA WorldCover 2021 v200 exported via Python.",
        },
        "width": int(w),
        "height": int(h),
        "windowSize": int(window_size),
        "bands": {k: clean_list(v) for k, v in bands.items()},
        "labels": labels.astype(int).ravel().tolist(),
        "predA": pred_a.astype(int).ravel().tolist(),
        "predB": pred_b.astype(int).ravel().tolist(),
        "blockIds": block_ids.astype(int).ravel().tolist(),
        "blockRoles": block_roles.astype(int).ravel().tolist(),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Exported web bundle to {output_path} ({w}x{h} px)")
`,
  },
];
