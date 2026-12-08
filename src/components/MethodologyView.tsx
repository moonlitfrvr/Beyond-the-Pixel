import { useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { PYTHON_PIPELINE_FILES } from '../data/pythonPipeline';
import { ExperimentResult } from '../engine/types';

interface MethodologyViewProps {
  result: ExperimentResult;
}

export function MethodologyView({ result }: MethodologyViewProps) {
  const [activeFileIdx, setActiveFileIdx] = useState(0);
  const [copied, setCopied] = useState(false);

  const activeFile = PYTHON_PIPELINE_FILES[activeFileIdx];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownload = () => {
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.path.split('/').pop() ?? 'script.py';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="max-w-[1160px] mx-auto px-6 py-8 space-y-10">
      {/* Research Question & Pre-Registered Hypothesis */}
      <section className="space-y-4">
        <div className="space-y-1.5">
          <div className="text-xs font-mono text-slate-500">
            Independent Computational Research · Jehanabad District, Bihar, India · EPSG:32645
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Beyond the Pixel: Research Methodology &amp; Reproducible Pipeline
          </h1>
        </div>

        <p className="text-[15px] leading-relaxed text-slate-700 max-w-3xl">
          This study investigates whether incorporating spatial context from neighbouring pixels improves
          land-cover classification accuracy compared with spectral-only per-pixel classification in
          fragmented Gangetic agricultural landscapes. Smallholder plots in Bihar frequently fall below
          1 hectare (often 15–80 pixels at Sentinel-2&apos;s 10 m resolution), yielding high densities of
          mixed boundary pixels alongside narrow 10–20 m roads and irrigation canals.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-2">
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
            <h2 className="text-sm font-semibold text-slate-900">
              Null Hypothesis (H0)
            </h2>
            <p className="text-xs leading-relaxed text-slate-600">
              Under spatially independent buffered block evaluation, there is no statistically significant
              difference in Macro-F1 between Model A (spectral-only Random Forest) and Model B (spectral +
              spatial-context Random Forest), assessed via paired McNemar&apos;s test and spatial block
              bootstrap 95% confidence intervals.
            </p>
          </div>
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
            <h2 className="text-sm font-semibold text-slate-900">
              Alternative Hypothesis (H1)
            </h2>
            <p className="text-xs leading-relaxed text-slate-600">
              Incorporating NaN-aware neighbourhood features alters Macro-F1, with expected gains in noisy
              or heterogeneous smallholder and tree/hamlet patches, and potential accuracy losses on thin
              linear features (canals, roads, small ponds) due to spatial window smoothing. Negative or
              inconclusive outcomes are treated as scientifically valid.
            </p>
          </div>
        </div>
      </section>

      {/* Scientific Integrity & Current Data Mode Disclosure */}
      <section className="bg-white border border-slate-200 rounded-md p-6 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">
          1. Scientific Transparency &amp; Data Provenance
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 text-xs leading-relaxed text-slate-700">
          <div className="space-y-2">
            <h3 className="font-semibold text-slate-900">Current Active Dataset</h3>
            <p>
              <strong>Mode:</strong>{' '}
              {result.scene.meta.sourceType === 'imported-study'
                ? 'Imported External Python Study Bundle'
                : 'Live Synthetic Smallholder Benchmark (In-Browser Computation)'}
            </p>
            <p>{result.scene.meta.provenanceNote}</p>
            <p className="text-slate-500">
              All confusion matrices, Olofsson standard errors, McNemar statistics, and error maps shown
              across this platform are computed dynamically from real Random Forest predictions—never
              hardcoded.
            </p>
          </div>
          <div className="space-y-2">
            <h3 className="font-semibold text-slate-900">Critical Real-World Caveats (Jehanabad Study)</h3>
            <ul className="list-disc pl-4 space-y-1.5 text-slate-600">
              <li>
                <strong>Weak-label circularity:</strong> ESA WorldCover 2021 v200 and Dynamic World are
                themselves Sentinel-derived models. Always pair weak-label evaluation with an independent
                stratified test sample (300–600 points) visually interpreted on very-high-resolution imagery.
              </li>
              <li>
                <strong>Processing Baseline 04.00 offset:</strong> Sentinel-2 L2A scenes processed after
                January 2022 carry a <code className="font-mono">+1000</code> DN radiometric offset that
                must be subtracted before dividing by <code className="font-mono">10000</code>.
              </li>
              <li>
                <strong>NaN-aware filtering:</strong> Masked cloud/shadow pixels must remain{' '}
                <code className="font-mono">NaN</code> (never <code className="font-mono">0</code>) so
                clouds do not contaminate spatial context windows.
              </li>
            </ul>
          </div>
        </div>
      </section>

      {/* Mathematical Formulation */}
      <section className="space-y-4">
        <h2 className="text-base font-semibold text-slate-900">
          2. Feature Engineering &amp; Statistical Formulations
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">Model A: Spectral Indices</h3>
            <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-sm p-3.5 overflow-x-auto leading-relaxed">
{`NDVI  = (B8 - B4) / (B8 + B4)
SAVI  = 1.5 * (B8 - B4) / (B8 + B4 + 0.5)
MNDWI = (B3 - B11) / (B3 + B11)
NDBI  = (B11 - B8) / (B11 + B8)
BSI   = ((B11 + B4) - (B8 + B2)) /
        ((B11 + B4) + (B8 + B2))`}
            </pre>
            <p className="text-xs text-slate-600 leading-relaxed">
              Combines surface reflectance bands with physically motivated vegetation (NDVI, SAVI), open
              water (MNDWI; Xu 2006), impervious/built-up (NDBI), and bare soil (BSI) indices.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">Model B: NaN-Aware Spatial Context</h3>
            <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-sm p-3.5 overflow-x-auto leading-relaxed">
{`Normalized Convolution (window W = k×k):
  μ(x,y) = conv(I · m) / conv(m)
  σ(x,y) = sqrt(conv(I² · m)/conv(m) - μ²)
  where m = 1 if valid else 0

Sobel Edge Magnitude:
  |∇I| = sqrt(Gx² + Gy²) / 4

Haralick GLCM (16 levels, d = 1):
  Contrast    = Σ P(i,j)(i - j)²
  Homogeneity = Σ P(i,j) / (1 + (i - j)²)`}
            </pre>
            <p className="text-xs text-slate-600 leading-relaxed">
              Both models use the exact same Random Forest architecture (<code className="font-mono">class_weight=&quot;balanced&quot;</code>,
              fixed seeds, no spatial SMOTE) so spatial features are the sole experimental variable.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-3 md:col-span-2">
            <h3 className="text-sm font-semibold text-slate-900">
              3. Spatially Independent Evaluation &amp; Hypothesis Testing
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-sm p-3.5 overflow-x-auto leading-relaxed">
{`Olofsson et al. (2014) Area-Weighted OA:
  W_i    = A_i / A_total
  OA     = Σ W_i · U_i
  SE(OA) = sqrt( Σ W_i² · U_i(1 - U_i) / (n_i - 1) )`}
              </pre>
              <pre className="text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-sm p-3.5 overflow-x-auto leading-relaxed">
{`Paired McNemar's Test (continuity-corrected):
  χ² = (|b - c| - 1)² / (b + c)
  b  = count(Model A right, Model B wrong)
  c  = count(Model A wrong, Model B right)`}
              </pre>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Test blocks are separated from training blocks by an excluded spatial buffer exceeding the
              maximum spatial window radius (and in the full Jehanabad study, exceeding the empirical
              NDVI semivariogram autocorrelation range). Uncertainty in ΔMacro-F1 is quantified via a
              spatial block bootstrap resampling whole blocks rather than autocorrelated pixels.
            </p>
          </div>
        </div>
      </section>

      {/* Interactive Reproducible Python Pipeline Viewer */}
      <section className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              4. Reproducible Python Research Pipeline
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Run these scripts on real Sentinel-2 L2A &amp; ESA WorldCover 2021 imagery for Jehanabad, then upload the exported JSON via &ldquo;Import Data&rdquo;.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors cursor-pointer"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy File'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download
            </button>
          </div>
        </div>

        {/* File Tabs */}
        <div className="flex items-center gap-1 px-4 pt-2 bg-slate-50 border-b border-slate-200 overflow-x-auto">
          {PYTHON_PIPELINE_FILES.map((file, i) => {
            const active = i === activeFileIdx;
            return (
              <button
                key={file.path}
                type="button"
                onClick={() => setActiveFileIdx(i)}
                className={`px-3 py-2 text-xs font-mono border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'border-blue-700 text-slate-900 font-semibold bg-white'
                    : 'border-transparent text-slate-600 hover:text-slate-900'
                }`}
              >
                {file.path}
              </button>
            );
          })}
        </div>

        <div className="px-5 py-2.5 bg-slate-50 border-b border-slate-200 text-xs text-slate-600">
          {activeFile.summary}
        </div>

        <pre className="p-5 text-xs font-mono text-slate-800 bg-white overflow-x-auto leading-relaxed max-h-[460px]">
          <code>{activeFile.content}</code>
        </pre>
      </section>

      {/* Scientific References */}
      <section className="space-y-3 pb-6">
        <h2 className="text-base font-semibold text-slate-900">5. Methodological References</h2>
        <ol className="list-decimal pl-5 space-y-2 text-xs text-slate-600 leading-relaxed max-w-4xl">
          <li>
            Haralick, R. M., Shanmugam, K., &amp; Dinstein, I. (1973). Textural features for image
            classification. <em>IEEE Transactions on Systems, Man, and Cybernetics</em>, SMC-3(6), 610–621.
          </li>
          <li>
            Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., &amp; Wulder, M. A.
            (2014). Good practices for estimating area and assessing accuracy of land change.{' '}
            <em>Remote Sensing of Environment</em>, 148, 42–57.
          </li>
          <li>
            Pontius, R. G., &amp; Millones, M. (2011). Death to Kappa: birth of quantity disagreement and
            allocation disagreement for accuracy assessment. <em>International Journal of Remote Sensing</em>,
            32(15), 4407–4429.
          </li>
          <li>
            Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., et al.
            (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or
            phylogenetic structure. <em>Ecography</em>, 40(8), 913–929.
          </li>
          <li>
            Ploton, P., Mortier, F., Réjou-Méchain, M., Barbier, N., Picard, N., Rossi, V., et al. (2020).
            Spatial validation reveals poor predictive performance of large-scale ecological mapping
            models. <em>Nature Communications</em>, 11, 4540.
          </li>
          <li>
            Meyer, H., &amp; Pebesma, E. (2021). Predicting into unknown space? Estimating the area of
            applicability of spatial prediction models. <em>Methods in Ecology and Evolution</em>, 12(9),
            1620–1633.
          </li>
          <li>
            Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water
            features in remotely sensed imagery. <em>International Journal of Remote Sensing</em>, 27(14),
            3025–3033.
          </li>
        </ol>
      </section>
    </div>
  );
}
