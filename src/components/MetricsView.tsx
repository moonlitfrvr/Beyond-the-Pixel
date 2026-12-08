import { useState } from 'react';
import { ExperimentResult, LAND_COVER_CLASSES, ModelEvaluation } from '../engine/types';

interface MetricsViewProps {
  result: ExperimentResult;
}

function formatPct(v: number, digits = 2): string {
  return `${(v * 100).toFixed(digits)}%`;
}

function formatDeltaPP(a: number, b: number): { text: string; tone: string } {
  const diff = (b - a) * 100;
  const sign = diff > 0 ? '+' : '';
  const tone = diff > 0.15 ? 'text-teal-700' : diff < -0.15 ? 'text-rose-700' : 'text-slate-600';
  return { text: `${sign}${diff.toFixed(2)} pp`, tone };
}

function ConfusionMatrixTable({
  title,
  subtitle,
  evaluation,
  normalized,
}: {
  title: string;
  subtitle: string;
  evaluation: ModelEvaluation;
  normalized: boolean;
}) {
  const { confusionMatrix } = evaluation;

  return (
    <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
      <div>
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs font-mono tabular-nums">
          <thead>
            <tr>
              <th className="p-2 text-left text-[11px] font-sans font-medium text-slate-500 border-b border-slate-200">
                True \ Pred
              </th>
              {LAND_COVER_CLASSES.map((c) => (
                <th
                  key={c.id}
                  className="p-2 text-right text-[11px] font-sans font-medium text-slate-600 border-b border-slate-200 whitespace-nowrap"
                >
                  {c.shortName}
                </th>
              ))}
              <th className="p-2 text-right text-[11px] font-sans font-medium text-slate-500 border-b border-slate-200">
                Support
              </th>
            </tr>
          </thead>
          <tbody>
            {LAND_COVER_CLASSES.map((rowCls, rIdx) => {
              const row = confusionMatrix[rIdx];
              const rowSum = row.reduce((acc, v) => acc + v, 0);
              return (
                <tr key={rowCls.id} className="border-b border-slate-100 last:border-b-0">
                  <td className="p-2 font-sans font-medium text-slate-800 whitespace-nowrap">
                    {rowCls.shortName}
                  </td>
                  {row.map((val, cIdx) => {
                    const frac = rowSum > 0 ? val / rowSum : 0;
                    const isDiag = rIdx === cIdx;
                    const bgStyle = isDiag
                      ? `rgba(29, 78, 216, ${0.08 + frac * 0.42})`
                      : frac > 0.01
                      ? `rgba(180, 83, 9, ${Math.min(0.32, frac * 0.85)})`
                      : 'transparent';
                    const textClass =
                      isDiag && frac > 0.65
                        ? 'text-slate-950 font-semibold'
                        : isDiag
                        ? 'text-slate-900 font-medium'
                        : val > 0
                        ? 'text-slate-700'
                        : 'text-slate-300';
                    return (
                      <td
                        key={cIdx}
                        className={`p-2 text-right border border-white ${textClass}`}
                        style={{ backgroundColor: bgStyle }}
                        title={`True ${rowCls.name} → Pred ${LAND_COVER_CLASSES[cIdx].name}: ${val} px (${(
                          frac * 100
                        ).toFixed(1)}%)`}
                      >
                        {normalized ? `${(frac * 100).toFixed(1)}%` : val.toLocaleString()}
                      </td>
                    );
                  })}
                  <td className="p-2 text-right text-slate-500">{rowSum.toLocaleString()}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function MetricsView({ result }: MetricsViewProps) {
  const {
    evalA,
    evalB,
    randomSplitEvalA,
    randomSplitEvalB,
    mcnemar,
    bootstrapCI,
    ablation,
    permutationImportance,
    scene,
    config,
  } = result;

  const [normalizeCM, setNormalizeCM] = useState(true);

  const macroDelta = formatDeltaPP(evalA.macroF1, evalB.macroF1);
  const balDelta = formatDeltaPP(evalA.balancedAccuracy, evalB.balancedAccuracy);
  const oaDelta = formatDeltaPP(evalA.areaWeightedOA, evalB.areaWeightedOA);

  const pText = mcnemar.pValue < 0.0001 ? '< 0.0001' : mcnemar.pValue.toFixed(4);
  const ciCrossesZero = bootstrapCI.lower95 <= 0 && bootstrapCI.upper95 >= 0;
  const maxImportance = Math.max(0.001, ...permutationImportance.map((d) => d.deltaMacroF1));

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      {/* Top Quantitative Summary Strip */}
      <section className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
          <div className="text-xs font-medium text-slate-500">Macro-F1 (Primary Metric)</div>
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
                {formatPct(evalB.macroF1)}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">Model B</span>
            </div>
            <span className={`text-xs font-mono font-medium tabular-nums ${macroDelta.tone}`}>
              {macroDelta.text}
            </span>
          </div>
          <div className="text-xs font-mono text-slate-500 tabular-nums pt-1 border-t border-slate-100">
            Model A baseline: {formatPct(evalA.macroF1)} · n = {evalA.totalEvaluated.toLocaleString()} test px
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
          <div className="text-xs font-medium text-slate-500">Balanced Accuracy (Macro Recall)</div>
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
                {formatPct(evalB.balancedAccuracy)}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">Model B</span>
            </div>
            <span className={`text-xs font-mono font-medium tabular-nums ${balDelta.tone}`}>
              {balDelta.text}
            </span>
          </div>
          <div className="text-xs font-mono text-slate-500 tabular-nums pt-1 border-t border-slate-100">
            Model A baseline: {formatPct(evalA.balancedAccuracy)} · class_weight=balanced
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
          <div className="text-xs font-medium text-slate-500">Olofsson Area-Weighted OA (± SE)</div>
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
                {formatPct(evalB.areaWeightedOA)}
              </span>
              <span className="text-xs font-mono text-slate-500 ml-1.5">
                ± {(evalB.areaWeightedOASE * 100).toFixed(2)}%
              </span>
            </div>
            <span className={`text-xs font-mono font-medium tabular-nums ${oaDelta.tone}`}>
              {oaDelta.text}
            </span>
          </div>
          <div className="text-xs font-mono text-slate-500 tabular-nums pt-1 border-t border-slate-100">
            Model A: {formatPct(evalA.areaWeightedOA)} ± {(evalA.areaWeightedOASE * 100).toFixed(2)}%
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-2">
          <div className="text-xs font-medium text-slate-500">Paired Inference (McNemar & Block CI)</div>
          <div className="flex items-baseline justify-between gap-2">
            <div>
              <span className="text-2xl font-mono font-semibold text-slate-900 tabular-nums">
                χ² = {mcnemar.chi2.toFixed(1)}
              </span>
            </div>
            <span className="text-xs font-mono text-slate-700 tabular-nums">p {pText}</span>
          </div>
          <div className="text-xs font-mono text-slate-600 tabular-nums pt-1 border-t border-slate-100">
            Block 95% CI ΔF1: [{(bootstrapCI.lower95 * 100).toFixed(2)}, {(bootstrapCI.upper95 * 100).toFixed(2)}] pp{' '}
            {ciCrossesZero ? '(includes 0)' : '(excludes 0)'}
          </div>
        </div>
      </section>

      {/* Confusion Matrices Section */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Held-Out Test Block Confusion Matrices
            </h2>
            <p className="text-xs text-slate-500">
              Evaluated strictly on geographically separated test blocks ({evalA.totalEvaluated.toLocaleString()} valid pixels, 50 m spatial buffer excluded).
            </p>
          </div>

          <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
            <button
              type="button"
              onClick={() => setNormalizeCM(true)}
              className={`px-3 py-1 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                normalizeCM ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Row-Normalized (%)
            </button>
            <button
              type="button"
              onClick={() => setNormalizeCM(false)}
              className={`px-3 py-1 text-xs font-medium rounded-sm cursor-pointer whitespace-nowrap ${
                !normalizeCM ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Raw Pixel Counts
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <ConfusionMatrixTable
            title="Model A — Spectral-Only Baseline"
            subtitle={`OA: ${formatPct(evalA.overallAccuracy)} · Macro-F1: ${formatPct(evalA.macroF1)}`}
            evaluation={evalA}
            normalized={normalizeCM}
          />
          <ConfusionMatrixTable
            title={`Model B — Spectral + Spatial Context (${config.windowSize}×${config.windowSize})`}
            subtitle={`OA: ${formatPct(evalB.overallAccuracy)} · Macro-F1: ${formatPct(evalB.macroF1)}`}
            evaluation={evalB}
            normalized={normalizeCM}
          />
        </div>
      </section>

      {/* Per-Class Performance Comparison Table */}
      <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Per-Class Precision (User&apos;s), Recall (Producer&apos;s), and F1-Score
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Compare class-specific responses to spatial context—note how large/heterogeneous classes vs. narrow linear features (roads, canals) respond differently.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2.5 pr-4 text-left font-medium">Land-Cover Class</th>
                <th className="py-2.5 px-3 text-right font-medium">Test Support</th>
                <th className="py-2.5 px-3 text-right font-medium">M0 Prec</th>
                <th className="py-2.5 px-3 text-right font-medium">M0 Rec</th>
                <th className="py-2.5 px-3 text-right font-medium">M0 F1</th>
                <th className="py-2.5 px-3 text-right font-medium">M1 Prec</th>
                <th className="py-2.5 px-3 text-right font-medium">M1 Rec</th>
                <th className="py-2.5 px-3 text-right font-medium">M1 F1</th>
                <th className="py-2.5 pl-3 text-right font-medium">Δ F1 (M1 − M0)</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums divide-y divide-slate-100">
              {LAND_COVER_CLASSES.map((cls) => {
                const mA = evalA.perClass[cls.id];
                const mB = evalB.perClass[cls.id];
                const diff = formatDeltaPP(mA.f1, mB.f1);
                return (
                  <tr key={cls.id} className="hover:bg-slate-50">
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-900 whitespace-nowrap">
                      <span className="inline-flex items-center gap-2">
                        <span className="w-2.5 h-2.5 rounded-[2px]" style={{ backgroundColor: cls.color }} />
                        <span>{cls.name}</span>
                        <span className="text-[11px] font-mono text-slate-400">WC {cls.worldCoverCode}</span>
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-600">{mA.support.toLocaleString()}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">{formatPct(mA.precision, 1)}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">{formatPct(mA.recall, 1)}</td>
                    <td className="py-2.5 px-3 text-right text-slate-900 font-medium">{formatPct(mA.f1, 1)}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">{formatPct(mB.precision, 1)}</td>
                    <td className="py-2.5 px-3 text-right text-slate-700">{formatPct(mB.recall, 1)}</td>
                    <td className="py-2.5 px-3 text-right text-slate-900 font-medium">{formatPct(mB.f1, 1)}</td>
                    <td className={`py-2.5 pl-3 text-right font-semibold ${diff.tone}`}>{diff.text}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Bottom Row: Spatial Leakage Audit + Ablation + Permutation Importance */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Stepwise Feature-Group Ablation */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Stepwise Feature-Group Ablation</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Incremental held-out Macro-F1 as spectral indices and neighbourhood context groups are added under fixed Random Forest settings.
            </p>
          </div>

          <div className="space-y-3">
            {ablation.map((row) => (
              <div key={row.stage} className="space-y-1">
                <div className="flex items-baseline justify-between gap-2 text-xs">
                  <span className="text-slate-800 font-medium">{row.stage}</span>
                  <span className="font-mono tabular-nums text-slate-900 whitespace-nowrap">
                    {formatPct(row.macroF1)} F1 · {row.featureCount} feat
                  </span>
                </div>
                <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                  <div
                    className={`h-full ${
                      row.stage.includes('Model B')
                        ? 'bg-blue-700'
                        : row.stage.includes('Model A')
                        ? 'bg-slate-600'
                        : 'bg-slate-400'
                    }`}
                    style={{ width: `${Math.max(4, row.macroF1 * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          {/* Spatial Leakage Diagnostic (Random Split vs Buffered Spatial Split) */}
          {scene.meta.sourceType === 'synthetic-benchmark' && (
            <div className="pt-4 border-t border-slate-200 space-y-2.5">
              <div>
                <h3 className="text-xs font-semibold text-slate-900">
                  Spatial Autocorrelation Leakage Audit (Random vs. Spatial Split)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Random pixel splitting leaks overlapping spatial windows into the test set, inflating apparent accuracy (Roberts et al., 2017; Ploton et al., 2020).
                </p>
              </div>
              <table className="w-full text-xs font-mono tabular-nums border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 font-sans">
                    <th className="py-1.5 text-left font-medium">Model</th>
                    <th className="py-1.5 text-right font-medium">Random Split F1</th>
                    <th className="py-1.5 text-right font-medium">Spatial Block F1</th>
                    <th className="py-1.5 text-right font-medium">Leakage Inflation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  <tr>
                    <td className="py-2 font-sans text-slate-800">Model A (Spectral)</td>
                    <td className="py-2 text-right text-slate-700">{formatPct(randomSplitEvalA.macroF1)}</td>
                    <td className="py-2 text-right text-slate-900 font-medium">{formatPct(evalA.macroF1)}</td>
                    <td className="py-2 text-right text-amber-700">
                      +{((randomSplitEvalA.macroF1 - evalA.macroF1) * 100).toFixed(2)} pp
                    </td>
                  </tr>
                  <tr>
                    <td className="py-2 font-sans text-slate-800">Model B (Spatial)</td>
                    <td className="py-2 text-right text-slate-700">{formatPct(randomSplitEvalB.macroF1)}</td>
                    <td className="py-2 text-right text-slate-900 font-medium">{formatPct(evalB.macroF1)}</td>
                    <td className="py-2 text-right text-amber-700">
                      +{((randomSplitEvalB.macroF1 - evalB.macroF1) * 100).toFixed(2)} pp
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Grouped Permutation Importance */}
        <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Grouped Permutation Importance (Model B, Held-Out Test)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Mean decrease in held-out Macro-F1 when each correlated feature group is permuted jointly—avoids Gini MDI bias toward correlated or continuous predictors.
            </p>
          </div>

          {permutationImportance.length > 0 ? (
            <div className="space-y-3.5 pt-1">
              {permutationImportance.map((item) => {
                const pctWidth = (item.deltaMacroF1 / maxImportance) * 100;
                const isSpatial = !item.group.startsWith('Spectral');
                return (
                  <div key={item.group} className="space-y-1">
                    <div className="flex items-baseline justify-between gap-2 text-xs">
                      <span className="text-slate-800 font-medium">{item.group}</span>
                      <span className="font-mono tabular-nums text-slate-700">
                        −{(item.deltaMacroF1 * 100).toFixed(2)} pp F1
                      </span>
                    </div>
                    <div className="h-2.5 bg-slate-100 rounded-xs overflow-hidden">
                      <div
                        className={`h-full ${isSpatial ? 'bg-blue-700' : 'bg-slate-500'}`}
                        style={{ width: `${Math.max(2, pctWidth)}%` }}
                      />
                    </div>
                  </div>
                );
              })}

              <div className="flex items-center gap-5 pt-3 border-t border-slate-100 text-xs text-slate-500">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 bg-slate-500 inline-block" />
                  Spectral feature group
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 bg-blue-700 inline-block" />
                  Spatial context group ({config.windowSize}×{config.windowSize})
                </span>
              </div>
            </div>
          ) : (
            <div className="py-12 text-center text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-sm">
              Grouped permutation importance requires trained model weights; run in Python via{' '}
              <code className="font-mono">sklearn.inspection.permutation_importance</code> on your imported bundle.
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
