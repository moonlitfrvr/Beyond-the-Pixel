import { useMemo, useState } from 'react';
import { CompareView } from './components/CompareView';
import { ErrorAnalysisView } from './components/ErrorAnalysisView';
import { ExplorerView } from './components/ExplorerView';
import { Header } from './components/Header';
import { ImportModal } from './components/ImportModal';
import { MethodologyView } from './components/MethodologyView';
import { MetricsView } from './components/MetricsView';
import { evaluateImportedBundle, runLiveExperiment } from './engine/randomForest';
import {
  ExperimentConfig,
  ExperimentResult,
  ImportedBundlePayload,
  NavTab,
} from './engine/types';

const DEFAULT_CONFIG: ExperimentConfig = {
  windowSize: 5,
  sensorNoise: 0.03,
  includeCloudMask: true,
  seed: 42,
  nTrees: 24,
};

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('explorer');
  const [pendingConfig, setPendingConfig] = useState<ExperimentConfig>(DEFAULT_CONFIG);
  const [isRunning, setIsRunning] = useState(false);
  const [importOpen, setImportOpen] = useState(false);

  // Initial deterministic live experiment computed synchronously on first render for zero-latency access
  const initialResult = useMemo(() => runLiveExperiment(DEFAULT_CONFIG), []);
  const [result, setResult] = useState<ExperimentResult>(initialResult);

  const isImportedMode = result.scene.meta.sourceType === 'imported-study';

  const handleRunExperiment = () => {
    setIsRunning(true);
    // Defer execution by one frame so React paints the button's active state cleanly
    window.setTimeout(() => {
      try {
        const next = runLiveExperiment(pendingConfig);
        setResult(next);
      } finally {
        setIsRunning(false);
      }
    }, 20);
  };

  const handleImportPayload = (payload: ImportedBundlePayload) => {
    const importedResult = evaluateImportedBundle(payload);
    setResult(importedResult);
    setActiveTab('compare');
  };

  const handleResetToBenchmark = () => {
    const next = runLiveExperiment(pendingConfig);
    setResult(next);
  };

  const deltaMacroF1 = (result.evalB.macroF1 - result.evalA.macroF1) * 100;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onOpenImport={() => setImportOpen(true)}
      />

      {/* Quiet Unboxed Study Provenance & Active Experiment Summary Line */}
      <div className="bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 py-2.5 flex flex-wrap items-center justify-between gap-x-6 gap-y-1 text-xs text-slate-600">
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <span className="font-medium text-slate-900">{result.scene.meta.datasetName}</span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>{result.scene.meta.studyArea}</span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span className="font-mono">{result.scene.meta.crs.split(' ')[0]}</span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span className="font-mono tabular-nums">{result.scene.meta.resolutionMeters} m GSD</span>
          </div>

          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 font-mono tabular-nums text-[11px] text-slate-600">
            <span>
              Window {result.config.windowSize}×{result.config.windowSize}
            </span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>M0 F1 {(result.evalA.macroF1 * 100).toFixed(1)}%</span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span className="text-slate-900 font-medium">
              M1 F1 {(result.evalB.macroF1 * 100).toFixed(1)}% ({deltaMacroF1 >= 0 ? '+' : ''}
              {deltaMacroF1.toFixed(1)} pp)
            </span>
            <span aria-hidden="true" className="text-slate-300">
              ·
            </span>
            <span>Computed in {result.computeTimeMs} ms</span>
          </div>
        </div>
      </div>

      {/* Active Workspace View */}
      <main className="flex-1">
        {activeTab === 'explorer' && <ExplorerView result={result} />}
        {activeTab === 'compare' && (
          <CompareView
            result={result}
            pendingConfig={pendingConfig}
            isRunning={isRunning}
            isImportedMode={isImportedMode}
            onChangeConfig={setPendingConfig}
            onRunExperiment={handleRunExperiment}
            onResetToBenchmark={handleResetToBenchmark}
          />
        )}
        {activeTab === 'metrics' && <MetricsView result={result} />}
        {activeTab === 'errors' && <ErrorAnalysisView result={result} />}
        {activeTab === 'methodology' && <MethodologyView result={result} />}
      </main>

      {/* Quiet Scientific Footer */}
      <footer className="bg-white border-t border-slate-200 mt-auto">
        <div className="max-w-[1440px] mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>
            Beyond the Pixel · Reproducible Land-Cover Classification Study (Jehanabad, Bihar)
          </span>
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={() => setActiveTab('methodology')}
              className="hover:text-slate-900 transition-colors cursor-pointer"
            >
              Python Pipeline &amp; Equations
            </button>
            <button
              type="button"
              onClick={() => setImportOpen(true)}
              className="hover:text-slate-900 transition-colors cursor-pointer"
            >
              Import Real Study Bundle
            </button>
          </div>
        </div>
      </footer>

      <ImportModal
        isOpen={importOpen}
        isImportedMode={isImportedMode}
        onClose={() => setImportOpen(false)}
        onImportPayload={handleImportPayload}
        onResetToBenchmark={handleResetToBenchmark}
      />
    </div>
  );
}
