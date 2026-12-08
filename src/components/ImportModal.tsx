import React, { useRef, useState } from 'react';
import { Download, FileUp, RotateCcw, X } from 'lucide-react';
import { ImportedBundlePayload } from '../engine/types';

interface ImportModalProps {
  isOpen: boolean;
  isImportedMode: boolean;
  onClose: () => void;
  onImportPayload: (payload: ImportedBundlePayload) => void;
  onResetToBenchmark: () => void;
}

export function ImportModal({
  isOpen,
  isImportedMode,
  onClose,
  onImportPayload,
  onResetToBenchmark,
}: ImportModalProps) {
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (!isOpen) return null;

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setErrorMsg(null);
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ImportedBundlePayload;
      if (!parsed.bands || !parsed.labels || !parsed.predA || !parsed.predB) {
        throw new Error('JSON must include bands (b2,b3,b4,b8,b11,b12), labels, predA, and predB arrays.');
      }
      onImportPayload(parsed);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to parse study bundle JSON.');
    }
  };

  const handleDownloadSchemaTemplate = () => {
    const template = {
      schemaVersion: '1.0',
      meta: {
        datasetName: 'Jehanabad Sentinel-2 L2A (Rabi 2020-2021)',
        studyArea: 'Jehanabad District, Bihar, India',
        crs: 'EPSG:32645 (WGS 84 / UTM Zone 45N)',
        resolutionMeters: 10,
        originEasting: 297200,
        originNorthing: 2788400,
        compositePeriod: 'Nov 2020 - Mar 2021',
        provenanceNote: 'Exported via src/export_web_bundle.py from Sentinel-2 L2A & ESA WorldCover 2021 v200.',
      },
      width: 2,
      height: 2,
      windowSize: 5,
      bands: {
        b2: [0.055, 0.058, 0.082, 0.118],
        b3: [0.088, 0.091, 0.104, 0.145],
        b4: [0.072, 0.075, 0.085, 0.168],
        b8: [0.365, 0.352, 0.046, 0.215],
        b11: [0.195, 0.201, 0.028, 0.278],
        b12: [0.105, 0.112, 0.021, 0.228],
      },
      labels: [0, 0, 3, 2],
      predA: [0, 0, 3, 4],
      predB: [0, 0, 3, 2],
      blockIds: [0, 0, 0, 0],
      blockRoles: [2, 2, 2, 2],
    };
    const blob = new Blob([JSON.stringify(template, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'beyond_the_pixel_schema_template.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-900/40 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="import-modal-title"
    >
      <div className="bg-white border border-slate-200 rounded-md w-full max-w-lg p-6 space-y-5 shadow-lg">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 id="import-modal-title" className="text-base font-semibold text-slate-900">
              Import Python Study Bundle
            </h2>
            <p className="text-xs text-slate-600 mt-1">
              Load real Jehanabad Sentinel-2 imagery, WorldCover or VHR reference labels, and Random Forest predictions exported by{' '}
              <code className="font-mono text-slate-800">src/export_web_bundle.py</code>.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="p-1.5 text-slate-500 hover:text-slate-900 rounded-md hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="border border-dashed border-slate-300 rounded-md p-6 bg-slate-50 text-center space-y-3">
          <FileUp className="w-6 h-6 text-slate-500 mx-auto" />
          <div className="space-y-1">
            <p className="text-sm font-medium text-slate-800">Select exported JSON bundle</p>
            <p className="text-xs text-slate-500">
              Computes confusion matrices, Olofsson area-weighted OA, McNemar&apos;s test, and spatial error maps locally in your browser.
            </p>
          </div>
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 transition-colors cursor-pointer"
          >
            Choose JSON File
          </button>
        </div>

        {errorMsg && (
          <div className="p-3 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-800 font-mono">
            {errorMsg}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-slate-200">
          <button
            type="button"
            onClick={handleDownloadSchemaTemplate}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:text-blue-900 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download Schema Template (.json)
          </button>

          {isImportedMode && (
            <button
              type="button"
              onClick={() => {
                onResetToBenchmark();
                onClose();
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restore Synthetic Benchmark
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
