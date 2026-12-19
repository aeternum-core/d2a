import { useRef, useState, type ChangeEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { api } from "../lib/api";
import type { CustomSpecProfile, DatasetValidationResult } from "../types/api";
import { BenchmarkDisclosure } from "./BenchmarkDisclosure";

interface DatasetSourcePanelProps {
  profile: CustomSpecProfile;
  problemDescription: string;
  validatedDataset: DatasetValidationResult | null;
  onValidatedChange: (bundle: DatasetValidationResult | null) => void;
}

type SourceTab = "upload" | "synthetic";

export function DatasetSourcePanel({
  profile,
  problemDescription,
  validatedDataset,
  onValidatedChange,
}: DatasetSourcePanelProps) {
  const [sourceTab, setSourceTab] = useState<SourceTab>("upload");
  const [sourceFormat, setSourceFormat] = useState<"csv" | "json">("csv");
  const [rawInput, setRawInput] = useState("");
  const [syntheticCount, setSyntheticCount] = useState(8);
  const [draftSyntheticRaw, setDraftSyntheticRaw] = useState<Record<string, unknown>[] | null>(null);
  const [needsRevalidation, setNeedsRevalidation] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Dedicated validation request-sequence token preventing stale async responses or loading races
  const validationSeqRef = useRef(0);

  // Immediately invalidate any previous validation result, fingerprint, and in-flight request
  const invalidateValidation = (markNeedsReval = false) => {
    validationSeqRef.current += 1;
    setLoading(false);
    onValidatedChange(null);
    setError(null);
    setNeedsRevalidation(markNeedsReval);
  };

  const handleTabSwitch = (next: SourceTab) => {
    if (next === sourceTab) return;
    setSourceTab(next);
    invalidateValidation(false);
    setDraftSyntheticRaw(null);
  };

  const handleFileUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const isJson = file.name.toLowerCase().endsWith(".json");
    setSourceFormat(isJson ? "json" : "csv");
    invalidateValidation(true);
    const reader = new FileReader();
    reader.onload = () => {
      setRawInput(typeof reader.result === "string" ? reader.result : "");
    };
    reader.onerror = () => {
      setError("Unable to read selected file.");
    };
    reader.readAsText(file);
  };

  const handleValidateUpload = async () => {
    if (!rawInput.trim()) {
      setError("Paste CSV/JSON data or upload a file before validating.");
      return;
    }
    const seq = ++validationSeqRef.current;
    setLoading(true);
    setError(null);
    onValidatedChange(null);
    try {
      const res = await api.validateCustomDataset({
        raw_payload: rawInput,
        source_format: sourceFormat,
        custom_profile: profile,
        source_type: "user_uploaded",
        auto_assign_splits: true,
      });
      if (validationSeqRef.current !== seq) return;
      onValidatedChange(res);
      setNeedsRevalidation(false);
    } catch (err) {
      if (validationSeqRef.current !== seq) return;
      setError(err instanceof Error ? err.message : "Dataset validation failed.");
    } finally {
      if (validationSeqRef.current === seq) {
        setLoading(false);
      }
    }
  };

  const handleGenerateSynthetic = async () => {
    const seq = ++validationSeqRef.current;
    setLoading(true);
    setError(null);
    onValidatedChange(null);
    setDraftSyntheticRaw(null);
    setNeedsRevalidation(false);
    try {
      const res = await api.generateCustomDataset({
        custom_profile: profile,
        case_count: syntheticCount,
        problem_description: problemDescription,
      });
      if (validationSeqRef.current !== seq) return;
      // Keep original raw records (with explicit case_id/label/split) for faithful revalidation
      setDraftSyntheticRaw(
        res.rows.map((r) => ({
          ...r.raw_record,
          case_id: r.case_id,
          ...(r.label !== null ? { [profile.target_label_field]: r.label } : {}),
          ...(r.split ? { split: r.split } : {}),
        }))
      );
      onValidatedChange(res);
    } catch (err) {
      if (validationSeqRef.current !== seq) return;
      setError(err instanceof Error ? err.message : "Synthetic dataset generation failed.");
    } finally {
      if (validationSeqRef.current === seq) {
        setLoading(false);
      }
    }
  };

  const handleRemoveSyntheticCase = (rowIndex: number) => {
    if (!draftSyntheticRaw) return;
    // Remove ONLY the selected row by index (never removes other rows sharing a duplicate case_id)
    const nextRows = draftSyntheticRaw.filter((_, idx) => idx !== rowIndex);
    setDraftSyntheticRaw(nextRows);
    // Strict safety invariant: removing a case IMMEDIATELY invalidates prior validation & fingerprint
    invalidateValidation(true);
  };

  const handleRevalidateSynthetic = async () => {
    if (!draftSyntheticRaw || draftSyntheticRaw.length === 0) {
      setError("No synthetic draft cases remain to validate.");
      onValidatedChange(null);
      return;
    }
    const seq = ++validationSeqRef.current;
    setLoading(true);
    setError(null);
    onValidatedChange(null);
    try {
      const res = await api.validateCustomDataset({
        raw_payload: JSON.stringify(draftSyntheticRaw),
        source_format: "json",
        custom_profile: profile,
        source_type: "synthetic_generated",
        auto_assign_splits: true,
      });
      if (validationSeqRef.current !== seq) return;
      onValidatedChange(res);
      setNeedsRevalidation(false);
    } catch (err) {
      if (validationSeqRef.current !== seq) return;
      setError(err instanceof Error ? err.message : "Revalidation failed.");
    } finally {
      if (validationSeqRef.current === seq) {
        setLoading(false);
      }
    }
  };

  const previewColumns = profile.input_fields.slice(0, 5).map((f) => f.name);

  return (
    <div className="space-y-4" data-testid="dataset-source-panel">
      {/* Source mode switcher */}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => handleTabSwitch("upload")}
          className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium border transition-colors ${
            sourceTab === "upload"
              ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/50"
              : "bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200"
          }`}
        >
          <Upload className="w-3.5 h-3.5" />
          Upload / Paste CSV or JSON
        </button>
        <button
          type="button"
          onClick={() => handleTabSwitch("synthetic")}
          className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium border transition-colors ${
            sourceTab === "synthetic"
              ? "bg-amber-500/15 text-amber-200 border-amber-500/50"
              : "bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200"
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          Generate Synthetic Test Cases
        </button>
      </div>

      {/* Show BenchmarkDisclosure IMMEDIATELY whenever synthetic source is selected */}
      {sourceTab === "synthetic" && (
        <BenchmarkDisclosure extraNote="Draft synthetic cases are generated for demonstration and pipeline verification only. Review or remove rows, then revalidate before building." />
      )}

      {/* Upload / Paste CSV or JSON path */}
      {sourceTab === "upload" && (
        <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-xs text-slate-300">
              <FileSpreadsheet className="w-4 h-4 text-cyan-400" />
              <span>
                Target boolean label column:{" "}
                <strong className="font-mono text-cyan-300">{profile.target_label_field}</strong>
              </span>
            </div>
            <div className="flex items-center gap-2">
              <select
                aria-label="Dataset format"
                value={sourceFormat}
                onChange={(e) => {
                  setSourceFormat(e.target.value as "csv" | "json");
                  invalidateValidation(Boolean(rawInput.trim()));
                }}
                className="rounded-md bg-slate-950 border border-slate-700 px-2.5 py-1 text-xs text-slate-200"
              >
                <option value="csv">CSV</option>
                <option value="json">JSON</option>
              </select>
              <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 border border-slate-700 cursor-pointer">
                <Upload className="w-3 h-3" />
                <span>Choose file</span>
                <input
                  type="file"
                  accept=".csv,.json"
                  onChange={handleFileUpload}
                  className="sr-only"
                />
              </label>
            </div>
          </div>

          <textarea
            aria-label="Raw CSV or JSON dataset"
            rows={6}
            value={rawInput}
            onChange={(e) => {
              setRawInput(e.target.value);
              invalidateValidation(Boolean(e.target.value.trim()));
            }}
            placeholder={
              sourceFormat === "csv"
                ? `case_id,${profile.input_fields.map((f) => f.name).join(",")},${profile.target_label_field},split`
                : `[{"case_id":"C1", "${profile.entity_id_field}":"ID-1", ..., "${profile.target_label_field}":true, "split":"tune"}]`
            }
            className="w-full rounded-lg bg-slate-950/80 border border-slate-700 p-3 text-xs font-mono text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
          />

          <div className="flex items-center justify-between gap-3">
            <span className="text-[11px] text-slate-500">
              Max 1 MB · 200 rows · 50 columns. Raw records are preserved verbatim; display table
              escapes spreadsheet formulas.
            </span>
            <button
              type="button"
              disabled={loading || !rawInput.trim()}
              onClick={() => void handleValidateUpload()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 font-semibold text-xs transition-colors shrink-0"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Database className="w-3.5 h-3.5" />}
              Validate Dataset
            </button>
          </div>
        </div>
      )}

      {/* Synthetic generation path */}
      {sourceTab === "synthetic" && (
        <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300">
              <span>Draft case count:</span>
              <input
                type="number"
                min={4}
                max={40}
                value={syntheticCount}
                onChange={(e) => {
                  const n = parseInt(e.target.value, 10);
                  setSyntheticCount(Number.isNaN(n) ? 8 : Math.min(40, Math.max(4, n)));
                }}
                className="w-20 rounded-md bg-slate-950 border border-slate-700 px-2.5 py-1 text-xs font-mono text-slate-100"
              />
            </label>
            <div className="flex items-center gap-2">
              {draftSyntheticRaw && needsRevalidation && (
                <button
                  type="button"
                  disabled={loading || draftSyntheticRaw.length === 0}
                  onClick={() => void handleRevalidateSynthetic()}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 font-semibold text-xs transition-colors"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
                  Revalidate Edited Dataset ({draftSyntheticRaw.length})
                </button>
              )}
              <button
                type="button"
                disabled={loading}
                onClick={() => void handleGenerateSynthetic()}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-400 hover:bg-amber-300 disabled:opacity-50 text-slate-950 font-semibold text-xs transition-colors"
              >
                {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                Generate Synthetic Drafts
              </button>
            </div>
          </div>

          {needsRevalidation && draftSyntheticRaw && (
            <div
              role="alert"
              className="rounded-lg bg-amber-500/10 border border-amber-500/35 px-3 py-2 text-xs text-amber-200"
            >
              Draft cases were edited — previous validation and fingerprint have been cleared. Click{" "}
              <strong>Revalidate Edited Dataset</strong> before building.
            </div>
          )}

          {draftSyntheticRaw && needsRevalidation && draftSyntheticRaw.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-slate-800">
              <table className="w-full text-xs">
                <thead className="bg-slate-950/90 text-[10px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2 px-3 text-left">Case ID</th>
                    <th className="py-2 px-3 text-left">Label</th>
                    <th className="py-2 px-3 text-left">Split</th>
                    <th className="py-2 px-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {draftSyntheticRaw.map((row, idx) => {
                    const cid = String(row.case_id);
                    return (
                      <tr key={`${cid}-${idx}`}>
                        <td className="py-2 px-3 font-mono text-cyan-300">{cid}</td>
                        <td className="py-2 px-3 font-mono text-slate-300">
                          {String(row[profile.target_label_field] ?? "—")}
                        </td>
                        <td className="py-2 px-3 font-mono text-slate-400">
                          {String(row.split ?? "—")}
                        </td>
                        <td className="py-2 px-3 text-right">
                          <button
                            type="button"
                            aria-label={`Remove row ${idx + 1} (${cid})`}
                            onClick={() => handleRemoveSyntheticCase(idx)}
                            className="inline-flex items-center gap-1 text-[11px] text-rose-300 hover:text-rose-200"
                          >
                            <Trash2 className="w-3 h-3" />
                            Remove
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="rounded-lg bg-rose-500/10 border border-rose-500/35 px-3.5 py-2.5 text-xs text-rose-200 flex items-start gap-2"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Validated dataset summary, row errors, and formula-safe preview */}
      {validatedDataset && (
        <div className="space-y-3" data-testid="dataset-validation-summary">
          <div
            className={`rounded-xl border p-3.5 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
              validatedDataset.execution_ready
                ? "bg-emerald-500/10 border-emerald-500/35 text-emerald-100"
                : "bg-rose-500/10 border-rose-500/40 text-rose-100"
            }`}
          >
            <div className="flex items-start gap-2">
              {validatedDataset.execution_ready ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              )}
              <div>
                <div className="font-semibold">
                  {validatedDataset.execution_ready
                    ? "Dataset Execution-Ready"
                    : "Dataset Not Execution-Ready — Build Disabled"}
                </div>
                <div className="text-[11px] opacity-90 mt-0.5">
                  {validatedDataset.valid_rows}/{validatedDataset.total_rows} valid row(s) ·{" "}
                  {validatedDataset.invalid_rows} invalid row(s) · source:{" "}
                  <span className="font-mono">
                    {validatedDataset.source_type === "synthetic_generated"
                      ? "synthetic_generated"
                      : "user_uploaded"}
                  </span>
                </div>
                <div className="text-[11px] opacity-85 mt-0.5">
                  {validatedDataset.split_disclosure}
                </div>
              </div>
            </div>
            <div className="text-[11px] font-mono bg-slate-950/60 border border-slate-700 rounded-lg px-3 py-1.5 shrink-0 space-y-0.5">
              <div>SHA-256: {validatedDataset.dataset_fingerprint.slice(0, 12)}…</div>
              <div className="text-slate-400">
                tune: {validatedDataset.split_counts.tune ?? 0} · val:{" "}
                {validatedDataset.split_counts.validation ?? 0}
              </div>
            </div>
          </div>

          {/* Row-level errors (never hide invalid rows) */}
          {validatedDataset.errors.length > 0 && (
            <div className="rounded-xl bg-rose-500/5 border border-rose-500/30 p-3 space-y-2">
              <div className="text-xs font-semibold text-rose-300">
                Validation Errors ({validatedDataset.errors.length})
              </div>
              <ul className="space-y-1 text-[11px] font-mono text-rose-200 max-h-40 overflow-y-auto">
                {validatedDataset.errors.map((err, i) => (
                  <li key={i}>
                    Row {err.row_index + 1}
                    {err.case_id ? ` (${err.case_id})` : ""}
                    {err.field ? ` [${err.field}]` : ""}: {err.message}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Safe display_record preview */}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/60">
            <table className="w-full text-xs">
              <thead className="bg-slate-900/80 text-[10px] uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 px-3 text-left">Case</th>
                  <th className="py-2 px-3 text-left">Status</th>
                  <th className="py-2 px-3 text-left">Split</th>
                  <th className="py-2 px-3 text-left">Label</th>
                  {previewColumns.map((col) => (
                    <th key={col} className="py-2 px-3 text-left font-mono">
                      {col}
                    </th>
                  ))}
                  {sourceTab === "synthetic" && draftSyntheticRaw && (
                    <th className="py-2 px-3 text-right">Action</th>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {validatedDataset.rows.map((row, idx) => (
                  <tr
                    key={`${row.case_id}-${row.row_index ?? idx}`}
                    className={row.valid ? "" : "bg-rose-500/5 text-rose-200"}
                  >
                    <td className="py-2 px-3 font-mono text-cyan-300">{row.case_id}</td>
                    <td className="py-2 px-3 font-mono text-[10px]">
                      {row.valid ? (
                        <span className="text-emerald-300">VALID</span>
                      ) : (
                        <span className="text-rose-300">INVALID</span>
                      )}
                    </td>
                    <td className="py-2 px-3 font-mono text-slate-300">
                      {row.split ?? "—"}
                    </td>
                    <td className="py-2 px-3 font-mono text-slate-200">
                      {row.label === null ? "unlabeled" : String(row.label)}
                    </td>
                    {previewColumns.map((col) => (
                      <td key={col} className="py-2 px-3 font-mono text-slate-300 max-w-[180px] truncate">
                        {row.display_record[col] === null || row.display_record[col] === undefined
                          ? "—"
                          : String(row.display_record[col])}
                      </td>
                    ))}
                    {sourceTab === "synthetic" && draftSyntheticRaw && (
                      <td className="py-2 px-3 text-right">
                        <button
                          type="button"
                          aria-label={`Remove row ${idx + 1} (${row.case_id})`}
                          onClick={() => handleRemoveSyntheticCase(idx)}
                          className="inline-flex items-center gap-1 text-[11px] text-rose-300 hover:text-rose-200"
                        >
                          <Trash2 className="w-3 h-3" />
                          Remove
                        </button>
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
