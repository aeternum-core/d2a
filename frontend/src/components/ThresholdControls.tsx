import { RotateCcw, SlidersHorizontal } from "lucide-react";
import type { ThresholdFieldSpec } from "../types/api";

interface ThresholdControlsProps {
  fields: ThresholdFieldSpec[];
  values: Record<string, unknown>;
  errors: Record<string, string>;
  onChange: (key: string, value: unknown) => void;
  onReset: () => void;
}

export function ThresholdControls({
  fields,
  values,
  errors,
  onChange,
  onReset,
}: ThresholdControlsProps) {
  if (fields.length === 0) {
    return (
      <div className="rounded-xl bg-slate-900/50 border border-slate-800 p-4 text-xs text-slate-400">
        No configurable threshold metadata exposed for this domain. Backend defaults will be applied.
      </div>
    );
  }

  return (
    <div className="rounded-xl bg-slate-950/60 border border-slate-800 p-4 space-y-4">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-cyan-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Domain Threshold Configuration
          </h3>
        </div>
        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-1.5 text-[11px] text-slate-400 hover:text-cyan-300 transition-colors"
        >
          <RotateCcw className="w-3 h-3" />
          Reset defaults
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
        {fields.map((field) => {
          const current = values[field.key] ?? field.default;
          const err = errors[field.key];
          const inputId = `threshold-${field.key}`;

          return (
            <div
              key={field.key}
              className={`rounded-lg border p-3 space-y-1.5 ${
                err
                  ? "bg-rose-500/5 border-rose-500/40"
                  : "bg-slate-900/70 border-slate-800"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={inputId}
                  className="text-xs font-medium text-slate-200 leading-snug"
                >
                  {field.label}
                </label>
                {!field.configurable && (
                  <span className="text-[10px] font-mono text-slate-500">read-only</span>
                )}
              </div>

              {field.description && (
                <p className="text-[11px] text-slate-400 leading-snug">{field.description}</p>
              )}

              {!field.configurable ? (
                <div className="text-xs font-mono text-slate-300 pt-1">
                  {String(current ?? "—")}
                </div>
              ) : field.type === "boolean" ? (
                <label className="inline-flex items-center gap-2 pt-1 cursor-pointer">
                  <input
                    id={inputId}
                    type="checkbox"
                    checked={Boolean(current)}
                    onChange={(e) => onChange(field.key, e.target.checked)}
                    className="w-4 h-4 rounded border-slate-600 bg-slate-950 text-cyan-500 focus:ring-cyan-500"
                  />
                  <span className="text-xs font-mono text-slate-300">
                    {current ? "Enabled" : "Disabled"}
                  </span>
                </label>
              ) : field.type === "enum" && field.enum_values ? (
                <select
                  id={inputId}
                  value={String(current ?? "")}
                  onChange={(e) => {
                    const selected = field.enum_values?.find(
                      (opt) => String(opt) === e.target.value
                    );
                    onChange(field.key, selected !== undefined ? selected : e.target.value);
                  }}
                  className="w-full rounded-md bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-cyan-500"
                >
                  {field.enum_values.map((opt) => (
                    <option key={String(opt)} value={String(opt)}>
                      {String(opt)}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id={inputId}
                  type="number"
                  step={field.type === "integer" ? 1 : "any"}
                  min={field.minimum ?? undefined}
                  max={field.maximum ?? undefined}
                  value={current === null || current === undefined ? "" : String(current)}
                  onChange={(e) => {
                    const raw = e.target.value;
                    if (raw === "") {
                      onChange(field.key, "");
                      return;
                    }
                    const parsed =
                      field.type === "integer" ? parseInt(raw, 10) : parseFloat(raw);
                    onChange(field.key, Number.isNaN(parsed) ? raw : parsed);
                  }}
                  className="w-full rounded-md bg-slate-950 border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-slate-100 focus:outline-none focus:border-cyan-500"
                />
              )}

              {field.configurable &&
                (field.minimum !== null && field.minimum !== undefined ||
                  field.maximum !== null && field.maximum !== undefined) && (
                  <div className="text-[10px] font-mono text-slate-500">
                    Range: {field.minimum ?? "−∞"} to {field.maximum ?? "+∞"}
                  </div>
                )}

              {err && (
                <p role="alert" className="text-[11px] text-rose-300">
                  {err}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
