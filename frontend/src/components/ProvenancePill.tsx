import { useState } from "react";
import { ChevronDown, ChevronRight, Cpu, Sparkles, Clock, Shuffle } from "lucide-react";
import { formatCurrencyINR, formatLatency } from "../lib/api";
import type { LLMProvenance } from "../types/api";

interface ProvenancePillProps {
  label: string;
  provenance?: LLMProvenance | null;
}

export function ProvenancePill({ label, provenance }: ProvenancePillProps) {
  const [expanded, setExpanded] = useState(false);
  if (!provenance) return null;

  const isLive =
    provenance.provider !== "deterministic_dev" &&
    provenance.provider !== "deterministic_tools";
  const tokenSummary = provenance.usage_available
    ? `${provenance.input_tokens ?? "?"} in / ${provenance.output_tokens ?? "?"} out${
        provenance.thinking_tokens != null ? ` / ${provenance.thinking_tokens} think` : ""
      } tok`
    : isLive
    ? "Usage unavailable"
    : "No LLM tokens";
  const costSummary = provenance.cost_available
    ? `${formatCurrencyINR(provenance.estimated_cost_inr)}${
        provenance.cost_source === "estimate"
          ? " est."
          : provenance.cost_source === "provider_reported"
          ? " reported"
          : ""
      }`
    : "Cost unavailable";

  const chain = provenance.attempt_chain ?? [];

  return (
    <div
      className={`rounded-xl border text-xs ${
        isLive
          ? "bg-cyan-500/10 border-cyan-500/30 text-cyan-100"
          : "bg-slate-900/75 border-slate-700/80 text-slate-300"
      }`}
    >
      <div className="px-3.5 py-2 flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <span className="inline-flex items-center gap-1.5 font-semibold">
          {isLive ? (
            <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
          ) : (
            <Cpu className="w-3.5 h-3.5 text-amber-400" />
          )}
          {label}: {provenance.provider}
          {provenance.model_id ? ` · ${provenance.model_id}` : ""}
        </span>
        {provenance.failover_triggered && (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/40">
            <Shuffle className="w-3 h-3" />
            Failover used
          </span>
        )}
        {provenance.task_profile && (
          <span className="px-2 py-0.5 rounded bg-slate-800/80 border border-slate-700 font-mono text-[10px] text-slate-300">
            {provenance.task_profile}
          </span>
        )}
        <span className="font-mono text-[11px] text-slate-300">{tokenSummary}</span>
        <span className="font-mono text-[11px] text-slate-300">{costSummary}</span>
        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
          <Clock className="w-3 h-3" />
          {formatLatency(provenance.latency_ms)}
        </span>
        {chain.length > 0 && (
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="ml-auto inline-flex items-center gap-1 text-[11px] text-cyan-300 hover:text-cyan-200"
          >
            {expanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            {chain.length} attempt(s)
          </button>
        )}
      </div>

      {expanded && chain.length > 0 && (
        <div className="border-t border-slate-800/80 px-3.5 py-2.5 space-y-1.5 bg-slate-950/50 rounded-b-xl">
          {provenance.routing_reason && (
            <div className="text-[11px] text-slate-400 mb-1">
              Routing: <span className="font-mono text-slate-300">{provenance.routing_reason}</span>
            </div>
          )}
          {chain.map((a, idx) => (
            <div
              key={idx}
              className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 font-mono text-[11px] text-slate-300"
            >
              <span className="text-slate-500">#{a.attempt_number}</span>
              <span className="uppercase text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                {a.kind}
              </span>
              <span>
                {a.provider}/{a.model_id}
              </span>
              <span
                className={
                  a.status === "success"
                    ? "text-emerald-300"
                    : a.status === "skipped"
                    ? "text-amber-300"
                    : "text-rose-300"
                }
              >
                {a.status}
                {a.error_class ? ` (${a.error_class})` : ""}
              </span>
              {a.latency_ms > 0 && <span className="text-slate-400">{formatLatency(a.latency_ms)}</span>}
              {a.message && <span className="text-slate-400 truncate max-w-md">{a.message}</span>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
