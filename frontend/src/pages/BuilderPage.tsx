import { useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileJson,
  Loader2,
  ShieldCheck,
  Sparkles,
  Wrench,
  AlertCircle,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import { useApp } from "../context/AppContext";
import type { BuildAgentResponse } from "../types/api";
import { StatusBadge } from "../components/StatusBadge";
import { ProvenancePill } from "../components/ProvenancePill";

const DEMO_PROMPT =
  "I want to analyze why a particular urban road section experiences recurring waterlogging during heavy rainfall. I have rainfall intensity and duration records, elevation and slope information, drainage network data, culvert capacity information and site photographs. Build an analysis agent that identifies possible drainage bottlenecks, evaluates supporting evidence, identifies missing information and generates a structured engineering analysis report. The system should avoid unsupported conclusions and clearly distinguish confirmed evidence from alternative hypotheses.";

const BUILD_STAGES = [
  { id: "understand_domain", label: "Understand Domain" },
  { id: "select_tools", label: "Select Registry Tools" },
  { id: "generate_evals", label: "Generate Evaluation Criteria" },
  { id: "compile_agent_v1", label: "Compile AgentSpec v1" },
];

export function BuilderPage() {
  const navigate = useNavigate();
  const { setSelectedAgentId, refreshAgents, pushToast } = useApp();

  const [problemDescription, setProblemDescription] = useState("");
  const [agentName, setAgentName] = useState("");
  const [building, setBuilding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BuildAgentResponse | null>(null);

  const handleLoadDemo = () => {
    setProblemDescription(DEMO_PROMPT);
    setAgentName("Urban Waterlogging Analysis Agent");
    setError(null);
  };

  const handleBuild = async () => {
    if (problemDescription.trim().length < 15) {
      setError("Please describe the domain problem in at least 15 characters.");
      return;
    }
    setBuilding(true);
    setError(null);
    try {
      const built = await api.buildAgent(problemDescription.trim(), agentName.trim() || undefined);
      setResult(built);
      await refreshAgents();
      setSelectedAgentId(built.agent.id);
      pushToast({
        type: "success",
        title: `Compiled ${built.agent.name} v1`,
        description: `Generated ${built.evaluation_criteria.length} evaluation criteria and selected ${built.agent_spec.selected_tools.length} allowlisted tools.`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to build agent.";
      setError(msg);
      pushToast({ type: "error", title: "Agent build failed", description: msg });
    } finally {
      setBuilding(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-widest text-cyan-400">
            <Cpu className="w-3.5 h-3.5" />
            Step 1 of 3 · Agent Compiler
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white mt-1 tracking-tight">
            Agent Builder
          </h1>
          <p className="text-sm text-slate-400 mt-1 max-w-2xl">
            Describe a real-world domain problem in natural language. The Master Agent compiles
            it into an executable AgentSpec v1 with allowlisted deterministic tools and
            machine-evaluable criteria.
          </p>
        </div>
        {result && (
          <button
            onClick={() => navigate("/agent-lab")}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition-colors shrink-0"
          >
            Open in Agent Lab
            <ArrowRight className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Input Card */}
      <section className="glass-card rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <label
            htmlFor="domain-problem-input"
            className="text-sm font-semibold text-slate-100"
          >
            Natural-Language Domain Problem
          </label>
          <button
            type="button"
            onClick={handleLoadDemo}
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-cyan-500/30 transition-colors self-start sm:self-auto"
          >
            <Sparkles className="w-3.5 h-3.5" />
            Load Urban Waterlogging Demo Prompt
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="sm:col-span-2">
            <input
              type="text"
              value={agentName}
              onChange={(e) => setAgentName(e.target.value)}
              placeholder="Optional custom agent name (auto-generated if empty)"
              className="w-full rounded-lg bg-slate-950/70 border border-slate-700/80 px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
            />
          </div>
          <div className="flex items-center justify-end text-xs text-slate-500">
            LangGraph pipeline: 4 orchestration nodes
          </div>
        </div>

        <textarea
          id="domain-problem-input"
          rows={5}
          value={problemDescription}
          onChange={(e) => setProblemDescription(e.target.value)}
          placeholder="Example: I want to analyze recurring urban road waterlogging during heavy rainfall using rainfall, elevation, slope, drainage network, and culvert capacity records..."
          className="w-full rounded-xl bg-slate-950/75 border border-slate-700/80 p-4 text-sm text-slate-100 placeholder:text-slate-500 leading-relaxed focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500/30"
        />

        {error && (
          <div
            role="alert"
            className="rounded-lg bg-rose-500/10 border border-rose-500/35 px-4 py-3 text-sm text-rose-200 flex items-start gap-2.5"
          >
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
            <span>{error}</span>
          </div>
        )}

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pt-1">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
            {BUILD_STAGES.map((stage, idx) => {
              const done = result?.workflow_steps_executed?.includes(stage.id);
              return (
                <div key={stage.id} className="flex items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border ${
                      done
                        ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                        : building
                        ? "bg-cyan-500/10 border-cyan-500/30 text-cyan-300"
                        : "bg-slate-900 border-slate-800 text-slate-500"
                    }`}
                  >
                    {done && <CheckCircle2 className="w-3 h-3" />}
                    {stage.label}
                  </span>
                  {idx < BUILD_STAGES.length - 1 && <span className="text-slate-600">→</span>}
                </div>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => void handleBuild()}
            disabled={building}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-60 text-white font-semibold text-sm shadow-lg shadow-cyan-950/50 transition-all shrink-0"
          >
            {building ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Compiling Agent v1...
              </>
            ) : (
              <>
                <Cpu className="w-4 h-4" />
                Build Agent
              </>
            )}
          </button>
        </div>
      </section>

      {/* Output Section */}
      {!result && !building && (
        <div className="glass-card-subtle rounded-2xl p-10 text-center">
          <div className="w-12 h-12 rounded-xl bg-slate-800/80 border border-slate-700 mx-auto flex items-center justify-center">
            <FileJson className="w-6 h-6 text-slate-400" />
          </div>
          <h2 className="text-base font-semibold text-slate-200 mt-4">
            No compiled specification yet
          </h2>
          <p className="text-sm text-slate-400 mt-1.5 max-w-md mx-auto">
            Load the Urban Waterlogging demo prompt (or enter your own domain description) and
            click <strong className="text-slate-200">Build Agent</strong> to invoke the Master
            Agent compiler.
          </p>
        </div>
      )}

      {building && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="glass-card rounded-xl p-6 animate-pulse space-y-3">
              <div className="h-4 w-1/3 bg-slate-800 rounded" />
              <div className="h-3 w-full bg-slate-800/70 rounded" />
              <div className="h-3 w-5/6 bg-slate-800/70 rounded" />
            </div>
          ))}
        </div>
      )}

      {result && !building && (
        <div className="space-y-6">
          {/* Summary Banner */}
          <div className="glass-card rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 border-l-4 border-l-cyan-400">
            <div>
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 className="text-xl font-bold text-white">{result.agent_spec.agent_name}</h2>
                <StatusBadge status={result.version.status} />
                <span className="px-2 py-0.5 rounded text-xs font-mono bg-slate-800 text-cyan-300 border border-slate-700">
                  v{result.version.version_number}
                </span>
                <span
                  className={`px-2 py-0.5 rounded text-xs border ${
                    result.execution_mode === "deterministic_dev"
                      ? "bg-amber-500/10 text-amber-300 border-amber-500/30"
                      : "bg-cyan-500/10 text-cyan-300 border-cyan-500/30"
                  }`}
                >
                  {result.execution_mode}
                </span>
              </div>
              <p className="text-xs text-slate-400 mt-1.5">
                Domain: <span className="text-slate-200">{result.agent_spec.domain}</span> ·{" "}
                {result.llm_mode_notice}
              </p>
            </div>
            <div className="flex flex-col sm:flex-row sm:items-center gap-2 shrink-0">
              <div className="flex items-center gap-2 text-xs font-mono text-slate-300 bg-slate-900/90 px-3 py-2 rounded-lg border border-slate-800 shrink-0">
                <Database className="w-3.5 h-3.5 text-emerald-400" />
                Persisted ID: {result.agent.id.slice(0, 8)}…
              </div>
            </div>
          </div>

          {result.llm_provenance && (
            <ProvenancePill label="Creation Provider" provenance={result.llm_provenance} />
          )}

          {/* Workflow Pipeline Visual */}
          <section className="glass-card rounded-2xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-4">
              Compiled Execution Architecture
            </h3>
            <div className="flex flex-col lg:flex-row items-stretch lg:items-center gap-3">
              {result.agent_spec.workflow_steps.map((step, idx) => (
                <div key={step.step_id} className="flex-1 flex items-center gap-3">
                  <div className="w-full rounded-xl bg-slate-900/80 border border-slate-700/80 p-3.5 hover:border-cyan-500/40 transition-colors">
                    <div className="flex items-center justify-between">
                      <span className="text-[10px] font-mono uppercase tracking-wider text-cyan-400">
                        Step {step.order}
                      </span>
                      <Wrench className="w-3.5 h-3.5 text-slate-500" />
                    </div>
                    <div className="text-sm font-semibold text-slate-100 mt-1">{step.name}</div>
                    <div className="text-[11px] font-mono text-slate-400 mt-0.5 truncate">
                      {step.tool_name}
                    </div>
                  </div>
                  {idx < result.agent_spec.workflow_steps.length - 1 && (
                    <ArrowRight className="hidden lg:block w-4 h-4 text-cyan-500/60 shrink-0" />
                  )}
                </div>
              ))}
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Domain Understanding & Thresholds */}
            <section className="glass-card rounded-2xl p-6 space-y-5">
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                  Domain Understanding
                </h3>
                <p className="text-sm text-slate-200 mt-2 leading-relaxed">
                  {result.domain_understanding.problem_definition}
                </p>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400 mb-2">
                  Objectives
                </h4>
                <ul className="space-y-1.5 text-sm text-slate-300">
                  {result.domain_understanding.objectives.map((obj, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-cyan-400 mt-1">•</span>
                      <span>{obj}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-400 mb-2">
                  Initial V1 Thresholds & Rules
                </h4>
                <div className="grid grid-cols-2 gap-2.5 text-xs font-mono">
                  <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5">
                    <div className="text-slate-400">Heavy Rain</div>
                    <div className="text-slate-100 font-semibold mt-0.5">
                      {result.agent_spec.thresholds.heavy_rainfall_mm_hr} mm/hr
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5">
                    <div className="text-slate-400">Low Slope</div>
                    <div className="text-slate-100 font-semibold mt-0.5">
                      {result.agent_spec.thresholds.low_slope_percent}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5">
                    <div className="text-slate-400">Bottleneck DCR</div>
                    <div className="text-amber-300 font-semibold mt-0.5">
                      {result.agent_spec.thresholds.bottleneck_dcr_threshold.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5">
                    <div className="text-slate-400">Connectivity Gate</div>
                    <div className="text-slate-100 font-semibold mt-0.5">
                      {result.agent_spec.thresholds.require_drainage_connectivity ? "Required" : "Not enforced"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5 col-span-2">
                    <div className="text-slate-400">Rainfall-Only Trigger</div>
                    <div className="text-slate-100 font-semibold mt-0.5">
                      {result.agent_spec.thresholds.rainfall_alone_can_trigger ? "Enabled (screening)" : "Disabled"}
                    </div>
                  </div>
                </div>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Constraints & Safety
                </h4>
                <ul className="space-y-1.5 text-xs text-slate-300">
                  {result.agent_spec.constraints.map((c, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                      <span>{c}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </section>

            {/* Evaluation Checklist & Selected Tools */}
            <section className="glass-card rounded-2xl p-6 space-y-5">
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-3">
                  Generated Evaluation Criteria ({result.evaluation_criteria.length})
                </h3>
                <div className="space-y-2.5">
                  {result.evaluation_criteria.map((c) => (
                    <div
                      key={c.id}
                      className="rounded-xl bg-slate-900/75 border border-slate-800 p-3.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-semibold text-slate-100">{c.name}</span>
                        <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-cyan-500/10 text-cyan-300 border border-cyan-500/25 shrink-0">
                          {c.criterion_type}
                        </span>
                      </div>
                      <p className="text-xs text-slate-400 mt-1 leading-relaxed">{c.description}</p>
                      <div className="flex items-center gap-3 mt-2 text-[11px] text-slate-500 font-mono">
                        <span>weight: {c.weight}</span>
                        <span>{c.required ? "required" : "optional"}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                  Selected Registry Tools ({result.agent_spec.selected_tools.length})
                </h4>
                <div className="space-y-2">
                  {result.agent_spec.selected_tools.map((t) => (
                    <div
                      key={t}
                      className="rounded-lg bg-slate-950/60 border border-slate-800 px-3 py-2 text-xs"
                    >
                      <div className="font-mono text-cyan-300 font-medium">{t}</div>
                      <div className="text-slate-400 mt-0.5">
                        {result.agent_spec.tool_descriptions[t]}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
