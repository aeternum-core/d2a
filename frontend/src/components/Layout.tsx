import {
  Activity,
  AlertTriangle,
  Cpu,
  FlaskConical,
  GitCompareArrows,
  Layers,
  RefreshCw,
} from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";
import { useApp } from "../context/AppContext";
import { ToastContainer } from "./ToastContainer";

export function Layout() {
  const {
    health,
    healthLoading,
    healthError,
    refreshHealth,
    agents,
    selectedAgentId,
    setSelectedAgentId,
  } = useApp();

  const dbConnected = Boolean(health?.database?.connected);
  const schemaReady = Boolean(health?.database?.schema_initialized);
  const llmMode = health?.llm?.mode;

  const statusColor = healthLoading
    ? "bg-slate-400"
    : healthError
    ? "bg-rose-500"
    : dbConnected && schemaReady
    ? "bg-emerald-400"
    : "bg-amber-400";

  const statusLabel = healthLoading
    ? "Connecting..."
    : healthError
    ? "API Offline"
    : dbConnected && schemaReady
    ? "DB Connected"
    : dbConnected
    ? "Schema Pending"
    : "DB Unconfigured";

  const navClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition-all ${
      isActive
        ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/35 shadow-sm shadow-cyan-950/50"
        : "text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent"
    }`;

  return (
    <div className="min-h-screen flex flex-col">
      {/* Persistent Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/90 bg-[#090d16]/90 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          {/* Brand + Nav */}
          <div className="flex items-center gap-6 min-w-0">
            <div className="flex items-center gap-2.5 shrink-0">
              <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
                <Layers className="w-5 h-5 text-slate-950" />
              </div>
              <div className="leading-tight">
                <div className="text-sm font-bold tracking-tight text-white">D2A Platform</div>
                <div className="text-[10px] uppercase tracking-widest text-cyan-400/90 font-medium">
                  Domain-to-Agent
                </div>
              </div>
            </div>

            <nav className="hidden md:flex items-center gap-1.5" aria-label="Main navigation">
              <NavLink to="/builder" className={navClass}>
                <Cpu className="w-4 h-4" />
                <span>Builder</span>
              </NavLink>
              <NavLink to="/agent-lab" className={navClass}>
                <FlaskConical className="w-4 h-4" />
                <span>Agent Lab</span>
              </NavLink>
              <NavLink to="/evolution" className={navClass}>
                <GitCompareArrows className="w-4 h-4" />
                <span>Evolution</span>
              </NavLink>
            </nav>
          </div>

          {/* Agent Selector + Backend Status */}
          <div className="flex items-center gap-3 shrink-0">
            <div className="hidden sm:flex items-center gap-2">
              <label htmlFor="agent-selector" className="text-xs text-slate-400">
                Agent:
              </label>
              <select
                id="agent-selector"
                value={selectedAgentId ?? ""}
                onChange={(e) => setSelectedAgentId(e.target.value || null)}
                className="bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 max-w-[210px] focus:outline-none focus:border-cyan-500"
              >
                {agents.length === 0 ? (
                  <option value="">No agents built yet</option>
                ) : (
                  agents.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name} ({a.version_count}v)
                    </option>
                  ))
                )}
              </select>
            </div>

            {llmMode && (
              <span
                title={(() => {
                  const gw = health?.llm?.gateway;
                  if (!gw) return health?.llm?.notice;
                  const provSummary = Object.values(gw.providers)
                    .filter((p) => p.enabled)
                    .map((p) => `${p.provider_id}: ${p.healthy ? "healthy" : "unhealthy"} (${p.request_count} req, ${p.failure_count} fail)`)
                    .join(" | ");
                  const modelSummary = Object.values(gw.models)
                    .map((m) => `${m.provider_id}/${m.model_id}: ${m.circuit_state}${m.permanently_unavailable ? " [404]" : ""}${m.cooldown_remaining_s > 0 ? ` [cooldown ${m.cooldown_remaining_s}s]` : ""}`)
                    .join(" | ");
                  return `${health?.llm?.notice}\nScope: ${gw.scope} | Free-only: ${gw.policy.free_only_mode}\nProviders: ${provSummary}\nModels: ${modelSummary || "none"}`;
                })()}
                className={`hidden lg:inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-medium border cursor-help ${
                  llmMode === "deterministic_dev"
                    ? "bg-amber-500/10 text-amber-300 border-amber-500/30"
                    : llmMode === "unconfigured"
                    ? "bg-rose-500/10 text-rose-300 border-rose-500/30"
                    : "bg-cyan-500/10 text-cyan-300 border-cyan-500/30"
                }`}
              >
                {llmMode === "deterministic_dev"
                  ? "Dev Mode (Deterministic)"
                  : llmMode === "gemini"
                  ? `Live Gemini${health?.llm?.model ? ` · ${health.llm.model}` : ""}`
                  : llmMode === "openai_compatible"
                  ? `OpenAI-Compat${health?.llm?.model ? ` · ${health.llm.model}` : ""}`
                  : "LLM Unconfigured"}
              </span>
            )}

            <button
              onClick={() => void refreshHealth()}
              title={
                healthError ??
                health?.database?.error ??
                "Backend & database healthy. Click to refresh."
              }
              className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-slate-900/90 border border-slate-700/80 hover:border-slate-600 text-xs text-slate-200 transition-colors"
            >
              <span className={`w-2 h-2 rounded-full ${statusColor}`} />
              <span className="hidden sm:inline">{statusLabel}</span>
              <RefreshCw className={`w-3 h-3 text-slate-400 ${healthLoading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>

        {/* Mobile Nav */}
        <div className="md:hidden border-t border-slate-800/80 px-4 py-2 flex items-center gap-1.5 overflow-x-auto">
          <NavLink to="/builder" className={navClass}>
            <Cpu className="w-3.5 h-3.5" />
            <span>Builder</span>
          </NavLink>
          <NavLink to="/agent-lab" className={navClass}>
            <FlaskConical className="w-3.5 h-3.5" />
            <span>Agent Lab</span>
          </NavLink>
          <NavLink to="/evolution" className={navClass}>
            <GitCompareArrows className="w-3.5 h-3.5" />
            <span>Evolution</span>
          </NavLink>
        </div>

        {/* Persistent Synthetic Benchmark Disclosure */}
        <div className="bg-amber-500/10 border-t border-amber-500/20 px-4 py-1.5">
          <div className="max-w-[1440px] mx-auto flex items-center gap-2 text-[11px] sm:text-xs text-amber-200/90">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            <span>
              Benchmark uses a 12-case synthetic engineering dataset for prototype validation.
              Results are not field-validated engineering conclusions.
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {health && !health.database.connected && health.database.error && (
          <div className="mb-5 rounded-xl bg-rose-500/10 border border-rose-500/35 p-4 flex items-start gap-3">
            <Activity className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
            <div className="text-sm text-rose-100">
              <div className="font-semibold">PostgreSQL Database Configuration Required</div>
              <p className="text-rose-200/85 mt-1 text-xs leading-relaxed">
                {health.database.error}
              </p>
            </div>
          </div>
        )}
        <Outlet />
      </main>

      <footer className="border-t border-slate-800/80 py-4 px-6 text-center text-xs text-slate-500">
        Domain-to-Agent (D2A) AI Platform · Build → Evaluate → Diagnose → Improve → Compare → Approve
      </footer>

      <ToastContainer />
    </div>
  );
}
