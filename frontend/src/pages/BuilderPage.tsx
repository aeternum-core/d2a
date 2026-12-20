import { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileJson,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import { useApp } from "../context/AppContext";
import type { BuildAgentResponse, ThresholdFieldSpec } from "../types/api";
import { StatusBadge } from "../components/StatusBadge";
import { ProvenancePill } from "../components/ProvenancePill";
import { ThresholdControls } from "../components/ThresholdControls";
import { BenchmarkDisclosure } from "../components/BenchmarkDisclosure";
import { CustomSpecReview } from "../components/CustomSpecReview";
import { DatasetSourcePanel } from "../components/DatasetSourcePanel";
import type {
  DatasetValidationResult,
  DraftSpecResponse,
} from "../types/api";

const BUILD_STAGES = [
  { id: "understand_domain", label: "Understand Domain" },
  { id: "select_tools", label: "Select Registry Tools" },
  { id: "generate_evals", label: "Generate Evaluation Criteria" },
  { id: "compile_agent_v1", label: "Compile AgentSpec v1" },
];

function validateThresholds(
  fields: ThresholdFieldSpec[],
  values: Record<string, unknown>
): Record<string, string> {
  const errors: Record<string, string> = {};
  for (const field of fields) {
    if (!field.configurable) continue;
    const val = values[field.key];
    if (field.type === "number" || field.type === "integer") {
      if (val === "" || val === null || val === undefined || typeof val !== "number" || Number.isNaN(val)) {
        errors[field.key] = "Enter a valid numeric value.";
        continue;
      }
      if (field.type === "integer" && !Number.isInteger(val)) {
        errors[field.key] = "Must be a whole integer.";
        continue;
      }
      if (field.minimum !== null && field.minimum !== undefined && val < field.minimum) {
        errors[field.key] = `Must be at least ${field.minimum}.`;
      } else if (field.maximum !== null && field.maximum !== undefined && val > field.maximum) {
        errors[field.key] = `Must be at most ${field.maximum}.`;
      }
    } else if (field.type === "enum" && field.enum_values?.length) {
      if (!field.enum_values.includes(val)) {
        errors[field.key] = "Select one of the allowed values.";
      }
    }
  }
  return errors;
}

function formatThresholdValue(val: unknown): string {
  if (typeof val === "boolean") return val ? "Enabled" : "Disabled";
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(2);
  if (val === null || val === undefined) return "—";
  return String(val);
}

export function BuilderPage() {
  const navigate = useNavigate();
  const {
    domains,
    domainsLoading,
    domainsError,
    refreshDomains,
    selectedDomainId,
    setSelectedDomainId,
    selectedDomain,
    setSelectedAgentId,
    refreshAgents,
    pushToast,
  } = useApp();

  const [builderTab, setBuilderTab] = useState<"custom" | "registered">("custom");

  // Custom / Any-Domain state
  const [customProblem, setCustomProblem] = useState("");
  const [customDomainName, setCustomDomainName] = useState("");
  const [customDesiredOutcomes, setCustomDesiredOutcomes] = useState("");
  const [customConstraints, setCustomConstraints] = useState("");
  const [drafting, setDrafting] = useState(false);
  const [draftError, setDraftError] = useState<string | null>(null);
  const [draftSpec, setDraftSpec] = useState<DraftSpecResponse | null>(null);
  const [customAgentName, setCustomAgentName] = useState("");
  const [customParamValues, setCustomParamValues] = useState<Record<string, unknown>>({});
  const [customParamErrors, setCustomParamErrors] = useState<Record<string, string>>({});
  const [validatedDataset, setValidatedDataset] = useState<DatasetValidationResult | null>(null);
  const [buildingCustom, setBuildingCustom] = useState(false);

  // Registered Reference Domain state (preserved unchanged)
  const [problemDescription, setProblemDescription] = useState("");
  const [agentName, setAgentName] = useState("");
  const [thresholdValues, setThresholdValues] = useState<Record<string, unknown>>({});
  const [thresholdErrors, setThresholdErrors] = useState<Record<string, string>>({});
  const [showThresholds, setShowThresholds] = useState(false);

  const [building, setBuilding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BuildAgentResponse | null>(null);

  // Sync threshold defaults and clear stale compiled spec whenever the selected domain changes
  useEffect(() => {
    setResult(null);
    setError(null);
    if (!selectedDomain) {
      setThresholdValues({});
      setThresholdErrors({});
      return;
    }
    const defaults: Record<string, unknown> = {
      ...(selectedDomain.default_v1_thresholds ?? {}),
    };
    for (const f of selectedDomain.threshold_fields ?? []) {
      if (!(f.key in defaults) && f.default !== undefined) {
        defaults[f.key] = f.default;
      }
    }
    setThresholdValues(defaults);
    setThresholdErrors({});
  }, [selectedDomain]);

  const handleLoadDemo = () => {
    if (!selectedDomain) return;
    setProblemDescription(selectedDomain.demo_prompt);
    setAgentName(`${selectedDomain.name} Agent`);
    setError(null);
  };

  const handleResetThresholds = () => {
    if (!selectedDomain) return;
    setThresholdValues({ ...(selectedDomain.default_v1_thresholds ?? {}) });
    setThresholdErrors({});
  };

  const handleThresholdChange = (key: string, value: unknown) => {
    setThresholdValues((prev) => ({ ...prev, [key]: value }));
    setThresholdErrors((prev) => {
      if (!(key in prev)) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };

  const handleBuild = async () => {
    if (!selectedDomain) {
      setError("Please select a registered domain before building an agent.");
      return;
    }
    if (problemDescription.trim().length < 15) {
      setError("Please describe the domain problem in at least 15 characters.");
      return;
    }

    const fields = selectedDomain.threshold_fields ?? [];
    const tErrors = validateThresholds(fields, thresholdValues);
    if (Object.keys(tErrors).length > 0) {
      setThresholdErrors(tErrors);
      setShowThresholds(true);
      setError("Please fix the highlighted threshold configuration values.");
      return;
    }

    // Only transmit explicit overrides that differ from defaults (backend remains final authority)
    const defaults = selectedDomain.default_v1_thresholds ?? {};
    const overrides: Record<string, unknown> = {};
    for (const f of fields) {
      if (!f.configurable) continue;
      if (thresholdValues[f.key] !== defaults[f.key]) {
        overrides[f.key] = thresholdValues[f.key];
      }
    }

    setBuilding(true);
    setError(null);
    try {
      const built = await api.buildAgent(
        problemDescription.trim(),
        agentName.trim() || undefined,
        selectedDomain.id,
        Object.keys(overrides).length > 0 ? overrides : undefined
      );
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

  const handleDraftCustomSpec = async () => {
    if (customProblem.trim().length < 15) {
      setDraftError("Please describe your problem in at least 15 characters.");
      return;
    }
    setDrafting(true);
    setDraftError(null);
    setDraftSpec(null);
    setValidatedDataset(null);
    setCustomParamErrors({});
    try {
      const drafted = await api.draftCustomSpec({
        problem_description: customProblem.trim(),
        domain_name: customDomainName.trim() || undefined,
        desired_outcomes: customDesiredOutcomes.trim() || undefined,
        constraints: customConstraints.trim() || undefined,
      });
      setDraftSpec(drafted);
      setCustomAgentName(drafted.agent_spec.agent_name);
      const defaults: Record<string, unknown> = {};
      for (const p of drafted.custom_profile.parameters ?? []) {
        defaults[p.key] = p.default;
      }
      setCustomParamValues(defaults);
    } catch (err) {
      setDraftError(err instanceof Error ? err.message : "Failed to generate draft specification.");
    } finally {
      setDrafting(false);
    }
  };

  const handleCustomParamChange = (key: string, value: unknown) => {
    setCustomParamValues((prev) => ({ ...prev, [key]: value }));
    setCustomParamErrors((prev) => {
      if (!(key in prev)) return prev;
      const next = { ...prev };
      delete next[key];
      return next;
    });
  };

  const handleResetCustomParams = () => {
    if (!draftSpec) return;
    const defaults: Record<string, unknown> = {};
    for (const p of draftSpec.custom_profile.parameters ?? []) {
      defaults[p.key] = p.default;
    }
    setCustomParamValues(defaults);
    setCustomParamErrors({});
  };

  const handleBuildCustomAgent = async () => {
    if (!draftSpec) {
      setDraftError("Generate a draft specification first.");
      return;
    }
    if (!validatedDataset || !validatedDataset.execution_ready) {
      setDraftError("A validated, execution-ready dataset is required before building.");
      return;
    }
    const paramFields: ThresholdFieldSpec[] = (draftSpec.custom_profile.parameters ?? []).map((p) => ({
      key: p.key,
      label: p.label,
      description: p.description ?? "",
      type: p.param_type,
      configurable: true,
      default: p.default,
      minimum: p.minimum ?? null,
      maximum: p.maximum ?? null,
      enum_values: p.enum_values ?? null,
    }));
    const pErrors = validateThresholds(paramFields, customParamValues);
    if (Object.keys(pErrors).length > 0) {
      setCustomParamErrors(pErrors);
      setDraftError("Please fix the highlighted parameter values.");
      return;
    }

    const overrides: Record<string, unknown> = {};
    for (const p of draftSpec.custom_profile.parameters ?? []) {
      if (customParamValues[p.key] !== p.default) {
        overrides[p.key] = customParamValues[p.key];
      }
    }

    setBuildingCustom(true);
    setDraftError(null);
    try {
      const built = await api.buildCustomAgent({
        problemDescription: customProblem.trim(),
        agentName: customAgentName.trim() || draftSpec.agent_spec.agent_name,
        agentDomain: draftSpec.agent_spec.domain,
        customProfile: draftSpec.custom_profile,
        datasetBundle: validatedDataset,
        parameterOverrides: overrides,
      });
      setResult(built);
      await refreshAgents();
      setSelectedAgentId(built.agent.id);
      pushToast({
        type: "success",
        title: `Built ${built.agent.name} v1`,
        description: `Compiled ${built.agent_spec.selected_tools.length} allowlisted capability steps with validated dataset.`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to build custom agent.";
      setDraftError(msg);
      pushToast({ type: "error", title: "Custom agent build failed", description: msg });
    } finally {
      setBuildingCustom(false);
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
            Describe any problem in plain English to generate a declarative custom agent using
            reusable allowlisted capabilities, or choose a registered reference domain.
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

      {/* Primary Builder Mode Tabs */}
      <div
        role="tablist"
        aria-label="Builder mode"
        className="flex flex-wrap gap-2 border-b border-slate-800 pb-3"
      >
        <button
          type="button"
          role="tab"
          aria-selected={builderTab === "custom"}
          onClick={() => {
            if (builderTab !== "custom") {
              setBuilderTab("custom");
              setResult(null);
              setError(null);
            }
          }}
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium border transition-colors ${
            builderTab === "custom"
              ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/50"
              : "bg-slate-900/60 text-slate-400 border-slate-800 hover:text-slate-200"
          }`}
        >
          <Sparkles className="w-4 h-4" />
          Create Custom Agent (Any Domain)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={builderTab === "registered"}
          onClick={() => {
            if (builderTab !== "registered") {
              setBuilderTab("registered");
              setResult(null);
              setDraftError(null);
            }
          }}
          className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium border transition-colors ${
            builderTab === "registered"
              ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/50"
              : "bg-slate-900/60 text-slate-400 border-slate-800 hover:text-slate-200"
          }`}
        >
          <Layers className="w-4 h-4" />
          Registered Reference Domains
        </button>
      </div>

      {builderTab === "custom" && (
        <div className="space-y-6">
          <section className="glass-card rounded-2xl p-5 sm:p-6 space-y-4">
            <h2 className="text-sm font-semibold text-slate-100">
              1. Describe Your Problem in Plain English
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input
                type="text"
                aria-label="Optional domain name"
                value={customDomainName}
                onChange={(e) => setCustomDomainName(e.target.value)}
                placeholder="Optional domain name (e.g., Library Inventory)"
                className="w-full rounded-lg bg-slate-950/70 border border-slate-700/80 px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
              />
              <input
                type="text"
                aria-label="Optional desired outcomes"
                value={customDesiredOutcomes}
                onChange={(e) => setCustomDesiredOutcomes(e.target.value)}
                placeholder="Optional desired outcomes"
                className="w-full rounded-lg bg-slate-950/70 border border-slate-700/80 px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
              />
            </div>
            <textarea
              id="custom-problem-input"
              aria-label="Custom problem description"
              rows={4}
              value={customProblem}
              onChange={(e) => setCustomProblem(e.target.value)}
              placeholder="Example: I want an AI agent that helps a college library monitor book availability, identify frequently requested unavailable books, detect inventory discrepancies, and recommend restocking priorities."
              className="w-full rounded-xl bg-slate-950/75 border border-slate-700/80 p-4 text-sm text-slate-100 placeholder:text-slate-500 leading-relaxed focus:outline-none focus:border-cyan-500"
            />
            <input
              type="text"
              aria-label="Optional constraints"
              value={customConstraints}
              onChange={(e) => setCustomConstraints(e.target.value)}
              placeholder="Optional constraints or safety requirements"
              className="w-full rounded-lg bg-slate-950/70 border border-slate-700/80 px-3.5 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
            />

            {draftError && (
              <div
                role="alert"
                className="rounded-lg bg-rose-500/10 border border-rose-500/35 px-4 py-3 text-sm text-rose-200 flex items-start gap-2.5"
              >
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                <span>{draftError}</span>
              </div>
            )}

            <div className="flex justify-end">
              <button
                type="button"
                disabled={drafting}
                onClick={() => void handleDraftCustomSpec()}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-60 text-white font-semibold text-sm transition-all"
              >
                {drafting ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Generating Draft Spec...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Generate Draft Specification
                  </>
                )}
              </button>
            </div>
          </section>

          {draftSpec && (
            <>
              <section className="glass-card rounded-2xl p-5 sm:p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-100">
                    2. Review Draft Specification
                  </h2>
                  {draftSpec.llm_provenance && (
                    <ProvenancePill label="Draft Provider" provenance={draftSpec.llm_provenance} />
                  )}
                </div>
                <CustomSpecReview
                  agentName={customAgentName}
                  onAgentNameChange={setCustomAgentName}
                  domainName={draftSpec.agent_spec.domain}
                  profile={draftSpec.custom_profile}
                  parameterValues={customParamValues}
                  parameterErrors={customParamErrors}
                  onParameterChange={handleCustomParamChange}
                  onResetParameters={handleResetCustomParams}
                />
              </section>

              <section className="glass-card rounded-2xl p-5 sm:p-6 space-y-4">
                <h2 className="text-sm font-semibold text-slate-100">
                  3. Supply Data or Generate Synthetic Test Cases
                </h2>
                <DatasetSourcePanel
                  profile={draftSpec.custom_profile}
                  problemDescription={customProblem}
                  validatedDataset={validatedDataset}
                  onValidatedChange={setValidatedDataset}
                />

                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-2 border-t border-slate-800">
                  <div className="text-xs text-slate-400">
                    {validatedDataset?.execution_ready
                      ? `Ready to build with ${validatedDataset.total_rows} validated case(s).`
                      : "Validate an execution-ready dataset (zero invalid rows) to enable Build."}
                  </div>
                  <button
                    type="button"
                    disabled={buildingCustom || !validatedDataset?.execution_ready}
                    onClick={() => void handleBuildCustomAgent()}
                    className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-400 hover:bg-emerald-300 disabled:opacity-45 disabled:cursor-not-allowed text-slate-950 font-semibold text-sm transition-colors shrink-0"
                  >
                    {buildingCustom ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        Saving Agent v1...
                      </>
                    ) : (
                      <>
                        <Cpu className="w-4 h-4" />
                        Build & Save Agent v1
                      </>
                    )}
                  </button>
                </div>
              </section>
            </>
          )}
        </div>
      )}

      {builderTab === "registered" && (
        <div className="space-y-6">
      {/* Dynamic Domain Selector */}
      <section className="glass-card rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              1. Select Registered Domain
            </h2>
          </div>
          <button
            type="button"
            onClick={() => void refreshDomains()}
            disabled={domainsLoading}
            className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-cyan-300 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${domainsLoading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>

        {domainsLoading && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {[1, 2].map((i) => (
              <div key={i} className="rounded-xl bg-slate-900/60 border border-slate-800 p-4 animate-pulse space-y-2">
                <div className="h-4 w-1/2 bg-slate-800 rounded" />
                <div className="h-3 w-full bg-slate-800/70 rounded" />
                <div className="h-3 w-2/3 bg-slate-800/70 rounded" />
              </div>
            ))}
          </div>
        )}

        {!domainsLoading && domainsError && (
          <div
            role="alert"
            className="rounded-xl bg-rose-500/10 border border-rose-500/35 p-4 text-sm text-rose-200 flex items-start gap-2.5"
          >
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-medium">Unable to load registered domains from the backend.</p>
              <p className="text-xs text-rose-300/90 mt-1">{domainsError}</p>
            </div>
          </div>
        )}

        {!domainsLoading && !domainsError && domains.length === 0 && (
          <div className="rounded-xl bg-slate-900/60 border border-slate-800 p-6 text-center text-sm text-slate-400">
            No domains are currently registered in the backend. Register a domain bundle before
            building an agent.
          </div>
        )}

        {!domainsLoading && !domainsError && domains.length > 0 && (
          <div
            role="radiogroup"
            aria-label="Registered domains"
            className="grid grid-cols-1 md:grid-cols-2 gap-3"
          >
            {domains.map((domain) => {
              const isSelected = domain.id === selectedDomainId;
              return (
                <button
                  key={domain.id}
                  type="button"
                  role="radio"
                  aria-checked={isSelected}
                  onClick={() => {
                    setSelectedDomainId(domain.id);
                    setError(null);
                  }}
                  className={`text-left rounded-xl p-4 border transition-all ${
                    isSelected
                      ? "bg-cyan-500/10 border-cyan-500/60 ring-1 ring-cyan-500/30"
                      : "bg-slate-900/60 border-slate-800 hover:border-slate-600"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold text-white">{domain.name}</div>
                      <div className="text-[11px] font-mono text-cyan-400/90 mt-0.5">
                        {domain.id}
                      </div>
                    </div>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 shrink-0">
                      {domain.tools.length} tools · {domain.dataset_case_count} cases
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-2 leading-relaxed">
                    {domain.description}
                  </p>
                  <div className="flex flex-wrap gap-1.5 mt-3">
                    {domain.capabilities.slice(0, 4).map((cap) => (
                      <span
                        key={cap}
                        className="px-2 py-0.5 rounded text-[10px] bg-slate-950/70 text-slate-300 border border-slate-800"
                      >
                        {cap.replace(/_/g, " ")}
                      </span>
                    ))}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Problem & Threshold Input Card */}
      <section className="glass-card rounded-2xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <label
            htmlFor="domain-problem-input"
            className="text-sm font-semibold text-slate-100"
          >
            2. Natural-Language Domain Problem
          </label>
          <button
            type="button"
            disabled={!selectedDomain}
            onClick={handleLoadDemo}
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-cyan-300 border border-cyan-500/30 transition-colors self-start sm:self-auto"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {selectedDomain
              ? `Load ${selectedDomain.name} Demo Prompt`
              : "Load Domain Demo Prompt"}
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
          <div className="flex items-center justify-end text-xs text-slate-400">
            {selectedDomain ? (
              <span>
                Selected:{" "}
                <strong className="text-cyan-300 font-medium">{selectedDomain.name}</strong>
              </span>
            ) : (
              <span>No domain selected</span>
            )}
          </div>
        </div>

        <textarea
          id="domain-problem-input"
          rows={5}
          value={problemDescription}
          onChange={(e) => setProblemDescription(e.target.value)}
          placeholder="Describe the real-world problem, available data, expected outputs, constraints, and what the agent should avoid..."
          className="w-full rounded-xl bg-slate-950/75 border border-slate-700/80 p-4 text-sm text-slate-100 placeholder:text-slate-500 leading-relaxed focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500/30"
        />

        {/* Optional Dynamic Threshold Configuration */}
        {selectedDomain && (selectedDomain.threshold_fields?.length ?? 0) > 0 && (
          <div className="space-y-3">
            <button
              type="button"
              onClick={() => setShowThresholds((prev) => !prev)}
              className="text-xs font-medium text-cyan-300 hover:text-cyan-200 underline underline-offset-4"
            >
              {showThresholds
                ? "Hide Threshold Configuration"
                : `Customize Domain Thresholds (${selectedDomain.threshold_fields?.length ?? 0} parameters)`}
            </button>
            {showThresholds && (
              <ThresholdControls
                fields={selectedDomain.threshold_fields ?? []}
                values={thresholdValues}
                errors={thresholdErrors}
                onChange={handleThresholdChange}
                onReset={handleResetThresholds}
              />
            )}
          </div>
        )}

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
            disabled={building || !selectedDomain}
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
        </div>
      )}

      {/* Output Section */}
      {builderTab === "registered" && !result && !building && (
        <div className="glass-card-subtle rounded-2xl p-10 text-center">
          <div className="w-12 h-12 rounded-xl bg-slate-800/80 border border-slate-700 mx-auto flex items-center justify-center">
            <FileJson className="w-6 h-6 text-slate-400" />
          </div>
          <h2 className="text-base font-semibold text-slate-200 mt-4">
            No compiled specification yet
          </h2>
          <p className="text-sm text-slate-400 mt-1.5 max-w-md mx-auto">
            Select a registered domain, load its demo prompt (or describe your own problem), and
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
          <BenchmarkDisclosure />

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
                Domain: <span className="text-slate-200">{result.agent_spec.domain}</span>
                {result.agent_spec.domain_id && (
                  <span className="font-mono text-slate-500"> ({result.agent_spec.domain_id})</span>
                )}{" "}
                · {result.llm_mode_notice}
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs font-mono text-slate-300 bg-slate-900/90 px-3 py-2 rounded-lg border border-slate-800 shrink-0">
              <Database className="w-3.5 h-3.5 text-emerald-400" />
              Persisted ID: {result.agent.id.slice(0, 8)}…
            </div>
          </div>

          {result.llm_provenance && (
            <ProvenancePill label="Creation Provider" provenance={result.llm_provenance} />
          )}

          {/* Workflow Pipeline Visual */}
          <section className="glass-card rounded-2xl p-6">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-4">
              Compiled Execution Architecture ({result.agent_spec.workflow_steps.length} steps)
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3">
              {result.agent_spec.workflow_steps.map((step) => (
                <div
                  key={step.step_id}
                  className="rounded-xl bg-slate-900/80 border border-slate-700/80 p-3.5 hover:border-cyan-500/40 transition-colors"
                >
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
              ))}
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Domain Understanding & Dynamic Thresholds */}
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
                  Active V1 Thresholds & Rules
                </h4>
                <div className="grid grid-cols-2 gap-2.5 text-xs font-mono">
                  {Object.entries(result.agent_spec.thresholds ?? {}).map(([key, val]) => (
                    <div
                      key={key}
                      className="rounded-lg bg-slate-900/90 border border-slate-800 p-2.5"
                    >
                      <div className="text-slate-400 font-sans text-[11px] truncate" title={key}>
                        {key.replace(/_/g, " ")}
                      </div>
                      <div className="text-slate-100 font-semibold mt-0.5">
                        {formatThresholdValue(val)}
                      </div>
                    </div>
                  ))}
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
