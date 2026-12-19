import { Fragment, useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  ChevronDown,
  ChevronRight,
  FlaskConical,
  Loader2,
  Play,
  Wrench,
  CheckCircle2,
  XCircle,
  AlertTriangle,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, formatCurrencyINR, formatLatency, formatPercent } from "../lib/api";
import { useApp } from "../context/AppContext";
import { resolveAssessmentStatus } from "../lib/assessmentStatus";
import type { ExecutionRun, ExecutionTrace, TraceFilter } from "../types/api";
import { MetricCard } from "../components/MetricCard";
import { ConfusionMatrix } from "../components/ConfusionMatrix";
import { OutcomeBadge, StatusBadge } from "../components/StatusBadge";
import { AssessmentStatusBadge } from "../components/AssessmentStatusBadge";
import { BenchmarkDisclosure } from "../components/BenchmarkDisclosure";

const FILTERS: { id: TraceFilter; label: string }[] = [
  { id: "all", label: "All Cases" },
  { id: "passed", label: "Passed" },
  { id: "failed", label: "Failed" },
  { id: "fp", label: "False Positives" },
  { id: "fn", label: "False Negatives" },
  { id: "missing_evidence", label: "Missing Evidence" },
];

export function AgentLabPage() {
  const navigate = useNavigate();
  const { domains, selectedAgent, refreshSelectedAgent, pushToast } = useApp();

  const [selectedVersionId, setSelectedVersionId] = useState<string>("");
  const [runs, setRuns] = useState<ExecutionRun[]>([]);
  const [activeRun, setActiveRun] = useState<ExecutionRun | null>(null);
  const [traces, setTraces] = useState<ExecutionTrace[]>([]);
  const [traceFilter, setTraceFilter] = useState<TraceFilter>("all");
  const [expandedCaseId, setExpandedCaseId] = useState<string | null>(null);

  const [running, setRunning] = useState(false);
  const [loadingTraces, setLoadingTraces] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Sync default version selection when agent changes
  useEffect(() => {
    if (!selectedAgent?.versions?.length) {
      setSelectedVersionId("");
      setRuns([]);
      setActiveRun(null);
      setTraces([]);
      return;
    }
    const exists = selectedAgent.versions.some((v) => v.id === selectedVersionId);
    if (!exists) {
      const preferred =
        selectedAgent.active_version_id ??
        selectedAgent.versions[selectedAgent.versions.length - 1].id;
      setSelectedVersionId(preferred);
    }
  }, [selectedAgent, selectedVersionId]);

  const loadRunsForVersion = useCallback(async (agentId: string, versionId: string) => {
    try {
      const list = await api.listRuns(agentId, versionId);
      setRuns(list);
      const latestCompleted = list.find((r) => r.status === "completed") ?? list[0] ?? null;
      setActiveRun(latestCompleted);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load execution runs.");
    }
  }, []);

  useEffect(() => {
    if (
      selectedAgent &&
      selectedVersionId &&
      selectedAgent.versions.some((v) => v.id === selectedVersionId)
    ) {
      void loadRunsForVersion(selectedAgent.id, selectedVersionId);
    }
  }, [selectedAgent, selectedVersionId, loadRunsForVersion]);

  useEffect(() => {
    if (!activeRun) {
      setTraces([]);
      return;
    }
    const runId = activeRun.id;
    let cancelled = false;
    setLoadingTraces(true);
    api
      .getRunTraces(runId, traceFilter)
      .then((data) => {
        if (!cancelled) setTraces(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load execution traces.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingTraces(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeRun, traceFilter]);

  const handleRunBenchmark = async () => {
    if (!selectedAgent || !selectedVersionId) return;
    setRunning(true);
    setError(null);
    try {
      const newRun = await api.runBenchmark(selectedAgent.id, selectedVersionId);
      await refreshSelectedAgent(selectedAgent.id);
      await loadRunsForVersion(selectedAgent.id, selectedVersionId);
      setActiveRun(newRun);
      setTraceFilter("all");
      pushToast({
        type: "success",
        title: `${newRun.dataset_case_count}-case benchmark completed`,
        description: `Precision ${formatPercent(newRun.metrics.precision)}, Recall ${formatPercent(
          newRun.metrics.recall
        )}, F1 ${formatPercent(newRun.metrics.f1_score)}.`,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Benchmark execution failed.";
      setError(msg);
      pushToast({ type: "error", title: "Benchmark failed", description: msg });
    } finally {
      setRunning(false);
    }
  };

  if (!selectedAgent) {
    return (
      <div className="glass-card rounded-2xl p-12 text-center">
        <FlaskConical className="w-10 h-10 text-cyan-400 mx-auto" />
        <h2 className="text-xl font-bold text-white mt-4">No Agent Selected</h2>
        <p className="text-sm text-slate-400 mt-2 max-w-md mx-auto">
          Create your first specialized AI agent in the Builder workspace to run its benchmark
          and inspect execution traces.
        </p>
        <button
          onClick={() => navigate("/builder")}
          className="mt-6 inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition-colors"
        >
          Go to Agent Builder
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>
    );
  }

  const selectedVersion = selectedAgent.versions.find((v) => v.id === selectedVersionId);
  const metrics = activeRun?.metrics;
  const agentDomainMeta = domains.find(
    (d) =>
      d.id === selectedVersion?.agent_spec?.domain_id ||
      d.name.toLowerCase() === selectedAgent.domain.toLowerCase()
  );
  const positiveLabel =
    selectedVersion?.agent_spec?.custom_profile?.positive_label ??
    agentDomainMeta?.label_positive ??
    "Positive";
  const negativeLabel =
    selectedVersion?.agent_spec?.custom_profile?.negative_label ??
    agentDomainMeta?.label_negative ??
    "Negative";
  const displayCaseCount =
    activeRun?.dataset_case_count ??
    agentDomainMeta?.dataset_case_count ??
    (selectedVersion?.agent_spec?.custom_profile ? undefined : undefined);
  const runCaseLabel = displayCaseCount ? `${displayCaseCount}-case` : "configured";

  // Version comparison chart data from real latest completed runs
  const versionComparisonData = selectedAgent.versions
    .filter((v) => v.latest_run?.metrics)
    .map((v) => ({
      version: `v${v.version_number}`,
      Precision: v.latest_run!.metrics.precision !== null ? +(v.latest_run!.metrics.precision * 100).toFixed(1) : 0,
      Recall: v.latest_run!.metrics.recall !== null ? +(v.latest_run!.metrics.recall * 100).toFixed(1) : 0,
      F1: v.latest_run!.metrics.f1_score !== null ? +(v.latest_run!.metrics.f1_score * 100).toFixed(1) : 0,
    }));

  const prData = metrics
    ? [
        {
          name: "Precision",
          value: metrics.precision !== null ? +(metrics.precision * 100).toFixed(1) : 0,
          color: "#22d3ee",
        },
        {
          name: "Recall",
          value: metrics.recall !== null ? +(metrics.recall * 100).toFixed(1) : 0,
          color: "#3b82f6",
        },
        {
          name: "F1 Score",
          value: metrics.f1_score !== null ? +(metrics.f1_score * 100).toFixed(1) : 0,
          color: "#34d399",
        },
        {
          name: "Accuracy",
          value: metrics.accuracy !== null ? +(metrics.accuracy * 100).toFixed(1) : 0,
          color: "#818cf8",
        },
      ]
    : [];

  const criteriaChartData = (metrics?.criterion_breakdown ?? []).map((c) => ({
    name: c.name.length > 22 ? `${c.name.slice(0, 22)}…` : c.name,
    Passed: c.passed,
    Failed: c.failed,
  }));

  const latencyChartData = traces.map((t) => ({
    case_id: t.case_id,
    latency_ms: +t.latency_ms.toFixed(2),
    outcome: t.outcome,
  }));

  return (
    <div className="space-y-6">
      {/* Header & Controls */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-widest text-cyan-400">
            <FlaskConical className="w-3.5 h-3.5" />
            Step 2 of 3 · Execution & Observability
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white mt-1 tracking-tight">
            Agent Lab
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            {selectedAgent.name} · Execute the deterministic {runCaseLabel} benchmark and
            inspect case-level traces.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <label htmlFor="version-selector" className="text-xs text-slate-400">
              Version:
            </label>
            <select
              id="version-selector"
              value={selectedVersionId}
              onChange={(e) => setSelectedVersionId(e.target.value)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-cyan-500"
            >
              {selectedAgent.versions.map((v) => (
                <option key={v.id} value={v.id}>
                  v{v.version_number} — {v.status}
                  {selectedAgent.approved_version_id === v.id ? " (active)" : ""}
                </option>
              ))}
            </select>
          </div>

          {selectedVersion && <StatusBadge status={selectedVersion.status} />}

          <button
            type="button"
            onClick={() => void handleRunBenchmark()}
            disabled={running || !selectedVersionId}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-60 text-white font-semibold text-sm shadow-lg shadow-cyan-950/50 transition-all"
          >
            {running ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Running Benchmark...
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                {displayCaseCount ? `Run ${displayCaseCount}-Case Benchmark` : "Run Benchmark"}
              </>
            )}
          </button>

          {activeRun && (
            <button
              type="button"
              onClick={() => navigate("/evolution")}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-cyan-500/30 text-sm font-medium transition-colors"
            >
              Optimize
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl bg-rose-500/10 border border-rose-500/35 px-4 py-3 text-sm text-rose-200 flex items-start gap-2.5"
        >
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {!activeRun && !running && (
        <div className="glass-card-subtle rounded-2xl p-12 text-center">
          <Play className="w-10 h-10 text-cyan-400/80 mx-auto" />
          <h2 className="text-lg font-semibold text-slate-100 mt-4">
            No benchmark run recorded for v{selectedVersion?.version_number ?? 1}
          </h2>
          <p className="text-sm text-slate-400 mt-1.5 max-w-md mx-auto">
            Click <strong className="text-slate-200">{displayCaseCount ? `Run ${displayCaseCount}-Case Benchmark` : "Run Benchmark"}</strong> to execute all
            allowlisted deterministic steps against the dataset and persist full traces.
          </p>
        </div>
      )}

      {metrics && activeRun && (
        <>
          <BenchmarkDisclosure />

          {/* Dynamic Dataset Provenance, External Integration Disclosure & Split Summary */}
          {(metrics.dataset_fingerprint || metrics.external_integration_disclosure || metrics.split_metrics) && (
            <section className="glass-card rounded-2xl p-4 space-y-3" data-testid="run-provenance-panel">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  {metrics.dataset_source_type && (
                    <span className={`px-2 py-0.5 rounded font-mono text-[10px] border ${
                      metrics.dataset_source_type === "synthetic_generated"
                        ? "bg-amber-500/15 text-amber-200 border-amber-500/40"
                        : "bg-cyan-500/15 text-cyan-200 border-cyan-500/40"
                    }`}>
                      {metrics.dataset_source_type === "synthetic_generated"
                        ? "synthetic_generated"
                        : "user_uploaded"}
                    </span>
                  )}
                  {metrics.dataset_fingerprint?.sha256 && (
                    <span className="px-2 py-0.5 rounded font-mono text-[10px] bg-slate-900 text-slate-300 border border-slate-700">
                      SHA-256: {metrics.dataset_fingerprint.sha256.slice(0, 12)}…
                    </span>
                  )}
                </div>
                {metrics.split_metrics && (
                  <span className="text-[11px] font-mono text-slate-400">
                    tune: {metrics.split_metrics.tune_case_count} · validation:{" "}
                    {metrics.split_metrics.validation_case_count}
                  </span>
                )}
              </div>

              {metrics.external_integration_disclosure && (
                <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-[11px] text-amber-200">
                  {metrics.external_integration_disclosure}
                </div>
              )}

              {metrics.split_metrics && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800 p-3">
                    <div className="text-[10px] uppercase tracking-wider text-cyan-400 font-semibold">
                      Tune Split ({metrics.split_metrics.tune_case_count} cases)
                    </div>
                    {metrics.split_metrics.tune ? (
                      <div className="mt-1 font-mono text-slate-200 flex flex-wrap gap-3">
                        <span>P: {formatPercent(metrics.split_metrics.tune.precision)}</span>
                        <span>R: {formatPercent(metrics.split_metrics.tune.recall)}</span>
                        <span>F1: {formatPercent(metrics.split_metrics.tune.f1_score)}</span>
                      </div>
                    ) : (
                      <div className="mt-1 text-slate-500">No tune cases.</div>
                    )}
                  </div>
                  <div className="rounded-lg bg-slate-900/70 border border-slate-800 p-3">
                    <div className="text-[10px] uppercase tracking-wider text-emerald-400 font-semibold">
                      Held-Out Validation Split ({metrics.split_metrics.validation_case_count} cases)
                    </div>
                    {metrics.split_metrics.validation ? (
                      <div className="mt-1 font-mono text-slate-200 flex flex-wrap gap-3">
                        <span>P: {formatPercent(metrics.split_metrics.validation.precision)}</span>
                        <span>R: {formatPercent(metrics.split_metrics.validation.recall)}</span>
                        <span>F1: {formatPercent(metrics.split_metrics.validation.f1_score)}</span>
                      </div>
                    ) : (
                      <div className="mt-1 text-amber-300/90">
                        {metrics.split_metrics.generalization_disclosure ?? "No held-out validation split."}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </section>
          )}

          {/* Metric Cards */}
          <section className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-3.5">
            <MetricCard
              label="Precision"
              value={formatPercent(metrics.precision)}
              subtext={`TP ${metrics.true_positives} / (${metrics.true_positives}+${metrics.false_positives})`}
              tooltip="TP / (TP + FP): Fraction of predicted positive cases that match ground truth."
              accent="cyan"
            />
            <MetricCard
              label="Recall"
              value={formatPercent(metrics.recall)}
              subtext={`TP ${metrics.true_positives} / (${metrics.true_positives}+${metrics.false_negatives})`}
              tooltip="TP / (TP + FN): Fraction of true positive cases successfully detected."
              accent="blue"
            />
            <MetricCard
              label="F1 Score"
              value={formatPercent(metrics.f1_score)}
              subtext="Harmonic mean"
              tooltip="2 * Precision * Recall / (Precision + Recall)"
              accent="emerald"
            />
            <MetricCard
              label="Eval Score"
              value={formatPercent(metrics.evaluation_score, true)}
              subtext={`${metrics.passed_checks}/${metrics.total_applicable_checks} checks`}
              tooltip="Passed applicable evaluation criteria divided by total applicable checks."
              accent="cyan"
            />
            <MetricCard
              label="Completion"
              value={formatPercent(metrics.task_completion_rate)}
              subtext={`${metrics.completed_cases}/${metrics.total_cases} cases`}
              tooltip="Completed test cases divided by total benchmark cases."
              accent="slate"
            />
            <MetricCard
              label="Avg Latency"
              value={formatLatency(metrics.average_latency_ms)}
              subtext={`Total ${formatLatency(metrics.total_duration_ms)}`}
              tooltip="Measured mean execution time per benchmark case."
              accent="slate"
            />
            <MetricCard
              label="Est. Cost"
              value={formatCurrencyINR(metrics.estimated_cost_inr)}
              subtext={
                metrics.cost_source === "deterministic_tool_only"
                  ? "Tool-only (no LLM)"
                  : "Estimated INR"
              }
              tooltip="Estimated LLM token cost in INR. Deterministic tool-only runs incur ₹0.00."
              accent="emerald"
            />
          </section>

          {/* Charts Row 1 */}
          <section className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="glass-card rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-4">Confusion Matrix</h3>
              <ConfusionMatrix
                tp={metrics.true_positives}
                fp={metrics.false_positives}
                tn={metrics.true_negatives}
                fn={metrics.false_negatives}
              />
              <div className="mt-4 flex items-center justify-between text-xs text-slate-400 border-t border-slate-800 pt-3">
                <span>Missing evidence cases: {metrics.missing_evidence_count}</span>
                <span>Unsupported claims: {metrics.unsupported_claims_count}</span>
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Classification Metrics (%)
              </h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={prData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                    />
                    <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                      {prData.map((entry, idx) => (
                        <Cell key={idx} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Evaluation Criterion Pass/Fail
              </h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={criteriaChartData}
                    layout="vertical"
                    margin={{ top: 4, right: 12, left: 4, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={125}
                      tick={{ fill: "#cbd5e1", fontSize: 10 }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Passed" stackId="a" fill="#10b981" radius={[0, 0, 0, 0]} />
                    <Bar dataKey="Failed" stackId="a" fill="#f43f5e" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Charts Row 2: Latency + Version Comparison */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div className="glass-card rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Per-Case Execution Latency (ms)
              </h3>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={latencyChartData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="case_id" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                    />
                    <Bar dataKey="latency_ms" name="Latency (ms)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Version Performance Comparison (%)
              </h3>
              {versionComparisonData.length < 2 ? (
                <div className="h-52 flex flex-col items-center justify-center text-center text-xs text-slate-400 px-6">
                  <p>
                    Only one tested version exists so far. Run optimization in the{" "}
                    <button
                      onClick={() => navigate("/evolution")}
                      className="text-cyan-400 underline hover:text-cyan-300"
                    >
                      Evolution workspace
                    </button>{" "}
                    to compare v1 vs v2 side by side.
                  </p>
                </div>
              ) : (
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={versionComparisonData}
                      margin={{ top: 8, right: 12, left: -16, bottom: 0 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="version" tick={{ fill: "#e2e8f0", fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          borderRadius: 8,
                          fontSize: 12,
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Precision" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="F1" fill="#34d399" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </section>

          {/* Trace Explorer */}
          <section className="glass-card rounded-2xl overflow-hidden">
            <div className="p-5 border-b border-slate-800 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div>
                <h3 className="text-base font-semibold text-white">Execution Trace Explorer</h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Run ID: <span className="font-mono text-slate-300">{activeRun.id.slice(0, 8)}…</span>{" "}
                  · {runs.length} run(s) stored for v{selectedVersion?.version_number}
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {FILTERS.map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setTraceFilter(f.id)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors border ${
                      traceFilter === f.id
                        ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
                        : "bg-slate-900/70 text-slate-400 border-slate-800 hover:text-slate-200"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            {loadingTraces ? (
              <div className="p-10 text-center text-sm text-slate-400 flex items-center justify-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-cyan-400" />
                Loading persisted traces...
              </div>
            ) : traces.length === 0 ? (
              <div className="p-10 text-center text-sm text-slate-400">
                No execution traces match filter <span className="font-mono">{traceFilter}</span>.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="bg-slate-900/80 text-[11px] uppercase tracking-wider text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-3 px-4 text-left w-10" />
                      <th className="py-3 px-4 text-left">Case ID</th>
                      <th className="py-3 px-4 text-left">Entity</th>
                      <th className="py-3 px-4 text-left">Ground Truth</th>
                      <th className="py-3 px-4 text-left">Prediction</th>
                      <th className="py-3 px-4 text-left">Outcome</th>
                      <th className="py-3 px-4 text-right">Latency</th>
                      <th className="py-3 px-4 text-left">Eval Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {traces.map((trace) => {
                      const isExpanded = expandedCaseId === trace.case_id;
                      const complianceTool = Object.values(trace.tool_outputs ?? {}).find(
                        (out) => typeof out?.compliance_status === "string"
                      );
                      const complianceStatus =
                        typeof complianceTool?.compliance_status === "string"
                          ? complianceTool.compliance_status
                          : null;
                      const resolvedStatus = resolveAssessmentStatus(
                        trace.evidence_report,
                        trace.predicted_label,
                        { positiveLabel, negativeLabel, complianceStatus }
                      );
                      return (
                        <Fragment key={trace.case_id}>
                          <tr
                            onClick={() =>
                              setExpandedCaseId(isExpanded ? null : trace.case_id)
                            }
                            className="hover:bg-slate-800/35 cursor-pointer transition-colors"
                          >
                            <td className="py-3 px-4 text-slate-500">
                              {isExpanded ? (
                                <ChevronDown className="w-4 h-4" />
                              ) : (
                                <ChevronRight className="w-4 h-4" />
                              )}
                            </td>
                            <td className="py-3 px-4 font-mono text-cyan-300 font-medium">
                              {trace.case_id}
                            </td>
                            <td className="py-3 px-4 text-slate-200">
                              {String(
                                trace.input_summary.entity_display_name ??
                                  trace.input_summary.location_name ??
                                  trace.location_id
                              )}
                            </td>
                            <td className="py-3 px-4 font-mono text-xs">
                              {trace.ground_truth ? (
                                <span className="text-rose-300">{positiveLabel}</span>
                              ) : (
                                <span className="text-slate-400">{negativeLabel}</span>
                              )}
                            </td>
                            <td className="py-3 px-4 text-xs">
                              <AssessmentStatusBadge status={resolvedStatus} />
                            </td>
                            <td className="py-3 px-4">
                              <div className="inline-flex flex-col gap-0.5">
                                <span
                                  title={
                                    resolvedStatus.kind === "indeterminate" &&
                                    (trace.outcome === "TN" || trace.outcome === "FN")
                                      ? "Binary benchmark outcome vs ground truth; assessment status is indeterminate due to missing/insufficient evidence."
                                      : undefined
                                  }
                                >
                                  <OutcomeBadge outcome={trace.outcome} />
                                </span>
                                {resolvedStatus.kind === "indeterminate" &&
                                  (trace.outcome === "TN" || trace.outcome === "FN") && (
                                    <span className="text-[10px] text-amber-300/90 leading-tight">
                                      binary label; indeterminate
                                    </span>
                                  )}
                              </div>
                            </td>
                            <td className="py-3 px-4 text-right font-mono text-xs text-slate-300">
                              {formatLatency(trace.latency_ms)}
                            </td>
                            <td className="py-3 px-4">
                              <span className="inline-flex items-center gap-1.5 text-xs">
                                {trace.all_criteria_passed ? (
                                  <>
                                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                                    <span className="text-emerald-300">All passed</span>
                                  </>
                                ) : (
                                  <>
                                    <XCircle className="w-3.5 h-3.5 text-rose-400" />
                                    <span className="text-rose-300">Criteria failed</span>
                                  </>
                                )}
                                {trace.has_missing_evidence && (
                                  <span title="Missing critical telemetry">
                                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
                                  </span>
                                )}
                              </span>
                            </td>
                          </tr>
                          {isExpanded && (
                            <tr key={`${trace.case_id}-detail`} className="bg-slate-950/60">
                              <td colSpan={8} className="p-5">
                                <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                                  {/* Evidence Report */}
                                  <div className="space-y-4">
                                    <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4 space-y-2.5">
                                      <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
                                        Evidence Report Summary
                                      </h4>
                                      <AssessmentStatusBadge status={resolvedStatus} showDetail />
                                      <p className="text-xs text-slate-200 leading-relaxed">
                                        {trace.evidence_report.summary}
                                      </p>
                                      {complianceStatus && (
                                        <div className="rounded-lg bg-slate-950/80 border border-slate-800 px-3 py-2 text-[11px] text-slate-300">
                                          <span className="font-semibold text-slate-200">
                                            Handling / logger compliance:{" "}
                                          </span>
                                          <span className="font-mono text-cyan-300">
                                            {complianceStatus}
                                          </span>
                                          <span className="text-slate-400">
                                            {" "}
                                            — covers handling and logger telemetry rules only, not
                                            overall thermal safety.
                                          </span>
                                        </div>
                                      )}
                                      {trace.missing_data_flags.length > 0 && (
                                        <div className="flex flex-wrap gap-1.5">
                                          {trace.missing_data_flags.map((flag) => (
                                            <span
                                              key={flag}
                                              className="px-2 py-0.5 rounded text-[10px] font-mono bg-amber-500/15 text-amber-300 border border-amber-500/30"
                                            >
                                              missing: {flag}
                                            </span>
                                          ))}
                                        </div>
                                      )}
                                      {trace.evidence_report.regulatory_disclaimer && (
                                        <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-[11px] text-amber-200 leading-relaxed">
                                          {trace.evidence_report.regulatory_disclaimer}
                                        </div>
                                      )}
                                    </div>

                                    {trace.evidence_report.recommended_actions &&
                                      trace.evidence_report.recommended_actions.length > 0 && (
                                        <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
                                          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                                            Recommended Actions
                                          </h4>
                                          <ul className="space-y-1 text-xs text-slate-300 list-disc list-inside">
                                            {trace.evidence_report.recommended_actions.map(
                                              (act, idx) => (
                                                <li key={idx}>{act}</li>
                                              )
                                            )}
                                          </ul>
                                        </div>
                                      )}

                                    {trace.evidence_report.limitations &&
                                      trace.evidence_report.limitations.length > 0 && (
                                        <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
                                          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                                            Limitations
                                          </h4>
                                          <ul className="space-y-1 text-xs text-slate-300 list-disc list-inside">
                                            {trace.evidence_report.limitations.map((lim, idx) => (
                                              <li key={idx}>{lim}</li>
                                            ))}
                                          </ul>
                                        </div>
                                      )}

                                    <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
                                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                                        Cited Evidence References
                                      </h4>
                                      <ul className="space-y-1.5 text-xs">
                                        {(trace.evidence_report.evidence_references ?? []).map(
                                          (ref) => (
                                            <li key={ref.ref_id} className="text-slate-300">
                                              <span className="font-mono text-cyan-400 mr-2">
                                                [{ref.ref_id}]
                                              </span>
                                              {ref.statement}
                                            </li>
                                          )
                                        )}
                                      </ul>
                                    </div>

                                    <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
                                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                                        Alternative Hypotheses
                                      </h4>
                                      <ul className="space-y-1 text-xs text-slate-300 list-disc list-inside">
                                        {(trace.evidence_report.alternative_hypotheses ?? []).map(
                                          (h, idx) => (
                                            <li key={idx}>{h}</li>
                                          )
                                        )}
                                      </ul>
                                    </div>
                                  </div>

                                  {/* Tools & Criterion Results */}
                                  <div className="space-y-4">
                                    <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
                                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2 flex items-center gap-1.5">
                                        <Wrench className="w-3.5 h-3.5 text-cyan-400" />
                                        Tools Invoked ({trace.tools_invoked.length})
                                      </h4>
                                      <div className="flex flex-wrap gap-1.5 mb-3">
                                        {trace.tools_invoked.map((tool) => (
                                          <span
                                            key={tool}
                                            className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-800 text-cyan-300 border border-slate-700"
                                          >
                                            {tool}
                                          </span>
                                        ))}
                                      </div>
                                      <pre className="text-[11px] font-mono text-slate-300 bg-slate-950/90 rounded-lg p-3 overflow-x-auto max-h-48 border border-slate-800">
                                        {JSON.stringify(trace.tool_outputs, null, 2)}
                                      </pre>
                                    </div>

                                    <div className="rounded-xl bg-slate-900/90 border border-slate-800 p-4">
                                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                                        Criterion-Level Results
                                      </h4>
                                      <div className="space-y-2">
                                        {trace.criterion_results.map((cr, idx) => (
                                          <div
                                            key={idx}
                                            className="flex items-start justify-between gap-2 text-xs border-b border-slate-800/60 pb-2 last:border-b-0 last:pb-0"
                                          >
                                            <div>
                                              <div className="font-medium text-slate-200">
                                                {cr.name}
                                              </div>
                                              <div className="text-slate-400 text-[11px] mt-0.5">
                                                {cr.reason}
                                              </div>
                                            </div>
                                            <span
                                              className={`px-2 py-0.5 rounded text-[10px] font-mono shrink-0 border ${
                                                !cr.applicable
                                                  ? "bg-slate-800 text-slate-400 border-slate-700"
                                                  : cr.passed
                                                  ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/30"
                                                  : "bg-rose-500/10 text-rose-300 border-rose-500/30"
                                              }`}
                                            >
                                              {!cr.applicable ? "N/A" : cr.passed ? "PASS" : "FAIL"}
                                            </span>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
