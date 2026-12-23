import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  GitCompareArrows,
  Loader2,
  ShieldCheck,
  Sparkles,
  TrendingDown,
  TrendingUp,
  Minus,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, formatLatency, formatPercent } from "../lib/api";
import { useApp } from "../context/AppContext";
import type {
  AgentDetail,
  ExecutionMetrics,
  FeedbackEvent,
  LLMProvenance,
  MetricDelta,
  OptimizeResponse,
} from "../types/api";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { StatusBadge } from "../components/StatusBadge";
import { ProvenancePill } from "../components/ProvenancePill";
import { BenchmarkDisclosure } from "../components/BenchmarkDisclosure";

const GENERIC_EXAMPLE_FEEDBACK =
  "Reduce false positives. Prioritize precision over recall and require stronger verified evidence before flagging a positive outcome.";

const OPT_STEPS = [
  { id: "load_v1_traces", label: "Load Source Traces" },
  { id: "diagnose_failures", label: "Diagnose Failures" },
  { id: "propose_agent_v2", label: "Generate AgentSpec V2" },
  { id: "run_v2_tests", label: "Run Benchmark & Compare" },
];

type PersistedProposedChanges = FeedbackEvent["proposed_changes"] & {
  optimization_scope?: string | null;
  llm_provenance?: LLMProvenance | null;
  dataset_compatible?: boolean | null;
  dataset_compatibility_detail?: string | null;
  metric_deltas?: MetricDelta[];
  split_deltas?: { tune?: MetricDelta[] | null; validation?: MetricDelta[] | null } | null;
  overfitting_warning?: boolean;
  overfitting_detail?: string | null;
};

function computeHydratedDeltas(
  v1: Record<string, unknown>,
  v2: Record<string, unknown>
): MetricDelta[] {
  const specs: Array<[string, string, boolean, boolean]> = [
    ["precision", "Precision", true, true],
    ["recall", "Recall", true, true],
    ["f1_score", "F1 Score", true, true],
    ["accuracy", "Accuracy", true, true],
    ["evaluation_score", "Evaluation Score", false, true],
    ["task_completion_rate", "Task Completion", true, true],
    ["evidence_completeness_rate", "Evidence Completeness", false, true],
    ["unsupported_claims_count", "Unsupported Claims", false, false],
    ["average_latency_ms", "Avg Latency (ms)", false, false],
  ];
  return specs.map(([key, label, isRatio, higherIsBetter]) => {
    const raw1 = v1[key];
    const raw2 = v2[key];
    const n1 = typeof raw1 === "number" ? raw1 : null;
    const n2 = typeof raw2 === "number" ? raw2 : null;
    const unit = key.includes("latency") ? "ms" : key.includes("count") ? "count" : "%";
    if (n1 === null || n2 === null) {
      return {
        metric: key,
        label,
        v1_value: n1,
        v2_value: n2,
        absolute_change: null,
        percentage_point_change: null,
        unit,
        improved: null,
        note: "Undefined in one or both versions (zero denominator).",
      };
    }
    const absDiff = Number((n2 - n1).toFixed(4));
    const ppDiff = unit === "%" ? Number((isRatio ? absDiff * 100 : absDiff).toFixed(2)) : null;
    const improved = absDiff === 0 ? null : higherIsBetter ? absDiff > 0 : absDiff < 0;
    const note =
      absDiff === 0 ? "No change" : improved ? "Improved" : higherIsBetter ? "Regressed" : "Increased";
    return {
      metric: key,
      label,
      v1_value: n1,
      v2_value: n2,
      absolute_change: absDiff,
      percentage_point_change: ppDiff,
      unit,
      improved,
      note,
    };
  });
}

function hydrateFromLatestFeedbackEvent(
  agent: AgentDetail,
  events: FeedbackEvent[]
): OptimizeResponse | null {
  const latest = events.find((ev) => Boolean(ev.generated_version_id));
  if (!latest || !latest.generated_version_id) return null;
  const sourceVer = agent.versions.find((v) => v.id === latest.source_version_id);
  const genVer = agent.versions.find((v) => v.id === latest.generated_version_id);
  if (!sourceVer?.latest_run?.metrics || !genVer?.latest_run?.metrics) return null;

  const pc = (latest.proposed_changes ?? {}) as PersistedProposedChanges;
  const v1Metrics = sourceVer.latest_run.metrics;
  const v2Metrics = genVer.latest_run.metrics;
  const fp1 = v1Metrics.dataset_fingerprint?.sha256?.trim() || null;
  const fp2 = v2Metrics.dataset_fingerprint?.sha256?.trim() || null;

  let datasetCompatible: boolean | null;
  let datasetCompatDetail: string;
  if (typeof pc.dataset_compatible === "boolean" || pc.dataset_compatible === null) {
    datasetCompatible = pc.dataset_compatible;
    datasetCompatDetail =
      pc.dataset_compatibility_detail ??
      (datasetCompatible === true
        ? "Verified same-dataset comparison."
        : datasetCompatible === false
        ? "Dataset mismatch: same-dataset metric deltas and comparison chart are suppressed."
        : "Dataset compatibility could not be verified because one or both runs lack a canonical SHA-256 dataset fingerprint.");
  } else if (fp1 && fp2) {
    if (fp1 === fp2) {
      datasetCompatible = true;
      datasetCompatDetail = `Verified same-dataset comparison (SHA-256 ${fp1.slice(0, 12)}…).`;
    } else {
      datasetCompatible = false;
      datasetCompatDetail = `Dataset mismatch: v1 fingerprint (${fp1.slice(0, 12)}…) differs from v2 fingerprint (${fp2.slice(0, 12)}…); same-dataset metric deltas and overfitting checks are suppressed.`;
    }
  } else {
    datasetCompatible = null;
    datasetCompatDetail =
      "Dataset compatibility could not be verified because one or both runs lack a canonical SHA-256 dataset fingerprint.";
  }

  const metricDeltas =
    datasetCompatible === true
      ? pc.metric_deltas ??
        computeHydratedDeltas(
          v1Metrics as unknown as Record<string, unknown>,
          v2Metrics as unknown as Record<string, unknown>
        )
      : [];

  const v1Splits = v1Metrics.split_metrics;
  const v2Splits = v2Metrics.split_metrics;
  const splitDeltas =
    datasetCompatible === true
      ? pc.split_deltas ??
        (v1Splits || v2Splits
          ? {
              tune:
                v1Splits?.tune && v2Splits?.tune
                  ? computeHydratedDeltas(
                      v1Splits.tune as unknown as Record<string, unknown>,
                      v2Splits.tune as unknown as Record<string, unknown>
                    )
                  : null,
              validation:
                v1Splits?.validation && v2Splits?.validation
                  ? computeHydratedDeltas(
                      v1Splits.validation as unknown as Record<string, unknown>,
                      v2Splits.validation as unknown as Record<string, unknown>
                    )
                  : null,
            }
          : null)
      : { tune: null, validation: null };

  const hasPersistedContext =
    Boolean(pc.optimization_scope) ||
    typeof pc.dataset_compatible !== "undefined" ||
    Boolean(fp1 || fp2) ||
    Boolean(pc.change_summary || (pc.config_diff && pc.config_diff.length > 0));
  if (!hasPersistedContext) return null;

  return {
    feedback_event_id: latest.id,
    agent_id: agent.id,
    source_version_id: sourceVer.id,
    source_version_number: sourceVer.version_number,
    generated_version_id: genVer.id,
    generated_version_number: genVer.version_number,
    v1_run_id: sourceVer.latest_run.id,
    v2_run_id: genVer.latest_run.id,
    failure_diagnosis: latest.diagnosis,
    v1_config: sourceVer.agent_spec,
    v2_config: genVer.agent_spec,
    config_diff: pc.config_diff ?? [],
    change_summary: pc.change_summary ?? latest.diagnosis?.summary ?? "",
    v1_metrics: v1Metrics as ExecutionMetrics,
    v2_metrics: v2Metrics as ExecutionMetrics,
    metric_deltas: metricDeltas,
    execution_mode: genVer.execution_mode ?? "custom_spec",
    llm_mode_notice: "",
    llm_provenance: pc.llm_provenance ?? genVer.llm_provenance ?? null,
    workflow_steps_executed: [],
    no_change_justified: Boolean(pc.no_change_justified),
    optimization_scope: pc.optimization_scope ?? null,
    split_deltas: splitDeltas,
    overfitting_warning: datasetCompatible === true ? Boolean(pc.overfitting_warning) : false,
    overfitting_detail: pc.overfitting_detail ?? null,
    dataset_compatible: datasetCompatible,
    dataset_compatibility_detail: datasetCompatDetail,
  };
}

export function EvolutionPage() {
  const navigate = useNavigate();
  const { domains, selectedAgent, refreshSelectedAgent, refreshAgents, pushToast } = useApp();

  const [feedback, setFeedback] = useState("");
  const [sourceVersionId, setSourceVersionId] = useState<string>("");
  const [optimizing, setOptimizing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<OptimizeResponse | null>(null);
  const [hydratedResult, setHydratedResult] = useState(false);
  const [history, setHistory] = useState<FeedbackEvent[]>([]);

  const [confirmOpen, setConfirmOpen] = useState(false);
  const [approving, setApproving] = useState(false);

  const selectedAgentId = selectedAgent?.id ?? null;
  const activeAgentIdRef = useRef<string | null>(selectedAgentId);
  activeAgentIdRef.current = selectedAgentId;
  const resultRef = useRef<OptimizeResponse | null>(result);
  resultRef.current = result;
  // Independent request-ownership tokens:
  // - agentSwitchSeqRef increments ONLY when selectedAgentId changes (never on same-agent object refresh)
  // - historySeqRef guards listFeedbackEvents without invalidating optimize/approve
  // - optimizeOpSeqRef / approveOpSeqRef ensure a stale op never clears a newer op's busy state
  const agentSwitchSeqRef = useRef(0);
  const historySeqRef = useRef(0);
  const optimizeOpSeqRef = useRef(0);
  const approveOpSeqRef = useRef(0);

  // Bind any displayed optimization result strictly to the currently selected agent
  const activeResult =
    result && selectedAgentId && result.agent_id === selectedAgentId ? result : null;

  // Reset all agent-scoped state immediately on actual agent switch (handles A->B->A transitions)
  useEffect(() => {
    agentSwitchSeqRef.current += 1;
    historySeqRef.current += 1;
    optimizeOpSeqRef.current += 1;
    approveOpSeqRef.current += 1;
    setResult(null);
    setHydratedResult(false);
    setError(null);
    setConfirmOpen(false);
    setApproving(false);
    setOptimizing(false);
    setHistory([]);
    setFeedback("");
  }, [selectedAgentId]);

  useEffect(() => {
    if (!selectedAgent?.versions?.length) {
      setSourceVersionId("");
      setHistory([]);
      return;
    }
    const testedVersions = selectedAgent.versions.filter((v) => v.latest_run);
    const defaultSource =
      testedVersions[0]?.id ??
      selectedAgent.active_version_id ??
      selectedAgent.versions[0].id;
    setSourceVersionId((prev) =>
      prev && selectedAgent.versions.some((v) => v.id === prev) ? prev : defaultSource
    );

    const switchSeq = agentSwitchSeqRef.current;
    const histSeq = ++historySeqRef.current;
    const reqAgentId = selectedAgent.id;
    api
      .listFeedbackEvents(reqAgentId)
      .then((events) => {
        if (
          agentSwitchSeqRef.current === switchSeq &&
          historySeqRef.current === histSeq &&
          activeAgentIdRef.current === reqAgentId
        ) {
          setHistory(events);
          if (!resultRef.current || resultRef.current.agent_id !== reqAgentId) {
            const hydrated = hydrateFromLatestFeedbackEvent(selectedAgent, events);
            if (hydrated) {
              setResult(hydrated);
              setHydratedResult(true);
            }
          }
        }
      })
      .catch(() => {
        if (
          agentSwitchSeqRef.current === switchSeq &&
          historySeqRef.current === histSeq &&
          activeAgentIdRef.current === reqAgentId
        ) {
          setHistory([]);
        }
      });
  }, [selectedAgent]);

  const sourceVersion = selectedAgent?.versions.find((v) => v.id === sourceVersionId);
  const agentDomainMeta = selectedAgent
    ? domains.find(
        (d) =>
          d.id === sourceVersion?.agent_spec?.domain_id ||
          d.name.toLowerCase() === selectedAgent.domain.toLowerCase()
      )
    : undefined;
  const isCustomSpec = sourceVersion?.agent_spec?.spec_mode === "custom_spec";
  const exampleFeedback = isCustomSpec
    ? GENERIC_EXAMPLE_FEEDBACK
    : agentDomainMeta?.example_feedback?.trim() || GENERIC_EXAMPLE_FEEDBACK;

  const handleLoadExample = () => {
    setFeedback(exampleFeedback);
    setError(null);
  };

  const handleOptimize = async () => {
    if (!selectedAgent) return;
    if (feedback.trim().length < 5) {
      setError("Please enter natural-language feedback describing how to improve the agent.");
      return;
    }
    const targetAgentId = selectedAgent.id;
    const switchSeq = agentSwitchSeqRef.current;
    const opSeq = ++optimizeOpSeqRef.current;
    setOptimizing(true);
    setError(null);
    setConfirmOpen(false);
    try {
      const opt = await api.optimizeAgent(
        targetAgentId,
        feedback.trim(),
        sourceVersionId || undefined
      );
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        optimizeOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      if (opt.agent_id !== targetAgentId) {
        setError("Optimization response did not match the selected agent.");
        return;
      }
      setResult(opt);
      setHydratedResult(false);
      await refreshSelectedAgent(targetAgentId);
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        optimizeOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      await refreshAgents();
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        optimizeOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      const histSeq = ++historySeqRef.current;
      const updatedHistory = await api.listFeedbackEvents(targetAgentId);
      if (
        agentSwitchSeqRef.current === switchSeq &&
        historySeqRef.current === histSeq &&
        activeAgentIdRef.current === targetAgentId
      ) {
        setHistory(updatedHistory);
      }
      if (
        agentSwitchSeqRef.current === switchSeq &&
        optimizeOpSeqRef.current === opSeq &&
        activeAgentIdRef.current === targetAgentId
      ) {
        pushToast({
          type: "success",
          title: `Generated & tested v${opt.generated_version_number}`,
          description: opt.no_change_justified
            ? "No parameter changes were strictly justified by the diagnosis."
            : `${opt.config_diff.length} configuration field(s) updated and benchmarked.`,
        });
      }
    } catch (err) {
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        optimizeOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      const msg = err instanceof Error ? err.message : "Optimization workflow failed.";
      setError(msg);
      pushToast({ type: "error", title: "Optimization failed", description: msg });
    } finally {
      if (
        agentSwitchSeqRef.current === switchSeq &&
        optimizeOpSeqRef.current === opSeq &&
        activeAgentIdRef.current === targetAgentId
      ) {
        setOptimizing(false);
      }
    }
  };

  const handleApprove = async () => {
    if (!selectedAgent || !activeResult) return;
    if (activeResult.agent_id !== selectedAgent.id) {
      setConfirmOpen(false);
      setError("Approval aborted because the displayed result does not belong to the selected agent.");
      return;
    }
    const targetAgentId = selectedAgent.id;
    const targetVersionId = activeResult.generated_version_id;
    const switchSeq = agentSwitchSeqRef.current;
    const opSeq = ++approveOpSeqRef.current;
    setApproving(true);
    try {
      const approval = await api.approveVersion(targetAgentId, targetVersionId);
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        approveOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      await refreshSelectedAgent(targetAgentId);
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        approveOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      await refreshAgents();
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        approveOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      setConfirmOpen(false);
      pushToast({
        type: "success",
        title: `Approved v${approval.approved_version_number}`,
        description: approval.message,
      });
    } catch (err) {
      if (
        agentSwitchSeqRef.current !== switchSeq ||
        approveOpSeqRef.current !== opSeq ||
        activeAgentIdRef.current !== targetAgentId
      ) {
        return;
      }
      const msg = err instanceof Error ? err.message : "Version approval failed.";
      setError(msg);
      pushToast({ type: "error", title: "Approval failed", description: msg });
    } finally {
      if (
        agentSwitchSeqRef.current === switchSeq &&
        approveOpSeqRef.current === opSeq &&
        activeAgentIdRef.current === targetAgentId
      ) {
        setApproving(false);
      }
    }
  };

  if (!selectedAgent) {
    return (
      <div className="glass-card rounded-2xl p-12 text-center">
        <GitCompareArrows className="w-10 h-10 text-cyan-400 mx-auto" />
        <h2 className="text-xl font-bold text-white mt-4">No Agent Selected</h2>
        <p className="text-sm text-slate-400 mt-2 max-w-md mx-auto">
          Build an agent and run its baseline benchmark in Agent Lab before optimizing it.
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

  const generatedVersion = activeResult
    ? selectedAgent.versions.find((v) => v.id === activeResult.generated_version_id)
    : null;
  const isGeneratedApproved =
    generatedVersion?.status === "approved" ||
    Boolean(activeResult && selectedAgent.approved_version_id === activeResult.generated_version_id);

  const suppressHydratedComparison =
    Boolean(activeResult) &&
    (activeResult?.dataset_compatible === false ||
      (hydratedResult && activeResult?.dataset_compatible === null));

  const comparisonChartData =
    activeResult && !suppressHydratedComparison
      ? [
        {
          metric: "Precision",
          [`v${activeResult.source_version_number}`]:
            activeResult.v1_metrics.precision !== null
              ? +(activeResult.v1_metrics.precision * 100).toFixed(1)
              : 0,
          [`v${activeResult.generated_version_number}`]:
            activeResult.v2_metrics.precision !== null
              ? +(activeResult.v2_metrics.precision * 100).toFixed(1)
              : 0,
        },
        {
          metric: "Recall",
          [`v${activeResult.source_version_number}`]:
            activeResult.v1_metrics.recall !== null ? +(activeResult.v1_metrics.recall * 100).toFixed(1) : 0,
          [`v${activeResult.generated_version_number}`]:
            activeResult.v2_metrics.recall !== null ? +(activeResult.v2_metrics.recall * 100).toFixed(1) : 0,
        },
        {
          metric: "F1 Score",
          [`v${activeResult.source_version_number}`]:
            activeResult.v1_metrics.f1_score !== null
              ? +(activeResult.v1_metrics.f1_score * 100).toFixed(1)
              : 0,
          [`v${activeResult.generated_version_number}`]:
            activeResult.v2_metrics.f1_score !== null
              ? +(activeResult.v2_metrics.f1_score * 100).toFixed(1)
              : 0,
        },
        {
          metric: "Eval Score",
          [`v${activeResult.source_version_number}`]:
            activeResult.v1_metrics.evaluation_score !== null
              ? +activeResult.v1_metrics.evaluation_score.toFixed(1)
              : 0,
          [`v${activeResult.generated_version_number}`]:
            activeResult.v2_metrics.evaluation_score !== null
              ? +activeResult.v2_metrics.evaluation_score.toFixed(1)
              : 0,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-widest text-cyan-400">
            <GitCompareArrows className="w-3.5 h-3.5" />
            Step 3 of 3 · Feedback, Diagnosis & Optimization
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold text-white mt-1 tracking-tight">
            Agent Evolution
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            {selectedAgent.name} · Turn real execution failures and domain feedback into a
            measured, versioned improvement.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="source-version-select" className="text-xs text-slate-400">
            Optimize from:
          </label>
          <select
            id="source-version-select"
            value={sourceVersionId}
            onChange={(e) => setSourceVersionId(e.target.value)}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-cyan-500"
          >
            {selectedAgent.versions.map((v) => (
              <option key={v.id} value={v.id}>
                v{v.version_number} ({v.latest_run ? "benchmarked" : "no run yet"})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Single benchmark disclosure shown whenever synthetic metrics are visible */}
      {(sourceVersion?.latest_run || activeResult) && <BenchmarkDisclosure />}

      {/* Source Version Baseline Summary */}
      {sourceVersion && (
        <section className="glass-card rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="text-sm font-semibold text-white">
                Source Baseline: v{sourceVersion.version_number}
              </span>
              <StatusBadge status={sourceVersion.status} />
            </div>
            {sourceVersion.latest_run ? (
              <div className="flex flex-wrap items-center gap-4 mt-2 text-xs font-mono text-slate-300">
                <span>
                  Precision:{" "}
                  <strong className="text-cyan-300">
                    {formatPercent(sourceVersion.latest_run.metrics.precision)}
                  </strong>
                </span>
                <span>
                  Recall:{" "}
                  <strong className="text-blue-300">
                    {formatPercent(sourceVersion.latest_run.metrics.recall)}
                  </strong>
                </span>
                <span>
                  F1:{" "}
                  <strong className="text-emerald-300">
                    {formatPercent(sourceVersion.latest_run.metrics.f1_score)}
                  </strong>
                </span>
                <span>
                  FP:{" "}
                  <strong className="text-rose-300">
                    {sourceVersion.latest_run.metrics.false_positives}
                  </strong>
                </span>
                <span>
                  FN:{" "}
                  <strong className="text-amber-300">
                    {sourceVersion.latest_run.metrics.false_negatives}
                  </strong>
                </span>
              </div>
            ) : (
              <p className="text-xs text-amber-300 mt-1.5">
                This version has no benchmark run yet. Run the benchmark in Agent Lab
                before optimizing.
              </p>
            )}
          </div>
          {!sourceVersion.latest_run && (
            <button
              onClick={() => navigate("/agent-lab")}
              className="px-3.5 py-2 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/35 text-amber-200 text-xs font-medium shrink-0"
            >
              Run Baseline in Agent Lab
            </button>
          )}
        </section>
      )}

      {/* Feedback Input Card */}
      <section className="glass-card rounded-2xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <label htmlFor="optimization-feedback" className="text-sm font-semibold text-white">
            Natural-Language Feedback for Master Agent
          </label>
          <button
            type="button"
            onClick={handleLoadExample}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-cyan-500/30 transition-colors self-start sm:self-auto"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {isCustomSpec ? "Load Example Feedback" : "Load Precision Feedback Example"}
          </button>
        </div>

        <textarea
          id="optimization-feedback"
          rows={3}
          value={feedback}
          onChange={(e) => setFeedback(e.target.value)}
          placeholder={`Example: ${exampleFeedback}`}
          className="w-full rounded-xl bg-slate-950/75 border border-slate-700/80 p-4 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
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
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {OPT_STEPS.map((st, idx) => {
              const done = activeResult?.workflow_steps_executed?.includes(st.id);
              return (
                <div key={st.id} className="flex items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border ${
                      done
                        ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                        : optimizing
                        ? "bg-cyan-500/10 border-cyan-500/30 text-cyan-300"
                        : "bg-slate-900 border-slate-800 text-slate-500"
                    }`}
                  >
                    {done && <CheckCircle2 className="w-3 h-3" />}
                    {st.label}
                  </span>
                  {idx < OPT_STEPS.length - 1 && <span className="text-slate-600">→</span>}
                </div>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => void handleOptimize()}
            disabled={optimizing || !sourceVersion?.latest_run}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-50 text-white font-semibold text-sm shadow-lg shadow-cyan-950/50 transition-all shrink-0"
          >
            {optimizing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Diagnosing & Testing V2...
              </>
            ) : (
              <>
                <GitCompareArrows className="w-4 h-4" />
                Generate & Test V{(sourceVersion?.version_number ?? 1) + 1}
              </>
            )}
          </button>
        </div>
      </section>

      {/* Optimization Results */}
      {activeResult && (
        <div className="space-y-6">
          {/* Approval Action Bar */}
          <div className="glass-card rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 border-l-4 border-l-emerald-400">
            <div>
              <div className="flex flex-wrap items-center gap-2.5">
                <h2 className="text-lg font-bold text-white">
                  v{activeResult.source_version_number} → v{activeResult.generated_version_number} Comparison
                </h2>
                <StatusBadge
                  status={isGeneratedApproved ? "approved" : generatedVersion?.status ?? "tested"}
                />
                {activeResult.no_change_justified && (
                  <span className="px-2 py-0.5 rounded text-xs bg-amber-500/10 text-amber-300 border border-amber-500/30">
                    No change justified
                  </span>
                )}
                {activeResult.optimization_scope && (
                  <span
                    data-testid="optimization-scope-badge"
                    className={`px-2 py-0.5 rounded text-xs font-mono border ${
                      activeResult.optimization_scope === "blind_tune_only"
                        ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/35"
                        : "bg-amber-500/10 text-amber-300 border-amber-500/35"
                    }`}
                  >
                    {activeResult.optimization_scope}
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-400 mt-1 leading-relaxed max-w-3xl">
                {activeResult.change_summary}
              </p>
            </div>
            <button
              type="button"
              disabled={Boolean(isGeneratedApproved)}
              onClick={() => setConfirmOpen(true)}
              className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-400 hover:bg-emerald-300 disabled:bg-emerald-500/20 disabled:text-emerald-300 disabled:border disabled:border-emerald-500/40 text-slate-950 font-semibold text-sm transition-colors shrink-0"
            >
              <ShieldCheck className="w-4 h-4" />
              {isGeneratedApproved
                ? `v${activeResult.generated_version_number} Approved as Active`
                : `Approve V${activeResult.generated_version_number} as Active Version`}
            </button>
          </div>

          {activeResult.dataset_compatible === false && (
            <div
              role="alert"
              data-testid="dataset-incompatible-banner"
              className="rounded-xl bg-rose-500/15 border border-rose-500/45 px-4 py-3 text-xs text-rose-100 space-y-1"
            >
              <div className="font-semibold text-rose-200">
                Dataset Compatibility Mismatch — Deltas Suppressed
              </div>
              <p className="leading-relaxed">
                {activeResult.dataset_compatibility_detail ??
                  "Source and generated versions were evaluated on different dataset fingerprints; same-dataset deltas are suppressed."}
              </p>
            </div>
          )}

          {activeResult.dataset_compatible === null && activeResult.dataset_compatibility_detail && (
            <div
              role="note"
              data-testid="dataset-compat-unverified"
              className="rounded-xl bg-amber-500/10 border border-amber-500/35 px-4 py-2.5 text-xs text-amber-100"
            >
              {activeResult.dataset_compatibility_detail}
            </div>
          )}

          {activeResult.overfitting_warning && (
            <div
              role="alert"
              data-testid="overfitting-warning-banner"
              className="rounded-xl bg-rose-500/15 border border-rose-500/45 px-4 py-3 text-xs text-rose-100 space-y-1"
            >
              <div className="font-semibold text-rose-200">
                Overfitting Warning — Held-Out Validation Regressed
              </div>
              <p className="leading-relaxed">
                {activeResult.overfitting_detail ??
                  "Tune-split metrics improved while held-out validation metrics regressed."}
              </p>
            </div>
          )}

          {activeResult.split_deltas && (activeResult.split_deltas.tune || activeResult.split_deltas.validation) && (
            <section className="grid grid-cols-1 md:grid-cols-2 gap-4" data-testid="split-deltas-section">
              {(["tune", "validation"] as const).map((splitKey) => {
                const list = activeResult.split_deltas?.[splitKey];
                if (!list) return null;
                return (
                  <div key={splitKey} className="glass-card rounded-2xl p-4 space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      {splitKey === "tune" ? "Tune Split Deltas" : "Held-Out Validation Deltas"}
                    </h3>
                    <div className="space-y-1 font-mono text-xs">
                      {list
                        .filter((d) => ["precision", "recall", "f1_score", "accuracy"].includes(d.metric))
                        .map((d) => (
                          <div key={d.metric} className="flex items-center justify-between text-slate-300">
                            <span className="font-sans">{d.label}</span>
                            <span>
                              {d.v1_value === null ? "N/A" : `${(d.v1_value * 100).toFixed(1)}%`} →{" "}
                              {d.v2_value === null ? "N/A" : `${(d.v2_value * 100).toFixed(1)}%`}
                            </span>
                          </div>
                        ))}
                    </div>
                  </div>
                );
              })}
            </section>
          )}

          {activeResult.llm_provenance && (
            <ProvenancePill label="Optimization Provider" provenance={activeResult.llm_provenance} />
          )}

          {/* Performance Comparison */}
          {suppressHydratedComparison ? (
            <section
              data-testid="metric-comparison-suppressed"
              className={`glass-card rounded-2xl p-6 space-y-2 border ${
                activeResult.dataset_compatible === false
                  ? "border-rose-500/35 bg-rose-500/5"
                  : "border-amber-500/35 bg-amber-500/5"
              }`}
            >
              <h3
                className={`text-sm font-semibold flex items-center gap-2 ${
                  activeResult.dataset_compatible === false ? "text-rose-200" : "text-amber-200"
                }`}
              >
                <AlertCircle
                  className={`w-4 h-4 shrink-0 ${
                    activeResult.dataset_compatible === false ? "text-rose-400" : "text-amber-400"
                  }`}
                />
                {activeResult.dataset_compatible === false
                  ? "Comparison Suppressed"
                  : "Comparison Chart Suppressed — Unverified Compatibility"}
              </h3>
              <p
                className={`text-xs leading-relaxed ${
                  activeResult.dataset_compatible === false
                    ? "text-rose-100/90"
                    : "text-amber-100/90"
                }`}
              >
                {activeResult.dataset_compatible === false
                  ? "Metric comparison and chart are suppressed because V1 and V2 were evaluated on different dataset fingerprints. Their results cannot be compared reliably."
                  : "Metric comparison and chart are suppressed for this persisted history entry because dataset compatibility could not be verified (missing canonical SHA-256 fingerprint in one or both runs)."}
              </p>
            </section>
          ) : (
            <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="glass-card rounded-2xl p-5">
                <h3 className="text-sm font-semibold text-slate-200 mb-3">
                  Genuine Metric Comparison
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead className="text-[10px] uppercase tracking-wider text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2 text-left">Metric</th>
                        <th className="py-2 text-right">v{activeResult.source_version_number}</th>
                        <th className="py-2 text-right">v{activeResult.generated_version_number}</th>
                        <th className="py-2 text-right">Delta</th>
                        <th className="py-2 text-left pl-3">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {activeResult.metric_deltas.map((d) => {
                        const fmt = (val: number | null) => {
                          if (val === null || val === undefined) return "N/A";
                          if (d.metric === "average_latency_ms") return formatLatency(val);
                          if (d.metric === "unsupported_claims_count") return String(val);
                          if (d.metric === "evaluation_score" || d.metric === "evidence_completeness_rate")
                            return `${val.toFixed(1)}%`;
                          return `${(val * 100).toFixed(1)}%`;
                        };
                        const deltaText =
                          d.percentage_point_change !== null
                            ? `${d.percentage_point_change > 0 ? "+" : ""}${d.percentage_point_change.toFixed(1)} pp`
                            : d.absolute_change !== null
                            ? `${d.absolute_change > 0 ? "+" : ""}${d.absolute_change.toFixed(2)}`
                            : "—";
                        return (
                          <tr key={d.metric}>
                            <td className="py-2.5 text-slate-200 font-sans font-medium">
                              {d.label}
                            </td>
                            <td className="py-2.5 text-right text-slate-400">{fmt(d.v1_value)}</td>
                            <td className="py-2.5 text-right text-white font-semibold">
                              {fmt(d.v2_value)}
                            </td>
                            <td className="py-2.5 text-right">{deltaText}</td>
                            <td className="py-2.5 pl-3">
                              {d.improved === true ? (
                                <span className="inline-flex items-center gap-1 text-emerald-300">
                                  <TrendingUp className="w-3.5 h-3.5" />
                                  {d.note}
                                </span>
                              ) : d.improved === false ? (
                                <span className="inline-flex items-center gap-1 text-rose-300">
                                  <TrendingDown className="w-3.5 h-3.5" />
                                  {d.note}
                                </span>
                              ) : (
                                <span className="inline-flex items-center gap-1 text-slate-400">
                                  <Minus className="w-3 h-3" />
                                  {d.note}
                                </span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="glass-card rounded-2xl p-5">
                <h3 className="text-sm font-semibold text-slate-200 mb-3">
                  v{activeResult.source_version_number} vs v{activeResult.generated_version_number} Chart (%)
                </h3>
                <div className="h-64 w-full min-w-0">
                  <ResponsiveContainer width="100%" height={256} minWidth={0}>
                    <BarChart data={comparisonChartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="metric" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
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
                      <Bar
                        dataKey={`v${activeResult.source_version_number}`}
                        fill="#64748b"
                        radius={[4, 4, 0, 0]}
                        isAnimationActive={false}
                      />
                      <Bar
                        dataKey={`v${activeResult.generated_version_number}`}
                        fill="#22d3ee"
                        radius={[4, 4, 0, 0]}
                        isAnimationActive={false}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </section>
          )}

          {/* Diagnosis & Diff */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Failure Diagnosis */}
            <div className="glass-card rounded-2xl p-6 space-y-4">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                Failure Diagnosis
              </h3>
              <p className="text-sm text-slate-200 leading-relaxed">
                {activeResult.failure_diagnosis.summary}
              </p>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-lg bg-rose-500/10 border border-rose-500/25 p-3">
                  <div className="text-rose-300 font-semibold">
                    False Positives ({activeResult.failure_diagnosis.false_positive_cases.length})
                  </div>
                  <div className="font-mono text-rose-200 mt-1">
                    {activeResult.failure_diagnosis.false_positive_cases.join(", ") || "None"}
                  </div>
                </div>
                <div className="rounded-lg bg-amber-500/10 border border-amber-500/25 p-3">
                  <div className="text-amber-300 font-semibold">
                    False Negatives ({activeResult.failure_diagnosis.false_negative_cases.length})
                  </div>
                  <div className="font-mono text-amber-200 mt-1">
                    {activeResult.failure_diagnosis.false_negative_cases.join(", ") || "None"}
                  </div>
                </div>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-cyan-400 mb-2">
                  Root-Cause Analysis
                </h4>
                <ul className="space-y-1.5 text-xs text-slate-300 list-disc list-inside">
                  {activeResult.failure_diagnosis.root_causes.map((rc, i) => (
                    <li key={i}>{rc}</li>
                  ))}
                </ul>
              </div>

              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-400 mb-2">
                  Documented Trade-offs
                </h4>
                <ul className="space-y-1.5 text-xs text-slate-300 list-disc list-inside">
                  {activeResult.failure_diagnosis.trade_offs.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ul>
              </div>
            </div>

            {/* Side-by-Side Config Diff */}
            <div className="glass-card rounded-2xl p-6 space-y-4">
              <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
                Configuration Diff ({activeResult.config_diff.length} changes)
              </h3>
              {activeResult.config_diff.length === 0 ? (
                <p className="text-sm text-slate-400">
                  No configuration differences between v{activeResult.source_version_number} and v
                  {activeResult.generated_version_number}.
                </p>
              ) : (
                <div className="space-y-3 max-h-[440px] overflow-y-auto pr-1">
                  {activeResult.config_diff.map((entry, idx) => (
                    <div
                      key={idx}
                      className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2 mb-2">
                        <span className="font-mono text-cyan-300 font-semibold">
                          {entry.field_path}
                        </span>
                        <span className="px-2 py-0.5 rounded text-[10px] uppercase bg-slate-800 text-slate-300 border border-slate-700">
                          {entry.category}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                        <div className="rounded bg-rose-500/10 border border-rose-500/20 p-2 text-rose-200 break-words">
                          <div className="text-[10px] text-rose-400 mb-0.5">
                            v{activeResult.source_version_number}
                          </div>
                          {typeof entry.v1_value === "object"
                            ? JSON.stringify(entry.v1_value)
                            : String(entry.v1_value)}
                        </div>
                        <div className="rounded bg-emerald-500/10 border border-emerald-500/20 p-2 text-emerald-200 break-words">
                          <div className="text-[10px] text-emerald-400 mb-0.5">
                            v{activeResult.generated_version_number}
                          </div>
                          {typeof entry.v2_value === "object"
                            ? JSON.stringify(entry.v2_value)
                            : String(entry.v2_value)}
                        </div>
                      </div>
                      <p className="text-slate-400 mt-2 leading-relaxed">{entry.rationale}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>
        </div>
      )}

      {/* Feedback History */}
      {history.length > 0 && (
        <section className="glass-card rounded-2xl p-6">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-400 mb-3">
            Persisted Feedback History ({history.length})
          </h3>
          <div className="space-y-2.5">
            {history.map((ev) => (
              <div
                key={ev.id}
                className="rounded-xl bg-slate-900/65 border border-slate-800 p-3.5 text-xs"
              >
                <div className="text-slate-200 font-medium">“{ev.feedback_text}”</div>
                <div className="text-slate-400 mt-1">
                  {ev.proposed_changes.change_summary || ev.diagnosis.summary}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <ConfirmDialog
        open={confirmOpen && Boolean(activeResult)}
        title={`Approve Version v${activeResult?.generated_version_number ?? ""}?`}
        description={`This will transactionally set v${
          activeResult?.generated_version_number ?? ""
        } as the active approved version for ${
          selectedAgent.name
        }. Historical versions and execution runs remain preserved.`}
        confirmLabel={`Approve v${activeResult?.generated_version_number ?? ""}`}
        loading={approving}
        onConfirm={() => void handleApprove()}
        onCancel={() => setConfirmOpen(false)}
      />
    </div>
  );
}
