import type {
  AgentDetail,
  AgentSummary,
  AgentVersion,
  ApproveVersionResponse,
  BuildAgentResponse,
  CustomSpecProfile,
  DatasetValidationResult,
  DomainsResponse,
  DraftSpecRequest,
  DraftSpecResponse,
  ExecutionRun,
  ExecutionTrace,
  FeedbackEvent,
  GenerateDatasetRequest,
  HealthStatus,
  OptimizeResponse,
  TraceFilter,
  ValidateDatasetRequest,
} from "../types/api";

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    throw new ApiError(
      0,
      `Unable to reach D2A backend at ${API_BASE}. Ensure FastAPI is running. (${
        err instanceof Error ? err.message : "Network error"
      })`
    );
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status}: ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      if (typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (payload.detail) {
        detail = JSON.stringify(payload.detail);
      }
    } catch {
      // Keep default detail
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export const api = {
  getHealth: () => request<HealthStatus>("/health"),

  listDomains: () => request<DomainsResponse>("/domains"),

  listAgents: () => request<AgentSummary[]>("/agents"),

  getAgent: (agentId: string) => request<AgentDetail>(`/agents/${agentId}`),

  buildAgent: (
    problemDescription: string,
    agentName?: string,
    domainId?: string,
    thresholds?: Record<string, unknown>
  ) =>
    request<BuildAgentResponse>("/agents/build", {
      method: "POST",
      body: JSON.stringify({
        problem_description: problemDescription,
        agent_name: agentName?.trim() || undefined,
        domain_id: domainId?.trim() || undefined,
        thresholds: thresholds && Object.keys(thresholds).length > 0 ? thresholds : undefined,
      }),
    }),

  draftCustomSpec: (payload: DraftSpecRequest) =>
    request<DraftSpecResponse>("/custom-agents/draft-spec", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  validateCustomDataset: (payload: ValidateDatasetRequest) =>
    request<DatasetValidationResult>("/custom-agents/validate-dataset", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  generateCustomDataset: (payload: GenerateDatasetRequest) =>
    request<DatasetValidationResult>("/custom-agents/generate-dataset", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  buildCustomAgent: (payload: {
    problemDescription: string;
    agentName?: string;
    agentDomain?: string;
    customProfile: CustomSpecProfile;
    datasetBundle: DatasetValidationResult;
    parameterOverrides?: Record<string, unknown>;
  }) =>
    request<BuildAgentResponse>("/agents/build", {
      method: "POST",
      body: JSON.stringify({
        problem_description: payload.problemDescription,
        agent_name: payload.agentName?.trim() || undefined,
        agent_domain: payload.agentDomain?.trim() || undefined,
        spec_mode: "custom_spec",
        custom_profile: payload.customProfile,
        dataset_bundle: payload.datasetBundle,
        parameter_overrides:
          payload.parameterOverrides && Object.keys(payload.parameterOverrides).length > 0
            ? payload.parameterOverrides
            : undefined,
      }),
    }),

  listVersions: (agentId: string) =>
    request<AgentVersion[]>(`/agents/${agentId}/versions`),

  getVersion: (agentId: string, versionId: string) =>
    request<AgentVersion>(`/agents/${agentId}/versions/${versionId}`),

  runBenchmark: (agentId: string, versionId: string) =>
    request<ExecutionRun>(`/agents/${agentId}/versions/${versionId}/run-tests`, {
      method: "POST",
      body: JSON.stringify({ run_type: "benchmark" }),
    }),

  listRuns: (agentId: string, versionId: string) =>
    request<ExecutionRun[]>(`/agents/${agentId}/versions/${versionId}/runs`),

  getRun: (runId: string) => request<ExecutionRun>(`/runs/${runId}`),

  getRunTraces: (runId: string, filter: TraceFilter = "all") =>
    request<ExecutionTrace[]>(
      `/runs/${runId}/traces${filter !== "all" ? `?filter=${filter}` : ""}`
    ),

  optimizeAgent: (agentId: string, feedback: string, sourceVersionId?: string) =>
    request<OptimizeResponse>(`/agents/${agentId}/optimize`, {
      method: "POST",
      body: JSON.stringify({
        feedback,
        source_version_id: sourceVersionId,
      }),
    }),

  approveVersion: (agentId: string, versionId: string) =>
    request<ApproveVersionResponse>(
      `/agents/${agentId}/versions/${versionId}/approve`,
      { method: "POST" }
    ),

  listFeedbackEvents: (agentId: string) =>
    request<FeedbackEvent[]>(`/agents/${agentId}/feedback-events`),
};

export function formatPercent(value: number | null | undefined, alreadyPercent = false): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  const pct = alreadyPercent ? value : value * 100;
  return `${pct.toFixed(1)}%`;
}

export function formatCurrencyINR(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  return `₹${value.toFixed(2)}`;
}

export function formatLatency(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "N/A";
  if (ms < 1) return `${(ms * 1000).toFixed(0)} µs`;
  return `${ms.toFixed(2)} ms`;
}
