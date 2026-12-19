export interface GatewayDiagnostics {
  scope: "process_local";
  policy: {
    free_only_mode: boolean;
    allow_paid_fallback: boolean;
    allow_cross_provider_fallback: boolean;
    total_attempt_budget: number;
    workflow_deadline_s: number;
    timeouts_s: {
      structured_fast: number;
      reasoning_medium: number;
      reasoning_heavy: number;
    };
    budget_inr_limit: number | null;
    budget_spent_inr: number;
  };
  providers: Record<
    string,
    {
      provider_id: string;
      display_name: string;
      enabled: boolean;
      is_paid: boolean;
      healthy: boolean;
      unhealthy_reason: string | null;
      request_count: number;
      failure_count: number;
    }
  >;
  models: Record<
    string,
    {
      provider_id: string;
      model_id: string;
      circuit_state: "closed" | "open" | "half_open";
      permanently_unavailable: boolean;
      cooldown_remaining_s: number;
      request_count: number;
      success_count: number;
      failure_count: number;
      fallback_count: number;
      avg_latency_ms: number | null;
      input_tokens_total: number;
      output_tokens_total: number;
      known_cost_inr_total: number | null;
      last_error_class: string | null;
      priority: number;
      is_free_tier: boolean;
      reasoning_tier: string;
      supports_json_schema: boolean;
      supports_tools: boolean;
      rpm_last_60s: number;
      tpm_last_60s: number;
    }
  >;
}

export interface AttemptRecord {
  provider: string;
  model_id: string;
  attempt_number: number;
  kind: "primary" | "retry" | "fallback";
  status: "success" | "error" | "skipped";
  error_class: string | null;
  status_code: number | null;
  latency_ms: number;
  retry_after_s: number | null;
  message: string | null;
}

export interface HealthStatus {
  status: "ok" | "degraded" | "error";
  service: string;
  version: string;
  database: {
    connected: boolean;
    configured: boolean;
    dialect: string | null;
    schema_initialized?: boolean;
    tables_found?: number;
    tables_expected?: number;
    error?: string | null;
  };
  llm: {
    mode: "gemini" | "openai_compatible" | "deterministic_dev" | "unconfigured";
    configured_provider?: string;
    configured: boolean;
    credentials_configured?: boolean;
    is_live_llm: boolean;
    model?: string | null;
    notice: string;
    pricing_configured?: boolean;
    gateway?: GatewayDiagnostics;
  };
  dataset: {
    loaded: boolean;
    dataset_name?: string;
    case_count?: number;
    positive_count?: number;
    negative_count?: number;
    domains_loaded?: number;
    total_cases?: number;
    error?: string;
  };
  domains_registered?: number;
  tools_registered: number;
  synthetic_disclosure: string;
}

export interface ThresholdFieldSpec {
  key: string;
  label: string;
  description: string;
  type: "number" | "integer" | "boolean" | "enum" | "readonly";
  configurable: boolean;
  default: unknown;
  minimum?: number | null;
  maximum?: number | null;
  enum_values?: unknown[] | null;
}

export interface DomainToolMetadata {
  tool_id: string;
  name: string;
  description: string;
  domain_id: string;
  stage: "analyze" | "synthesize" | "report";
  capability_tags: string[];
  domain_tags?: string[];
  input_fields?: string[];
  output_fields?: string[];
  depends_on?: string[];
  metadata?: Record<string, unknown>;
}

export interface DomainSummary {
  id: string;
  name: string;
  description: string;
  capabilities: string[];
  demo_prompt: string;
  example_feedback?: string;
  dataset_name: string;
  dataset_case_count: number;
  dataset_disclosure?: string;
  label_positive: string;
  label_negative: string;
  tools: DomainToolMetadata[];
  threshold_fields?: ThresholdFieldSpec[];
  default_v1_thresholds?: Record<string, unknown>;
}

export interface DomainsResponse {
  domains: DomainSummary[];
}

export interface DomainUnderstanding {
  domain: string;
  problem_definition: string;
  objectives: string[];
  expected_outputs: string[];
  available_data: string[];
  relevant_entities: string[];
  required_capabilities: string[];
  constraints: string[];
  assumptions: string[];
  missing_information: string[];
  success_conditions: string[];
  risks_and_limitations: string[];
}

export interface WorkflowStepSpec {
  step_id: string;
  order: number;
  name: string;
  tool_name: string | null;
  description: string;
  required: boolean;
}

export interface AgentSpec {
  agent_name: string;
  domain: string;
  domain_id?: string | null;
  version_label: string;
  problem_statement: string;
  objective: string;
  objectives: string[];
  instructions: string;
  selected_tools: string[];
  tool_descriptions: Record<string, string>;
  workflow_steps: WorkflowStepSpec[];
  thresholds: Record<string, unknown>;
  decision_rules: string[];
  constraints: string[];
  safety_requirements: string[];
  input_schema: Record<string, unknown>;
  expected_output_schema: Record<string, unknown>;
}

export interface EvaluationCriterion {
  id: string;
  agent_version_id: string;
  name: string;
  criterion_type: string;
  description: string;
  required: boolean;
  weight: number;
  config: Record<string, unknown>;
  created_at: string;
}

export interface ExecutionMetrics {
  total_cases: number;
  completed_cases: number;
  failed_cases: number;
  true_positives: number;
  false_positives: number;
  true_negatives: number;
  false_negatives: number;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
  task_completion_rate: number | null;
  evaluation_score: number | null;
  passed_checks: number;
  total_applicable_checks: number;
  average_latency_ms: number | null;
  total_duration_ms: number;
  missing_evidence_count: number;
  evidence_completeness_rate: number | null;
  unsupported_claims_count: number;
  estimated_cost_inr: number;
  cost_source: string;
  pricing_assumptions: Record<string, unknown>;
  criterion_breakdown: {
    name: string;
    criterion_type: string;
    passed: number;
    failed: number;
    total: number;
    pass_rate: number | null;
  }[];
  undefined_metrics: string[];
  version_number?: number;
}

export interface ExecutionRun {
  id: string;
  agent_id: string;
  agent_version_id: string;
  run_type: string;
  dataset_name: string;
  dataset_case_count: number;
  status: "pending" | "running" | "completed" | "failed";
  metrics: ExecutionMetrics;
  execution_mode: string;
  started_at: string | null;
  completed_at: string | null;
  duration_ms: number | null;
  error_message: string | null;
  created_at: string;
  synthetic_dataset_disclosure?: string;
}

export interface LLMProvenance {
  provider: string;
  mode: string;
  model_requested?: string | null;
  model_id: string | null;
  task_profile?: string;
  routing_reason?: string;
  failover_triggered?: boolean;
  retry_count?: number;
  attempt_chain?: AttemptRecord[];
  timestamp?: string;
  usage_available: boolean;
  input_tokens: number | null;
  output_tokens: number | null;
  thinking_tokens: number | null;
  total_tokens: number | null;
  estimated_cost_inr: number | null;
  cost_available: boolean;
  cost_is_estimate: boolean;
  cost_source?: string;
  latency_ms: number;
  call_count?: number;
  attempts_total?: number;
  note?: string;
}

export interface AgentVersion {
  id: string;
  agent_id: string;
  version_number: number;
  parent_version_id: string | null;
  change_summary: string;
  status: "draft" | "tested" | "approved" | "superseded";
  execution_mode: string;
  created_at: string;
  approved_at: string | null;
  agent_spec: AgentSpec;
  domain_understanding: DomainUnderstanding;
  evaluation_criteria: EvaluationCriterion[];
  latest_run: ExecutionRun | null;
  llm_provenance?: LLMProvenance | null;
}

export interface AgentSummary {
  id: string;
  name: string;
  domain: string;
  problem_description: string;
  status: string;
  active_version_id: string | null;
  approved_version_id: string | null;
  created_at: string;
  updated_at: string;
  version_count: number;
  latest_version_number: number | null;
}

export interface AgentDetail extends AgentSummary {
  versions: AgentVersion[];
}

export interface BuildAgentResponse {
  agent: AgentSummary;
  version: AgentVersion;
  domain_understanding: DomainUnderstanding;
  agent_spec: AgentSpec;
  evaluation_criteria: EvaluationCriterion[];
  execution_mode: string;
  llm_mode_notice: string;
  workflow_steps_executed: string[];
  estimated_build_cost_inr: number | null;
  cost_available?: boolean;
  token_usage: Record<string, unknown>;
  llm_provenance?: LLMProvenance | null;
}

export interface CriterionResult {
  criterion_id: string | null;
  name: string;
  criterion_type: string;
  required: boolean;
  weight: number;
  passed: boolean;
  applicable: boolean;
  score: number;
  reason: string;
}

export interface ExecutionTrace {
  id: string;
  run_id: string;
  case_id: string;
  location_id: string;
  ground_truth: boolean;
  predicted_label: boolean | null;
  outcome: "TP" | "TN" | "FP" | "FN" | "ERROR";
  input_summary: Record<string, unknown>;
  tools_invoked: string[];
  tool_outputs: Record<string, Record<string, unknown>>;
  evidence_report: {
    summary?: string;
    findings?: string[];
    evidence_references?: { ref_id: string; source_tool: string; statement: string }[];
    alternative_hypotheses?: string[];
    missing_data_flags?: string[];
    risk_classification?: string;
    risk_category?: string;
    inspection_priority?: string;
    confidence?: number;
    uncertainty_flagged?: boolean;
    unsupported_claims?: string[];
    limitations?: string[];
    recommended_actions?: string[];
    regulatory_disclaimer?: string;
    is_bottleneck?: boolean;
    is_spoilage_risk?: boolean;
  };
  missing_data_flags: string[];
  criterion_results: CriterionResult[];
  all_criteria_passed: boolean;
  has_missing_evidence: boolean;
  unsupported_claims_count: number;
  latency_ms: number;
  error_message: string | null;
  created_at: string;
}

export interface MetricDelta {
  metric: string;
  label: string;
  v1_value: number | null;
  v2_value: number | null;
  absolute_change: number | null;
  percentage_point_change: number | null;
  unit: string;
  improved: boolean | null;
  note: string;
}

export interface ConfigDiffEntry {
  field_path: string;
  category: "threshold" | "decision_rule" | "tool" | "workflow" | "constraint" | "instruction";
  v1_value: unknown;
  v2_value: unknown;
  rationale: string;
}

export interface FailureDiagnosis {
  summary: string;
  false_positive_cases: string[];
  false_negative_cases: string[];
  false_positive_analysis: string;
  false_negative_analysis: string;
  failed_criteria_summary: {
    name: string;
    failed: number;
    total: number;
    pass_rate: number | null;
  }[];
  missing_evidence_cases: string[];
  root_causes: string[];
  feedback_interpretation: string;
  recommended_actions: string[];
  trade_offs: string[];
}

export interface OptimizeResponse {
  feedback_event_id: string;
  agent_id: string;
  source_version_id: string;
  source_version_number: number;
  generated_version_id: string;
  generated_version_number: number;
  v1_run_id: string;
  v2_run_id: string;
  failure_diagnosis: FailureDiagnosis;
  v1_config: AgentSpec;
  v2_config: AgentSpec;
  config_diff: ConfigDiffEntry[];
  change_summary: string;
  v1_metrics: ExecutionMetrics;
  v2_metrics: ExecutionMetrics;
  metric_deltas: MetricDelta[];
  execution_mode: string;
  llm_mode_notice: string;
  llm_provenance?: LLMProvenance | null;
  workflow_steps_executed: string[];
  no_change_justified: boolean;
}

export interface ApproveVersionResponse {
  agent_id: string;
  approved_version_id: string;
  approved_version_number: number;
  superseded_version_ids: string[];
  status: string;
  approved_at: string;
  message: string;
}

export interface FeedbackEvent {
  id: string;
  agent_id: string;
  source_version_id: string;
  generated_version_id: string | null;
  feedback_text: string;
  diagnosis: FailureDiagnosis;
  proposed_changes: {
    change_summary?: string;
    config_diff?: ConfigDiffEntry[];
    no_change_justified?: boolean;
  };
  created_at: string;
}

export type TraceFilter = "all" | "passed" | "failed" | "fp" | "fn" | "missing_evidence";
