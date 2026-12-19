"""Pydantic v2 schemas for API requests, responses, AgentSpec, traces, and metrics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.custom_agent.schemas import CustomSpecProfile


# ============================================================================
# Master Agent — Domain Understanding & AgentSpec
# ============================================================================

class DomainUnderstanding(BaseModel):
    """Structured interpretation of a domain expert's natural-language problem."""

    domain: str
    problem_definition: str
    objectives: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    available_data: list[str] = Field(default_factory=list)
    relevant_entities: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    success_conditions: list[str] = Field(default_factory=list)
    risks_and_limitations: list[str] = Field(default_factory=list)


class ThresholdConfig(BaseModel):
    """Configurable engineering thresholds executed deterministically by the agent."""

    heavy_rainfall_mm_hr: float = Field(default=35.0, ge=5.0, le=200.0)
    extreme_rainfall_mm_hr: float = Field(default=60.0, ge=10.0, le=300.0)
    long_duration_hr: float = Field(default=2.0, ge=0.25, le=72.0)
    low_slope_percent: float = Field(default=1.5, ge=0.1, le=20.0)
    depression_depth_cm: float = Field(default=15.0, ge=1.0, le=200.0)
    high_blockage_ratio: float = Field(default=0.40, ge=0.05, le=0.99)
    bottleneck_dcr_threshold: float = Field(default=0.70, ge=0.3, le=3.0)
    critical_dcr_threshold: float = Field(default=1.20, ge=0.5, le=5.0)
    # Decision rules tuned during optimization
    require_drainage_connectivity: bool = False
    rainfall_alone_can_trigger: bool = True
    require_missing_data_flag: bool = True
    require_evidence_count: int = Field(default=2, ge=1, le=6)
    require_elevation_confirmation: bool = False
    min_confidence_for_positive: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_numeric_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for name, field_info in cls.model_fields.items():
                if name in data and isinstance(data[name], bool) and field_info.annotation in (float, int):
                    raise ValueError(f"{name} must be numeric, not boolean.")
        return data


class WorkflowStepSpec(BaseModel):
    """Declarative step in an AgentSpec execution workflow."""

    step_id: str
    order: int
    name: str
    tool_name: str | None = None
    description: str
    required: bool = True


class AgentSpec(BaseModel):
    """Executable, validated specification compiled by the Master Agent."""

    agent_name: str
    domain: str
    domain_id: str | None = None
    version_label: str = "v1"
    problem_statement: str
    objective: str
    objectives: list[str] = Field(default_factory=list)
    instructions: str
    selected_tools: list[str] = Field(default_factory=list)
    tool_descriptions: dict[str, str] = Field(default_factory=dict)
    workflow_steps: list[WorkflowStepSpec] = Field(default_factory=list)
    thresholds: dict[str, Any] = Field(default_factory=dict)
    decision_rules: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    safety_requirements: list[str] = Field(default_factory=list)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    expected_output_schema: dict[str, Any] = Field(default_factory=dict)
    spec_mode: Literal["registered_domain", "custom_spec"] = "registered_domain"
    custom_profile: CustomSpecProfile | None = None


class EvaluationCriterionSpec(BaseModel):
    """Generated machine-evaluable criterion specification."""

    name: str
    criterion_type: Literal[
        "tool_used",
        "evidence_cited",
        "uncertainty_flagged",
        "schema_valid",
        "prediction_accuracy",
        "explanation_quality",
        "custom",
    ]
    description: str
    required: bool = True
    weight: float = Field(default=1.0, ge=0.0)
    requirement_mapping: str = ""
    config: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# Tool I/O & Execution Trace Schemas
# ============================================================================

class WaterloggingTestCase(BaseModel):
    """Single labeled synthetic urban waterlogging benchmark case."""

    case_id: str
    location_id: str
    location_name: str
    rainfall_intensity_mm_hr: float = Field(ge=0.0)
    rainfall_duration_hr: float = Field(gt=0.0)
    slope_percent: float | None = Field(default=None, ge=0.0)
    elevation_m: float | None = None
    local_depression_cm: float | None = Field(default=None, ge=0.0)
    runoff_demand_m3_s: float | None = Field(default=None, ge=0.0)
    culvert_capacity_m3_s: float | None = Field(default=None, gt=0.0)
    blockage_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    drainage_connected: bool | None = None
    site_photo_available: bool = False
    is_bottleneck: bool
    label_rationale: str
    expected_evidence: list[str] = Field(default_factory=list)
    notes: str = ""


class CriterionResult(BaseModel):
    """Evaluation outcome for one criterion on one test case."""

    criterion_id: str | None = None
    name: str
    criterion_type: str
    required: bool
    weight: float
    passed: bool
    applicable: bool = True
    score: float = 0.0
    reason: str = ""


class ExecutionMetrics(BaseModel):
    """Deterministic benchmark metrics derived solely from executed traces."""

    total_cases: int = 0
    completed_cases: int = 0
    failed_cases: int = 0
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    task_completion_rate: float | None = None
    evaluation_score: float | None = None
    passed_checks: int = 0
    total_applicable_checks: int = 0
    average_latency_ms: float | None = None
    total_duration_ms: float = 0.0
    missing_evidence_count: int = 0
    evidence_completeness_rate: float | None = None
    unsupported_claims_count: int = 0
    estimated_cost_inr: float = 0.0
    cost_source: str = "deterministic_tool_only"
    pricing_assumptions: dict[str, Any] = Field(default_factory=dict)
    criterion_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    undefined_metrics: list[str] = Field(default_factory=list)


# ============================================================================
# API Request / Response Models
# ============================================================================

class BuildAgentRequest(BaseModel):
    problem_description: str = Field(min_length=15, max_length=6000)
    agent_name: str | None = Field(default=None, max_length=120)
    domain_id: str | None = Field(default=None, max_length=120)
    thresholds: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)
    spec_mode: Literal["registered_domain", "custom_spec"] = "registered_domain"
    agent_domain: str | None = Field(default=None, max_length=120)
    custom_profile: CustomSpecProfile | None = None
    dataset_bundle: dict[str, Any] | None = None
    parameter_overrides: dict[str, Any] | None = None


class DomainsListResponse(BaseModel):
    domains: list[dict[str, Any]] = Field(default_factory=list)


class CriterionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_version_id: UUID
    name: str
    criterion_type: str
    description: str
    required: bool
    weight: float
    config: dict[str, Any]
    created_at: datetime


class AgentVersionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_id: UUID
    version_number: int
    parent_version_id: UUID | None = None
    change_summary: str
    status: str
    execution_mode: str
    created_at: datetime
    approved_at: datetime | None = None


class AgentVersionDetail(AgentVersionSummary):
    agent_spec: dict[str, Any]
    domain_understanding: dict[str, Any]
    evaluation_criteria: list[CriterionResponse] = Field(default_factory=list)
    latest_run: dict[str, Any] | None = None
    llm_provenance: dict[str, Any] | None = None


class AgentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    domain: str
    problem_description: str
    status: str
    active_version_id: UUID | None = None
    approved_version_id: UUID | None = None
    created_at: datetime
    updated_at: datetime
    version_count: int = 0
    latest_version_number: int | None = None


class AgentDetail(AgentSummary):
    versions: list[AgentVersionDetail] = Field(default_factory=list)


class BuildAgentResponse(BaseModel):
    agent: AgentSummary
    version: AgentVersionDetail
    domain_understanding: DomainUnderstanding
    agent_spec: AgentSpec
    evaluation_criteria: list[CriterionResponse]
    execution_mode: str
    llm_mode_notice: str
    workflow_steps_executed: list[str]
    estimated_build_cost_inr: float | None = None
    cost_available: bool = False
    token_usage: dict[str, Any] = Field(default_factory=dict)
    llm_provenance: dict[str, Any] | None = None


class ExecutionTraceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    run_id: UUID
    case_id: str
    location_id: str
    ground_truth: bool
    predicted_label: bool | None = None
    outcome: str
    input_summary: dict[str, Any]
    tools_invoked: list[str]
    tool_outputs: dict[str, Any]
    evidence_report: dict[str, Any]
    missing_data_flags: list[str]
    criterion_results: list[dict[str, Any]]
    all_criteria_passed: bool
    has_missing_evidence: bool
    unsupported_claims_count: int
    latency_ms: float
    error_message: str | None = None
    created_at: datetime


class ExecutionRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    agent_id: UUID
    agent_version_id: UUID
    run_type: str
    dataset_name: str
    dataset_case_count: int
    status: str
    metrics: dict[str, Any]
    execution_mode: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: float | None = None
    error_message: str | None = None
    created_at: datetime
    synthetic_dataset_disclosure: str = (
        "Benchmark uses synthetic or user-supplied prototype dataset cases for verification. "
        "Synthetic results are not field-validated real-world conclusions."
    )


class RunBenchmarkRequest(BaseModel):
    run_type: Literal["benchmark", "optimization_eval", "smoke"] = "benchmark"


class OptimizeRequest(BaseModel):
    feedback: str = Field(min_length=5, max_length=4000)
    source_version_id: UUID | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)


class MetricDelta(BaseModel):
    metric: str
    label: str
    v1_value: float | None = None
    v2_value: float | None = None
    absolute_change: float | None = None
    percentage_point_change: float | None = None
    unit: str = ""
    improved: bool | None = None
    note: str = ""


class ConfigDiffEntry(BaseModel):
    field_path: str
    category: Literal["threshold", "decision_rule", "tool", "workflow", "constraint", "instruction"]
    v1_value: Any
    v2_value: Any
    rationale: str


class FailureDiagnosis(BaseModel):
    summary: str
    false_positive_cases: list[str] = Field(default_factory=list)
    false_negative_cases: list[str] = Field(default_factory=list)
    false_positive_analysis: str = ""
    false_negative_analysis: str = ""
    failed_criteria_summary: list[dict[str, Any]] = Field(default_factory=list)
    missing_evidence_cases: list[str] = Field(default_factory=list)
    root_causes: list[str] = Field(default_factory=list)
    feedback_interpretation: str = ""
    recommended_actions: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)


class OptimizeResponse(BaseModel):
    feedback_event_id: UUID
    agent_id: UUID
    source_version_id: UUID
    source_version_number: int
    generated_version_id: UUID
    generated_version_number: int
    v1_run_id: UUID
    v2_run_id: UUID
    failure_diagnosis: FailureDiagnosis
    v1_config: dict[str, Any]
    v2_config: dict[str, Any]
    config_diff: list[ConfigDiffEntry]
    change_summary: str
    v1_metrics: dict[str, Any]
    v2_metrics: dict[str, Any]
    metric_deltas: list[MetricDelta]
    execution_mode: str
    llm_mode_notice: str
    llm_provenance: dict[str, Any] | None = None
    workflow_steps_executed: list[str]
    no_change_justified: bool = False
    optimization_scope: str | None = None
    split_deltas: dict[str, Any] | None = None
    overfitting_warning: bool = False
    overfitting_detail: str | None = None
    dataset_compatible: bool | None = None
    dataset_compatibility_detail: str | None = None


class ApproveVersionResponse(BaseModel):
    agent_id: UUID
    approved_version_id: UUID
    approved_version_number: int
    superseded_version_ids: list[UUID] = Field(default_factory=list)
    status: str
    approved_at: datetime
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    service: str = "D2A AI Platform API"
    version: str = "1.0.0"
    database: dict[str, Any]
    llm: dict[str, Any]
    dataset: dict[str, Any]
    domains_registered: int = 0
    tools_registered: int
    synthetic_disclosure: str
