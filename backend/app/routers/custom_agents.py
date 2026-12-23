"""Custom / Any-Domain API endpoints (Stage 2E-2).

Supports plain-English draft-spec generation, CSV/JSON dataset validation, and
synthetic draft dataset generation through the existing LLM gateway — with zero
arbitrary code execution and zero database writes prior to explicit build.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.custom_agent.dataset import parse_and_validate_dataset
from app.custom_agent.schemas import CustomSpecProfile, DatasetValidationResult
from app.models.schemas import AgentSpec
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMConfigurationError, LLMInvocationError, LLMService

router = APIRouter(prefix="/custom-agents", tags=["Custom Agents"])

DRAFT_SPEC_SYSTEM_PROMPT = """You are the D2A Master Agent (Any-Domain Architect).
Convert the user's plain-English problem description into a safe, strictly typed,
declarative CustomSpecProfile JSON object plus agent metadata.

Safety rules:
- Compose ONLY these allowlisted capability_ids:
  validate_schema, check_missing_and_uncertainty, compute_numeric_ratios,
  evaluate_declarative_rules, evaluate_rubric, generate_structured_report.
- Use ONLY these allowlisted operators:
  gt, gte, lt, lte, eq, ne, in, is_missing, ratio_gte, ratio_lte.
- Never emit Python code, expressions, SQL, shell commands, or dynamic imports.
- Every identifier (field name, parameter key, rule_id, step_id, ratio name) must
  be lowercase snake_case matching ^[a-z][a-z0-9_]*$.
- Every compare_param must match a declared parameter key.
- Every depends_on must reference an earlier/existing step_id without cycles.
- Fields that have explicit is_missing rules with effect="flag_uncertainty" should normally
  be marked required: false, because missing measurements are handled as uncertainty rather
  than fabricated or rejected values.
- Explicitly list requirements that cannot be satisfied by declarative primitives
  (e.g., live third-party APIs, barcode scanners, image recognition, live DB sync)
  inside unsupported_requirements and explain them in external_integration_disclosure.
"""

GENERATE_DATASET_SYSTEM_PROMPT = """You are the D2A Master Agent (Synthetic Test Case Designer).
Generate realistic, labeled synthetic test cases conforming strictly to the declared
CustomSpecProfile input_fields and boolean target_label_field.

Rules:
- Return a balanced mix of positive and negative cases, plus at least one edge/missing case if helpful.
- Assign each case a unique case_id and split ('tune' or 'validation').
- Never claim these cases are real-world field data.
- Emit finite JSON values only (never NaN or Infinity).
"""


class DraftSpecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem_description: str = Field(min_length=15, max_length=6000)
    domain_name: str | None = Field(default=None, max_length=120)
    agent_name: str | None = Field(default=None, max_length=120)
    desired_outcomes: str | None = Field(default=None, max_length=2000)
    constraints: str | None = Field(default=None, max_length=2000)


class DraftSpecLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_name: str = Field(min_length=2, max_length=120)
    domain: str = Field(min_length=2, max_length=120)
    problem_statement: str = Field(min_length=5, max_length=2000)
    objective: str = Field(min_length=5, max_length=1000)
    objectives: list[str] = Field(default_factory=list)
    decision_rules_summary: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    custom_profile: CustomSpecProfile


class DraftSpecResponse(BaseModel):
    agent_spec: AgentSpec
    custom_profile: CustomSpecProfile
    unsupported_requirements: list[str] = Field(default_factory=list)
    external_integration_disclosure: str = ""
    execution_mode: str
    llm_mode_notice: str
    llm_provenance: dict[str, Any] = Field(default_factory=dict)


class ValidateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_payload: str = Field(min_length=1, max_length=1_048_576)
    source_format: Literal["csv", "json"]
    custom_profile: CustomSpecProfile
    source_type: Literal["user_uploaded", "synthetic_generated"] = "user_uploaded"
    auto_assign_splits: bool = True


class GenerateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    custom_profile: CustomSpecProfile
    case_count: int = Field(default=8, ge=4, le=40)
    problem_description: str = Field(default="", max_length=4000)


class GeneratedCasesLLMOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[dict[str, Any]] = Field(min_length=1)


def _deterministic_draft_spec(payload: DraftSpecRequest) -> DraftSpecLLMOutput:
    """Explicit offline deterministic_dev template draft (never silently used in live mode)."""
    inferred_domain = (payload.domain_name or "").strip() or "Custom Operational Triage"
    inferred_name = (payload.agent_name or "").strip() or f"{inferred_domain} Agent"
    profile = CustomSpecProfile(
        entity_id_field="item_id",
        entity_name_field="item_name",
        target_label_field="needs_attention",
        positive_label="Needs Attention",
        negative_label="Normal",
        input_fields=[
            {"name": "item_id", "label": "Item ID", "field_type": "string", "required": True},
            {"name": "item_name", "label": "Item Name", "field_type": "string", "required": True},
            {"name": "demand_count", "label": "Demand / Request Count", "field_type": "number", "required": True, "minimum": 0},
            {"name": "available_count", "label": "Available Count", "field_type": "number", "required": True, "minimum": 0},
        ],
        output_fields=[
            {"name": "needs_attention", "label": "Needs Attention", "field_type": "boolean", "required": True},
            {"name": "inspection_priority", "label": "Priority", "field_type": "string", "required": True},
        ],
        parameters=[
            {
                "key": "pressure_ratio_threshold",
                "label": "Demand-to-Available Ratio Threshold",
                "param_type": "number",
                "default": 1.5,
                "minimum": 0.1,
                "maximum": 50.0,
            }
        ],
        ratio_definitions=[
            {
                "name": "pressure_ratio",
                "numerator": "demand_count",
                "denominator": "available_count",
                "operation": "ratio",
                "description": "Ratio of demand count to available count.",
            }
        ],
        rules=[
            {
                "rule_id": "high_pressure_ratio",
                "description": "Demand-to-available ratio exceeds configured threshold.",
                "field": "pressure_ratio",
                "operator": "ratio_gte",
                "compare_param": "pressure_ratio_threshold",
                "effect": "flag_positive",
                "priority_label": "high",
            }
        ],
        capabilities_plan=[
            {"step_id": "schema", "order": 1, "capability_id": "validate_schema"},
            {"step_id": "uncertainty", "order": 2, "capability_id": "check_missing_and_uncertainty", "depends_on": ["schema"]},
            {"step_id": "ratios", "order": 3, "capability_id": "compute_numeric_ratios", "depends_on": ["schema"]},
            {"step_id": "rules", "order": 4, "capability_id": "evaluate_declarative_rules", "depends_on": ["ratios", "uncertainty"]},
            {"step_id": "rubric", "order": 5, "capability_id": "evaluate_rubric", "depends_on": ["rules"]},
            {"step_id": "report", "order": 6, "capability_id": "generate_structured_report", "depends_on": ["rubric"]},
        ],
        unsupported_requirements=[
            "Direct live external system/database integration is not included in the declarative MVP."
        ],
        external_integration_disclosure=(
            "Deterministic dev draft spec: review/edit fields before running. "
            "No live third-party system integration is configured; supply CSV/JSON snapshots or synthetic cases."
        ),
        dataset_disclosure="Draft demonstration specification — validate with labeled data.",
    )
    return DraftSpecLLMOutput(
        agent_name=inferred_name,
        domain=inferred_domain,
        problem_statement=payload.problem_description.strip(),
        objective=(payload.desired_outcomes or "Evaluate items deterministically and flag priority cases.").strip(),
        objectives=["Validate inputs", "Compute deterministic ratios and rules", "Flag missing data uncertainty"],
        decision_rules_summary=["Flag when demand_count / available_count >= pressure_ratio_threshold."],
        constraints=[
            "Use allowlisted declarative capabilities only; never execute arbitrary code.",
            *([payload.constraints.strip()] if payload.constraints and payload.constraints.strip() else []),
        ],
        custom_profile=profile,
    )


def _deterministic_synthetic_cases(profile: CustomSpecProfile, count: int) -> list[dict[str, Any]]:
    """Explicit offline deterministic_dev synthetic case generator."""
    cases: list[dict[str, Any]] = []
    for i in range(count):
        is_pos = i % 2 == 0
        split = "validation" if i >= max(2, int(count * 0.7)) else "tune"
        row: dict[str, Any] = {
            "case_id": f"SYN-{i + 1:03d}",
            profile.target_label_field: is_pos,
            "split": split,
        }
        for fdef in profile.input_fields:
            if fdef.name == profile.entity_id_field:
                row[fdef.name] = f"ENT-{i + 1:03d}"
            elif fdef.name == profile.entity_name_field:
                row[fdef.name] = f"Synthetic Case {i + 1}"
            elif fdef.field_type == "integer":
                base = 10 if is_pos else 2
                lo = int(fdef.minimum) if fdef.minimum is not None else 0
                hi = int(fdef.maximum) if fdef.maximum is not None else base + 100
                row[fdef.name] = max(lo, min(hi, base))
            elif fdef.field_type == "number":
                base_f = 10.0 if is_pos else 2.0
                lo_f = float(fdef.minimum) if fdef.minimum is not None else 0.0
                hi_f = float(fdef.maximum) if fdef.maximum is not None else base_f + 100.0
                row[fdef.name] = max(lo_f, min(hi_f, base_f))
            elif fdef.field_type == "boolean":
                row[fdef.name] = is_pos
            elif fdef.field_type == "enum" and fdef.enum_values:
                row[fdef.name] = fdef.enum_values[0 if is_pos else -1]
            elif fdef.field_type == "array":
                row[fdef.name] = [f"item_{i + 1}"]
            else:
                row[fdef.name] = f"sample_{i + 1}"
        cases.append(row)
    return cases


@router.post("/draft-spec", response_model=DraftSpecResponse)
def draft_custom_spec(payload: DraftSpecRequest) -> DraftSpecResponse:
    """Generate a strictly validated CustomSpecProfile + draft AgentSpec (no DB write)."""
    service = LLMService()
    user_prompt = (
        f"Problem description:\n{payload.problem_description}\n\n"
        f"Optional domain name: {payload.domain_name or '(infer from problem)'}\n"
        f"Optional agent name: {payload.agent_name or '(infer from problem)'}\n"
        f"Desired outcomes: {payload.desired_outcomes or '(derive from problem)'}\n"
        f"Constraints: {payload.constraints or '(standard safety & honesty constraints)'}\n"
    )
    try:
        result = service.generate_structured(
            system_prompt=DRAFT_SPEC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=DraftSpecLLMOutput,
            task_profile=TaskProfile.REASONING_HEAVY,
            task_type="custom_spec_generation",
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMInvocationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Generated custom specification failed strict validation: {exc}",
        ) from exc

    prov = result.to_provenance().to_dict()
    if result.data is not None:
        draft = DraftSpecLLMOutput.model_validate(result.data.model_dump())
    elif result.execution_mode == "deterministic_dev":
        draft = _deterministic_draft_spec(payload)
    else:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Live LLM provider did not return a validated custom specification.",
        )

    profile = draft.custom_profile
    agent_spec = AgentSpec(
        agent_name=draft.agent_name,
        domain=draft.domain,
        domain_id=None,
        version_label="v1",
        problem_statement=draft.problem_statement,
        objective=draft.objective,
        objectives=draft.objectives,
        instructions=(
            "Execute the declared allowlisted generic capabilities in topological dependency order. "
            "Never fabricate measurements or override missing-data uncertainty flags."
        ),
        selected_tools=[s.capability_id for s in profile.capabilities_plan],
        tool_descriptions={s.capability_id: f"Generic declarative primitive: {s.capability_id}" for s in profile.capabilities_plan},
        workflow_steps=[
            {
                "step_id": s.step_id,
                "order": s.order,
                "name": s.capability_id.replace("_", " ").title(),
                "tool_name": s.capability_id,
                "description": f"Execute allowlisted capability '{s.capability_id}'.",
                "required": True,
            }
            for s in profile.capabilities_plan
        ],
        thresholds={p.key: p.default for p in profile.parameters},
        decision_rules=draft.decision_rules_summary or [r.description for r in profile.rules],
        constraints=draft.constraints or ["Allowlisted declarative capabilities only; zero arbitrary code."],
        safety_requirements=[
            "No arbitrary generated Python execution or dynamic imports.",
            "Missing or malformed inputs must be flagged as indeterminate.",
            *(
                [profile.external_integration_disclosure]
                if profile.external_integration_disclosure
                else []
            ),
        ],
        spec_mode="custom_spec",
        custom_profile=profile,
    )

    return DraftSpecResponse(
        agent_spec=agent_spec,
        custom_profile=profile,
        unsupported_requirements=list(profile.unsupported_requirements),
        external_integration_disclosure=profile.external_integration_disclosure,
        execution_mode=result.execution_mode,
        llm_mode_notice=result.provider_notice,
        llm_provenance=prov,
    )


@router.post("/validate-dataset", response_model=DatasetValidationResult)
def validate_custom_dataset(payload: ValidateDatasetRequest) -> DatasetValidationResult:
    """Safely parse and validate CSV or JSON data without dropping invalid rows."""
    try:
        return parse_and_validate_dataset(
            raw_payload=payload.raw_payload,
            source_format=payload.source_format,
            profile=payload.custom_profile,
            source_type=payload.source_type,
            auto_assign_splits=payload.auto_assign_splits,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/generate-dataset", response_model=DatasetValidationResult)
def generate_custom_synthetic_dataset(payload: GenerateDatasetRequest) -> DatasetValidationResult:
    """Generate and deterministically validate clearly labeled synthetic draft test cases."""
    import json

    service = LLMService()
    profile = payload.custom_profile
    field_desc = [f.model_dump() for f in profile.input_fields]
    user_prompt = (
        f"Problem context: {payload.problem_description or profile.entity_id_field}\n"
        f"Generate exactly {payload.case_count} labeled synthetic test cases.\n"
        f"Target boolean field: {profile.target_label_field}\n"
        f"Input fields schema:\n{json.dumps(field_desc, indent=2)}\n"
        f"Rules:\n{json.dumps([r.model_dump() for r in profile.rules], indent=2)}\n"
    )
    try:
        result = service.generate_structured(
            system_prompt=GENERATE_DATASET_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=GeneratedCasesLLMOutput,
            task_profile=TaskProfile.REASONING_MEDIUM,
            task_type="custom_synthetic_dataset",
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMInvocationError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    if result.data is not None:
        raw_cases = result.data.cases
    elif result.execution_mode == "deterministic_dev":
        raw_cases = _deterministic_synthetic_cases(profile, payload.case_count)
    else:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Live LLM provider did not return synthetic test cases.",
        )

    try:
        raw_json = json.dumps(raw_cases, allow_nan=False)
        return parse_and_validate_dataset(
            raw_payload=raw_json,
            source_format="json",
            profile=profile,
            source_type="synthetic_generated",
            auto_assign_splits=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
