"""Agent creation, inspection, versioning, and approval REST endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.custom_agent.capabilities import _coerce_strict_value
from app.custom_agent.dataset import _build_display_record, compute_dataset_fingerprint
from app.custom_agent.engine import resolve_parameters
from app.custom_agent.schemas import (
    CustomSpecError,
    CustomSpecProfile,
    DatasetValidationResult,
    uncertainty_handled_missing_fields,
)
from app.db.repository import D2ARepository
from app.db.session import get_db
from app.domains.bootstrap import get_app_registry
from app.domains.contracts import (
    DomainNotFoundError,
    DomainRegistrationError,
    ExecutionPlanError,
    ToolValidationError,
)
from app.master_agent.graph import build_creation_graph
from app.models.schemas import (
    AgentDetail,
    AgentSpec,
    AgentSummary,
    AgentVersionDetail,
    ApproveVersionResponse,
    BuildAgentRequest,
    BuildAgentResponse,
    CriterionResponse,
    DomainUnderstanding,
    EvaluationCriterionSpec,
)
from app.services.idempotency_service import get_idempotency_store
from app.services.llm_service import LLMConfigurationError, LLMInvocationError, LLMService
from app.services.trace_service import serialize_version_detail
from app.utils.logging import get_logger, log_event

router = APIRouter(prefix="/agents", tags=["Agents"])
logger = get_logger(__name__)


def _build_custom_criteria(profile: CustomSpecProfile) -> list[dict]:
    """Generate machine-evaluable criteria for a declarative custom_spec agent."""
    selected_caps = list(dict.fromkeys(s.capability_id for s in profile.capabilities_plan))
    return [
        EvaluationCriterionSpec(
            name="Allowlisted Capabilities Executed",
            criterion_type="tool_used",
            description="Verifies all declared allowlisted generic capabilities executed.",
            required=True,
            weight=1.5,
            requirement_mapping="Declarative capability pipeline execution",
            config={"required_tools": selected_caps},
        ).model_dump(),
        EvaluationCriterionSpec(
            name="Evidence References Cited",
            criterion_type="evidence_cited",
            description="Requires deterministic tool-derived citations in the structured report.",
            required=True,
            weight=1.5,
            requirement_mapping="Traceable supporting evidence",
            config={"min_evidence_refs": 2},
        ).model_dump(),
        EvaluationCriterionSpec(
            name="Missing Data Uncertainty Flagged",
            criterion_type="uncertainty_flagged",
            description="Flags uncertainty whenever critical input fields are missing or invalid.",
            required=True,
            weight=2.0,
            requirement_mapping="Avoid overconfident clear classifications",
            config={},
        ).model_dump(),
        EvaluationCriterionSpec(
            name="Valid Structured Report Schema",
            criterion_type="schema_valid",
            description="Verifies required structured report keys are present.",
            required=True,
            weight=1.0,
            requirement_mapping="Uniform report contract",
            config={
                "required_keys": [
                    "summary",
                    "findings",
                    "evidence_references",
                    "alternative_hypotheses",
                    "missing_data_flags",
                ]
            },
        ).model_dump(),
        EvaluationCriterionSpec(
            name="Alternative Hypotheses & No Unsupported Claims",
            criterion_type="explanation_quality",
            description="Requires alternative hypotheses and zero unsupported claims.",
            required=True,
            weight=1.5,
            requirement_mapping="Honest limitations and grounding",
            config={},
        ).model_dump(),
        EvaluationCriterionSpec(
            name="Ground-Truth Target Accuracy",
            criterion_type="prediction_accuracy",
            description=f"Compares predicted '{profile.target_label_field}' against labeled benchmark target.",
            required=True,
            weight=2.0,
            requirement_mapping="Supervised benchmark accuracy",
            config={},
        ).model_dump(),
    ]


def _build_custom_spec_agent(
    payload: BuildAgentRequest,
    db: Session,
    eff_key: str | None,
) -> BuildAgentResponse:
    """Validate and persist a custom_spec agent inside existing JSONB columns (zero migrations)."""
    if payload.custom_profile is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="custom_profile is required when spec_mode='custom_spec'.",
        )
    profile = CustomSpecProfile.model_validate(payload.custom_profile.model_dump())

    try:
        resolved_params = resolve_parameters(profile, payload.parameter_overrides)
    except (CustomSpecError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    validated_bundle: dict | None = None
    if payload.dataset_bundle is not None:
        try:
            ds_obj = DatasetValidationResult.model_validate(payload.dataset_bundle)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid dataset_bundle: {exc}",
            ) from exc

        # Re-verify execution readiness, every row's required fields/types, and canonical fingerprint
        # strictly BEFORE any database persistence (never trust client-supplied flags or hashes).
        if not ds_obj.rows:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Dataset bundle contains zero rows and cannot be built as execution-ready.",
            )
        if not ds_obj.execution_ready or ds_obj.invalid_rows > 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Dataset bundle is not execution-ready ({ds_obj.invalid_rows} invalid row(s) "
                    f"of {ds_obj.total_rows}). Fix validation errors before building."
                ),
            )
        if ds_obj.total_rows != len(ds_obj.rows) or ds_obj.valid_rows != len(ds_obj.rows):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Dataset bundle row counts do not match the submitted rows.",
            )

        uncertainty_handled = uncertainty_handled_missing_fields(profile)
        for row in ds_obj.rows:
            if not row.valid or row.errors:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Dataset row '{row.case_id}' (index {row.row_index}) is invalid and cannot bypass execution_ready.",
                )
            for fdef in profile.input_fields:
                ok, coerced, err_msg = _coerce_strict_value(row.normalized_record.get(fdef.name), fdef)
                if not ok:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Dataset row '{row.case_id}' field '{fdef.name}' failed server validation: {err_msg}",
                    )
                if coerced is None and fdef.required and fdef.name not in uncertainty_handled:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Dataset row '{row.case_id}' is missing required field '{fdef.name}'.",
                    )

        try:
            recomputed_fp = compute_dataset_fingerprint(profile=profile, rows=ds_obj.rows)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Dataset fingerprint recomputation failed: {exc}",
            ) from exc

        if recomputed_fp != ds_obj.dataset_fingerprint:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Dataset fingerprint mismatch: submitted dataset_fingerprint does not match "
                    "the server-recomputed canonical SHA-256 fingerprint. Revalidate the dataset before building."
                ),
            )

        # Regenerate display_record strictly server-side from canonical normalized_record
        # (never trust client-supplied display_record; fingerprint remains normalized_record-only).
        safe_rows = [
            row.model_copy(update={"display_record": _build_display_record(row.normalized_record)})
            for row in ds_obj.rows
        ]
        validated_bundle = ds_obj.model_copy(update={"rows": safe_rows}).model_dump(mode="json")

    domain_name = (payload.agent_domain or "").strip() or "Custom User-Defined Domain"
    agent_name = (payload.agent_name or "").strip() or f"{domain_name} Agent"
    domain_understanding = DomainUnderstanding(
        domain=domain_name,
        problem_definition=payload.problem_description.strip(),
        objectives=[f"Evaluate '{profile.entity_id_field}' records using allowlisted declarative rules."],
        expected_outputs=[f.name for f in profile.output_fields],
        available_data=[f.name for f in profile.input_fields],
        relevant_entities=[profile.entity_id_field],
        required_capabilities=[s.capability_id for s in profile.capabilities_plan],
        constraints=[
            "Allowlisted declarative capabilities only; zero arbitrary generated code.",
            *(
                [profile.external_integration_disclosure]
                if profile.external_integration_disclosure
                else []
            ),
        ],
        risks_and_limitations=list(profile.unsupported_requirements),
    )

    agent_spec = AgentSpec(
        agent_name=agent_name,
        domain=domain_name,
        domain_id=None,
        version_label="v1",
        problem_statement=payload.problem_description.strip(),
        objective=domain_understanding.objectives[0],
        objectives=domain_understanding.objectives,
        instructions=(
            "Execute the declared allowlisted generic capabilities in topological dependency order. "
            "Flag missing, invalid, or zero-denominator cases as indeterminate."
        ),
        selected_tools=[s.capability_id for s in profile.capabilities_plan],
        tool_descriptions={
            s.capability_id: f"Generic declarative primitive: {s.capability_id}"
            for s in profile.capabilities_plan
        },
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
        thresholds=resolved_params,
        decision_rules=[r.description for r in profile.rules],
        constraints=domain_understanding.constraints,
        safety_requirements=[
            "Zero arbitrary Python execution or dynamic imports.",
            "Missing or malformed inputs must be flagged as indeterminate.",
        ],
        input_schema={
            "type": "object",
            "properties": {f.name: {"type": f.field_type} for f in profile.input_fields},
            "required": [f.name for f in profile.input_fields if f.required],
        },
        expected_output_schema={
            "type": "object",
            "properties": {f.name: {"type": f.field_type} for f in profile.output_fields},
        },
        spec_mode="custom_spec",
        custom_profile=profile,
    )

    criteria_list = _build_custom_criteria(profile)
    du_payload = domain_understanding.model_dump()
    du_payload["spec_mode"] = "custom_spec"
    if validated_bundle is not None:
        du_payload["dataset_bundle"] = validated_bundle
    provenance = {
        "provider": "custom_spec_builder",
        "mode": "custom_spec",
        "cost_available": False,
        "estimated_cost_inr": None,
        "note": "Custom agent compiled from validated declarative CustomSpecProfile.",
    }
    du_payload["llm_provenance"] = provenance

    repo = D2ARepository(db)
    agent, version, criterion_models = repo.create_agent_with_v1(
        name=agent_spec.agent_name,
        domain=agent_spec.domain,
        problem_description=payload.problem_description,
        agent_spec=agent_spec.model_dump(),
        domain_understanding=du_payload,
        criteria=criteria_list,
        change_summary="Initial custom_spec AgentSpec v1 compiled from declarative profile.",
        execution_mode="custom_spec",
    )

    criteria_resp = [
        CriterionResponse(
            id=c.id,
            agent_version_id=c.agent_version_id,
            name=c.name,
            criterion_type=c.criterion_type,
            description=c.description,
            required=c.required,
            weight=float(c.weight),
            config=c.config or {},
            created_at=c.created_at,
        )
        for c in criterion_models
    ]
    agent_summary = AgentSummary(
        id=agent.id,
        name=agent.name,
        domain=agent.domain,
        problem_description=agent.problem_description,
        status=agent.status,
        active_version_id=agent.active_version_id,
        approved_version_id=agent.approved_version_id,
        created_at=agent.created_at,
        updated_at=agent.updated_at,
        version_count=1,
        latest_version_number=1,
    )
    version_detail = AgentVersionDetail(
        id=version.id,
        agent_id=version.agent_id,
        version_number=version.version_number,
        parent_version_id=version.parent_version_id,
        change_summary=version.change_summary,
        status=version.status,
        execution_mode=version.execution_mode,
        created_at=version.created_at,
        approved_at=version.approved_at,
        agent_spec=version.agent_spec,
        domain_understanding=version.domain_understanding,
        evaluation_criteria=criteria_resp,
        latest_run=None,
        llm_provenance=provenance,
    )
    resp = BuildAgentResponse(
        agent=agent_summary,
        version=version_detail,
        domain_understanding=domain_understanding,
        agent_spec=agent_spec,
        evaluation_criteria=criteria_resp,
        execution_mode="custom_spec",
        llm_mode_notice="Custom declarative agent compiled using allowlisted generic capabilities.",
        workflow_steps_executed=["validate_custom_profile", "resolve_parameters", "generate_evals", "compile_agent_v1"],
        estimated_build_cost_inr=None,
        cost_available=False,
        token_usage={},
        llm_provenance=provenance,
    )
    get_idempotency_store().set("agents_build", eff_key, resp.model_dump(mode="json"))
    return resp


@router.post("/build", response_model=BuildAgentResponse, status_code=status.HTTP_201_CREATED)
def build_agent(
    payload: BuildAgentRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
) -> BuildAgentResponse:
    """Run the Master Agent LangGraph Creation Workflow and persist AgentSpec V1."""
    eff_key = idempotency_key or payload.idempotency_key
    idem_store = get_idempotency_store()
    cached = idem_store.get("agents_build", eff_key)
    if cached is not None:
        return BuildAgentResponse.model_validate(cached)

    if payload.spec_mode == "custom_spec":
        return _build_custom_spec_agent(payload, db, eff_key)

    registry = getattr(request.app.state, "domain_registry", None) or get_app_registry()
    llm_service = LLMService()
    graph = build_creation_graph(llm_service=llm_service, registry=registry)

    try:
        invoke_input: dict = {
            "problem_description": payload.problem_description,
            "requested_agent_name": payload.agent_name,
            "threshold_overrides": payload.thresholds,
            "workflow_steps_executed": [],
        }
        if payload.domain_id is not None:
            invoke_input["domain_id"] = payload.domain_id
        state = graph.invoke(invoke_input)
    except (DomainNotFoundError, DomainRegistrationError, ExecutionPlanError, ToolValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMInvocationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    domain_understanding = DomainUnderstanding.model_validate(state["domain_understanding"])
    agent_spec = AgentSpec.model_validate(state["agent_spec"])
    criteria_list = state["evaluation_criteria"]
    execution_mode = state.get("execution_mode", "deterministic_dev")
    llm_notice = state.get("llm_mode_notice", "")
    provenance = state.get("llm_provenance") or {}
    token_usage = state.get("token_usage") or provenance

    # Persist creation LLM provenance and domain_id inside existing domain_understanding JSONB (zero schema migration)
    du_payload = domain_understanding.model_dump()
    du_payload["domain_id"] = agent_spec.domain_id or state.get("domain_id")
    du_payload["llm_provenance"] = provenance

    repo = D2ARepository(db)
    agent, version, criterion_models = repo.create_agent_with_v1(
        name=agent_spec.agent_name,
        domain=agent_spec.domain,
        problem_description=payload.problem_description,
        agent_spec=agent_spec.model_dump(),
        domain_understanding=du_payload,
        criteria=criteria_list,
        change_summary="Initial AgentSpec v1 compiled by D2A Master Agent.",
        execution_mode=execution_mode,
    )

    log_event(
        logger,
        20,
        "agent_built",
        agent_id=str(agent.id),
        version_id=str(version.id),
        mode=execution_mode,
    )

    criteria_resp = [
        CriterionResponse(
            id=c.id,
            agent_version_id=c.agent_version_id,
            name=c.name,
            criterion_type=c.criterion_type,
            description=c.description,
            required=c.required,
            weight=float(c.weight),
            config=c.config or {},
            created_at=c.created_at,
        )
        for c in criterion_models
    ]

    agent_summary = AgentSummary(
        id=agent.id,
        name=agent.name,
        domain=agent.domain,
        problem_description=agent.problem_description,
        status=agent.status,
        active_version_id=agent.active_version_id,
        approved_version_id=agent.approved_version_id,
        created_at=agent.created_at,
        updated_at=agent.updated_at,
        version_count=1,
        latest_version_number=1,
    )

    version_detail = AgentVersionDetail(
        id=version.id,
        agent_id=version.agent_id,
        version_number=version.version_number,
        parent_version_id=version.parent_version_id,
        change_summary=version.change_summary,
        status=version.status,
        execution_mode=version.execution_mode,
        created_at=version.created_at,
        approved_at=version.approved_at,
        agent_spec=version.agent_spec,
        domain_understanding=version.domain_understanding,
        evaluation_criteria=criteria_resp,
        latest_run=None,
        llm_provenance=provenance,
    )

    resp = BuildAgentResponse(
        agent=agent_summary,
        version=version_detail,
        domain_understanding=domain_understanding,
        agent_spec=agent_spec,
        evaluation_criteria=criteria_resp,
        execution_mode=execution_mode,
        llm_mode_notice=llm_notice,
        workflow_steps_executed=state.get("workflow_steps_executed", []),
        estimated_build_cost_inr=provenance.get("estimated_cost_inr"),
        cost_available=bool(provenance.get("cost_available", False)),
        token_usage=token_usage,
        llm_provenance=provenance,
    )
    idem_store.set("agents_build", eff_key, resp.model_dump(mode="json"))
    return resp


@router.get("", response_model=list[AgentSummary])
def list_agents(db: Session = Depends(get_db)) -> list[AgentSummary]:
    repo = D2ARepository(db)
    agents = repo.list_agents()
    return [
        AgentSummary(
            id=a.id,
            name=a.name,
            domain=a.domain,
            problem_description=a.problem_description,
            status=a.status,
            active_version_id=a.active_version_id,
            approved_version_id=a.approved_version_id,
            created_at=a.created_at,
            updated_at=a.updated_at,
            version_count=len(a.versions),
            latest_version_number=max((v.version_number for v in a.versions), default=None),
        )
        for a in agents
    ]


@router.get("/{agent_id}", response_model=AgentDetail)
def get_agent(agent_id: UUID, db: Session = Depends(get_db)) -> AgentDetail:
    repo = D2ARepository(db)
    agent = repo.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Agent {agent_id} not found.")

    versions = [AgentVersionDetail(**serialize_version_detail(v)) for v in agent.versions]
    return AgentDetail(
        id=agent.id,
        name=agent.name,
        domain=agent.domain,
        problem_description=agent.problem_description,
        status=agent.status,
        active_version_id=agent.active_version_id,
        approved_version_id=agent.approved_version_id,
        created_at=agent.created_at,
        updated_at=agent.updated_at,
        version_count=len(versions),
        latest_version_number=max((v.version_number for v in versions), default=None),
        versions=versions,
    )


@router.get("/{agent_id}/versions", response_model=list[AgentVersionDetail])
def list_agent_versions(agent_id: UUID, db: Session = Depends(get_db)) -> list[AgentVersionDetail]:
    repo = D2ARepository(db)
    agent = repo.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Agent {agent_id} not found.")
    return [AgentVersionDetail(**serialize_version_detail(v)) for v in repo.list_versions(agent_id)]


@router.get("/{agent_id}/versions/{version_id}", response_model=AgentVersionDetail)
def get_agent_version(
    agent_id: UUID, version_id: UUID, db: Session = Depends(get_db)
) -> AgentVersionDetail:
    repo = D2ARepository(db)
    version = repo.get_version(agent_id, version_id)
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version {version_id} not found for agent {agent_id}.",
        )
    return AgentVersionDetail(**serialize_version_detail(version))


@router.post("/{agent_id}/versions/{version_id}/approve", response_model=ApproveVersionResponse)
def approve_agent_version(
    agent_id: UUID,
    version_id: UUID,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
) -> ApproveVersionResponse:
    """Transactionally approve a version and mark prior approved versions superseded."""
    idem_store = get_idempotency_store()
    scope = f"approve:{agent_id}:{version_id}"
    cached = idem_store.get(scope, idempotency_key)
    if cached is not None:
        return ApproveVersionResponse.model_validate(cached)

    repo = D2ARepository(db)
    existing_ver = repo.get_version(agent_id, version_id)
    if existing_ver and existing_ver.status == "approved":
        resp = ApproveVersionResponse(
            agent_id=agent_id,
            approved_version_id=existing_ver.id,
            approved_version_number=existing_ver.version_number,
            superseded_version_ids=[],
            status=existing_ver.status,
            approved_at=existing_ver.approved_at,
            message=f"Version v{existing_ver.version_number} is already approved and active (idempotent).",
        )
        idem_store.set(scope, idempotency_key, resp.model_dump(mode="json"))
        return resp

    try:
        agent, approved, superseded_ids = repo.approve_version(agent_id, version_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    log_event(
        logger,
        20,
        "version_approved",
        agent_id=str(agent.id),
        version_id=str(approved.id),
        version_number=approved.version_number,
        superseded_count=len(superseded_ids),
    )

    resp = ApproveVersionResponse(
        agent_id=agent.id,
        approved_version_id=approved.id,
        approved_version_number=approved.version_number,
        superseded_version_ids=superseded_ids,
        status=approved.status,
        approved_at=approved.approved_at,
        message=(
            f"Version v{approved.version_number} approved and set as active version."
            + (
                f" {len(superseded_ids)} prior approved version(s) marked superseded."
                if superseded_ids
                else ""
            )
        ),
    )
    idem_store.set(scope, idempotency_key, resp.model_dump(mode="json"))
    return resp
