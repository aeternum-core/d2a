"""Optimization endpoint running the LangGraph diagnosis -> V2 proposal -> benchmark rerun flow."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.custom_agent.schemas import CustomSpecError
from app.db.repository import D2ARepository
from app.db.session import get_db
from app.domains.bootstrap import get_app_registry
from app.domains.contracts import (
    DomainNotFoundError,
    ExecutionPlanError,
    ToolValidationError,
)
from app.master_agent.graph import build_optimization_graph
from app.master_agent.optimizer import optimize_custom_spec
from app.models.schemas import (
    AgentSpec,
    ConfigDiffEntry,
    FailureDiagnosis,
    OptimizeRequest,
    OptimizeResponse,
)
from app.services.execution_service import execute_benchmark_for_version
from app.services.idempotency_service import get_idempotency_store
from app.services.llm_service import LLMConfigurationError, LLMInvocationError, LLMService
from app.services.metrics_service import (
    calculate_metrics,
    check_dataset_compatibility,
    compute_metric_deltas,
    compute_split_deltas,
    evaluate_overfitting_signal,
)
from app.services.trace_service import serialize_trace
from app.utils.logging import get_logger, log_event

router = APIRouter(prefix="/agents", tags=["Optimization"])
logger = get_logger(__name__)


@router.post("/{agent_id}/optimize", response_model=OptimizeResponse)
def optimize_agent(
    agent_id: UUID,
    payload: OptimizeRequest,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
) -> OptimizeResponse:
    """Analyze real source-version traces, generate V2, rerun benchmark, and return genuine deltas."""
    eff_key = idempotency_key or payload.idempotency_key
    idem_store = get_idempotency_store()
    scope = f"optimize:{agent_id}"
    cached = idem_store.get(scope, eff_key)
    if cached is not None:
        return OptimizeResponse.model_validate(cached)

    repo = D2ARepository(db)
    agent = repo.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Agent {agent_id} not found.")

    # Resolve source version (requested, else active, else latest version)
    source_version = None
    if payload.source_version_id:
        source_version = repo.get_version(agent_id, payload.source_version_id)
    elif agent.active_version_id:
        source_version = repo.get_version(agent_id, agent.active_version_id)
    elif agent.versions:
        source_version = repo.get_version(agent_id, agent.versions[-1].id)

    if not source_version:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No source agent version found to optimize.",
        )

    # Load actual persisted benchmark traces for source version
    v1_run = repo.get_latest_completed_run(source_version.id)
    if not v1_run:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Version v{source_version.version_number} has no completed benchmark run yet. "
                "Run the benchmark in Agent Lab before optimizing."
            ),
        )

    v1_trace_models = repo.get_traces(v1_run.id)
    if not v1_trace_models:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No execution traces persisted for run {v1_run.id}.",
        )
    v1_traces = [serialize_trace(t) for t in v1_trace_models]

    source_criteria = [
        {
            "name": c.name,
            "criterion_type": c.criterion_type,
            "description": c.description,
            "required": c.required,
            "weight": float(c.weight),
            "config": c.config or {},
        }
        for c in source_version.evaluation_criteria
    ]

    source_spec_dict = source_version.agent_spec or {}
    source_du = source_version.domain_understanding if isinstance(source_version.domain_understanding, dict) else {}
    parsed_source_spec = AgentSpec.model_validate(source_spec_dict)

    # Branch cleanly for declarative custom_spec agents (strict blind tune-only isolation)
    if parsed_source_spec.spec_mode == "custom_spec":
        tune_traces = [
            t for t in v1_traces if (t.get("input_summary") or {}).get("split") == "tune"
        ]
        if not tune_traces:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "No eligible 'tune' split traces exist for this custom agent run. "
                    "Assign at least one case to split='tune' before optimizing (validation cases are never used for tuning)."
                ),
            )
        has_validation_split = any(
            (t.get("input_summary") or {}).get("split") == "validation" for t in v1_traces
        )
        tune_only_metrics = calculate_metrics(tune_traces).model_dump()
        llm_service = LLMService()
        try:
            (
                diagnosis,
                v2_spec_obj,
                config_diff,
                change_summary,
                no_change,
                execution_mode,
                llm_notice,
                provenance,
            ) = optimize_custom_spec(
                v1_spec=parsed_source_spec,
                next_version_number=source_version.version_number + 1,
                tune_metrics=tune_only_metrics,
                tune_traces=tune_traces,
                feedback_text=payload.feedback,
                llm_service=llm_service,
            )
        except (CustomSpecError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except LLMInvocationError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

        v2_du = dict(source_du)
        if "llm_provenance" in v2_du:
            v2_du["creation_llm_provenance"] = v2_du.get("creation_llm_provenance") or v2_du["llm_provenance"]
        v2_du["llm_provenance"] = provenance

        v2_version, _ = repo.create_new_version(
            agent_id=agent_id,
            parent_version_id=source_version.id,
            agent_spec=v2_spec_obj.model_dump(),
            domain_understanding=v2_du,
            criteria=source_criteria,
            change_summary=change_summary,
            execution_mode=execution_mode,
        )
        v2_version = repo.get_version(agent_id, v2_version.id)
        assert v2_version is not None

        v2_run, _ = execute_benchmark_for_version(
            repo=repo,
            agent_id=agent_id,
            version=v2_version,
            run_type="optimization_eval",
        )
        workflow_steps = ["load_tune_traces", "diagnose_failures", "propose_custom_v2", "run_v2_tests"]
        feedback_event = repo.create_feedback_event(
            agent_id=agent_id,
            source_version_id=source_version.id,
            generated_version_id=v2_version.id,
            feedback_text=payload.feedback,
            diagnosis=diagnosis.model_dump(),
            proposed_changes={
                "change_summary": change_summary,
                "config_diff": [d.model_dump() for d in config_diff],
                "no_change_justified": no_change,
                "optimization_scope": "blind_tune_only" if has_validation_split else "single_split_in_sample",
                "llm_provenance": provenance,
            },
        )
        v1_metrics = v1_run.metrics or {}
        v2_metrics = v2_run.metrics or {}
        dataset_compatible, dataset_compat_detail = check_dataset_compatibility(v1_metrics, v2_metrics)
        deltas = [] if dataset_compatible is False else compute_metric_deltas(v1_metrics, v2_metrics)
        split_deltas = compute_split_deltas(v1_metrics, v2_metrics)
        overfit_flag, overfit_detail = evaluate_overfitting_signal(v1_metrics, v2_metrics)
        resp = OptimizeResponse(
            feedback_event_id=feedback_event.id,
            agent_id=agent_id,
            source_version_id=source_version.id,
            source_version_number=source_version.version_number,
            generated_version_id=v2_version.id,
            generated_version_number=v2_version.version_number,
            v1_run_id=v1_run.id,
            v2_run_id=v2_run.id,
            failure_diagnosis=diagnosis,
            v1_config=source_version.agent_spec,
            v2_config=v2_spec_obj.model_dump(),
            config_diff=config_diff,
            change_summary=change_summary,
            v1_metrics=v1_metrics,
            v2_metrics=v2_metrics,
            metric_deltas=deltas,
            execution_mode=execution_mode,
            llm_mode_notice=llm_notice,
            llm_provenance=provenance,
            workflow_steps_executed=workflow_steps,
            no_change_justified=no_change,
            optimization_scope="blind_tune_only" if has_validation_split else "single_split_in_sample",
            split_deltas=split_deltas,
            overfitting_warning=overfit_flag,
            overfitting_detail=overfit_detail,
            dataset_compatible=dataset_compatible,
            dataset_compatibility_detail=dataset_compat_detail,
        )
        idem_store.set(scope, eff_key, resp.model_dump(mode="json"))
        return resp

    registry = getattr(request.app.state, "domain_registry", None) or get_app_registry()
    try:
        bundle = registry.resolve_for_agent(
            domain_id=source_spec_dict.get("domain_id") or source_du.get("domain_id"),
            agent_domain=agent.domain,
            dataset_name=v1_run.dataset_name,
        )
    except DomainNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    llm_service = LLMService()
    graph = build_optimization_graph(llm_service=llm_service, registry=registry)

    try:
        state = graph.invoke(
            {
                "agent_id": str(agent_id),
                "domain_id": bundle.id,
                "source_version_number": source_version.version_number,
                "v1_spec": source_version.agent_spec,
                "v1_criteria": source_criteria,
                "v1_metrics": v1_run.metrics or {},
                "v1_traces": v1_traces,
                "feedback_text": payload.feedback,
                "workflow_steps_executed": [],
            }
        )
    except (DomainNotFoundError, ExecutionPlanError, ToolValidationError) as exc:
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

    diagnosis = FailureDiagnosis.model_validate(state["failure_diagnosis"])
    v2_spec = state["v2_spec"]
    config_diff = [ConfigDiffEntry.model_validate(d) for d in state.get("config_diff", [])]
    change_summary = state.get("change_summary", "")
    no_change = bool(state.get("no_change_justified", False))
    execution_mode = state.get("execution_mode", "deterministic_dev")
    llm_notice = state.get("llm_mode_notice", "")
    provenance = state.get("llm_provenance") or {}

    # Preserve V1's domain_understanding without mutating V1; attach V2 optimization provenance separately
    v2_du = dict(source_version.domain_understanding or {})
    if "llm_provenance" in v2_du:
        v2_du["creation_llm_provenance"] = v2_du.get("creation_llm_provenance") or v2_du["llm_provenance"]
    v2_du["llm_provenance"] = provenance

    # Persist V2 as a separate immutable version (NEVER overwrite V1)
    v2_version, _ = repo.create_new_version(
        agent_id=agent_id,
        parent_version_id=source_version.id,
        agent_spec=v2_spec,
        domain_understanding=v2_du,
        criteria=source_criteria,
        change_summary=change_summary,
        execution_mode=execution_mode,
    )
    # Reload with criteria relationship populated for execution
    v2_version = repo.get_version(agent_id, v2_version.id)
    assert v2_version is not None

    # Execute the exact same domain benchmark on V2
    v2_run, _ = execute_benchmark_for_version(
        repo=repo,
        agent_id=agent_id,
        version=v2_version,
        run_type="optimization_eval",
        registry=registry,
    )

    workflow_steps = list(state.get("workflow_steps_executed", [])) + ["run_v2_tests"]

    # Record feedback event transactionally
    feedback_event = repo.create_feedback_event(
        agent_id=agent_id,
        source_version_id=source_version.id,
        generated_version_id=v2_version.id,
        feedback_text=payload.feedback,
        diagnosis=diagnosis.model_dump(),
        proposed_changes={
            "change_summary": change_summary,
            "config_diff": [d.model_dump() for d in config_diff],
            "no_change_justified": no_change,
            "llm_provenance": provenance,
        },
    )

    v1_metrics = v1_run.metrics or {}
    v2_metrics = v2_run.metrics or {}
    dataset_compatible, dataset_compat_detail = check_dataset_compatibility(v1_metrics, v2_metrics)
    deltas = [] if dataset_compatible is False else compute_metric_deltas(v1_metrics, v2_metrics)

    log_event(
        logger,
        20,
        "agent_optimized",
        agent_id=str(agent_id),
        from_version=source_version.version_number,
        to_version=v2_version.version_number,
        v1_precision=v1_metrics.get("precision"),
        v2_precision=v2_metrics.get("precision"),
        v1_f1=v1_metrics.get("f1_score"),
        v2_f1=v2_metrics.get("f1_score"),
    )

    resp = OptimizeResponse(
        feedback_event_id=feedback_event.id,
        agent_id=agent_id,
        source_version_id=source_version.id,
        source_version_number=source_version.version_number,
        generated_version_id=v2_version.id,
        generated_version_number=v2_version.version_number,
        v1_run_id=v1_run.id,
        v2_run_id=v2_run.id,
        failure_diagnosis=diagnosis,
        v1_config=source_version.agent_spec,
        v2_config=v2_spec,
        config_diff=config_diff,
        change_summary=change_summary,
        v1_metrics=v1_metrics,
        v2_metrics=v2_metrics,
        metric_deltas=deltas,
        execution_mode=execution_mode,
        llm_mode_notice=llm_notice,
        llm_provenance=provenance,
        workflow_steps_executed=workflow_steps,
        no_change_justified=no_change,
        dataset_compatible=dataset_compatible,
        dataset_compatibility_detail=dataset_compat_detail,
    )
    idem_store.set(scope, eff_key, resp.model_dump(mode="json"))
    return resp


@router.get("/{agent_id}/feedback-events")
def list_feedback_events(agent_id: UUID, db: Session = Depends(get_db)) -> list[dict]:
    repo = D2ARepository(db)
    agent = repo.get_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Agent {agent_id} not found.")
    events = repo.list_feedback_events(agent_id)
    return [
        {
            "id": str(e.id),
            "agent_id": str(e.agent_id),
            "source_version_id": str(e.source_version_id),
            "generated_version_id": str(e.generated_version_id) if e.generated_version_id else None,
            "feedback_text": e.feedback_text,
            "diagnosis": e.diagnosis,
            "proposed_changes": e.proposed_changes,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        }
        for e in events
    ]
