"""Execution runs and observability trace endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from app.custom_agent.schemas import CustomSpecError
from app.db.repository import D2ARepository
from app.db.session import get_db
from app.domains.bootstrap import get_app_registry
from app.domains.contracts import DomainNotFoundError, ExecutionPlanError
from app.models.schemas import ExecutionRunResponse, ExecutionTraceResponse, RunBenchmarkRequest
from app.services.execution_service import execute_benchmark_for_version
from app.utils.logging import get_logger, log_event

router = APIRouter(tags=["Execution & Traces"])
logger = get_logger(__name__)


@router.post(
    "/agents/{agent_id}/versions/{version_id}/run-tests",
    response_model=ExecutionRunResponse,
    status_code=status.HTTP_201_CREATED,
)
def run_benchmark(
    agent_id: UUID,
    version_id: UUID,
    request: Request,
    payload: RunBenchmarkRequest | None = None,
    db: Session = Depends(get_db),
) -> ExecutionRunResponse:
    """Execute the domain's synthetic benchmark against the specified agent version."""
    repo = D2ARepository(db)
    version = repo.get_version(agent_id, version_id)
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version {version_id} not found for agent {agent_id}.",
        )

    registry = getattr(request.app.state, "domain_registry", None) or get_app_registry()
    run_type = payload.run_type if payload else "benchmark"
    try:
        run, _ = execute_benchmark_for_version(
            repo=repo,
            agent_id=agent_id,
            version=version,
            run_type=run_type,
            registry=registry,
        )
    except (DomainNotFoundError, ExecutionPlanError, CustomSpecError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    log_event(
        logger,
        20,
        "benchmark_completed",
        run_id=str(run.id),
        agent_id=str(agent_id),
        version_number=version.version_number,
        precision=(run.metrics or {}).get("precision"),
        recall=(run.metrics or {}).get("recall"),
        f1=(run.metrics or {}).get("f1_score"),
    )

    return ExecutionRunResponse.model_validate(run)


@router.get(
    "/agents/{agent_id}/versions/{version_id}/runs",
    response_model=list[ExecutionRunResponse],
)
def list_version_runs(
    agent_id: UUID, version_id: UUID, db: Session = Depends(get_db)
) -> list[ExecutionRunResponse]:
    repo = D2ARepository(db)
    version = repo.get_version(agent_id, version_id)
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version {version_id} not found for agent {agent_id}.",
        )
    runs = repo.list_runs_for_version(agent_id, version_id)
    return [ExecutionRunResponse.model_validate(r) for r in runs]


@router.get("/runs/{run_id}", response_model=ExecutionRunResponse)
def get_run(run_id: UUID, db: Session = Depends(get_db)) -> ExecutionRunResponse:
    repo = D2ARepository(db)
    run = repo.get_run(run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run {run_id} not found.")
    return ExecutionRunResponse.model_validate(run)


@router.get("/runs/{run_id}/traces", response_model=list[ExecutionTraceResponse])
def get_run_traces(
    run_id: UUID,
    outcome_filter: str | None = Query(
        default=None,
        alias="filter",
        pattern="^(all|passed|failed|fp|fn|missing_evidence)$",
    ),
    db: Session = Depends(get_db),
) -> list[ExecutionTraceResponse]:
    repo = D2ARepository(db)
    run = repo.get_run(run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run {run_id} not found.")
    effective_filter = None if outcome_filter in (None, "all") else outcome_filter
    traces = repo.get_traces(run_id, filter_mode=effective_filter)
    return [ExecutionTraceResponse.model_validate(t) for t in traces]
