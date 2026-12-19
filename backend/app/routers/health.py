"""Health and system status endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.db.session import check_database_connection
from app.domains.bootstrap import get_app_registry
from app.domains.contracts import DomainNotFoundError
from app.master_agent.tools_registry import list_registered_tools
from app.models.schemas import HealthResponse
from app.services.llm_service import LLMService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    db_status = check_database_connection()
    llm_status = LLMService().get_status()
    registry = getattr(request.app.state, "domain_registry", None) or get_app_registry()
    domains = registry.list_metadata()
    all_tools = registry.list_tools()

    domain_datasets: list[dict] = []
    all_loaded = bool(domains)
    total_cases = 0
    for dm in domains:
        try:
            meta, _ = registry.get(dm.id).dataset_loader()
            domain_datasets.append({"domain_id": dm.id, "loaded": True, **meta})
            total_cases += int(meta.get("case_count", 0))
        except Exception as exc:
            all_loaded = False
            domain_datasets.append({"domain_id": dm.id, "loaded": False, "error": str(exc)})

    dataset_status: dict = {
        "loaded": all_loaded,
        "domains_loaded": sum(1 for d in domain_datasets if d.get("loaded")),
        "total_cases": total_cases,
        "datasets": domain_datasets,
    }
    if domain_datasets and domain_datasets[0].get("loaded"):
        primary = domain_datasets[0]
        dataset_status["dataset_name"] = primary.get("dataset_name")
        dataset_status["case_count"] = primary.get("case_count")
        dataset_status["positive_count"] = primary.get("positive_count")
        dataset_status["negative_count"] = primary.get("negative_count")

    if db_status.get("connected") and db_status.get("schema_initialized") and dataset_status.get("loaded"):
        overall = "ok" if llm_status.get("configured") else "degraded"
    else:
        overall = "degraded"

    return HealthResponse(
        status=overall,
        database=db_status,
        llm=llm_status,
        dataset=dataset_status,
        domains_registered=len(domains),
        tools_registered=len(all_tools),
        synthetic_disclosure=(
            "Benchmarks use synthetic prototype datasets per registered domain. "
            "Results are not field-validated real-world conclusions."
        ),
    )


@router.get("/tools")
def get_registered_tools(
    domain_id: str | None = Query(default=None, description="Optional domain_id filter"),
) -> dict:
    """Expose allowlisted tool registry metadata for transparency."""
    try:
        return {"tools": list_registered_tools(domain_id=domain_id)}
    except DomainNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
