"""Health and system status endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.db.session import check_database_connection
from app.master_agent.tools_registry import list_registered_tools
from app.models.schemas import HealthResponse
from app.services.dataset_service import load_benchmark_dataset
from app.services.llm_service import LLMService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    db_status = check_database_connection()
    llm_status = LLMService().get_status()
    try:
        dataset_meta, _ = load_benchmark_dataset()
        dataset_status = {"loaded": True, **dataset_meta}
    except Exception as exc:
        dataset_status = {"loaded": False, "error": str(exc)}

    if db_status.get("connected") and db_status.get("schema_initialized") and dataset_status.get("loaded"):
        overall = "ok" if llm_status.get("configured") else "degraded"
    elif db_status.get("connected"):
        overall = "degraded"
    else:
        overall = "degraded"

    return HealthResponse(
        status=overall,
        database=db_status,
        llm=llm_status,
        dataset=dataset_status,
        tools_registered=len(list_registered_tools()),
        synthetic_disclosure=(
            "Benchmark uses a 12-case synthetic engineering dataset for prototype validation. "
            "Results are not field-validated engineering conclusions."
        ),
    )


@router.get("/tools")
def get_registered_tools() -> dict:
    """Expose allowlisted tool registry metadata for transparency."""
    return {"tools": list_registered_tools()}
