"""Safe read-only domain discovery API endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from app.domains.bootstrap import get_app_registry
from app.models.schemas import DomainsListResponse

router = APIRouter(tags=["Domains"])


@router.get("/domains", response_model=DomainsListResponse)
def list_domains(request: Request) -> DomainsListResponse:
    """Expose public, JSON-serializable metadata for all registered domains.

    Never exposes Python callables, tool handlers, internal schema classes,
    secrets, or LLM provider configuration. Does not mutate the registry.
    """
    registry = getattr(request.app.state, "domain_registry", None) or get_app_registry()
    try:
        metadata_list = registry.list_metadata()
        enriched: list[dict] = []
        for meta in metadata_list:
            case_count = meta.dataset_case_count
            try:
                bundle = registry.get(meta.id)
                ds_meta, _ = bundle.dataset_loader()
                case_count = int(ds_meta.get("case_count", 0))
            except Exception:
                case_count = meta.dataset_case_count
            entry = meta.model_dump(mode="json")
            entry["dataset_case_count"] = case_count
            enriched.append(entry)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve registered domain metadata.",
        ) from exc

    return DomainsListResponse(domains=enriched)
