"""FastAPI entrypoint for the D2A (Domain-to-Agent) AI Platform."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db.session import DatabaseConfigurationError, init_schema_from_sql
from app.domains.bootstrap import init_app_registry
from app.routers import agents, custom_agents, domains, health, optimize, runs
from app.utils.logging import configure_logging, get_logger

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    logger.info("Starting D2A AI Platform API (env=%s)", settings.app_env)
    registry = init_app_registry()
    fastapi_app.state.domain_registry = registry
    domain_ids = [m.id for m in registry.list_metadata()]
    logger.info(
        "DomainRegistry initialized: %d domains (%s), %d tools",
        len(domain_ids),
        ", ".join(domain_ids),
        len(registry.list_tools()),
    )
    llm_mode, llm_notice = settings.resolve_llm_provider()
    logger.info("LLM mode=%s — %s", llm_mode, llm_notice)
    if settings.auto_init_db and settings.normalized_database_url:
        try:
            init_schema_from_sql()
        except Exception as exc:
            logger.error("AUTO_INIT_DB failed: %s", exc)
    yield
    logger.info("Shutting down D2A AI Platform API")


app = FastAPI(
    title="D2A (Domain-to-Agent) AI Platform API",
    description=(
        "REST API powering the Master Agent lifecycle: Build -> Evaluate -> Diagnose -> "
        "Improve -> Compare -> Approve. Uses deterministic engineering tools and PostgreSQL persistence."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "http method=%s path=%s status=%d duration_ms=%.1f",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.exception_handler(DatabaseConfigurationError)
async def db_config_exception_handler(_request: Request, exc: DatabaseConfigurationError):
    return JSONResponse(
        status_code=503,
        content={
            "detail": str(exc),
            "error_type": "database_configuration_error",
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled API exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"Internal server error: {exc}",
            "error_type": "internal_server_error",
        },
    )


app.include_router(health.router)
app.include_router(domains.router)
app.include_router(custom_agents.router)
app.include_router(agents.router)
app.include_router(runs.router)
app.include_router(optimize.router)
