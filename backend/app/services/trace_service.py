"""Trace serialization helpers for API and optimization workflows."""

from __future__ import annotations

from typing import Any

from app.models.database_models import AgentVersionModel, ExecutionRunModel, ExecutionTraceModel


def serialize_trace(trace: ExecutionTraceModel) -> dict[str, Any]:
    return {
        "id": str(trace.id),
        "run_id": str(trace.run_id),
        "case_id": trace.case_id,
        "location_id": trace.location_id,
        "ground_truth": trace.ground_truth,
        "predicted_label": trace.predicted_label,
        "outcome": trace.outcome,
        "input_summary": trace.input_summary,
        "tools_invoked": trace.tools_invoked,
        "tool_outputs": trace.tool_outputs,
        "evidence_report": trace.evidence_report,
        "missing_data_flags": trace.missing_data_flags,
        "criterion_results": trace.criterion_results,
        "all_criteria_passed": trace.all_criteria_passed,
        "has_missing_evidence": trace.has_missing_evidence,
        "unsupported_claims_count": trace.unsupported_claims_count,
        "latency_ms": trace.latency_ms,
        "error_message": trace.error_message,
        "created_at": trace.created_at.isoformat() if trace.created_at else None,
    }


def serialize_run_summary(run: ExecutionRunModel | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "id": str(run.id),
        "agent_id": str(run.agent_id),
        "agent_version_id": str(run.agent_version_id),
        "run_type": run.run_type,
        "dataset_name": run.dataset_name,
        "dataset_case_count": run.dataset_case_count,
        "status": run.status,
        "metrics": run.metrics or {},
        "execution_mode": run.execution_mode,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "duration_ms": run.duration_ms,
        "error_message": run.error_message,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }


def serialize_version_detail(version: AgentVersionModel) -> dict[str, Any]:
    completed_runs = [r for r in (version.runs or []) if r.status == "completed"]
    completed_runs.sort(key=lambda r: r.created_at, reverse=True)
    latest = completed_runs[0] if completed_runs else None

    du = version.domain_understanding or {}
    provenance = du.get("llm_provenance") if isinstance(du, dict) else None
    return {
        "id": version.id,
        "agent_id": version.agent_id,
        "version_number": version.version_number,
        "parent_version_id": version.parent_version_id,
        "agent_spec": version.agent_spec,
        "domain_understanding": du,
        "change_summary": version.change_summary,
        "status": version.status,
        "execution_mode": version.execution_mode,
        "created_at": version.created_at,
        "approved_at": version.approved_at,
        "evaluation_criteria": [
            {
                "id": c.id,
                "agent_version_id": c.agent_version_id,
                "name": c.name,
                "criterion_type": c.criterion_type,
                "description": c.description,
                "required": c.required,
                "weight": float(c.weight),
                "config": c.config or {},
                "created_at": c.created_at,
            }
            for c in (version.evaluation_criteria or [])
        ],
        "latest_run": serialize_run_summary(latest),
        "llm_provenance": provenance,
    }
