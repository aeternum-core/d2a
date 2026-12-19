"""Execution engine running the LangGraph specialized agent against the 12-case benchmark."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any
from uuid import UUID

from app.config import get_settings
from app.db.repository import D2ARepository
from app.master_agent.graph import build_execution_graph
from app.master_agent.tools_registry import validate_tool_selection
from app.models.database_models import AgentVersionModel, ExecutionRunModel
from app.models.schemas import AgentSpec, WaterloggingTestCase
from app.services.dataset_service import load_benchmark_dataset
from app.services.evaluation_service import evaluate_trace_criteria
from app.services.metrics_service import calculate_metrics
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _classify_outcome(ground_truth: bool, predicted: bool | None) -> str:
    if predicted is None:
        return "ERROR"
    if ground_truth and predicted:
        return "TP"
    if not ground_truth and not predicted:
        return "TN"
    if not ground_truth and predicted:
        return "FP"
    return "FN"


def _has_missing_critical_input(case: WaterloggingTestCase) -> bool:
    return (
        case.runoff_demand_m3_s is None
        or case.culvert_capacity_m3_s is None
        or case.blockage_ratio is None
        or case.drainage_connected is None
        or case.slope_percent is None
    )


def execute_benchmark_for_version(
    *,
    repo: D2ARepository,
    agent_id: UUID,
    version: AgentVersionModel,
    run_type: str = "benchmark",
) -> tuple[ExecutionRunModel, list[dict[str, Any]]]:
    """Execute all 12 benchmark cases against an AgentVersion and persist run + traces."""
    settings = get_settings()
    metadata, test_cases = load_benchmark_dataset()
    agent_spec = AgentSpec.model_validate(version.agent_spec)
    selected_tools = validate_tool_selection(agent_spec.selected_tools)
    thresholds = agent_spec.thresholds.model_dump()

    criteria_dicts = [
        {
            "id": str(c.id),
            "name": c.name,
            "criterion_type": c.criterion_type,
            "description": c.description,
            "required": c.required,
            "weight": float(c.weight),
            "config": c.config or {},
        }
        for c in version.evaluation_criteria
    ]

    run = repo.create_run(
        agent_id=agent_id,
        agent_version_id=version.id,
        run_type=run_type,
        dataset_name=metadata["dataset_name"],
        dataset_case_count=len(test_cases),
        execution_mode="deterministic_tools",
    )

    graph = build_execution_graph()
    traces: list[dict[str, Any]] = []
    suite_start = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for case in test_cases:
                case_start = time.perf_counter()
                input_summary = {
                    "case_id": case.case_id,
                    "location_id": case.location_id,
                    "location_name": case.location_name,
                    "rainfall_intensity_mm_hr": case.rainfall_intensity_mm_hr,
                    "rainfall_duration_hr": case.rainfall_duration_hr,
                    "slope_percent": case.slope_percent,
                    "local_depression_cm": case.local_depression_cm,
                    "runoff_demand_m3_s": case.runoff_demand_m3_s,
                    "culvert_capacity_m3_s": case.culvert_capacity_m3_s,
                    "blockage_ratio": case.blockage_ratio,
                    "drainage_connected": case.drainage_connected,
                    "site_photo_available": case.site_photo_available,
                    "label_rationale": case.label_rationale,
                }
                try:
                    future = pool.submit(
                        graph.invoke,
                        {
                            "test_case": case.model_dump(),
                            "agent_spec": agent_spec.model_dump(),
                            "selected_tools": selected_tools,
                            "thresholds": thresholds,
                        },
                    )
                    state = future.result(timeout=settings.tool_execution_timeout_seconds)
                    latency_ms = round((time.perf_counter() - case_start) * 1000.0, 3)

                    predicted = state.get("predicted_label")
                    tools_invoked = state.get("tools_invoked", [])
                    tool_outputs = state.get("tool_outputs", {})
                    report = state.get("evidence_report", {})
                    missing_flags = state.get("missing_data_flags", [])

                    critical_missing = _has_missing_critical_input(case)
                    criterion_results = evaluate_trace_criteria(
                        criteria=criteria_dicts,
                        tools_invoked=tools_invoked,
                        tool_outputs=tool_outputs,
                        evidence_report=report,
                        missing_data_flags=missing_flags,
                        ground_truth=case.is_bottleneck,
                        predicted_label=predicted,
                        has_missing_critical_input=critical_missing,
                    )
                    applicable_results = [cr for cr in criterion_results if cr.applicable]
                    all_passed = all(cr.passed for cr in applicable_results)
                    unsupported_count = len(report.get("unsupported_claims", []))
                    has_missing_evidence = critical_missing or len(missing_flags) > 0 and (
                        "drainage_connected" in missing_flags
                        or "culvert_capacity_m3_s" in missing_flags
                        or "runoff_demand_m3_s" in missing_flags
                        or "slope_percent" in missing_flags
                    )

                    traces.append(
                        {
                            "case_id": case.case_id,
                            "location_id": case.location_id,
                            "ground_truth": case.is_bottleneck,
                            "predicted_label": predicted,
                            "outcome": _classify_outcome(case.is_bottleneck, predicted),
                            "input_summary": input_summary,
                            "tools_invoked": tools_invoked,
                            "tool_outputs": tool_outputs,
                            "evidence_report": report,
                            "missing_data_flags": missing_flags,
                            "criterion_results": [cr.model_dump() for cr in criterion_results],
                            "all_criteria_passed": all_passed,
                            "has_missing_evidence": has_missing_evidence,
                            "unsupported_claims_count": unsupported_count,
                            "latency_ms": latency_ms,
                            "error_message": None,
                        }
                    )
                except FuturesTimeoutError:
                    latency_ms = round((time.perf_counter() - case_start) * 1000.0, 3)
                    traces.append(
                        {
                            "case_id": case.case_id,
                            "location_id": case.location_id,
                            "ground_truth": case.is_bottleneck,
                            "predicted_label": None,
                            "outcome": "ERROR",
                            "input_summary": input_summary,
                            "tools_invoked": [],
                            "tool_outputs": {},
                            "evidence_report": {},
                            "missing_data_flags": [],
                            "criterion_results": [],
                            "all_criteria_passed": False,
                            "has_missing_evidence": True,
                            "unsupported_claims_count": 0,
                            "latency_ms": latency_ms,
                            "error_message": f"Execution exceeded timeout of {settings.tool_execution_timeout_seconds}s.",
                        }
                    )
                except Exception as exc:
                    latency_ms = round((time.perf_counter() - case_start) * 1000.0, 3)
                    logger.warning("Case %s failed during benchmark: %s", case.case_id, exc)
                    traces.append(
                        {
                            "case_id": case.case_id,
                            "location_id": case.location_id,
                            "ground_truth": case.is_bottleneck,
                            "predicted_label": None,
                            "outcome": "ERROR",
                            "input_summary": input_summary,
                            "tools_invoked": [],
                            "tool_outputs": {},
                            "evidence_report": {},
                            "missing_data_flags": [],
                            "criterion_results": [],
                            "all_criteria_passed": False,
                            "has_missing_evidence": True,
                            "unsupported_claims_count": 0,
                            "latency_ms": latency_ms,
                            "error_message": str(exc),
                        }
                    )

        total_duration_ms = round((time.perf_counter() - suite_start) * 1000.0, 3)
        metrics = calculate_metrics(
            traces,
            total_duration_ms=total_duration_ms,
            estimated_cost_inr=0.0,
            cost_source="deterministic_tool_only",
        )
        metrics_dict = metrics.model_dump()
        metrics_dict["version_number"] = version.version_number
        metrics_dict["llm_provenance"] = {
            "provider": "deterministic_tools",
            "mode": "deterministic_tools",
            "model_requested": None,
            "model_id": None,
            "task_profile": "deterministic_execution",
            "failover_triggered": False,
            "retry_count": 0,
            "attempt_chain": [],
            "usage_available": False,
            "input_tokens": None,
            "output_tokens": None,
            "thinking_tokens": None,
            "total_tokens": None,
            "estimated_cost_inr": 0.0,
            "cost_available": True,
            "cost_source": "deterministic_no_llm",
            "cost_is_estimate": False,
            "latency_ms": total_duration_ms,
            "call_count": 0,
            "attempts_total": 0,
            "note": "Benchmark execution invokes deterministic Python tools only; zero LLM calls made.",
        }

        completed_run = repo.complete_run(
            run_id=run.id,
            agent_version_id=version.id,
            metrics=metrics_dict,
            traces=traces,
            duration_ms=total_duration_ms,
        )
        return completed_run, traces
    except Exception as exc:
        total_duration_ms = round((time.perf_counter() - suite_start) * 1000.0, 3)
        repo.fail_run(run.id, str(exc), duration_ms=total_duration_ms)
        raise
