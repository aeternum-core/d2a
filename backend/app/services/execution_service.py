"""Domain-agnostic execution engine running registered LangGraph agents against domain datasets."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any
from uuid import UUID

from app.config import get_settings
from app.custom_agent.engine import run_custom_agent_case
from app.custom_agent.schemas import CustomSpecError, CustomSpecProfile, DatasetValidationResult
from app.db.repository import D2ARepository
from app.domains.bootstrap import get_app_registry
from app.domains.contracts import DomainBundle, plan_tool_execution
from app.domains.registry import DomainRegistry
from app.master_agent.graph import build_execution_graph
from app.models.database_models import AgentVersionModel, ExecutionRunModel
from app.models.schemas import AgentSpec
from app.services.evaluation_service import evaluate_trace_criteria
from app.services.metrics_service import calculate_metrics, calculate_split_metrics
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


def _has_missing_critical_input(case_dict: dict[str, Any], bundle: DomainBundle) -> bool:
    for field_name in bundle.label_config.critical_input_fields:
        val = case_dict.get(field_name)
        if val is None or (isinstance(val, list) and len(val) == 0):
            return True
    return False


def _execute_custom_spec_benchmark(
    *,
    repo: D2ARepository,
    agent_id: UUID,
    version: AgentVersionModel,
    agent_spec: AgentSpec,
    du: dict[str, Any],
    run_type: str = "benchmark",
) -> tuple[ExecutionRunModel, list[dict[str, Any]]]:
    """Execute a validated custom_spec agent against its persisted dataset bundle."""
    settings = get_settings()
    if agent_spec.custom_profile is None:
        raise CustomSpecError("custom_spec AgentSpec is missing custom_profile.")
    profile: CustomSpecProfile = agent_spec.custom_profile

    raw_bundle = du.get("dataset_bundle")
    if not raw_bundle:
        raise CustomSpecError(
            "No validated dataset_bundle attached to this custom agent version. "
            "Validate or generate a dataset before running benchmark execution."
        )
    bundle = DatasetValidationResult.model_validate(raw_bundle)

    # Pre-run gate: NEVER create an execution run for an invalid/non-ready or unlabeled dataset
    if not bundle.execution_ready or bundle.invalid_rows > 0 or not bundle.rows:
        raise CustomSpecError(
            f"Dataset is not execution-ready ({bundle.invalid_rows} invalid row(s) of {bundle.total_rows}). "
            "Fix validation errors before running benchmarks."
        )
    for row in bundle.rows:
        if not row.valid:
            raise CustomSpecError(
                f"Dataset is not execution-ready: persisted row '{row.case_id}' (index {row.row_index}) is marked invalid."
            )
        if row.errors:
            raise CustomSpecError(
                f"Dataset is not execution-ready: persisted row '{row.case_id}' (index {row.row_index}) "
                f"has {len(row.errors)} validation error(s)."
            )
    unlabeled = [r.case_id for r in bundle.rows if r.label is None]
    if unlabeled:
        raise CustomSpecError(
            f"Supervised benchmark execution requires boolean labels for all cases; "
            f"missing label(s) on: {', '.join(unlabeled[:10])}."
        )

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

    dataset_name = f"custom_{bundle.source_type}_{bundle.dataset_fingerprint[:12]}"
    run = repo.create_run(
        agent_id=agent_id,
        agent_version_id=version.id,
        run_type=run_type,
        dataset_name=dataset_name,
        dataset_case_count=len(bundle.rows),
        execution_mode="custom_spec_capabilities",
    )

    param_overrides = dict(agent_spec.thresholds or {})
    traces: list[dict[str, Any]] = []
    suite_start = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for row in bundle.rows:
                case_dict = dict(row.normalized_record)
                entity_id = str(case_dict.get(profile.entity_id_field) or row.case_id)
                entity_name = (
                    str(case_dict.get(profile.entity_name_field) or entity_id)
                    if profile.entity_name_field
                    else entity_id
                )
                ground_truth = bool(row.label)

                input_summary = {
                    **dict(row.display_record),
                    "case_id": row.case_id,
                    "split": row.split,
                    "entity_display_name": entity_name,
                    "location_name": entity_name,
                }

                case_start = time.perf_counter()
                try:
                    future = pool.submit(
                        run_custom_agent_case,
                        profile=profile,
                        case=case_dict,
                        parameter_overrides=param_overrides,
                    )
                    res = future.result(timeout=settings.tool_execution_timeout_seconds)
                    latency_ms = round((time.perf_counter() - case_start) * 1000.0, 3)

                    predicted = res["predicted_label"]
                    tools_invoked = res["tools_invoked"]
                    tool_outputs = res["tool_outputs"]
                    report = res["evidence_report"]
                    missing_flags = res["missing_data_flags"]
                    critical_missing = bool(row.missing_fields) or bool(res["uncertainty_flagged"])

                    criterion_results = evaluate_trace_criteria(
                        criteria=criteria_dicts,
                        tools_invoked=tools_invoked,
                        tool_outputs=tool_outputs,
                        evidence_report=report,
                        missing_data_flags=missing_flags,
                        ground_truth=ground_truth,
                        predicted_label=predicted,
                        has_missing_critical_input=critical_missing,
                        default_required_keys=(
                            "summary",
                            "findings",
                            "evidence_references",
                            "alternative_hypotheses",
                            "missing_data_flags",
                        ),
                    )
                    applicable_results = [cr for cr in criterion_results if cr.applicable]
                    all_passed = all(cr.passed for cr in applicable_results)

                    traces.append(
                        {
                            "case_id": row.case_id,
                            "location_id": entity_id,
                            "ground_truth": ground_truth,
                            "predicted_label": predicted,
                            "outcome": _classify_outcome(ground_truth, predicted),
                            "input_summary": input_summary,
                            "tools_invoked": tools_invoked,
                            "tool_outputs": tool_outputs,
                            "evidence_report": report,
                            "missing_data_flags": missing_flags,
                            "criterion_results": [cr.model_dump() for cr in criterion_results],
                            "all_criteria_passed": all_passed,
                            "has_missing_evidence": critical_missing,
                            "unsupported_claims_count": int(res["unsupported_claims_count"]),
                            "latency_ms": latency_ms,
                            "error_message": None,
                        }
                    )
                except FuturesTimeoutError:
                    latency_ms = round((time.perf_counter() - case_start) * 1000.0, 3)
                    traces.append(
                        {
                            "case_id": row.case_id,
                            "location_id": entity_id,
                            "ground_truth": ground_truth,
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
                    traces.append(
                        {
                            "case_id": row.case_id,
                            "location_id": entity_id,
                            "ground_truth": ground_truth,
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
        metrics_dict["spec_mode"] = "custom_spec"
        metrics_dict["dataset_source_type"] = bundle.source_type
        metrics_dict["dataset_fingerprint"] = {
            "sha256": bundle.dataset_fingerprint,
            "schema_version": bundle.schema_version,
            "case_count": bundle.total_rows,
            "source_type": bundle.source_type,
            "split_counts": bundle.split_counts,
            "split_strategy": bundle.split_strategy,
            "split_disclosure": bundle.split_disclosure,
        }
        metrics_dict["split_metrics"] = calculate_split_metrics(traces)
        metrics_dict["benchmark_disclosure"] = bundle.disclosure
        metrics_dict["external_integration_disclosure"] = profile.external_integration_disclosure
        metrics_dict["llm_provenance"] = {
            "provider": "custom_spec_capabilities",
            "mode": "deterministic_tools",
            "model_requested": None,
            "model_id": None,
            "task_profile": "deterministic_execution",
            "failover_triggered": False,
            "retry_count": 0,
            "attempt_chain": [],
            "usage_available": False,
            "estimated_cost_inr": 0.0,
            "cost_available": True,
            "cost_source": "deterministic_no_llm",
            "cost_is_estimate": False,
            "latency_ms": total_duration_ms,
            "call_count": 0,
            "attempts_total": 0,
            "note": "Custom declarative capabilities executed deterministically; zero LLM calls made.",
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


def execute_benchmark_for_version(
    *,
    repo: D2ARepository,
    agent_id: UUID,
    version: AgentVersionModel,
    run_type: str = "benchmark",
    registry: DomainRegistry | None = None,
) -> tuple[ExecutionRunModel, list[dict[str, Any]]]:
    """Execute a domain's benchmark dataset against an AgentVersion and persist run + traces."""
    settings = get_settings()
    reg = registry or get_app_registry()
    agent_spec = AgentSpec.model_validate(version.agent_spec)
    du = version.domain_understanding if isinstance(version.domain_understanding, dict) else {}

    if agent_spec.spec_mode == "custom_spec":
        return _execute_custom_spec_benchmark(
            repo=repo,
            agent_id=agent_id,
            version=version,
            agent_spec=agent_spec,
            du=du,
            run_type=run_type,
        )

    bundle = reg.resolve_for_agent(
        domain_id=agent_spec.domain_id or du.get("domain_id"),
        agent_domain=agent_spec.domain,
    )
    metadata, test_cases = bundle.dataset_loader()
    ordered_plugins = plan_tool_execution(
        bundle.tools,
        selected_tool_ids=agent_spec.selected_tools or [p.meta.tool_id for p in bundle.tools],
        domain_id=bundle.id,
    )
    selected_tools = [p.meta.tool_id for p in ordered_plugins]
    thresholds = dict(agent_spec.thresholds or {})
    label_cfg = bundle.label_config
    missing_flag_keys = set(label_cfg.missing_flag_keys)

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

    graph = build_execution_graph(bundle=bundle, registry=reg)
    traces: list[dict[str, Any]] = []
    suite_start = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for case_obj in test_cases:
                case_dict = case_obj.model_dump()
                case_id = str(case_dict["case_id"])
                entity_id = str(case_dict[label_cfg.entity_id_field])
                ground_truth = bool(case_dict[label_cfg.ground_truth_field])

                input_summary = dict(case_dict)
                if label_cfg.entity_name_field and "location_name" not in input_summary:
                    input_summary["location_name"] = case_dict.get(label_cfg.entity_name_field, entity_id)

                case_start = time.perf_counter()
                try:
                    future = pool.submit(
                        graph.invoke,
                        {
                            "domain_id": bundle.id,
                            "test_case": case_dict,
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

                    critical_missing = _has_missing_critical_input(case_dict, bundle)
                    criterion_results = evaluate_trace_criteria(
                        criteria=criteria_dicts,
                        tools_invoked=tools_invoked,
                        tool_outputs=tool_outputs,
                        evidence_report=report,
                        missing_data_flags=missing_flags,
                        ground_truth=ground_truth,
                        predicted_label=predicted,
                        has_missing_critical_input=critical_missing,
                        default_required_keys=bundle.evaluation_config.default_required_output_keys,
                    )
                    applicable_results = [cr for cr in criterion_results if cr.applicable]
                    all_passed = all(cr.passed for cr in applicable_results)
                    unsupported_count = len(report.get("unsupported_claims", []))
                    has_missing_evidence = critical_missing or bool(
                        missing_flag_keys.intersection(missing_flags)
                    )

                    traces.append(
                        {
                            "case_id": case_id,
                            "location_id": entity_id,
                            "ground_truth": ground_truth,
                            "predicted_label": predicted,
                            "outcome": _classify_outcome(ground_truth, predicted),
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
                            "case_id": case_id,
                            "location_id": entity_id,
                            "ground_truth": ground_truth,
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
                    logger.warning("Case %s failed during benchmark: %s", case_id, exc)
                    traces.append(
                        {
                            "case_id": case_id,
                            "location_id": entity_id,
                            "ground_truth": ground_truth,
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
        metrics_dict["domain_id"] = bundle.id
        metrics_dict["benchmark_disclosure"] = bundle.dataset_disclosure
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
