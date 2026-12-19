"""Deterministic execution engine for Custom / Any-Domain declarative agents.

Executes allowlisted generic capabilities in topological `depends_on` order and
returns a structured dict aligned with D2A `execution_traces` and `evaluation_service`.
"""

from __future__ import annotations

import time
from typing import Any

from app.custom_agent.capabilities import CAPABILITY_DISPATCH
from app.custom_agent.schemas import (
    CustomSpecError,
    CustomSpecProfile,
    _check_value_against_param_type,
    plan_capability_execution,
)


def resolve_parameters(
    profile: CustomSpecProfile,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge and strictly validate parameter overrides against ParameterDefinitions."""
    param_map = {p.key: p for p in profile.parameters}
    resolved = {p.key: p.default for p in profile.parameters}

    if not overrides:
        return resolved

    unknown = sorted(set(overrides.keys()) - set(param_map.keys()))
    if unknown:
        raise CustomSpecError(
            f"Unknown parameter override(s): {', '.join(unknown)}."
        )

    for key, raw_val in overrides.items():
        pdef = param_map[key]
        resolved[key] = _check_value_against_param_type(
            raw_val,
            pdef.param_type,
            field_name=f"parameter '{key}'",
            minimum=pdef.minimum,
            maximum=pdef.maximum,
            enum_values=pdef.enum_values,
        )
    return resolved


def run_custom_agent_case(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameter_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a CustomSpecProfile deterministically against one input case dict."""
    if not isinstance(case, dict):
        raise CustomSpecError(f"Case input must be a dict, got {type(case).__name__}.")

    parameters = resolve_parameters(profile, parameter_overrides)
    ordered_steps = plan_capability_execution(profile.capabilities_plan)

    start = time.perf_counter()
    step_outputs: dict[str, Any] = {}
    tools_invoked: list[str] = []
    report_output: dict[str, Any] | None = None

    for step in ordered_steps:
        missing_deps = [dep for dep in step.depends_on if dep not in step_outputs]
        if missing_deps:
            raise CustomSpecError(
                f"Step '{step.step_id}' cannot execute; missing upstream output(s): "
                f"{', '.join(missing_deps)}."
            )

        cap_fn = CAPABILITY_DISPATCH.get(step.capability_id)
        if cap_fn is None:
            raise CustomSpecError(f"Unsupported capability_id '{step.capability_id}'.")

        out = cap_fn(
            profile=profile,
            case=case,
            parameters=parameters,
            upstream=step_outputs,
            step_config=step.config,
        )
        step_outputs[step.step_id] = out
        tools_invoked.append(step.capability_id)
        if step.capability_id == "generate_structured_report":
            report_output = out

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

    if report_output is None:
        # Never fabricate a clear/safe report when reporting step was omitted
        rule_out = next(
            (v for v in step_outputs.values() if isinstance(v, dict) and v.get("capability_id") == "evaluate_declarative_rules"),
            None,
        )
        missing_flags = sorted(
            {
                flag
                for out in step_outputs.values()
                if isinstance(out, dict)
                for flag in out.get("missing_data_flags", [])
            }
        )
        uncertainty = bool(
            missing_flags
            or any(
                isinstance(out, dict) and out.get("uncertainty_flagged", False)
                for out in step_outputs.values()
            )
            or rule_out is None
        )
        report_output = {
            "summary": "Custom agent completed without a generate_structured_report step; manual review advised.",
            "findings": list(rule_out.get("findings", [])) if rule_out else [],
            "evidence_references": [],
            "missing_data_flags": missing_flags,
            "uncertainty_flagged": uncertainty,
            "unsupported_claims": [],
            "alternative_hypotheses": [],
            profile.target_label_field: bool(rule_out.get("predicted_label", False)) if rule_out else False,
        }

    predicted = (
        bool(report_output[profile.target_label_field])
        if profile.target_label_field in report_output
        else None
    )
    return {
        "spec_mode": "custom_spec",
        "execution_order": [s.step_id for s in ordered_steps],
        "tools_invoked": tools_invoked,
        "tool_outputs": step_outputs,
        "evidence_report": report_output,
        "predicted_label": predicted,
        "missing_data_flags": list(report_output.get("missing_data_flags", [])),
        "uncertainty_flagged": bool(report_output.get("uncertainty_flagged", False)),
        "unsupported_claims_count": len(report_output.get("unsupported_claims", [])),
        "resolved_parameters": parameters,
        "latency_ms": elapsed_ms,
    }
