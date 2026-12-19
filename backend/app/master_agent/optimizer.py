"""Domain-agnostic Master Agent Optimizer.

Delegates trace compaction, deterministic failure diagnosis, and V2 threshold
proposals to the selected DomainBundle's optimization hooks while validating all
tool lists and threshold dictionaries strictly against domain contracts.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from app.custom_agent.engine import resolve_parameters
from app.custom_agent.schemas import CustomSpecError, CustomSpecProfile
from app.domains.contracts import DomainBundle, plan_tool_execution, validate_model_payload
from app.master_agent.prompts import (
    FAILURE_DIAGNOSIS_SYSTEM_PROMPT,
    PROPOSE_V2_SYSTEM_PROMPT,
)
from app.models.schemas import (
    AgentSpec,
    ConfigDiffEntry,
    FailureDiagnosis,
)
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMService


class ProposedV2Changes(BaseModel):
    thresholds: dict[str, Any] = Field(default_factory=dict)
    decision_rules: list[str] = Field(default_factory=list)
    additional_constraints: list[str] = Field(default_factory=list)
    instructions_addendum: str = ""
    change_summary: str
    field_rationales: dict[str, str] = Field(default_factory=dict)
    no_change_justified: bool = False


def diagnose_failures(
    *,
    v1_spec: AgentSpec,
    v1_metrics: dict[str, Any],
    v1_traces: list[dict[str, Any]],
    feedback_text: str,
    bundle: DomainBundle,
    llm_service: LLMService | None = None,
) -> tuple[FailureDiagnosis, str, str, dict[str, Any]]:
    """Diagnose execution failures from real traces and user feedback using domain hooks."""
    service = llm_service or LLMService()
    compact_traces = [bundle.optimization_hooks.extract_compact_trace(t) for t in v1_traces]

    result = service.generate_structured(
        system_prompt=FAILURE_DIAGNOSIS_SYSTEM_PROMPT,
        user_prompt=(
            f"Domain: {bundle.name} (id={bundle.id})\n\n"
            f"Source AgentSpec thresholds:\n{json.dumps(v1_spec.thresholds, indent=2)}\n\n"
            f"Source metrics:\n{v1_metrics}\n\n"
            f"Execution traces:\n{compact_traces}\n\n"
            f"User feedback:\n{feedback_text}"
        ),
        response_model=FailureDiagnosis,
        task_profile=TaskProfile.REASONING_HEAVY,
        task_type="feedback_interpretation",
    )
    prov = result.to_provenance().to_dict()
    if result.data is not None:
        return result.data, result.execution_mode, result.provider_notice, prov

    diagnosis_raw = bundle.optimization_hooks.diagnose_failures(
        v1_spec=v1_spec,
        v1_metrics=v1_metrics,
        v1_traces=v1_traces,
        feedback_text=feedback_text,
    )
    diagnosis = FailureDiagnosis.model_validate(diagnosis_raw)
    return diagnosis, result.execution_mode, result.provider_notice, prov


def compute_config_diff(
    v1_spec: AgentSpec,
    v2_spec: AgentSpec,
    rationales: dict[str, str] | None = None,
    *,
    decision_rule_keys: frozenset[str] = frozenset(),
) -> list[ConfigDiffEntry]:
    """Build structured field-by-field diff entries between two AgentSpec versions."""
    notes = rationales or {}
    diffs: list[ConfigDiffEntry] = []

    t1 = dict(v1_spec.thresholds or {})
    t2 = dict(v2_spec.thresholds or {})
    ordered_keys = list(t1.keys()) + [k for k in t2.keys() if k not in t1]

    for key in ordered_keys:
        if t1.get(key) != t2.get(key):
            path = f"thresholds.{key}"
            category = "decision_rule" if key in decision_rule_keys else "threshold"
            diffs.append(
                ConfigDiffEntry(
                    field_path=path,
                    category=category,
                    v1_value=t1.get(key),
                    v2_value=t2.get(key),
                    rationale=notes.get(path, f"Updated {key} during optimization."),
                )
            )

    if v1_spec.selected_tools != v2_spec.selected_tools:
        diffs.append(
            ConfigDiffEntry(
                field_path="selected_tools",
                category="tool",
                v1_value=v1_spec.selected_tools,
                v2_value=v2_spec.selected_tools,
                rationale=notes.get("selected_tools", "Adjusted allowlisted tool selection."),
            )
        )

    if v1_spec.decision_rules != v2_spec.decision_rules:
        diffs.append(
            ConfigDiffEntry(
                field_path="decision_rules",
                category="decision_rule",
                v1_value=v1_spec.decision_rules,
                v2_value=v2_spec.decision_rules,
                rationale="Updated declarative decision policy to match optimized thresholds.",
            )
        )

    if v1_spec.constraints != v2_spec.constraints:
        diffs.append(
            ConfigDiffEntry(
                field_path="constraints",
                category="constraint",
                v1_value=v1_spec.constraints,
                v2_value=v2_spec.constraints,
                rationale="Added domain safety constraints from failure diagnosis.",
            )
        )

    if v1_spec.instructions != v2_spec.instructions:
        diffs.append(
            ConfigDiffEntry(
                field_path="instructions",
                category="instruction",
                v1_value=v1_spec.instructions,
                v2_value=v2_spec.instructions,
                rationale="Documented optimization rules inside agent instructions.",
            )
        )

    return diffs


def propose_agent_v2(
    *,
    v1_spec: AgentSpec,
    next_version_number: int,
    diagnosis: FailureDiagnosis,
    feedback_text: str,
    bundle: DomainBundle,
    llm_service: LLMService | None = None,
) -> tuple[AgentSpec, list[ConfigDiffEntry], str, bool, str, str, dict[str, Any]]:
    """Generate a new immutable AgentSpec version without mutating the source version."""
    service = llm_service or LLMService()
    threshold_json_schema = bundle.thresholds_schema.model_json_schema()

    result = service.generate_structured(
        system_prompt=PROPOSE_V2_SYSTEM_PROMPT,
        user_prompt=(
            f"Domain: {bundle.name} (id={bundle.id})\n"
            f"Allowed threshold JSON schema:\n{json.dumps(threshold_json_schema, indent=2)}\n\n"
            f"Current AgentSpec (v{next_version_number - 1}):\n{v1_spec.model_dump_json(indent=2)}\n\n"
            f"Failure Diagnosis:\n{diagnosis.model_dump_json(indent=2)}\n\n"
            f"User feedback:\n{feedback_text}"
        ),
        response_model=ProposedV2Changes,
        task_profile=TaskProfile.REASONING_HEAVY,
        task_type="agent_optimization",
    )
    prov = result.to_provenance().to_dict()

    if result.data is not None:
        proposal = result.data
    else:
        raw_proposal = bundle.optimization_hooks.propose_next_version(
            v1_spec=v1_spec,
            diagnosis=diagnosis,
            feedback_text=feedback_text,
        )
        proposal = ProposedV2Changes.model_validate(raw_proposal)

    validated_thresholds = validate_model_payload(
        bundle.thresholds_schema,
        proposal.thresholds,
        tool_id=f"{bundle.id}:v{next_version_number}_thresholds",
        phase="input",
        reject_bool_for_numeric=True,
    )

    ordered_plugins = plan_tool_execution(
        bundle.tools,
        selected_tool_ids=v1_spec.selected_tools,
        domain_id=bundle.id,
    )

    v2_spec = v1_spec.model_copy(deep=True)
    v2_spec.domain_id = bundle.id
    v2_spec.version_label = f"v{next_version_number}"
    v2_spec.selected_tools = [p.meta.tool_id for p in ordered_plugins]
    v2_spec.thresholds = validated_thresholds
    if proposal.decision_rules:
        v2_spec.decision_rules = proposal.decision_rules
    for constraint in proposal.additional_constraints:
        if constraint not in v2_spec.constraints:
            v2_spec.constraints.append(constraint)
    if proposal.instructions_addendum:
        v2_spec.instructions = f"{v2_spec.instructions}\n\n{proposal.instructions_addendum}"

    diffs = compute_config_diff(
        v1_spec,
        v2_spec,
        proposal.field_rationales,
        decision_rule_keys=bundle.optimization_hooks.decision_rule_threshold_keys,
    )
    return (
        v2_spec,
        diffs,
        proposal.change_summary,
        proposal.no_change_justified,
        result.execution_mode,
        result.provider_notice,
        prov,
    )


# ============================================================================
# Custom / Any-Domain Blind Tune-Only Optimization (Stage 2E-2)
# ============================================================================

def _extract_compact_custom_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Compact trace view strictly for tune-split traces (zero validation leakage)."""
    return {
        "case_id": trace.get("case_id"),
        "entity_id": trace.get("location_id"),
        "ground_truth": trace.get("ground_truth"),
        "predicted_label": trace.get("predicted_label"),
        "outcome": trace.get("outcome"),
        "missing_data_flags": trace.get("missing_data_flags", []),
        "triggered_rules": [
            out.get("triggered_rules", [])
            for out in (trace.get("tool_outputs") or {}).values()
            if isinstance(out, dict) and "triggered_rules" in out
        ],
    }


def optimize_custom_spec(
    *,
    v1_spec: AgentSpec,
    next_version_number: int,
    tune_metrics: dict[str, Any],
    tune_traces: list[dict[str, Any]],
    feedback_text: str,
    llm_service: LLMService | None = None,
) -> tuple[FailureDiagnosis, AgentSpec, list[ConfigDiffEntry], str, bool, str, str, dict[str, Any]]:
    """Run blind tune-only diagnosis and parameter proposal for a custom_spec agent.

    Caller MUST pass ONLY `split == 'tune'` traces and tune-only metrics.
    """
    if v1_spec.custom_profile is None:
        raise CustomSpecError("custom_spec optimization requires custom_profile.")
    if not tune_traces:
        raise CustomSpecError("No eligible tune-split traces provided for custom optimization.")

    # Defensive guard: abort immediately if a validation trace ever reached this function
    leaked_val = [
        t.get("case_id")
        for t in tune_traces
        if (t.get("input_summary") or {}).get("split") == "validation"
    ]
    if leaked_val:
        raise CustomSpecError(
            f"Blind optimization invariant violated: validation trace(s) leaked into optimizer: {leaked_val}."
        )

    profile: CustomSpecProfile = v1_spec.custom_profile
    service = llm_service or LLMService()
    compact_tune = [_extract_compact_custom_trace(t) for t in tune_traces]

    # Step 1: Failure Diagnosis (tune-only context!)
    diag_res = service.generate_structured(
        system_prompt=FAILURE_DIAGNOSIS_SYSTEM_PROMPT,
        user_prompt=(
            f"Domain: {v1_spec.domain} (spec_mode=custom_spec, scope=tune_split_only)\n\n"
            f"Current parameters:\n{json.dumps(v1_spec.thresholds, indent=2)}\n\n"
            f"Tune-split metrics ONLY:\n{json.dumps(tune_metrics, indent=2)}\n\n"
            f"Tune-split execution traces ONLY:\n{json.dumps(compact_tune, indent=2)}\n\n"
            f"User feedback:\n{feedback_text}"
        ),
        response_model=FailureDiagnosis,
        task_profile=TaskProfile.REASONING_HEAVY,
        task_type="custom_failure_diagnosis",
    )
    diag_prov = diag_res.to_provenance().to_dict()

    if diag_res.data is not None:
        diagnosis = diag_res.data
    elif diag_res.execution_mode == "deterministic_dev":
        fp_ids = [t["case_id"] for t in tune_traces if t.get("outcome") == "FP"]
        fn_ids = [t["case_id"] for t in tune_traces if t.get("outcome") == "FN"]
        miss_ids = [t["case_id"] for t in tune_traces if t.get("has_missing_evidence")]
        diagnosis = FailureDiagnosis(
            summary=(
                f"Analyzed {len(tune_traces)} tune-split trace(s): "
                f"{len(fp_ids)} FP, {len(fn_ids)} FN, {len(miss_ids)} missing-evidence case(s)."
            ),
            false_positive_cases=fp_ids,
            false_negative_cases=fn_ids,
            missing_evidence_cases=miss_ids,
            root_causes=(
                [f"Tune-split FP observed ({', '.join(fp_ids)}); consider stricter numeric threshold parameters."]
                if fp_ids
                else (
                    [f"Tune-split FN observed ({', '.join(fn_ids)}); consider more sensitive numeric threshold parameters."]
                    if fn_ids
                    else ["No classification errors observed in the tune split."]
                )
            ),
            feedback_interpretation=feedback_text.strip(),
            trade_offs=["Stricter thresholds improve tune precision but may lower recall on held-out cases."],
        )
    else:
        raise CustomSpecError("Live LLM provider did not return a valid FailureDiagnosis.")

    # Step 2: Parameter Proposal (tune-only context!)
    param_schema_desc = [p.model_dump() for p in profile.parameters]
    prop_res = service.generate_structured(
        system_prompt=PROPOSE_V2_SYSTEM_PROMPT,
        user_prompt=(
            f"Domain: {v1_spec.domain} (spec_mode=custom_spec, scope=tune_split_only)\n"
            f"Allowed configurable parameters:\n{json.dumps(param_schema_desc, indent=2)}\n\n"
            f"Current parameters:\n{json.dumps(v1_spec.thresholds, indent=2)}\n\n"
            f"Failure diagnosis (tune-split only):\n{diagnosis.model_dump_json(indent=2)}\n\n"
            f"User feedback:\n{feedback_text}"
        ),
        response_model=ProposedV2Changes,
        task_profile=TaskProfile.REASONING_HEAVY,
        task_type="custom_agent_optimization",
    )
    prop_prov = prop_res.to_provenance().to_dict()

    if prop_res.data is not None:
        proposal = prop_res.data
    elif prop_res.execution_mode == "deterministic_dev":
        new_params = dict(v1_spec.thresholds or {})
        rationales: dict[str, str] = {}
        fb = feedback_text.lower()
        changed = False
        wants_strict = any(k in fb for k in ("false positive", "precision", "strict", "reduce fp", "higher"))
        wants_recall = any(k in fb for k in ("false negative", "recall", "sensitive", "catch more", "lower"))

        for pdef in profile.parameters:
            cur = new_params.get(pdef.key, pdef.default)
            if pdef.param_type in ("number", "integer") and isinstance(cur, (int, float)) and not isinstance(cur, bool):
                if (wants_strict or diagnosis.false_positive_cases) and not wants_recall:
                    step = 1 if pdef.param_type == "integer" else 0.5
                    candidate = cur + step
                    if pdef.maximum is not None:
                        candidate = min(candidate, pdef.maximum if pdef.param_type == "number" else int(pdef.maximum))
                    if pdef.param_type == "integer":
                        candidate = int(candidate)
                    if candidate != cur:
                        new_params[pdef.key] = candidate
                        rationales[f"thresholds.{pdef.key}"] = (
                            f"Raised from {cur} to {candidate} based on tune-split FP/precision feedback."
                        )
                        changed = True
                elif wants_recall or diagnosis.false_negative_cases:
                    step = 1 if pdef.param_type == "integer" else 0.5
                    candidate = cur - step
                    if pdef.minimum is not None:
                        candidate = max(candidate, pdef.minimum if pdef.param_type == "number" else int(pdef.minimum))
                    if pdef.param_type == "integer":
                        candidate = int(candidate)
                    if candidate != cur:
                        new_params[pdef.key] = candidate
                        rationales[f"thresholds.{pdef.key}"] = (
                            f"Lowered from {cur} to {candidate} based on tune-split FN/recall feedback."
                        )
                        changed = True

        proposal = ProposedV2Changes(
            thresholds=new_params,
            decision_rules=list(v1_spec.decision_rules),
            additional_constraints=[],
            instructions_addendum="Tune-split deterministic parameter update applied." if changed else "",
            change_summary=(
                " | ".join(f"{k}: {v}" for k, v in rationales.items())
                if changed
                else "No parameter changes justified from tune-split traces."
            ),
            field_rationales=rationales,
            no_change_justified=not changed,
        )
    else:
        raise CustomSpecError("Live LLM provider did not return a valid V2 proposal.")

    # Strict parameter validation (rejects unknown keys, bool-for-numeric, out-of-bounds)
    validated_params = resolve_parameters(profile, proposal.thresholds)

    v2_spec = v1_spec.model_copy(deep=True)
    v2_spec.version_label = f"v{next_version_number}"
    v2_spec.thresholds = validated_params
    if proposal.decision_rules:
        v2_spec.decision_rules = proposal.decision_rules
    for c in proposal.additional_constraints:
        if c not in v2_spec.constraints:
            v2_spec.constraints.append(c)
    if proposal.instructions_addendum and proposal.instructions_addendum not in v2_spec.instructions:
        v2_spec.instructions = f"{v2_spec.instructions}\n\n{proposal.instructions_addendum}"

    diffs = compute_config_diff(v1_spec, v2_spec, proposal.field_rationales)
    no_change = proposal.no_change_justified or len(diffs) == 0
    merged_prov = {**prop_prov, "diagnosis_provenance": diag_prov}
    return (
        diagnosis,
        v2_spec,
        diffs,
        proposal.change_summary,
        no_change,
        prop_res.execution_mode,
        prop_res.provider_notice,
        merged_prov,
    )
