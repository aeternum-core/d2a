"""Domain-agnostic Master Agent Optimizer.

Delegates trace compaction, deterministic failure diagnosis, and V2 threshold
proposals to the selected DomainBundle's optimization hooks while validating all
tool lists and threshold dictionaries strictly against domain contracts.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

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
