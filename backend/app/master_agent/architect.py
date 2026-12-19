"""Domain-agnostic Master Agent Architect.

Understands domain problems via LLMService or DomainBundle hooks, selects
allowlisted tools using capability tags + explicit dependency closure, and
compiles validated AgentSpec V1 instances with zero domain-specific logic.
"""

from __future__ import annotations

from typing import Any

from app.domains.contracts import DomainBundle, plan_tool_execution, validate_model_payload
from app.master_agent.prompts import DOMAIN_UNDERSTANDING_SYSTEM_PROMPT
from app.models.schemas import (
    AgentSpec,
    DomainUnderstanding,
    WorkflowStepSpec,
)
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMService


def understand_domain(
    problem_description: str,
    *,
    bundle: DomainBundle,
    llm_service: LLMService | None = None,
) -> tuple[DomainUnderstanding, str, str, dict[str, Any]]:
    """Interpret the natural-language problem via LLM or the selected domain's deterministic hook."""
    service = llm_service or LLMService()
    result = service.generate_structured(
        system_prompt=DOMAIN_UNDERSTANDING_SYSTEM_PROMPT,
        user_prompt=(
            f"Selected registered domain: {bundle.name} (id={bundle.id})\n"
            f"Available capabilities: {', '.join(bundle.capabilities)}\n\n"
            f"Domain problem description:\n{problem_description}"
        ),
        response_model=DomainUnderstanding,
        task_profile=TaskProfile.REASONING_MEDIUM,
        task_type="domain_understanding",
    )
    prov = result.to_provenance().to_dict()
    if result.data is not None:
        return result.data, result.execution_mode, result.provider_notice, prov

    du = DomainUnderstanding.model_validate(bundle.build_deterministic_understanding(problem_description))
    return du, result.execution_mode, result.provider_notice, prov


def select_tools(
    domain_understanding: DomainUnderstanding,
    *,
    bundle: DomainBundle,
) -> list[str]:
    """Select allowlisted tools from `bundle` with transitive dependency closure & topological order."""
    combined_text = " ".join(
        [
            domain_understanding.domain,
            domain_understanding.problem_definition,
            " ".join(domain_understanding.required_capabilities),
            " ".join(domain_understanding.available_data),
        ]
    ).lower()

    tool_map = {plugin.meta.tool_id: plugin for plugin in bundle.tools}
    selected_ids: set[str] = set()

    for plugin in bundle.tools:
        keywords = [
            tag.replace("_", " ").lower()
            for tag in (*plugin.meta.capability_tags, *plugin.meta.domain_tags)
        ]
        if any(kw in combined_text for kw in keywords):
            selected_ids.add(plugin.meta.tool_id)

    # If no specific keyword matched, select the complete domain toolset safely
    if not selected_ids:
        selected_ids.update(tool_map.keys())

    # Always include the domain's required synthesis & reporting tools
    selected_ids.add(bundle.synthesis_tool_id)
    selected_ids.add(bundle.report_tool_id)

    # Expand transitive closure over explicit depends_on declarations
    stack = list(selected_ids)
    while stack:
        current = stack.pop()
        for dep in tool_map[current].meta.depends_on:
            if dep in tool_map and dep not in selected_ids:
                selected_ids.add(dep)
                stack.append(dep)

    ordered = plan_tool_execution(
        bundle.tools,
        selected_tool_ids=sorted(selected_ids),
        domain_id=bundle.id,
    )
    return [plugin.meta.tool_id for plugin in ordered]


def compile_agent_v1(
    *,
    problem_description: str,
    domain_understanding: DomainUnderstanding,
    selected_tools: list[str],
    bundle: DomainBundle,
    requested_agent_name: str | None = None,
    threshold_overrides: dict[str, Any] | None = None,
) -> AgentSpec:
    """Compile a validated, executable AgentSpec V1 strictly from `bundle` contracts."""
    ordered_plugins = plan_tool_execution(
        bundle.tools,
        selected_tool_ids=selected_tools,
        domain_id=bundle.id,
    )
    ordered_ids = [plugin.meta.tool_id for plugin in ordered_plugins]
    tool_descriptions = {plugin.meta.tool_id: plugin.meta.description for plugin in ordered_plugins}

    workflow_steps: list[WorkflowStepSpec] = [
        WorkflowStepSpec(
            step_id=f"step_{idx}_{plugin.meta.tool_id}",
            order=idx,
            name=plugin.meta.name,
            tool_name=plugin.meta.tool_id,
            description=plugin.meta.description,
            required=True,
        )
        for idx, plugin in enumerate(ordered_plugins, start=1)
    ]

    merged_thresholds = dict(bundle.default_v1_thresholds)
    if threshold_overrides:
        merged_thresholds.update(threshold_overrides)

    validated_thresholds = validate_model_payload(
        bundle.thresholds_schema,
        merged_thresholds,
        tool_id=f"{bundle.id}:default_v1_thresholds",
        phase="input",
        reject_bool_for_numeric=True,
    )

    name = (requested_agent_name or "").strip() or bundle.default_agent_name
    constraints = list(domain_understanding.constraints) or [
        "Use deterministic registered Python tools only; never fabricate numerical metrics.",
        "Restrict execution strictly to allowlisted tools belonging to the selected domain.",
    ]

    return AgentSpec(
        agent_name=name,
        domain=domain_understanding.domain or bundle.name,
        domain_id=bundle.id,
        version_label="v1",
        problem_statement=domain_understanding.problem_definition or problem_description.strip()[:500],
        objective=(
            domain_understanding.objectives[0]
            if domain_understanding.objectives
            else bundle.description
        ),
        objectives=list(domain_understanding.objectives),
        instructions=bundle.v1_instructions,
        selected_tools=ordered_ids,
        tool_descriptions=tool_descriptions,
        workflow_steps=workflow_steps,
        thresholds=validated_thresholds,
        decision_rules=list(bundle.v1_decision_rules),
        constraints=constraints,
        safety_requirements=[
            "Never execute arbitrary generated code; invoke only explicitly registered domain tools.",
            "Never fabricate numerical measurements or hide missing/invalid data.",
            bundle.dataset_disclosure,
        ],
        input_schema=dict(bundle.v1_input_schema),
        expected_output_schema=dict(bundle.v1_output_schema),
    )
