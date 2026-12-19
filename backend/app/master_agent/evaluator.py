"""Domain-agnostic Master Agent Evaluation Designer.

Generates machine-evaluable criteria via LLMService or the selected DomainBundle's
deterministic criteria builder, strictly sanitizing tool references to the bundle allowlist.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.domains.contracts import DomainBundle
from app.master_agent.prompts import EVAL_GENERATION_SYSTEM_PROMPT
from app.models.schemas import DomainUnderstanding, EvaluationCriterionSpec
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMService


class GeneratedCriteriaList(BaseModel):
    criteria: list[EvaluationCriterionSpec] = Field(default_factory=list)


def _filter_to_bundle_tools(tool_names: list[str], bundle: DomainBundle) -> list[str]:
    allowed = {plugin.meta.tool_id for plugin in bundle.tools}
    cleaned: list[str] = []
    for name in tool_names:
        if name in allowed and name not in cleaned:
            cleaned.append(name)
    return cleaned


def generate_evals(
    domain_understanding: DomainUnderstanding,
    selected_tools: list[str],
    *,
    bundle: DomainBundle,
    llm_service: LLMService | None = None,
) -> tuple[list[EvaluationCriterionSpec], str, str, dict[str, Any]]:
    """Generate machine-evaluable criteria via LLM or the domain bundle's deterministic builder."""
    service = llm_service or LLMService()
    validated = _filter_to_bundle_tools(selected_tools, bundle)

    result = service.generate_structured(
        system_prompt=EVAL_GENERATION_SYSTEM_PROMPT,
        user_prompt=(
            f"Domain: {bundle.name} (id={bundle.id})\n"
            f"Domain understanding:\n{domain_understanding.model_dump_json(indent=2)}\n\n"
            f"Selected allowlisted tools:\n{validated}\n\n"
            f"Default required report keys:\n{list(bundle.evaluation_config.default_required_output_keys)}"
        ),
        response_model=GeneratedCriteriaList,
        task_profile=TaskProfile.STRUCTURED_FAST,
        task_type="eval_criteria_generation",
    )
    prov = result.to_provenance().to_dict()

    if result.data is not None and result.data.criteria:
        sanitized: list[EvaluationCriterionSpec] = []
        for c in result.data.criteria:
            if c.criterion_type == "tool_used" and "required_tools" in c.config:
                allowed = _filter_to_bundle_tools(list(c.config["required_tools"]), bundle)
                c.config["required_tools"] = allowed or validated
            sanitized.append(c)
        return sanitized, result.execution_mode, result.provider_notice, prov

    criteria_raw = bundle.evaluation_config.deterministic_criteria_builder(validated)
    criteria = [EvaluationCriterionSpec.model_validate(c) for c in criteria_raw]
    return criteria, result.execution_mode, result.provider_notice, prov
