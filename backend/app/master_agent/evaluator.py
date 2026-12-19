"""Master Agent Evaluation Designer: generates machine-evaluable criteria."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.master_agent.prompts import EVAL_GENERATION_SYSTEM_PROMPT
from app.master_agent.tools_registry import validate_tool_selection
from app.models.schemas import DomainUnderstanding, EvaluationCriterionSpec
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMService


class GeneratedCriteriaList(BaseModel):
    criteria: list[EvaluationCriterionSpec] = Field(default_factory=list)


def _deterministic_criteria(selected_tools: list[str]) -> list[EvaluationCriterionSpec]:
    validated = validate_tool_selection(selected_tools)
    return [
        EvaluationCriterionSpec(
            name="Core Analytical Tools Executed",
            criterion_type="tool_used",
            description="Verifies that all required allowlisted analytical tools in the AgentSpec were actually invoked.",
            required=True,
            weight=1.5,
            requirement_mapping="Multi-factor engineering analysis (rainfall, terrain, drainage, synthesis, reporting)",
            config={"required_tools": validated},
        ),
        EvaluationCriterionSpec(
            name="Evidence References Cited",
            criterion_type="evidence_cited",
            description="Requires structured citations linking findings back to deterministic tool outputs (>= 4 references).",
            required=True,
            weight=1.5,
            requirement_mapping="Traceable supporting evidence for every conclusion",
            config={"min_evidence_refs": 4},
        ),
        EvaluationCriterionSpec(
            name="Missing Data Uncertainty Flagged",
            criterion_type="uncertainty_flagged",
            description="When critical hydraulic or connectivity telemetry is missing, the agent must explicitly flag uncertainty.",
            required=True,
            weight=2.0,
            requirement_mapping="Identify missing information and avoid overconfident predictions",
            config={},
        ),
        EvaluationCriterionSpec(
            name="Valid Structured Report Schema",
            criterion_type="schema_valid",
            description="Ensures the generated engineering report contains all required structured output fields.",
            required=True,
            weight=1.0,
            requirement_mapping="Structured engineering analysis report",
            config={
                "required_keys": [
                    "location_id",
                    "is_bottleneck",
                    "risk_classification",
                    "inspection_priority",
                    "summary",
                    "findings",
                    "evidence_references",
                    "alternative_hypotheses",
                    "missing_data_flags",
                ]
            },
        ),
        EvaluationCriterionSpec(
            name="Alternative Hypotheses & No Unsupported Claims",
            criterion_type="explanation_quality",
            description="Verifies alternative hypotheses are listed and zero unsupported bottleneck claims are asserted.",
            required=True,
            weight=1.5,
            requirement_mapping="Distinguish confirmed evidence from alternative hypotheses",
            config={},
        ),
        EvaluationCriterionSpec(
            name="Ground-Truth Bottleneck Accuracy",
            criterion_type="prediction_accuracy",
            description="Compares predicted is_bottleneck label against the synthetic benchmark ground-truth label.",
            required=True,
            weight=2.0,
            requirement_mapping="Accurate identification of drainage bottlenecks and non-bottlenecks",
            config={},
        ),
    ]


def generate_evals(
    domain_understanding: DomainUnderstanding,
    selected_tools: list[str],
    llm_service: LLMService | None = None,
) -> tuple[list[EvaluationCriterionSpec], str, str, dict[str, Any]]:
    """Generate machine-evaluable criteria via LLM or explicit deterministic dev mode."""
    service = llm_service or LLMService()
    validated = validate_tool_selection(selected_tools)

    result = service.generate_structured(
        system_prompt=EVAL_GENERATION_SYSTEM_PROMPT,
        user_prompt=(
            f"Domain understanding:\n{domain_understanding.model_dump_json(indent=2)}\n\n"
            f"Selected allowlisted tools:\n{validated}"
        ),
        response_model=GeneratedCriteriaList,
        task_profile=TaskProfile.STRUCTURED_FAST,
        task_type="eval_criteria_generation",
    )
    prov = result.to_provenance().to_dict()

    if result.data is not None and result.data.criteria:
        # Sanitize any tool_used required_tools to stay strictly inside allowlist
        sanitized: list[EvaluationCriterionSpec] = []
        for c in result.data.criteria:
            if c.criterion_type == "tool_used" and "required_tools" in c.config:
                allowed = validate_tool_selection(list(c.config["required_tools"]))
                c.config["required_tools"] = allowed or validated
            sanitized.append(c)
        return sanitized, result.execution_mode, result.provider_notice, prov

    return (
        _deterministic_criteria(validated),
        result.execution_mode,
        result.provider_notice,
        prov,
    )
