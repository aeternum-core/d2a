"""Master Agent Architect: domain understanding, allowlisted tool selection, and AgentSpec V1 compilation."""

from __future__ import annotations

from typing import Any

from app.master_agent.prompts import DOMAIN_UNDERSTANDING_SYSTEM_PROMPT
from app.master_agent.tools_registry import (
    TOOL_REGISTRY,
    list_registered_tools,
    validate_tool_selection,
)
from app.models.schemas import (
    AgentSpec,
    DomainUnderstanding,
    ThresholdConfig,
    WorkflowStepSpec,
)
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMService


def _deterministic_domain_understanding(problem_description: str) -> DomainUnderstanding:
    text = problem_description.lower()
    is_waterlogging = any(
        kw in text
        for kw in ("waterlog", "flood", "drain", "culvert", "rainfall", "runoff", "monsoon", "ponding")
    )

    available_data: list[str] = []
    if "rain" in text:
        available_data.append("Rainfall intensity and duration records")
    if "elevat" in text or "slope" in text or "terrain" in text:
        available_data.append("Surface elevation and slope gradient information")
    if "drain" in text or "network" in text:
        available_data.append("Drainage network connectivity records")
    if "culvert" in text or "capacity" in text:
        available_data.append("Culvert capacity, runoff demand, and blockage data")
    if "photo" in text or "image" in text:
        available_data.append("Site photographs (when available)")
    if not available_data:
        available_data = ["User-supplied domain records (structured inputs required at runtime)"]

    missing_info = [
        "Real-time sensor calibration and drainage outfall tailwater levels",
        "Historical field-validated waterlogging incident logs for calibration",
    ]
    if "photo" not in text:
        missing_info.append("Site photographs confirming surface inlet condition")
    if "connectivity" not in text and "network" not in text:
        missing_info.append("Verified storm-drain network connectivity status")

    domain = "Urban Waterlogging Analysis" if is_waterlogging else "General Domain Analysis"

    return DomainUnderstanding(
        domain=domain,
        problem_definition=(
            "Analyze urban road sections experiencing recurring waterlogging during heavy rainfall "
            "to identify drainage bottlenecks, quantify supporting hydraulic/terrain evidence, "
            "flag missing information, and produce structured engineering reports."
            if is_waterlogging
            else problem_description.strip()[:500]
        ),
        objectives=[
            "Identify vulnerable road sections and potential drainage bottlenecks using deterministic calculations.",
            "Evaluate rainfall intensity, terrain gradient/depression, and blockage-adjusted culvert capacity.",
            "Cite concrete tool-derived evidence for every finding and avoid unsupported conclusions.",
            "Explicitly distinguish confirmed evidence from alternative hypotheses and flag missing telemetry.",
            "Prioritize locations for municipal engineering inspection.",
        ],
        expected_outputs=[
            "Structured engineering analysis report (JSON + human-readable summary)",
            "Bottleneck classification (is_bottleneck), risk level, and inspection priority",
            "Cited evidence references from each analytical tool",
            "Alternative hypotheses and missing-data uncertainty flags",
        ],
        available_data=available_data,
        relevant_entities=[
            "Road section / location",
            "Rainfall event (intensity, duration)",
            "Surface elevation, slope, and local depression",
            "Culvert / storm drain asset",
            "Drainage network connectivity",
        ],
        required_capabilities=[
            "rainfall analysis",
            "elevation and slope analysis",
            "culvert and drainage capacity assessment",
            "bottleneck identification and risk classification",
            "structured evidence report generation",
        ],
        constraints=[
            "Do not fabricate numeric engineering metrics; use deterministic Python tools only.",
            "Restrict execution strictly to allowlisted tools in the D2A Tool Registry.",
            "Clearly label synthetic benchmark results as prototype validation, not field-validated engineering.",
            "Avoid asserting confirmed drainage bottlenecks when critical evidence is missing.",
        ],
        assumptions=[
            "Culvert effective capacity scales linearly as nominal_capacity * (1 - blockage_ratio).",
            "Synthetic 12-case benchmark dataset is used for repeatable prototype evaluation.",
        ],
        missing_information=missing_info,
        success_conditions=[
            "All selected deterministic tools execute cleanly for every benchmark case.",
            "Precision, recall, F1 score, and evaluation criteria scores are computed from actual outputs.",
            "Cases with missing hydraulic telemetry trigger uncertainty flags.",
        ],
        risks_and_limitations=[
            "Version 1 starts with conservative/eager screening thresholds that may over-flag high rainfall events.",
            "Prototype excludes dynamic 2D hydrodynamic modeling and downstream tidal backwater simulation.",
        ],
    )


def understand_domain(
    problem_description: str, llm_service: LLMService | None = None
) -> tuple[DomainUnderstanding, str, str, dict[str, Any]]:
    """Interpret the natural-language domain problem via LLM or explicit deterministic dev mode."""
    service = llm_service or LLMService()
    result = service.generate_structured(
        system_prompt=DOMAIN_UNDERSTANDING_SYSTEM_PROMPT,
        user_prompt=f"Domain problem description:\n{problem_description}",
        response_model=DomainUnderstanding,
        task_profile=TaskProfile.REASONING_MEDIUM,
        task_type="domain_understanding",
    )
    prov = result.to_provenance().to_dict()
    if result.data is not None:
        return result.data, result.execution_mode, result.provider_notice, prov

    return (
        _deterministic_domain_understanding(problem_description),
        result.execution_mode,
        result.provider_notice,
        prov,
    )


def select_tools(domain_understanding: DomainUnderstanding) -> list[str]:
    """Match required domain capabilities strictly against allowlisted registered tools."""
    combined_text = " ".join(
        [
            domain_understanding.domain,
            domain_understanding.problem_definition,
            " ".join(domain_understanding.required_capabilities),
            " ".join(domain_understanding.available_data),
        ]
    ).lower()

    selected: list[str] = []
    for tool_meta in list_registered_tools():
        name = tool_meta["name"]
        keywords = list(tool_meta["required_capabilities"]) + [
            t.replace("_", " ") for t in tool_meta["domain_tags"]
        ]
        if any(kw in combined_text for kw in keywords):
            selected.append(name)

    # Guarantee the core analytical pipeline order for urban waterlogging
    canonical_order = [
        "analyze_rainfall_data",
        "analyze_elevation_slope",
        "check_culvert_capacity",
        "identify_waterlogging_bottlenecks",
        "generate_evidence_report",
    ]
    if not selected:
        selected = canonical_order.copy()
    else:
        ordered = [t for t in canonical_order if t in selected]
        for t in selected:
            if t not in ordered:
                ordered.append(t)
        # Always include bottleneck synthesis & evidence report for complete explainability
        for mandatory in ("identify_waterlogging_bottlenecks", "generate_evidence_report"):
            if mandatory not in ordered:
                ordered.append(mandatory)
        selected = ordered

    return validate_tool_selection(selected)


def compile_agent_v1(
    *,
    problem_description: str,
    domain_understanding: DomainUnderstanding,
    selected_tools: list[str],
    requested_agent_name: str | None = None,
) -> AgentSpec:
    """Compile a validated, executable AgentSpec V1.

    Note: V1 intentionally starts with sensitive initial screening thresholds
    (DCR >= 0.75, rainfall_alone_can_trigger=True, require_drainage_connectivity=False)
    so the benchmark realistically surfaces false-positive trade-offs that domain
    feedback can diagnose and optimize in V2.
    """
    validated_tools = validate_tool_selection(selected_tools)
    tool_descriptions = {
        name: TOOL_REGISTRY[name].description for name in validated_tools if name in TOOL_REGISTRY
    }

    workflow_steps: list[WorkflowStepSpec] = []
    for idx, tool_name in enumerate(validated_tools, start=1):
        meta = TOOL_REGISTRY[tool_name]
        workflow_steps.append(
            WorkflowStepSpec(
                step_id=f"step_{idx}_{tool_name}",
                order=idx,
                name=tool_name.replace("_", " ").title(),
                tool_name=tool_name,
                description=meta.description,
                required=True,
            )
        )

    thresholds = ThresholdConfig(
        heavy_rainfall_mm_hr=35.0,
        extreme_rainfall_mm_hr=60.0,
        long_duration_hr=2.0,
        low_slope_percent=1.5,
        depression_depth_cm=15.0,
        high_blockage_ratio=0.40,
        bottleneck_dcr_threshold=0.75,
        critical_dcr_threshold=1.20,
        require_drainage_connectivity=False,
        rainfall_alone_can_trigger=True,
        require_missing_data_flag=True,
        require_evidence_count=2,
        require_elevation_confirmation=False,
        min_confidence_for_positive=0.25,
    )

    name = (requested_agent_name or "").strip() or (
        "Urban Waterlogging Analysis Agent"
        if "waterlogging" in domain_understanding.domain.lower()
        else f"{domain_understanding.domain} Agent"
    )

    return AgentSpec(
        agent_name=name,
        domain=domain_understanding.domain,
        version_label="v1",
        problem_statement=domain_understanding.problem_definition,
        objective=(
            domain_understanding.objectives[0]
            if domain_understanding.objectives
            else "Analyze domain inputs with deterministic tools and produce evidence-backed reports."
        ),
        objectives=domain_understanding.objectives,
        instructions=(
            "Execute all selected allowlisted deterministic engineering tools in sequence. "
            "Calculate rainfall stress, slope/depression retention potential, and blockage-adjusted "
            "culvert demand-to-capacity ratio (DCR). Synthesize findings into a structured evidence "
            "report citing exact tool outputs, alternative hypotheses, and missing-data flags. "
            "Initial V1 screening policy flags elevated rainfall and DCR >= 0.75 as potential bottlenecks."
        ),
        selected_tools=validated_tools,
        tool_descriptions=tool_descriptions,
        workflow_steps=workflow_steps,
        thresholds=thresholds,
        decision_rules=[
            "Flag potential bottleneck when culvert DCR >= 0.75 (initial V1 screening threshold).",
            "Allow heavy/extreme rainfall with low slope or depression to trigger bottleneck warning.",
            "Drainage connectivity gate is NOT strictly enforced in V1 (screen broadly for recall).",
            "Always record missing telemetry fields in missing_data_flags.",
        ],
        constraints=domain_understanding.constraints,
        safety_requirements=[
            "Never execute arbitrary generated code; invoke only allowlisted tools.",
            "Never fabricate numerical measurements or hide missing data.",
            "Disclose that synthetic benchmark outputs are not field-validated engineering conclusions.",
        ],
        input_schema={
            "type": "object",
            "required": ["case_id", "location_id", "rainfall_intensity_mm_hr", "rainfall_duration_hr"],
            "properties": {
                "case_id": {"type": "string"},
                "location_id": {"type": "string"},
                "rainfall_intensity_mm_hr": {"type": "number"},
                "rainfall_duration_hr": {"type": "number"},
                "slope_percent": {"type": ["number", "null"]},
                "elevation_m": {"type": ["number", "null"]},
                "local_depression_cm": {"type": ["number", "null"]},
                "runoff_demand_m3_s": {"type": ["number", "null"]},
                "culvert_capacity_m3_s": {"type": ["number", "null"]},
                "blockage_ratio": {"type": ["number", "null"]},
                "drainage_connected": {"type": ["boolean", "null"]},
                "site_photo_available": {"type": "boolean"},
            },
        },
        expected_output_schema={
            "type": "object",
            "required": [
                "location_id",
                "is_bottleneck",
                "risk_classification",
                "inspection_priority",
                "confidence",
                "summary",
                "findings",
                "evidence_references",
                "alternative_hypotheses",
                "missing_data_flags",
                "uncertainty_flagged",
                "unsupported_claims",
            ],
        },
    )
