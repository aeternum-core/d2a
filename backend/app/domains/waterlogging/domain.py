"""Urban Waterlogging Analysis DomainBundle factory."""

from __future__ import annotations

from typing import Any

from app.domains.contracts import DomainBundle
from app.domains.waterlogging.dataset import load_waterlogging_dataset
from app.domains.waterlogging.evaluation import (
    build_waterlogging_evaluation_config,
    build_waterlogging_label_config,
    build_waterlogging_optimization_hooks,
)
from app.domains.waterlogging.tools import DOMAIN_ID, build_waterlogging_tools
from app.models.schemas import DomainUnderstanding, ThresholdConfig

DEMO_PROMPT = (
    "I want to analyze why a particular urban road section experiences recurring waterlogging "
    "during heavy rainfall. I have rainfall intensity and duration records, elevation and slope "
    "information, drainage network data, culvert capacity information and site photographs. "
    "Build an analysis agent that identifies possible drainage bottlenecks, evaluates supporting "
    "evidence, identifies missing information and generates a structured engineering analysis report. "
    "The system should avoid unsupported conclusions and clearly distinguish confirmed evidence from "
    "alternative hypotheses."
)

EXAMPLE_FEEDBACK = (
    "Reduce false positives. Prioritize precision over recall and require drainage connectivity "
    "before flagging a bottleneck. Do not classify an area as a bottleneck based on rainfall alone."
)

V1_DEFAULT_THRESHOLDS: dict[str, Any] = {
    "heavy_rainfall_mm_hr": 35.0,
    "extreme_rainfall_mm_hr": 60.0,
    "long_duration_hr": 2.0,
    "low_slope_percent": 1.5,
    "depression_depth_cm": 15.0,
    "high_blockage_ratio": 0.40,
    "bottleneck_dcr_threshold": 0.75,
    "critical_dcr_threshold": 1.20,
    "require_drainage_connectivity": False,
    "rainfall_alone_can_trigger": True,
    "require_missing_data_flag": True,
    "require_evidence_count": 2,
    "require_elevation_confirmation": False,
    "min_confidence_for_positive": 0.25,
}


def _build_understanding(problem_description: str) -> DomainUnderstanding:
    """Deterministic DomainUnderstanding builder for Urban Waterlogging."""
    text = problem_description.lower()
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

    return DomainUnderstanding(
        domain="Urban Waterlogging Analysis",
        problem_definition=(
            "Analyze urban road sections experiencing recurring waterlogging during heavy rainfall "
            "to identify drainage bottlenecks, quantify supporting hydraulic/terrain evidence, "
            "flag missing information, and produce structured engineering reports."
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


def build_waterlogging_bundle() -> DomainBundle:
    """Build the Urban Waterlogging DomainBundle wrapping existing released logic."""
    return DomainBundle(
        id=DOMAIN_ID,
        name="Urban Waterlogging Analysis",
        description=(
            "Analyzes recurring urban road waterlogging using rainfall stress, terrain slope/"
            "depression, blockage-adjusted culvert capacity (DCR), and drainage connectivity."
        ),
        capabilities=(
            "rainfall_analysis",
            "elevation_analysis",
            "culvert_capacity",
            "bottleneck_identification",
            "evidence_reporting",
        ),
        demo_prompt=DEMO_PROMPT,
        example_feedback=EXAMPLE_FEEDBACK,
        default_agent_name="Urban Waterlogging Analysis Agent",
        dataset_name="urban_waterlogging_synthetic_v1",
        dataset_disclosure=(
            "Synthetic 12-case urban waterlogging engineering benchmark for prototype validation only. "
            "Labels are derived from explicit physical rules and are NOT field-validated municipal "
            "engineering conclusions."
        ),
        tools=build_waterlogging_tools(),
        synthesis_tool_id="identify_waterlogging_bottlenecks",
        report_tool_id="generate_evidence_report",
        thresholds_schema=ThresholdConfig,
        default_v1_thresholds=V1_DEFAULT_THRESHOLDS,
        v1_instructions=(
            "Execute all selected allowlisted deterministic engineering tools in sequence. "
            "Calculate rainfall stress, slope/depression retention potential, and blockage-adjusted "
            "culvert demand-to-capacity ratio (DCR). Synthesize findings into a structured evidence "
            "report citing exact tool outputs, alternative hypotheses, and missing-data flags. "
            "Initial V1 screening policy flags elevated rainfall and DCR >= 0.75 as potential bottlenecks."
        ),
        v1_decision_rules=(
            "Flag potential bottleneck when culvert DCR >= 0.75 (initial V1 screening threshold).",
            "Allow heavy/extreme rainfall with low slope or depression to trigger bottleneck warning.",
            "Drainage connectivity gate is NOT strictly enforced in V1 (screen broadly for recall).",
            "Always record missing telemetry fields in missing_data_flags.",
        ),
        v1_input_schema={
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
        v1_output_schema={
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
        domain_keywords=(
            "waterlog",
            "flood",
            "drain",
            "culvert",
            "rainfall",
            "runoff",
            "monsoon",
            "ponding",
        ),
        build_deterministic_understanding=_build_understanding,
        dataset_loader=load_waterlogging_dataset,
        label_config=build_waterlogging_label_config(),
        evaluation_config=build_waterlogging_evaluation_config(),
        optimization_hooks=build_waterlogging_optimization_hooks(),
    )
