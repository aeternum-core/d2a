"""Cold Chain Monitoring DomainBundle factory."""

from __future__ import annotations

from app.domains.cold_chain.dataset import load_cold_chain_dataset
from app.domains.cold_chain.evaluation import (
    build_cold_chain_evaluation_config,
    build_cold_chain_label_config,
    build_cold_chain_optimization_hooks,
)
from app.domains.cold_chain.schemas import ColdChainThresholds
from app.domains.cold_chain.tools import DOMAIN_ID, build_cold_chain_tools
from app.domains.contracts import DomainBundle
from app.models.schemas import DomainUnderstanding

DEMO_PROMPT = (
    "I want to monitor refrigerated supply-chain shipments and identify potential product spoilage "
    "risks using temperature logger time series, sampling intervals, door-open events, product "
    "category limits, and sensor calibration status. Build an agent that detects excursions, "
    "evaluates cumulative thermal exposure, checks handling compliance, flags missing or invalid "
    "readings instead of assuming shipments are safe, recommends corrective QA actions, and "
    "produces a structured report with clear limitations."
)

EXAMPLE_FEEDBACK = (
    "Reduce false positives from brief door-open spikes and uncalibrated loggers. Require sensor "
    "calibration and cumulative exposure ratio >= 1.0 before flagging spoilage risk."
)

V1_DEFAULT_THRESHOLDS = {
    "valid_sensor_min_c": -40.0,
    "valid_sensor_max_c": 50.0,
    "exposure_ratio_threshold": 0.65,
    "critical_exposure_ratio": 1.40,
    "peak_deviation_alert_c": 1.5,
    "peak_deviation_alone_can_trigger": True,
    "require_sensor_calibration": False,
    "require_zero_invalid_readings": True,
    "min_confidence_for_positive": 0.15,
}


def _build_deterministic_understanding(problem_description: str) -> DomainUnderstanding:
    return DomainUnderstanding(
        domain="Cold Chain Monitoring",
        problem_definition=(
            "Analyze refrigerated shipment temperature histories, excursion durations, cumulative "
            "thermal exposure, door-open handling events, and sensor calibration status to flag "
            "potential spoilage risks and recommend operational QA actions."
        ),
        objectives=[
            "Detect temperature excursions against configured product-specific example ranges.",
            "Quantify cumulative degree-hours and exposure ratio deterministically.",
            "Distinguish insufficient/uncalibrated telemetry from compliant or violated shipments.",
            "Generate actionable QA recommendations with explicit non-regulatory disclaimers.",
        ],
        expected_outputs=[
            "Structured cold-chain assessment report",
            "Spoilage risk classification (is_spoilage_risk) and priority",
            "Evidence references, limitations, and corrective actions",
        ],
        available_data=[
            "Temperature logger readings (C) and sampling interval (min)",
            "Product category example safe limits",
            "Door-open event count and duration",
            "Sensor calibration flag",
        ],
        relevant_entities=["Shipment", "Temperature logger", "Product lot", "Cold-chain corridor"],
        required_capabilities=[
            "temperature excursion analysis",
            "exposure risk assessment",
            "cold chain compliance verification",
            "corrective action recommendations",
            "structured evidence reporting",
        ],
        constraints=[
            "Use deterministic Python calculations only; never invent sensor readings.",
            "Do not treat missing, invalid, or uncalibrated readings as safe.",
            "State clearly that example limits are demonstration defaults, not regulatory rules.",
        ],
        assumptions=[
            "Cumulative degree-hours outside safe bounds approximate thermal exposure budget consumption.",
            "Synthetic 12-case shipment dataset is used for repeatable prototype evaluation.",
        ],
        missing_information=[
            "Product core temperature vs ambient trailer probe offset",
            "Certified stability curves from product manufacturer",
        ],
        success_conditions=[
            "All selected deterministic tools execute with strict schema validation.",
            "Missing/invalid telemetry triggers uncertainty flags.",
        ],
        risks_and_limitations=[
            "V1 uses eager screening defaults that can over-flag brief door-open spikes.",
            "Not a substitute for qualified food-safety or regulatory decisions.",
        ],
    )


def build_cold_chain_bundle() -> DomainBundle:
    """Build the independent Cold Chain Monitoring DomainBundle."""
    return DomainBundle(
        id=DOMAIN_ID,
        name="Cold Chain Monitoring",
        description=(
            "Evaluates refrigerated supply-chain shipments for temperature excursions, cumulative "
            "thermal exposure, handling compliance, sensor validity, and spoilage risk using "
            "configured demonstration limits."
        ),
        capabilities=(
            "temperature_analysis",
            "exposure_risk",
            "compliance_check",
            "recommendations",
            "spoilage_risk_classification",
            "evidence_reporting",
        ),
        demo_prompt=DEMO_PROMPT,
        example_feedback=EXAMPLE_FEEDBACK,
        default_agent_name="Cold Chain Monitoring Agent",
        dataset_name="cold_chain_synthetic_v1",
        dataset_disclosure=(
            "Synthetic 12-case cold-chain monitoring dataset for prototype validation only. "
            "Temperature bands are demonstration example limits, NOT universal food-safety or "
            "regulatory standards."
        ),
        tools=build_cold_chain_tools(),
        synthesis_tool_id="synthesize_cold_chain_assessment",
        report_tool_id="generate_cold_chain_report",
        thresholds_schema=ColdChainThresholds,
        default_v1_thresholds=V1_DEFAULT_THRESHOLDS,
        v1_instructions=(
            "Execute temperature excursion, exposure risk, compliance check, recommendation, "
            "synthesis, and reporting tools deterministically. Flag missing, invalid, or "
            "uncalibrated readings as uncertain rather than safe. Include explicit non-regulatory "
            "disclaimers in recommendations and reports."
        ),
        v1_decision_rules=(
            "Flag spoilage risk when exposure_ratio >= 0.65 (eager V1 screening threshold).",
            "Allow peak deviation >= 1.5 C alone to raise a screening alert in V1.",
            "Require zero invalid readings; calibration gate is NOT strictly enforced in V1.",
            "Always flag missing/invalid/uncalibrated telemetry as insufficient evidence.",
        ),
        v1_input_schema={
            "type": "object",
            "required": ["case_id", "shipment_id", "product_category", "temperature_readings_c"],
            "properties": {
                "case_id": {"type": "string"},
                "shipment_id": {"type": "string"},
                "product_category": {"type": "string"},
                "temperature_readings_c": {"type": "array", "items": {"type": "number"}},
                "sampling_interval_min": {"type": "integer"},
                "door_open_events": {"type": "integer"},
                "total_door_open_min": {"type": "integer"},
                "sensor_calibrated": {"type": ["boolean", "null"]},
            },
        },
        v1_output_schema={
            "type": "object",
            "required": [
                "shipment_id",
                "is_spoilage_risk",
                "risk_category",
                "inspection_priority",
                "confidence",
                "summary",
                "findings",
                "evidence_references",
                "limitations",
                "alternative_hypotheses",
                "recommended_actions",
                "missing_data_flags",
                "uncertainty_flagged",
                "unsupported_claims",
                "regulatory_disclaimer",
            ],
        },
        domain_keywords=(
            "cold chain",
            "cold-chain",
            "refrigerat",
            "spoilage",
            "temperature excursion",
            "shipment",
            "vaccine",
            "dairy",
            "frozen",
            "biologic",
        ),
        build_deterministic_understanding=_build_deterministic_understanding,
        dataset_loader=load_cold_chain_dataset,
        label_config=build_cold_chain_label_config(),
        evaluation_config=build_cold_chain_evaluation_config(),
        optimization_hooks=build_cold_chain_optimization_hooks(),
    )
