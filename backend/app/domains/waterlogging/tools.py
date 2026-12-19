"""ToolPlugin wrappers around the existing released deterministic Waterlogging tools.

Does NOT modify or rewrite any calculation logic in app.master_agent.waterlogging_tools.
"""

from __future__ import annotations

from typing import Any

from app.domains.contracts import ToolMetadata, ToolPlugin
from app.master_agent.waterlogging_tools import (
    BottleneckInput,
    BottleneckOutput,
    CulvertInput,
    CulvertOutput,
    ElevationInput,
    ElevationOutput,
    EvidenceReportInput,
    EvidenceReportOutput,
    RainfallInput,
    RainfallOutput,
    analyze_elevation_slope,
    analyze_rainfall_data,
    check_culvert_capacity,
    generate_evidence_report,
    identify_waterlogging_bottlenecks,
)

DOMAIN_ID = "urban_waterlogging"


def _rainfall_payload(case: dict[str, Any], thresholds: dict[str, Any], _outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "location_id": case["location_id"],
        "rainfall_intensity_mm_hr": case["rainfall_intensity_mm_hr"],
        "rainfall_duration_hr": case["rainfall_duration_hr"],
        "heavy_rainfall_threshold_mm_hr": thresholds.get("heavy_rainfall_mm_hr", 35.0),
        "extreme_rainfall_threshold_mm_hr": thresholds.get("extreme_rainfall_mm_hr", 60.0),
        "long_duration_threshold_hr": thresholds.get("long_duration_hr", 2.0),
    }


def _elevation_payload(case: dict[str, Any], thresholds: dict[str, Any], _outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "location_id": case["location_id"],
        "slope_percent": case.get("slope_percent"),
        "elevation_m": case.get("elevation_m"),
        "local_depression_cm": case.get("local_depression_cm"),
        "low_slope_threshold_percent": thresholds.get("low_slope_percent", 1.5),
        "depression_threshold_cm": thresholds.get("depression_depth_cm", 15.0),
    }


def _culvert_payload(case: dict[str, Any], thresholds: dict[str, Any], _outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "location_id": case["location_id"],
        "runoff_demand_m3_s": case.get("runoff_demand_m3_s"),
        "culvert_capacity_m3_s": case.get("culvert_capacity_m3_s"),
        "blockage_ratio": case.get("blockage_ratio"),
        "drainage_connected": case.get("drainage_connected"),
        "high_blockage_threshold": thresholds.get("high_blockage_ratio", 0.40),
        "bottleneck_dcr_threshold": thresholds.get("bottleneck_dcr_threshold", 0.75),
        "critical_dcr_threshold": thresholds.get("critical_dcr_threshold", 1.20),
    }


def _bottleneck_payload(case: dict[str, Any], thresholds: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "location_id": case["location_id"],
        "rainfall_analysis": outputs.get("analyze_rainfall_data"),
        "elevation_analysis": outputs.get("analyze_elevation_slope"),
        "culvert_analysis": outputs.get("check_culvert_capacity"),
        "thresholds": thresholds,
        "site_photo_available": bool(case.get("site_photo_available", False)),
    }


def _report_payload(case: dict[str, Any], thresholds: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "location_id": case["location_id"],
        "location_name": case.get("location_name", ""),
        "rainfall_analysis": outputs.get("analyze_rainfall_data"),
        "elevation_analysis": outputs.get("analyze_elevation_slope"),
        "culvert_analysis": outputs.get("check_culvert_capacity"),
        "bottleneck_analysis": outputs.get("identify_waterlogging_bottlenecks"),
        "thresholds": thresholds,
    }


def build_waterlogging_tools() -> tuple[ToolPlugin, ...]:
    """Wrap the 5 existing deterministic Waterlogging tools as Phase 2A ToolPlugins."""
    return (
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="analyze_rainfall_data",
                name="Analyze Rainfall Data",
                description="Analyzes rainfall intensity, duration, accumulation, heavy rainfall thresholds, and stress level.",
                domain_id=DOMAIN_ID,
                stage="analyze",
                capability_tags=("rainfall_analysis", "intensity", "duration", "weather_stress"),
                domain_tags=("urban_waterlogging", "hydrology", "drainage", "weather"),
                input_fields=(
                    "location_id",
                    "rainfall_intensity_mm_hr",
                    "rainfall_duration_hr",
                    "heavy_rainfall_threshold_mm_hr",
                    "extreme_rainfall_threshold_mm_hr",
                    "long_duration_threshold_hr",
                ),
                output_fields=(
                    "accumulated_rainfall_mm",
                    "is_heavy_rainfall",
                    "is_extreme_rainfall",
                    "is_long_duration",
                    "rainfall_stress_level",
                    "risk_contribution",
                    "evidence",
                    "missing_data_flags",
                ),
            ),
            input_schema=RainfallInput,
            output_schema=RainfallOutput,
            handler=analyze_rainfall_data,
            payload_builder=_rainfall_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="analyze_elevation_slope",
                name="Analyze Elevation & Slope",
                description="Evaluates terrain slope gradient, low-gradient zones, local depression depth, and water retention potential.",
                domain_id=DOMAIN_ID,
                stage="analyze",
                capability_tags=("elevation_analysis", "slope", "terrain", "depression", "retention"),
                domain_tags=("urban_waterlogging", "topography", "elevation", "drainage"),
                input_fields=(
                    "location_id",
                    "slope_percent",
                    "elevation_m",
                    "local_depression_cm",
                    "low_slope_threshold_percent",
                    "depression_threshold_cm",
                ),
                output_fields=(
                    "slope_classification",
                    "is_low_gradient",
                    "has_significant_depression",
                    "water_retention_potential",
                    "risk_contribution",
                    "evidence",
                    "missing_data_flags",
                ),
            ),
            input_schema=ElevationInput,
            output_schema=ElevationOutput,
            handler=analyze_elevation_slope,
            payload_builder=_elevation_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="check_culvert_capacity",
                name="Check Culvert Capacity",
                description="Calculates blockage-adjusted effective culvert capacity, demand-to-capacity ratio (DCR), and connectivity status.",
                domain_id=DOMAIN_ID,
                stage="analyze",
                capability_tags=("culvert_capacity", "drainage_capacity", "blockage", "runoff_demand", "connectivity"),
                domain_tags=("urban_waterlogging", "infrastructure", "drainage", "culvert"),
                input_fields=(
                    "location_id",
                    "runoff_demand_m3_s",
                    "culvert_capacity_m3_s",
                    "blockage_ratio",
                    "drainage_connected",
                    "high_blockage_threshold",
                    "bottleneck_dcr_threshold",
                    "critical_dcr_threshold",
                ),
                output_fields=(
                    "effective_capacity_m3_s",
                    "demand_to_capacity_ratio",
                    "drainage_connected",
                    "capacity_status",
                    "is_high_blockage",
                    "is_capacity_exceeded",
                    "evidence",
                    "missing_data_flags",
                ),
            ),
            input_schema=CulvertInput,
            output_schema=CulvertOutput,
            handler=check_culvert_capacity,
            payload_builder=_culvert_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="identify_waterlogging_bottlenecks",
                name="Identify Waterlogging Bottlenecks",
                description="Synthesizes rainfall, elevation, and culvert analyses with configured AgentSpec rules to classify bottlenecks and uncertainty.",
                domain_id=DOMAIN_ID,
                stage="synthesize",
                depends_on=(
                    "analyze_rainfall_data",
                    "analyze_elevation_slope",
                    "check_culvert_capacity",
                ),
                capability_tags=("bottleneck_identification", "risk_classification", "prioritization"),
                domain_tags=("urban_waterlogging", "diagnosis", "bottleneck", "drainage"),
                input_fields=(
                    "location_id",
                    "rainfall_analysis",
                    "elevation_analysis",
                    "culvert_analysis",
                    "thresholds",
                    "site_photo_available",
                ),
                output_fields=(
                    "is_bottleneck",
                    "risk_classification",
                    "confidence",
                    "contributing_factors",
                    "triggered_rules",
                    "uncertainty_flagged",
                    "missing_data_flags",
                    "inspection_priority",
                    "evidence",
                ),
            ),
            input_schema=BottleneckInput,
            output_schema=BottleneckOutput,
            handler=identify_waterlogging_bottlenecks,
            payload_builder=_bottleneck_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="generate_evidence_report",
                name="Generate Evidence Report",
                description="Generates a structured engineering evidence report with findings, cited evidence references, alternative hypotheses, and missing-data flags.",
                domain_id=DOMAIN_ID,
                stage="report",
                depends_on=(
                    "analyze_rainfall_data",
                    "analyze_elevation_slope",
                    "check_culvert_capacity",
                    "identify_waterlogging_bottlenecks",
                ),
                capability_tags=("evidence_reporting", "hypotheses", "missing_data", "structured_output"),
                domain_tags=("urban_waterlogging", "reporting", "evidence", "explanation"),
                input_fields=(
                    "location_id",
                    "location_name",
                    "rainfall_analysis",
                    "elevation_analysis",
                    "culvert_analysis",
                    "bottleneck_analysis",
                    "thresholds",
                ),
                output_fields=(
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
                ),
            ),
            input_schema=EvidenceReportInput,
            output_schema=EvidenceReportOutput,
            handler=generate_evidence_report,
            payload_builder=_report_payload,
        ),
    )
