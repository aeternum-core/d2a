"""Allowlisted deterministic tool registry for the D2A Master Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.master_agent.waterlogging_tools import (
    analyze_elevation_slope,
    analyze_rainfall_data,
    check_culvert_capacity,
    generate_evidence_report,
    identify_waterlogging_bottlenecks,
)


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    domain_tags: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    input_fields: tuple[str, ...]
    output_fields: tuple[str, ...]
    func: Callable[[dict[str, Any]], dict[str, Any]]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "domain_tags": list(self.domain_tags),
            "required_capabilities": list(self.required_capabilities),
            "input_fields": list(self.input_fields),
            "output_fields": list(self.output_fields),
        }


class ToolRegistryError(KeyError):
    """Raised when an unknown or unallowlisted tool is requested."""


TOOL_REGISTRY: dict[str, RegisteredTool] = {
    "analyze_rainfall_data": RegisteredTool(
        name="analyze_rainfall_data",
        description="Analyzes rainfall intensity, duration, accumulation, heavy rainfall thresholds, and stress level.",
        domain_tags=("urban_waterlogging", "hydrology", "drainage", "weather"),
        required_capabilities=("rainfall analysis", "intensity", "duration", "weather stress"),
        input_fields=(
            "location_id",
            "rainfall_intensity_mm_hr",
            "rainfall_duration_hr",
            "heavy_rainfall_threshold_mm_hr",
        ),
        output_fields=(
            "accumulated_rainfall_mm",
            "is_heavy_rainfall",
            "rainfall_stress_level",
            "risk_contribution",
            "evidence",
        ),
        func=analyze_rainfall_data,
    ),
    "analyze_elevation_slope": RegisteredTool(
        name="analyze_elevation_slope",
        description="Evaluates terrain slope gradient, low-gradient zones, local depression depth, and water retention potential.",
        domain_tags=("urban_waterlogging", "topography", "elevation", "drainage"),
        required_capabilities=("elevation", "slope", "terrain", "depression", "retention"),
        input_fields=(
            "location_id",
            "slope_percent",
            "elevation_m",
            "local_depression_cm",
        ),
        output_fields=(
            "slope_classification",
            "is_low_gradient",
            "has_significant_depression",
            "water_retention_potential",
            "evidence",
        ),
        func=analyze_elevation_slope,
    ),
    "check_culvert_capacity": RegisteredTool(
        name="check_culvert_capacity",
        description="Calculates blockage-adjusted effective culvert capacity, demand-to-capacity ratio (DCR), and connectivity status.",
        domain_tags=("urban_waterlogging", "infrastructure", "drainage", "culvert"),
        required_capabilities=("culvert", "drainage capacity", "blockage", "runoff demand", "connectivity"),
        input_fields=(
            "location_id",
            "runoff_demand_m3_s",
            "culvert_capacity_m3_s",
            "blockage_ratio",
            "drainage_connected",
        ),
        output_fields=(
            "effective_capacity_m3_s",
            "demand_to_capacity_ratio",
            "capacity_status",
            "drainage_connected",
            "evidence",
        ),
        func=check_culvert_capacity,
    ),
    "identify_waterlogging_bottlenecks": RegisteredTool(
        name="identify_waterlogging_bottlenecks",
        description="Synthesizes rainfall, elevation, and culvert analyses with configured AgentSpec rules to classify bottlenecks and uncertainty.",
        domain_tags=("urban_waterlogging", "diagnosis", "bottleneck", "drainage"),
        required_capabilities=("bottleneck identification", "risk classification", "prioritization"),
        input_fields=(
            "location_id",
            "rainfall_analysis",
            "elevation_analysis",
            "culvert_analysis",
            "thresholds",
        ),
        output_fields=(
            "is_bottleneck",
            "risk_classification",
            "confidence",
            "inspection_priority",
            "uncertainty_flagged",
        ),
        func=identify_waterlogging_bottlenecks,
    ),
    "generate_evidence_report": RegisteredTool(
        name="generate_evidence_report",
        description="Generates a structured engineering evidence report with findings, cited evidence references, alternative hypotheses, and missing-data flags.",
        domain_tags=("urban_waterlogging", "reporting", "evidence", "explanation"),
        required_capabilities=("evidence report", "hypotheses", "missing data", "structured output"),
        input_fields=(
            "location_id",
            "rainfall_analysis",
            "elevation_analysis",
            "culvert_analysis",
            "bottleneck_analysis",
        ),
        output_fields=(
            "summary",
            "findings",
            "evidence_references",
            "alternative_hypotheses",
            "missing_data_flags",
            "unsupported_claims",
        ),
        func=generate_evidence_report,
    ),
}


def list_registered_tools() -> list[dict[str, Any]]:
    """Return metadata for all allowlisted tools."""
    return [tool.to_metadata() for tool in TOOL_REGISTRY.values()]


def get_registered_tool_names() -> list[str]:
    """Return exact allowlisted tool names."""
    return list(TOOL_REGISTRY.keys())


def validate_tool_selection(tool_names: list[str]) -> list[str]:
    """Filter strictly to allowlisted tools while preserving order and uniqueness."""
    validated: list[str] = []
    for name in tool_names:
        if name in TOOL_REGISTRY and name not in validated:
            validated.append(name)
    return validated


def execute_tool(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered deterministic tool by exact allowlisted name."""
    if name not in TOOL_REGISTRY:
        raise ToolRegistryError(
            f"Tool '{name}' is not in the allowlisted D2A tool registry. "
            f"Available tools: {', '.join(TOOL_REGISTRY.keys())}"
        )
    return TOOL_REGISTRY[name].func(payload)
