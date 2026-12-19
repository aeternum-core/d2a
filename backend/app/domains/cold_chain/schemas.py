"""Independent Pydantic v2 schemas for the Cold Chain Monitoring domain.

Example product temperature ranges are clearly labeled prototype demonstration
defaults, NOT universal food-safety or pharmaceutical regulatory standards.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ProductCategory = Literal["vaccines", "fresh_dairy", "frozen_seafood", "biologics"]

# Demonstration-only example limits (explicitly NOT universal regulatory rules)
DEMO_PRODUCT_PROFILES: dict[str, dict[str, float | int]] = {
    "vaccines": {
        "safe_min_c": 2.0,
        "safe_max_c": 8.0,
        "max_allowed_degree_hours": 1.5,
        "max_door_open_events": 3,
        "max_door_open_minutes": 20,
    },
    "fresh_dairy": {
        "safe_min_c": 1.0,
        "safe_max_c": 4.0,
        "max_allowed_degree_hours": 3.0,
        "max_door_open_events": 4,
        "max_door_open_minutes": 30,
    },
    "frozen_seafood": {
        "safe_min_c": -24.0,
        "safe_max_c": -18.0,
        "max_allowed_degree_hours": 6.0,
        "max_door_open_events": 3,
        "max_door_open_minutes": 25,
    },
    "biologics": {
        "safe_min_c": 2.0,
        "safe_max_c": 8.0,
        "max_allowed_degree_hours": 1.0,
        "max_door_open_events": 2,
        "max_door_open_minutes": 15,
    },
}

REGULATORY_DISCLAIMER = (
    "Prototype demonstration assessment only using configured example limits. "
    "Recommendations do NOT replace qualified food-safety, clinical, or regulatory decisions."
)


class ColdChainThresholds(BaseModel):
    """Configurable Cold Chain decision thresholds (domain-isolated)."""

    model_config = ConfigDict(extra="forbid")

    valid_sensor_min_c: float = Field(default=-40.0, ge=-100.0, le=0.0)
    valid_sensor_max_c: float = Field(default=50.0, ge=10.0, le=120.0)
    exposure_ratio_threshold: float = Field(default=0.65, ge=0.1, le=5.0)
    critical_exposure_ratio: float = Field(default=1.40, ge=0.5, le=10.0)
    peak_deviation_alert_c: float = Field(default=1.5, ge=0.25, le=20.0)
    peak_deviation_alone_can_trigger: bool = True
    require_sensor_calibration: bool = False
    require_zero_invalid_readings: bool = True
    min_confidence_for_positive: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_numeric_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for name, field_info in cls.model_fields.items():
                if name in data and isinstance(data[name], bool) and field_info.annotation in (float, int):
                    raise ValueError(f"{name} must be numeric, not boolean.")
        return data


class ColdChainTestCase(BaseModel):
    """Single labeled synthetic cold-chain monitoring shipment case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    shipment_id: str
    shipment_name: str
    product_category: ProductCategory
    temperature_readings_c: list[float] = Field(default_factory=list)
    sampling_interval_min: int = Field(default=15, gt=0, le=240)
    door_open_events: int = Field(default=0, ge=0)
    total_door_open_min: int = Field(default=0, ge=0)
    sensor_calibrated: bool | None = None
    carrier_notes_available: bool = False
    is_spoilage_risk: bool
    label_rationale: str
    expected_evidence: list[str] = Field(default_factory=list)
    notes: str = ""


# ============================================================================
# Tool Input / Output Schemas (all strict extra="forbid")
# ============================================================================

class ExcursionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    product_category: ProductCategory
    temperature_readings_c: list[float]
    sampling_interval_min: int = Field(gt=0)
    safe_min_c: float
    safe_max_c: float
    valid_sensor_min_c: float = -40.0
    valid_sensor_max_c: float = 50.0


class ExcursionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = "analyze_temperature_excursion"
    shipment_id: str
    product_category: str
    total_readings: int
    valid_reading_count: int
    invalid_reading_count: int
    invalid_readings_sample: list[float | str]
    excursion_reading_count: int
    excursion_event_count: int
    total_excursion_min: float
    max_single_excursion_min: float
    max_deviation_c: float
    degree_hours_outside_range: float
    excursion_severity: str
    evidence: list[str]
    missing_data_flags: list[str]


class ExposureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    product_category: ProductCategory
    temperature_readings_c: list[float]
    sampling_interval_min: int = Field(gt=0)
    safe_min_c: float
    safe_max_c: float
    max_allowed_degree_hours: float = Field(gt=0.0)
    valid_sensor_min_c: float = -40.0
    valid_sensor_max_c: float = 50.0
    exposure_ratio_threshold: float = Field(default=0.65, ge=0.1)
    critical_exposure_ratio: float = Field(default=1.40, ge=0.5)


class ExposureOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = "analyze_exposure_risk"
    shipment_id: str
    max_allowed_degree_hours: float
    degree_hours_outside_range: float
    exposure_ratio: float | None
    repeated_excursion_count: int
    is_budget_exceeded: bool | None
    exposure_risk_category: str
    risk_score: float | None
    contributing_conditions: list[str]
    evidence: list[str]
    missing_data_flags: list[str]


class ComplianceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    product_category: ProductCategory
    total_readings: int = Field(ge=0)
    valid_reading_count: int = Field(ge=0)
    invalid_reading_count: int = Field(ge=0)
    sensor_calibrated: bool | None = None
    door_open_events: int = Field(ge=0)
    total_door_open_min: int = Field(ge=0)
    max_door_open_events: int = Field(ge=0)
    max_door_open_minutes: int = Field(ge=0)
    carrier_notes_available: bool = False


class ComplianceOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = "check_cold_chain_compliance"
    shipment_id: str
    compliance_status: Literal["compliant", "violation", "insufficient_evidence"]
    sensor_calibrated: bool | None
    door_handling_exceeded: bool
    missing_or_invalid_telemetry: bool
    uncertainty_flagged: bool
    violations: list[str]
    evidence: list[str]
    missing_data_flags: list[str]


class RecommendationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    product_category: ProductCategory
    excursion_analysis: dict[str, Any]
    exposure_analysis: dict[str, Any]
    compliance_analysis: dict[str, Any]


class RecommendationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = "generate_cold_chain_recommendations"
    shipment_id: str
    recommended_actions: list[str]
    urgency: str
    disclaimer: str
    evidence: list[str]


class SynthesisInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    excursion_analysis: dict[str, Any]
    exposure_analysis: dict[str, Any]
    compliance_analysis: dict[str, Any]
    recommendations: dict[str, Any] | None = None
    thresholds: dict[str, Any] = Field(default_factory=dict)


class SynthesisOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = "synthesize_cold_chain_assessment"
    shipment_id: str
    is_spoilage_risk: bool
    risk_category: str
    confidence: float
    inspection_priority: str
    triggered_rules: list[str]
    contributing_factors: list[str]
    uncertainty_flagged: bool
    missing_data_flags: list[str]
    recommended_actions: list[str]
    evidence: list[str]


class ColdChainReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    shipment_name: str = ""
    product_category: str = ""
    excursion_analysis: dict[str, Any]
    exposure_analysis: dict[str, Any]
    compliance_analysis: dict[str, Any]
    recommendations: dict[str, Any] | None = None
    synthesis: dict[str, Any]


class ColdChainReportOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = "generate_cold_chain_report"
    shipment_id: str
    shipment_name: str
    product_category: str
    is_spoilage_risk: bool
    risk_category: str
    inspection_priority: str
    confidence: float
    summary: str
    findings: list[str]
    evidence_references: list[dict[str, str]]
    limitations: list[str]
    alternative_hypotheses: list[str]
    recommended_actions: list[str]
    missing_data_flags: list[str]
    uncertainty_flagged: bool
    unsupported_claims: list[str]
    regulatory_disclaimer: str
    schema_version: str = "1.0"
