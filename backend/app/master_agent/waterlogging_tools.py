"""Five deterministic urban waterlogging engineering tools with Pydantic validation.

All engineering outputs are derived strictly from numeric inputs and configured
AgentSpec thresholds — zero LLM-fabricated numerical values.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.models.schemas import ThresholdConfig


# ============================================================================
# Tool 1: analyze_rainfall_data
# ============================================================================

class RainfallInput(BaseModel):
    location_id: str
    rainfall_intensity_mm_hr: float = Field(ge=0.0)
    rainfall_duration_hr: float = Field(gt=0.0)
    heavy_rainfall_threshold_mm_hr: float = Field(default=35.0, ge=5.0)
    extreme_rainfall_threshold_mm_hr: float = Field(default=60.0, ge=10.0)
    long_duration_threshold_hr: float = Field(default=2.0, ge=0.25)


class RainfallOutput(BaseModel):
    tool_name: str = "analyze_rainfall_data"
    location_id: str
    rainfall_intensity_mm_hr: float
    rainfall_duration_hr: float
    accumulated_rainfall_mm: float
    is_heavy_rainfall: bool
    is_extreme_rainfall: bool
    is_long_duration: bool
    rainfall_stress_level: str
    risk_contribution: float
    evidence: list[str]
    missing_data_flags: list[str]


def analyze_rainfall_data(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate rainfall intensity, accumulation, duration, and stress level."""
    data = RainfallInput.model_validate(payload)
    accumulated = round(data.rainfall_intensity_mm_hr * data.rainfall_duration_hr, 2)
    is_heavy = data.rainfall_intensity_mm_hr >= data.heavy_rainfall_threshold_mm_hr
    is_extreme = data.rainfall_intensity_mm_hr >= data.extreme_rainfall_threshold_mm_hr
    is_long = data.rainfall_duration_hr >= data.long_duration_threshold_hr

    if is_extreme:
        stress = "extreme"
        risk = 1.0 if is_long else 0.85
    elif is_heavy:
        stress = "high"
        risk = 0.75 if is_long else 0.6
    elif data.rainfall_intensity_mm_hr >= data.heavy_rainfall_threshold_mm_hr * 0.7:
        stress = "moderate"
        risk = 0.4
    else:
        stress = "low"
        risk = 0.15

    evidence = [
        f"Rainfall intensity {data.rainfall_intensity_mm_hr:.1f} mm/hr vs heavy threshold "
        f"{data.heavy_rainfall_threshold_mm_hr:.1f} mm/hr ({stress} stress).",
        f"Accumulated rainfall {accumulated:.1f} mm over {data.rainfall_duration_hr:.1f} hr "
        f"({'long duration' if is_long else 'short duration'}).",
    ]
    return RainfallOutput(
        location_id=data.location_id,
        rainfall_intensity_mm_hr=data.rainfall_intensity_mm_hr,
        rainfall_duration_hr=data.rainfall_duration_hr,
        accumulated_rainfall_mm=accumulated,
        is_heavy_rainfall=is_heavy,
        is_extreme_rainfall=is_extreme,
        is_long_duration=is_long,
        rainfall_stress_level=stress,
        risk_contribution=round(risk, 3),
        evidence=evidence,
        missing_data_flags=[],
    ).model_dump()


# ============================================================================
# Tool 2: analyze_elevation_slope
# ============================================================================

class ElevationInput(BaseModel):
    location_id: str
    slope_percent: float | None = Field(default=None, ge=0.0)
    elevation_m: float | None = None
    local_depression_cm: float | None = Field(default=None, ge=0.0)
    low_slope_threshold_percent: float = Field(default=1.5, ge=0.1)
    depression_threshold_cm: float = Field(default=15.0, ge=1.0)


class ElevationOutput(BaseModel):
    tool_name: str = "analyze_elevation_slope"
    location_id: str
    slope_percent: float | None
    elevation_m: float | None
    local_depression_cm: float | None
    slope_classification: str
    is_low_gradient: bool | None
    has_significant_depression: bool | None
    water_retention_potential: str
    risk_contribution: float | None
    evidence: list[str]
    missing_data_flags: list[str]


def analyze_elevation_slope(payload: dict[str, Any]) -> dict[str, Any]:
    """Assess surface gradient, local depression depth, and water retention risk."""
    data = ElevationInput.model_validate(payload)
    missing: list[str] = []
    evidence: list[str] = []

    if data.slope_percent is None:
        missing.append("slope_percent")
        slope_class = "unknown"
        is_low_grad = None
    elif data.slope_percent <= data.low_slope_threshold_percent:
        slope_class = "flat_to_low_gradient"
        is_low_grad = True
        evidence.append(
            f"Surface slope {data.slope_percent:.2f}% is at/below low-gradient threshold "
            f"{data.low_slope_threshold_percent:.2f}% (slow natural runoff)."
        )
    elif data.slope_percent <= 3.0:
        slope_class = "moderate_gradient"
        is_low_grad = False
        evidence.append(f"Surface slope {data.slope_percent:.2f}% provides moderate drainage gradient.")
    else:
        slope_class = "steep_gradient"
        is_low_grad = False
        evidence.append(f"Surface slope {data.slope_percent:.2f}% promotes rapid gravitational runoff.")

    if data.local_depression_cm is None:
        missing.append("local_depression_cm")
        has_dep = None
    else:
        has_dep = data.local_depression_cm >= data.depression_threshold_cm
        evidence.append(
            f"Local depression depth {data.local_depression_cm:.1f} cm "
            f"({'exceeds' if has_dep else 'below'} {data.depression_threshold_cm:.1f} cm retention threshold)."
        )

    if data.elevation_m is not None:
        evidence.append(f"Surveyed road elevation: {data.elevation_m:.1f} m.")
    else:
        missing.append("elevation_m")

    if is_low_grad is None and has_dep is None:
        retention = "unknown"
        risk = None
    elif is_low_grad and has_dep:
        retention = "high"
        risk = 0.9
    elif is_low_grad or has_dep:
        retention = "moderate"
        risk = 0.55
    else:
        retention = "low"
        risk = 0.1

    return ElevationOutput(
        location_id=data.location_id,
        slope_percent=data.slope_percent,
        elevation_m=data.elevation_m,
        local_depression_cm=data.local_depression_cm,
        slope_classification=slope_class,
        is_low_gradient=is_low_grad,
        has_significant_depression=has_dep,
        water_retention_potential=retention,
        risk_contribution=risk,
        evidence=evidence,
        missing_data_flags=missing,
    ).model_dump()


# ============================================================================
# Tool 3: check_culvert_capacity
# ============================================================================

class CulvertInput(BaseModel):
    location_id: str
    runoff_demand_m3_s: float | None = Field(default=None, ge=0.0)
    culvert_capacity_m3_s: float | None = Field(default=None, gt=0.0)
    blockage_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    drainage_connected: bool | None = None
    high_blockage_threshold: float = Field(default=0.40, ge=0.05, le=0.99)
    bottleneck_dcr_threshold: float = Field(default=1.0, ge=0.3, le=3.0)
    critical_dcr_threshold: float = Field(default=1.2, ge=0.5, le=5.0)


class CulvertOutput(BaseModel):
    tool_name: str = "check_culvert_capacity"
    location_id: str
    runoff_demand_m3_s: float | None
    nominal_capacity_m3_s: float | None
    blockage_ratio: float | None
    effective_capacity_m3_s: float | None
    demand_to_capacity_ratio: float | None
    drainage_connected: bool | None
    capacity_status: str
    is_high_blockage: bool | None
    is_capacity_exceeded: bool | None
    evidence: list[str]
    missing_data_flags: list[str]


def check_culvert_capacity(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute effective culvert capacity, blockage impact, and demand-to-capacity ratio."""
    data = CulvertInput.model_validate(payload)
    missing: list[str] = []
    evidence: list[str] = []

    if data.runoff_demand_m3_s is None:
        missing.append("runoff_demand_m3_s")
    if data.culvert_capacity_m3_s is None:
        missing.append("culvert_capacity_m3_s")
    if data.blockage_ratio is None:
        missing.append("blockage_ratio")
    if data.drainage_connected is None:
        missing.append("drainage_connected")
    else:
        evidence.append(
            f"Drainage network connectivity: {'confirmed connected' if data.drainage_connected else 'not connected / isolated'}."
        )

    eff_cap: float | None = None
    dcr: float | None = None
    is_high_blockage: bool | None = None
    is_exceeded: bool | None = None
    status = "insufficient_data"

    if data.blockage_ratio is not None:
        is_high_blockage = data.blockage_ratio >= data.high_blockage_threshold
        evidence.append(
            f"Observed culvert blockage ratio {data.blockage_ratio * 100:.0f}% "
            f"({'high blockage' if is_high_blockage else 'manageable blockage'} vs "
            f"{data.high_blockage_threshold * 100:.0f}% threshold)."
        )

    if data.culvert_capacity_m3_s is not None and data.blockage_ratio is not None:
        eff_cap = round(data.culvert_capacity_m3_s * (1.0 - data.blockage_ratio), 4)
        evidence.append(
            f"Effective culvert capacity reduced from {data.culvert_capacity_m3_s:.2f} m3/s "
            f"to {eff_cap:.2f} m3/s after blockage adjustment."
        )

    if data.runoff_demand_m3_s is not None and eff_cap is not None:
        if eff_cap <= 0:
            dcr = None
            status = "completely_blocked"
            is_exceeded = True
            evidence.append("Effective culvert capacity is 0 m3/s (completely blocked).")
        else:
            dcr = round(data.runoff_demand_m3_s / eff_cap, 3)
            is_exceeded = dcr >= data.bottleneck_dcr_threshold
            if dcr >= data.critical_dcr_threshold:
                status = "critical_overload"
            elif dcr >= data.bottleneck_dcr_threshold:
                status = "overload"
            elif dcr >= 0.75:
                status = "elevated_utilization"
            else:
                status = "adequate"
            evidence.append(
                f"Demand-to-capacity ratio (DCR) = {dcr:.3f} "
                f"({data.runoff_demand_m3_s:.2f} / {eff_cap:.2f} m3/s) vs threshold "
                f"{data.bottleneck_dcr_threshold:.2f} -> {status}."
            )
    else:
        evidence.append("Culvert capacity assessment incomplete due to missing hydraulic inputs.")

    return CulvertOutput(
        location_id=data.location_id,
        runoff_demand_m3_s=data.runoff_demand_m3_s,
        nominal_capacity_m3_s=data.culvert_capacity_m3_s,
        blockage_ratio=data.blockage_ratio,
        effective_capacity_m3_s=eff_cap,
        demand_to_capacity_ratio=dcr,
        drainage_connected=data.drainage_connected,
        capacity_status=status,
        is_high_blockage=is_high_blockage,
        is_capacity_exceeded=is_exceeded,
        evidence=evidence,
        missing_data_flags=missing,
    ).model_dump()


# ============================================================================
# Tool 4: identify_waterlogging_bottlenecks
# ============================================================================

class BottleneckInput(BaseModel):
    location_id: str
    rainfall_analysis: dict[str, Any] | None = None
    elevation_analysis: dict[str, Any] | None = None
    culvert_analysis: dict[str, Any] | None = None
    thresholds: dict[str, Any] = Field(default_factory=dict)
    site_photo_available: bool = False


class BottleneckOutput(BaseModel):
    tool_name: str = "identify_waterlogging_bottlenecks"
    location_id: str
    is_bottleneck: bool
    risk_classification: str
    confidence: float
    contributing_factors: list[str]
    triggered_rules: list[str]
    uncertainty_flagged: bool
    missing_data_flags: list[str]
    inspection_priority: str
    evidence: list[str]


def identify_waterlogging_bottlenecks(payload: dict[str, Any]) -> dict[str, Any]:
    """Synthesize rainfall, elevation, and culvert outputs using AgentSpec rules."""
    data = BottleneckInput.model_validate(payload)
    cfg = ThresholdConfig.model_validate(data.thresholds or {})

    rain = data.rainfall_analysis or {}
    elev = data.elevation_analysis or {}
    culv = data.culvert_analysis or {}

    missing: list[str] = []
    missing.extend(rain.get("missing_data_flags", []))
    missing.extend(elev.get("missing_data_flags", []))
    missing.extend(culv.get("missing_data_flags", []))
    if not data.site_photo_available:
        missing.append("site_photo")

    # Core signals
    is_heavy_rain = bool(rain.get("is_heavy_rainfall", False))
    is_extreme_rain = bool(rain.get("is_extreme_rainfall", False))
    is_low_grad = elev.get("is_low_gradient")
    has_dep = elev.get("has_significant_depression")
    dcr = culv.get("demand_to_capacity_ratio")
    capacity_status = culv.get("capacity_status", "insufficient_data")
    drainage_connected = culv.get("drainage_connected")
    is_high_blockage = bool(culv.get("is_high_blockage", False))

    hydraulic_missing = (
        dcr is None
        and capacity_status == "insufficient_data"
    )
    connectivity_missing = drainage_connected is None
    uncertainty_flagged = hydraulic_missing or connectivity_missing or (is_low_grad is None)

    factors: list[str] = []
    triggered_rules: list[str] = []
    evidence: list[str] = []

    if is_heavy_rain:
        factors.append(f"Heavy rainfall ({rain.get('rainfall_intensity_mm_hr')} mm/hr)")
    if is_low_grad:
        factors.append(f"Low surface slope ({elev.get('slope_percent')}%)")
    if has_dep:
        factors.append(f"Local depression ({elev.get('local_depression_cm')} cm)")
    if dcr is not None and dcr >= cfg.bottleneck_dcr_threshold:
        factors.append(
            f"Culvert DCR {dcr:.3f} >= threshold {cfg.bottleneck_dcr_threshold:.2f}"
        )
    if is_high_blockage:
        factors.append(f"High culvert blockage ({(culv.get('blockage_ratio') or 0) * 100:.0f}%)")
    if drainage_connected is False:
        factors.append("Drainage network connectivity is FALSE (isolated surface ponding risk only)")
    if connectivity_missing or hydraulic_missing:
        factors.append("Incomplete hydraulic/connectivity telemetry")

    # Deterministic rule evaluation driven strictly by AgentSpec ThresholdConfig
    predicted = False
    score = 0.0

    # Rule A: Hydraulic overload check (primary engineering rule)
    dcr_triggered = (
        capacity_status == "completely_blocked"
        or (dcr is not None and dcr >= cfg.bottleneck_dcr_threshold)
    )
    if dcr_triggered:
        triggered_rules.append("hydraulic_dcr_threshold_exceeded")
        score += 0.50

    # Rule B: Rainfall stress contribution
    if is_extreme_rain:
        score += 0.25
    elif is_heavy_rain:
        score += 0.15

    # Rule C: Terrain water retention contribution
    terrain_risk = bool(is_low_grad) or bool(has_dep)
    if is_low_grad and has_dep:
        score += 0.25
    elif terrain_risk:
        score += 0.12

    # Rule D: Rainfall-only trigger (can be enabled in naive v1, disabled in optimized v2)
    if cfg.rainfall_alone_can_trigger and is_heavy_rain:
        if is_extreme_rain or has_dep or is_low_grad:
            triggered_rules.append("rainfall_stress_trigger")
            predicted = True

    # Combine primary rule
    if dcr_triggered:
        if cfg.require_elevation_confirmation and not terrain_risk:
            triggered_rules.append("blocked_by_missing_elevation_confirmation")
        else:
            predicted = True

    # Enforce strict drainage connectivity guard when configured
    if cfg.require_drainage_connectivity and drainage_connected is not True:
        if predicted:
            triggered_rules.append("suppressed_by_drainage_connectivity_gate")
        predicted = False

    # Enforce minimum confidence threshold
    confidence = round(min(max(score, 0.05), 0.99), 3)
    if uncertainty_flagged:
        confidence = round(min(confidence, 0.45), 3)

    if predicted and confidence < cfg.min_confidence_for_positive:
        triggered_rules.append("suppressed_by_min_confidence_threshold")
        predicted = False

    # Enforce missing-evidence conservatism when rainfall_alone is disabled
    if not cfg.rainfall_alone_can_trigger and predicted and dcr is None and capacity_status != "completely_blocked":
        triggered_rules.append("suppressed_by_missing_hydraulic_data")
        predicted = False

    # Risk classification and inspection priority
    if uncertainty_flagged and not predicted:
        risk_class = "indeterminate_needs_survey"
        priority = "medium_verify_data"
    elif predicted and (dcr is not None and dcr >= cfg.critical_dcr_threshold):
        risk_class = "critical_bottleneck"
        priority = "p1_immediate_inspection"
    elif predicted:
        risk_class = "potential_bottleneck"
        priority = "p2_scheduled_inspection"
    elif dcr is not None and dcr >= 0.75:
        risk_class = "moderate_monitoring"
        priority = "p3_routine_monitoring"
    else:
        risk_class = "low_risk"
        priority = "p4_no_action"

    evidence.append(
        f"Rule synthesis outcome: is_bottleneck={predicted}, risk={risk_class}, "
        f"confidence={confidence:.2f}, DCR={dcr if dcr is not None else 'N/A'}, "
        f"drainage_connected={drainage_connected}."
    )
    if uncertainty_flagged:
        evidence.append(
            f"Uncertainty flagged due to missing critical fields: {', '.join(sorted(set(missing)))}."
        )

    return BottleneckOutput(
        location_id=data.location_id,
        is_bottleneck=predicted,
        risk_classification=risk_class,
        confidence=confidence,
        contributing_factors=factors,
        triggered_rules=triggered_rules,
        uncertainty_flagged=uncertainty_flagged,
        missing_data_flags=sorted(set(missing)),
        inspection_priority=priority,
        evidence=evidence,
    ).model_dump()


# ============================================================================
# Tool 5: generate_evidence_report
# ============================================================================

class EvidenceReportInput(BaseModel):
    location_id: str
    location_name: str = ""
    rainfall_analysis: dict[str, Any] | None = None
    elevation_analysis: dict[str, Any] | None = None
    culvert_analysis: dict[str, Any] | None = None
    bottleneck_analysis: dict[str, Any] | None = None
    thresholds: dict[str, Any] = Field(default_factory=dict)


class EvidenceReportOutput(BaseModel):
    tool_name: str = "generate_evidence_report"
    location_id: str
    location_name: str
    is_bottleneck: bool
    risk_classification: str
    inspection_priority: str
    confidence: float
    summary: str
    findings: list[str]
    evidence_references: list[dict[str, str]]
    alternative_hypotheses: list[str]
    missing_data_flags: list[str]
    uncertainty_flagged: bool
    unsupported_claims: list[str]
    schema_version: str = "1.0"


def generate_evidence_report(payload: dict[str, Any]) -> dict[str, Any]:
    """Produce a structured, evidence-grounded engineering analysis report."""
    data = EvidenceReportInput.model_validate(payload)
    rain = data.rainfall_analysis or {}
    elev = data.elevation_analysis or {}
    culv = data.culvert_analysis or {}
    bn = data.bottleneck_analysis or {}

    is_bottleneck = bool(bn.get("is_bottleneck", False))
    risk_class = str(bn.get("risk_classification", "indeterminate_needs_survey"))
    priority = str(bn.get("inspection_priority", "medium_verify_data"))
    confidence = float(bn.get("confidence", 0.3))
    missing = list(bn.get("missing_data_flags", []))
    uncertainty = bool(bn.get("uncertainty_flagged", False))

    evidence_refs: list[dict[str, str]] = []
    for source_key, tool_label, tool_data in [
        ("rainfall", "analyze_rainfall_data", rain),
        ("elevation_slope", "analyze_elevation_slope", elev),
        ("culvert_capacity", "check_culvert_capacity", culv),
        ("bottleneck_synthesis", "identify_waterlogging_bottlenecks", bn),
    ]:
        for idx, statement in enumerate(tool_data.get("evidence", []), start=1):
            evidence_refs.append(
                {
                    "ref_id": f"{source_key.upper()}-{idx}",
                    "source_tool": tool_label,
                    "statement": statement,
                }
            )

    findings = list(bn.get("contributing_factors", []))
    if not findings:
        findings = ["No elevated rainfall, terrain, or hydraulic risk indicators detected."]

    # Alternative hypotheses based on actual data signals
    alternatives: list[str] = []
    if is_bottleneck:
        alternatives.append(
            "Downstream outfall backwater or tidal/lake tailwater effects may amplify ponding beyond local culvert DCR."
        )
        if "site_photo" in missing:
            alternatives.append(
                "Without site photographs, unrecorded surface grates or temporary construction barriers could alter effective inflow."
            )
    else:
        if rain.get("is_heavy_rainfall") and elev.get("is_low_gradient") is False:
            alternatives.append(
                "Localized curb-inlet leaf litter could still cause transient sheet flow despite steep slope and adequate culvert capacity."
            )
        if culv.get("drainage_connected") is False:
            alternatives.append(
                "Surface water may pool solely due to missing drainage connectivity rather than culvert overload; confirm connection status on site."
            )
        if uncertainty:
            alternatives.append(
                "Missing hydraulic/connectivity telemetry prevents confirming or ruling out a structural bottleneck until field survey is complete."
            )
        if not alternatives:
            alternatives.append(
                "Extreme cloudbursts exceeding historical design storms could still exceed current nominal capacity."
            )

    # Check for unsupported claims (e.g., claiming confirmed bottleneck without hydraulic evidence)
    unsupported: list[str] = []
    if is_bottleneck and culv.get("demand_to_capacity_ratio") is None and culv.get("capacity_status") != "completely_blocked":
        unsupported.append(
            "Predicted drainage bottleneck without verified hydraulic demand-to-capacity calculation."
        )
    if is_bottleneck and culv.get("drainage_connected") is False:
        unsupported.append(
            "Predicted drainage bottleneck while drainage_connected is explicitly false."
        )

    label_text = (
        f"POTENTIAL BOTTLENECK ({risk_class})"
        if is_bottleneck
        else f"NO CONFIRMED BOTTLENECK ({risk_class})"
    )
    summary = (
        f"{data.location_name or data.location_id}: {label_text}. "
        f"Confidence={confidence:.2f}; priority={priority}. "
        f"Backed by {len(evidence_refs)} deterministic evidence references"
        + (f"; uncertainty flagged ({', '.join(missing)})." if uncertainty else ".")
    )

    return EvidenceReportOutput(
        location_id=data.location_id,
        location_name=data.location_name,
        is_bottleneck=is_bottleneck,
        risk_classification=risk_class,
        inspection_priority=priority,
        confidence=confidence,
        summary=summary,
        findings=findings,
        evidence_references=evidence_refs,
        alternative_hypotheses=alternatives,
        missing_data_flags=sorted(set(missing)),
        uncertainty_flagged=uncertainty,
        unsupported_claims=unsupported,
    ).model_dump()
