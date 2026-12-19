"""Six deterministic Cold Chain Monitoring tools wrapped as Phase 2A ToolPlugins.

Zero network calls, zero database calls, strictly self-contained domain logic.
"""

from __future__ import annotations

import math
from typing import Any

from app.domains.cold_chain.schemas import (
    DEMO_PRODUCT_PROFILES,
    REGULATORY_DISCLAIMER,
    ColdChainReportInput,
    ColdChainReportOutput,
    ColdChainThresholds,
    ComplianceInput,
    ComplianceOutput,
    ExcursionInput,
    ExcursionOutput,
    ExposureInput,
    ExposureOutput,
    RecommendationInput,
    RecommendationOutput,
    SynthesisInput,
    SynthesisOutput,
)
from app.domains.contracts import ToolMetadata, ToolPlugin

DOMAIN_ID = "cold_chain_monitoring"


def _scan_readings(
    readings: list[float],
    sampling_interval_min: int,
    safe_min_c: float,
    safe_max_c: float,
    valid_min_c: float,
    valid_max_c: float,
) -> dict[str, Any]:
    valid_count = 0
    invalid_samples: list[float | str] = []
    excursion_readings = 0
    event_count = 0
    in_event = False
    cur_event_readings = 0
    max_event_readings = 0
    max_deviation = 0.0
    degree_hours = 0.0

    for r in readings:
        if not math.isfinite(r):
            if math.isnan(r):
                invalid_samples.append("NaN")
            else:
                invalid_samples.append("Infinity" if r > 0 else "-Infinity")
            in_event = False
            cur_event_readings = 0
            continue
        if r < valid_min_c or r > valid_max_c:
            invalid_samples.append(r)
            in_event = False
            cur_event_readings = 0
            continue

        valid_count += 1
        if r > safe_max_c:
            dev = r - safe_max_c
        elif r < safe_min_c:
            dev = safe_min_c - r
        else:
            dev = 0.0

        if dev > 0.0:
            excursion_readings += 1
            degree_hours += dev * (sampling_interval_min / 60.0)
            if dev > max_deviation:
                max_deviation = dev
            if not in_event:
                event_count += 1
                in_event = True
            cur_event_readings += 1
            if cur_event_readings > max_event_readings:
                max_event_readings = cur_event_readings
        else:
            in_event = False
            cur_event_readings = 0

    return {
        "total_readings": len(readings),
        "valid_reading_count": valid_count,
        "invalid_reading_count": len(invalid_samples),
        "invalid_samples": invalid_samples[:5],
        "excursion_reading_count": excursion_readings,
        "excursion_event_count": event_count,
        "total_excursion_min": round(excursion_readings * sampling_interval_min, 2),
        "max_single_excursion_min": round(max_event_readings * sampling_interval_min, 2),
        "max_deviation_c": round(max_deviation, 3),
        "degree_hours_outside_range": round(degree_hours, 4),
    }


def analyze_temperature_excursion(payload: dict[str, Any]) -> dict[str, Any]:
    data = ExcursionInput.model_validate(payload)
    stats = _scan_readings(
        data.temperature_readings_c,
        data.sampling_interval_min,
        data.safe_min_c,
        data.safe_max_c,
        data.valid_sensor_min_c,
        data.valid_sensor_max_c,
    )
    missing: list[str] = []
    evidence: list[str] = []

    if stats["total_readings"] == 0 or stats["valid_reading_count"] == 0:
        missing.append("temperature_readings_c")
        severity = "indeterminate"
        evidence.append("No valid temperature readings available to evaluate excursions.")
    else:
        if stats["invalid_reading_count"] > 0:
            missing.append("valid_sensor_readings")
            severity = "indeterminate"
            evidence.append(
                f"Detected {stats['invalid_reading_count']} invalid/out-of-range reading(s) "
                f"(sample={stats['invalid_samples']}); excluded from thermal math."
            )
        elif stats["excursion_reading_count"] == 0:
            severity = "none"
        elif stats["max_deviation_c"] >= 4.0 or stats["total_excursion_min"] >= 90.0:
            severity = "severe"
        elif stats["max_deviation_c"] >= 2.0 or stats["total_excursion_min"] >= 45.0:
            severity = "moderate"
        else:
            severity = "minor"

        evidence.append(
            f"Range [{data.safe_min_c:.1f}, {data.safe_max_c:.1f}] C ({data.product_category}): "
            f"{stats['excursion_event_count']} excursion event(s), {stats['total_excursion_min']:.0f} min total, "
            f"peak deviation {stats['max_deviation_c']:.2f} C, {stats['degree_hours_outside_range']:.3f} C*hr."
        )

    return ExcursionOutput(
        shipment_id=data.shipment_id,
        product_category=data.product_category,
        total_readings=stats["total_readings"],
        valid_reading_count=stats["valid_reading_count"],
        invalid_reading_count=stats["invalid_reading_count"],
        invalid_readings_sample=stats["invalid_samples"],
        excursion_reading_count=stats["excursion_reading_count"],
        excursion_event_count=stats["excursion_event_count"],
        total_excursion_min=stats["total_excursion_min"],
        max_single_excursion_min=stats["max_single_excursion_min"],
        max_deviation_c=stats["max_deviation_c"],
        degree_hours_outside_range=stats["degree_hours_outside_range"],
        excursion_severity=severity,
        evidence=evidence,
        missing_data_flags=missing,
    ).model_dump()


def analyze_exposure_risk(payload: dict[str, Any]) -> dict[str, Any]:
    data = ExposureInput.model_validate(payload)
    stats = _scan_readings(
        data.temperature_readings_c,
        data.sampling_interval_min,
        data.safe_min_c,
        data.safe_max_c,
        data.valid_sensor_min_c,
        data.valid_sensor_max_c,
    )
    missing: list[str] = []
    evidence: list[str] = []
    factors: list[str] = []

    if stats["valid_reading_count"] == 0 or stats["invalid_reading_count"] > 0:
        if stats["valid_reading_count"] == 0:
            missing.append("temperature_readings_c")
        if stats["invalid_reading_count"] > 0:
            missing.append("valid_sensor_readings")
        evidence.append("Exposure ratio marked indeterminate due to missing or invalid sensor readings.")
        return ExposureOutput(
            shipment_id=data.shipment_id,
            max_allowed_degree_hours=data.max_allowed_degree_hours,
            degree_hours_outside_range=stats["degree_hours_outside_range"],
            exposure_ratio=None,
            repeated_excursion_count=stats["excursion_event_count"],
            is_budget_exceeded=None,
            exposure_risk_category="indeterminate",
            risk_score=None,
            contributing_conditions=["Incomplete or invalid temperature telemetry"],
            evidence=evidence,
            missing_data_flags=missing,
        ).model_dump()

    ratio = round(stats["degree_hours_outside_range"] / data.max_allowed_degree_hours, 4)
    exceeded = ratio >= data.exposure_ratio_threshold
    repeated_bonus = min(0.20, 0.05 * max(0, stats["excursion_event_count"] - 1))
    score = round(min(max(ratio * 0.65 + repeated_bonus, 0.05), 0.99), 3)

    if ratio >= data.critical_exposure_ratio:
        category = "high"
    elif ratio >= data.exposure_ratio_threshold:
        category = "moderate"
    elif ratio > 0.0:
        category = "low"
    else:
        category = "minimal"

    if ratio >= data.exposure_ratio_threshold:
        factors.append(f"Exposure ratio {ratio:.3f} >= threshold {data.exposure_ratio_threshold:.2f}")
    if stats["excursion_event_count"] >= 2:
        factors.append(f"Repeated excursions ({stats['excursion_event_count']} separate events)")
    if stats["max_deviation_c"] >= 2.0:
        factors.append(f"Peak deviation {stats['max_deviation_c']:.2f} C outside safe band")
    if not factors:
        factors.append("Cumulative thermal exposure remained within configured example budget.")

    evidence.append(
        f"Cumulative thermal exposure {stats['degree_hours_outside_range']:.3f} / "
        f"{data.max_allowed_degree_hours:.2f} C*hr -> ratio={ratio:.3f} ({category} risk)."
    )

    return ExposureOutput(
        shipment_id=data.shipment_id,
        max_allowed_degree_hours=data.max_allowed_degree_hours,
        degree_hours_outside_range=stats["degree_hours_outside_range"],
        exposure_ratio=ratio,
        repeated_excursion_count=stats["excursion_event_count"],
        is_budget_exceeded=exceeded,
        exposure_risk_category=category,
        risk_score=score,
        contributing_conditions=factors,
        evidence=evidence,
        missing_data_flags=missing,
    ).model_dump()


def check_cold_chain_compliance(payload: dict[str, Any]) -> dict[str, Any]:
    data = ComplianceInput.model_validate(payload)
    missing: list[str] = []
    violations: list[str] = []
    evidence: list[str] = []

    if data.total_readings == 0 or data.valid_reading_count == 0:
        missing.append("temperature_readings_c")
    if data.invalid_reading_count > 0:
        missing.append("valid_sensor_readings")
    if data.sensor_calibrated is None:
        missing.append("sensor_calibrated")
    elif data.sensor_calibrated is False:
        missing.append("sensor_calibration_invalid")
    if not data.carrier_notes_available:
        missing.append("carrier_notes")

    door_exceeded = (
        data.door_open_events > data.max_door_open_events
        or data.total_door_open_min > data.max_door_open_minutes
    )
    if door_exceeded:
        violations.append(
            f"Door handling exceeded example limits ({data.door_open_events}/{data.max_door_open_events} events, "
            f"{data.total_door_open_min}/{data.max_door_open_minutes} min)."
        )

    missing_or_invalid = (
        data.total_readings == 0
        or data.valid_reading_count == 0
        or data.invalid_reading_count > 0
        or data.sensor_calibrated is not True
    )
    uncertainty = missing_or_invalid

    if missing_or_invalid:
        status = "insufficient_evidence"
        evidence.append(
            "Compliance status is INSUFFICIENT_EVIDENCE (not safe and not confirmed violation) "
            f"due to telemetry/calibration gap: {', '.join(sorted(set(missing)))}."
        )
    elif violations:
        status = "violation"
        evidence.extend(violations)
    else:
        status = "compliant"
        evidence.append(
            f"Calibrated logger verified ({data.valid_reading_count} valid readings); "
            f"door handling within limits ({data.door_open_events} events, {data.total_door_open_min} min)."
        )

    return ComplianceOutput(
        shipment_id=data.shipment_id,
        compliance_status=status,
        sensor_calibrated=data.sensor_calibrated,
        door_handling_exceeded=door_exceeded,
        missing_or_invalid_telemetry=missing_or_invalid,
        uncertainty_flagged=uncertainty,
        violations=violations,
        evidence=evidence,
        missing_data_flags=sorted(set(missing)),
    ).model_dump()


def generate_cold_chain_recommendations(payload: dict[str, Any]) -> dict[str, Any]:
    data = RecommendationInput.model_validate(payload)
    exc = data.excursion_analysis
    exp = data.exposure_analysis
    comp = data.compliance_analysis
    actions: list[str] = []

    if comp.get("compliance_status") == "insufficient_evidence":
        actions.append("Quarantine shipment pending QA review and manual sensor calibration/data-log verification.")
        urgency = "medium_verify_telemetry"
    elif exp.get("exposure_risk_category") == "high":
        actions.append(f"Hold {data.product_category} lot from distribution and escalate immediately to QA lead.")
        actions.append("Inspect refrigeration unit setpoint, door seal integrity, and backup logger records.")
        urgency = "p1_immediate_hold"
    elif exp.get("exposure_risk_category") == "moderate" or comp.get("door_handling_exceeded"):
        actions.append("Flag lot for targeted quality inspection and review door-opening SOP compliance.")
        urgency = "p2_scheduled_qa_review"
    else:
        actions.append("Release under standard monitoring SOP and archive logger trace.")
        urgency = "p4_routine_release"

    if exc.get("excursion_event_count", 0) >= 2:
        actions.append("Schedule compressor cycling and thermal-curtain maintenance check.")

    return RecommendationOutput(
        shipment_id=data.shipment_id,
        recommended_actions=actions,
        urgency=urgency,
        disclaimer=REGULATORY_DISCLAIMER,
        evidence=[f"Generated {len(actions)} operational action(s) (urgency={urgency})."],
    ).model_dump()


def synthesize_cold_chain_assessment(payload: dict[str, Any]) -> dict[str, Any]:
    data = SynthesisInput.model_validate(payload)
    cfg = ColdChainThresholds.model_validate(data.thresholds or {})
    exc = data.excursion_analysis
    exp = data.exposure_analysis
    comp = data.compliance_analysis
    rec = data.recommendations or {}

    missing = sorted(
        set(exc.get("missing_data_flags", []))
        | set(exp.get("missing_data_flags", []))
        | set(comp.get("missing_data_flags", []))
    )
    uncertainty = bool(comp.get("uncertainty_flagged", False)) or (exp.get("exposure_ratio") is None)
    ratio = exp.get("exposure_ratio")
    max_dev = float(exc.get("max_deviation_c", 0.0))
    sensor_calibrated = comp.get("sensor_calibrated")
    invalid_count = int(exc.get("invalid_reading_count", 0))

    triggered: list[str] = []
    factors = list(exp.get("contributing_conditions", []))
    predicted = False

    if ratio is not None and ratio >= cfg.exposure_ratio_threshold:
        triggered.append("exposure_ratio_threshold_exceeded")
        predicted = True

    if cfg.peak_deviation_alone_can_trigger and max_dev >= cfg.peak_deviation_alert_c:
        triggered.append("peak_deviation_screening_trigger")
        factors.append(f"Peak deviation {max_dev:.2f} C >= alert threshold {cfg.peak_deviation_alert_c:.2f} C")
        predicted = True

    if cfg.require_sensor_calibration and sensor_calibrated is not True:
        if predicted:
            triggered.append("suppressed_by_uncalibrated_sensor_gate")
        predicted = False

    if cfg.require_zero_invalid_readings and invalid_count > 0:
        if predicted:
            triggered.append("suppressed_by_invalid_readings_gate")
        predicted = False

    if uncertainty and not predicted:
        # Ensure missing/invalid telemetry never silently passes as safe
        risk_cat = "indeterminate_needs_qa"
        priority = "medium_verify_telemetry"
        confidence = 0.35
    else:
        raw_conf = float(exp.get("risk_score") if exp.get("risk_score") is not None else 0.4)
        if uncertainty:
            raw_conf = min(raw_conf, 0.45)
        confidence = round(min(max(raw_conf, 0.05), 0.99), 3)
        if predicted and confidence < cfg.min_confidence_for_positive:
            triggered.append("suppressed_by_min_confidence_threshold")
            predicted = False

        if predicted and ratio is not None and ratio >= cfg.critical_exposure_ratio:
            risk_cat = "high_spoilage_risk"
            priority = "p1_immediate_hold"
        elif predicted:
            risk_cat = "potential_spoilage_risk"
            priority = "p2_scheduled_qa_review"
        elif ratio is not None and ratio > 0.0:
            risk_cat = "low_transient_excursion"
            priority = "p3_routine_monitoring"
        else:
            risk_cat = "within_configured_limits"
            priority = "p4_no_action"

    evidence = [
        f"Synthesis outcome: is_spoilage_risk={predicted}, risk_category={risk_cat}, "
        f"exposure_ratio={ratio if ratio is not None else 'N/A'}, sensor_calibrated={sensor_calibrated}."
    ]
    if uncertainty:
        evidence.append(f"Uncertainty flagged due to telemetry/calibration issue(s): {', '.join(missing)}.")

    return SynthesisOutput(
        shipment_id=data.shipment_id,
        is_spoilage_risk=predicted,
        risk_category=risk_cat,
        confidence=confidence,
        inspection_priority=priority,
        triggered_rules=triggered,
        contributing_factors=factors,
        uncertainty_flagged=uncertainty,
        missing_data_flags=missing,
        recommended_actions=list(rec.get("recommended_actions", [])),
        evidence=evidence,
    ).model_dump()


def generate_cold_chain_report(payload: dict[str, Any]) -> dict[str, Any]:
    data = ColdChainReportInput.model_validate(payload)
    exc = data.excursion_analysis
    exp = data.exposure_analysis
    comp = data.compliance_analysis
    syn = data.synthesis

    is_risk = bool(syn.get("is_spoilage_risk", False))
    risk_cat = str(syn.get("risk_category", "indeterminate_needs_qa"))
    priority = str(syn.get("inspection_priority", "medium_verify_telemetry"))
    confidence = float(syn.get("confidence", 0.35))
    missing = sorted(set(syn.get("missing_data_flags", [])))
    uncertainty = bool(syn.get("uncertainty_flagged", False))

    evidence_refs: list[dict[str, str]] = []
    for key, tool_name, src in (
        ("EXC", "analyze_temperature_excursion", exc),
        ("EXP", "analyze_exposure_risk", exp),
        ("COMP", "check_cold_chain_compliance", comp),
        ("SYN", "synthesize_cold_chain_assessment", syn),
    ):
        for idx, stmt in enumerate(src.get("evidence", []), start=1):
            evidence_refs.append({"ref_id": f"{key}-{idx}", "source_tool": tool_name, "statement": stmt})

    limitations = [
        "Assessment uses synthetic demonstration thresholds, not certified Arrhenius shelf-life curves.",
        "Single-probe temperature logs may not capture spatial hot spots inside pallet interiors.",
    ]
    if uncertainty:
        limitations.append("Missing, invalid, or uncalibrated readings prevent definitive pass/fail classification.")

    alternatives: list[str] = []
    if is_risk:
        alternatives.append("Probe placement near trailer door may over-report product core temperature.")
    elif uncertainty:
        alternatives.append("True core product temperature cannot be confirmed until calibrated backup logs are reviewed.")
    else:
        alternatives.append("Pre-loading staging delays outside logger start time are not captured in transit traces.")

    unsupported: list[str] = []
    if is_risk and exp.get("exposure_ratio") is None:
        unsupported.append("Predicted spoilage risk without valid cumulative exposure ratio.")
    if is_risk and comp.get("sensor_calibrated") is False:
        unsupported.append("Predicted spoilage risk while logger calibration is explicitly false.")

    label_text = f"POTENTIAL SPOILAGE RISK ({risk_cat})" if is_risk else f"NO CONFIRMED SPOILAGE RISK ({risk_cat})"
    summary = (
        f"{data.shipment_name or data.shipment_id}: {label_text}. "
        f"Confidence={confidence:.2f}; priority={priority}; "
        f"{len(evidence_refs)} deterministic evidence references"
        + (f"; uncertainty flagged ({', '.join(missing)})." if uncertainty else ".")
    )

    return ColdChainReportOutput(
        shipment_id=data.shipment_id,
        shipment_name=data.shipment_name,
        product_category=data.product_category,
        is_spoilage_risk=is_risk,
        risk_category=risk_cat,
        inspection_priority=priority,
        confidence=confidence,
        summary=summary,
        findings=list(syn.get("contributing_factors", [])) or ["No elevated thermal exposure detected."],
        evidence_references=evidence_refs,
        limitations=limitations,
        alternative_hypotheses=alternatives,
        recommended_actions=list(syn.get("recommended_actions", [])),
        missing_data_flags=missing,
        uncertainty_flagged=uncertainty,
        unsupported_claims=unsupported,
        regulatory_disclaimer=REGULATORY_DISCLAIMER,
    ).model_dump()


# ============================================================================
# Payload Builders (for generic stage-based execution)
# ============================================================================

def _profile(case: dict[str, Any]) -> dict[str, Any]:
    return DEMO_PRODUCT_PROFILES[case["product_category"]]


def _excursion_payload(case: dict[str, Any], thr: dict[str, Any], _out: dict[str, Any]) -> dict[str, Any]:
    prof = _profile(case)
    return {
        "shipment_id": case["shipment_id"],
        "product_category": case["product_category"],
        "temperature_readings_c": case.get("temperature_readings_c", []),
        "sampling_interval_min": case.get("sampling_interval_min", 15),
        "safe_min_c": prof["safe_min_c"],
        "safe_max_c": prof["safe_max_c"],
        "valid_sensor_min_c": thr.get("valid_sensor_min_c", -40.0),
        "valid_sensor_max_c": thr.get("valid_sensor_max_c", 50.0),
    }


def _exposure_payload(case: dict[str, Any], thr: dict[str, Any], _out: dict[str, Any]) -> dict[str, Any]:
    prof = _profile(case)
    return {
        "shipment_id": case["shipment_id"],
        "product_category": case["product_category"],
        "temperature_readings_c": case.get("temperature_readings_c", []),
        "sampling_interval_min": case.get("sampling_interval_min", 15),
        "safe_min_c": prof["safe_min_c"],
        "safe_max_c": prof["safe_max_c"],
        "max_allowed_degree_hours": prof["max_allowed_degree_hours"],
        "valid_sensor_min_c": thr.get("valid_sensor_min_c", -40.0),
        "valid_sensor_max_c": thr.get("valid_sensor_max_c", 50.0),
        "exposure_ratio_threshold": thr.get("exposure_ratio_threshold", 0.65),
        "critical_exposure_ratio": thr.get("critical_exposure_ratio", 1.40),
    }


def _compliance_payload(case: dict[str, Any], _thr: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    prof = _profile(case)
    exc = out.get("analyze_temperature_excursion", {})
    return {
        "shipment_id": case["shipment_id"],
        "product_category": case["product_category"],
        "total_readings": exc.get("total_readings", len(case.get("temperature_readings_c", []))),
        "valid_reading_count": exc.get("valid_reading_count", 0),
        "invalid_reading_count": exc.get("invalid_reading_count", 0),
        "sensor_calibrated": case.get("sensor_calibrated"),
        "door_open_events": case.get("door_open_events", 0),
        "total_door_open_min": case.get("total_door_open_min", 0),
        "max_door_open_events": prof["max_door_open_events"],
        "max_door_open_minutes": prof["max_door_open_minutes"],
        "carrier_notes_available": bool(case.get("carrier_notes_available", False)),
    }


def _recommendation_payload(case: dict[str, Any], _thr: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    return {
        "shipment_id": case["shipment_id"],
        "product_category": case["product_category"],
        "excursion_analysis": out.get("analyze_temperature_excursion", {}),
        "exposure_analysis": out.get("analyze_exposure_risk", {}),
        "compliance_analysis": out.get("check_cold_chain_compliance", {}),
    }


def _synthesis_payload(case: dict[str, Any], thr: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    return {
        "shipment_id": case["shipment_id"],
        "excursion_analysis": out.get("analyze_temperature_excursion", {}),
        "exposure_analysis": out.get("analyze_exposure_risk", {}),
        "compliance_analysis": out.get("check_cold_chain_compliance", {}),
        "recommendations": out.get("generate_cold_chain_recommendations"),
        "thresholds": thr,
    }


def _report_payload(case: dict[str, Any], _thr: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    return {
        "shipment_id": case["shipment_id"],
        "shipment_name": case.get("shipment_name", ""),
        "product_category": case.get("product_category", ""),
        "excursion_analysis": out.get("analyze_temperature_excursion", {}),
        "exposure_analysis": out.get("analyze_exposure_risk", {}),
        "compliance_analysis": out.get("check_cold_chain_compliance", {}),
        "recommendations": out.get("generate_cold_chain_recommendations"),
        "synthesis": out.get("synthesize_cold_chain_assessment", {}),
    }


def build_cold_chain_tools() -> tuple[ToolPlugin, ...]:
    """Build the 6 deterministic Cold Chain Monitoring ToolPlugins."""
    return (
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="analyze_temperature_excursion",
                name="Analyze Temperature Excursion",
                description="Identifies excursions outside configured product ranges, calculates duration and degree-hours, and flags invalid readings.",
                domain_id=DOMAIN_ID,
                stage="analyze",
                capability_tags=("temperature_analysis", "excursion_detection", "sensor_validation"),
                domain_tags=("cold_chain", "thermal", "telemetry"),
                input_fields=("shipment_id", "product_category", "temperature_readings_c", "sampling_interval_min", "safe_min_c", "safe_max_c"),
                output_fields=("excursion_event_count", "total_excursion_min", "max_deviation_c", "degree_hours_outside_range", "invalid_reading_count"),
            ),
            input_schema=ExcursionInput,
            output_schema=ExcursionOutput,
            handler=analyze_temperature_excursion,
            payload_builder=_excursion_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="analyze_exposure_risk",
                name="Analyze Exposure Risk",
                description="Computes cumulative thermal exposure ratio against configured product limits and classifies spoilage risk.",
                domain_id=DOMAIN_ID,
                stage="analyze",
                capability_tags=("exposure_risk", "thermal_budget", "spoilage_scoring"),
                domain_tags=("cold_chain", "thermal", "risk"),
                input_fields=("shipment_id", "product_category", "temperature_readings_c", "max_allowed_degree_hours"),
                output_fields=("exposure_ratio", "is_budget_exceeded", "exposure_risk_category", "risk_score"),
            ),
            input_schema=ExposureInput,
            output_schema=ExposureOutput,
            handler=analyze_exposure_risk,
            payload_builder=_exposure_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="check_cold_chain_compliance",
                name="Check Cold Chain Compliance",
                description="Evaluates handling telemetry, sensor calibration, and door-open limits; distinguishes insufficient evidence from violations.",
                domain_id=DOMAIN_ID,
                stage="analyze",
                depends_on=("analyze_temperature_excursion",),
                capability_tags=("compliance_check", "calibration_check", "handling_limits"),
                domain_tags=("cold_chain", "compliance", "qa"),
                input_fields=("shipment_id", "total_readings", "valid_reading_count", "invalid_reading_count", "sensor_calibrated", "door_open_events"),
                output_fields=("compliance_status", "uncertainty_flagged", "violations", "missing_data_flags"),
            ),
            input_schema=ComplianceInput,
            output_schema=ComplianceOutput,
            handler=check_cold_chain_compliance,
            payload_builder=_compliance_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="generate_cold_chain_recommendations",
                name="Generate Cold Chain Recommendations",
                description="Produces operational corrective actions with an explicit non-regulatory disclaimer.",
                domain_id=DOMAIN_ID,
                stage="synthesize",
                depends_on=(
                    "analyze_temperature_excursion",
                    "analyze_exposure_risk",
                    "check_cold_chain_compliance",
                ),
                capability_tags=("recommendations", "corrective_actions", "qa_sop"),
                domain_tags=("cold_chain", "operations", "qa"),
                input_fields=("shipment_id", "product_category", "excursion_analysis", "exposure_analysis", "compliance_analysis"),
                output_fields=("recommended_actions", "urgency", "disclaimer"),
            ),
            input_schema=RecommendationInput,
            output_schema=RecommendationOutput,
            handler=generate_cold_chain_recommendations,
            payload_builder=_recommendation_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="synthesize_cold_chain_assessment",
                name="Synthesize Cold Chain Assessment",
                description="Combines excursion, exposure, compliance, and recommendation outputs under configured thresholds to classify spoilage risk.",
                domain_id=DOMAIN_ID,
                stage="synthesize",
                depends_on=(
                    "analyze_temperature_excursion",
                    "analyze_exposure_risk",
                    "check_cold_chain_compliance",
                    "generate_cold_chain_recommendations",
                ),
                capability_tags=("spoilage_risk_classification", "risk_synthesis", "prioritization"),
                domain_tags=("cold_chain", "diagnosis", "synthesis"),
                input_fields=("shipment_id", "excursion_analysis", "exposure_analysis", "compliance_analysis", "recommendations", "thresholds"),
                output_fields=("is_spoilage_risk", "risk_category", "confidence", "inspection_priority", "uncertainty_flagged"),
            ),
            input_schema=SynthesisInput,
            output_schema=SynthesisOutput,
            handler=synthesize_cold_chain_assessment,
            payload_builder=_synthesis_payload,
        ),
        ToolPlugin(
            meta=ToolMetadata(
                tool_id="generate_cold_chain_report",
                name="Generate Cold Chain Report",
                description="Builds a structured cold-chain report with evidence references, limitations, alternative hypotheses, recommendations, and disclaimer.",
                domain_id=DOMAIN_ID,
                stage="report",
                depends_on=(
                    "analyze_temperature_excursion",
                    "analyze_exposure_risk",
                    "check_cold_chain_compliance",
                    "generate_cold_chain_recommendations",
                    "synthesize_cold_chain_assessment",
                ),
                capability_tags=("evidence_reporting", "limitations", "structured_output"),
                domain_tags=("cold_chain", "reporting", "qa"),
                input_fields=("shipment_id", "shipment_name", "product_category", "excursion_analysis", "exposure_analysis", "compliance_analysis", "synthesis"),
                output_fields=("is_spoilage_risk", "risk_category", "summary", "evidence_references", "limitations", "recommended_actions", "regulatory_disclaimer"),
            ),
            input_schema=ColdChainReportInput,
            output_schema=ColdChainReportOutput,
            handler=generate_cold_chain_report,
            payload_builder=_report_payload,
        ),
    )
