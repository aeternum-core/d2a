"""Offline tests for Milestone 2 / Phase 2B: Waterlogging & Cold Chain domain bundles.

Proves two genuinely distinct domains share Phase 2A contracts and registry
without cross-domain contamination, network calls, LLM calls, or DB writes.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from app.domains import (
    DomainRegistrationError,
    ToolRegistryError,
    ToolValidationError,
    build_cold_chain_bundle,
    build_waterlogging_bundle,
    create_default_registry,
    create_isolated_registry,
    register_default_domains,
)
from app.domains.cold_chain.schemas import REGULATORY_DISCLAIMER, ColdChainTestCase
from app.master_agent.waterlogging_tools import (
    analyze_elevation_slope,
    analyze_rainfall_data,
    check_culvert_capacity,
    generate_evidence_report,
    identify_waterlogging_bottlenecks,
)
from app.services.dataset_service import load_benchmark_dataset


def _run_bundle_pipeline(bundle, case_dict: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    """Execute a bundle's tools in stage order (analyze -> synthesize -> report)."""
    stage_order = ("analyze", "synthesize", "report")
    outputs: dict[str, dict[str, Any]] = {}
    for stage in stage_order:
        for plugin in bundle.tools:
            if plugin.meta.stage != stage:
                continue
            payload = plugin.payload_builder(case_dict, thresholds, outputs)
            outputs[plugin.meta.tool_id] = plugin.execute(payload)
    return outputs


# ----------------------------------------------------------------------------
# 1. Waterlogging Domain Bundle Tests
# ----------------------------------------------------------------------------

def test_waterlogging_bundle_validates_and_wraps_all_five_tools():
    bundle = build_waterlogging_bundle()
    assert bundle.id == "urban_waterlogging"
    assert bundle.name == "Urban Waterlogging Analysis"
    tool_ids = [t.meta.tool_id for t in bundle.tools]
    assert tool_ids == [
        "analyze_rainfall_data",
        "analyze_elevation_slope",
        "check_culvert_capacity",
        "identify_waterlogging_bottlenecks",
        "generate_evidence_report",
    ]
    assert all(t.meta.domain_id == "urban_waterlogging" for t in bundle.tools)
    assert bundle.synthesis_tool_id == "identify_waterlogging_bottlenecks"
    assert bundle.report_tool_id == "generate_evidence_report"


def test_waterlogging_bundle_preserves_exact_calculations():
    reg = create_default_registry()
    bundle = reg.get("urban_waterlogging")
    _, cases = bundle.dataset_loader()
    case = cases[0].model_dump()  # WL-001

    wrapped_outputs = _run_bundle_pipeline(bundle, case, bundle.default_v1_thresholds)

    # Compare directly against untouched released handlers
    direct_rain = analyze_rainfall_data(
        {
            "location_id": case["location_id"],
            "rainfall_intensity_mm_hr": case["rainfall_intensity_mm_hr"],
            "rainfall_duration_hr": case["rainfall_duration_hr"],
            "heavy_rainfall_threshold_mm_hr": 35.0,
            "extreme_rainfall_threshold_mm_hr": 60.0,
            "long_duration_threshold_hr": 2.0,
        }
    )
    direct_elev = analyze_elevation_slope(
        {
            "location_id": case["location_id"],
            "slope_percent": case["slope_percent"],
            "elevation_m": case["elevation_m"],
            "local_depression_cm": case["local_depression_cm"],
            "low_slope_threshold_percent": 1.5,
            "depression_threshold_cm": 15.0,
        }
    )
    direct_culv = check_culvert_capacity(
        {
            "location_id": case["location_id"],
            "runoff_demand_m3_s": case["runoff_demand_m3_s"],
            "culvert_capacity_m3_s": case["culvert_capacity_m3_s"],
            "blockage_ratio": case["blockage_ratio"],
            "drainage_connected": case["drainage_connected"],
            "high_blockage_threshold": 0.40,
            "bottleneck_dcr_threshold": 0.75,
            "critical_dcr_threshold": 1.20,
        }
    )
    direct_bn = identify_waterlogging_bottlenecks(
        {
            "location_id": case["location_id"],
            "rainfall_analysis": direct_rain,
            "elevation_analysis": direct_elev,
            "culvert_analysis": direct_culv,
            "thresholds": bundle.default_v1_thresholds,
            "site_photo_available": bool(case["site_photo_available"]),
        }
    )
    direct_report = generate_evidence_report(
        {
            "location_id": case["location_id"],
            "location_name": case["location_name"],
            "rainfall_analysis": direct_rain,
            "elevation_analysis": direct_elev,
            "culvert_analysis": direct_culv,
            "bottleneck_analysis": direct_bn,
            "thresholds": bundle.default_v1_thresholds,
        }
    )

    assert wrapped_outputs["analyze_rainfall_data"] == direct_rain
    assert wrapped_outputs["analyze_elevation_slope"] == direct_elev
    assert wrapped_outputs["check_culvert_capacity"] == direct_culv
    assert wrapped_outputs["identify_waterlogging_bottlenecks"] == direct_bn
    assert wrapped_outputs["generate_evidence_report"] == direct_report


def test_waterlogging_validation_and_dataset_unchanged():
    reg = create_default_registry()
    with pytest.raises(ToolValidationError) as exc:
        reg.execute_tool(
            "analyze_rainfall_data",
            {"location_id": "L1", "rainfall_intensity_mm_hr": -5.0, "rainfall_duration_hr": 1.0},
            domain_id="urban_waterlogging",
        )
    assert exc.value.phase == "input"

    # Unexpected key rejected even though underlying RainfallInput omits extra="forbid"
    with pytest.raises(ToolValidationError, match="unexpected_extra"):
        reg.execute_tool(
            "analyze_rainfall_data",
            {
                "location_id": "L1",
                "rainfall_intensity_mm_hr": 20.0,
                "rainfall_duration_hr": 1.0,
                "unexpected_extra": True,
            },
            domain_id="urban_waterlogging",
        )

    bundle_meta, bundle_cases = reg.get("urban_waterlogging").dataset_loader()
    direct_meta, direct_cases = load_benchmark_dataset()
    assert bundle_meta == direct_meta
    assert bundle_meta["dataset_name"] == "urban_waterlogging_synthetic_v1"
    assert bundle_meta["case_count"] == 12
    assert bundle_meta["positive_count"] == 6
    assert bundle_meta["negative_count"] == 6
    assert len(bundle_cases) == len(direct_cases) == 12
    assert [c.model_dump() for c in bundle_cases] == [c.model_dump() for c in direct_cases]


# ----------------------------------------------------------------------------
# 2. Cold Chain Monitoring Domain Bundle Tests
# ----------------------------------------------------------------------------

def test_cold_chain_bundle_validates_and_has_zero_waterlogging_references():
    bundle = build_cold_chain_bundle()
    assert bundle.id == "cold_chain_monitoring"
    assert bundle.name == "Cold Chain Monitoring"
    tool_ids = [t.meta.tool_id for t in bundle.tools]
    assert tool_ids == [
        "analyze_temperature_excursion",
        "analyze_exposure_risk",
        "check_cold_chain_compliance",
        "generate_cold_chain_recommendations",
        "synthesize_cold_chain_assessment",
        "generate_cold_chain_report",
    ]
    assert all(t.meta.domain_id == "cold_chain_monitoring" for t in bundle.tools)
    assert bundle.synthesis_tool_id == "synthesize_cold_chain_assessment"
    assert bundle.report_tool_id == "generate_cold_chain_report"

    # Verify zero imports/references to waterlogging inside cold_chain package
    cc_dir = pathlib.Path(__file__).resolve().parent.parent / "app" / "domains" / "cold_chain"
    for py_file in cc_dir.glob("*.py"):
        assert "waterlog" not in py_file.read_text(encoding="utf-8").lower()


def test_cold_chain_excursion_and_exposure_math_exact():
    reg = create_default_registry()
    out = reg.execute_tool(
        "analyze_temperature_excursion",
        {
            "shipment_id": "SHP-TEST",
            "product_category": "vaccines",
            "temperature_readings_c": [6.0, 9.0, 10.5, 11.0, 10.0, 9.0],
            "sampling_interval_min": 15,
            "safe_min_c": 2.0,
            "safe_max_c": 8.0,
        },
        domain_id="cold_chain_monitoring",
    )
    assert out["valid_reading_count"] == 6
    assert out["invalid_reading_count"] == 0
    assert out["excursion_event_count"] == 1
    assert out["total_excursion_min"] == 75.0
    assert out["max_deviation_c"] == 3.0
    assert out["degree_hours_outside_range"] == 2.375

    # Deterministic repeatability
    out2 = reg.execute_tool(
        "analyze_temperature_excursion",
        {
            "shipment_id": "SHP-TEST",
            "product_category": "vaccines",
            "temperature_readings_c": [6.0, 9.0, 10.5, 11.0, 10.0, 9.0],
            "sampling_interval_min": 15,
            "safe_min_c": 2.0,
            "safe_max_c": 8.0,
        },
        domain_id="cold_chain_monitoring",
    )
    assert out == out2


def test_cold_chain_invalid_input_and_output_rejected():
    reg = create_default_registry()
    bundle = reg.get("cold_chain_monitoring")

    # Invalid input rejected before handler executes
    called = False

    def _spy(p: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        return p

    bad_in_plugin = bundle.tools[0].model_copy(update={"handler": _spy})
    with pytest.raises(ToolValidationError) as exc_in:
        bad_in_plugin.execute(
            {
                "shipment_id": "SHP-BAD",
                "product_category": "unknown_category",
                "temperature_readings_c": [5.0],
                "sampling_interval_min": 15,
                "safe_min_c": 2.0,
                "safe_max_c": 8.0,
            }
        )
    assert exc_in.value.phase == "input"
    assert called is False

    # Invalid handler output rejected
    bad_out_plugin = bundle.tools[0].model_copy(
        update={"handler": lambda _p: {"tool_name": "analyze_temperature_excursion", "bad": 1}}
    )
    with pytest.raises(ToolValidationError) as exc_out:
        bad_out_plugin.execute(
            {
                "shipment_id": "SHP-BAD",
                "product_category": "vaccines",
                "temperature_readings_c": [5.0],
                "sampling_interval_min": 15,
                "safe_min_c": 2.0,
                "safe_max_c": 8.0,
            }
        )
    assert exc_out.value.phase == "output"


def test_cold_chain_dataset_balance_missing_telemetry_and_v1_vs_v2_labels():
    reg = create_default_registry()
    bundle = reg.get("cold_chain_monitoring")
    meta, cases = bundle.dataset_loader()

    assert meta["dataset_name"] == "cold_chain_synthetic_v1"
    assert "synthetic" in meta["disclosure"].lower()
    assert meta["case_count"] == 12
    assert meta["positive_count"] == 6
    assert meta["negative_count"] == 6
    assert all(isinstance(c, ColdChainTestCase) for c in cases)

    # Check V1 (eager screening) produces expected false positives on CC-008 & CC-012
    v1_fps = []
    v2_thresholds = {
        **bundle.default_v1_thresholds,
        "exposure_ratio_threshold": 1.0,
        "peak_deviation_alone_can_trigger": False,
        "require_sensor_calibration": True,
        "min_confidence_for_positive": 0.50,
    }
    v2_mismatches = []

    for case in cases:
        case_dict = case.model_dump()
        v1_out = _run_bundle_pipeline(bundle, case_dict, bundle.default_v1_thresholds)
        v1_rep = v1_out["generate_cold_chain_report"]
        assert v1_rep["regulatory_disclaimer"] == REGULATORY_DISCLAIMER
        assert len(v1_rep["evidence_references"]) >= 4
        assert len(v1_rep["limitations"]) >= 2
        assert len(v1_rep["recommended_actions"]) >= 1

        if (not case.is_spoilage_risk) and v1_rep["is_spoilage_risk"]:
            v1_fps.append(case.case_id)

        # Missing/invalid/uncalibrated telemetry MUST NOT be treated as safe
        if case.case_id in ("CC-010", "CC-011"):
            comp = v1_out["check_cold_chain_compliance"]
            assert comp["compliance_status"] == "insufficient_evidence"
            assert comp["uncertainty_flagged"] is True
            assert v1_rep["uncertainty_flagged"] is True
            assert v1_rep["risk_category"] == "indeterminate_needs_qa"

        # Under V2 physical thresholds, ALL 12 cases match dataset ground truth exactly
        v2_out = _run_bundle_pipeline(bundle, case_dict, v2_thresholds)
        v2_rep = v2_out["generate_cold_chain_report"]
        if v2_rep["is_spoilage_risk"] != case.is_spoilage_risk:
            v2_mismatches.append((case.case_id, case.is_spoilage_risk, v2_rep["is_spoilage_risk"]))

    assert v1_fps == ["CC-008", "CC-012"]
    assert v2_mismatches == []


# ----------------------------------------------------------------------------
# 3. Cross-Domain Isolation, Registration & Immutability Tests
# ----------------------------------------------------------------------------

def test_cross_domain_registration_uniqueness_and_isolation():
    reg = create_default_registry()
    meta_list = reg.list_metadata()
    assert [m.id for m in meta_list] == ["cold_chain_monitoring", "urban_waterlogging"]

    # Duplicate bootstrap registration rejected
    with pytest.raises(DomainRegistrationError):
        register_default_domains(reg)

    # Globally unique tool IDs (5 waterlogging + 6 cold chain = 11)
    all_tools = reg.list_tools()
    assert len(all_tools) == 11
    assert len({t.tool_id for t in all_tools}) == 11

    # Cross-domain execution rejected BEFORE handler runs
    with pytest.raises(ToolRegistryError):
        reg.execute_tool("analyze_rainfall_data", {}, domain_id="cold_chain_monitoring")
    with pytest.raises(ToolRegistryError):
        reg.execute_tool("analyze_temperature_excursion", {}, domain_id="urban_waterlogging")

    # Capabilities do not leak across domains
    wl_caps = reg.filter_tools_by_capabilities("urban_waterlogging", ["temperature_analysis"])
    cc_caps = reg.filter_tools_by_capabilities("cold_chain_monitoring", ["culvert_capacity"])
    assert wl_caps == []
    assert cc_caps == []

    # Threshold schemas & defaults are completely independent
    wl_bundle = reg.get("urban_waterlogging")
    cc_bundle = reg.get("cold_chain_monitoring")
    assert set(wl_bundle.default_v1_thresholds.keys()).isdisjoint(
        {"exposure_ratio_threshold", "peak_deviation_alone_can_trigger", "require_sensor_calibration"}
    )
    assert set(cc_bundle.default_v1_thresholds.keys()).isdisjoint(
        {"bottleneck_dcr_threshold", "rainfall_alone_can_trigger", "require_drainage_connectivity"}
    )

    # Mutating returned bundle does not mutate internal registry state
    wl_bundle.default_v1_thresholds["bottleneck_dcr_threshold"] = 999.0
    cc_bundle.default_v1_thresholds["exposure_ratio_threshold"] = 999.0
    assert reg.get("urban_waterlogging").default_v1_thresholds["bottleneck_dcr_threshold"] == 0.75
    assert reg.get("cold_chain_monitoring").default_v1_thresholds["exposure_ratio_threshold"] == 0.65

    # Public metadata is strictly JSON-serializable with zero callables/schemas
    forbidden = {
        "handler",
        "payload_builder",
        "input_schema",
        "output_schema",
        "thresholds_schema",
        "optimization_hooks",
        "evaluation_config",
        "dataset_loader",
    }
    for m in meta_list:
        decoded = json.loads(json.dumps(m.model_dump(mode="json"), allow_nan=False))
        assert forbidden.isdisjoint(decoded.keys())
        for td in decoded["tools"]:
            assert forbidden.isdisjoint(td.keys())

    # Third isolated registry does not share state
    third = create_isolated_registry()
    assert third.list_metadata() == []
    assert third.list_tools() == []
