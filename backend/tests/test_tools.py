"""Unit tests for all 5 deterministic urban waterlogging tools and tool registry."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.master_agent.tools_registry import (
    ToolRegistryError,
    execute_tool,
    get_registered_tool_names,
    validate_tool_selection,
)
from app.master_agent.waterlogging_tools import (
    analyze_elevation_slope,
    analyze_rainfall_data,
    check_culvert_capacity,
    generate_evidence_report,
    identify_waterlogging_bottlenecks,
)


def test_tool_registry_allowlist_and_rejection():
    wl_names = get_registered_tool_names(domain_id="urban_waterlogging")
    assert set(wl_names) == {
        "analyze_rainfall_data",
        "analyze_elevation_slope",
        "check_culvert_capacity",
        "identify_waterlogging_bottlenecks",
        "generate_evidence_report",
    }
    all_names = get_registered_tool_names()
    assert set(wl_names).issubset(set(all_names))
    filtered = validate_tool_selection(["analyze_rainfall_data", "invented_fake_tool", "analyze_rainfall_data"])
    assert filtered == ["analyze_rainfall_data"]

    with pytest.raises(ToolRegistryError):
        execute_tool("non_existent_tool", {})


def test_analyze_rainfall_data_thresholds_and_accumulation():
    extreme = analyze_rainfall_data(
        {
            "location_id": "LOC-1",
            "rainfall_intensity_mm_hr": 72.0,
            "rainfall_duration_hr": 2.5,
            "heavy_rainfall_threshold_mm_hr": 35.0,
            "extreme_rainfall_threshold_mm_hr": 60.0,
        }
    )
    assert extreme["accumulated_rainfall_mm"] == 180.0
    assert extreme["is_heavy_rainfall"] is True
    assert extreme["is_extreme_rainfall"] is True
    assert extreme["is_long_duration"] is True
    assert extreme["rainfall_stress_level"] == "extreme"
    assert len(extreme["evidence"]) == 2

    light = analyze_rainfall_data(
        {
            "location_id": "LOC-2",
            "rainfall_intensity_mm_hr": 12.0,
            "rainfall_duration_hr": 1.0,
        }
    )
    assert light["is_heavy_rainfall"] is False
    assert light["rainfall_stress_level"] == "low"

    with pytest.raises(ValidationError):
        analyze_rainfall_data(
            {"location_id": "BAD", "rainfall_intensity_mm_hr": -5.0, "rainfall_duration_hr": 1.0}
        )


def test_analyze_elevation_slope_and_missing_data():
    low = analyze_elevation_slope(
        {
            "location_id": "LOC-1",
            "slope_percent": 0.4,
            "elevation_m": 891.2,
            "local_depression_cm": 32.0,
        }
    )
    assert low["is_low_gradient"] is True
    assert low["has_significant_depression"] is True
    assert low["water_retention_potential"] == "high"

    missing = analyze_elevation_slope(
        {"location_id": "LOC-M", "slope_percent": None, "local_depression_cm": None}
    )
    assert missing["slope_classification"] == "unknown"
    assert "slope_percent" in missing["missing_data_flags"]
    assert "local_depression_cm" in missing["missing_data_flags"]


def test_check_culvert_capacity_effective_and_dcr():
    overload = check_culvert_capacity(
        {
            "location_id": "LOC-1",
            "runoff_demand_m3_s": 4.6,
            "culvert_capacity_m3_s": 3.8,
            "blockage_ratio": 0.30,
            "drainage_connected": True,
            "bottleneck_dcr_threshold": 1.0,
            "critical_dcr_threshold": 1.2,
        }
    )
    assert overload["effective_capacity_m3_s"] == pytest.approx(2.66, rel=1e-3)
    assert overload["demand_to_capacity_ratio"] == pytest.approx(1.729, rel=1e-3)
    assert overload["capacity_status"] == "critical_overload"
    assert overload["is_capacity_exceeded"] is True

    # Completely blocked culvert must safely avoid division by zero
    blocked = check_culvert_capacity(
        {
            "location_id": "LOC-BLK",
            "runoff_demand_m3_s": 2.0,
            "culvert_capacity_m3_s": 3.0,
            "blockage_ratio": 1.0,
            "drainage_connected": True,
        }
    )
    assert blocked["effective_capacity_m3_s"] == 0.0
    assert blocked["demand_to_capacity_ratio"] is None
    assert blocked["capacity_status"] == "completely_blocked"
    assert blocked["is_capacity_exceeded"] is True

    # Missing data flagged properly
    incomplete = check_culvert_capacity({"location_id": "LOC-MISS"})
    assert incomplete["capacity_status"] == "insufficient_data"
    assert set(incomplete["missing_data_flags"]) == {
        "runoff_demand_m3_s",
        "culvert_capacity_m3_s",
        "blockage_ratio",
        "drainage_connected",
    }


def test_bottleneck_synthesis_and_evidence_report_respects_rules():
    rain = analyze_rainfall_data(
        {"location_id": "LOC-7", "rainfall_intensity_mm_hr": 62.0, "rainfall_duration_hr": 2.0}
    )
    elev = analyze_elevation_slope(
        {"location_id": "LOC-7", "slope_percent": 4.8, "elevation_m": 924.0, "local_depression_cm": 3.0}
    )
    culv = check_culvert_capacity(
        {
            "location_id": "LOC-7",
            "runoff_demand_m3_s": 2.2,
            "culvert_capacity_m3_s": 5.0,
            "blockage_ratio": 0.08,
            "drainage_connected": True,
            "bottleneck_dcr_threshold": 1.0,
        }
    )

    # Naive V1 allows rainfall alone to trigger
    bn_v1 = identify_waterlogging_bottlenecks(
        {
            "location_id": "LOC-7",
            "rainfall_analysis": rain,
            "elevation_analysis": elev,
            "culvert_analysis": culv,
            "thresholds": {
                "rainfall_alone_can_trigger": True,
                "bottleneck_dcr_threshold": 0.75,
                "min_confidence_for_positive": 0.25,
            },
        }
    )
    assert bn_v1["is_bottleneck"] is True

    # Strict V2 disables rainfall-only trigger and requires DCR >= 1.0 + connectivity
    bn_v2 = identify_waterlogging_bottlenecks(
        {
            "location_id": "LOC-7",
            "rainfall_analysis": rain,
            "elevation_analysis": elev,
            "culvert_analysis": culv,
            "thresholds": {
                "rainfall_alone_can_trigger": False,
                "require_drainage_connectivity": True,
                "bottleneck_dcr_threshold": 1.0,
                "min_confidence_for_positive": 0.6,
            },
        }
    )
    assert bn_v2["is_bottleneck"] is False

    report = generate_evidence_report(
        {
            "location_id": "LOC-7",
            "location_name": "Ridge Road",
            "rainfall_analysis": rain,
            "elevation_analysis": elev,
            "culvert_analysis": culv,
            "bottleneck_analysis": bn_v2,
        }
    )
    assert report["is_bottleneck"] is False
    assert len(report["evidence_references"]) >= 4
    assert len(report["alternative_hypotheses"]) >= 1
    assert report["unsupported_claims"] == []
