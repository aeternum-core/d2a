"""Offline backend tests for Phase 2D GET /domains and build-time threshold overrides."""

from __future__ import annotations

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.domains import create_isolated_registry
from app.routers import domains as domains_router


def test_get_domains_exposes_both_registered_domains_safely(api_client):
    resp = api_client.get("/domains")
    assert resp.status_code == 200
    body = resp.json()
    assert "domains" in body
    ids = [d["id"] for d in body["domains"]]
    assert ids == ["cold_chain_monitoring", "urban_waterlogging"]

    # Strict JSON serializable and zero internal callables / handlers / private schemas
    raw_json = json.dumps(body, allow_nan=False)
    decoded = json.loads(raw_json)
    forbidden = {
        "handler",
        "payload_builder",
        "input_schema",
        "output_schema",
        "thresholds_schema",
        "optimization_hooks",
        "evaluation_config",
        "dataset_loader",
        "build_deterministic_understanding",
        "api_key",
        "database_url",
    }
    for d in decoded["domains"]:
        assert forbidden.isdisjoint(d.keys())
        assert d["dataset_case_count"] == 12
        assert len(d["tools"]) >= 5
        assert len(d["threshold_fields"]) >= 1
        assert isinstance(d["default_v1_thresholds"], dict)
        for tool in d["tools"]:
            assert forbidden.isdisjoint(tool.keys())
            assert tool["domain_id"] == d["id"]
            assert "stage" in tool
            assert "depends_on" in tool


def test_get_domains_handles_empty_registry_without_mutating():
    empty_app = FastAPI()
    empty_reg = create_isolated_registry()
    empty_app.state.domain_registry = empty_reg
    empty_app.include_router(domains_router.router)

    with TestClient(empty_app) as client:
        resp = client.get("/domains")
        assert resp.status_code == 200
        assert resp.json() == {"domains": []}

    assert empty_reg.list_metadata() == []
    assert empty_reg.list_tools() == []


def test_get_domains_does_not_mutate_registry_and_preserves_health_tools(api_client):
    before_health = api_client.get("/health").json()
    before_tools = api_client.get("/tools").json()

    resp = api_client.get("/domains")
    assert resp.status_code == 200

    after_health = api_client.get("/health").json()
    after_tools = api_client.get("/tools").json()
    assert after_health["domains_registered"] == before_health["domains_registered"] == 2
    assert after_health["tools_registered"] == before_tools["tools_registered"] if "tools_registered" in before_tools else True
    assert after_health["tools_registered"] == before_health["tools_registered"] == 11
    assert len(after_tools["tools"]) == len(before_tools["tools"]) == 11


def test_build_accepts_valid_threshold_overrides_and_rejects_invalid(api_client):
    ok_resp = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Monitor refrigerated cold-chain shipments for temperature excursions and spoilage risk.",
            "domain_id": "cold_chain_monitoring",
            "thresholds": {"exposure_ratio_threshold": 0.85, "require_sensor_calibration": True},
        },
    )
    assert ok_resp.status_code == 201, ok_resp.text
    spec = ok_resp.json()["agent_spec"]
    assert spec["domain_id"] == "cold_chain_monitoring"
    assert spec["thresholds"]["exposure_ratio_threshold"] == 0.85
    assert spec["thresholds"]["require_sensor_calibration"] is True

    # Out-of-range threshold rejected cleanly with HTTP 400
    bad_range = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Monitor refrigerated cold-chain shipments for temperature excursions and spoilage risk.",
            "domain_id": "cold_chain_monitoring",
            "thresholds": {"exposure_ratio_threshold": 99.0},
        },
    )
    assert bad_range.status_code == 400

    # Unknown threshold key rejected cleanly with HTTP 400
    bad_key = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Monitor refrigerated cold-chain shipments for temperature excursions and spoilage risk.",
            "domain_id": "cold_chain_monitoring",
            "thresholds": {"totally_unknown_key": 1},
        },
    )
    assert bad_key.status_code == 400


def test_threshold_validation_rejects_bool_for_numeric_fields_and_preserves_valid_types(api_client):
    import pytest
    from pydantic import ValidationError

    from app.domains.cold_chain.domain import V1_DEFAULT_THRESHOLDS as CC_DEFAULTS
    from app.domains.cold_chain.schemas import ColdChainThresholds
    from app.domains.contracts import ToolValidationError, validate_model_payload
    from app.domains.waterlogging.domain import V1_DEFAULT_THRESHOLDS as WL_DEFAULTS
    from app.models.schemas import ThresholdConfig

    # Existing Waterlogging and Cold Chain defaults remain valid
    assert validate_model_payload(
        ColdChainThresholds,
        CC_DEFAULTS,
        tool_id="cc:defaults",
        phase="input",
        reject_bool_for_numeric=True,
    )["exposure_ratio_threshold"] == CC_DEFAULTS["exposure_ratio_threshold"]
    assert validate_model_payload(
        ThresholdConfig,
        WL_DEFAULTS,
        tool_id="wl:defaults",
        phase="input",
        reject_bool_for_numeric=True,
    )["require_evidence_count"] == WL_DEFAULTS["require_evidence_count"]

    # Reject True / False for float field (Cold Chain)
    for bad_bool in (True, False):
        with pytest.raises(ToolValidationError, match="boolean"):
            validate_model_payload(
                ColdChainThresholds,
                {**CC_DEFAULTS, "exposure_ratio_threshold": bad_bool},
                tool_id="cc:test",
                phase="input",
                reject_bool_for_numeric=True,
            )
        with pytest.raises(ValidationError, match="boolean"):
            ColdChainThresholds.model_validate({**CC_DEFAULTS, "exposure_ratio_threshold": bad_bool})

        # HTTP /agents/build rejects boolean for float with HTTP 400
        resp = api_client.post(
            "/agents/build",
            json={
                "problem_description": "Monitor refrigerated cold-chain shipments for temperature excursions and spoilage risk.",
                "domain_id": "cold_chain_monitoring",
                "thresholds": {"exposure_ratio_threshold": bad_bool},
            },
        )
        assert resp.status_code == 400

    # Reject True / False for int field (Waterlogging require_evidence_count)
    for bad_bool in (True, False):
        with pytest.raises(ToolValidationError, match="boolean"):
            validate_model_payload(
                ThresholdConfig,
                {**WL_DEFAULTS, "require_evidence_count": bad_bool},
                tool_id="wl:test",
                phase="input",
                reject_bool_for_numeric=True,
            )
        with pytest.raises(ValidationError, match="boolean"):
            ThresholdConfig.model_validate({**WL_DEFAULTS, "require_evidence_count": bad_bool})

        resp = api_client.post(
            "/agents/build",
            json={
                "problem_description": "Analyze recurring urban road waterlogging during heavy rainfall.",
                "domain_id": "urban_waterlogging",
                "thresholds": {"require_evidence_count": bad_bool},
            },
        )
        assert resp.status_code == 400

    # Legitimate float, int (including int for float), and bool values remain accepted
    ok_cc = validate_model_payload(
        ColdChainThresholds,
        {
            **CC_DEFAULTS,
            "exposure_ratio_threshold": 1,  # legitimate int for float field
            "peak_deviation_alert_c": 2.5,
            "require_sensor_calibration": True,
        },
        tool_id="cc:ok",
        phase="input",
        reject_bool_for_numeric=True,
    )
    assert ok_cc["exposure_ratio_threshold"] == 1.0
    assert ok_cc["peak_deviation_alert_c"] == 2.5
    assert ok_cc["require_sensor_calibration"] is True

    ok_wl = validate_model_payload(
        ThresholdConfig,
        {
            **WL_DEFAULTS,
            "bottleneck_dcr_threshold": 1.05,
            "require_evidence_count": 3,
            "rainfall_alone_can_trigger": False,
        },
        tool_id="wl:ok",
        phase="input",
        reject_bool_for_numeric=True,
    )
    assert ok_wl["bottleneck_dcr_threshold"] == 1.05
    assert ok_wl["require_evidence_count"] == 3
    assert ok_wl["rainfall_alone_can_trigger"] is False

    # Out-of-range numeric values still rejected
    with pytest.raises(ToolValidationError):
        validate_model_payload(
            ThresholdConfig,
            {**WL_DEFAULTS, "require_evidence_count": 99},
            tool_id="wl:oor",
            phase="input",
            reject_bool_for_numeric=True,
        )
