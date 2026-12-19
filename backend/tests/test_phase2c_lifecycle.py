"""Offline tests for Milestone 2 / Phase 2C: Domain-Agnostic Lifecycle Integration.

Covers explicit dependency planning, Cold Chain non-finite JSON safety,
generic Cold Chain E2E API lifecycle, Waterlogging parity through generic
graph, explicit unknown-domain errors, controlled bootstrap, and AST decoupling.
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from app.domains import (
    DomainRegistrationError,
    ExecutionPlanError,
    ToolExecutionError,
    ToolMetadata,
    ToolPlugin,
    ToolRegistryError,
    create_default_registry,
    init_app_registry,
    plan_tool_execution,
    register_default_domains,
    reset_app_registry,
)
from app.domains.cold_chain.tools import (
    analyze_exposure_risk,
    analyze_temperature_excursion,
    check_cold_chain_compliance,
)
from app.master_agent.graph import build_execution_graph
from app.master_agent.tools_registry import execute_tool, list_registered_tools
from app.master_agent.waterlogging_tools import (
    analyze_elevation_slope,
    analyze_rainfall_data,
    check_culvert_capacity,
    generate_evidence_report,
    identify_waterlogging_bottlenecks,
)

CC_DEMO_PROMPT = (
    "Monitor refrigerated cold-chain shipments for temperature excursions, cumulative thermal "
    "exposure, sensor calibration compliance, and spoilage risk. Recommend QA actions with clear "
    "limitations and flag missing or invalid logger readings."
)

CC_FEEDBACK = (
    "Reduce false positives from brief door-open spikes and uncalibrated loggers. Require sensor "
    "calibration and cumulative exposure ratio >= 1.0 before flagging spoilage risk."
)


class _DummyIO(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: int = 0


def _dummy_tool(
    tool_id: str,
    domain_id: str = "dep_domain",
    stage: str = "analyze",
    depends_on: tuple[str, ...] = (),
    handler=None,
) -> ToolPlugin:
    return ToolPlugin(
        meta=ToolMetadata(
            tool_id=tool_id,
            name=tool_id.replace("_", " ").title(),
            description=f"Test tool {tool_id}",
            domain_id=domain_id,
            stage=stage,  # type: ignore[arg-type]
            capability_tags=("test_cap",),
            depends_on=depends_on,
        ),
        input_schema=_DummyIO,
        output_schema=_DummyIO,
        handler=handler or (lambda p: {"value": p["value"] + 1}),
        payload_builder=lambda case, _thr, out: {"value": case.get("value", 0)},
    )


# ----------------------------------------------------------------------------
# 1. Explicit Tool Dependency Planner Tests
# ----------------------------------------------------------------------------

def test_dependency_planner_deterministic_topological_and_same_stage_order():
    # Intentionally scramble tuple declaration order: c depends on b, b depends on a (all same stage)
    t_c = _dummy_tool("step_c", stage="analyze", depends_on=("step_b",))
    t_a = _dummy_tool("step_a", stage="analyze")
    t_b = _dummy_tool("step_b", stage="analyze", depends_on=("step_a",))
    t_indep = _dummy_tool("step_indep", stage="analyze")

    plan = plan_tool_execution((t_c, t_a, t_b, t_indep), domain_id="dep_domain")
    ids = [p.meta.tool_id for p in plan]
    assert ids.index("step_a") < ids.index("step_b") < ids.index("step_c")
    assert "step_indep" in ids
    # Deterministic repeatability
    plan2 = plan_tool_execution((t_c, t_a, t_b, t_indep), domain_id="dep_domain")
    assert [p.meta.tool_id for p in plan2] == ids


def test_dependency_planner_rejects_self_missing_cross_domain_and_cycles():
    # Self-dependency rejected by ToolMetadata validation
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        _dummy_tool("self_tool", depends_on=("self_tool",))

    # Missing upstream dependency rejected
    t_missing = _dummy_tool("consumer", depends_on=("does_not_exist",))
    with pytest.raises(ExecutionPlanError, match="unknown or cross-domain"):
        plan_tool_execution((t_missing,), domain_id="dep_domain")

    # Cross-domain dependency rejected
    t_other = _dummy_tool("foreign_tool", domain_id="other_domain")
    t_consumer = _dummy_tool("local_tool", domain_id="dep_domain", depends_on=("foreign_tool",))
    with pytest.raises(ExecutionPlanError, match="belongs to domain 'other_domain'"):
        plan_tool_execution((t_other, t_consumer), domain_id="dep_domain")

    # Circular dependency (A -> B -> A) rejected
    t_a = _dummy_tool("node_a", depends_on=("node_b",))
    t_b = _dummy_tool("node_b", depends_on=("node_a",))
    with pytest.raises(ExecutionPlanError, match="Circular tool dependency"):
        plan_tool_execution((t_a, t_b), domain_id="dep_domain")

    # Subset selection omitting required upstream dependency rejected (never silently skipped)
    t_up = _dummy_tool("upstream")
    t_down = _dummy_tool("downstream", depends_on=("upstream",))
    with pytest.raises(ExecutionPlanError, match="requires upstream dependency 'upstream'"):
        plan_tool_execution((t_up, t_down), selected_tool_ids=["downstream"], domain_id="dep_domain")


def test_execution_graph_stops_when_upstream_dependency_fails():
    reg = create_default_registry()
    cc = reg.get("cold_chain_monitoring")

    # Confirm explicit same-stage dependencies exist in both domains
    cc_meta = {t.meta.tool_id: t.meta.depends_on for t in cc.tools}
    assert "analyze_temperature_excursion" in cc_meta["check_cold_chain_compliance"]
    assert "generate_cold_chain_recommendations" in cc_meta["synthesize_cold_chain_assessment"]

    # Inject failing upstream tool inside a cloned Cold Chain bundle
    downstream_called = False

    def _boom(_p: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("upstream sensor exploded")

    def _spy_downstream(_p: dict[str, Any]) -> dict[str, Any]:
        nonlocal downstream_called
        downstream_called = True
        return {}

    mod_tools = []
    for t in cc.tools:
        if t.meta.tool_id == "analyze_temperature_excursion":
            mod_tools.append(t.model_copy(update={"handler": _boom}))
        elif t.meta.tool_id == "check_cold_chain_compliance":
            mod_tools.append(t.model_copy(update={"handler": _spy_downstream}))
        else:
            mod_tools.append(t)
    broken_bundle = cc.model_copy(update={"tools": tuple(mod_tools)})

    graph = build_execution_graph(bundle=broken_bundle, registry=reg)
    _, cases = cc.dataset_loader()
    with pytest.raises(ToolExecutionError, match="upstream sensor exploded"):
        graph.invoke(
            {
                "domain_id": cc.id,
                "test_case": cases[0].model_dump(),
                "selected_tools": [t.meta.tool_id for t in cc.tools],
                "thresholds": dict(cc.default_v1_thresholds),
            }
        )
    assert downstream_called is False


# ----------------------------------------------------------------------------
# 2. Cold Chain Non-Finite JSON Safety Tests
# ----------------------------------------------------------------------------

def test_cold_chain_non_finite_readings_strictly_json_safe_and_indeterminate():
    reg = create_default_registry()
    cc = reg.get("cold_chain_monitoring")

    cases_to_probe = [
        ("mixed_valid_and_non_finite", [5.0, float("nan"), float("inf"), float("-inf")], 1, 3, ["NaN", "Infinity", "-Infinity"]),
        ("all_invalid", [float("nan"), -99.0, float("inf")], 0, 3, ["NaN", -99.0, "Infinity"]),
        ("empty_readings", [], 0, 0, []),
    ]

    for label, readings, exp_valid, exp_invalid, exp_samples in cases_to_probe:
        exc = analyze_temperature_excursion(
            {
                "shipment_id": f"SHP-{label}",
                "product_category": "vaccines",
                "temperature_readings_c": readings,
                "sampling_interval_min": 15,
                "safe_min_c": 2.0,
                "safe_max_c": 8.0,
            }
        )
        # Strict RFC 8259 JSON serialization (matches PostgreSQL JSONB safety)
        encoded = json.dumps(exc, allow_nan=False)
        assert isinstance(encoded, str)
        assert exc["valid_reading_count"] == exp_valid
        assert exc["invalid_reading_count"] == exp_invalid
        assert exc["invalid_readings_sample"] == exp_samples
        assert exc["excursion_severity"] == "indeterminate"

        # Full pipeline must flag uncertainty and NEVER mark shipment safe
        graph = build_execution_graph(bundle=cc, registry=reg)
        state = graph.invoke(
            {
                "domain_id": cc.id,
                "test_case": {
                    "case_id": f"T-{label}",
                    "shipment_id": f"SHP-{label}",
                    "shipment_name": label,
                    "product_category": "vaccines",
                    "temperature_readings_c": readings,
                    "sampling_interval_min": 15,
                    "door_open_events": 0,
                    "total_door_open_min": 0,
                    "sensor_calibrated": True,
                    "carrier_notes_available": True,
                    "is_spoilage_risk": False,
                },
                "selected_tools": [t.meta.tool_id for t in cc.tools],
                "thresholds": dict(cc.default_v1_thresholds),
            }
        )
        rep = state["evidence_report"]
        assert json.dumps(rep, allow_nan=False)
        assert rep["uncertainty_flagged"] is True
        assert rep["risk_category"] == "indeterminate_needs_qa"
        assert rep["is_spoilage_risk"] is False
        assert "regulatory_disclaimer" in rep

    # Confirm exposure & compliance also stay strict-JSON-safe
    exp = analyze_exposure_risk(
        {
            "shipment_id": "SHP-NAN",
            "product_category": "vaccines",
            "temperature_readings_c": [5.0, float("nan")],
            "sampling_interval_min": 15,
            "safe_min_c": 2.0,
            "safe_max_c": 8.0,
            "max_allowed_degree_hours": 1.5,
        }
    )
    assert json.dumps(exp, allow_nan=False)
    assert exp["exposure_risk_category"] == "indeterminate"

    comp = check_cold_chain_compliance(
        {
            "shipment_id": "SHP-NAN",
            "product_category": "vaccines",
            "total_readings": 2,
            "valid_reading_count": 1,
            "invalid_reading_count": 1,
            "sensor_calibrated": True,
            "door_open_events": 0,
            "total_door_open_min": 0,
            "max_door_open_events": 3,
            "max_door_open_minutes": 20,
        }
    )
    assert json.dumps(comp, allow_nan=False)
    assert comp["compliance_status"] == "insufficient_evidence"


# ----------------------------------------------------------------------------
# 3. Full Generic End-to-End Cold Chain API Lifecycle
# ----------------------------------------------------------------------------

def test_cold_chain_full_generic_api_lifecycle(api_client):
    # 1. Build Cold Chain Agent V1 explicitly
    built_resp = api_client.post(
        "/agents/build",
        json={"problem_description": CC_DEMO_PROMPT, "domain_id": "cold_chain_monitoring"},
    )
    assert built_resp.status_code == 201, built_resp.text
    built = built_resp.json()
    agent_id = built["agent"]["id"]
    v1_id = built["version"]["id"]
    assert built["agent_spec"]["domain_id"] == "cold_chain_monitoring"
    assert len(built["agent_spec"]["selected_tools"]) == 6
    assert built["agent_spec"]["thresholds"]["exposure_ratio_threshold"] == 0.65

    # Verify dependency order in compiled AgentSpec
    sel = built["agent_spec"]["selected_tools"]
    assert sel.index("analyze_temperature_excursion") < sel.index("check_cold_chain_compliance")
    assert sel.index("generate_cold_chain_recommendations") < sel.index("synthesize_cold_chain_assessment")
    assert sel.index("synthesize_cold_chain_assessment") < sel.index("generate_cold_chain_report")

    # 2. Run 12-case Cold Chain synthetic benchmark on V1
    run_v1 = api_client.post(f"/agents/{agent_id}/versions/{v1_id}/run-tests", json={}).json()
    assert run_v1["status"] == "completed"
    assert run_v1["dataset_name"] == "cold_chain_synthetic_v1"
    assert run_v1["dataset_case_count"] == 12
    assert run_v1["metrics"]["true_positives"] == 6
    assert run_v1["metrics"]["false_positives"] == 2
    assert run_v1["metrics"]["true_negatives"] == 4
    assert run_v1["metrics"]["false_negatives"] == 0

    fp_ids = {t["case_id"] for t in api_client.get(f"/runs/{run_v1['id']}/traces?filter=fp").json()}
    assert fp_ids == {"CC-008", "CC-012"}

    # 3. Optimize -> V2 (in-sample synthetic verification only)
    opt_resp = api_client.post(
        f"/agents/{agent_id}/optimize",
        json={"feedback": CC_FEEDBACK, "source_version_id": v1_id},
    )
    assert opt_resp.status_code == 200, opt_resp.text
    opt = opt_resp.json()
    v2_id = opt["generated_version_id"]
    assert opt["v2_config"]["thresholds"]["exposure_ratio_threshold"] == 1.0
    assert opt["v2_config"]["thresholds"]["peak_deviation_alone_can_trigger"] is False
    assert opt["v2_config"]["thresholds"]["require_sensor_calibration"] is True
    assert opt["v2_metrics"]["true_positives"] == 6
    assert opt["v2_metrics"]["false_positives"] == 0
    assert opt["v2_metrics"]["true_negatives"] == 6
    assert opt["v2_metrics"]["false_negatives"] == 0
    assert len(opt["config_diff"]) >= 3

    # 4. Approve V2 and verify persistence
    approve = api_client.post(f"/agents/{agent_id}/versions/{v2_id}/approve")
    assert approve.status_code == 200
    reloaded = api_client.get(f"/agents/{agent_id}").json()
    assert reloaded["active_version_id"] == v2_id
    assert reloaded["approved_version_id"] == v2_id


# ----------------------------------------------------------------------------
# 4. Waterlogging 12/12 Parity via Generic Execution Graph
# ----------------------------------------------------------------------------

def test_waterlogging_12_case_exact_parity_via_generic_execution_graph():
    reg = create_default_registry()
    wl = reg.get("urban_waterlogging")
    _, cases = wl.dataset_loader()
    graph = build_execution_graph(bundle=wl, registry=reg)

    for case_obj in cases:
        c = case_obj.model_dump()
        state = graph.invoke(
            {
                "domain_id": wl.id,
                "test_case": c,
                "selected_tools": [p.meta.tool_id for p in wl.tools],
                "thresholds": dict(wl.default_v1_thresholds),
            }
        )
        dr = analyze_rainfall_data(
            {
                "location_id": c["location_id"],
                "rainfall_intensity_mm_hr": c["rainfall_intensity_mm_hr"],
                "rainfall_duration_hr": c["rainfall_duration_hr"],
                "heavy_rainfall_threshold_mm_hr": 35.0,
                "extreme_rainfall_threshold_mm_hr": 60.0,
                "long_duration_threshold_hr": 2.0,
            }
        )
        de = analyze_elevation_slope(
            {
                "location_id": c["location_id"],
                "slope_percent": c["slope_percent"],
                "elevation_m": c["elevation_m"],
                "local_depression_cm": c["local_depression_cm"],
                "low_slope_threshold_percent": 1.5,
                "depression_threshold_cm": 15.0,
            }
        )
        dc = check_culvert_capacity(
            {
                "location_id": c["location_id"],
                "runoff_demand_m3_s": c["runoff_demand_m3_s"],
                "culvert_capacity_m3_s": c["culvert_capacity_m3_s"],
                "blockage_ratio": c["blockage_ratio"],
                "drainage_connected": c["drainage_connected"],
                "high_blockage_threshold": 0.40,
                "bottleneck_dcr_threshold": 0.75,
                "critical_dcr_threshold": 1.20,
            }
        )
        db = identify_waterlogging_bottlenecks(
            {
                "location_id": c["location_id"],
                "rainfall_analysis": dr,
                "elevation_analysis": de,
                "culvert_analysis": dc,
                "thresholds": wl.default_v1_thresholds,
                "site_photo_available": bool(c["site_photo_available"]),
            }
        )
        drep = generate_evidence_report(
            {
                "location_id": c["location_id"],
                "location_name": c["location_name"],
                "rainfall_analysis": dr,
                "elevation_analysis": de,
                "culvert_analysis": dc,
                "bottleneck_analysis": db,
                "thresholds": wl.default_v1_thresholds,
            }
        )
        assert state["evidence_report"] == drep
        assert state["predicted_label"] == drep["is_bottleneck"]


# ----------------------------------------------------------------------------
# 5. Unknown Domain Rejection, Isolation, Bootstrap & AST Decoupling
# ----------------------------------------------------------------------------

def test_unknown_domain_never_falls_back_to_waterlogging(api_client):
    resp = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Analyze arbitrary unknown domain records cleanly.",
            "domain_id": "nonexistent_domain",
        },
    )
    assert resp.status_code == 400
    assert "nonexistent_domain" in resp.json()["detail"]

    unmatched = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Predict lunar crater radio interference patterns across seasons.",
        },
    )
    assert unmatched.status_code == 400
    assert "domain_id" in unmatched.json()["detail"].lower()

    assert api_client.get("/tools?domain_id=nonexistent_domain").status_code == 404


def test_tools_registry_facade_enforces_domain_ownership():
    assert len(list_registered_tools("urban_waterlogging")) == 5
    assert len(list_registered_tools("cold_chain_monitoring")) == 6
    with pytest.raises(ToolRegistryError):
        execute_tool("analyze_rainfall_data", {}, domain_id="cold_chain_monitoring")
    with pytest.raises(ToolRegistryError):
        execute_tool("analyze_temperature_excursion", {}, domain_id="urban_waterlogging")


def test_controlled_app_bootstrap_idempotent_and_duplicate_guarded():
    reset_app_registry()
    reg1 = init_app_registry()
    reg2 = init_app_registry()
    assert reg1 is reg2
    assert [m.id for m in reg1.list_metadata()] == ["cold_chain_monitoring", "urban_waterlogging"]
    with pytest.raises(DomainRegistrationError):
        register_default_domains(reg1)


def test_generic_master_agent_and_services_have_zero_domain_imports():
    root = pathlib.Path(__file__).resolve().parent.parent / "app"
    generic_files = [
        root / "master_agent" / "tools_registry.py",
        root / "master_agent" / "state.py",
        root / "master_agent" / "prompts.py",
        root / "master_agent" / "architect.py",
        root / "master_agent" / "evaluator.py",
        root / "master_agent" / "optimizer.py",
        root / "master_agent" / "graph.py",
        root / "services" / "execution_service.py",
        root / "services" / "evaluation_service.py",
        root / "routers" / "agents.py",
        root / "routers" / "runs.py",
        root / "routers" / "optimize.py",
        root / "routers" / "health.py",
    ]
    forbidden_prefixes = (
        "app.master_agent.waterlogging_tools",
        "app.domains.waterlogging",
        "app.domains.cold_chain",
    )
    for f in generic_files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden_prefixes:
                    assert not node.module.startswith(bad), f"{f} imports {node.module}"
