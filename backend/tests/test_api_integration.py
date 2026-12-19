"""End-to-end API integration tests covering the complete D2A lifecycle."""

from __future__ import annotations

import pytest


DEMO_PROMPT = (
    "I want to analyze why a particular urban road section experiences recurring waterlogging "
    "during heavy rainfall. I have rainfall intensity and duration records, elevation and slope "
    "information, drainage network data, culvert capacity information and site photographs. "
    "Build an analysis agent that identifies possible drainage bottlenecks, evaluates supporting "
    "evidence, identifies missing information and generates a structured engineering analysis report."
)

OPTIMIZE_FEEDBACK = (
    "Reduce false positives. Prioritize precision over recall and require drainage connectivity "
    "before flagging a bottleneck. Do not classify an area as a bottleneck based on rainfall alone."
)


def test_health_and_tools_endpoints(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["domains_registered"] == 2
    assert body["tools_registered"] == 11
    assert body["dataset"]["case_count"] == 12
    assert body["dataset"]["total_cases"] == 24
    assert "synthetic" in body["synthetic_disclosure"].lower()

    tools_resp = api_client.get("/tools")
    assert tools_resp.status_code == 200
    assert len(tools_resp.json()["tools"]) == 11

    wl_tools_resp = api_client.get("/tools?domain_id=urban_waterlogging")
    assert wl_tools_resp.status_code == 200
    assert len(wl_tools_resp.json()["tools"]) == 5

    cc_tools_resp = api_client.get("/tools?domain_id=cold_chain_monitoring")
    assert cc_tools_resp.status_code == 200
    assert len(cc_tools_resp.json()["tools"]) == 6


def test_complete_d2a_lifecycle_build_test_optimize_compare_approve(api_client):
    # 1. Build Agent V1
    build_resp = api_client.post(
        "/agents/build",
        json={"problem_description": DEMO_PROMPT},
    )
    assert build_resp.status_code == 201, build_resp.text
    built = build_resp.json()
    agent_id = built["agent"]["id"]
    v1_id = built["version"]["id"]
    assert built["version"]["version_number"] == 1
    assert built["workflow_steps_executed"] == [
        "understand_domain",
        "select_tools",
        "generate_evals",
        "compile_agent_v1",
    ]
    assert len(built["evaluation_criteria"]) == 6
    assert built["agent_spec"]["thresholds"]["bottleneck_dcr_threshold"] == 0.75
    assert built["agent_spec"]["thresholds"]["rainfall_alone_can_trigger"] is True

    # 2. Retrieve persisted agent & V1 from database
    get_resp = api_client.get(f"/agents/{agent_id}")
    assert get_resp.status_code == 200
    assert len(get_resp.json()["versions"]) == 1

    # 3. Run 12-case benchmark on V1
    run_v1_resp = api_client.post(
        f"/agents/{agent_id}/versions/{v1_id}/run-tests",
        json={"run_type": "benchmark"},
    )
    assert run_v1_resp.status_code == 201, run_v1_resp.text
    v1_run = run_v1_resp.json()
    v1_run_id = v1_run["id"]
    assert v1_run["status"] == "completed"
    assert v1_run["dataset_case_count"] == 12
    v1_m = v1_run["metrics"]
    assert v1_m["true_positives"] == 6
    assert v1_m["false_positives"] == 4  # WL-007 (rain alone), WL-008 (DCR 0.79), WL-009 (missing data), WL-011 (disconnected)
    assert v1_m["true_negatives"] == 2
    assert v1_m["false_negatives"] == 0
    assert v1_m["precision"] == pytest.approx(0.6, abs=1e-3)
    assert v1_m["recall"] == pytest.approx(1.0, abs=1e-3)
    assert v1_m["estimated_cost_inr"] == 0.0

    # 4. Inspect persisted traces & filters
    all_traces = api_client.get(f"/runs/{v1_run_id}/traces").json()
    assert len(all_traces) == 12
    fp_traces = api_client.get(f"/runs/{v1_run_id}/traces?filter=fp").json()
    assert {t["case_id"] for t in fp_traces} == {"WL-007", "WL-008", "WL-009", "WL-011"}
    missing_traces = api_client.get(f"/runs/{v1_run_id}/traces?filter=missing_evidence").json()
    assert any(t["case_id"] == "WL-009" for t in missing_traces)

    # 5. Optimize with natural-language feedback -> generates V2 & runs benchmark
    opt_resp = api_client.post(
        f"/agents/{agent_id}/optimize",
        json={"feedback": OPTIMIZE_FEEDBACK, "source_version_id": v1_id},
    )
    assert opt_resp.status_code == 200, opt_resp.text
    opt = opt_resp.json()
    v2_id = opt["generated_version_id"]
    v2_run_id = opt["v2_run_id"]
    assert v2_id != v1_id
    assert opt["generated_version_number"] == 2
    assert opt["workflow_steps_executed"] == [
        "load_v1_traces",
        "diagnose_failures",
        "propose_agent_v2",
        "run_v2_tests",
    ]
    assert set(opt["failure_diagnosis"]["false_positive_cases"]) == {"WL-007", "WL-008", "WL-009", "WL-011"}
    assert len(opt["config_diff"]) >= 3
    assert opt["v2_config"]["thresholds"]["bottleneck_dcr_threshold"] == 1.0
    assert opt["v2_config"]["thresholds"]["require_drainage_connectivity"] is True
    assert opt["v2_config"]["thresholds"]["rainfall_alone_can_trigger"] is False

    # Verify genuine V2 metrics
    v2_m = opt["v2_metrics"]
    assert v2_m["true_positives"] == 6
    assert v2_m["false_positives"] == 0
    assert v2_m["true_negatives"] == 6
    assert v2_m["false_negatives"] == 0
    assert v2_m["precision"] == pytest.approx(1.0, abs=1e-3)
    assert v2_m["recall"] == pytest.approx(1.0, abs=1e-3)
    assert v2_m["f1_score"] == pytest.approx(1.0, abs=1e-3)

    # Verify V2 traces stored separately and V1 untouched
    v2_traces = api_client.get(f"/runs/{v2_run_id}/traces").json()
    assert len(v2_traces) == 12
    assert len(api_client.get(f"/runs/{v1_run_id}/traces").json()) == 12

    # 6. Approve V2 transactionally
    approve_resp = api_client.post(f"/agents/{agent_id}/versions/{v2_id}/approve")
    assert approve_resp.status_code == 200, approve_resp.text
    approval = approve_resp.json()
    assert approval["approved_version_number"] == 2
    assert approval["status"] == "approved"

    # 7. Verify DB persistence across reload
    reloaded = api_client.get(f"/agents/{agent_id}").json()
    assert reloaded["active_version_id"] == v2_id
    assert reloaded["approved_version_id"] == v2_id
    assert len(reloaded["versions"]) == 2
    versions_by_num = {v["version_number"]: v for v in reloaded["versions"]}
    assert versions_by_num[1]["status"] == "tested"
    assert versions_by_num[2]["status"] == "approved"

    # Feedback event persisted
    events = api_client.get(f"/agents/{agent_id}/feedback-events").json()
    assert len(events) == 1
    assert events[0]["generated_version_id"] == v2_id


def test_optimize_requires_existing_benchmark_run(api_client):
    build_resp = api_client.post("/agents/build", json={"problem_description": DEMO_PROMPT})
    agent_id = build_resp.json()["agent"]["id"]
    opt_resp = api_client.post(
        f"/agents/{agent_id}/optimize",
        json={"feedback": "Reduce false positives"},
    )
    assert opt_resp.status_code == 400
    assert "benchmark" in opt_resp.json()["detail"].lower()


def test_404_error_handling(api_client):
    missing_id = "00000000-0000-0000-0000-000000000000"
    assert api_client.get(f"/agents/{missing_id}").status_code == 404
    assert api_client.get(f"/runs/{missing_id}").status_code == 404
    assert api_client.post(f"/agents/{missing_id}/versions/{missing_id}/approve").status_code == 404


def test_runtime_db_does_not_silently_fallback_without_database_url(monkeypatch):
    from app.config import get_settings
    from app.db.session import DatabaseConfigurationError, _validate_postgres_url

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL"):
        _validate_postgres_url("")
    with pytest.raises(DatabaseConfigurationError, match="postgresql"):
        _validate_postgres_url("sqlite:///should_be_rejected.db")
    assert get_settings() is not None

