"""Tests for Master Agent creation graph and honest optimization trade-offs."""

from __future__ import annotations

import pytest


DEMO_PROMPT = (
    "Build an urban waterlogging analysis agent using rainfall, elevation, slope, "
    "drainage network connectivity, and culvert capacity data."
)


def test_overly_strict_feedback_honestly_reduces_recall(api_client):
    built = api_client.post("/agents/build", json={"problem_description": DEMO_PROMPT}).json()
    agent_id = built["agent"]["id"]
    v1_id = built["version"]["id"]

    api_client.post(f"/agents/{agent_id}/versions/{v1_id}/run-tests", json={})

    opt = api_client.post(
        f"/agents/{agent_id}/optimize",
        json={
            "feedback": "Be very strict and only flag critical bottlenecks with DCR above 1.2. Require drainage connectivity and never rely on rainfall alone.",
            "source_version_id": v1_id,
        },
    ).json()

    # WL-005 has DCR = 1.04 < 1.20, so recall MUST genuinely drop from 1.0 to 5/6 (0.8333)!
    v2_m = opt["v2_metrics"]
    assert v2_m["true_positives"] == 5
    assert v2_m["false_negatives"] == 1
    assert v2_m["false_positives"] == 0
    assert v2_m["true_negatives"] == 6
    assert v2_m["precision"] == pytest.approx(1.0, abs=1e-3)
    assert v2_m["recall"] == pytest.approx(5 / 6, abs=1e-3)
    assert "WL-005" in api_client.get(f"/runs/{opt['v2_run_id']}/traces?filter=fn").json()[0]["case_id"]

    deltas = {d["metric"]: d for d in opt["metric_deltas"]}
    assert deltas["precision"]["improved"] is True
    assert deltas["recall"]["improved"] is False
    assert deltas["recall"]["percentage_point_change"] < 0
