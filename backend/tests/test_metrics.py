"""Unit tests for deterministic metrics calculations and safe zero-denominator handling."""

from __future__ import annotations

import pytest

from app.services.metrics_service import calculate_metrics, compute_metric_deltas


def test_metrics_calculation_exact_values():
    traces = [
        {"outcome": "TP", "latency_ms": 10.0, "has_missing_evidence": False, "unsupported_claims_count": 0,
         "criterion_results": [{"name": "Schema", "criterion_type": "schema_valid", "passed": True, "applicable": True}]},
        {"outcome": "TP", "latency_ms": 20.0, "has_missing_evidence": False, "unsupported_claims_count": 0,
         "criterion_results": [{"name": "Schema", "criterion_type": "schema_valid", "passed": True, "applicable": True}]},
        {"outcome": "FP", "latency_ms": 15.0, "has_missing_evidence": True, "unsupported_claims_count": 1,
         "criterion_results": [{"name": "Schema", "criterion_type": "schema_valid", "passed": False, "applicable": True}]},
        {"outcome": "TN", "latency_ms": 5.0, "has_missing_evidence": False, "unsupported_claims_count": 0,
         "criterion_results": [{"name": "Schema", "criterion_type": "schema_valid", "passed": True, "applicable": True}]},
    ]
    m = calculate_metrics(traces, total_duration_ms=50.0, estimated_cost_inr=0.0)
    assert m.true_positives == 2
    assert m.false_positives == 1
    assert m.true_negatives == 1
    assert m.false_negatives == 0
    assert m.precision == pytest.approx(2 / 3, abs=1e-4)
    assert m.recall == pytest.approx(1.0, abs=1e-4)
    assert m.f1_score == pytest.approx(0.8, abs=1e-4)
    assert m.accuracy == pytest.approx(0.75, abs=1e-4)
    assert m.evaluation_score == pytest.approx(75.0, abs=1e-2)
    assert m.average_latency_ms == pytest.approx(12.5, abs=1e-3)
    assert m.missing_evidence_count == 1
    assert m.unsupported_claims_count == 1
    assert m.estimated_cost_inr == 0.0
    assert m.cost_source == "deterministic_tool_only"


def test_metrics_zero_denominator_safety():
    traces = [
        {"outcome": "TN", "latency_ms": 4.0, "has_missing_evidence": False, "unsupported_claims_count": 0, "criterion_results": []}
    ]
    m = calculate_metrics(traces)
    assert m.precision is None
    assert m.recall is None
    assert m.f1_score is None
    assert m.evaluation_score is None
    assert len(m.undefined_metrics) >= 3


def test_metric_deltas_honestly_report_regression_and_improvement():
    v1 = {"precision": 0.6667, "recall": 1.0, "f1_score": 0.8, "accuracy": 0.75, "evaluation_score": 85.0, "average_latency_ms": 10.0}
    v2 = {"precision": 1.0, "recall": 0.8333, "f1_score": 0.9091, "accuracy": 0.9167, "evaluation_score": 95.0, "average_latency_ms": 12.0}
    deltas = {d.metric: d for d in compute_metric_deltas(v1, v2)}
    assert deltas["precision"].improved is True
    assert deltas["precision"].percentage_point_change == pytest.approx(33.33, abs=0.01)
    assert deltas["recall"].improved is False
    assert deltas["recall"].percentage_point_change == pytest.approx(-16.67, abs=0.01)
    assert deltas["average_latency_ms"].improved is False
