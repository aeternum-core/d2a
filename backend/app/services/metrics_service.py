"""Deterministic benchmark metrics calculation with safe zero-denominator handling."""

from __future__ import annotations

from typing import Any

from app.config import get_settings
from app.models.schemas import ExecutionMetrics, MetricDelta


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return round(num / den, 4)


def calculate_metrics(
    traces: list[dict[str, Any]],
    *,
    total_duration_ms: float = 0.0,
    estimated_cost_inr: float = 0.0,
    cost_source: str = "deterministic_tool_only",
) -> ExecutionMetrics:
    """Compute exact engineering evaluation metrics from persisted execution traces."""
    total = len(traces)
    completed = sum(1 for t in traces if t.get("outcome") != "ERROR")
    failed = total - completed

    tp = sum(1 for t in traces if t.get("outcome") == "TP")
    fp = sum(1 for t in traces if t.get("outcome") == "FP")
    tn = sum(1 for t in traces if t.get("outcome") == "TN")
    fn = sum(1 for t in traces if t.get("outcome") == "FN")

    undefined: list[str] = []

    accuracy = _safe_div(tp + tn, tp + fp + tn + fn)
    if accuracy is None:
        undefined.append("accuracy (no completed predictions)")

    precision = _safe_div(tp, tp + fp)
    if precision is None:
        undefined.append("precision (TP + FP = 0)")

    recall = _safe_div(tp, tp + fn)
    if recall is None:
        undefined.append("recall (TP + FN = 0)")

    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2.0 * precision * recall / (precision + recall), 4)
    else:
        f1 = None
        undefined.append("f1_score (precision + recall = 0 or undefined)")

    task_completion = _safe_div(completed, total)

    # Criterion-level aggregation
    passed_checks = 0
    total_checks = 0
    by_criterion: dict[str, dict[str, Any]] = {}
    for trace in traces:
        for cr in trace.get("criterion_results", []):
            if not cr.get("applicable", True):
                continue
            total_checks += 1
            if cr.get("passed"):
                passed_checks += 1
            name = str(cr.get("name", "unnamed"))
            entry = by_criterion.setdefault(
                name,
                {
                    "name": name,
                    "criterion_type": cr.get("criterion_type", "custom"),
                    "passed": 0,
                    "failed": 0,
                    "total": 0,
                },
            )
            entry["total"] += 1
            if cr.get("passed"):
                entry["passed"] += 1
            else:
                entry["failed"] += 1

    criterion_breakdown = []
    for entry in by_criterion.values():
        rate = _safe_div(entry["passed"], entry["total"])
        criterion_breakdown.append(
            {
                **entry,
                "pass_rate": round(rate * 100.0, 2) if rate is not None else None,
            }
        )

    eval_score = round((passed_checks / total_checks) * 100.0, 2) if total_checks > 0 else None
    if eval_score is None:
        undefined.append("evaluation_score (no applicable criterion checks)")

    latencies = [float(t.get("latency_ms", 0.0)) for t in traces if t.get("latency_ms") is not None]
    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else None

    missing_evidence_count = sum(1 for t in traces if t.get("has_missing_evidence"))
    evidence_completeness = (
        round(((total - missing_evidence_count) / total) * 100.0, 2) if total > 0 else None
    )
    unsupported_claims_count = sum(int(t.get("unsupported_claims_count", 0)) for t in traces)

    settings = get_settings()
    pricing_assumptions = {
        "currency": "INR",
        "usd_to_inr_rate": settings.usd_to_inr_rate,
        "input_price_per_1m_tokens_usd": settings.llm_input_price_per_1m_tokens_usd,
        "output_price_per_1m_tokens_usd": settings.llm_output_price_per_1m_tokens_usd,
        "note": (
            "Deterministic tool-only execution incurs ₹0.00 LLM cost."
            if cost_source == "deterministic_tool_only"
            else "Estimated from recorded token usage and configured pricing rates (not an invoice)."
        ),
    }

    return ExecutionMetrics(
        total_cases=total,
        completed_cases=completed,
        failed_cases=failed,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        task_completion_rate=task_completion,
        evaluation_score=eval_score,
        passed_checks=passed_checks,
        total_applicable_checks=total_checks,
        average_latency_ms=avg_latency,
        total_duration_ms=round(total_duration_ms, 3),
        missing_evidence_count=missing_evidence_count,
        evidence_completeness_rate=evidence_completeness,
        unsupported_claims_count=unsupported_claims_count,
        estimated_cost_inr=round(estimated_cost_inr, 4),
        cost_source=cost_source,
        pricing_assumptions=pricing_assumptions,
        criterion_breakdown=criterion_breakdown,
        undefined_metrics=undefined,
    )


def compute_metric_deltas(
    v1_metrics: dict[str, Any], v2_metrics: dict[str, Any]
) -> list[MetricDelta]:
    """Compute honest absolute and percentage-point deltas between V1 and V2 metrics."""
    specs = [
        ("precision", "Precision", True, True),
        ("recall", "Recall", True, True),
        ("f1_score", "F1 Score", True, True),
        ("accuracy", "Accuracy", True, True),
        ("evaluation_score", "Evaluation Score", False, True),
        ("task_completion_rate", "Task Completion", True, True),
        ("evidence_completeness_rate", "Evidence Completeness", False, True),
        ("unsupported_claims_count", "Unsupported Claims", False, False),
        ("average_latency_ms", "Avg Latency (ms)", False, False),
    ]
    deltas: list[MetricDelta] = []
    for key, label, is_ratio, higher_is_better in specs:
        v1 = v1_metrics.get(key)
        v2 = v2_metrics.get(key)
        if v1 is None or v2 is None:
            deltas.append(
                MetricDelta(
                    metric=key,
                    label=label,
                    v1_value=v1,
                    v2_value=v2,
                    unit="%" if is_ratio or "score" in key or "rate" in key else "",
                    improved=None,
                    note="Undefined in one or both versions (zero denominator).",
                )
            )
            continue

        abs_diff = round(float(v2) - float(v1), 4)
        pp_diff = round(abs_diff * 100.0, 2) if is_ratio else round(abs_diff, 2)

        if abs_diff == 0:
            improved = None
            note = "No change"
        elif higher_is_better:
            improved = abs_diff > 0
            note = "Improved" if improved else "Regressed"
        else:
            improved = abs_diff < 0
            note = "Improved" if improved else "Increased"

        unit = "ms" if "latency" in key else ("count" if "count" in key else "%")
        deltas.append(
            MetricDelta(
                metric=key,
                label=label,
                v1_value=float(v1),
                v2_value=float(v2),
                absolute_change=abs_diff,
                percentage_point_change=pp_diff if unit == "%" else None,
                unit=unit,
                improved=improved,
                note=note,
            )
        )
    return deltas
