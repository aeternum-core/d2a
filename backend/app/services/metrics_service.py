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
        "usd_to_inr": settings.usd_to_inr,
        "gemini_input_cost_per_1m_usd": settings.gemini_input_cost_per_1m_usd,
        "gemini_output_cost_per_1m_usd": settings.gemini_output_cost_per_1m_usd,
        "note": (
            "Deterministic tool-only execution incurs ₹0.00 LLM cost (zero model calls)."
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


METRIC_DIRECTIONS: dict[str, bool] = {
    "precision": True,
    "recall": True,
    "f1_score": True,
    "accuracy": True,
    "evaluation_score": True,
    "task_completion_rate": True,
    "evidence_completeness_rate": True,
    "unsupported_claims_count": False,
    "average_latency_ms": False,
}

MIN_SPLIT_CASES_FOR_OVERFIT_CHECK = 2


def calculate_split_metrics(
    traces: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute separate tune and validation metrics without leaking across splits."""
    tune_traces = [
        t for t in traces if (t.get("input_summary") or {}).get("split") == "tune"
    ]
    val_traces = [
        t for t in traces if (t.get("input_summary") or {}).get("split") == "validation"
    ]
    has_holdout = len(val_traces) > 0

    result: dict[str, Any] = {
        "has_holdout": has_holdout,
        "tune_case_count": len(tune_traces),
        "validation_case_count": len(val_traces),
        "tune": calculate_metrics(tune_traces).model_dump() if tune_traces else None,
        "validation": calculate_metrics(val_traces).model_dump() if val_traces else None,
    }
    if not has_holdout:
        result["generalization_disclosure"] = (
            "No held-out validation split present; metrics reflect single-split in-sample verification only."
        )
    elif len(val_traces) < MIN_SPLIT_CASES_FOR_OVERFIT_CHECK:
        result["generalization_disclosure"] = (
            f"Validation split has only {len(val_traces)} case(s) (< {MIN_SPLIT_CASES_FOR_OVERFIT_CHECK}); "
            "insufficient sample size for overfitting detection."
        )
    else:
        result["generalization_disclosure"] = (
            f"Separate tune ({len(tune_traces)} case(s)) and held-out validation ({len(val_traces)} case(s)) "
            "metrics computed independently."
        )
    return result


def _extract_fingerprint_sha(metrics: dict[str, Any]) -> str | None:
    fp = metrics.get("dataset_fingerprint")
    if isinstance(fp, dict):
        sha = fp.get("sha256")
        if isinstance(sha, str) and sha.strip():
            return sha.strip()
    elif isinstance(fp, str) and fp.strip():
        return fp.strip()
    return None


def check_dataset_compatibility(
    v1_metrics: dict[str, Any],
    v2_metrics: dict[str, Any],
) -> tuple[bool | None, str]:
    """Compare dataset fingerprints strictly without inferring from counts or names.

    Returns tri-state:
    - (True, detail): both SHA-256 fingerprints exist and match exactly.
    - (False, detail): both fingerprints exist and differ (incompatible comparison).
    - (None, detail): one or both fingerprints unavailable (unverified legacy comparison).
    """
    fp1 = _extract_fingerprint_sha(v1_metrics)
    fp2 = _extract_fingerprint_sha(v2_metrics)
    if fp1 is None or fp2 is None:
        return (
            None,
            "Dataset compatibility could not be verified because one or both runs lack a canonical SHA-256 dataset fingerprint.",
        )
    if fp1 == fp2:
        return (
            True,
            f"Verified same-dataset comparison (SHA-256 {fp1[:12]}…).",
        )
    return (
        False,
        f"Dataset mismatch: v1 fingerprint ({fp1[:12]}…) differs from v2 fingerprint ({fp2[:12]}…); "
        "same-dataset metric deltas and overfitting checks are suppressed.",
    )


def compute_split_deltas(
    v1_metrics: dict[str, Any],
    v2_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compute separate tune and validation V1->V2 deltas (suppressed on dataset mismatch)."""
    compat, _detail = check_dataset_compatibility(v1_metrics, v2_metrics)
    if compat is False:
        return {"tune": None, "validation": None}

    v1_splits = v1_metrics.get("split_metrics") or {}
    v2_splits = v2_metrics.get("split_metrics") or {}

    v1_tune = v1_splits.get("tune")
    v2_tune = v2_splits.get("tune")
    v1_val = v1_splits.get("validation")
    v2_val = v2_splits.get("validation")

    return {
        "tune": [d.model_dump() for d in compute_metric_deltas(v1_tune, v2_tune)]
        if (v1_tune and v2_tune)
        else None,
        "validation": [d.model_dump() for d in compute_metric_deltas(v1_val, v2_val)]
        if (v1_val and v2_val)
        else None,
    }


def evaluate_overfitting_signal(
    v1_metrics: dict[str, Any],
    v2_metrics: dict[str, Any],
    *,
    min_cases_per_split: int = MIN_SPLIT_CASES_FOR_OVERFIT_CHECK,
) -> tuple[bool, str]:
    """Flag overfitting ONLY when tune improved AND validation regressed on comparable metrics.

    Never flags overfitting solely because absolute tune and validation scores differ,
    and never treats incompatible datasets as comparable evidence.
    """
    compat, compat_detail = check_dataset_compatibility(v1_metrics, v2_metrics)
    if compat is False:
        return False, f"Overfitting check skipped: {compat_detail}"

    v1_splits = v1_metrics.get("split_metrics") or {}
    v2_splits = v2_metrics.get("split_metrics") or {}

    v1_tune = v1_splits.get("tune")
    v2_tune = v2_splits.get("tune")
    v1_val = v1_splits.get("validation")
    v2_val = v2_splits.get("validation")

    if not (v1_tune and v2_tune and v1_val and v2_val):
        return False, "Overfitting check skipped: held-out validation split unavailable in one or both versions."

    if (
        v2_tune.get("completed_cases", 0) < min_cases_per_split
        or v2_val.get("completed_cases", 0) < min_cases_per_split
    ):
        return (
            False,
            f"Overfitting check skipped: fewer than {min_cases_per_split} completed cases in tune or validation split.",
        )

    regressed_metrics: list[str] = []
    for metric_key in ("f1_score", "precision", "recall", "accuracy"):
        higher_is_better = METRIC_DIRECTIONS[metric_key]
        t1 = v1_tune.get(metric_key)
        t2 = v2_tune.get(metric_key)
        w1 = v1_val.get(metric_key)
        w2 = v2_val.get(metric_key)
        if None in (t1, t2, w1, w2):
            continue
        tune_delta = float(t2) - float(t1)
        val_delta = float(w2) - float(w1)
        tune_improved = tune_delta > 0 if higher_is_better else tune_delta < 0
        val_regressed = val_delta < 0 if higher_is_better else val_delta > 0
        if tune_improved and val_regressed:
            regressed_metrics.append(
                f"{metric_key} (tune {t1:.2f}->{t2:.2f}, validation {w1:.2f}->{w2:.2f})"
            )

    if regressed_metrics:
        return (
            True,
            "Potential overfitting detected — tune improved while held-out validation regressed: "
            + "; ".join(regressed_metrics),
        )
    return False, "No overfitting regression detected across comparable tune and held-out validation metrics."
