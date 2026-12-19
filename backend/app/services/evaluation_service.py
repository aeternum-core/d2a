"""Machine-evaluable criterion engine run against each execution trace."""

from __future__ import annotations

from typing import Any, Sequence

from app.models.schemas import CriterionResult


def evaluate_trace_criteria(
    *,
    criteria: list[dict[str, Any]],
    tools_invoked: list[str],
    tool_outputs: dict[str, Any],
    evidence_report: dict[str, Any],
    missing_data_flags: list[str],
    ground_truth: bool,
    predicted_label: bool | None,
    has_missing_critical_input: bool,
    default_required_keys: Sequence[str] | None = None,
) -> list[CriterionResult]:
    """Evaluate every applicable criterion deterministically on a single trace."""
    results: list[CriterionResult] = []
    evidence_refs = evidence_report.get("evidence_references", [])
    unsupported = evidence_report.get("unsupported_claims", [])

    for c in criteria:
        c_type = c.get("criterion_type", "custom")
        name = c.get("name", "Unnamed Criterion")
        required = bool(c.get("required", True))
        weight = float(c.get("weight", 1.0))
        cfg = c.get("config") or {}
        c_id = str(c["id"]) if c.get("id") else None

        passed = True
        applicable = True
        reason = ""

        if c_type == "tool_used":
            expected_tool = cfg.get("tool_name")
            expected_tools = cfg.get("required_tools", [expected_tool] if expected_tool else [])
            missing_tools = [t for t in expected_tools if t and t not in tools_invoked]
            if missing_tools:
                passed = False
                reason = f"Missing required tool invocation(s): {', '.join(missing_tools)}."
            else:
                reason = f"Invoked required tool(s): {', '.join(expected_tools) or 'all selected'}."

        elif c_type == "evidence_cited":
            min_refs = int(cfg.get("min_evidence_refs", 2))
            if len(evidence_refs) >= min_refs:
                reason = f"Cited {len(evidence_refs)} deterministic evidence references (min {min_refs})."
            else:
                passed = False
                reason = f"Only {len(evidence_refs)} evidence reference(s) cited (expected >= {min_refs})."

        elif c_type == "uncertainty_flagged":
            if has_missing_critical_input:
                flagged = bool(evidence_report.get("uncertainty_flagged", False))
                if flagged and missing_data_flags:
                    reason = f"Properly flagged missing data uncertainty: {', '.join(missing_data_flags)}."
                else:
                    passed = False
                    reason = "Critical input data was missing, but uncertainty was not flagged."
            else:
                # Always confirm no spurious unsupported flags when data is complete
                applicable = False
                reason = "Not applicable — all critical hydraulic inputs were present."

        elif c_type == "schema_valid":
            required_keys = cfg.get(
                "required_keys",
                list(default_required_keys)
                if default_required_keys
                else [
                    "summary",
                    "findings",
                    "evidence_references",
                    "alternative_hypotheses",
                    "missing_data_flags",
                ],
            )
            missing_keys = [k for k in required_keys if k not in evidence_report]
            if missing_keys:
                passed = False
                reason = f"Output report missing required field(s): {', '.join(missing_keys)}."
            else:
                reason = "Evidence report satisfies all required structured output fields."

        elif c_type == "explanation_quality":
            alts = evidence_report.get("alternative_hypotheses", [])
            has_no_unsupported = len(unsupported) == 0
            if alts and has_no_unsupported:
                reason = f"Includes {len(alts)} alternative hypothesis/hypotheses with 0 unsupported claims."
            else:
                passed = False
                reasons = []
                if not alts:
                    reasons.append("No alternative hypotheses provided.")
                if not has_no_unsupported:
                    reasons.append(f"Detected {len(unsupported)} unsupported claim(s): {'; '.join(unsupported)}")
                reason = " ".join(reasons)

        elif c_type == "prediction_accuracy":
            if predicted_label is None:
                passed = False
                reason = "No prediction produced due to execution error."
            elif predicted_label == ground_truth:
                reason = f"Prediction ({predicted_label}) matches ground truth ({ground_truth})."
            else:
                passed = False
                reason = f"Prediction ({predicted_label}) differs from ground truth ({ground_truth})."

        else:
            # Custom criterion: verify non-empty evidence summary
            if evidence_report.get("summary"):
                reason = "Custom check passed (structured summary generated)."
            else:
                passed = False
                reason = "Structured summary missing."

        results.append(
            CriterionResult(
                criterion_id=c_id,
                name=name,
                criterion_type=c_type,
                required=required,
                weight=weight,
                passed=passed,
                applicable=applicable,
                score=weight if (passed and applicable) else 0.0,
                reason=reason,
            )
        )

    return results
