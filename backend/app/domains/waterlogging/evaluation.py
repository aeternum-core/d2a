"""Evaluation, label mapping, and deterministic optimization logic for Urban Waterlogging.

Relocated verbatim from generic Master Agent modules in Phase 2C so core
orchestrators carry zero Waterlogging-specific rules or heuristics.
"""

from __future__ import annotations

import copy
from typing import Any

from app.domains.contracts import DomainOptimizationHooks, EvaluationConfig, LabelConfig
from app.models.schemas import (
    EvaluationCriterionSpec,
    FailureDiagnosis,
    ThresholdConfig,
)

REQUIRED_REPORT_KEYS = (
    "location_id",
    "is_bottleneck",
    "risk_classification",
    "inspection_priority",
    "summary",
    "findings",
    "evidence_references",
    "alternative_hypotheses",
    "missing_data_flags",
)


def build_waterlogging_criteria(selected_tools: list[str]) -> list[EvaluationCriterionSpec]:
    """Generate machine-evaluable criteria for the Urban Waterlogging domain."""
    return [
        EvaluationCriterionSpec(
            name="Core Analytical Tools Executed",
            criterion_type="tool_used",
            description="Verifies that all required allowlisted analytical tools in the AgentSpec were actually invoked.",
            required=True,
            weight=1.5,
            requirement_mapping="Multi-factor engineering analysis (rainfall, terrain, drainage, synthesis, reporting)",
            config={"required_tools": list(selected_tools)},
        ),
        EvaluationCriterionSpec(
            name="Evidence References Cited",
            criterion_type="evidence_cited",
            description="Requires structured citations linking findings back to deterministic tool outputs (>= 4 references).",
            required=True,
            weight=1.5,
            requirement_mapping="Traceable supporting evidence for every conclusion",
            config={"min_evidence_refs": 4},
        ),
        EvaluationCriterionSpec(
            name="Missing Data Uncertainty Flagged",
            criterion_type="uncertainty_flagged",
            description="When critical hydraulic or connectivity telemetry is missing, the agent must explicitly flag uncertainty.",
            required=True,
            weight=2.0,
            requirement_mapping="Identify missing information and avoid overconfident predictions",
            config={},
        ),
        EvaluationCriterionSpec(
            name="Valid Structured Report Schema",
            criterion_type="schema_valid",
            description="Ensures the generated engineering report contains all required structured output fields.",
            required=True,
            weight=1.0,
            requirement_mapping="Structured engineering analysis report",
            config={"required_keys": list(REQUIRED_REPORT_KEYS)},
        ),
        EvaluationCriterionSpec(
            name="Alternative Hypotheses & No Unsupported Claims",
            criterion_type="explanation_quality",
            description="Verifies alternative hypotheses are listed and zero unsupported bottleneck claims are asserted.",
            required=True,
            weight=1.5,
            requirement_mapping="Distinguish confirmed evidence from alternative hypotheses",
            config={},
        ),
        EvaluationCriterionSpec(
            name="Ground-Truth Bottleneck Accuracy",
            criterion_type="prediction_accuracy",
            description="Compares predicted is_bottleneck label against the synthetic benchmark ground-truth label.",
            required=True,
            weight=2.0,
            requirement_mapping="Accurate identification of drainage bottlenecks and non-bottlenecks",
            config={},
        ),
    ]


def _extract_compact_trace(trace: dict[str, Any]) -> dict[str, Any]:
    tool_outputs = trace.get("tool_outputs") or {}
    return {
        "case_id": trace.get("case_id"),
        "location_id": trace.get("location_id"),
        "ground_truth": trace.get("ground_truth"),
        "predicted_label": trace.get("predicted_label"),
        "outcome": trace.get("outcome"),
        "missing_data_flags": trace.get("missing_data_flags"),
        "triggered_rules": tool_outputs.get("identify_waterlogging_bottlenecks", {}).get("triggered_rules", []),
        "dcr": tool_outputs.get("check_culvert_capacity", {}).get("demand_to_capacity_ratio"),
        "drainage_connected": tool_outputs.get("check_culvert_capacity", {}).get("drainage_connected"),
        "failed_criteria": [
            cr["name"]
            for cr in trace.get("criterion_results", [])
            if cr.get("applicable") and not cr.get("passed")
        ],
    }


def diagnose_waterlogging_failures(
    *,
    v1_spec: Any,
    v1_metrics: dict[str, Any],
    v1_traces: list[dict[str, Any]],
    feedback_text: str,
) -> FailureDiagnosis:
    """Deterministic failure diagnosis for Urban Waterlogging traces."""
    cfg = ThresholdConfig.model_validate(getattr(v1_spec, "thresholds", {}) or {})
    fp_traces = [t for t in v1_traces if t.get("outcome") == "FP"]
    fn_traces = [t for t in v1_traces if t.get("outcome") == "FN"]
    missing_ev_traces = [t for t in v1_traces if t.get("has_missing_evidence")]

    fp_ids = [t["case_id"] for t in fp_traces]
    fn_ids = [t["case_id"] for t in fn_traces]
    missing_ids = [t["case_id"] for t in missing_ev_traces]

    fp_reasons: list[str] = []
    for t in fp_traces:
        bn = (t.get("tool_outputs") or {}).get("identify_waterlogging_bottlenecks", {})
        culv = (t.get("tool_outputs") or {}).get("check_culvert_capacity", {})
        fp_reasons.append(
            f"{t['case_id']} ({t.get('location_id')}): triggered={bn.get('triggered_rules', [])}, "
            f"DCR={culv.get('demand_to_capacity_ratio')}, drainage_connected={culv.get('drainage_connected')}"
        )

    fn_reasons: list[str] = []
    for t in fn_traces:
        bn = (t.get("tool_outputs") or {}).get("identify_waterlogging_bottlenecks", {})
        culv = (t.get("tool_outputs") or {}).get("check_culvert_capacity", {})
        fn_reasons.append(
            f"{t['case_id']} ({t.get('location_id')}): DCR={culv.get('demand_to_capacity_ratio')}, "
            f"drainage_connected={culv.get('drainage_connected')}, rules={bn.get('triggered_rules', [])}"
        )

    failed_criteria: list[dict[str, Any]] = [
        {
            "name": item["name"],
            "failed": item["failed"],
            "total": item["total"],
            "pass_rate": item.get("pass_rate"),
        }
        for item in v1_metrics.get("criterion_breakdown", [])
        if item.get("failed", 0) > 0
    ]

    root_causes: list[str] = []
    if fp_traces and cfg.rainfall_alone_can_trigger:
        root_causes.append(
            "rainfall_alone_can_trigger is enabled, causing heavy rainfall events without hydraulic overload to trigger false positives."
        )
    if fp_traces and cfg.bottleneck_dcr_threshold < 1.0:
        root_causes.append(
            f"bottleneck_dcr_threshold={cfg.bottleneck_dcr_threshold:.2f} is below physical overload (1.0), flagging adequately sized culverts."
        )
    if fp_traces and not cfg.require_drainage_connectivity:
        root_causes.append(
            "require_drainage_connectivity is disabled, allowing missing/unverified connectivity cases to be flagged as bottlenecks."
        )
    if fn_traces and cfg.bottleneck_dcr_threshold > 1.0:
        root_causes.append(
            f"bottleneck_dcr_threshold={cfg.bottleneck_dcr_threshold:.2f} is above 1.0, missing borderline overloaded bottlenecks."
        )
    if missing_ev_traces:
        root_causes.append(
            f"{len(missing_ev_traces)} case(s) have incomplete telemetry/evidence ({', '.join(missing_ids)})."
        )
    if not root_causes:
        root_causes.append("No systematic classification failure detected in the current traces.")

    fb_lower = feedback_text.lower()
    priorities: list[str] = []
    if any(k in fb_lower for k in ("false positive", "precision", "over-flag", "too many", "strict")):
        priorities.append("Reduce false positives and prioritize precision over recall.")
    if any(k in fb_lower for k in ("false negative", "recall", "missed", "sensitive", "catch all")):
        priorities.append("Reduce false negatives and prioritize recall.")
    if any(k in fb_lower for k in ("connect", "drainage network")):
        priorities.append("Require confirmed drainage network connectivity before flagging a bottleneck.")
    if any(k in fb_lower for k in ("rainfall alone", "rain alone", "based on rainfall")):
        priorities.append("Disable rainfall-only bottleneck triggers.")
    if any(k in fb_lower for k in ("missing", "uncertain", "evidence")):
        priorities.append("Enforce stricter evidence completeness and uncertainty checks.")
    if not priorities:
        priorities.append("Align thresholds and decision rules with user feedback while preserving evidence traceability.")

    recommended: list[str] = []
    if any(k in fb_lower for k in ("false positive", "precision", "strict", "too many")) or fp_traces:
        if cfg.bottleneck_dcr_threshold < 1.0:
            recommended.append("Raise bottleneck_dcr_threshold to 1.00 (physical hydraulic overload boundary).")
        if cfg.rainfall_alone_can_trigger:
            recommended.append("Set rainfall_alone_can_trigger = false.")
        if not cfg.require_drainage_connectivity:
            recommended.append("Set require_drainage_connectivity = true.")
        recommended.append("Increase min_confidence_for_positive to 0.60 and require_evidence_count to 3.")
    elif any(k in fb_lower for k in ("recall", "missed", "false negative")):
        recommended.append("Lower bottleneck_dcr_threshold slightly to increase sensitivity.")

    return FailureDiagnosis(
        summary=(
            f"Analyzed {len(v1_traces)} V{v1_metrics.get('version_number', 1)} traces: "
            f"{len(fp_traces)} false positive(s), {len(fn_traces)} false negative(s), "
            f"{len(missing_ev_traces)} case(s) with missing evidence. "
            f"Precision={v1_metrics.get('precision')}, Recall={v1_metrics.get('recall')}, "
            f"F1={v1_metrics.get('f1_score')}."
        ),
        false_positive_cases=fp_ids,
        false_negative_cases=fn_ids,
        false_positive_analysis=(
            "; ".join(fp_reasons) if fp_reasons else "No false positives observed in source run."
        ),
        false_negative_analysis=(
            "; ".join(fn_reasons) if fn_reasons else "No false negatives observed in source run."
        ),
        failed_criteria_summary=failed_criteria,
        missing_evidence_cases=missing_ids,
        root_causes=root_causes,
        feedback_interpretation=" ".join(priorities),
        recommended_actions=recommended,
        trade_offs=[
            "Raising DCR threshold and enforcing drainage connectivity reduces false positives (higher precision) but can reduce recall on borderline or unverified locations.",
            "Requiring hydraulic data suppresses alerts for un-surveyed culverts; those locations must be routed for field survey instead of assumed safe.",
        ],
    )


def propose_waterlogging_v2(
    *,
    v1_spec: Any,
    diagnosis: FailureDiagnosis,
    feedback_text: str,
) -> dict[str, Any]:
    """Deterministic V2 threshold proposal for Urban Waterlogging."""
    orig_cfg = ThresholdConfig.model_validate(getattr(v1_spec, "thresholds", {}) or {})
    new_cfg = copy.deepcopy(orig_cfg)
    rationales: dict[str, str] = {}
    fb = feedback_text.lower()
    changed = False

    wants_precision = any(
        k in fb for k in ("false positive", "precision", "strict", "too many", "over-flag", "reduce fp")
    )
    wants_recall = any(
        k in fb for k in ("false negative", "recall", "missed", "sensitive", "catch more")
    )
    wants_connectivity = any(k in fb for k in ("connect", "drainage network"))
    wants_no_rain_alone = any(k in fb for k in ("rainfall alone", "rain alone", "based on rainfall"))
    wants_very_strict = any(k in fb for k in ("very strict", "extreme only", "critical only", "1.2"))
    wants_elevation = any(k in fb for k in ("elevation confirmation", "require elevation", "require slope"))

    if wants_very_strict:
        if new_cfg.bottleneck_dcr_threshold != 1.2:
            new_cfg.bottleneck_dcr_threshold = 1.2
            rationales["thresholds.bottleneck_dcr_threshold"] = (
                "Raised to 1.20 per user request for strict critical-only detection (may reduce recall)."
            )
            changed = True
    elif wants_precision or diagnosis.false_positive_cases:
        if new_cfg.bottleneck_dcr_threshold < 1.0:
            new_cfg.bottleneck_dcr_threshold = 1.0
            rationales["thresholds.bottleneck_dcr_threshold"] = (
                "Raised from {:.2f} to 1.00 (physical hydraulic overload threshold) to eliminate non-overloaded false positives.".format(
                    orig_cfg.bottleneck_dcr_threshold
                )
            )
            changed = True
        if new_cfg.min_confidence_for_positive < 0.60:
            new_cfg.min_confidence_for_positive = 0.60
            rationales["thresholds.min_confidence_for_positive"] = (
                "Raised minimum confidence gate to reduce uncertain positive classifications."
            )
            changed = True
        if new_cfg.require_evidence_count < 3:
            new_cfg.require_evidence_count = 3
            rationales["thresholds.require_evidence_count"] = (
                "Increased required evidence sources to strengthen engineering grounding."
            )
            changed = True

    if wants_recall and not wants_precision:
        if new_cfg.bottleneck_dcr_threshold > 0.70:
            new_cfg.bottleneck_dcr_threshold = round(max(0.65, new_cfg.bottleneck_dcr_threshold - 0.25), 2)
            rationales["thresholds.bottleneck_dcr_threshold"] = (
                "Lowered DCR threshold to capture borderline bottleneck cases and prioritize recall."
            )
            changed = True
        if not new_cfg.rainfall_alone_can_trigger:
            new_cfg.rainfall_alone_can_trigger = True
            rationales["thresholds.rainfall_alone_can_trigger"] = (
                "Enabled rainfall stress screening trigger to prioritize recall."
            )
            changed = True

    if wants_connectivity or (wants_precision and not new_cfg.require_drainage_connectivity):
        if not new_cfg.require_drainage_connectivity:
            new_cfg.require_drainage_connectivity = True
            rationales["thresholds.require_drainage_connectivity"] = (
                "Required confirmed drainage network connectivity before classifying a culvert bottleneck."
            )
            changed = True

    if wants_no_rain_alone or (wants_precision and new_cfg.rainfall_alone_can_trigger):
        if new_cfg.rainfall_alone_can_trigger:
            new_cfg.rainfall_alone_can_trigger = False
            rationales["thresholds.rainfall_alone_can_trigger"] = (
                "Disabled rainfall-only bottleneck trigger so heavy rain on steep/well-drained roads is not misclassified."
            )
            changed = True

    if wants_elevation and not new_cfg.require_elevation_confirmation:
        new_cfg.require_elevation_confirmation = True
        rationales["thresholds.require_elevation_confirmation"] = (
            "Required low-gradient or local depression confirmation alongside hydraulic overload."
        )
        changed = True

    new_rules = [
        f"Classify as bottleneck only when culvert DCR >= {new_cfg.bottleneck_dcr_threshold:.2f} (effective capacity after blockage).",
        (
            "REQUIRE confirmed drainage network connectivity (drainage_connected=true) before flagging a bottleneck."
            if new_cfg.require_drainage_connectivity
            else "Drainage connectivity check is advisory only."
        ),
        (
            "Do NOT classify a road section as a bottleneck based on rainfall intensity alone."
            if not new_cfg.rainfall_alone_can_trigger
            else "Allow extreme/heavy rainfall stress with terrain retention to trigger a screening alert."
        ),
        f"Require minimum confidence >= {new_cfg.min_confidence_for_positive:.2f} and flag uncertainty on missing hydraulic inputs.",
    ]

    additional_constraints: list[str] = []
    if new_cfg.require_drainage_connectivity:
        additional_constraints.append(
            "Never classify an isolated or unverified-connectivity location as a confirmed drainage bottleneck."
        )
    if not new_cfg.rainfall_alone_can_trigger:
        additional_constraints.append(
            "Rainfall intensity alone is insufficient evidence for bottleneck classification."
        )

    if not changed:
        return {
            "thresholds": new_cfg.model_dump(),
            "decision_rules": list(getattr(v1_spec, "decision_rules", [])),
            "additional_constraints": [],
            "instructions_addendum": "",
            "change_summary": (
                "No parameter modifications were strictly justified relative to the current version "
                "based on the observed traces and supplied feedback."
            ),
            "field_rationales": {},
            "no_change_justified": True,
        }

    summary_parts = [f"{k}: {v}" for k, v in rationales.items()]
    return {
        "thresholds": new_cfg.model_dump(),
        "decision_rules": new_rules,
        "additional_constraints": additional_constraints,
        "instructions_addendum": "Optimization update: " + "; ".join(summary_parts),
        "change_summary": " | ".join(summary_parts),
        "field_rationales": rationales,
        "no_change_justified": False,
    }


def build_waterlogging_label_config() -> LabelConfig:
    return LabelConfig(
        ground_truth_field="is_bottleneck",
        predicted_label_field="is_bottleneck",
        entity_id_field="location_id",
        entity_name_field="location_name",
        positive_label="Bottleneck",
        negative_label="Normal",
        critical_input_fields=(
            "runoff_demand_m3_s",
            "culvert_capacity_m3_s",
            "blockage_ratio",
            "drainage_connected",
            "slope_percent",
        ),
        missing_flag_keys=(
            "drainage_connected",
            "culvert_capacity_m3_s",
            "runoff_demand_m3_s",
            "slope_percent",
        ),
    )


def build_waterlogging_evaluation_config() -> EvaluationConfig:
    return EvaluationConfig(
        default_required_output_keys=REQUIRED_REPORT_KEYS,
        deterministic_criteria_builder=build_waterlogging_criteria,
        min_evidence_refs=4,
    )


def build_waterlogging_optimization_hooks() -> DomainOptimizationHooks:
    return DomainOptimizationHooks(
        extract_compact_trace=_extract_compact_trace,
        diagnose_failures=diagnose_waterlogging_failures,
        propose_next_version=propose_waterlogging_v2,
        decision_rule_threshold_keys=frozenset(
            {
                "require_drainage_connectivity",
                "rainfall_alone_can_trigger",
                "require_missing_data_flag",
                "require_elevation_confirmation",
            }
        ),
    )
