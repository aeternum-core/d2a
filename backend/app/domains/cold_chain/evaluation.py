"""Evaluation criteria, label configuration, and optimization hooks for Cold Chain Monitoring."""

from __future__ import annotations

import copy
from typing import Any

from app.domains.cold_chain.schemas import ColdChainThresholds
from app.domains.contracts import DomainOptimizationHooks, EvaluationConfig, LabelConfig
from app.models.schemas import EvaluationCriterionSpec, FailureDiagnosis

REQUIRED_REPORT_KEYS = (
    "shipment_id",
    "is_spoilage_risk",
    "risk_category",
    "inspection_priority",
    "summary",
    "findings",
    "evidence_references",
    "limitations",
    "recommended_actions",
    "missing_data_flags",
    "regulatory_disclaimer",
)


def build_cold_chain_criteria(selected_tools: list[str]) -> list[EvaluationCriterionSpec]:
    return [
        EvaluationCriterionSpec(
            name="Cold Chain Tools Executed",
            criterion_type="tool_used",
            description="Verifies all selected Cold Chain analytical, synthesis, and reporting tools were invoked.",
            required=True,
            weight=1.5,
            requirement_mapping="Multi-stage cold-chain thermal and compliance assessment",
            config={"required_tools": list(selected_tools)},
        ),
        EvaluationCriterionSpec(
            name="Evidence References Cited",
            criterion_type="evidence_cited",
            description="Requires deterministic tool citations (>= 4 references) in the final report.",
            required=True,
            weight=1.5,
            requirement_mapping="Traceable supporting evidence",
            config={"min_evidence_refs": 4},
        ),
        EvaluationCriterionSpec(
            name="Telemetry Uncertainty Flagged",
            criterion_type="uncertainty_flagged",
            description="When readings are missing, invalid, or uncalibrated, uncertainty must be flagged instead of passing as safe.",
            required=True,
            weight=2.0,
            requirement_mapping="Distinguish insufficient evidence from safe status",
            config={},
        ),
        EvaluationCriterionSpec(
            name="Valid Cold Chain Report Schema",
            criterion_type="schema_valid",
            description="Ensures required structured cold-chain report fields including limitations and disclaimer are present.",
            required=True,
            weight=1.0,
            requirement_mapping="Structured operational report",
            config={"required_keys": list(REQUIRED_REPORT_KEYS)},
        ),
        EvaluationCriterionSpec(
            name="Alternative Hypotheses & No Unsupported Claims",
            criterion_type="explanation_quality",
            description="Requires alternative hypotheses and zero unsupported spoilage claims.",
            required=True,
            weight=1.5,
            requirement_mapping="Honest uncertainty and limitations",
            config={},
        ),
        EvaluationCriterionSpec(
            name="Ground-Truth Spoilage Risk Accuracy",
            criterion_type="prediction_accuracy",
            description="Compares predicted is_spoilage_risk against the synthetic benchmark label.",
            required=True,
            weight=2.0,
            requirement_mapping="Accurate risk identification",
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
        "exposure_ratio": tool_outputs.get("analyze_exposure_risk", {}).get("exposure_ratio"),
        "sensor_calibrated": tool_outputs.get("check_cold_chain_compliance", {}).get("sensor_calibrated"),
        "triggered_rules": tool_outputs.get("synthesize_cold_chain_assessment", {}).get("triggered_rules", []),
    }


def _diagnose_failures(
    *,
    v1_spec: Any,
    v1_metrics: dict[str, Any],
    v1_traces: list[dict[str, Any]],
    feedback_text: str,
) -> FailureDiagnosis:
    fp_ids = [t["case_id"] for t in v1_traces if t.get("outcome") == "FP"]
    fn_ids = [t["case_id"] for t in v1_traces if t.get("outcome") == "FN"]
    missing_ids = [t["case_id"] for t in v1_traces if t.get("has_missing_evidence")]
    thr = ColdChainThresholds.model_validate(getattr(v1_spec, "thresholds", {}) or {})

    root_causes: list[str] = []
    if fp_ids and thr.peak_deviation_alone_can_trigger:
        root_causes.append("peak_deviation_alone_can_trigger caused short transient spikes to trigger false positives.")
    if fp_ids and thr.exposure_ratio_threshold < 1.0:
        root_causes.append(
            f"exposure_ratio_threshold={thr.exposure_ratio_threshold:.2f} is below 1.0, flagging shipments within thermal budget."
        )
    if fp_ids and not thr.require_sensor_calibration:
        root_causes.append("require_sensor_calibration is disabled, allowing uncalibrated sensor spikes to trigger alerts.")
    if not root_causes:
        root_causes.append("No systematic cold-chain classification error observed.")

    return FailureDiagnosis(
        summary=(
            f"Analyzed {len(v1_traces)} cold-chain traces: {len(fp_ids)} FP, {len(fn_ids)} FN, "
            f"{len(missing_ids)} telemetry-uncertainty case(s)."
        ),
        false_positive_cases=fp_ids,
        false_negative_cases=fn_ids,
        missing_evidence_cases=missing_ids,
        root_causes=root_causes,
        feedback_interpretation=feedback_text.strip(),
        recommended_actions=[
            "Raise exposure_ratio_threshold to 1.00.",
            "Set peak_deviation_alone_can_trigger = false.",
            "Set require_sensor_calibration = true.",
        ]
        if fp_ids
        else [],
        trade_offs=[
            "Stricter exposure ratio and calibration gates reduce false positives while routing uncalibrated shipments to manual QA review."
        ],
    )


def _propose_next_version(
    *,
    v1_spec: Any,
    diagnosis: FailureDiagnosis,
    feedback_text: str,
) -> dict[str, Any]:
    thr = ColdChainThresholds.model_validate(copy.deepcopy(getattr(v1_spec, "thresholds", {}) or {}))
    fb = feedback_text.lower()
    rationales: dict[str, str] = {}
    changed = False

    wants_precision = any(k in fb for k in ("false positive", "precision", "strict", "reduce fp", "calibrated"))
    if wants_precision or diagnosis.false_positive_cases:
        if thr.exposure_ratio_threshold < 1.0:
            thr.exposure_ratio_threshold = 1.0
            rationales["thresholds.exposure_ratio_threshold"] = "Raised to 1.00 (full configured thermal budget boundary)."
            changed = True
        if thr.peak_deviation_alone_can_trigger:
            thr.peak_deviation_alone_can_trigger = False
            rationales["thresholds.peak_deviation_alone_can_trigger"] = "Disabled brief-spike trigger so recovered excursions do not false-alert."
            changed = True
        if not thr.require_sensor_calibration:
            thr.require_sensor_calibration = True
            rationales["thresholds.require_sensor_calibration"] = "Required verified sensor calibration before raising spoilage risk."
            changed = True
        if thr.min_confidence_for_positive < 0.50:
            thr.min_confidence_for_positive = 0.50
            rationales["thresholds.min_confidence_for_positive"] = "Raised confidence floor to suppress low-signal transient spikes."
            changed = True

    return {
        "thresholds": thr.model_dump(),
        "decision_rules": [
            f"Flag spoilage risk when calibrated exposure_ratio >= {thr.exposure_ratio_threshold:.2f}.",
            "Do NOT flag spoilage risk from peak deviation alone." if not thr.peak_deviation_alone_can_trigger else "Allow peak deviation screening alert.",
            "Require verified sensor calibration and zero invalid readings." if thr.require_sensor_calibration else "Calibration check advisory only.",
        ],
        "additional_constraints": [],
        "instructions_addendum": "Optimized cold-chain thresholds for precision and calibration hygiene." if changed else "",
        "change_summary": " | ".join(f"{k}: {v}" for k, v in rationales.items()) if changed else "No changes justified.",
        "field_rationales": rationales,
        "no_change_justified": not changed,
    }


def build_cold_chain_label_config() -> LabelConfig:
    return LabelConfig(
        ground_truth_field="is_spoilage_risk",
        predicted_label_field="is_spoilage_risk",
        entity_id_field="shipment_id",
        entity_name_field="shipment_name",
        positive_label="Spoilage Risk",
        negative_label="Within Limits",
        critical_input_fields=("temperature_readings_c", "sensor_calibrated"),
        missing_flag_keys=(
            "temperature_readings_c",
            "valid_sensor_readings",
            "sensor_calibrated",
            "sensor_calibration_invalid",
        ),
    )


def build_cold_chain_evaluation_config() -> EvaluationConfig:
    return EvaluationConfig(
        default_required_output_keys=REQUIRED_REPORT_KEYS,
        deterministic_criteria_builder=build_cold_chain_criteria,
        min_evidence_refs=4,
    )


def build_cold_chain_optimization_hooks() -> DomainOptimizationHooks:
    return DomainOptimizationHooks(
        extract_compact_trace=_extract_compact_trace,
        diagnose_failures=_diagnose_failures,
        propose_next_version=_propose_next_version,
        decision_rule_threshold_keys=frozenset(
            {
                "peak_deviation_alone_can_trigger",
                "require_sensor_calibration",
                "require_zero_invalid_readings",
            }
        ),
    )
