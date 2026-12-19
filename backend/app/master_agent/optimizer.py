"""Master Agent Optimizer: failure diagnosis, feedback interpretation, V2 proposal, and diffing."""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, Field

from app.master_agent.prompts import (
    FAILURE_DIAGNOSIS_SYSTEM_PROMPT,
    PROPOSE_V2_SYSTEM_PROMPT,
)
from app.master_agent.tools_registry import validate_tool_selection
from app.models.schemas import (
    AgentSpec,
    ConfigDiffEntry,
    FailureDiagnosis,
    ThresholdConfig,
)
from app.services.llm_gateway.types import TaskProfile
from app.services.llm_service import LLMService


class ProposedV2Changes(BaseModel):
    thresholds: ThresholdConfig
    decision_rules: list[str] = Field(default_factory=list)
    additional_constraints: list[str] = Field(default_factory=list)
    instructions_addendum: str = ""
    change_summary: str
    field_rationales: dict[str, str] = Field(default_factory=dict)
    no_change_justified: bool = False


def _deterministic_diagnose_failures(
    *,
    v1_spec: AgentSpec,
    v1_metrics: dict[str, Any],
    v1_traces: list[dict[str, Any]],
    feedback_text: str,
) -> FailureDiagnosis:
    fp_traces = [t for t in v1_traces if t.get("outcome") == "FP"]
    fn_traces = [t for t in v1_traces if t.get("outcome") == "FN"]
    missing_ev_traces = [t for t in v1_traces if t.get("has_missing_evidence")]

    fp_ids = [t["case_id"] for t in fp_traces]
    fn_ids = [t["case_id"] for t in fn_traces]
    missing_ids = [t["case_id"] for t in missing_ev_traces]

    # Analyze exact rules that caused FPs / FNs
    fp_reasons: list[str] = []
    for t in fp_traces:
        bn = (t.get("tool_outputs") or {}).get("identify_waterlogging_bottlenecks", {})
        culv = (t.get("tool_outputs") or {}).get("check_culvert_capacity", {})
        rules = bn.get("triggered_rules", [])
        dcr = culv.get("demand_to_capacity_ratio")
        conn = culv.get("drainage_connected")
        fp_reasons.append(
            f"{t['case_id']} ({t.get('location_id')}): triggered={rules}, DCR={dcr}, drainage_connected={conn}"
        )

    fn_reasons: list[str] = []
    for t in fn_traces:
        bn = (t.get("tool_outputs") or {}).get("identify_waterlogging_bottlenecks", {})
        culv = (t.get("tool_outputs") or {}).get("check_culvert_capacity", {})
        fn_reasons.append(
            f"{t['case_id']} ({t.get('location_id')}): DCR={culv.get('demand_to_capacity_ratio')}, "
            f"drainage_connected={culv.get('drainage_connected')}, rules={bn.get('triggered_rules', [])}"
        )

    failed_criteria: list[dict[str, Any]] = []
    for item in v1_metrics.get("criterion_breakdown", []):
        if item.get("failed", 0) > 0:
            failed_criteria.append(
                {
                    "name": item["name"],
                    "failed": item["failed"],
                    "total": item["total"],
                    "pass_rate": item.get("pass_rate"),
                }
            )

    root_causes: list[str] = []
    cfg = v1_spec.thresholds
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


def diagnose_failures(
    *,
    v1_spec: AgentSpec,
    v1_metrics: dict[str, Any],
    v1_traces: list[dict[str, Any]],
    feedback_text: str,
    llm_service: LLMService | None = None,
) -> tuple[FailureDiagnosis, str, str, dict[str, Any]]:
    """Diagnose execution failures from real traces and user feedback."""
    service = llm_service or LLMService()
    compact_traces = [
        {
            "case_id": t.get("case_id"),
            "location_id": t.get("location_id"),
            "ground_truth": t.get("ground_truth"),
            "predicted_label": t.get("predicted_label"),
            "outcome": t.get("outcome"),
            "missing_data_flags": t.get("missing_data_flags"),
            "triggered_rules": (t.get("tool_outputs") or {})
            .get("identify_waterlogging_bottlenecks", {})
            .get("triggered_rules", []),
            "dcr": (t.get("tool_outputs") or {})
            .get("check_culvert_capacity", {})
            .get("demand_to_capacity_ratio"),
            "drainage_connected": (t.get("tool_outputs") or {})
            .get("check_culvert_capacity", {})
            .get("drainage_connected"),
            "failed_criteria": [
                cr["name"] for cr in t.get("criterion_results", []) if cr.get("applicable") and not cr.get("passed")
            ],
        }
        for t in v1_traces
    ]

    result = service.generate_structured(
        system_prompt=FAILURE_DIAGNOSIS_SYSTEM_PROMPT,
        user_prompt=(
            f"Source AgentSpec thresholds:\n{v1_spec.thresholds.model_dump_json(indent=2)}\n\n"
            f"Source metrics:\n{v1_metrics}\n\n"
            f"Execution traces:\n{compact_traces}\n\n"
            f"User feedback:\n{feedback_text}"
        ),
        response_model=FailureDiagnosis,
        task_profile=TaskProfile.REASONING_HEAVY,
        task_type="feedback_interpretation",
    )
    prov = result.to_provenance().to_dict()
    if result.data is not None:
        return result.data, result.execution_mode, result.provider_notice, prov

    return (
        _deterministic_diagnose_failures(
            v1_spec=v1_spec,
            v1_metrics=v1_metrics,
            v1_traces=v1_traces,
            feedback_text=feedback_text,
        ),
        result.execution_mode,
        result.provider_notice,
        prov,
    )


def _deterministic_propose_v2(
    *,
    v1_spec: AgentSpec,
    diagnosis: FailureDiagnosis,
    feedback_text: str,
) -> ProposedV2Changes:
    new_cfg = copy.deepcopy(v1_spec.thresholds)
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
                    v1_spec.thresholds.bottleneck_dcr_threshold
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

    # Ensure meaningful rules update when changes occurred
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
        return ProposedV2Changes(
            thresholds=new_cfg,
            decision_rules=v1_spec.decision_rules,
            additional_constraints=[],
            instructions_addendum="",
            change_summary=(
                "No parameter modifications were strictly justified relative to the current version "
                "based on the observed traces and supplied feedback."
            ),
            field_rationales={},
            no_change_justified=True,
        )

    summary_parts = [f"{k}: {v}" for k, v in rationales.items()]
    return ProposedV2Changes(
        thresholds=new_cfg,
        decision_rules=new_rules,
        additional_constraints=additional_constraints,
        instructions_addendum=(
            "Optimization update: " + "; ".join(summary_parts)
        ),
        change_summary=" | ".join(summary_parts),
        field_rationales=rationales,
        no_change_justified=False,
    )


def compute_config_diff(
    v1_spec: AgentSpec,
    v2_spec: AgentSpec,
    rationales: dict[str, str] | None = None,
) -> list[ConfigDiffEntry]:
    """Build structured field-by-field diff entries between AgentSpec V1 and V2."""
    notes = rationales or {}
    diffs: list[ConfigDiffEntry] = []

    t1 = v1_spec.thresholds.model_dump()
    t2 = v2_spec.thresholds.model_dump()
    decision_rule_keys = {
        "require_drainage_connectivity",
        "rainfall_alone_can_trigger",
        "require_missing_data_flag",
        "require_elevation_confirmation",
    }

    for key in t1:
        if t1[key] != t2[key]:
            path = f"thresholds.{key}"
            category = "decision_rule" if key in decision_rule_keys else "threshold"
            diffs.append(
                ConfigDiffEntry(
                    field_path=path,
                    category=category,
                    v1_value=t1[key],
                    v2_value=t2[key],
                    rationale=notes.get(path, f"Updated {key} during optimization."),
                )
            )

    if v1_spec.selected_tools != v2_spec.selected_tools:
        diffs.append(
            ConfigDiffEntry(
                field_path="selected_tools",
                category="tool",
                v1_value=v1_spec.selected_tools,
                v2_value=v2_spec.selected_tools,
                rationale=notes.get("selected_tools", "Adjusted allowlisted tool selection."),
            )
        )

    if v1_spec.decision_rules != v2_spec.decision_rules:
        diffs.append(
            ConfigDiffEntry(
                field_path="decision_rules",
                category="decision_rule",
                v1_value=v1_spec.decision_rules,
                v2_value=v2_spec.decision_rules,
                rationale="Updated declarative decision policy to match optimized thresholds.",
            )
        )

    if v1_spec.constraints != v2_spec.constraints:
        diffs.append(
            ConfigDiffEntry(
                field_path="constraints",
                category="constraint",
                v1_value=v1_spec.constraints,
                v2_value=v2_spec.constraints,
                rationale="Added domain safety constraints from failure diagnosis.",
            )
        )

    if v1_spec.instructions != v2_spec.instructions:
        diffs.append(
            ConfigDiffEntry(
                field_path="instructions",
                category="instruction",
                v1_value=v1_spec.instructions,
                v2_value=v2_spec.instructions,
                rationale="Documented optimization rules inside agent instructions.",
            )
        )

    return diffs


def propose_agent_v2(
    *,
    v1_spec: AgentSpec,
    next_version_number: int,
    diagnosis: FailureDiagnosis,
    feedback_text: str,
    llm_service: LLMService | None = None,
) -> tuple[AgentSpec, list[ConfigDiffEntry], str, bool, str, str, dict[str, Any]]:
    """Generate a new versioned AgentSpec without mutating V1."""
    service = llm_service or LLMService()
    result = service.generate_structured(
        system_prompt=PROPOSE_V2_SYSTEM_PROMPT,
        user_prompt=(
            f"Current AgentSpec (v{next_version_number - 1}):\n{v1_spec.model_dump_json(indent=2)}\n\n"
            f"Failure Diagnosis:\n{diagnosis.model_dump_json(indent=2)}\n\n"
            f"User feedback:\n{feedback_text}"
        ),
        response_model=ProposedV2Changes,
        task_profile=TaskProfile.REASONING_HEAVY,
        task_type="agent_optimization",
    )
    prov = result.to_provenance().to_dict()

    proposal: ProposedV2Changes
    if result.data is not None:
        proposal = result.data
    else:
        proposal = _deterministic_propose_v2(
            v1_spec=v1_spec,
            diagnosis=diagnosis,
            feedback_text=feedback_text,
        )

    v2_spec = v1_spec.model_copy(deep=True)
    v2_spec.version_label = f"v{next_version_number}"
    v2_spec.selected_tools = validate_tool_selection(v2_spec.selected_tools)
    v2_spec.thresholds = proposal.thresholds
    if proposal.decision_rules:
        v2_spec.decision_rules = proposal.decision_rules
    for constraint in proposal.additional_constraints:
        if constraint not in v2_spec.constraints:
            v2_spec.constraints.append(constraint)
    if proposal.instructions_addendum:
        v2_spec.instructions = f"{v2_spec.instructions}\n\n{proposal.instructions_addendum}"

    diffs = compute_config_diff(v1_spec, v2_spec, proposal.field_rationales)
    return (
        v2_spec,
        diffs,
        proposal.change_summary,
        proposal.no_change_justified,
        result.execution_mode,
        result.provider_notice,
        prov,
    )
