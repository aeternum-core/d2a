"""Six pure, deterministic, allowlisted generic capability primitives for custom agents.

NO eval(), NO exec(), NO dynamic imports, NO arbitrary code execution.
Missing, non-finite, or malformed inputs always produce explicit errors or
uncertainty flags rather than silently returning a safe/clear result.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from app.custom_agent.schemas import (
    CustomSpecProfile,
    DeclarativeRule,
    FieldDefinition,
)


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if isinstance(value, list) and len(value) == 0:
        return True
    return False


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _coerce_strict_value(value: Any, fdef: FieldDefinition) -> tuple[bool, Any, str | None]:
    """Validate one value strictly against FieldDefinition without hiding errors."""
    if _is_missing_value(value):
        return True, None, None

    if fdef.field_type == "number":
        if not _is_finite_number(value):
            return False, None, f"Field '{fdef.name}' must be a finite number, got {value!r}."
        num = float(value)
        if fdef.minimum is not None and num < fdef.minimum:
            return False, None, f"Field '{fdef.name}' ({num}) is below minimum {fdef.minimum}."
        if fdef.maximum is not None and num > fdef.maximum:
            return False, None, f"Field '{fdef.name}' ({num}) exceeds maximum {fdef.maximum}."
        return True, num, None

    if fdef.field_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, None, f"Field '{fdef.name}' must be an integer, got {value!r}."
        if fdef.minimum is not None and value < fdef.minimum:
            return False, None, f"Field '{fdef.name}' ({value}) is below minimum {fdef.minimum}."
        if fdef.maximum is not None and value > fdef.maximum:
            return False, None, f"Field '{fdef.name}' ({value}) exceeds maximum {fdef.maximum}."
        return True, value, None

    if fdef.field_type == "boolean":
        if not isinstance(value, bool):
            return False, None, f"Field '{fdef.name}' must be a boolean, got {value!r}."
        return True, value, None

    if fdef.field_type == "string":
        if not isinstance(value, str):
            return False, None, f"Field '{fdef.name}' must be a string, got {type(value).__name__}."
        return True, value.strip(), None

    if fdef.field_type == "enum":
        allowed = fdef.enum_values or []
        if isinstance(value, bool) or not any(type(a) is type(value) and a == value for a in allowed):
            return False, None, f"Field '{fdef.name}' value {value!r} not in allowed enum {allowed}."
        return True, value, None

    if fdef.field_type == "array":
        if not isinstance(value, list):
            return False, None, f"Field '{fdef.name}' must be a list, got {type(value).__name__}."
        return True, list(value), None

    return False, None, f"Unsupported field_type '{fdef.field_type}'."


# ============================================================================
# Capability 1: validate_schema
# ============================================================================

def cap_validate_schema(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameters: dict[str, Any],
    upstream: dict[str, Any],
    step_config: dict[str, Any],
) -> dict[str, Any]:
    """Validate input record against declared FieldDefinitions."""
    normalized: dict[str, Any] = {}
    errors: list[str] = []
    missing_fields: list[str] = []
    invalid_fields: list[str] = []

    for fdef in profile.input_fields:
        raw_val = case.get(fdef.name)
        if isinstance(raw_val, float) and not math.isfinite(raw_val):
            invalid_fields.append(fdef.name)
            errors.append(f"Field '{fdef.name}' contains non-finite numeric value ({raw_val}).")
            normalized[fdef.name] = str(raw_val)
            continue

        ok, coerced, err = _coerce_strict_value(raw_val, fdef)
        if not ok:
            invalid_fields.append(fdef.name)
            errors.append(err or f"Invalid value for '{fdef.name}'.")
            normalized[fdef.name] = raw_val
            continue

        normalized[fdef.name] = coerced
        if coerced is None and fdef.required:
            missing_fields.append(fdef.name)

    evidence = [
        f"Schema validation checked {len(profile.input_fields)} declared input field(s): "
        f"{len(errors)} type/bound error(s), {len(missing_fields)} missing required field(s)."
    ]
    return {
        "capability_id": "validate_schema",
        "schema_valid": len(errors) == 0,
        "normalized_input": normalized,
        "validation_errors": errors,
        "missing_required_fields": sorted(set(missing_fields)),
        "invalid_fields": sorted(set(invalid_fields)),
        "uncertainty_flagged": len(errors) > 0 or len(missing_fields) > 0,
        "evidence": evidence,
    }


# ============================================================================
# Capability 2: check_missing_and_uncertainty
# ============================================================================

def cap_check_missing_and_uncertainty(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameters: dict[str, Any],
    upstream: dict[str, Any],
    step_config: dict[str, Any],
) -> dict[str, Any]:
    """Identify missing required fields, malformed values, and uncertainty flags."""
    schema_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "validate_schema"),
        None,
    )
    normalized = schema_out.get("normalized_input", case) if schema_out else case
    missing = list(schema_out.get("missing_required_fields", [])) if schema_out else []
    invalid = list(schema_out.get("invalid_fields", [])) if schema_out else []

    if not schema_out:
        for fdef in profile.input_fields:
            val = normalized.get(fdef.name)
            if isinstance(val, float) and not math.isfinite(val):
                invalid.append(fdef.name)
            elif fdef.required and _is_missing_value(val):
                missing.append(fdef.name)

    flags = sorted(set(missing + [f"invalid_{name}" for name in invalid]))
    uncertainty = bool(flags)
    evidence = (
        [f"Uncertainty flagged due to missing/invalid field(s): {', '.join(flags)}."]
        if uncertainty
        else ["All required input fields are present and valid."]
    )
    return {
        "capability_id": "check_missing_and_uncertainty",
        "missing_data_flags": flags,
        "missing_required_fields": sorted(set(missing)),
        "invalid_fields": sorted(set(invalid)),
        "uncertainty_flagged": uncertainty,
        "evidence": evidence,
    }


# ============================================================================
# Capability 3: compute_numeric_ratios
# ============================================================================

def cap_compute_numeric_ratios(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameters: dict[str, Any],
    upstream: dict[str, Any],
    step_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute declarative ratios and differences safely (zero-denominator -> None)."""
    schema_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "validate_schema"),
        None,
    )
    src = schema_out.get("normalized_input", case) if schema_out else case

    computed: dict[str, float | None] = {}
    flags: list[str] = []
    evidence: list[str] = []

    for rdef in profile.ratio_definitions:
        num = src.get(rdef.numerator)
        den = src.get(rdef.denominator)

        if not _is_finite_number(num) or not _is_finite_number(den):
            computed[rdef.name] = None
            flags.append(f"ratio_unavailable_{rdef.name}")
            evidence.append(
                f"Metric '{rdef.name}' unavailable due to missing/non-numeric operand(s) "
                f"({rdef.numerator}={num!r}, {rdef.denominator}={den!r})."
            )
            continue

        num_f = float(num)
        den_f = float(den)
        if rdef.operation == "difference":
            val = round(num_f - den_f, 4)
            computed[rdef.name] = val
            evidence.append(f"Computed {rdef.name} = {num_f} - {den_f} = {val}.")
        else:
            if den_f == 0.0:
                computed[rdef.name] = None
                flags.append(f"zero_denominator_{rdef.name}")
                evidence.append(
                    f"Metric '{rdef.name}' indeterminate because denominator '{rdef.denominator}' is 0."
                )
            else:
                val = round(num_f / den_f, 4)
                computed[rdef.name] = val
                evidence.append(f"Computed {rdef.name} = {num_f} / {den_f} = {val}.")

    return {
        "capability_id": "compute_numeric_ratios",
        "metrics": computed,
        "missing_data_flags": sorted(set(flags)),
        "uncertainty_flagged": bool(flags),
        "evidence": evidence or ["No numeric ratio definitions declared."],
    }


# ============================================================================
# Capability 4: evaluate_declarative_rules (explicit operator dispatch table)
# ============================================================================

def _op_gt(lhs: Any, rhs: Any) -> bool | None:
    if not (_is_finite_number(lhs) and _is_finite_number(rhs)):
        return None
    return float(lhs) > float(rhs)


def _op_gte(lhs: Any, rhs: Any) -> bool | None:
    if not (_is_finite_number(lhs) and _is_finite_number(rhs)):
        return None
    return float(lhs) >= float(rhs)


def _op_lt(lhs: Any, rhs: Any) -> bool | None:
    if not (_is_finite_number(lhs) and _is_finite_number(rhs)):
        return None
    return float(lhs) < float(rhs)


def _op_lte(lhs: Any, rhs: Any) -> bool | None:
    if not (_is_finite_number(lhs) and _is_finite_number(rhs)):
        return None
    return float(lhs) <= float(rhs)


def _op_eq(lhs: Any, rhs: Any) -> bool | None:
    if lhs is None or rhs is None:
        return None
    if isinstance(lhs, bool) != isinstance(rhs, bool):
        return False
    if _is_finite_number(lhs) and _is_finite_number(rhs):
        return float(lhs) == float(rhs)
    return lhs == rhs


def _op_ne(lhs: Any, rhs: Any) -> bool | None:
    res = _op_eq(lhs, rhs)
    return None if res is None else (not res)


def _op_in(lhs: Any, rhs: Any) -> bool | None:
    if lhs is None or not isinstance(rhs, list):
        return None
    return any(type(item) is type(lhs) and item == lhs for item in rhs)


def _op_is_missing(lhs: Any, _rhs: Any) -> bool:
    return _is_missing_value(lhs)


OPERATOR_DISPATCH: dict[str, Callable[[Any, Any], bool | None]] = {
    "gt": _op_gt,
    "gte": _op_gte,
    "lt": _op_lt,
    "lte": _op_lte,
    "eq": _op_eq,
    "ne": _op_ne,
    "in": _op_in,
    "is_missing": _op_is_missing,
    "ratio_gte": _op_gte,
    "ratio_lte": _op_lte,
}


def _resolve_rhs(rule: DeclarativeRule, values: dict[str, Any], parameters: dict[str, Any]) -> Any:
    if rule.compare_param is not None:
        return parameters.get(rule.compare_param)
    if rule.compare_field is not None:
        return values.get(rule.compare_field)
    return rule.compare_value


def cap_evaluate_declarative_rules(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameters: dict[str, Any],
    upstream: dict[str, Any],
    step_config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate allowlisted declarative rules safely with zero eval()/exec()."""
    schema_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "validate_schema"),
        None,
    )
    ratio_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "compute_numeric_ratios"),
        None,
    )
    unc_out = next(
        (
            v
            for v in upstream.values()
            if isinstance(v, dict) and v.get("capability_id") == "check_missing_and_uncertainty"
        ),
        None,
    )

    values: dict[str, Any] = dict(schema_out.get("normalized_input", case) if schema_out else case)
    if ratio_out:
        values.update(ratio_out.get("metrics", {}))

    triggered_rules: list[str] = []
    findings: list[str] = []
    evidence: list[str] = []
    missing_flags: list[str] = list(unc_out.get("missing_data_flags", []) if unc_out else [])
    if ratio_out:
        missing_flags.extend(ratio_out.get("missing_data_flags", []))

    uncertainty = bool(missing_flags) or bool(schema_out and not schema_out.get("schema_valid", True))
    predicted_positive = False
    suppressed = False
    highest_priority = "low"
    priority_rank = {"low": 1, "medium": 2, "high": 3, "critical": 4}

    for rule in profile.rules:
        op_fn = OPERATOR_DISPATCH.get(rule.operator)
        if op_fn is None:
            uncertainty = True
            missing_flags.append(f"unsupported_operator_{rule.rule_id}")
            evidence.append(f"Rule '{rule.rule_id}' skipped: unsupported operator '{rule.operator}'.")
            continue

        lhs = values.get(rule.field)
        rhs = _resolve_rhs(rule, values, parameters)
        outcome = op_fn(lhs, rhs)

        if outcome is None:
            # Missing or non-numeric operand — flag uncertainty instead of guessing safe
            uncertainty = True
            missing_flags.append(f"rule_indeterminate_{rule.rule_id}")
            evidence.append(
                f"Rule '{rule.rule_id}' indeterminate ({rule.field}={lhs!r} {rule.operator} {rhs!r})."
            )
            continue

        if outcome:
            triggered_rules.append(rule.rule_id)
            evidence.append(
                f"Rule '{rule.rule_id}' triggered ({rule.field}={lhs!r} {rule.operator} {rhs!r}): {rule.description}"
            )
            if rule.effect == "flag_positive":
                predicted_positive = True
                findings.append(rule.description)
                if priority_rank.get(rule.priority_label.lower(), 2) > priority_rank.get(highest_priority, 1):
                    highest_priority = rule.priority_label.lower()
            elif rule.effect == "flag_uncertainty":
                uncertainty = True
                missing_flags.append(f"uncertainty_rule_{rule.rule_id}")
                findings.append(rule.description)
            elif rule.effect == "add_finding":
                findings.append(rule.description)
            elif rule.effect == "suppress_if_missing":
                suppressed = True

    if suppressed and predicted_positive:
        predicted_positive = False
        triggered_rules.append("suppressed_by_missing_evidence_rule")
        findings.append("Positive flag suppressed because required evidence is missing; manual review required.")
        uncertainty = True

    if uncertainty and not predicted_positive:
        risk_category = "indeterminate_needs_review"
        priority = "medium_review"
        confidence = 0.35
    elif predicted_positive:
        risk_category = f"flagged_{highest_priority}"
        priority = highest_priority
        confidence = 0.65 if uncertainty else 0.85
    else:
        risk_category = "within_configured_rules"
        priority = "low"
        confidence = 0.85

    return {
        "capability_id": "evaluate_declarative_rules",
        "predicted_label": predicted_positive,
        "risk_category": risk_category,
        "inspection_priority": priority,
        "confidence": confidence,
        "triggered_rules": triggered_rules,
        "findings": findings,
        "uncertainty_flagged": uncertainty,
        "missing_data_flags": sorted(set(missing_flags)),
        "evidence": evidence or ["No declarative rules configured; marking indeterminate." if not profile.rules else "Evaluated rules with no triggers."],
    }


# ============================================================================
# Capability 5: evaluate_rubric
# ============================================================================

def cap_evaluate_rubric(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameters: dict[str, Any],
    upstream: dict[str, Any],
    step_config: dict[str, Any],
) -> dict[str, Any]:
    """Check structured evidence completeness and unsupported-claim hygiene."""
    min_refs = int(step_config.get("min_evidence_refs", 1))
    all_evidence: list[str] = []
    for out in upstream.values():
        if isinstance(out, dict):
            ev = out.get("evidence", [])
            if isinstance(ev, list):
                all_evidence.extend(str(item) for item in ev)

    rule_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "evaluate_declarative_rules"),
        None,
    )
    predicted = bool(rule_out.get("predicted_label", False)) if rule_out else False
    triggered = rule_out.get("triggered_rules", []) if rule_out else []

    unsupported_claims: list[str] = []
    if predicted and not triggered:
        unsupported_claims.append("Positive classification asserted without any triggered rule evidence.")
    if predicted and len(all_evidence) < min_refs:
        unsupported_claims.append(
            f"Positive classification supported by {len(all_evidence)} evidence item(s) (< required {min_refs})."
        )

    rubric_passed = len(all_evidence) >= min_refs and not unsupported_claims
    return {
        "capability_id": "evaluate_rubric",
        "rubric_passed": rubric_passed,
        "evidence_count": len(all_evidence),
        "min_evidence_refs": min_refs,
        "unsupported_claims": unsupported_claims,
        "evidence": [
            f"Rubric check: {len(all_evidence)} evidence item(s) collected, "
            f"{len(unsupported_claims)} unsupported claim(s)."
        ],
    }


# ============================================================================
# Capability 6: generate_structured_report
# ============================================================================

def cap_generate_structured_report(
    *,
    profile: CustomSpecProfile,
    case: dict[str, Any],
    parameters: dict[str, Any],
    upstream: dict[str, Any],
    step_config: dict[str, Any],
) -> dict[str, Any]:
    """Assemble uniform evidence report compatible with D2A traces and UI."""
    schema_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "validate_schema"),
        None,
    )
    rule_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "evaluate_declarative_rules"),
        None,
    )
    rubric_out = next(
        (v for v in upstream.values() if isinstance(v, dict) and v.get("capability_id") == "evaluate_rubric"),
        None,
    )
    unc_out = next(
        (
            v
            for v in upstream.values()
            if isinstance(v, dict) and v.get("capability_id") == "check_missing_and_uncertainty"
        ),
        None,
    )

    normalized = schema_out.get("normalized_input", case) if schema_out else case
    entity_id = str(normalized.get(profile.entity_id_field) or case.get(profile.entity_id_field) or "unknown")
    entity_name = (
        str(normalized.get(profile.entity_name_field) or entity_id)
        if profile.entity_name_field
        else entity_id
    )

    predicted = bool(rule_out.get("predicted_label", False)) if rule_out else False
    missing_flags = sorted(
        set(unc_out.get("missing_data_flags", []) if unc_out else [])
        | set(rule_out.get("missing_data_flags", []) if rule_out else [])
    )
    uncertainty = bool(
        (rule_out.get("uncertainty_flagged", False) if rule_out else True)
        or (unc_out.get("uncertainty_flagged", False) if unc_out else False)
        or missing_flags
    )

    # Never report clear/safe when rules were absent or inputs were missing/invalid
    if rule_out is None:
        risk_category = "indeterminate_needs_review"
        uncertainty = True
    else:
        risk_category = str(rule_out.get("risk_category", "indeterminate_needs_review"))

    priority = str(rule_out.get("inspection_priority", "medium_review")) if rule_out else "medium_review"
    confidence = float(rule_out.get("confidence", 0.35)) if rule_out else 0.35
    findings = list(rule_out.get("findings", [])) if rule_out else ["No rule evaluation step executed."]
    unsupported = list(rubric_out.get("unsupported_claims", [])) if rubric_out else []

    evidence_refs: list[dict[str, str]] = []
    ref_idx = 1
    for step_id, out in upstream.items():
        if not isinstance(out, dict):
            continue
        cap_id = str(out.get("capability_id", step_id))
        for stmt in out.get("evidence", []):
            evidence_refs.append(
                {
                    "ref_id": f"EV-{ref_idx}",
                    "source_tool": f"{step_id}:{cap_id}",
                    "statement": str(stmt),
                }
            )
            ref_idx += 1

    limitations: list[str] = []
    if profile.external_integration_disclosure:
        limitations.append(profile.external_integration_disclosure)
    if profile.unsupported_requirements:
        limitations.extend(f"Unsupported requirement: {r}" for r in profile.unsupported_requirements)
    if uncertainty:
        limitations.append("Missing, malformed, or indeterminate data prevents a definitive clear assessment.")

    alternatives = (
        ["Data entry lag or unrecorded operational changes could explain the observed pattern."]
        if predicted
        else (
            ["Manual review required before confirming status because inputs are incomplete."]
            if uncertainty
            else ["Conditions outside the declared input fields are not captured by this declarative agent."]
        )
    )

    actions = (
        [f"Prioritize {entity_name} ({entity_id}) for review (priority={priority})."]
        if predicted
        else (
            [f"Verify missing/invalid data for {entity_name} ({entity_id}) before clearing."]
            if uncertainty
            else [f"No action triggered for {entity_name} ({entity_id}) under configured rules."]
        )
    )

    status_text = (
        profile.positive_label
        if predicted
        else ("Indeterminate — Needs Review" if uncertainty else profile.negative_label)
    )
    summary = (
        f"{entity_name} ({entity_id}): {status_text} ({risk_category}). "
        f"Confidence={confidence:.2f}; priority={priority}; {len(evidence_refs)} evidence reference(s)."
    )

    return {
        "capability_id": "generate_structured_report",
        "entity_id": entity_id,
        "entity_name": entity_name,
        profile.target_label_field: predicted,
        "is_flagged": predicted,
        "risk_category": risk_category,
        "inspection_priority": priority,
        "confidence": confidence,
        "summary": summary,
        "findings": findings or ["No rules triggered."],
        "evidence_references": evidence_refs,
        "alternative_hypotheses": alternatives,
        "limitations": limitations,
        "recommended_actions": actions,
        "missing_data_flags": missing_flags,
        "uncertainty_flagged": uncertainty,
        "unsupported_claims": unsupported,
        "regulatory_disclaimer": profile.external_integration_disclosure or profile.dataset_disclosure,
        "schema_version": profile.schema_version,
    }


CAPABILITY_DISPATCH: dict[str, Callable[..., dict[str, Any]]] = {
    "validate_schema": cap_validate_schema,
    "check_missing_and_uncertainty": cap_check_missing_and_uncertainty,
    "compute_numeric_ratios": cap_compute_numeric_ratios,
    "evaluate_declarative_rules": cap_evaluate_declarative_rules,
    "evaluate_rubric": cap_evaluate_rubric,
    "generate_structured_report": cap_generate_structured_report,
}
