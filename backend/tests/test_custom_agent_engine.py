"""Comprehensive unit tests for Stage 2E-1 Custom / Any-Domain engine.

Uses two structurally distinct declarative fixtures (neither registered as a domain package):
1. Library Inventory & Resource Management (numeric ratios, discrepancies, restocking rules).
2. Service-Request Prioritization (categorical enums, membership, boolean flags, suppression).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.custom_agent import (
    MAX_DATASET_BYTES,
    MAX_DATASET_COLUMNS,
    MAX_DATASET_ROWS,
    CapabilityStep,
    CustomSpecError,
    CustomSpecProfile,
    DeclarativeRule,
    FieldDefinition,
    ParameterDefinition,
    RatioDefinition,
    assign_dataset_splits,
    parse_and_validate_dataset,
    plan_capability_execution,
    run_custom_agent_case,
)
from app.models.schemas import AgentSpec


def _build_library_profile() -> CustomSpecProfile:
    return CustomSpecProfile(
        entity_id_field="book_id",
        entity_name_field="title",
        target_label_field="needs_restock_or_audit",
        positive_label="Restock / Audit",
        negative_label="Available",
        input_fields=[
            FieldDefinition(name="book_id", label="Book ID", field_type="string", required=True),
            FieldDefinition(name="title", label="Title", field_type="string", required=True),
            FieldDefinition(name="catalog_copies", label="Catalog Copies", field_type="integer", required=True, minimum=0),
            FieldDefinition(name="shelf_count", label="Shelf Count", field_type="integer", required=True, minimum=0),
            FieldDefinition(name="available_copies", label="Available Copies", field_type="integer", required=True, minimum=0),
            FieldDefinition(name="hold_requests", label="Hold Requests", field_type="integer", required=True, minimum=0),
            FieldDefinition(name="category", label="Category", field_type="enum", required=False, enum_values=["textbook", "reference", "fiction"]),
        ],
        output_fields=[
            FieldDefinition(name="needs_restock_or_audit", label="Needs Restock/Audit", field_type="boolean", required=True),
            FieldDefinition(name="inspection_priority", label="Priority", field_type="string", required=True),
        ],
        parameters=[
            ParameterDefinition(
                key="hold_ratio_threshold",
                label="Hold-to-Available Ratio",
                param_type="number",
                default=2.0,
                minimum=0.5,
                maximum=20.0,
            ),
            ParameterDefinition(
                key="discrepancy_threshold",
                label="Inventory Discrepancy Cutoff",
                param_type="integer",
                default=2,
                minimum=1,
                maximum=50,
            ),
            ParameterDefinition(
                key="flag_discrepancies",
                label="Flag Inventory Discrepancies",
                param_type="boolean",
                default=True,
            ),
        ],
        ratio_definitions=[
            RatioDefinition(
                name="hold_to_available_ratio",
                numerator="hold_requests",
                denominator="available_copies",
                operation="ratio",
                description="Pending holds per currently available copy.",
            ),
            RatioDefinition(
                name="inventory_delta",
                numerator="catalog_copies",
                denominator="shelf_count",
                operation="difference",
                description="Difference between catalog and physical shelf counts.",
            ),
        ],
        rules=[
            DeclarativeRule(
                rule_id="high_hold_pressure",
                description="Hold requests exceed configured ratio of available copies.",
                field="hold_to_available_ratio",
                operator="ratio_gte",
                compare_param="hold_ratio_threshold",
                effect="flag_positive",
                priority_label="high",
            ),
            DeclarativeRule(
                rule_id="inventory_mismatch",
                description="Catalog count exceeds shelf count beyond discrepancy threshold.",
                field="inventory_delta",
                operator="gte",
                compare_param="discrepancy_threshold",
                effect="flag_positive",
                priority_label="critical",
            ),
            DeclarativeRule(
                rule_id="reference_note",
                description="Reference collection item requires curator sign-off.",
                field="category",
                operator="eq",
                compare_value="reference",
                effect="add_finding",
            ),
        ],
        capabilities_plan=[
            # Intentionally declared out of execution order to test topological sorting
            CapabilityStep(step_id="report", order=6, capability_id="generate_structured_report", depends_on=["rubric"]),
            CapabilityStep(step_id="rubric", order=5, capability_id="evaluate_rubric", depends_on=["rules"], config={"min_evidence_refs": 2}),
            CapabilityStep(step_id="rules", order=4, capability_id="evaluate_declarative_rules", depends_on=["ratios", "uncertainty"]),
            CapabilityStep(step_id="ratios", order=3, capability_id="compute_numeric_ratios", depends_on=["schema"]),
            CapabilityStep(step_id="uncertainty", order=2, capability_id="check_missing_and_uncertainty", depends_on=["schema"]),
            CapabilityStep(step_id="schema", order=1, capability_id="validate_schema"),
        ],
        unsupported_requirements=["Live ILS/OPAC barcode database sync"],
        external_integration_disclosure="Live library system integration is unavailable; operates on uploaded snapshots or synthetic cases.",
        dataset_disclosure="Synthetic demonstration cases only.",
    )


def _build_service_request_profile() -> CustomSpecProfile:
    """Structurally different domain: categorical enums, booleans, membership, suppression."""
    return CustomSpecProfile(
        entity_id_field="ticket_id",
        entity_name_field="summary",
        target_label_field="escalate",
        positive_label="Escalate",
        negative_label="Standard Queue",
        input_fields=[
            FieldDefinition(name="ticket_id", label="Ticket ID", field_type="string", required=True),
            FieldDefinition(name="summary", label="Summary", field_type="string", required=True),
            FieldDefinition(name="tier", label="Customer Tier", field_type="enum", required=True, enum_values=["enterprise", "pro", "free"]),
            FieldDefinition(name="channel", label="Channel", field_type="enum", required=True, enum_values=["phone", "email", "chat"]),
            FieldDefinition(name="is_outage", label="Service Outage", field_type="boolean", required=True),
            FieldDefinition(name="owner_email", label="Assigned Owner", field_type="string", required=False),
        ],
        output_fields=[
            FieldDefinition(name="escalate", label="Escalate", field_type="boolean", required=True),
            FieldDefinition(name="inspection_priority", label="Priority", field_type="string", required=True),
        ],
        parameters=[
            ParameterDefinition(key="escalate_outages", label="Escalate Outages", param_type="boolean", default=True),
        ],
        rules=[
            DeclarativeRule(
                rule_id="vip_channel_escalation",
                description="Enterprise or pro ticket via high-urgency channel.",
                field="tier",
                operator="in",
                compare_value=["enterprise", "pro"],
                effect="flag_positive",
                priority_label="high",
            ),
            DeclarativeRule(
                rule_id="outage_flag",
                description="Confirmed outage triggers escalation.",
                field="is_outage",
                operator="eq",
                compare_param="escalate_outages",
                effect="flag_positive",
                priority_label="critical",
            ),
            DeclarativeRule(
                rule_id="missing_owner_uncertainty",
                description="No owner assigned yet; flag uncertainty for triage.",
                field="owner_email",
                operator="is_missing",
                effect="flag_uncertainty",
            ),
        ],
        capabilities_plan=[
            CapabilityStep(step_id="schema", order=1, capability_id="validate_schema"),
            CapabilityStep(step_id="uncertainty", order=2, capability_id="check_missing_and_uncertainty", depends_on=["schema"]),
            CapabilityStep(step_id="rules", order=3, capability_id="evaluate_declarative_rules", depends_on=["schema", "uncertainty"]),
            CapabilityStep(step_id="rubric", order=4, capability_id="evaluate_rubric", depends_on=["rules"]),
            CapabilityStep(step_id="report", order=5, capability_id="generate_structured_report", depends_on=["rubric"]),
        ],
    )


def test_library_inventory_end_to_end_and_parameter_override():
    profile = _build_library_profile()
    high_demand_book = {
        "book_id": "BK-101",
        "title": "Introduction to Algorithms",
        "catalog_copies": 10,
        "shelf_count": 7,
        "available_copies": 2,
        "hold_requests": 8,
        "category": "textbook",
    }

    res = run_custom_agent_case(profile=profile, case=high_demand_book)
    assert res["spec_mode"] == "custom_spec"
    assert res["execution_order"] == ["schema", "uncertainty", "ratios", "rules", "rubric", "report"]
    assert res["predicted_label"] is True
    assert res["uncertainty_flagged"] is False
    assert res["unsupported_claims_count"] == 0
    assert res["tool_outputs"]["ratios"]["metrics"]["hold_to_available_ratio"] == 4.0
    assert res["tool_outputs"]["ratios"]["metrics"]["inventory_delta"] == 3.0
    assert set(res["tool_outputs"]["rules"]["triggered_rules"]) == {"high_hold_pressure", "inventory_mismatch"}
    report = res["evidence_report"]
    assert report["entity_id"] == "BK-101"
    assert report["inspection_priority"] == "critical"
    assert "Live library system integration is unavailable" in report["regulatory_disclaimer"]
    assert len(report["evidence_references"]) >= 4

    # Normal healthy book -> clearly negative
    normal_book = {
        "book_id": "BK-102",
        "title": "Linear Algebra Done Right",
        "catalog_copies": 5,
        "shelf_count": 5,
        "available_copies": 4,
        "hold_requests": 1,
        "category": "textbook",
    }
    res_ok = run_custom_agent_case(profile=profile, case=normal_book)
    assert res_ok["predicted_label"] is False
    assert res_ok["uncertainty_flagged"] is False
    assert res_ok["evidence_report"]["risk_category"] == "within_configured_rules"

    # Parameter override shifts borderline hold ratio from flagged to clear
    borderline = {
        "book_id": "BK-103",
        "title": "Operating Systems",
        "catalog_copies": 4,
        "shelf_count": 4,
        "available_copies": 2,
        "hold_requests": 5,  # ratio = 2.5
        "category": "textbook",
    }
    assert run_custom_agent_case(profile=profile, case=borderline)["predicted_label"] is True
    assert (
        run_custom_agent_case(
            profile=profile,
            case=borderline,
            parameter_overrides={"hold_ratio_threshold": 3.0},
        )["predicted_label"]
        is False
    )


def test_library_missing_nan_inf_and_zero_denominator_flag_uncertainty():
    profile = _build_library_profile()

    # Zero denominator -> hold_to_available_ratio is None + uncertainty flagged (never silently safe!)
    zero_avail = {
        "book_id": "BK-201",
        "title": "Compiler Design",
        "catalog_copies": 3,
        "shelf_count": 3,
        "available_copies": 0,
        "hold_requests": 5,
    }
    res_zero = run_custom_agent_case(profile=profile, case=zero_avail)
    assert res_zero["tool_outputs"]["ratios"]["metrics"]["hold_to_available_ratio"] is None
    assert "zero_denominator_hold_to_available_ratio" in res_zero["missing_data_flags"]
    assert res_zero["uncertainty_flagged"] is True
    assert res_zero["evidence_report"]["risk_category"] == "indeterminate_needs_review"

    # Missing required field + NaN + Infinity never crash and never report clear
    malformed = {
        "book_id": "BK-202",
        "title": None,
        "catalog_copies": float("nan"),
        "shelf_count": float("inf"),
        "available_copies": 2,
        "hold_requests": 1,
    }
    res_bad = run_custom_agent_case(profile=profile, case=malformed)
    assert res_bad["uncertainty_flagged"] is True
    assert res_bad["evidence_report"]["risk_category"] == "indeterminate_needs_review"
    assert "title" in res_bad["missing_data_flags"]
    assert "invalid_catalog_copies" in res_bad["missing_data_flags"]
    assert "invalid_shelf_count" in res_bad["missing_data_flags"]
    # Output must be strictly JSON-serializable (no raw NaN/Inf)
    json.dumps(res_bad, allow_nan=False)


def test_service_request_prioritization_uses_same_generic_engine():
    profile = _build_service_request_profile()

    urgent_ticket = {
        "ticket_id": "SR-901",
        "summary": "Production API returning 503",
        "tier": "enterprise",
        "channel": "phone",
        "is_outage": True,
        "owner_email": "",
    }
    res = run_custom_agent_case(profile=profile, case=urgent_ticket)
    assert res["predicted_label"] is True
    assert res["evidence_report"]["inspection_priority"] == "critical"
    assert "vip_channel_escalation" in res["tool_outputs"]["rules"]["triggered_rules"]
    assert "outage_flag" in res["tool_outputs"]["rules"]["triggered_rules"]
    assert "missing_owner_uncertainty" in res["tool_outputs"]["rules"]["triggered_rules"]
    assert res["uncertainty_flagged"] is True

    routine_ticket = {
        "ticket_id": "SR-902",
        "summary": "Question about invoice PDF export",
        "tier": "free",
        "channel": "email",
        "is_outage": False,
        "owner_email": "support@example.org",
    }
    res_low = run_custom_agent_case(profile=profile, case=routine_ticket)
    assert res_low["predicted_label"] is False
    assert res_low["uncertainty_flagged"] is False
    assert res_low["evidence_report"]["risk_category"] == "within_configured_rules"


def test_schema_rejects_bad_operators_cycles_params_bools_and_non_finite():
    # Unsupported operator rejected
    with pytest.raises(ValidationError):
        DeclarativeRule(
            rule_id="bad_op",
            description="Attempt arbitrary eval",
            field="x",
            operator="eval",  # type: ignore[arg-type]
            compare_value=1,
        )

    # Boolean rejected for numeric parameter default and rule compare_value
    for bad_bool in (True, False):
        with pytest.raises(ValidationError, match="boolean"):
            ParameterDefinition(key="p_num", label="Numeric", param_type="number", default=bad_bool)
        with pytest.raises(ValidationError, match="integer"):
            ParameterDefinition(key="p_int", label="Integer", param_type="integer", default=bad_bool)
        with pytest.raises(ValidationError, match="boolean"):
            DeclarativeRule(
                rule_id="bad_bool_cmp",
                description="Bool compare",
                field="x",
                operator="gte",
                compare_value=bad_bool,
            )

    # NaN / Infinity rejected in parameter defaults, bounds, and rule compare values
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError, match="finite"):
            ParameterDefinition(key="p_nf", label="NF", param_type="number", default=non_finite)
        with pytest.raises(ValidationError, match="finite"):
            FieldDefinition(name="f_nf", label="NF", field_type="number", minimum=non_finite)
        with pytest.raises(ValidationError, match="finite"):
            DeclarativeRule(
                rule_id="bad_nf",
                description="NF",
                field="x",
                operator="gt",
                compare_value=non_finite,
            )

    # Boolean parameter override rejected at execution time
    profile = _build_library_profile()
    with pytest.raises(ValueError, match="boolean"):
        run_custom_agent_case(
            profile=profile,
            case={
                "book_id": "B1",
                "title": "T",
                "catalog_copies": 2,
                "shelf_count": 2,
                "available_copies": 2,
                "hold_requests": 1,
            },
            parameter_overrides={"hold_ratio_threshold": True},
        )

    # Unknown compare_param rejected
    with pytest.raises(ValidationError, match="unknown compare_param"):
        CustomSpecProfile.model_validate(
            {
                **profile.model_dump(),
                "rules": [
                    {
                        "rule_id": "orphan_param",
                        "description": "Unknown param ref",
                        "field": "hold_requests",
                        "operator": "gte",
                        "compare_param": "does_not_exist",
                    }
                ],
            }
        )

    # Cyclic depends_on rejected
    with pytest.raises(CustomSpecError, match="Cyclic"):
        plan_capability_execution(
            [
                CapabilityStep(step_id="a", order=1, capability_id="validate_schema", depends_on=["b"]),
                CapabilityStep(step_id="b", order=2, capability_id="evaluate_rubric", depends_on=["a"]),
            ]
        )

    # Unexpected extra field rejected
    with pytest.raises(ValidationError):
        FieldDefinition(name="f1", label="F1", field_type="string", unexpected="nope")  # type: ignore[call-arg]


def test_csv_and_json_datasets_preserve_invalid_rows_escape_display_and_fingerprint():
    profile = _build_library_profile()

    csv_payload = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "C1,BK-1,=CMD|' /C calc'!A0,5,5,2,6,true,tune\n"
        "C2,BK-2,Valid Book,4,4,3,1,false,validation\n"
        "C3,BK-3,Bad Row,not_a_num,4,2,1,false,\n"
    )
    res = parse_and_validate_dataset(raw_payload=csv_payload, source_format="csv", profile=profile)
    # Invalid row MUST be preserved (never silently dropped) and execution_ready MUST be False
    assert res.total_rows == 3
    assert res.valid_rows == 2
    assert res.invalid_rows == 1
    assert res.execution_ready is False
    assert res.raw_payload == csv_payload
    assert len(res.errors) >= 1
    assert any(e.case_id == "C3" and e.field == "catalog_copies" for e in res.errors)

    # Formula-injection neutralized ONLY in display_record; raw & normalized unmutated!
    row0 = res.rows[0]
    assert row0.raw_record["title"] == "=CMD|' /C calc'!A0"
    assert row0.normalized_record["title"] == "=CMD|' /C calc'!A0"
    assert row0.display_record["title"] == "'=CMD|' /C calc'!A0"

    # Valid JSON fingerprint determinism & sensitivity to order/label/split/value
    valid_cases = [
        {"case_id": "L1", "book_id": "B1", "title": "A", "catalog_copies": 5, "shelf_count": 3, "available_copies": 1, "hold_requests": 4, "needs_restock_or_audit": True, "split": "tune"},
        {"case_id": "L2", "book_id": "B2", "title": "B", "catalog_copies": 5, "shelf_count": 5, "available_copies": 4, "hold_requests": 0, "needs_restock_or_audit": False, "split": "tune"},
        {"case_id": "L3", "book_id": "B3", "title": "C", "catalog_copies": 4, "shelf_count": 4, "available_copies": 1, "hold_requests": 5, "needs_restock_or_audit": True, "split": "validation"},
        {"case_id": "L4", "book_id": "B4", "title": "D", "catalog_copies": 3, "shelf_count": 3, "available_copies": 3, "hold_requests": 0, "needs_restock_or_audit": False, "split": "validation"},
    ]
    r1 = parse_and_validate_dataset(raw_payload=json.dumps(valid_cases), source_format="json", profile=profile)
    r2 = parse_and_validate_dataset(raw_payload=json.dumps(valid_cases), source_format="json", profile=profile)
    assert r1.execution_ready is True
    assert r1.dataset_fingerprint == r2.dataset_fingerprint
    assert r1.split_strategy == "explicit_preserved"
    assert r1.split_counts == {"tune": 2, "validation": 2}

    # Reordering changes fingerprint (order-preserving)
    r_reordered = parse_and_validate_dataset(
        raw_payload=json.dumps(list(reversed(valid_cases))),
        source_format="json",
        profile=profile,
    )
    assert r_reordered.dataset_fingerprint != r1.dataset_fingerprint

    # Flipping label changes fingerprint
    flipped = [dict(c) for c in valid_cases]
    flipped[0]["needs_restock_or_audit"] = False
    r_flipped = parse_and_validate_dataset(raw_payload=json.dumps(flipped), source_format="json", profile=profile)
    assert r_flipped.dataset_fingerprint != r1.dataset_fingerprint

    # Non-finite JSON rejected cleanly
    with pytest.raises(ValueError, match="Non-finite"):
        parse_and_validate_dataset(
            raw_payload='[{"case_id":"X","book_id":"B1","title":"T","catalog_copies":NaN,"shelf_count":1,"available_copies":1,"hold_requests":0}]',
            source_format="json",
            profile=profile,
        )

    # Size, row, and column caps enforced
    with pytest.raises(ValueError, match="exceeds limit"):
        parse_and_validate_dataset(
            raw_payload="x" * (MAX_DATASET_BYTES + 10),
            source_format="json",
            profile=profile,
        )
    too_many_rows = [
        {"case_id": f"R{i}", "book_id": f"B{i}", "title": "T", "catalog_copies": 1, "shelf_count": 1, "available_copies": 1, "hold_requests": 0}
        for i in range(MAX_DATASET_ROWS + 1)
    ]
    with pytest.raises(ValueError, match="row count"):
        parse_and_validate_dataset(raw_payload=json.dumps(too_many_rows), source_format="json", profile=profile)
    header = ",".join(f"col_{i}" for i in range(MAX_DATASET_COLUMNS + 1))
    with pytest.raises(ValueError, match="column count"):
        parse_and_validate_dataset(raw_payload=f"{header}\n", source_format="csv", profile=profile)


def test_split_helper_determinism_and_honest_disclosure():
    profile = _build_library_profile()
    # < 4 rows -> discloses single_split_insufficient_rows
    small_cases = [
        {"case_id": f"S{i}", "book_id": f"B{i}", "title": "T", "catalog_copies": 2, "shelf_count": 2, "available_copies": 2, "hold_requests": 0}
        for i in range(3)
    ]
    r_small = parse_and_validate_dataset(raw_payload=json.dumps(small_cases), source_format="json", profile=profile)
    assert r_small.split_strategy == "single_split_insufficient_rows"
    assert r_small.split_counts == {"tune": 3, "validation": 0}
    assert "4 required" in r_small.split_disclosure

    # >= 4 unassigned rows -> deterministic index-order (explicitly non-stratified)
    eight_cases = [
        {"case_id": f"E{i}", "book_id": f"B{i}", "title": "T", "catalog_copies": 2, "shelf_count": 2, "available_copies": 2, "hold_requests": 0}
        for i in range(8)
    ]
    r_a = parse_and_validate_dataset(raw_payload=json.dumps(eight_cases), source_format="json", profile=profile)
    r_b = parse_and_validate_dataset(raw_payload=json.dumps(eight_cases), source_format="json", profile=profile)
    assert r_a.split_strategy == "deterministic_index_order"
    assert "non-stratified" in r_a.split_disclosure
    assert [r.split for r in r_a.rows] == [r.split for r in r_b.rows]
    assert r_a.split_counts["tune"] > 0 and r_a.split_counts["validation"] > 0

    # All explicitly pinned to 'tune' -> discloses empty validation split
    pinned = [dict(c, split="tune") for c in eight_cases]
    r_pin = parse_and_validate_dataset(raw_payload=json.dumps(pinned), source_format="json", profile=profile)
    rows_out, counts, strategy, disc = assign_dataset_splits(r_pin.rows)
    assert strategy == "explicit_single_split"
    assert counts == {"tune": 8, "validation": 0}
    assert "empty" in disc
    assert all(r.split == "tune" for r in rows_out)


def test_agentspec_backward_compatibility_and_custom_roundtrip():
    # Registered-domain AgentSpec defaults remain unchanged
    reg_spec = AgentSpec(
        agent_name="Urban Waterlogging Analysis Agent",
        domain="Urban Waterlogging Analysis",
        domain_id="urban_waterlogging",
        problem_statement="Analyze urban drainage bottlenecks.",
        objective="Identify bottlenecks.",
        instructions="Use deterministic tools.",
    )
    assert reg_spec.spec_mode == "registered_domain"
    assert reg_spec.custom_profile is None
    dumped = reg_spec.model_dump()
    assert dumped["spec_mode"] == "registered_domain"
    assert dumped["custom_profile"] is None

    # Custom AgentSpec round-trips cleanly
    profile = _build_library_profile()
    custom_spec = AgentSpec(
        agent_name="College Library Inventory Agent",
        domain="Library Inventory & Resource Management",
        problem_statement="Monitor book availability and recommend restocking.",
        objective="Flag high-hold unavailable books and inventory mismatches.",
        instructions="Execute generic declarative capabilities.",
        spec_mode="custom_spec",
        custom_profile=profile,
    )
    roundtripped = AgentSpec.model_validate(custom_spec.model_dump())
    assert roundtripped.spec_mode == "custom_spec"
    assert roundtripped.custom_profile is not None
    assert roundtripped.custom_profile.entity_id_field == "book_id"


def test_custom_agent_module_contains_zero_eval_exec_or_dynamic_imports():
    pkg_dir = Path(__file__).resolve().parent.parent / "app" / "custom_agent"
    forbidden = {"eval", "exec", "compile", "__import__"}
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden, (
                    f"Forbidden call '{node.func.id}' found in {py_file.name}:{node.lineno}"
                )


def _build_missing_value_contract_profile(
    *,
    uncertainty_rule_effect: str = "flag_uncertainty",
    include_hardness_rule: bool = True,
    include_entity_id_rule: bool = False,
) -> CustomSpecProfile:
    rules: list[DeclarativeRule] = [
        DeclarativeRule(
            rule_id="min_hardness",
            description="Hardness below 58 HRC requires review.",
            field="hardness_hrc",
            operator="lt",
            compare_param="min_hardness",
            effect="flag_positive",
        ),
    ]
    if include_hardness_rule:
        rules.append(
            DeclarativeRule(
                rule_id="missing_hardness",
                description="Missing hardness_hrc measurement requires manual review.",
                field="hardness_hrc",
                operator="is_missing",
                effect=uncertainty_rule_effect,  # type: ignore[arg-type]
            )
        )
    if include_entity_id_rule:
        rules.append(
            DeclarativeRule(
                rule_id="missing_part_id",
                description="Missing part_id.",
                field="part_id",
                operator="is_missing",
                effect="flag_uncertainty",
            )
        )
    return CustomSpecProfile(
        entity_id_field="part_id",
        target_label_field="requires_quality_review",
        positive_label="review_required",
        negative_label="clear",
        input_fields=[
            FieldDefinition(name="part_id", label="Part ID", field_type="string", required=True),
            FieldDefinition(
                name="hardness_hrc",
                label="Hardness (HRC)",
                field_type="number",
                required=True,
                minimum=0.0,
                maximum=100.0,
            ),
            FieldDefinition(
                name="grade",
                label="Grade",
                field_type="enum",
                required=True,
                enum_values=["A", "B"],
            ),
        ],
        output_fields=[
            FieldDefinition(name="requires_quality_review", label="Review", field_type="boolean", required=True),
        ],
        parameters=[
            ParameterDefinition(key="min_hardness", label="Min Hardness", param_type="number", default=58.0, minimum=0.0, maximum=100.0),
        ],
        rules=rules,
        capabilities_plan=[
            CapabilityStep(step_id="val", order=1, capability_id="validate_schema"),
            CapabilityStep(step_id="unc", order=2, capability_id="check_missing_and_uncertainty", depends_on=["val"]),
            CapabilityStep(step_id="eval", order=3, capability_id="evaluate_declarative_rules", depends_on=["unc"]),
            CapabilityStep(step_id="rep", order=4, capability_id="generate_structured_report", depends_on=["eval"]),
        ],
    )


def test_missing_value_contract_shared_helper_and_validation_cases():
    from app.custom_agent.schemas import uncertainty_handled_missing_fields

    # A. Explicit is_missing + flag_uncertainty allows absent, null, and empty string (keeps None!)
    profile = _build_missing_value_contract_profile(include_entity_id_rule=True)
    # entity_id_field MUST remain excluded even when referenced by an uncertainty rule
    assert uncertainty_handled_missing_fields(profile) == {"hardness_hrc"}

    json_rows = [
        {"case_id": "M1", "part_id": "P-1", "grade": "A", "requires_quality_review": True},  # absent
        {"case_id": "M2", "part_id": "P-2", "hardness_hrc": None, "grade": "A", "requires_quality_review": True},  # null
        {"case_id": "M3", "part_id": "P-3", "hardness_hrc": 61.0, "grade": "B", "requires_quality_review": False},  # valid
    ]
    res_json = parse_and_validate_dataset(raw_payload=json.dumps(json_rows), source_format="json", profile=profile)
    assert res_json.execution_ready is True
    assert res_json.invalid_rows == 0
    assert res_json.rows[0].normalized_record["hardness_hrc"] is None
    assert res_json.rows[1].normalized_record["hardness_hrc"] is None
    assert "hardness_hrc" in res_json.rows[0].missing_fields
    assert "hardness_hrc" in res_json.rows[1].missing_fields

    csv_payload = (
        "case_id,part_id,hardness_hrc,grade,requires_quality_review\n"
        "C1,P-10,,A,true\n"
        "C2,P-11,60.0,A,false\n"
    )
    res_csv = parse_and_validate_dataset(raw_payload=csv_payload, source_format="csv", profile=profile)
    assert res_csv.execution_ready is True
    assert res_csv.rows[0].normalized_record["hardness_hrc"] is None

    # Execution propagates uncertainty honestly — NEVER defaults missing measurement to 0 or clear
    exec_out = run_custom_agent_case(profile=profile, case=res_json.rows[1].normalized_record)
    assert exec_out["uncertainty_flagged"] is True
    assert exec_out["evidence_report"]["uncertainty_flagged"] is True
    assert exec_out["evidence_report"]["risk_category"] == "indeterminate_needs_review"
    assert "Indeterminate — Needs Review" in exec_out["evidence_report"]["summary"]
    assert any("hardness_hrc" in f for f in exec_out["evidence_report"]["findings"])
    assert "missing_hardness" in exec_out["tool_outputs"]["eval"]["triggered_rules"]
    assert "min_hardness" not in exec_out["tool_outputs"]["eval"]["triggered_rules"]

    # Ordinary determinate case remains normal clear
    clear_out = run_custom_agent_case(profile=profile, case=res_json.rows[2].normalized_record)
    assert clear_out["predicted_label"] is False
    assert clear_out["uncertainty_flagged"] is False

    # B. No qualifying uncertainty rule -> missing_required, execution_ready=False
    no_rule_profile = _build_missing_value_contract_profile(include_hardness_rule=False)
    assert uncertainty_handled_missing_fields(no_rule_profile) == set()
    res_no_rule = parse_and_validate_dataset(raw_payload=json.dumps([json_rows[1]]), source_format="json", profile=no_rule_profile)
    assert res_no_rule.execution_ready is False
    assert res_no_rule.errors[0].error_type == "missing_required"

    # C. is_missing with wrong effect (add_finding != flag_uncertainty) -> missing_required
    wrong_eff_profile = _build_missing_value_contract_profile(uncertainty_rule_effect="add_finding")
    assert uncertainty_handled_missing_fields(wrong_eff_profile) == set()
    res_wrong = parse_and_validate_dataset(raw_payload=json.dumps([json_rows[1]]), source_format="json", profile=wrong_eff_profile)
    assert res_wrong.execution_ready is False
    assert res_wrong.errors[0].error_type == "missing_required"

    # D. Malformed values on uncertainty-handled field MUST remain rejected
    malformed_json = [
        {"case_id": "X1", "part_id": "P-X1", "hardness_hrc": True, "grade": "A"},
        {"case_id": "X2", "part_id": "P-X2", "hardness_hrc": 150.0, "grade": "A"},
        {"case_id": "X3", "part_id": "P-X3", "hardness_hrc": 60.0, "grade": "Z"},
    ]
    res_bad = parse_and_validate_dataset(raw_payload=json.dumps(malformed_json), source_format="json", profile=profile)
    assert res_bad.execution_ready is False
    assert res_bad.invalid_rows == 3
    bad_csv = "case_id,part_id,hardness_hrc,grade\nX4,P-X4,abc,A\n"
    res_bad_csv = parse_and_validate_dataset(raw_payload=bad_csv, source_format="csv", profile=profile)
    assert res_bad_csv.execution_ready is False
    assert res_bad_csv.errors[0].error_type == "type_error"
    for non_fin in ("NaN", "Infinity"):
        with pytest.raises(ValueError, match="Non-finite"):
            parse_and_validate_dataset(
                raw_payload=f'[{{"case_id":"NF","part_id":"P","hardness_hrc":{non_fin},"grade":"A"}}]',
                source_format="json",
                profile=profile,
            )

    # E. Missing entity_id_field MUST remain rejected even with an uncertainty rule referencing it
    res_no_id = parse_and_validate_dataset(
        raw_payload=json.dumps([{"case_id": "E1", "hardness_hrc": 60.0, "grade": "A"}]),
        source_format="json",
        profile=profile,
    )
    assert res_no_id.execution_ready is False
    assert any(e.field == "part_id" and e.error_type == "missing_required" for e in res_no_id.errors)
