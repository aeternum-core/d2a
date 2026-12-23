"""Offline Stage 2E-2 API integration tests for Custom / Any-Domain MVP.

Tests the complete Library Inventory & Resource Management lifecycle:
  draft-spec -> validate-dataset & generate-dataset -> build -> run ->
  blind tune-only optimize -> compare -> approve

All LLM interactions are mocked/offline; zero live provider calls or Supabase writes.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from app.master_agent.optimizer import ProposedV2Changes
from app.models.schemas import FailureDiagnosis
from app.routers.custom_agents import DraftSpecLLMOutput, GeneratedCasesLLMOutput
from app.services.llm_service import LLMInvocationError
from app.services.metrics_service import evaluate_overfitting_signal


def _library_draft_output() -> DraftSpecLLMOutput:
    return DraftSpecLLMOutput(
        agent_name="College Library Inventory Agent",
        domain="Library Inventory & Resource Management",
        problem_statement="Monitor book availability, hold demand, inventory discrepancies, and restock priorities.",
        objective="Flag books requiring restocking or physical inventory audit.",
        objectives=["Detect high hold-to-available pressure", "Spot catalog vs shelf count discrepancies"],
        decision_rules_summary=[
            "Flag when hold_requests / available_copies >= hold_ratio_threshold.",
            "Flag when catalog_copies - shelf_count >= discrepancy_threshold.",
        ],
        constraints=["Use allowlisted declarative capabilities only."],
        custom_profile={
            "entity_id_field": "book_id",
            "entity_name_field": "title",
            "target_label_field": "needs_restock_or_audit",
            "positive_label": "Restock / Audit",
            "negative_label": "Available",
            "input_fields": [
                {"name": "book_id", "label": "Book ID", "field_type": "string", "required": True},
                {"name": "title", "label": "Title", "field_type": "string", "required": True},
                {"name": "catalog_copies", "label": "Catalog Copies", "field_type": "integer", "required": True, "minimum": 0},
                {"name": "shelf_count", "label": "Shelf Count", "field_type": "integer", "required": True, "minimum": 0},
                {"name": "available_copies", "label": "Available Copies", "field_type": "integer", "required": True, "minimum": 0},
                {"name": "hold_requests", "label": "Hold Requests", "field_type": "integer", "required": True, "minimum": 0},
            ],
            "output_fields": [
                {"name": "needs_restock_or_audit", "label": "Needs Restock/Audit", "field_type": "boolean", "required": True},
                {"name": "inspection_priority", "label": "Priority", "field_type": "string", "required": True},
            ],
            "parameters": [
                {"key": "hold_ratio_threshold", "label": "Hold Ratio", "param_type": "number", "default": 1.0, "minimum": 0.5, "maximum": 20.0},
                {"key": "discrepancy_threshold", "label": "Discrepancy Cutoff", "param_type": "integer", "default": 2, "minimum": 1, "maximum": 50},
            ],
            "ratio_definitions": [
                {"name": "hold_to_available_ratio", "numerator": "hold_requests", "denominator": "available_copies", "operation": "ratio"},
                {"name": "inventory_delta", "numerator": "catalog_copies", "denominator": "shelf_count", "operation": "difference"},
            ],
            "rules": [
                {"rule_id": "high_hold", "description": "Hold ratio exceeded.", "field": "hold_to_available_ratio", "operator": "ratio_gte", "compare_param": "hold_ratio_threshold", "effect": "flag_positive", "priority_label": "high"},
                {"rule_id": "mismatch", "description": "Inventory discrepancy exceeded.", "field": "inventory_delta", "operator": "gte", "compare_param": "discrepancy_threshold", "effect": "flag_positive", "priority_label": "critical"},
            ],
            "capabilities_plan": [
                {"step_id": "schema", "order": 1, "capability_id": "validate_schema"},
                {"step_id": "uncertainty", "order": 2, "capability_id": "check_missing_and_uncertainty", "depends_on": ["schema"]},
                {"step_id": "ratios", "order": 3, "capability_id": "compute_numeric_ratios", "depends_on": ["schema"]},
                {"step_id": "rules", "order": 4, "capability_id": "evaluate_declarative_rules", "depends_on": ["ratios", "uncertainty"]},
                {"step_id": "rubric", "order": 5, "capability_id": "evaluate_rubric", "depends_on": ["rules"]},
                {"step_id": "report", "order": 6, "capability_id": "generate_structured_report", "depends_on": ["rubric"]},
            ],
            "unsupported_requirements": ["Live ILS/OPAC barcode database sync"],
            "external_integration_disclosure": "Live library system integration is unavailable; upload CSV/JSON snapshots or use synthetic cases.",
            "dataset_disclosure": "Prototype verification dataset only.",
        },
    )


def _mock_result(data, mode="gemini"):
    return SimpleNamespace(
        data=data,
        execution_mode=mode,
        provider_notice="Mocked provider for offline test.",
        to_provenance=lambda: SimpleNamespace(
            to_dict=lambda: {"provider": "mock", "mode": mode, "cost_available": False, "estimated_cost_inr": None}
        ),
    )


def test_library_inventory_full_lifecycle_with_blind_tune_only_optimization(api_client, monkeypatch):
    draft_data = _library_draft_output()

    # 1. Mock LLMService for draft-spec
    monkeypatch.setattr(
        "app.routers.custom_agents.LLMService.generate_structured",
        lambda self, **kwargs: _mock_result(draft_data)
        if kwargs.get("task_type") == "custom_spec_generation"
        else _mock_result(
            GeneratedCasesLLMOutput(
                cases=[
                    {"case_id": "SYN-T1", "book_id": "SB-1", "title": "Synth Book 1", "catalog_copies": 5, "shelf_count": 2, "available_copies": 1, "hold_requests": 4, "needs_restock_or_audit": True, "split": "tune"},
                    {"case_id": "SYN-T2", "book_id": "SB-2", "title": "Synth Book 2", "catalog_copies": 4, "shelf_count": 4, "available_copies": 3, "hold_requests": 0, "needs_restock_or_audit": False, "split": "tune"},
                    {"case_id": "SYN-V1", "book_id": "SB-3", "title": "Synth Book 3", "catalog_copies": 4, "shelf_count": 1, "available_copies": 1, "hold_requests": 5, "needs_restock_or_audit": True, "split": "validation"},
                    {"case_id": "SYN-V2", "book_id": "SB-4", "title": "Synth Book 4", "catalog_copies": 4, "shelf_count": 4, "available_copies": 4, "hold_requests": 1, "needs_restock_or_audit": False, "split": "validation"},
                ]
            )
        ),
    )

    draft_resp = api_client.post(
        "/custom-agents/draft-spec",
        json={
            "problem_description": "Help a college library monitor book availability, detect inventory discrepancies, and prioritize restocking.",
            "domain_name": "Library Inventory & Resource Management",
        },
    )
    assert draft_resp.status_code == 200, draft_resp.text
    draft = draft_resp.json()
    assert draft["agent_spec"]["spec_mode"] == "custom_spec"
    assert "Live ILS/OPAC barcode database sync" in draft["unsupported_requirements"]
    assert "Live library system integration is unavailable" in draft["external_integration_disclosure"]
    # Draft-spec MUST NOT persist any agent
    assert api_client.get("/agents").json() == []

    profile = draft["custom_profile"]

    # 2. Generate synthetic dataset endpoint
    synth_resp = api_client.post(
        "/custom-agents/generate-dataset",
        json={"custom_profile": profile, "case_count": 4, "problem_description": "Library books"},
    )
    assert synth_resp.status_code == 200, synth_resp.text
    synth_ds = synth_resp.json()
    assert synth_ds["source_type"] == "synthetic_generated"
    assert synth_ds["execution_ready"] is True
    assert "Synthetic" in synth_ds["disclosure"]

    # 3. Validate uploaded CSV dataset with explicit tune & validation splits + formula cell
    csv_payload = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "TUNE-1,LIB-01,Algorithms,6,6,2,6,true,tune\n"         # ratio 3.0 -> True (TP)
        "TUNE-2,LIB-02,Databases,4,4,2,3,false,tune\n"         # ratio 1.5 -> V1 FP (>=1.0), V2 TN (>=2.5)
        "TUNE-3,LIB-03,=HYPERLINK('x'),3,3,3,0,false,tune\n"   # ratio 0.0 -> TN
        "VAL-SECRET-1,VALBOOK-901,Held Out Alpha,5,5,2,4,true,validation\n"  # ratio 2.0 -> V1 TP, V2 FN (overfit!)
        "VAL-SECRET-2,VALBOOK-902,Held Out Beta,5,5,2,3,true,validation\n"   # ratio 1.5 -> V1 TP, V2 FN (overfit!)
    )
    val_resp = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": csv_payload, "source_format": "csv", "custom_profile": profile},
    )
    assert val_resp.status_code == 200, val_resp.text
    ds_bundle = val_resp.json()
    assert ds_bundle["execution_ready"] is True
    assert ds_bundle["total_rows"] == 5
    assert ds_bundle["split_counts"] == {"tune": 3, "validation": 2}
    # Formula escaped in display_record only; raw & normalized preserved
    assert ds_bundle["rows"][2]["raw_record"]["title"] == "=HYPERLINK('x')"
    assert ds_bundle["rows"][2]["display_record"]["title"] == "'=HYPERLINK('x')"

    # 4. Build custom agent via shared /agents/build
    build_resp = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Help a college library monitor book availability, detect inventory discrepancies, and prioritize restocking.",
            "agent_name": "Library Inventory Agent",
            "agent_domain": "Library Inventory & Resource Management",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": ds_bundle,
        },
    )
    assert build_resp.status_code == 201, build_resp.text
    built = build_resp.json()
    agent_id = built["agent"]["id"]
    v1_id = built["version"]["id"]
    assert built["agent_spec"]["spec_mode"] == "custom_spec"
    assert built["version"]["domain_understanding"]["dataset_bundle"]["dataset_fingerprint"] == ds_bundle["dataset_fingerprint"]

    # 5. Run benchmark via shared /agents/{id}/versions/{vid}/run-tests
    run_resp = api_client.post(f"/agents/{agent_id}/versions/{v1_id}/run-tests", json={"run_type": "benchmark"})
    assert run_resp.status_code == 201, run_resp.text
    v1_run = run_resp.json()
    assert v1_run["dataset_case_count"] == 5
    assert v1_run["metrics"]["dataset_fingerprint"]["sha256"] == ds_bundle["dataset_fingerprint"]
    assert v1_run["metrics"]["split_metrics"]["has_holdout"] is True
    assert v1_run["metrics"]["split_metrics"]["tune_case_count"] == 3
    assert v1_run["metrics"]["split_metrics"]["validation_case_count"] == 2
    assert "Live library system integration is unavailable" in v1_run["metrics"]["external_integration_disclosure"]

    # 6. Blind tune-only optimize — spy on EVERY prompt sent to LLMService!
    captured_prompts: list[str] = []

    def _spy_optimizer(self, **kwargs):
        captured_prompts.append(kwargs.get("user_prompt", ""))
        if kwargs.get("task_type") == "custom_failure_diagnosis":
            return _mock_result(
                FailureDiagnosis(
                    summary="Tune-only diagnosis: TUNE-2 is a false positive.",
                    false_positive_cases=["TUNE-2"],
                    root_causes=["hold_ratio_threshold=1.0 is too low for tune split."],
                    feedback_interpretation="Reduce FP on tune split.",
                )
            )
        return _mock_result(
            ProposedV2Changes(
                thresholds={"hold_ratio_threshold": 2.5, "discrepancy_threshold": 2},
                change_summary="Raised hold_ratio_threshold from 1.0 to 2.5 to eliminate TUNE-2 FP.",
                field_rationales={"thresholds.hold_ratio_threshold": "Eliminates TUNE-2 FP."},
                no_change_justified=False,
            )
        )

    monkeypatch.setattr("app.master_agent.optimizer.LLMService.generate_structured", _spy_optimizer)

    opt_resp = api_client.post(
        f"/agents/{agent_id}/optimize",
        json={"feedback": "Reduce false positives on the tuning cases.", "source_version_id": v1_id},
    )
    assert opt_resp.status_code == 200, opt_resp.text
    opt = opt_resp.json()
    assert opt["optimization_scope"] == "blind_tune_only"
    assert opt["generated_version_number"] == 2
    assert len(captured_prompts) == 2

    # STRICT BLINDNESS ASSERTION: zero validation case IDs, entities, or labels in ANY optimizer prompt!
    joined_prompts = "\n".join(captured_prompts)
    for forbidden in ("VAL-SECRET-1", "VAL-SECRET-2", "VALBOOK-901", "VALBOOK-902", "Held Out Alpha", "Held Out Beta"):
        assert forbidden not in joined_prompts, f"Validation data leaked into optimizer prompt: {forbidden}"
    assert "TUNE-2" in joined_prompts  # tune trace WAS passed

    # V2 improves tune precision (0.5 -> 1.0) while regressing validation recall (1.0 -> 0.0) -> overfitting warning!
    assert opt["overfitting_warning"] is True
    assert "overfitting" in opt["overfitting_detail"].lower()
    assert opt["v2_metrics"]["dataset_fingerprint"]["sha256"] == ds_bundle["dataset_fingerprint"]
    assert opt["split_deltas"]["tune"] is not None
    assert opt["split_deltas"]["validation"] is not None

    # 7. Approve V2 via shared approve endpoint
    app_resp = api_client.post(f"/agents/{agent_id}/versions/{opt['generated_version_id']}/approve")
    assert app_resp.status_code == 200, app_resp.text
    assert app_resp.json()["approved_version_number"] == 2


def test_custom_dataset_blocking_and_strict_validation_guards(api_client, monkeypatch):
    profile = _library_draft_output().custom_profile.model_dump()

    # Invalid CSV (bad integer) -> execution_ready=False, preserved row, blocked at build before persistence
    bad_csv = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "C1,BK-1,Good,4,4,2,1,false,tune\n"
        "C2,BK-2,Bad,abc,4,2,1,false,tune\n"
    )
    bad_ds = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": bad_csv, "source_format": "csv", "custom_profile": profile},
    ).json()
    assert bad_ds["execution_ready"] is False
    assert bad_ds["total_rows"] == 2
    assert bad_ds["invalid_rows"] == 1

    agents_before_bad = len(api_client.get("/agents").json())
    build_blocked = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library inventory agent with invalid dataset for blocking check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": bad_ds,
        },
    )
    assert build_blocked.status_code == 400
    assert "not execution-ready" in build_blocked.json()["detail"]
    # NO agent persisted for non-execution-ready dataset bundle!
    assert len(api_client.get("/agents").json()) == agents_before_bad

    # Unlabeled dataset blocked from supervised benchmark execution before creating a run
    unlabeled_csv = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,split\n"
        "U1,BK-9,No Label,4,4,2,1,validation\n"
    )
    unlabeled_ds = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": unlabeled_csv, "source_format": "csv", "custom_profile": profile},
    ).json()
    built_u = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library inventory agent with unlabeled dataset check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": unlabeled_ds,
        },
    ).json()
    run_unlab = api_client.post(
        f"/agents/{built_u['agent']['id']}/versions/{built_u['version']['id']}/run-tests",
        json={"run_type": "benchmark"},
    )
    assert run_unlab.status_code == 400
    assert "boolean labels" in run_unlab.json()["detail"]
    assert api_client.get(f"/agents/{built_u['agent']['id']}/versions/{built_u['version']['id']}/runs").json() == []

    # Zero tune cases -> optimization rejected with HTTP 400
    val_only_csv = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "V1,BK-10,Val Only 1,4,4,2,1,false,validation\n"
        "V2,BK-11,Val Only 2,5,2,1,5,true,validation\n"
    )
    val_only_ds = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": val_only_csv, "source_format": "csv", "custom_profile": profile},
    ).json()
    built_v = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library inventory agent with validation-only split.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": val_only_ds,
        },
    ).json()
    ok_run = api_client.post(
        f"/agents/{built_v['agent']['id']}/versions/{built_v['version']['id']}/run-tests",
        json={"run_type": "benchmark"},
    )
    assert ok_run.status_code == 201
    opt_rejected = api_client.post(
        f"/agents/{built_v['agent']['id']}/optimize",
        json={"feedback": "Improve precision", "source_version_id": built_v["version"]["id"]},
    )
    assert opt_rejected.status_code == 400
    assert "No eligible 'tune' split traces" in opt_rejected.json()["detail"]

    # NaN / Infinity in JSON dataset rejected with HTTP 400
    nan_resp = api_client.post(
        "/custom-agents/validate-dataset",
        json={
            "raw_payload": '[{"case_id":"N1","book_id":"B","title":"T","catalog_copies":NaN,"shelf_count":1,"available_copies":1,"hold_requests":0}]',
            "source_format": "json",
            "custom_profile": profile,
        },
    )
    assert nan_resp.status_code == 400

    # Boolean parameter override rejected with HTTP 400
    bool_resp = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library inventory bool param rejection check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "parameter_overrides": {"hold_ratio_threshold": True},
        },
    )
    assert bool_resp.status_code == 400

    # Unknown capability & operator rejected with HTTP 422
    bad_profile = json.loads(json.dumps(profile))
    bad_profile["capabilities_plan"][0]["capability_id"] = "arbitrary_python_exec"
    assert (
        api_client.post(
            "/agents/build",
            json={
                "problem_description": "Attempt unsupported capability injection.",
                "spec_mode": "custom_spec",
                "custom_profile": bad_profile,
            },
        ).status_code
        == 422
    )

    # Failed LLM draft-spec does NOT create any agent
    before_count = len(api_client.get("/agents").json())

    def _boom(self, **_kwargs):
        raise LLMInvocationError("Upstream provider error", status_code=503)

    monkeypatch.setattr("app.routers.custom_agents.LLMService.generate_structured", _boom)
    fail_resp = api_client.post(
        "/custom-agents/draft-spec",
        json={"problem_description": "Build a library agent when provider fails."},
    )
    assert fail_resp.status_code == 502
    assert len(api_client.get("/agents").json()) == before_count


def test_overfitting_signal_does_not_fire_on_static_gap_or_insufficient_cases():
    # Static difference without regression between V1 and V2 -> False
    m_v1 = {
        "split_metrics": {
            "tune": {"completed_cases": 4, "f1_score": 0.90, "precision": 0.90, "recall": 0.90, "accuracy": 0.90},
            "validation": {"completed_cases": 4, "f1_score": 0.60, "precision": 0.60, "recall": 0.60, "accuracy": 0.60},
        }
    }
    m_v2_same = {
        "split_metrics": {
            "tune": {"completed_cases": 4, "f1_score": 0.90, "precision": 0.90, "recall": 0.90, "accuracy": 0.90},
            "validation": {"completed_cases": 4, "f1_score": 0.60, "precision": 0.60, "recall": 0.60, "accuracy": 0.60},
        }
    }
    flag, _ = evaluate_overfitting_signal(m_v1, m_v2_same)
    assert flag is False

    # Insufficient validation cases (< 2) -> skipped (False)
    m_v2_tiny = {
        "split_metrics": {
            "tune": {"completed_cases": 4, "f1_score": 1.0, "precision": 1.0, "recall": 1.0, "accuracy": 1.0},
            "validation": {"completed_cases": 1, "f1_score": 0.0, "precision": 0.0, "recall": 0.0, "accuracy": 0.0},
        }
    }
    flag_tiny, detail_tiny = evaluate_overfitting_signal(m_v1, m_v2_tiny)
    assert flag_tiny is False
    assert "fewer than 2" in detail_tiny


def test_build_verifies_dataset_fingerprint_and_rejects_tampering_before_persistence(api_client, monkeypatch):
    from app.db.repository import D2ARepository

    profile = _library_draft_output().custom_profile.model_dump()
    csv_a = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "C1,BK-1,Alpha,5,5,2,6,true,tune\n"
        "C2,BK-2,Beta,4,4,4,0,false,validation\n"
    )
    csv_b = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "C1,BK-1,Alpha,5,5,2,6,true,tune\n"
        "C2,BK-2,Gamma,4,4,4,0,false,validation\n"
    )
    valid_a = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": csv_a, "source_format": "csv", "custom_profile": profile},
    ).json()
    valid_b = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": csv_b, "source_format": "csv", "custom_profile": profile},
    ).json()
    assert valid_a["dataset_fingerprint"] != valid_b["dataset_fingerprint"]

    persist_calls = 0
    orig_create = D2ARepository.create_agent_with_v1

    def _spy_create(self, *args, **kwargs):
        nonlocal persist_calls
        persist_calls += 1
        return orig_create(self, *args, **kwargs)

    monkeypatch.setattr(D2ARepository, "create_agent_with_v1", _spy_create)

    # 1. Tampered fingerprint rejected HTTP 400 BEFORE persistence
    tampered = json.loads(json.dumps(valid_a))
    tampered["dataset_fingerprint"] = "0" * 64
    r_tampered = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent fingerprint tampering check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": tampered,
        },
    )
    assert r_tampered.status_code == 400
    assert "fingerprint mismatch" in r_tampered.json()["detail"].lower()

    # 2. Stale fingerprint from dataset B submitted with dataset A rows rejected HTTP 400
    stale = json.loads(json.dumps(valid_a))
    stale["dataset_fingerprint"] = valid_b["dataset_fingerprint"]
    r_stale = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent stale fingerprint check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": stale,
        },
    )
    assert r_stale.status_code == 400
    assert "fingerprint mismatch" in r_stale.json()["detail"].lower()

    # 3. Spoofed execution_ready=True on invalid required record rejected HTTP 400
    spoofed = json.loads(json.dumps(valid_a))
    spoofed["rows"][0]["normalized_record"]["title"] = None
    spoofed["rows"][0]["valid"] = True
    spoofed["execution_ready"] = True
    spoofed["invalid_rows"] = 0
    r_spoof = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent spoofed readiness check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": spoofed,
        },
    )
    assert r_spoof.status_code == 400

    # Zero agents/versions persisted for all three rejected requests!
    assert persist_calls == 0
    assert api_client.get("/agents").json() == []

    # 4. Valid bundle with matching canonical fingerprint succeeds and persists
    r_ok = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent valid canonical fingerprint build.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": valid_a,
        },
    )
    assert r_ok.status_code == 201, r_ok.text
    assert persist_calls == 1


def test_dataset_compatibility_tri_state_and_legacy_registered_domain(api_client):
    from app.services.metrics_service import (
        check_dataset_compatibility,
        compute_split_deltas,
        evaluate_overfitting_signal,
    )

    same_v1 = {
        "dataset_fingerprint": {"sha256": "abc123"},
        "split_metrics": {
            "tune": {"completed_cases": 4, "precision": 0.5, "recall": 1.0, "f1_score": 0.66, "accuracy": 0.5},
            "validation": {"completed_cases": 4, "precision": 1.0, "recall": 1.0, "f1_score": 1.0, "accuracy": 1.0},
        },
    }
    same_v2 = {
        "dataset_fingerprint": {"sha256": "abc123"},
        "split_metrics": {
            "tune": {"completed_cases": 4, "precision": 1.0, "recall": 1.0, "f1_score": 1.0, "accuracy": 1.0},
            "validation": {"completed_cases": 4, "precision": 1.0, "recall": 0.0, "f1_score": 0.0, "accuracy": 0.5},
        },
    }
    c_true, _ = check_dataset_compatibility(same_v1, same_v2)
    assert c_true is True
    assert evaluate_overfitting_signal(same_v1, same_v2)[0] is True
    assert compute_split_deltas(same_v1, same_v2)["tune"] is not None

    diff_v2 = {**same_v2, "dataset_fingerprint": {"sha256": "def456"}}
    c_false, detail_false = check_dataset_compatibility(same_v1, diff_v2)
    assert c_false is False
    assert "mismatch" in detail_false.lower()
    assert compute_split_deltas(same_v1, diff_v2) == {"tune": None, "validation": None}
    overfit_diff, overfit_detail = evaluate_overfitting_signal(same_v1, diff_v2)
    assert overfit_diff is False
    assert "mismatch" in overfit_detail.lower()

    legacy_v1 = {"split_metrics": same_v1["split_metrics"]}
    legacy_v2 = {"split_metrics": same_v2["split_metrics"]}
    c_none, detail_none = check_dataset_compatibility(legacy_v1, legacy_v2)
    assert c_none is None
    assert "could not be verified" in detail_none.lower()

    # Legacy registered-domain optimize continues working with dataset_compatible=None
    built = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Analyze recurring urban road waterlogging during heavy rainfall and culvert blockage.",
            "domain_id": "urban_waterlogging",
        },
    ).json()
    aid = built["agent"]["id"]
    vid = built["version"]["id"]
    assert api_client.post(f"/agents/{aid}/versions/{vid}/run-tests", json={"run_type": "benchmark"}).status_code == 201
    opt = api_client.post(
        f"/agents/{aid}/optimize",
        json={"feedback": "Reduce false positives and require drainage connectivity.", "source_version_id": vid},
    )
    assert opt.status_code == 200
    body = opt.json()
    assert body["dataset_compatible"] is None
    assert "could not be verified" in body["dataset_compatibility_detail"].lower()


def test_build_regenerates_display_record_server_side_without_changing_fingerprint(api_client):
    from app.custom_agent.dataset import _build_display_record, compute_dataset_fingerprint
    from app.custom_agent.schemas import CustomSpecProfile, DatasetCaseRecord

    profile = _library_draft_output().custom_profile.model_dump()
    formula_title = '=HYPERLINK("http://example.invalid")'
    raw_json = json.dumps(
        [
            {
                "case_id": "F1",
                "book_id": "BK-F1",
                "title": formula_title,
                "catalog_copies": 5,
                "shelf_count": 5,
                "available_copies": 2,
                "hold_requests": 4,
                "needs_restock_or_audit": True,
                "split": "tune",
            }
        ]
    )
    validated = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": raw_json, "source_format": "json", "custom_profile": profile},
    ).json()
    assert validated["execution_ready"] is True
    assert validated["rows"][0]["normalized_record"]["title"] == formula_title
    assert validated["rows"][0]["display_record"]["title"] == f"'{formula_title}"

    # Client tampers ONLY display_record with a different spreadsheet-dangerous formula payload
    tampered_display = json.loads(json.dumps(validated))
    tampered_display["rows"][0]["display_record"]["title"] = "=CMD|'/C calc'!A0"

    built = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent server-side display_record regeneration check.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": tampered_display,
        },
    )
    assert built.status_code == 201, built.text
    persisted_bundle = built.json()["version"]["domain_understanding"]["dataset_bundle"]
    persisted_row = persisted_bundle["rows"][0]

    # Normalized record is preserved verbatim; display_record is regenerated via _build_display_record
    assert persisted_row["normalized_record"]["title"] == formula_title
    expected_display = _build_display_record(persisted_row["normalized_record"])
    assert persisted_row["display_record"] == expected_display
    assert persisted_row["display_record"]["title"] == f"'{formula_title}"
    assert "CMD" not in persisted_row["display_record"]["title"]

    # Fingerprint remains based exclusively on canonical normalized_record
    profile_obj = CustomSpecProfile.model_validate(profile)
    rows_obj = [DatasetCaseRecord.model_validate(r) for r in persisted_bundle["rows"]]
    assert persisted_bundle["dataset_fingerprint"] == compute_dataset_fingerprint(
        profile=profile_obj, rows=rows_obj
    )
    assert persisted_bundle["dataset_fingerprint"] == validated["dataset_fingerprint"]


def test_persisted_invalid_dataset_rejected_at_execution_time(api_client, test_db_session, monkeypatch):
    from app.db.repository import D2ARepository
    from app.models.database_models import ExecutionRunModel, ExecutionTraceModel
    from app.models.schemas import AgentSpec

    profile_obj = _library_draft_output().custom_profile
    profile = profile_obj.model_dump()
    valid_csv = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "C1,BK-1,Alpha,5,5,2,6,true,tune\n"
    )
    base_bundle = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": valid_csv, "source_format": "csv", "custom_profile": profile},
    ).json()
    assert base_bundle["execution_ready"] is True

    create_run_calls = 0
    orig_create_run = D2ARepository.create_run

    def _spy_create_run(self, *args, **kwargs):
        nonlocal create_run_calls
        create_run_calls += 1
        return orig_create_run(self, *args, **kwargs)

    monkeypatch.setattr(D2ARepository, "create_run", _spy_create_run)

    cases = []
    # 1. Top-level execution_ready=False (invalid_rows=0, row valid)
    b1 = json.loads(json.dumps(base_bundle))
    b1["execution_ready"] = False
    cases.append(("execution_ready_false", b1, "not execution-ready"))

    # 2. Top-level invalid_rows > 0 (execution_ready=True, row valid)
    b2 = json.loads(json.dumps(base_bundle))
    b2["execution_ready"] = True
    b2["invalid_rows"] = 1
    cases.append(("invalid_rows_positive", b2, "not execution-ready"))

    # 3. Spoofed top-level ready flags, but row.valid=False and row.errors=[]
    b3 = json.loads(json.dumps(base_bundle))
    b3["execution_ready"] = True
    b3["invalid_rows"] = 0
    b3["rows"][0]["valid"] = False
    b3["rows"][0]["errors"] = []
    cases.append(("row_valid_false", b3, "marked invalid"))

    # 4. Spoofed top-level ready flags and row.valid=True, but non-empty row.errors
    b4 = json.loads(json.dumps(base_bundle))
    b4["execution_ready"] = True
    b4["invalid_rows"] = 0
    b4["rows"][0]["valid"] = True
    b4["rows"][0]["errors"] = [
        {
            "row_index": 0,
            "case_id": "C1",
            "field": "title",
            "error_type": "validation_error",
            "message": "Corrupted persisted row error.",
        }
    ]
    cases.append(("row_errors_nonempty", b4, "validation error(s)"))

    repo = D2ARepository(test_db_session)
    for label, bad_bundle, expected_substr in cases:
        agent_spec = AgentSpec(
            agent_name=f"Legacy Invalid {label}",
            domain="Library Inventory",
            version_label="v1",
            problem_statement="Legacy persisted invalid dataset execution guard test.",
            objective="Test execution-time guard.",
            instructions="Run allowlisted capabilities.",
            selected_tools=[s.capability_id for s in profile_obj.capabilities_plan],
            spec_mode="custom_spec",
            custom_profile=profile_obj,
        ).model_dump()
        agent, version, _ = repo.create_agent_with_v1(
            name=f"Legacy Invalid {label}",
            domain="Library Inventory",
            problem_description="Legacy persisted invalid dataset execution guard test.",
            agent_spec=agent_spec,
            domain_understanding={"spec_mode": "custom_spec", "dataset_bundle": bad_bundle},
            criteria=[],
            change_summary="Seeded legacy invalid bundle.",
            execution_mode="custom_spec",
        )
        resp = api_client.post(
            f"/agents/{agent.id}/versions/{version.id}/run-tests",
            json={"run_type": "benchmark"},
        )
        assert resp.status_code == 400, f"{label}: expected 400, got {resp.status_code} ({resp.text})"
        assert expected_substr in resp.json()["detail"].lower(), f"{label}: {resp.json()['detail']}"
        assert api_client.get(f"/agents/{agent.id}/versions/{version.id}/runs").json() == []

    assert create_run_calls == 0
    assert test_db_session.query(ExecutionRunModel).count() == 0
    assert test_db_session.query(ExecutionTraceModel).count() == 0


def test_optimize_endpoint_dataset_compatibility_mismatch_and_match(api_client, monkeypatch):
    from app.routers import optimize as optimize_router

    profile = _library_draft_output().custom_profile.model_dump()
    csv_payload = (
        "case_id,book_id,title,catalog_copies,shelf_count,available_copies,hold_requests,needs_restock_or_audit,split\n"
        "T1,BK-1,Tune Pos,5,5,2,6,true,tune\n"
        "T2,BK-2,Tune Neg,5,5,2,3,false,tune\n"
        "V1,BK-3,Val Pos,5,5,2,3,true,validation\n"
        "V2,BK-4,Val Neg,5,5,4,0,false,validation\n"
    )
    ds_bundle = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": csv_payload, "source_format": "csv", "custom_profile": profile},
    ).json()

    def _mock_result(data):
        return SimpleNamespace(
            data=data,
            execution_mode="deterministic_dev",
            provider_notice="Mocked offline",
            to_provenance=lambda: SimpleNamespace(to_dict=lambda: {"provider": "mock", "mode": "deterministic_dev"}),
        )

    def _mock_optimizer(self, **kwargs):
        if kwargs.get("task_type") == "custom_failure_diagnosis":
            return _mock_result(
                FailureDiagnosis(
                    summary="T2 false positive.",
                    false_positive_cases=["T2"],
                    root_causes=["hold_ratio_threshold too low"],
                    feedback_interpretation="Increase hold_ratio_threshold",
                )
            )
        return _mock_result(
            ProposedV2Changes(
                thresholds={"hold_ratio_threshold": 2.5, "discrepancy_threshold": 2},
                change_summary="Raised hold_ratio_threshold to 2.5.",
                field_rationales={"thresholds.hold_ratio_threshold": "Eliminates T2 FP."},
                no_change_justified=False,
            )
        )

    monkeypatch.setattr("app.master_agent.optimizer.LLMService.generate_structured", _mock_optimizer)

    # 1. Matching fingerprints via HTTP POST /agents/{id}/optimize
    built_match = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent matching fingerprint optimize test.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": ds_bundle,
        },
    ).json()
    aid_match = built_match["agent"]["id"]
    vid_match = built_match["version"]["id"]
    assert api_client.post(f"/agents/{aid_match}/versions/{vid_match}/run-tests", json={"run_type": "benchmark"}).status_code == 201

    opt_match = api_client.post(
        f"/agents/{aid_match}/optimize",
        json={"feedback": "Reduce false positives on tune cases.", "source_version_id": vid_match},
    )
    assert opt_match.status_code == 200, opt_match.text
    body_match = opt_match.json()
    assert body_match["dataset_compatible"] is True
    assert "verified same-dataset" in body_match["dataset_compatibility_detail"].lower()
    assert len(body_match["metric_deltas"]) > 0
    assert body_match["split_deltas"]["tune"] is not None
    assert body_match["split_deltas"]["validation"] is not None
    assert body_match["overfitting_warning"] is True

    # 2. Mismatching fingerprints via HTTP POST /agents/{id}/optimize
    built_mm = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Library agent mismatching fingerprint optimize test.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": ds_bundle,
        },
    ).json()
    aid_mm = built_mm["agent"]["id"]
    vid_mm = built_mm["version"]["id"]
    assert api_client.post(f"/agents/{aid_mm}/versions/{vid_mm}/run-tests", json={"run_type": "benchmark"}).status_code == 201

    orig_exec = optimize_router.execute_benchmark_for_version

    def _mismatch_exec(**kwargs):
        run_model, traces = orig_exec(**kwargs)
        metrics = dict(run_model.metrics or {})
        fp_info = dict(metrics.get("dataset_fingerprint") or {})
        fp_info["sha256"] = "f" * 64
        metrics["dataset_fingerprint"] = fp_info
        run_model.metrics = metrics
        return run_model, traces

    monkeypatch.setattr(optimize_router, "execute_benchmark_for_version", _mismatch_exec)

    opt_mm = api_client.post(
        f"/agents/{aid_mm}/optimize",
        json={"feedback": "Reduce false positives on tune cases.", "source_version_id": vid_mm},
    )
    assert opt_mm.status_code == 200, opt_mm.text
    body_mm = opt_mm.json()
    assert body_mm["dataset_compatible"] is False
    assert body_mm["metric_deltas"] == []
    assert body_mm["split_deltas"] == {"tune": None, "validation": None}
    assert body_mm["overfitting_warning"] is False
    assert "mismatch" in body_mm["dataset_compatibility_detail"].lower()
    assert "mismatch" in body_mm["overfitting_detail"].lower()


def test_missing_value_uncertainty_contract_end_to_end_api(api_client):
    """Validates build/run consistency for required=true + is_missing/flag_uncertainty rules."""
    profile = {
        "entity_id_field": "part_id",
        "entity_name_field": "part_name",
        "target_label_field": "requires_quality_review",
        "positive_label": "review_required",
        "negative_label": "clear",
        "input_fields": [
            {"name": "part_id", "label": "Part ID", "field_type": "string", "required": True},
            {"name": "part_name", "label": "Part Name", "field_type": "string", "required": False},
            {"name": "hardness_hrc", "label": "Hardness", "field_type": "number", "required": True, "minimum": 0.0, "maximum": 100.0},
            {"name": "grade", "label": "Grade", "field_type": "enum", "required": True, "enum_values": ["A", "B"]},
        ],
        "output_fields": [
            {"name": "requires_quality_review", "label": "Review", "field_type": "boolean", "required": True},
        ],
        "parameters": [
            {"key": "min_hardness", "label": "Min Hardness", "param_type": "number", "default": 58.0, "minimum": 0.0, "maximum": 100.0},
        ],
        "rules": [
            {"rule_id": "low_hardness", "description": "Hardness below 58 HRC.", "field": "hardness_hrc", "operator": "lt", "compare_param": "min_hardness", "effect": "flag_positive"},
            {"rule_id": "missing_hardness", "description": "Missing hardness_hrc requires manual review.", "field": "hardness_hrc", "operator": "is_missing", "effect": "flag_uncertainty"},
        ],
        "capabilities_plan": [
            {"step_id": "val", "order": 1, "capability_id": "validate_schema"},
            {"step_id": "unc", "order": 2, "capability_id": "check_missing_and_uncertainty", "depends_on": ["val"]},
            {"step_id": "eval", "order": 3, "capability_id": "evaluate_declarative_rules", "depends_on": ["unc"]},
            {"step_id": "rep", "order": 4, "capability_id": "generate_structured_report", "depends_on": ["eval"]},
        ],
        "unsupported_requirements": ["Live sensor feed"],
        "external_integration_disclosure": "Batch records only.",
        "dataset_disclosure": "Synthetic test data.",
    }
    cases = [
        {"case_id": "QC-1", "part_id": "P1", "part_name": "Good", "hardness_hrc": 61.0, "grade": "A", "requires_quality_review": False, "split": "tune"},
        {"case_id": "QC-2", "part_id": "P2", "part_name": "Low", "hardness_hrc": 55.0, "grade": "A", "requires_quality_review": True, "split": "tune"},
        {"case_id": "QC-3", "part_id": "P3", "part_name": "Missing", "hardness_hrc": None, "grade": "A", "requires_quality_review": True, "split": "validation"},
        {"case_id": "QC-4", "part_id": "P4", "part_name": "Clear", "hardness_hrc": 62.0, "grade": "B", "requires_quality_review": False, "split": "validation"},
    ]

    val_resp = api_client.post(
        "/custom-agents/validate-dataset",
        json={"raw_payload": json.dumps(cases), "source_format": "json", "custom_profile": profile, "source_type": "synthetic_generated"},
    )
    assert val_resp.status_code == 200
    bundle = val_resp.json()
    assert bundle["execution_ready"] is True
    assert bundle["invalid_rows"] == 0
    assert bundle["rows"][2]["normalized_record"]["hardness_hrc"] is None

    # Same unchanged dataset MUST pass server-side build validation
    build_resp = api_client.post(
        "/agents/build",
        json={
            "problem_description": "Precision part QC missing measurement uncertainty contract test.",
            "agent_name": "QC Contract Test Agent",
            "agent_domain": "Manufacturing Quality Control",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": bundle,
        },
    )
    assert build_resp.status_code == 201, build_resp.text
    built = build_resp.json()

    # Tampered fingerprint MUST still fail HTTP 400
    tampered = json.loads(json.dumps(bundle))
    tampered["dataset_fingerprint"] = "0" * 64
    assert api_client.post(
        "/agents/build",
        json={
            "problem_description": "Tampered fingerprint check with uncertainty rule.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": tampered,
        },
    ).status_code == 400

    # Spoofed readiness on unhandled required field ('grade') MUST still fail HTTP 400
    spoofed = json.loads(json.dumps(bundle))
    spoofed["rows"][0]["normalized_record"]["grade"] = None
    spoofed["execution_ready"] = True
    assert api_client.post(
        "/agents/build",
        json={
            "problem_description": "Spoofed readiness check on unhandled required grade.",
            "spec_mode": "custom_spec",
            "custom_profile": profile,
            "dataset_bundle": spoofed,
        },
    ).status_code == 400

    # Execute V1 and inspect trace uncertainty propagation + ordinary determinate outcomes
    run_resp = api_client.post(
        f"/agents/{built['agent']['id']}/versions/{built['version']['id']}/run-tests",
        json={"run_type": "benchmark"},
    )
    assert run_resp.status_code == 201, run_resp.text
    traces = {t["case_id"]: t for t in api_client.get(f"/runs/{run_resp.json()['id']}/traces").json()}
    assert traces["QC-1"]["outcome"] == "TN"
    assert traces["QC-2"]["outcome"] == "TP"
    assert traces["QC-4"]["outcome"] == "TN"
    assert traces["QC-3"]["has_missing_evidence"] is True
    assert traces["QC-3"]["evidence_report"]["uncertainty_flagged"] is True
    assert traces["QC-3"]["evidence_report"]["risk_category"] == "indeterminate_needs_review"
    assert "Indeterminate — Needs Review" in traces["QC-3"]["evidence_report"]["summary"]
    assert any("hardness_hrc" in f for f in traces["QC-3"]["evidence_report"]["findings"])
