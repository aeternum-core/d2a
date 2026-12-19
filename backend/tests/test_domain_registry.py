"""Offline unit tests for Milestone 2 / Phase 2A domain contracts & registry.

Zero network calls, zero LLM invocations, zero database connections.
"""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.domains import (
    DomainBundle,
    DomainContractError,
    DomainMetadata,
    DomainNotFoundError,
    DomainOptimizationHooks,
    DomainRegistrationError,
    EvaluationConfig,
    LabelConfig,
    ToolExecutionError,
    ToolMetadata,
    ToolPlugin,
    ToolRegistryError,
    ToolValidationError,
    create_isolated_registry,
    validate_model_payload,
)


# ----------------------------------------------------------------------------
# Minimal test-only fixtures & mock domain builders
# ----------------------------------------------------------------------------

class SampleThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score_cutoff: float = Field(default=0.5, ge=0.0, le=1.0)
    strict_mode: bool = False


class AnalyzeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    item_id: str
    value: float = Field(ge=0.0)


class AnalyzeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    item_id: str
    scaled: float
    flagged: bool


class SynthInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str
    scaled: float


class SynthOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str
    is_alert: bool


class ReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str
    is_alert: bool


class ReportOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: str
    is_alert: bool
    summary: str


def _make_bundle(
    *,
    domain_id: str = "alpha_domain",
    prefix: str = "alpha",
    keywords: tuple[str, ...] = ("alpha", "sensor"),
    tools_override: tuple[ToolPlugin, ...] | None = None,
    synthesis_tool_id: str | None = None,
    report_tool_id: str | None = None,
    default_v1_thresholds: dict[str, Any] | None = None,
    handler_override=None,
) -> DomainBundle:
    analyze_tool = ToolPlugin(
        meta=ToolMetadata(
            tool_id=f"{prefix}_analyze_metric",
            name="Analyze Metric",
            description="Scales a numeric metric deterministically.",
            domain_id=domain_id,
            stage="analyze",
            capability_tags=("metric_analysis", "scoring"),
            domain_tags=(domain_id,),
            input_fields=("item_id", "value"),
            output_fields=("item_id", "scaled", "flagged"),
            metadata={"unit": "ratio"},
        ),
        input_schema=AnalyzeInput,
        output_schema=AnalyzeOutput,
        handler=handler_override
        or (
            lambda p: {
                "item_id": p["item_id"],
                "scaled": round(p["value"] * 2.0, 3),
                "flagged": p["value"] >= 1.0,
            }
        ),
        payload_builder=lambda case, _thr, _out: {"item_id": case["item_id"], "value": case["value"]},
    )

    synth_tool = ToolPlugin(
        meta=ToolMetadata(
            tool_id=f"{prefix}_synthesize_alert",
            name="Synthesize Alert",
            description="Classifies alert status from scaled score.",
            domain_id=domain_id,
            stage="synthesize",
            capability_tags=("classification", "synthesis"),
            domain_tags=(domain_id,),
            input_fields=("item_id", "scaled"),
            output_fields=("item_id", "is_alert"),
        ),
        input_schema=SynthInput,
        output_schema=SynthOutput,
        handler=lambda p: {"item_id": p["item_id"], "is_alert": p["scaled"] >= 1.0},
        payload_builder=lambda case, _thr, out: {"item_id": case["item_id"], "scaled": out["scaled"]},
    )

    report_tool = ToolPlugin(
        meta=ToolMetadata(
            tool_id=f"{prefix}_generate_report",
            name="Generate Report",
            description="Builds a summary report from classification output.",
            domain_id=domain_id,
            stage="report",
            capability_tags=("reporting", "evidence"),
            domain_tags=(domain_id,),
            input_fields=("item_id", "is_alert"),
            output_fields=("item_id", "is_alert", "summary"),
        ),
        input_schema=ReportInput,
        output_schema=ReportOutput,
        handler=lambda p: {
            "item_id": p["item_id"],
            "is_alert": p["is_alert"],
            "summary": f"{p['item_id']}: alert={p['is_alert']}",
        },
        payload_builder=lambda case, _thr, out: {"item_id": case["item_id"], "is_alert": out["is_alert"]},
    )

    return DomainBundle(
        id=domain_id,
        name=f"{prefix.title()} Domain",
        description=f"Test-only domain bundle for {domain_id}.",
        capabilities=("metric_analysis", "classification", "reporting"),
        demo_prompt=f"Analyze {prefix} events deterministically.",
        example_feedback="Reduce false alerts.",
        default_agent_name=f"{prefix.title()} Agent",
        dataset_name=f"{prefix}_synthetic_v1",
        dataset_disclosure="Synthetic unit-test dataset only.",
        tools=tools_override if tools_override is not None else (analyze_tool, synth_tool, report_tool),
        synthesis_tool_id=synthesis_tool_id or f"{prefix}_synthesize_alert",
        report_tool_id=report_tool_id or f"{prefix}_generate_report",
        thresholds_schema=SampleThresholds,
        default_v1_thresholds=default_v1_thresholds if default_v1_thresholds is not None else {"score_cutoff": 0.5, "strict_mode": False},
        v1_instructions="Execute analyze -> synthesize -> report.",
        v1_decision_rules=("Alert when scaled >= 1.0.",),
        v1_input_schema={"type": "object", "required": ["item_id", "value"]},
        v1_output_schema={"type": "object", "required": ["item_id", "is_alert", "summary"]},
        domain_keywords=keywords,
        build_deterministic_understanding=lambda text: {"text": text},
        dataset_loader=lambda: ({"dataset_name": f"{prefix}_synthetic_v1"}, []),
        label_config=LabelConfig(
            ground_truth_field="is_alert",
            predicted_label_field="is_alert",
            entity_id_field="item_id",
            positive_label="Alert",
            negative_label="Normal",
            critical_input_fields=("value",),
        ),
        evaluation_config=EvaluationConfig(
            default_required_output_keys=("item_id", "is_alert", "summary"),
            deterministic_criteria_builder=lambda tools: list(tools),
            min_evidence_refs=1,
        ),
        optimization_hooks=DomainOptimizationHooks(
            extract_compact_trace=lambda t: t,
            diagnose_failures=lambda **_kw: {"ok": True},
            propose_next_version=lambda **_kw: {"thresholds": {"score_cutoff": 0.7}},
            decision_rule_threshold_keys=frozenset({"strict_mode"}),
        ),
    )


# ----------------------------------------------------------------------------
# 1–5: ToolPlugin registration & strict execution validation
# ----------------------------------------------------------------------------

def test_01_valid_tool_plugin_registration():
    reg = create_isolated_registry()
    bundle = _make_bundle()
    reg.register(bundle)

    resolved = reg.get("alpha_domain")
    assert resolved.id == "alpha_domain"
    tool_ids = [m.tool_id for m in reg.list_tools("alpha_domain")]
    assert tool_ids == ["alpha_analyze_metric", "alpha_synthesize_alert", "alpha_generate_report"]


def test_02_successful_validated_tool_execution():
    reg = create_isolated_registry()
    reg.register(_make_bundle())

    out = reg.execute_tool(
        "alpha_analyze_metric",
        {"item_id": "A-1", "value": 1.25},
        domain_id="alpha_domain",
    )
    assert out == {"item_id": "A-1", "scaled": 2.5, "flagged": True}


def test_03_invalid_input_rejected_before_handler_executes():
    called = False

    def _spy_handler(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"item_id": payload["item_id"], "scaled": 0.0, "flagged": False}

    reg = create_isolated_registry()
    reg.register(_make_bundle(handler_override=_spy_handler))

    # Wrong type (strict mode rejects string coercion to float)
    with pytest.raises(ToolValidationError) as exc_type:
        reg.execute_tool("alpha_analyze_metric", {"item_id": "A-1", "value": "1.5"}, domain_id="alpha_domain")
    assert exc_type.value.phase == "input"
    assert exc_type.value.tool_id == "alpha_analyze_metric"
    assert called is False

    # Unexpected extra field rejected
    with pytest.raises(ToolValidationError) as exc_extra:
        reg.execute_tool(
            "alpha_analyze_metric",
            {"item_id": "A-1", "value": 1.5, "unexpected": 99},
            domain_id="alpha_domain",
        )
    assert exc_extra.value.phase == "input"
    assert "unexpected" in str(exc_extra.value)
    assert called is False


def test_04_invalid_handler_output_rejected():
    reg = create_isolated_registry()
    reg.register(
        _make_bundle(
            handler_override=lambda p: {"item_id": p["item_id"], "scaled": "not-a-float", "flagged": True}
        )
    )
    with pytest.raises(ToolValidationError) as exc:
        reg.execute_tool("alpha_analyze_metric", {"item_id": "A-1", "value": 1.0}, domain_id="alpha_domain")
    assert exc.value.phase == "output"
    assert exc.value.tool_id == "alpha_analyze_metric"

    # Extra unexpected key in output also rejected
    reg2 = create_isolated_registry()
    reg2.register(
        _make_bundle(
            handler_override=lambda p: {
                "item_id": p["item_id"],
                "scaled": 2.0,
                "flagged": True,
                "secret_extra": "nope",
            }
        )
    )
    with pytest.raises(ToolValidationError) as exc2:
        reg2.execute_tool("alpha_analyze_metric", {"item_id": "A-1", "value": 1.0}, domain_id="alpha_domain")
    assert exc2.value.phase == "output"
    assert "secret_extra" in str(exc2.value)


def test_05_handler_exception_wrapped_in_tool_execution_error():
    def _boom(_payload: dict[str, Any]) -> dict[str, Any]:
        raise ZeroDivisionError("synthetic failure")

    reg = create_isolated_registry()
    reg.register(_make_bundle(handler_override=_boom))

    with pytest.raises(ToolExecutionError) as exc:
        reg.execute_tool("alpha_analyze_metric", {"item_id": "A-1", "value": 1.0}, domain_id="alpha_domain")
    assert exc.value.tool_id == "alpha_analyze_metric"
    assert exc.value.phase == "execution"
    assert isinstance(exc.value.cause, ZeroDivisionError)


# ----------------------------------------------------------------------------
# 6–8: Capability discovery & domain isolation
# ----------------------------------------------------------------------------

def test_06_capability_based_tool_discovery():
    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha"))
    reg.register(_make_bundle(domain_id="beta_domain", prefix="beta", keywords=("beta",)))

    matched = reg.filter_tools_by_capabilities("alpha_domain", ["scoring", "REPORTING"])
    assert [t.meta.tool_id for t in matched] == ["alpha_analyze_metric", "alpha_generate_report"]
    assert all(t.meta.domain_id == "alpha_domain" for t in matched)

    matched_all = reg.filter_tools_by_capabilities("alpha_domain", ["metric_analysis", "scoring"], match_all=True)
    assert [t.meta.tool_id for t in matched_all] == ["alpha_analyze_metric"]

    # Empty required capability list returns [] (deny-by-default)
    assert reg.filter_tools_by_capabilities("alpha_domain", []) == []


def test_07_domain_isolation_during_tool_lookup():
    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha"))
    reg.register(_make_bundle(domain_id="beta_domain", prefix="beta", keywords=("beta",)))

    assert reg.get_tool("alpha_analyze_metric", domain_id="alpha_domain").meta.domain_id == "alpha_domain"
    with pytest.raises(ToolRegistryError, match="belongs to domain 'alpha_domain'"):
        reg.get_tool("alpha_analyze_metric", domain_id="beta_domain")
    with pytest.raises(DomainNotFoundError):
        reg.get_tool("alpha_analyze_metric", domain_id="nonexistent_domain")


def test_08_cross_domain_tool_execution_rejected():
    called = False

    def _spy(p: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"item_id": p["item_id"], "scaled": 1.0, "flagged": True}

    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha", handler_override=_spy))
    reg.register(_make_bundle(domain_id="beta_domain", prefix="beta", keywords=("beta",)))

    with pytest.raises(ToolRegistryError, match="not requested domain 'beta_domain'"):
        reg.execute_tool("alpha_analyze_metric", {"item_id": "X-1", "value": 1.0}, domain_id="beta_domain")
    assert called is False


# ----------------------------------------------------------------------------
# 9–14: Registration validation & lookup failures
# ----------------------------------------------------------------------------

def test_09_duplicate_domain_registration_rejected():
    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha"))
    with pytest.raises(DomainRegistrationError, match="already registered"):
        reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha_two"))


def test_10_duplicate_tool_ids_rejected():
    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha"))

    # Cross-domain duplicate tool ID rejected atomically
    beta_bundle = _make_bundle(domain_id="beta_domain", prefix="beta", keywords=("beta",))
    colliding_tool = beta_bundle.tools[0].model_copy(
        update={
            "meta": beta_bundle.tools[0].meta.model_copy(
                update={"tool_id": "alpha_analyze_metric", "domain_id": "beta_domain"}
            )
        }
    )
    bad_beta = beta_bundle.model_copy(update={"tools": (colliding_tool, beta_bundle.tools[1], beta_bundle.tools[2])})
    with pytest.raises(DomainRegistrationError, match="already registered by domain 'alpha_domain'"):
        reg.register(bad_beta)

    # Confirm failed registration did NOT partially register beta_domain
    with pytest.raises(DomainNotFoundError):
        reg.get("beta_domain")

    # Within-bundle duplicate tool ID rejected by DomainBundle validation
    dup_tool = beta_bundle.tools[0]
    with pytest.raises(ValidationError, match="Duplicate tool_id"):
        _make_bundle(
            domain_id="beta_domain",
            prefix="beta",
            tools_override=(dup_tool, dup_tool, beta_bundle.tools[1], beta_bundle.tools[2]),
        )


def test_11_missing_synthesis_tool_rejected():
    base = _make_bundle()
    analyze_only = (base.tools[0], base.tools[2])
    with pytest.raises(ValidationError, match="synthesis_tool_id"):
        _make_bundle(tools_override=analyze_only, synthesis_tool_id="alpha_synthesize_alert")

    # Wrong stage on synthesis_tool_id also rejected
    with pytest.raises(ValidationError, match="stage='synthesize'"):
        _make_bundle(synthesis_tool_id="alpha_analyze_metric")


def test_12_missing_report_tool_rejected():
    base = _make_bundle()
    no_report = (base.tools[0], base.tools[1])
    with pytest.raises(ValidationError, match="report_tool_id"):
        _make_bundle(tools_override=no_report, report_tool_id="alpha_generate_report")

    # Wrong stage on report_tool_id also rejected
    with pytest.raises(ValidationError, match="stage='report'"):
        _make_bundle(report_tool_id="alpha_synthesize_alert")


def test_13_invalid_default_thresholds_rejected():
    # Out-of-range numeric value
    with pytest.raises(ValidationError, match="default_v1_thresholds"):
        _make_bundle(default_v1_thresholds={"score_cutoff": 2.5, "strict_mode": False})

    # Unexpected unknown threshold key
    with pytest.raises(ValidationError, match="default_v1_thresholds"):
        _make_bundle(default_v1_thresholds={"score_cutoff": 0.5, "unknown_key": 1})


def test_14_unknown_domain_lookup_error():
    reg = create_isolated_registry()
    with pytest.raises(DomainNotFoundError, match="missing_domain"):
        reg.get("missing_domain")
    with pytest.raises(DomainNotFoundError):
        reg.list_tools("missing_domain")
    with pytest.raises(DomainNotFoundError):
        reg.filter_tools_by_capabilities("missing_domain", ["scoring"])


# ----------------------------------------------------------------------------
# 15–18: Public metadata hygiene, registry isolation, determinism, invalid IDs
# ----------------------------------------------------------------------------

def test_15_public_metadata_excludes_callables_and_internal_schemas():
    reg = create_isolated_registry()
    reg.register(_make_bundle())

    meta_list = reg.list_metadata()
    assert len(meta_list) == 1
    meta = meta_list[0]
    assert isinstance(meta, DomainMetadata)

    dumped = meta.model_dump(mode="json")
    # Strict JSON round-trip proves zero callables / model classes leaked
    encoded = json.dumps(dumped)
    decoded = json.loads(encoded)

    forbidden_keys = {
        "handler",
        "payload_builder",
        "input_schema",
        "output_schema",
        "thresholds_schema",
        "optimization_hooks",
        "evaluation_config",
        "dataset_loader",
        "build_deterministic_understanding",
    }
    assert forbidden_keys.isdisjoint(decoded.keys())
    for tool_dict in decoded["tools"]:
        assert forbidden_keys.isdisjoint(tool_dict.keys())


def test_16_isolated_registries_do_not_share_registrations():
    reg_a = create_isolated_registry()
    reg_b = create_isolated_registry()

    reg_a.register(_make_bundle(domain_id="alpha_domain", prefix="alpha"))

    assert [m.id for m in reg_a.list_metadata()] == ["alpha_domain"]
    assert reg_b.list_metadata() == []
    with pytest.raises(DomainNotFoundError):
        reg_b.get("alpha_domain")


def test_17_keyword_matching_is_deterministic():
    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="zeta_domain", prefix="zeta", keywords=("shared", "zeta")))
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha", keywords=("shared", "alpha")))

    # Tie on 1 keyword -> alphabetically first domain_id ("alpha_domain")
    tied = reg.find_by_keywords("analyze shared telemetry")
    assert tied is not None and tied.id == "alpha_domain"

    # Stronger score wins regardless of alphabetical order
    stronger = reg.find_by_keywords("analyze shared zeta stream")
    assert stronger is not None and stronger.id == "zeta_domain"

    # Blank or unmatched text returns None
    assert reg.find_by_keywords("") is None
    assert reg.find_by_keywords("completely unrelated topic") is None


@pytest.mark.parametrize("bad_id", ["", "   ", "UpperCase", "1starts_with_digit", "has-dash", "../escape"])
def test_18_empty_or_invalid_domain_identifiers_rejected(bad_id: str):
    with pytest.raises(ValidationError):
        _make_bundle(domain_id=bad_id, prefix="bad")
    with pytest.raises(ValidationError):
        ToolMetadata(
            tool_id=bad_id,
            name="Valid Name",
            description="Valid description.",
            domain_id="valid_domain",
            stage="analyze",
            capability_tags=("cap",),
        )
    with pytest.raises(ValidationError):
        LabelConfig(
            ground_truth_field="is_alert",
            predicted_label_field="is_alert",
            entity_id_field="item_id",
            unexpected_field="reject_me",  # type: ignore[call-arg]
        )


# ----------------------------------------------------------------------------
# 19–25: Phase 2A Hardening Tests (immutability, bypass, NaN, legacy, threads)
# ----------------------------------------------------------------------------

def test_19_nested_mutation_isolation():
    caller_meta = {"unit": "ratio", "nested": {"scale": 1}}
    caller_thresholds = {"score_cutoff": 0.5, "strict_mode": False}
    caller_input_schema = {"type": "object", "required": ["item_id"]}
    caller_output_schema = {"type": "object", "required": ["is_alert"]}

    base = _make_bundle(default_v1_thresholds=caller_thresholds)
    analyze_with_meta = base.tools[0].model_copy(
        update={
            "meta": base.tools[0].meta.model_copy(update={"metadata": caller_meta}),
        }
    )
    # Reconstruct cleanly so validators run on caller dicts
    bundle = DomainBundle(
        **{
            **{k: getattr(base, k) for k in DomainBundle.model_fields},
            "tools": (analyze_with_meta, base.tools[1], base.tools[2]),
            "default_v1_thresholds": caller_thresholds,
            "v1_input_schema": caller_input_schema,
            "v1_output_schema": caller_output_schema,
        }
    )

    reg = create_isolated_registry()
    reg.register(bundle)

    # Mutate original caller references AFTER construction and registration
    caller_meta["unit"] = "mutated"
    caller_meta["nested"]["scale"] = 999
    caller_thresholds["score_cutoff"] = 0.99
    caller_input_schema["required"].append("injected")
    caller_output_schema["required"].append("injected")

    fetched = reg.get("alpha_domain")
    assert fetched.default_v1_thresholds == {"score_cutoff": 0.5, "strict_mode": False}
    assert fetched.v1_input_schema["required"] == ["item_id"]
    assert fetched.v1_output_schema["required"] == ["is_alert"]
    assert fetched.tools[0].meta.metadata == {"unit": "ratio", "nested": {"scale": 1}}

    # Mutate objects RETURNED from registry accessors
    fetched.default_v1_thresholds["score_cutoff"] = 0.01
    fetched.v1_input_schema["required"].append("tampered")
    fetched.tools[0].meta.metadata["nested"]["scale"] = -1

    fetched_tool = reg.get_tool("alpha_analyze_metric", domain_id="alpha_domain")
    fetched_tool.meta.metadata["unit"] = "hacked"

    by_kw = reg.find_by_keywords("alpha")
    assert by_kw is not None
    by_kw.default_v1_thresholds["score_cutoff"] = 0.02

    # Internal registry state MUST remain unchanged
    fresh = reg.get("alpha_domain")
    assert fresh.default_v1_thresholds == {"score_cutoff": 0.5, "strict_mode": False}
    assert fresh.v1_input_schema["required"] == ["item_id"]
    assert fresh.tools[0].meta.metadata == {"unit": "ratio", "nested": {"scale": 1}}

    # Public metadata sequences are immutable tuples and detached
    pub = reg.list_metadata()[0]
    assert isinstance(pub.capabilities, tuple)
    assert isinstance(pub.tools, tuple)
    pub.tools[0].metadata["unit"] = "pub_tampered"
    assert reg.list_metadata()[0].tools[0].metadata["unit"] == "ratio"


def test_20_registry_revalidates_model_copy_bypassed_bundles():
    reg = create_isolated_registry()
    valid = _make_bundle(domain_id="beta_domain", prefix="beta", keywords=("beta",))

    bad_cases = [
        ("missing_synthesis", valid.model_copy(update={"synthesis_tool_id": "nonexistent_synth"})),
        ("wrong_report_stage", valid.model_copy(update={"report_tool_id": "beta_analyze_metric"})),
        ("invalid_thresholds", valid.model_copy(update={"default_v1_thresholds": {"score_cutoff": 9.9, "strict_mode": False}})),
        ("empty_tools", valid.model_copy(update={"tools": ()})),
        (
            "mismatched_owner",
            valid.model_copy(
                update={
                    "tools": (
                        valid.tools[0].model_copy(
                            update={"meta": valid.tools[0].meta.model_copy(update={"domain_id": "other_domain"})}
                        ),
                        valid.tools[1],
                        valid.tools[2],
                    )
                }
            ),
        ),
        (
            "nan_metadata",
            valid.model_copy(
                update={
                    "tools": (
                        valid.tools[0].model_copy(
                            update={"meta": valid.tools[0].meta.model_copy(update={"metadata": {"x": float("nan")}})}
                        ),
                        valid.tools[1],
                        valid.tools[2],
                    )
                }
            ),
        ),
    ]

    for label, bad_bundle in bad_cases:
        with pytest.raises(DomainRegistrationError):
            reg.register(bad_bundle)
            pytest.fail(f"Expected DomainRegistrationError for {label}")

    # Confirm registry stayed completely empty
    assert reg.list_metadata() == []
    assert reg.list_tools() == []


@pytest.mark.parametrize("bad_num", [math.nan, math.inf, -math.inf])
def test_21_strict_json_rejects_nan_and_infinity(bad_num: float):
    with pytest.raises(ValidationError, match="strictly JSON-serializable"):
        ToolMetadata(
            tool_id="valid_tool",
            name="Valid Tool",
            description="Valid description.",
            domain_id="valid_domain",
            stage="analyze",
            capability_tags=("cap",),
            metadata={"bad": bad_num},
        )

    class UnboundedThreshold(BaseModel):
        model_config = ConfigDict(extra="forbid")
        limit: float

    base = _make_bundle()
    with pytest.raises(ValidationError, match="strictly JSON-serializable"):
        DomainBundle(
            **{
                **{k: getattr(base, k) for k in DomainBundle.model_fields},
                "thresholds_schema": UnboundedThreshold,
                "default_v1_thresholds": {"limit": bad_num},
            }
        )

    with pytest.raises(ValidationError, match="strictly JSON-serializable"):
        DomainBundle(
            **{
                **{k: getattr(base, k) for k in DomainBundle.model_fields},
                "v1_input_schema": {"default": bad_num},
            }
        )


def test_22_existing_style_pydantic_model_without_extra_forbid():
    """Mirrors legacy Pydantic models (like waterlogging_tools.py) lacking extra='forbid'."""

    class LegacyInput(BaseModel):
        location_id: str
        intensity: float = Field(ge=0.0)

    class LegacyOutput(BaseModel):
        location_id: str
        doubled: float

    # Valid declared fields accepted, including JSON int -> float compatibility
    ok = validate_model_payload(
        LegacyInput,
        {"location_id": "LOC-1", "intensity": 5},
        tool_id="legacy_tool",
        phase="input",
    )
    assert ok == {"location_id": "LOC-1", "intensity": 5.0}
    assert isinstance(ok["intensity"], float)

    # Non-dict payload rejected
    with pytest.raises(ToolValidationError) as exc_non_dict:
        validate_model_payload(LegacyInput, ["not", "a", "dict"], tool_id="legacy_tool", phase="input")
    assert exc_non_dict.value.phase == "input"

    # Unexpected field rejected BEFORE handler executes
    called = False

    def _legacy_handler(p: dict[str, Any]) -> dict[str, Any]:
        nonlocal called
        called = True
        return {"location_id": p["location_id"], "doubled": p["intensity"] * 2.0}

    plugin = ToolPlugin(
        meta=ToolMetadata(
            tool_id="legacy_tool",
            name="Legacy Tool",
            description="Uses default-config Pydantic models.",
            domain_id="legacy_domain",
            stage="analyze",
            capability_tags=("legacy",),
        ),
        input_schema=LegacyInput,
        output_schema=LegacyOutput,
        handler=_legacy_handler,
        payload_builder=lambda c, _t, _o: c,
    )
    with pytest.raises(ToolValidationError, match="unexpected_field"):
        plugin.execute({"location_id": "LOC-1", "intensity": 5, "unexpected_field": 123})
    assert called is False


def test_23_concurrent_registration_and_lookup_smoke():
    reg = create_isolated_registry()
    domain_count = 8
    barrier = threading.Barrier(domain_count + 1)
    bundles = [
        _make_bundle(domain_id=f"dom_{i}", prefix=f"d{i}", keywords=(f"kw{i}",))
        for i in range(domain_count)
    ]

    def _register_and_read(b: DomainBundle) -> tuple[str, str]:
        barrier.wait(timeout=5.0)
        try:
            reg.register(b)
            status = "registered"
        except DomainRegistrationError:
            status = "rejected"
        resolved = reg.get(b.id)
        assert resolved.id == b.id
        return b.id, status

    def _duplicate_contender() -> tuple[str, str]:
        barrier.wait(timeout=5.0)
        try:
            reg.register(_make_bundle(domain_id="dom_0", prefix="dup0"))
            return "dom_0", "registered"
        except DomainRegistrationError:
            return "dom_0", "rejected"

    with ThreadPoolExecutor(max_workers=domain_count + 1) as pool:
        futs = [pool.submit(_register_and_read, b) for b in bundles]
        dup_fut = pool.submit(_duplicate_contender)
        results = [f.result(timeout=5.0) for f in futs]
        dup_result = dup_fut.result(timeout=5.0)

    # Exactly one winner on contended dom_0; all non-contended domains register once
    dom0_outcomes = [s for d, s in results + [dup_result] if d == "dom_0"]
    assert sorted(dom0_outcomes) == ["registered", "rejected"]
    for i in range(1, domain_count):
        assert dict(results)[f"dom_{i}"] == "registered"

    assert len(reg.list_metadata()) == domain_count
    assert len(reg.list_tools()) == domain_count * 3
    for i in range(domain_count):
        owner = f"dom_{i}"
        prefix = "dup0" if (owner == "dom_0" and dup_result[1] == "registered") else f"d{i}"
        for suffix in ("analyze_metric", "synthesize_alert", "generate_report"):
            assert reg.get_tool(f"{prefix}_{suffix}", domain_id=owner).meta.domain_id == owner


def test_24_late_index_duplicate_tool_rolls_back_atomically():
    reg = create_isolated_registry()
    reg.register(_make_bundle(domain_id="alpha_domain", prefix="alpha"))

    beta_base = _make_bundle(domain_id="beta_domain", prefix="beta", keywords=("beta",))
    # Indices 0 and 1 are brand-new valid beta tools; index 2 collides globally with alpha_generate_report
    colliding_report = beta_base.tools[2].model_copy(
        update={
            "meta": beta_base.tools[2].meta.model_copy(
                update={"tool_id": "alpha_generate_report", "domain_id": "beta_domain"}
            )
        }
    )
    bad_beta = beta_base.model_copy(
        update={
            "tools": (beta_base.tools[0], beta_base.tools[1], colliding_report),
            "report_tool_id": "alpha_generate_report",
        }
    )

    with pytest.raises(DomainRegistrationError, match="already registered by domain 'alpha_domain'"):
        reg.register(bad_beta)

    # New domain MUST NOT exist
    with pytest.raises(DomainNotFoundError):
        reg.get("beta_domain")
    # Neither valid tool #0 nor tool #1 may leak into global index
    for leaked_id in ("beta_analyze_metric", "beta_synthesize_alert"):
        with pytest.raises(ToolRegistryError):
            reg.get_tool(leaked_id)
    # Global listings show ONLY alpha_domain and its 3 original tools
    assert [m.id for m in reg.list_metadata()] == ["alpha_domain"]
    assert [t.tool_id for t in reg.list_tools()] == [
        "alpha_analyze_metric",
        "alpha_synthesize_alert",
        "alpha_generate_report",
    ]


def test_25_exception_hierarchy():
    assert issubclass(DomainContractError, ValueError)
    assert issubclass(DomainRegistrationError, DomainContractError)
    assert issubclass(ToolValidationError, DomainContractError)
