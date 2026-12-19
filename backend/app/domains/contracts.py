"""Strict Pydantic v2 contracts for D2A domain plugins and registries.

Trusted Python callables and Pydantic schema classes stay strictly on internal
runtime models (ToolPlugin, EvaluationConfig, DomainOptimizationHooks,
DomainBundle) and are NEVER serialized by to_public_metadata().
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable, Literal, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ToolStage = Literal["analyze", "synthesize", "report"]


# ============================================================================
# Exceptions
# ============================================================================

class DomainContractError(ValueError):
    """Base error for domain or tool contract violations."""


class DomainRegistrationError(DomainContractError):
    """Raised when a domain bundle or tool registration is invalid or duplicated."""


class DomainNotFoundError(KeyError):
    """Raised when an unknown domain identifier is requested."""


class ToolRegistryError(KeyError):
    """Raised when a tool is unknown or violates domain ownership constraints."""


class ToolValidationError(DomainContractError):
    """Raised when tool input or output fails strict schema validation."""

    def __init__(
        self,
        message: str,
        *,
        tool_id: str,
        phase: Literal["input", "output"],
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_id = tool_id
        self.phase = phase
        self.details = details or []


class ToolExecutionError(RuntimeError):
    """Raised when an explicitly registered tool handler fails during execution."""

    def __init__(
        self,
        message: str,
        *,
        tool_id: str,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_id = tool_id
        self.phase: Literal["execution"] = "execution"
        self.cause = cause


class ExecutionPlanError(DomainContractError):
    """Raised when tool dependency validation or topological planning fails."""


# ============================================================================
# Shared Validation Helpers
# ============================================================================

def _require_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned or not IDENTIFIER_RE.match(cleaned):
        raise ValueError(
            f"{field_name} '{value}' must be a non-empty lowercase slug matching "
            f"{IDENTIFIER_RE.pattern}."
        )
    return cleaned


def _require_non_empty_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_non_empty_tuple(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        val = _require_non_empty_text(item, field_name)
        key = val.lower()
        if key in seen:
            raise ValueError(f"{field_name} contains duplicate entry '{val}'.")
        seen.add(key)
        cleaned.append(val)
    return tuple(cleaned)


def _check_json_serializable(value: Any, field_name: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be strictly JSON-serializable (NaN/Infinity rejected): {exc}"
        ) from exc
    return value


def _allowed_field_keys(model_cls: type[BaseModel]) -> set[str]:
    allowed: set[str] = set()
    for name, field_info in model_cls.model_fields.items():
        allowed.add(name)
        if field_info.alias:
            allowed.add(field_info.alias)
        if field_info.validation_alias and isinstance(field_info.validation_alias, str):
            allowed.add(field_info.validation_alias)
    return allowed


def _is_strictly_numeric_schema(prop: dict[str, Any]) -> bool:
    """Return True if a JSON schema property accepts number/integer and NOT boolean."""
    if not isinstance(prop, dict):
        return False
    if "enum" in prop or "const" in prop:
        return False
    prop_type = prop.get("type")
    if prop_type in ("number", "integer"):
        return True
    if isinstance(prop_type, list):
        return "boolean" not in prop_type and any(t in ("number", "integer") for t in prop_type)
    for comb in ("anyOf", "oneOf"):
        variants = prop.get(comb)
        if isinstance(variants, list):
            types = [v.get("type") for v in variants if isinstance(v, dict)]
            if "boolean" not in types and any(t in ("number", "integer") for t in types):
                return True
    return False


def _reject_bool_for_numeric_fields(
    model_cls: type[BaseModel],
    payload: dict[str, Any],
    *,
    tool_id: str,
    phase: Literal["input", "output"],
) -> None:
    """Reject Python bool values passed to numeric (float/int) fields."""
    props = (model_cls.model_json_schema().get("properties") or {})
    bad_fields: list[str] = []
    for name, field_info in model_cls.model_fields.items():
        keys = [name]
        if field_info.alias:
            keys.append(field_info.alias)
        prop = props.get(name) or {}
        if not _is_strictly_numeric_schema(prop):
            continue
        for key in keys:
            if key in payload and isinstance(payload[key], bool):
                bad_fields.append(key)
    if bad_fields:
        raise ToolValidationError(
            f"Tool '{tool_id}' {phase} rejected boolean value for numeric field(s): "
            f"{', '.join(sorted(set(bad_fields)))}.",
            tool_id=tool_id,
            phase=phase,
            details=[{"type": "numeric_bool_forbidden", "loc": [k]} for k in sorted(set(bad_fields))],
        )


def validate_model_payload(
    model_cls: type[BaseModel],
    payload: Any,
    *,
    tool_id: str,
    phase: Literal["input", "output"],
    reject_bool_for_numeric: bool = False,
) -> dict[str, Any]:
    """Validate a raw dict against a Pydantic v2 model without silently dropping keys.

    Note: Pydantic models compiled without extra='forbid' would normally discard
    unknown keys silently; this check rejects unexpected keys unless the model
    explicitly sets extra='allow'.

    When reject_bool_for_numeric=True, Python booleans are rejected for numeric
    (float/int) fields while legitimate ints remain accepted for floats.
    """
    if not isinstance(payload, dict):
        raise ToolValidationError(
            f"Tool '{tool_id}' {phase} must be a dict, got {type(payload).__name__}.",
            tool_id=tool_id,
            phase=phase,
        )

    extra_policy = model_cls.model_config.get("extra")
    if extra_policy != "allow":
        unknown = sorted(set(payload.keys()) - _allowed_field_keys(model_cls))
        if unknown:
            raise ToolValidationError(
                f"Tool '{tool_id}' {phase} contains unexpected field(s): {', '.join(unknown)}.",
                tool_id=tool_id,
                phase=phase,
                details=[{"type": "extra_forbidden", "loc": [k]} for k in unknown],
            )

    if reject_bool_for_numeric:
        _reject_bool_for_numeric_fields(model_cls, payload, tool_id=tool_id, phase=phase)

    try:
        validated = model_cls.model_validate(payload)
    except ValidationError as exc:
        raise ToolValidationError(
            f"Tool '{tool_id}' {phase} validation failed: {exc}",
            tool_id=tool_id,
            phase=phase,
            details=list(exc.errors(include_url=False)),
        ) from exc

    return validated.model_dump()


# ============================================================================
# Public JSON-Serializable Metadata Models
# ============================================================================

class ToolMetadata(BaseModel):
    """Public, JSON-serializable tool descriptor (contains NO callables).

    Dependency semantics:
    - depends_on lists explicit upstream tool_ids within the SAME domain that
      must complete successfully before this tool may execute.
    - Self-dependencies, missing/cross-domain references, and cycles are rejected.
    - Execution order is computed deterministically via topological sort, NOT
      assumed from tuple position.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_id: str
    name: str
    description: str
    domain_id: str
    stage: ToolStage
    capability_tags: tuple[str, ...] = Field(min_length=1)
    domain_tags: tuple[str, ...] = ()
    input_fields: tuple[str, ...] = ()
    output_fields: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool_id")
    @classmethod
    def _val_tool_id(cls, v: str) -> str:
        return _require_identifier(v, "tool_id")

    @field_validator("domain_id")
    @classmethod
    def _val_domain_id(cls, v: str) -> str:
        return _require_identifier(v, "domain_id")

    @field_validator("depends_on")
    @classmethod
    def _val_depends_on(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in v:
            dep_id = _require_identifier(item, "depends_on")
            if dep_id in seen:
                raise ValueError(f"depends_on contains duplicate tool_id '{dep_id}'.")
            seen.add(dep_id)
            cleaned.append(dep_id)
        return tuple(cleaned)

    @model_validator(mode="after")
    def _val_no_self_dependency(self) -> "ToolMetadata":
        if self.tool_id in self.depends_on:
            raise ValueError(f"Tool '{self.tool_id}' cannot depend on itself.")
        return self

    @field_validator("name", "description")
    @classmethod
    def _val_required_text(cls, v: str, info) -> str:
        return _require_non_empty_text(v, info.field_name)

    @field_validator("capability_tags")
    @classmethod
    def _val_capabilities(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = _validate_non_empty_tuple(v, "capability_tags")
        if not cleaned:
            raise ValueError("capability_tags must contain at least one tag.")
        return cleaned

    @field_validator("domain_tags", "input_fields", "output_fields")
    @classmethod
    def _val_string_tuples(cls, v: tuple[str, ...], info) -> tuple[str, ...]:
        return _validate_non_empty_tuple(v, info.field_name)

    @field_validator("metadata")
    @classmethod
    def _val_metadata_json(cls, v: dict[str, Any]) -> dict[str, Any]:
        _check_json_serializable(v, "metadata")
        return copy.deepcopy(v)


class LabelConfig(BaseModel):
    """Maps a domain's dataset fields and display labels onto D2A's binary traces."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ground_truth_field: str
    predicted_label_field: str
    entity_id_field: str
    entity_name_field: str = ""
    positive_label: str = "Positive"
    negative_label: str = "Negative"
    critical_input_fields: tuple[str, ...] = ()
    missing_flag_keys: tuple[str, ...] = ()

    @field_validator(
        "ground_truth_field",
        "predicted_label_field",
        "entity_id_field",
        "positive_label",
        "negative_label",
    )
    @classmethod
    def _val_required_text(cls, v: str, info) -> str:
        return _require_non_empty_text(v, info.field_name)

    @field_validator("critical_input_fields", "missing_flag_keys")
    @classmethod
    def _val_field_tuples(cls, v: tuple[str, ...], info) -> tuple[str, ...]:
        return _validate_non_empty_tuple(v, info.field_name)


class DomainMetadata(BaseModel):
    """Public JSON-serializable domain metadata safe for REST API exposure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    description: str
    capabilities: tuple[str, ...]
    demo_prompt: str
    example_feedback: str = ""
    dataset_name: str
    dataset_case_count: int = Field(ge=0)
    dataset_disclosure: str = ""
    label_positive: str
    label_negative: str
    tools: tuple[ToolMetadata, ...]
    threshold_fields: tuple[dict[str, Any], ...] = ()
    default_v1_thresholds: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _val_id(cls, v: str) -> str:
        return _require_identifier(v, "id")

    @field_validator("default_v1_thresholds")
    @classmethod
    def _val_pub_thresholds(cls, v: dict[str, Any]) -> dict[str, Any]:
        _check_json_serializable(v, "default_v1_thresholds")
        return copy.deepcopy(v)

    @field_validator("threshold_fields")
    @classmethod
    def _val_pub_threshold_fields(cls, v: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
        cleaned = copy.deepcopy(v)
        _check_json_serializable(list(cleaned), "threshold_fields")
        return cleaned


def extract_public_threshold_fields(
    thresholds_schema: type[BaseModel],
    default_values: dict[str, Any],
) -> tuple[dict[str, Any], ...]:
    """Extract safe, UI-ready field descriptors from a Pydantic threshold schema.

    Never exposes Python classes, validators, callables, or internal $defs.
    """
    raw_schema = thresholds_schema.model_json_schema()
    properties = raw_schema.get("properties") or {}
    descriptors: list[dict[str, Any]] = []

    for key, prop in properties.items():
        if not isinstance(prop, dict):
            continue
        raw_type = prop.get("type")
        enum_vals = prop.get("enum")
        configurable = True
        if isinstance(enum_vals, list) and enum_vals:
            field_type = "enum"
        elif raw_type == "boolean":
            field_type = "boolean"
        elif raw_type == "integer":
            field_type = "integer"
        elif raw_type == "number":
            field_type = "number"
        else:
            field_type = "readonly"
            configurable = False

        label = prop.get("title") or key.replace("_", " ").title()
        # Avoid Pydantic auto-title when identical to raw snake_case without spaces
        if isinstance(label, str) and "_" in label:
            label = label.replace("_", " ").title()

        desc_entry: dict[str, Any] = {
            "key": key,
            "label": str(label),
            "description": str(prop.get("description") or ""),
            "type": field_type,
            "configurable": configurable,
            "default": copy.deepcopy(default_values.get(key, prop.get("default"))),
            "minimum": prop.get("minimum"),
            "maximum": prop.get("maximum"),
            "enum_values": copy.deepcopy(enum_vals) if isinstance(enum_vals, list) else None,
        }
        descriptors.append(desc_entry)

    return tuple(descriptors)


# ============================================================================
# Internal Runtime Plugin & Bundle Contracts
# ============================================================================

class ToolPlugin(BaseModel):
    """Executable, explicitly registered deterministic tool plugin."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)

    meta: ToolMetadata
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    payload_builder: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], dict[str, Any]]

    @model_validator(mode="after")
    def _val_runtime_fields(self) -> "ToolPlugin":
        if not (isinstance(self.input_schema, type) and issubclass(self.input_schema, BaseModel)):
            raise ValueError("input_schema must be a Pydantic BaseModel subclass.")
        if not (isinstance(self.output_schema, type) and issubclass(self.output_schema, BaseModel)):
            raise ValueError("output_schema must be a Pydantic BaseModel subclass.")
        if not callable(self.handler):
            raise ValueError("handler must be callable.")
        if not callable(self.payload_builder):
            raise ValueError("payload_builder must be callable.")
        return self

    def execute(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        """Validate input, run trusted handler, and validate output strictly."""
        validated_input = validate_model_payload(
            self.input_schema,
            raw_payload,
            tool_id=self.meta.tool_id,
            phase="input",
        )
        try:
            raw_output = self.handler(validated_input)
        except ToolValidationError:
            raise
        except Exception as exc:
            raise ToolExecutionError(
                f"Tool '{self.meta.tool_id}' handler failed: {exc}",
                tool_id=self.meta.tool_id,
                cause=exc,
            ) from exc

        return validate_model_payload(
            self.output_schema,
            raw_output,
            tool_id=self.meta.tool_id,
            phase="output",
        )


class EvaluationConfig(BaseModel):
    """Domain-specific evaluation criteria generation and schema defaults."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)

    default_required_output_keys: tuple[str, ...] = Field(min_length=1)
    deterministic_criteria_builder: Callable[[list[str]], list[Any]]
    min_evidence_refs: int = Field(default=4, ge=0)

    @field_validator("default_required_output_keys")
    @classmethod
    def _val_keys(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = _validate_non_empty_tuple(v, "default_required_output_keys")
        if not cleaned:
            raise ValueError("default_required_output_keys must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _val_builder(self) -> "EvaluationConfig":
        if not callable(self.deterministic_criteria_builder):
            raise ValueError("deterministic_criteria_builder must be callable.")
        return self


class DomainOptimizationHooks(BaseModel):
    """Domain-specific trace compaction, diagnosis, and V2 proposal hooks."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)

    extract_compact_trace: Callable[[dict[str, Any]], dict[str, Any]]
    diagnose_failures: Callable[..., Any]
    propose_next_version: Callable[..., dict[str, Any]]
    decision_rule_threshold_keys: frozenset[str] = Field(default_factory=frozenset)

    @model_validator(mode="after")
    def _val_callables(self) -> "DomainOptimizationHooks":
        for attr in ("extract_compact_trace", "diagnose_failures", "propose_next_version"):
            if not callable(getattr(self, attr)):
                raise ValueError(f"{attr} must be callable.")
        return self


class DomainBundle(BaseModel):
    """Complete, self-contained registration unit for one D2A domain."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)

    id: str
    name: str
    description: str
    capabilities: tuple[str, ...] = Field(min_length=1)
    demo_prompt: str
    example_feedback: str = ""
    default_agent_name: str
    dataset_name: str
    dataset_disclosure: str
    tools: tuple[ToolPlugin, ...] = Field(min_length=1)
    synthesis_tool_id: str
    report_tool_id: str
    thresholds_schema: type[BaseModel]
    default_v1_thresholds: dict[str, Any]
    v1_instructions: str
    v1_decision_rules: tuple[str, ...] = ()
    v1_input_schema: dict[str, Any] = Field(default_factory=dict)
    v1_output_schema: dict[str, Any] = Field(default_factory=dict)
    domain_keywords: tuple[str, ...] = ()
    build_deterministic_understanding: Callable[[str], Any]
    dataset_loader: Callable[[], tuple[dict[str, Any], list[BaseModel]]]
    label_config: LabelConfig
    evaluation_config: EvaluationConfig
    optimization_hooks: DomainOptimizationHooks

    @field_validator("id", "synthesis_tool_id", "report_tool_id")
    @classmethod
    def _val_ids(cls, v: str, info) -> str:
        return _require_identifier(v, info.field_name)

    @field_validator(
        "name",
        "description",
        "demo_prompt",
        "default_agent_name",
        "dataset_name",
        "dataset_disclosure",
        "v1_instructions",
    )
    @classmethod
    def _val_non_empty(cls, v: str, info) -> str:
        return _require_non_empty_text(v, info.field_name)

    @field_validator("capabilities")
    @classmethod
    def _val_capabilities(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = _validate_non_empty_tuple(v, "capabilities")
        if not cleaned:
            raise ValueError("capabilities must contain at least one entry.")
        return cleaned

    @field_validator("domain_keywords")
    @classmethod
    def _val_keywords(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_non_empty_tuple(v, "domain_keywords")

    @field_validator("default_v1_thresholds")
    @classmethod
    def _val_default_thresholds_copy(cls, v: dict[str, Any]) -> dict[str, Any]:
        _check_json_serializable(v, "default_v1_thresholds")
        return copy.deepcopy(v)

    @field_validator("v1_input_schema", "v1_output_schema")
    @classmethod
    def _val_schemas_json(cls, v: dict[str, Any], info) -> dict[str, Any]:
        _check_json_serializable(v, info.field_name)
        return copy.deepcopy(v)

    @model_validator(mode="after")
    def _val_bundle_integrity(self) -> "DomainBundle":
        validate_bundle_invariants(self)
        return self

    def clone_detached(self) -> "DomainBundle":
        """Return a copy with detached nested dicts/metadata, preserving callables and schemas."""
        cloned_tools = tuple(clone_tool_plugin(plugin) for plugin in self.tools)
        return self.model_copy(
            update={
                "tools": cloned_tools,
                "default_v1_thresholds": copy.deepcopy(self.default_v1_thresholds),
                "v1_input_schema": copy.deepcopy(self.v1_input_schema),
                "v1_output_schema": copy.deepcopy(self.v1_output_schema),
            }
        )

    def to_public_metadata(self, *, dataset_case_count: int = 0) -> DomainMetadata:
        """Return strictly JSON-serializable metadata (no callables or schema classes)."""
        return DomainMetadata(
            id=self.id,
            name=self.name,
            description=self.description,
            capabilities=tuple(self.capabilities),
            demo_prompt=self.demo_prompt,
            example_feedback=self.example_feedback,
            dataset_name=self.dataset_name,
            dataset_case_count=dataset_case_count,
            dataset_disclosure=self.dataset_disclosure,
            label_positive=self.label_config.positive_label,
            label_negative=self.label_config.negative_label,
            tools=tuple(t.meta.model_copy(deep=True) for t in self.tools),
            threshold_fields=extract_public_threshold_fields(
                self.thresholds_schema, self.default_v1_thresholds
            ),
            default_v1_thresholds=copy.deepcopy(self.default_v1_thresholds),
        )


def plan_tool_execution(
    tools: Sequence[ToolPlugin],
    selected_tool_ids: Sequence[str] | None = None,
    *,
    domain_id: str | None = None,
) -> tuple[ToolPlugin, ...]:
    """Compute a deterministic topological execution plan from explicit depends_on edges.

    Validates:
    - All tools belong to domain_id (when provided).
    - No self-dependencies.
    - No missing or cross-domain dependency references.
    - If selected_tool_ids is specified, all upstream depends_on targets must also be selected.
    - No circular dependencies.

    Tie-breaking uses the tool's declaration index in `tools` for deterministic output.
    """
    import heapq

    if not tools:
        raise ExecutionPlanError("Cannot build execution plan from an empty tool collection.")

    tool_map: dict[str, ToolPlugin] = {}
    order_index: dict[str, int] = {}
    for idx, plugin in enumerate(tools):
        tid = plugin.meta.tool_id
        if domain_id is not None and plugin.meta.domain_id != domain_id:
            raise ExecutionPlanError(
                f"Tool '{tid}' belongs to domain '{plugin.meta.domain_id}', "
                f"not requested domain '{domain_id}'."
            )
        if tid in tool_map:
            raise ExecutionPlanError(f"Duplicate tool_id '{tid}' encountered during dependency planning.")
        tool_map[tid] = plugin
        order_index[tid] = idx

    if selected_tool_ids is None:
        target_ids = list(tool_map.keys())
    else:
        target_ids = []
        seen_sel: set[str] = set()
        for tid in selected_tool_ids:
            if tid not in tool_map:
                raise ExecutionPlanError(
                    f"Selected tool '{tid}' is not registered"
                    + (f" in domain '{domain_id}'." if domain_id else ".")
                )
            if tid not in seen_sel:
                seen_sel.add(tid)
                target_ids.append(tid)
        if not target_ids:
            raise ExecutionPlanError("No valid tools selected for execution plan.")

    target_set = set(target_ids)
    in_degree: dict[str, int] = {tid: 0 for tid in target_ids}
    dependents: dict[str, list[str]] = {tid: [] for tid in target_ids}

    for tid in target_ids:
        plugin = tool_map[tid]
        for dep in plugin.meta.depends_on:
            if dep == tid:
                raise ExecutionPlanError(f"Tool '{tid}' declares a self-dependency.")
            if dep not in tool_map:
                raise ExecutionPlanError(
                    f"Tool '{tid}' depends on unknown or cross-domain tool '{dep}'"
                    + (f" (expected domain '{domain_id}')." if domain_id else ".")
                )
            if dep not in target_set:
                raise ExecutionPlanError(
                    f"Tool '{tid}' requires upstream dependency '{dep}', which is not in the selected tool set."
                )
            dependents[dep].append(tid)
            in_degree[tid] += 1

    # Deterministic Kahn's algorithm using (declaration_index, tool_id) min-heap
    heap: list[tuple[int, str]] = [
        (order_index[tid], tid) for tid in target_ids if in_degree[tid] == 0
    ]
    heapq.heapify(heap)
    ordered_ids: list[str] = []

    while heap:
        _, current = heapq.heappop(heap)
        ordered_ids.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, (order_index[nxt], nxt))

    if len(ordered_ids) != len(target_ids):
        remaining = sorted(tid for tid, deg in in_degree.items() if deg > 0)
        raise ExecutionPlanError(
            f"Circular tool dependency detected involving: {', '.join(remaining)}."
        )

    return tuple(tool_map[tid] for tid in ordered_ids)


def clone_tool_plugin(plugin: ToolPlugin) -> ToolPlugin:
    """Return a copy of ToolPlugin with deep-copied ToolMetadata, preserving callables/schemas."""
    meta = plugin.meta
    detached_meta = meta.model_copy(update={"metadata": copy.deepcopy(meta.metadata)})
    return plugin.model_copy(update={"meta": detached_meta})


def validate_bundle_invariants(bundle: DomainBundle) -> None:
    """Validate DomainBundle structural, ownership, stage, JSON, and threshold invariants.

    Shared by DomainBundle._val_bundle_integrity() and DomainRegistry.register()
    so instances mutated via model_copy(update=...) cannot bypass validation.
    """
    _require_identifier(bundle.id, "id")
    _require_identifier(bundle.synthesis_tool_id, "synthesis_tool_id")
    _require_identifier(bundle.report_tool_id, "report_tool_id")

    if not (isinstance(bundle.thresholds_schema, type) and issubclass(bundle.thresholds_schema, BaseModel)):
        raise ValueError("thresholds_schema must be a Pydantic BaseModel subclass.")
    if not callable(bundle.build_deterministic_understanding):
        raise ValueError("build_deterministic_understanding must be callable.")
    if not callable(bundle.dataset_loader):
        raise ValueError("dataset_loader must be callable.")
    if not bundle.tools:
        raise ValueError(f"Domain bundle '{bundle.id}' must declare at least one tool.")

    valid_stages = ("analyze", "synthesize", "report")
    tool_map: dict[str, ToolPlugin] = {}
    for plugin in bundle.tools:
        if not isinstance(plugin, ToolPlugin):
            raise ValueError(f"Expected ToolPlugin in bundle '{bundle.id}', got {type(plugin).__name__}.")
        tid = _require_identifier(plugin.meta.tool_id, "tool_id")
        if plugin.meta.stage not in valid_stages:
            raise ValueError(f"Tool '{tid}' has invalid stage '{plugin.meta.stage}'.")
        if plugin.meta.domain_id != bundle.id:
            raise ValueError(
                f"Tool '{tid}' declares domain_id='{plugin.meta.domain_id}', "
                f"which does not match bundle id='{bundle.id}'."
            )
        if tid in tool_map:
            raise ValueError(f"Duplicate tool_id '{tid}' in domain bundle '{bundle.id}'.")
        _check_json_serializable(plugin.meta.metadata, f"tool '{tid}' metadata")
        tool_map[tid] = plugin

    synth = tool_map.get(bundle.synthesis_tool_id)
    if synth is None:
        raise ValueError(
            f"synthesis_tool_id '{bundle.synthesis_tool_id}' is not registered in domain '{bundle.id}'."
        )
    if synth.meta.stage != "synthesize":
        raise ValueError(
            f"synthesis_tool_id '{bundle.synthesis_tool_id}' must declare stage='synthesize', "
            f"got '{synth.meta.stage}'."
        )

    report = tool_map.get(bundle.report_tool_id)
    if report is None:
        raise ValueError(
            f"report_tool_id '{bundle.report_tool_id}' is not registered in domain '{bundle.id}'."
        )
    if report.meta.stage != "report":
        raise ValueError(
            f"report_tool_id '{bundle.report_tool_id}' must declare stage='report', "
            f"got '{report.meta.stage}'."
        )

    _check_json_serializable(bundle.default_v1_thresholds, "default_v1_thresholds")
    _check_json_serializable(bundle.v1_input_schema, "v1_input_schema")
    _check_json_serializable(bundle.v1_output_schema, "v1_output_schema")

    # Validate explicit tool dependency DAG (missing, cross-domain, self, cycles)
    plan_tool_execution(bundle.tools, domain_id=bundle.id)

    try:
        validate_model_payload(
            bundle.thresholds_schema,
            bundle.default_v1_thresholds,
            tool_id=f"{bundle.id}:default_v1_thresholds",
            phase="input",
            reject_bool_for_numeric=True,
        )
    except ToolValidationError as exc:
        raise ValueError(
            f"Invalid default_v1_thresholds for domain '{bundle.id}': {exc}"
        ) from exc
