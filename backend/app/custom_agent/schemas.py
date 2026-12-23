"""Strict Pydantic v2 schemas for D2A Custom / Any-Domain declarative agents.

Zero arbitrary code execution, zero dynamic imports, zero circular dependencies.
All models enforce `extra="forbid"`, reject non-finite floats (NaN/Infinity),
and reject Python booleans supplied to numeric fields.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]*$")

FieldType = Literal["number", "integer", "string", "boolean", "enum", "array"]
ParamType = Literal["number", "integer", "boolean", "enum"]
RuleOperator = Literal[
    "gt",
    "gte",
    "lt",
    "lte",
    "eq",
    "ne",
    "in",
    "is_missing",
    "ratio_gte",
    "ratio_lte",
]
RuleEffect = Literal[
    "flag_positive",
    "flag_uncertainty",
    "add_finding",
    "suppress_if_missing",
]
CapabilityId = Literal[
    "validate_schema",
    "check_missing_and_uncertainty",
    "compute_numeric_ratios",
    "evaluate_declarative_rules",
    "evaluate_rubric",
    "generate_structured_report",
]
DatasetSplit = Literal["tune", "validation"]

ALLOWED_OPERATORS: frozenset[str] = frozenset(
    {"gt", "gte", "lt", "lte", "eq", "ne", "in", "is_missing", "ratio_gte", "ratio_lte"}
)
ALLOWED_CAPABILITIES: frozenset[str] = frozenset(
    {
        "validate_schema",
        "check_missing_and_uncertainty",
        "compute_numeric_ratios",
        "evaluate_declarative_rules",
        "evaluate_rubric",
        "generate_structured_report",
    }
)


class CustomSpecError(ValueError):
    """Raised when a declarative custom agent spec or plan violates safety invariants."""


def _require_slug(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned or not IDENTIFIER_RE.match(cleaned):
        raise ValueError(
            f"{field_name} '{value}' must be a lowercase slug matching {IDENTIFIER_RE.pattern}."
        )
    return cleaned


def _require_finite_number(value: Any, field_name: str) -> float | int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean.")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {type(value).__name__}.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite (NaN/Infinity rejected).")
    return value


def _check_strict_json(value: Any, field_name: str) -> Any:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be strictly JSON-serializable (NaN/Infinity rejected): {exc}"
        ) from exc
    return value


def _check_value_against_param_type(
    value: Any,
    param_type: ParamType,
    *,
    field_name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    enum_values: list[str | int | float] | None = None,
) -> Any:
    if param_type == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"{field_name} must be a boolean.")
        return value
    if param_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field_name} must be an integer (booleans/floats rejected).")
        if minimum is not None and value < minimum:
            raise ValueError(f"{field_name} ({value}) is below minimum {minimum}.")
        if maximum is not None and value > maximum:
            raise ValueError(f"{field_name} ({value}) exceeds maximum {maximum}.")
        return value
    if param_type == "number":
        num = _require_finite_number(value, field_name)
        if minimum is not None and float(num) < minimum:
            raise ValueError(f"{field_name} ({num}) is below minimum {minimum}.")
        if maximum is not None and float(num) > maximum:
            raise ValueError(f"{field_name} ({num}) exceeds maximum {maximum}.")
        return float(num)
    if param_type == "enum":
        if not enum_values:
            raise ValueError(f"{field_name} requires non-empty enum_values for type 'enum'.")
        if isinstance(value, bool) and not any(isinstance(v, bool) for v in enum_values):
            raise ValueError(f"{field_name} must match one of {enum_values}, not boolean.")
        matched = any(type(v) is type(value) and v == value for v in enum_values)
        if not matched:
            raise ValueError(f"{field_name} ({value!r}) must be one of {enum_values}.")
        return value
    raise ValueError(f"Unsupported param_type '{param_type}'.")


class FieldDefinition(BaseModel):
    """Typed declarative input or output field specification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    label: str
    field_type: FieldType
    required: bool = True
    description: str = ""
    minimum: float | None = None
    maximum: float | None = None
    enum_values: list[str | int | float] | None = None

    @field_validator("name")
    @classmethod
    def _val_name(cls, v: str) -> str:
        return _require_slug(v, "name")

    @field_validator("label")
    @classmethod
    def _val_label(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("label must be non-empty.")
        return v.strip()

    @field_validator("minimum", "maximum", mode="before")
    @classmethod
    def _val_bounds(cls, v: Any, info) -> float | None:
        if v is None:
            return None
        return float(_require_finite_number(v, info.field_name))

    @model_validator(mode="after")
    def _val_field_consistency(self) -> "FieldDefinition":
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"Field '{self.name}': minimum ({self.minimum}) > maximum ({self.maximum}).")
        if self.field_type == "enum":
            if not self.enum_values:
                raise ValueError(f"Field '{self.name}' of type 'enum' requires non-empty enum_values.")
            for item in self.enum_values:
                if isinstance(item, bool):
                    raise ValueError(f"Field '{self.name}' enum_values must not contain booleans.")
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError(f"Field '{self.name}' enum_values must be finite.")
        return self


class ParameterDefinition(BaseModel):
    """Configurable threshold or policy parameter for a custom agent."""

    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    param_type: ParamType
    default: float | int | bool | str
    minimum: float | None = None
    maximum: float | None = None
    enum_values: list[str | int | float] | None = None
    description: str = ""

    @field_validator("key")
    @classmethod
    def _val_key(cls, v: str) -> str:
        return _require_slug(v, "key")

    @field_validator("label")
    @classmethod
    def _val_label(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("label must be non-empty.")
        return v.strip()

    @field_validator("minimum", "maximum", mode="before")
    @classmethod
    def _val_bounds(cls, v: Any, info) -> float | None:
        if v is None:
            return None
        return float(_require_finite_number(v, info.field_name))

    @model_validator(mode="after")
    def _val_default_strict(self) -> "ParameterDefinition":
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"Parameter '{self.key}': minimum ({self.minimum}) > maximum ({self.maximum}).")
        if self.param_type == "enum" and self.enum_values:
            for item in self.enum_values:
                if isinstance(item, bool):
                    raise ValueError(f"Parameter '{self.key}' enum_values must not contain booleans.")
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError(f"Parameter '{self.key}' enum_values must be finite.")
        self.default = _check_value_against_param_type(
            self.default,
            self.param_type,
            field_name=f"parameter '{self.key}'.default",
            minimum=self.minimum,
            maximum=self.maximum,
            enum_values=self.enum_values,
        )
        return self


class RatioDefinition(BaseModel):
    """Safe declarative numeric ratio or delta definition."""

    model_config = ConfigDict(extra="forbid")

    name: str
    numerator: str
    denominator: str
    operation: Literal["ratio", "difference"] = "ratio"
    description: str = ""

    @field_validator("name", "numerator", "denominator")
    @classmethod
    def _val_slugs(cls, v: str, info) -> str:
        return _require_slug(v, info.field_name)


class DeclarativeRule(BaseModel):
    """Safe allowlisted rule evaluated without eval()/exec()."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    description: str
    field: str
    operator: RuleOperator
    compare_param: str | None = None
    compare_value: float | int | bool | str | list[str | int | float] | None = None
    compare_field: str | None = None
    effect: RuleEffect = "flag_positive"
    priority_label: str = "medium"

    @field_validator("rule_id", "field")
    @classmethod
    def _val_slug_req(cls, v: str, info) -> str:
        return _require_slug(v, info.field_name)

    @field_validator("compare_param", "compare_field")
    @classmethod
    def _val_slug_opt(cls, v: str | None, info) -> str | None:
        if v is None:
            return None
        return _require_slug(v, info.field_name)

    @field_validator("description")
    @classmethod
    def _val_desc(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("description must be non-empty.")
        return v.strip()

    @field_validator("compare_value", mode="before")
    @classmethod
    def _val_compare_value(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("compare_value must be finite (NaN/Infinity rejected).")
        if isinstance(v, list):
            for item in v:
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError("compare_value list entries must be finite.")
        _check_strict_json(v, "compare_value")
        return v

    @model_validator(mode="after")
    def _val_rule_operands(self) -> "DeclarativeRule":
        if self.operator not in ALLOWED_OPERATORS:
            raise ValueError(f"Unsupported operator '{self.operator}'.")

        sources = sum(
            1
            for src in (self.compare_param, self.compare_value, self.compare_field)
            if src is not None
        )
        if self.operator == "is_missing":
            return self
        if sources != 1:
            raise ValueError(
                f"Rule '{self.rule_id}' with operator '{self.operator}' must specify exactly one "
                "of compare_param, compare_value, or compare_field."
            )
        if self.operator in ("gt", "gte", "lt", "lte", "ratio_gte", "ratio_lte"):
            if self.compare_value is not None:
                _require_finite_number(self.compare_value, f"rule '{self.rule_id}'.compare_value")
        if self.operator == "in" and self.compare_value is not None:
            if not isinstance(self.compare_value, list) or not self.compare_value:
                raise ValueError(
                    f"Rule '{self.rule_id}' with operator 'in' requires a non-empty list compare_value."
                )
        return self


class CapabilityStep(BaseModel):
    """Single step in a custom agent's declarative execution DAG."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    order: int = Field(ge=1)
    capability_id: CapabilityId
    depends_on: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("step_id")
    @classmethod
    def _val_step_id(cls, v: str) -> str:
        return _require_slug(v, "step_id")

    @field_validator("depends_on")
    @classmethod
    def _val_deps(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in v:
            dep = _require_slug(item, "depends_on")
            if dep in seen:
                raise ValueError(f"Duplicate dependency '{dep}'.")
            seen.add(dep)
            cleaned.append(dep)
        return cleaned

    @field_validator("config")
    @classmethod
    def _val_cfg(cls, v: dict[str, Any]) -> dict[str, Any]:
        return _check_strict_json(v, "config")

    @model_validator(mode="after")
    def _val_no_self_dep(self) -> "CapabilityStep":
        if self.step_id in self.depends_on:
            raise ValueError(f"Step '{self.step_id}' cannot depend on itself.")
        return self


def plan_capability_execution(steps: list[CapabilityStep]) -> list[CapabilityStep]:
    """Deterministically order CapabilityStep items using Kahn's topological sort.

    Rejects missing references, duplicate step_ids, self-dependencies, and cycles.
    """
    if not steps:
        raise CustomSpecError("capabilities_plan must contain at least one step.")

    step_map: dict[str, CapabilityStep] = {}
    for step in steps:
        if step.step_id in step_map:
            raise CustomSpecError(f"Duplicate step_id '{step.step_id}' in capabilities_plan.")
        if step.capability_id not in ALLOWED_CAPABILITIES:
            raise CustomSpecError(f"Unsupported capability_id '{step.capability_id}'.")
        step_map[step.step_id] = step

    in_degree: dict[str, int] = {sid: 0 for sid in step_map}
    dependents: dict[str, list[str]] = {sid: [] for sid in step_map}

    for step in steps:
        for dep in step.depends_on:
            if dep not in step_map:
                raise CustomSpecError(
                    f"Step '{step.step_id}' depends on unknown step_id '{dep}'."
                )
            in_degree[step.step_id] += 1
            dependents[dep].append(step.step_id)

    # Deterministic tie-breaking by (order, step_id)
    ready = sorted(
        [sid for sid, deg in in_degree.items() if deg == 0],
        key=lambda sid: (step_map[sid].order, sid),
    )
    ordered: list[CapabilityStep] = []
    while ready:
        current = ready.pop(0)
        ordered.append(step_map[current])
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda sid: (step_map[sid].order, sid))

    if len(ordered) != len(step_map):
        remaining = sorted(set(step_map.keys()) - {s.step_id for s in ordered})
        raise CustomSpecError(
            f"Cyclic dependency detected in capabilities_plan involving: {', '.join(remaining)}."
        )
    return ordered


class CustomSpecProfile(BaseModel):
    """Complete declarative specification powering Any-Domain custom agents."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    entity_id_field: str
    entity_name_field: str = ""
    target_label_field: str
    positive_label: str = "Flagged"
    negative_label: str = "Clear"
    input_fields: list[FieldDefinition] = Field(min_length=1)
    output_fields: list[FieldDefinition] = Field(min_length=1)
    parameters: list[ParameterDefinition] = Field(default_factory=list)
    ratio_definitions: list[RatioDefinition] = Field(default_factory=list)
    rules: list[DeclarativeRule] = Field(default_factory=list)
    capabilities_plan: list[CapabilityStep] = Field(min_length=1)
    unsupported_requirements: list[str] = Field(default_factory=list)
    external_integration_disclosure: str = ""
    dataset_disclosure: str = ""

    @field_validator("entity_id_field", "target_label_field")
    @classmethod
    def _val_req_slug(cls, v: str, info) -> str:
        return _require_slug(v, info.field_name)

    @field_validator("entity_name_field")
    @classmethod
    def _val_opt_slug(cls, v: str) -> str:
        if not v:
            return ""
        return _require_slug(v, "entity_name_field")

    @model_validator(mode="after")
    def _val_cross_references(self) -> "CustomSpecProfile":
        # Unique input/output field names
        input_names = [f.name for f in self.input_fields]
        if len(input_names) != len(set(input_names)):
            raise ValueError("Duplicate field name in input_fields.")
        output_names = [f.name for f in self.output_fields]
        if len(output_names) != len(set(output_names)):
            raise ValueError("Duplicate field name in output_fields.")

        if self.entity_id_field not in input_names:
            raise ValueError(
                f"entity_id_field '{self.entity_id_field}' must be declared in input_fields."
            )
        if self.entity_name_field and self.entity_name_field not in input_names:
            raise ValueError(
                f"entity_name_field '{self.entity_name_field}' must be declared in input_fields."
            )

        # Unique parameters
        param_map: dict[str, ParameterDefinition] = {}
        for param in self.parameters:
            if param.key in param_map:
                raise ValueError(f"Duplicate parameter key '{param.key}'.")
            param_map[param.key] = param

        # Unique ratio definitions referencing known input fields
        ratio_names: set[str] = set()
        for rdef in self.ratio_definitions:
            if rdef.name in ratio_names:
                raise ValueError(f"Duplicate ratio definition name '{rdef.name}'.")
            if rdef.numerator not in input_names:
                raise ValueError(f"Ratio '{rdef.name}' numerator '{rdef.numerator}' not in input_fields.")
            if rdef.denominator not in input_names:
                raise ValueError(f"Ratio '{rdef.name}' denominator '{rdef.denominator}' not in input_fields.")
            ratio_names.add(rdef.name)

        # Unique rules & compare_param/compare_field validation
        rule_ids: set[str] = set()
        numeric_operators = {"gt", "gte", "lt", "lte", "ratio_gte", "ratio_lte"}
        for rule in self.rules:
            if rule.rule_id in rule_ids:
                raise ValueError(f"Duplicate rule_id '{rule.rule_id}'.")
            rule_ids.add(rule.rule_id)

            if rule.compare_param is not None:
                if rule.compare_param not in param_map:
                    raise ValueError(
                        f"Rule '{rule.rule_id}' references unknown compare_param '{rule.compare_param}'."
                    )
                p = param_map[rule.compare_param]
                if rule.operator in numeric_operators and p.param_type not in ("number", "integer"):
                    raise ValueError(
                        f"Rule '{rule.rule_id}' uses numeric operator '{rule.operator}' "
                        f"with non-numeric parameter '{p.key}' (type={p.param_type})."
                    )
            if rule.compare_field is not None and rule.compare_field not in input_names and rule.compare_field not in ratio_names:
                raise ValueError(
                    f"Rule '{rule.rule_id}' references unknown compare_field '{rule.compare_field}'."
                )

        # Validate capability DAG (missing refs, duplicates, cycles)
        plan_capability_execution(self.capabilities_plan)
        return self


def uncertainty_handled_missing_fields(profile: CustomSpecProfile) -> set[str]:
    """Return input field names explicitly covered by an is_missing -> flag_uncertainty rule.

    `entity_id_field` is always excluded so record identity remains strictly required.
    """
    declared_inputs = {f.name for f in profile.input_fields}
    handled = {
        rule.field
        for rule in profile.rules
        if rule.operator == "is_missing"
        and rule.effect == "flag_uncertainty"
        and rule.field in declared_inputs
    }
    handled.discard(profile.entity_id_field)
    return handled


class DatasetRowError(BaseModel):
    """Structured validation error tied to a single dataset row/field."""

    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(ge=0)
    case_id: str | None = None
    field: str | None = None
    error_type: str
    message: str


class DatasetCaseRecord(BaseModel):
    """Single preserved dataset row with separated raw, normalized, and display views."""

    model_config = ConfigDict(extra="forbid")

    row_index: int = Field(ge=0)
    case_id: str
    valid: bool
    raw_record: dict[str, Any]
    normalized_record: dict[str, Any]
    display_record: dict[str, Any]
    label: bool | None = None
    split: DatasetSplit | None = None
    missing_fields: list[str] = Field(default_factory=list)
    errors: list[DatasetRowError] = Field(default_factory=list)


class DatasetValidationResult(BaseModel):
    """Complete CSV/JSON dataset validation result preserving every input row."""

    model_config = ConfigDict(extra="forbid")

    source_format: Literal["csv", "json"]
    source_type: Literal["user_uploaded", "synthetic_generated"] = "user_uploaded"
    schema_version: str = "1.0"
    raw_payload: str
    total_rows: int = Field(ge=0)
    valid_rows: int = Field(ge=0)
    invalid_rows: int = Field(ge=0)
    columns_detected: list[str] = Field(default_factory=list)
    execution_ready: bool
    dataset_fingerprint: str
    split_counts: dict[str, int] = Field(default_factory=dict)
    split_strategy: str = "none"
    split_disclosure: str = ""
    rows: list[DatasetCaseRecord] = Field(default_factory=list)
    errors: list[DatasetRowError] = Field(default_factory=list)
    disclosure: str = ""
