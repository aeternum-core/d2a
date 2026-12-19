"""Declarative Custom / Any-Domain agent package (Stage 2E-1)."""

from app.custom_agent.capabilities import CAPABILITY_DISPATCH, OPERATOR_DISPATCH
from app.custom_agent.dataset import (
    MAX_DATASET_BYTES,
    MAX_DATASET_COLUMNS,
    MAX_DATASET_ROWS,
    assign_dataset_splits,
    compute_dataset_fingerprint,
    parse_and_validate_dataset,
)
from app.custom_agent.engine import resolve_parameters, run_custom_agent_case
from app.custom_agent.schemas import (
    ALLOWED_CAPABILITIES,
    ALLOWED_OPERATORS,
    CapabilityStep,
    CustomSpecError,
    CustomSpecProfile,
    DatasetCaseRecord,
    DatasetRowError,
    DatasetValidationResult,
    DeclarativeRule,
    FieldDefinition,
    ParameterDefinition,
    RatioDefinition,
    plan_capability_execution,
)

__all__ = [
    "ALLOWED_CAPABILITIES",
    "ALLOWED_OPERATORS",
    "CAPABILITY_DISPATCH",
    "CapabilityStep",
    "CustomSpecError",
    "CustomSpecProfile",
    "DatasetCaseRecord",
    "DatasetRowError",
    "DatasetValidationResult",
    "DeclarativeRule",
    "FieldDefinition",
    "MAX_DATASET_BYTES",
    "MAX_DATASET_COLUMNS",
    "MAX_DATASET_ROWS",
    "OPERATOR_DISPATCH",
    "ParameterDefinition",
    "RatioDefinition",
    "assign_dataset_splits",
    "compute_dataset_fingerprint",
    "parse_and_validate_dataset",
    "plan_capability_execution",
    "resolve_parameters",
    "run_custom_agent_case",
]
