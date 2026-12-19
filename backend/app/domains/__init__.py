"""Domain-agnostic capability-tagged plugin contracts and explicit registry.

Phase 2B adds the Waterlogging and Cold Chain domain bundles plus explicit
bootstrap helpers (zero silent import-time registration).
"""

from app.domains.bootstrap import (
    create_default_registry,
    get_app_registry,
    init_app_registry,
    register_default_domains,
    reset_app_registry,
)
from app.domains.cold_chain import build_cold_chain_bundle
from app.domains.contracts import (
    DomainBundle,
    DomainContractError,
    DomainMetadata,
    DomainNotFoundError,
    DomainOptimizationHooks,
    DomainRegistrationError,
    EvaluationConfig,
    ExecutionPlanError,
    LabelConfig,
    ToolExecutionError,
    ToolMetadata,
    ToolPlugin,
    ToolRegistryError,
    ToolValidationError,
    clone_tool_plugin,
    plan_tool_execution,
    validate_model_payload,
)
from app.domains.registry import DomainRegistry, create_isolated_registry
from app.domains.waterlogging import build_waterlogging_bundle

__all__ = [
    "DomainBundle",
    "DomainContractError",
    "DomainMetadata",
    "DomainNotFoundError",
    "DomainOptimizationHooks",
    "DomainRegistrationError",
    "DomainRegistry",
    "EvaluationConfig",
    "ExecutionPlanError",
    "LabelConfig",
    "ToolExecutionError",
    "ToolMetadata",
    "ToolPlugin",
    "ToolRegistryError",
    "ToolValidationError",
    "build_cold_chain_bundle",
    "build_waterlogging_bundle",
    "clone_tool_plugin",
    "create_default_registry",
    "create_isolated_registry",
    "get_app_registry",
    "init_app_registry",
    "plan_tool_execution",
    "register_default_domains",
    "reset_app_registry",
    "validate_model_payload",
]
