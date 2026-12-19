"""Domain-agnostic compatibility facade over the D2A DomainRegistry.

Preserves existing helper signatures while delegating all discovery, ownership
checks, and validated execution directly to the explicit DomainRegistry.
Zero direct imports from any concrete domain tool module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.domains.bootstrap import get_app_registry
from app.domains.contracts import (
    DomainNotFoundError,
    ToolMetadata,
    ToolPlugin,
    ToolRegistryError,
)


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    domain_tags: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    input_fields: tuple[str, ...]
    output_fields: tuple[str, ...]
    func: Callable[[dict[str, Any]], dict[str, Any]]
    domain_id: str = ""
    stage: str = "analyze"
    depends_on: tuple[str, ...] = ()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tool_id": self.name,
            "description": self.description,
            "domain_id": self.domain_id,
            "stage": self.stage,
            "depends_on": list(self.depends_on),
            "domain_tags": list(self.domain_tags),
            "required_capabilities": list(self.required_capabilities),
            "capability_tags": list(self.required_capabilities),
            "input_fields": list(self.input_fields),
            "output_fields": list(self.output_fields),
        }


def _meta_to_dict(meta: ToolMetadata) -> dict[str, Any]:
    return {
        "name": meta.tool_id,
        "tool_id": meta.tool_id,
        "description": meta.description,
        "domain_id": meta.domain_id,
        "stage": meta.stage,
        "depends_on": list(meta.depends_on),
        "domain_tags": list(meta.domain_tags),
        "required_capabilities": list(meta.capability_tags),
        "capability_tags": list(meta.capability_tags),
        "input_fields": list(meta.input_fields),
        "output_fields": list(meta.output_fields),
    }


def _plugin_to_registered(plugin: ToolPlugin) -> RegisteredTool:
    m = plugin.meta
    return RegisteredTool(
        name=m.tool_id,
        description=m.description,
        domain_tags=m.domain_tags,
        required_capabilities=m.capability_tags,
        input_fields=m.input_fields,
        output_fields=m.output_fields,
        func=plugin.execute,
        domain_id=m.domain_id,
        stage=m.stage,
        depends_on=m.depends_on,
    )


def list_registered_tools(domain_id: str | None = None) -> list[dict[str, Any]]:
    """Return metadata for allowlisted tools (optionally scoped to one domain)."""
    registry = get_app_registry()
    return [_meta_to_dict(meta) for meta in registry.list_tools(domain_id=domain_id)]


def get_registered_tool_names(domain_id: str | None = None) -> list[str]:
    """Return exact allowlisted tool IDs (optionally scoped to one domain)."""
    registry = get_app_registry()
    return [meta.tool_id for meta in registry.list_tools(domain_id=domain_id)]


def validate_tool_selection(
    tool_names: list[str],
    *,
    domain_id: str | None = None,
) -> list[str]:
    """Filter strictly to allowlisted tools while preserving order and uniqueness."""
    registry = get_app_registry()
    allowed = {meta.tool_id for meta in registry.list_tools(domain_id=domain_id)}
    validated: list[str] = []
    for name in tool_names:
        if name in allowed and name not in validated:
            validated.append(name)
    return validated


def execute_tool(
    name: str,
    payload: dict[str, Any],
    *,
    domain_id: str | None = None,
) -> dict[str, Any]:
    """Execute a registered deterministic tool by exact allowlisted ID with ownership check."""
    registry = get_app_registry()
    return registry.execute_tool(name, payload, domain_id=domain_id)


def get_tool_registry_snapshot(domain_id: str | None = None) -> dict[str, RegisteredTool]:
    """Return a read-only snapshot mapping tool_id -> RegisteredTool."""
    registry = get_app_registry()
    return {
        meta.tool_id: _plugin_to_registered(registry.get_tool(meta.tool_id, domain_id=meta.domain_id))
        for meta in registry.list_tools(domain_id=domain_id)
    }


__all__ = [
    "DomainNotFoundError",
    "RegisteredTool",
    "ToolRegistryError",
    "execute_tool",
    "get_registered_tool_names",
    "get_tool_registry_snapshot",
    "list_registered_tools",
    "validate_tool_selection",
]
