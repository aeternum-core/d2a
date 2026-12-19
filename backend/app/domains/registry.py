"""Explicit, process-local in-memory DomainRegistry with domain isolation.

No dynamic imports, eval/exec, runtime filesystem scanning, or external state.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

from app.domains.contracts import (
    DomainBundle,
    DomainMetadata,
    DomainNotFoundError,
    DomainRegistrationError,
    ToolMetadata,
    ToolPlugin,
    ToolRegistryError,
    clone_tool_plugin,
    plan_tool_execution,
    validate_bundle_invariants,
)


class DomainRegistry:
    """Thread-safe, process-local registry of explicitly registered DomainBundles."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._domains: dict[str, DomainBundle] = {}
        # Global unique tool index: tool_id -> (domain_id, ToolPlugin)
        self._tools: dict[str, tuple[str, ToolPlugin]] = {}

    def register(self, bundle: DomainBundle) -> None:
        """Validate and explicitly register a DomainBundle without overwriting."""
        if not isinstance(bundle, DomainBundle):
            raise DomainRegistrationError(
                f"Expected a DomainBundle instance, got {type(bundle).__name__}."
            )

        # Re-validate all bundle invariants (guards against model_copy(update=...) bypass)
        try:
            validate_bundle_invariants(bundle)
        except ValueError as exc:
            raise DomainRegistrationError(str(exc)) from exc

        # Defensively clone nested mutable dicts/metadata before committing
        detached_bundle = bundle.clone_detached()

        with self._lock:
            if detached_bundle.id in self._domains:
                raise DomainRegistrationError(
                    f"Domain '{detached_bundle.id}' is already registered; duplicate registration rejected."
                )

            for plugin in detached_bundle.tools:
                tid = plugin.meta.tool_id
                if tid in self._tools:
                    existing_domain, _ = self._tools[tid]
                    raise DomainRegistrationError(
                        f"Tool ID '{tid}' is already registered by domain '{existing_domain}'; "
                        f"duplicate tool IDs are rejected."
                    )

            # Commit registration atomically under lock
            self._domains[detached_bundle.id] = detached_bundle
            for plugin in detached_bundle.tools:
                self._tools[plugin.meta.tool_id] = (detached_bundle.id, plugin)

    def get(self, domain_id: str) -> DomainBundle:
        """Return a detached copy of a registered DomainBundle by exact ID."""
        with self._lock:
            bundle = self._domains.get(domain_id)
        if bundle is None:
            raise DomainNotFoundError(
                f"Domain '{domain_id}' is not registered."
            )
        return bundle.clone_detached()

    def list_metadata(self) -> list[DomainMetadata]:
        """Return JSON-serializable metadata for all registered domains in deterministic order."""
        with self._lock:
            bundles = [self._domains[k] for k in sorted(self._domains.keys())]
        return [b.to_public_metadata() for b in bundles]

    def find_by_keywords(self, text: str) -> DomainBundle | None:
        """Deterministically select the best matching domain by keyword occurrence count.

        No arbitrary code execution. Ties break alphabetically by domain ID.
        Returns None when text is blank or no keywords match.
        """
        if not isinstance(text, str) or not text.strip():
            return None
        haystack = text.lower()

        with self._lock:
            bundles = [self._domains[k] for k in sorted(self._domains.keys())]

        best_bundle: DomainBundle | None = None
        best_score = 0
        for bundle in bundles:
            if not bundle.domain_keywords:
                continue
            score = sum(1 for kw in bundle.domain_keywords if kw.lower() in haystack)
            if score > best_score:
                best_score = score
                best_bundle = bundle
        return best_bundle.clone_detached() if best_bundle is not None else None

    def get_tool(self, tool_id: str, domain_id: str | None = None) -> ToolPlugin:
        """Resolve an allowlisted ToolPlugin, enforcing domain ownership when domain_id is set."""
        with self._lock:
            if domain_id is not None and domain_id not in self._domains:
                raise DomainNotFoundError(f"Domain '{domain_id}' is not registered.")
            entry = self._tools.get(tool_id)

        if entry is None:
            raise ToolRegistryError(f"Tool '{tool_id}' is not registered.")

        owner_domain, plugin = entry
        if domain_id is not None and owner_domain != domain_id:
            raise ToolRegistryError(
                f"Tool '{tool_id}' belongs to domain '{owner_domain}', "
                f"not requested domain '{domain_id}'."
            )
        return clone_tool_plugin(plugin)

    def execute_tool(
        self,
        tool_id: str,
        payload: dict[str, Any],
        *,
        domain_id: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a tool with ownership enforcement and execute it with strict validation."""
        plugin = self.get_tool(tool_id, domain_id=domain_id)
        return plugin.execute(payload)

    def list_tools(self, domain_id: str | None = None) -> list[ToolMetadata]:
        """Return public ToolMetadata for one domain or all registered domains."""
        with self._lock:
            if domain_id is not None:
                bundle = self._domains.get(domain_id)
                if bundle is None:
                    raise DomainNotFoundError(f"Domain '{domain_id}' is not registered.")
                return [t.meta.model_copy(deep=True) for t in bundle.tools]

            result: list[ToolMetadata] = []
            for did in sorted(self._domains.keys()):
                result.extend(t.meta.model_copy(deep=True) for t in self._domains[did].tools)
            return result

    def filter_tools_by_capabilities(
        self,
        domain_id: str,
        required_capabilities: Sequence[str],
        *,
        match_all: bool = False,
    ) -> list[ToolPlugin]:
        """Return tools strictly inside domain_id matching requested capability tags.

        Empty required_capabilities returns [] (deny-by-default allowlist behavior).
        """
        bundle = self.get(domain_id)
        wanted = {c.strip().lower() for c in required_capabilities if isinstance(c, str) and c.strip()}
        if not wanted:
            return []

        matched: list[ToolPlugin] = []
        for plugin in bundle.tools:
            tags = {t.strip().lower() for t in plugin.meta.capability_tags}
            if match_all:
                if wanted.issubset(tags):
                    matched.append(plugin)
            else:
                if wanted.intersection(tags):
                    matched.append(plugin)
        return [clone_tool_plugin(p) for p in matched]

    def get_execution_plan(
        self,
        domain_id: str,
        selected_tool_ids: Sequence[str] | None = None,
    ) -> tuple[ToolPlugin, ...]:
        """Return a validated, deterministically ordered topological execution plan."""
        bundle = self.get(domain_id)
        return plan_tool_execution(
            bundle.tools,
            selected_tool_ids=selected_tool_ids,
            domain_id=bundle.id,
        )

    def resolve_for_agent(
        self,
        *,
        domain_id: str | None = None,
        agent_domain: str | None = None,
        dataset_name: str | None = None,
    ) -> DomainBundle:
        """Resolve a DomainBundle for a persisted or new agent without silent fallback.

        Resolution order:
        1. Explicit `domain_id` (must exist; never falls back if unknown).
        2. Exact `dataset_name` match against registered bundles (legacy persisted runs).
        3. Exact case-insensitive `agent_domain` display name or ID match (legacy agents).
        Raises DomainNotFoundError when no registered domain matches.
        """
        if domain_id is not None and domain_id.strip():
            return self.get(domain_id.strip())

        with self._lock:
            bundles = [self._domains[k] for k in sorted(self._domains.keys())]

        if dataset_name and dataset_name.strip():
            ds = dataset_name.strip()
            for bundle in bundles:
                if bundle.dataset_name == ds:
                    return bundle.clone_detached()

        if agent_domain and agent_domain.strip():
            ad = agent_domain.strip().lower()
            for bundle in bundles:
                if bundle.id == ad or bundle.name.lower() == ad:
                    return bundle.clone_detached()

        available = ", ".join(b.id for b in bundles) or "<none>"
        raise DomainNotFoundError(
            f"Unable to resolve registered domain (domain_id={domain_id!r}, "
            f"agent_domain={agent_domain!r}, dataset_name={dataset_name!r}). "
            f"Registered domains: {available}."
        )


def create_isolated_registry() -> DomainRegistry:
    """Create a fresh, empty DomainRegistry for isolated unit testing."""
    return DomainRegistry()
