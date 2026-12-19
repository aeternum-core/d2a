"""Domain-agnostic LangGraph StateGraph orchestration for D2A lifecycles.

Creation, Execution, and Optimization operate exclusively through DomainBundle
contracts, DomainRegistry resolution, and explicit topological tool dependency
planning — zero domain-specific tool names, thresholds, or conditionals.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from app.domains.bootstrap import get_app_registry
from app.domains.contracts import (
    DomainBundle,
    DomainNotFoundError,
    ToolExecutionError,
    plan_tool_execution,
)
from app.domains.registry import DomainRegistry
from app.master_agent.architect import compile_agent_v1, select_tools, understand_domain
from app.master_agent.evaluator import generate_evals
from app.master_agent.optimizer import diagnose_failures, propose_agent_v2
from app.master_agent.state import (
    CreationGraphState,
    ExecutionGraphState,
    OptimizationGraphState,
)
from app.models.schemas import AgentSpec, DomainUnderstanding, FailureDiagnosis
from app.services.llm_service import LLMService, merge_provenance


def _resolve_bundle_for_creation(state: CreationGraphState, registry: DomainRegistry) -> DomainBundle:
    explicit_id = (state.get("domain_id") or "").strip()
    if explicit_id:
        return registry.get(explicit_id)

    matched = registry.find_by_keywords(state.get("problem_description", ""))
    if matched is not None:
        return matched

    available = ", ".join(m.id for m in registry.list_metadata()) or "<none>"
    raise DomainNotFoundError(
        "Could not determine a registered domain from the problem description. "
        f"Specify domain_id explicitly. Registered domains: {available}."
    )


def _resolve_bundle_for_optimization(
    state: OptimizationGraphState, registry: DomainRegistry
) -> DomainBundle:
    v1_spec = state.get("v1_spec") or {}
    return registry.resolve_for_agent(
        domain_id=state.get("domain_id") or v1_spec.get("domain_id"),
        agent_domain=v1_spec.get("domain"),
    )


# ============================================================================
# 1. Domain-Agnostic Agent Creation Graph
#    understand_domain -> select_tools -> generate_evals -> compile_agent_v1
# ============================================================================

def build_creation_graph(
    llm_service: LLMService | None = None,
    registry: DomainRegistry | None = None,
):
    service = llm_service or LLMService()
    reg = registry or get_app_registry()

    def node_understand_domain(state: CreationGraphState) -> dict[str, Any]:
        bundle = _resolve_bundle_for_creation(state, reg)
        understanding, mode, notice, prov = understand_domain(
            state["problem_description"],
            bundle=bundle,
            llm_service=service,
        )
        entries = list(state.get("llm_provenance_entries", [])) + [prov]
        merged = merge_provenance(entries, settings=service.settings)
        steps = list(state.get("workflow_steps_executed", [])) + ["understand_domain"]
        return {
            "domain_id": bundle.id,
            "domain_understanding": understanding.model_dump(),
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "llm_provenance_entries": entries,
            "llm_provenance": merged,
            "token_usage": merged,
            "workflow_steps_executed": steps,
        }

    def node_select_tools(state: CreationGraphState) -> dict[str, Any]:
        bundle = reg.get(state["domain_id"])
        du = DomainUnderstanding.model_validate(state["domain_understanding"])
        tools = select_tools(du, bundle=bundle)
        steps = list(state.get("workflow_steps_executed", [])) + ["select_tools"]
        return {"selected_tools": tools, "workflow_steps_executed": steps}

    def node_generate_evals(state: CreationGraphState) -> dict[str, Any]:
        bundle = reg.get(state["domain_id"])
        du = DomainUnderstanding.model_validate(state["domain_understanding"])
        criteria, mode, notice, prov = generate_evals(
            du,
            state["selected_tools"],
            bundle=bundle,
            llm_service=service,
        )
        entries = list(state.get("llm_provenance_entries", [])) + [prov]
        merged = merge_provenance(entries, settings=service.settings)
        steps = list(state.get("workflow_steps_executed", [])) + ["generate_evals"]
        return {
            "evaluation_criteria": [c.model_dump() for c in criteria],
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "llm_provenance_entries": entries,
            "llm_provenance": merged,
            "token_usage": merged,
            "workflow_steps_executed": steps,
        }

    def node_compile_agent_v1(state: CreationGraphState) -> dict[str, Any]:
        bundle = reg.get(state["domain_id"])
        du = DomainUnderstanding.model_validate(state["domain_understanding"])
        spec = compile_agent_v1(
            problem_description=state["problem_description"],
            domain_understanding=du,
            selected_tools=state["selected_tools"],
            bundle=bundle,
            requested_agent_name=state.get("requested_agent_name"),
            threshold_overrides=state.get("threshold_overrides"),
        )
        steps = list(state.get("workflow_steps_executed", [])) + ["compile_agent_v1"]
        return {
            "agent_spec": spec.model_dump(),
            "workflow_steps_executed": steps,
        }

    graph = StateGraph(CreationGraphState)
    graph.add_node("understand_domain", node_understand_domain)
    graph.add_node("select_tools", node_select_tools)
    graph.add_node("generate_evals", node_generate_evals)
    graph.add_node("compile_agent_v1", node_compile_agent_v1)

    graph.set_entry_point("understand_domain")
    graph.add_edge("understand_domain", "select_tools")
    graph.add_edge("select_tools", "generate_evals")
    graph.add_edge("generate_evals", "compile_agent_v1")
    graph.add_edge("compile_agent_v1", END)
    return graph.compile()


# ============================================================================
# 2. Domain-Agnostic Execution Graph
#    plan_dependencies -> execute_tools -> finalize_report
# ============================================================================

def build_execution_graph(
    bundle: DomainBundle | None = None,
    registry: DomainRegistry | None = None,
):
    reg = registry or get_app_registry()

    def _get_bundle(state: ExecutionGraphState) -> DomainBundle:
        if bundle is not None:
            return bundle
        spec = state.get("agent_spec") or {}
        return reg.resolve_for_agent(
            domain_id=state.get("domain_id") or spec.get("domain_id"),
            agent_domain=spec.get("domain"),
        )

    def node_plan_dependencies(state: ExecutionGraphState) -> dict[str, Any]:
        resolved = _get_bundle(state)
        selected = state.get("selected_tools") or [p.meta.tool_id for p in resolved.tools]
        plan = plan_tool_execution(
            resolved.tools,
            selected_tool_ids=selected,
            domain_id=resolved.id,
        )
        return {
            "domain_id": resolved.id,
            "execution_order": [p.meta.tool_id for p in plan],
        }

    def node_execute_tools(state: ExecutionGraphState) -> dict[str, Any]:
        resolved = _get_bundle(state)
        case = state["test_case"]
        thresholds = state.get("thresholds", {})
        execution_order = state.get("execution_order", [])
        tool_map = {p.meta.tool_id: p for p in resolved.tools}

        invoked: list[str] = []
        outputs: dict[str, Any] = {}
        for tool_id in execution_order:
            plugin = tool_map[tool_id]
            # Guarantee every required upstream dependency produced an output
            missing_upstream = [dep for dep in plugin.meta.depends_on if dep not in outputs]
            if missing_upstream:
                raise ToolExecutionError(
                    f"Tool '{tool_id}' cannot run because upstream dependency output(s) are missing: "
                    f"{', '.join(missing_upstream)}.",
                    tool_id=tool_id,
                )
            payload = plugin.payload_builder(case, thresholds, outputs)
            outputs[tool_id] = plugin.execute(payload)
            invoked.append(tool_id)

        return {
            "tools_invoked": invoked,
            "tool_outputs": outputs,
            "synthesis_output": outputs.get(resolved.synthesis_tool_id, {}),
        }

    def node_finalize_report(state: ExecutionGraphState) -> dict[str, Any]:
        resolved = _get_bundle(state)
        outputs = state.get("tool_outputs", {})
        report = outputs.get(resolved.report_tool_id, {})
        label_field = resolved.label_config.predicted_label_field
        predicted = bool(report[label_field]) if label_field in report else None
        return {
            "evidence_report": report,
            "predicted_label": predicted,
            "missing_data_flags": list(report.get("missing_data_flags", [])),
        }

    graph = StateGraph(ExecutionGraphState)
    graph.add_node("plan_dependencies", node_plan_dependencies)
    graph.add_node("execute_tools", node_execute_tools)
    graph.add_node("finalize_report", node_finalize_report)

    graph.set_entry_point("plan_dependencies")
    graph.add_edge("plan_dependencies", "execute_tools")
    graph.add_edge("execute_tools", "finalize_report")
    graph.add_edge("finalize_report", END)
    return graph.compile()


# ============================================================================
# 3. Domain-Agnostic Optimization Graph
#    load_v1_traces -> diagnose_failures -> propose_agent_v2
# ============================================================================

def build_optimization_graph(
    llm_service: LLMService | None = None,
    registry: DomainRegistry | None = None,
):
    service = llm_service or LLMService()
    reg = registry or get_app_registry()

    def node_load_v1_traces(state: OptimizationGraphState) -> dict[str, Any]:
        bundle = _resolve_bundle_for_optimization(state, reg)
        steps = list(state.get("workflow_steps_executed", [])) + ["load_v1_traces"]
        return {
            "domain_id": bundle.id,
            "workflow_steps_executed": steps,
        }

    def node_diagnose_failures(state: OptimizationGraphState) -> dict[str, Any]:
        bundle = reg.get(state["domain_id"])
        v1_spec = AgentSpec.model_validate(state["v1_spec"])
        diagnosis, mode, notice, prov = diagnose_failures(
            v1_spec=v1_spec,
            v1_metrics=state["v1_metrics"],
            v1_traces=state["v1_traces"],
            feedback_text=state["feedback_text"],
            bundle=bundle,
            llm_service=service,
        )
        entries = list(state.get("llm_provenance_entries", [])) + [prov]
        merged = merge_provenance(entries, settings=service.settings)
        steps = list(state.get("workflow_steps_executed", [])) + ["diagnose_failures"]
        return {
            "failure_diagnosis": diagnosis.model_dump(),
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "llm_provenance_entries": entries,
            "llm_provenance": merged,
            "token_usage": merged,
            "workflow_steps_executed": steps,
        }

    def node_propose_agent_v2(state: OptimizationGraphState) -> dict[str, Any]:
        bundle = reg.get(state["domain_id"])
        v1_spec = AgentSpec.model_validate(state["v1_spec"])
        diagnosis = FailureDiagnosis.model_validate(state["failure_diagnosis"])
        next_ver = int(state.get("source_version_number", 1)) + 1

        v2_spec, diffs, change_summary, no_change, mode, notice, prov = propose_agent_v2(
            v1_spec=v1_spec,
            next_version_number=next_ver,
            diagnosis=diagnosis,
            feedback_text=state["feedback_text"],
            bundle=bundle,
            llm_service=service,
        )
        entries = list(state.get("llm_provenance_entries", [])) + [prov]
        merged = merge_provenance(entries, settings=service.settings)
        steps = list(state.get("workflow_steps_executed", [])) + ["propose_agent_v2"]
        return {
            "v2_spec": v2_spec.model_dump(),
            "config_diff": [d.model_dump() for d in diffs],
            "change_summary": change_summary,
            "no_change_justified": no_change,
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "llm_provenance_entries": entries,
            "llm_provenance": merged,
            "token_usage": merged,
            "workflow_steps_executed": steps,
        }

    graph = StateGraph(OptimizationGraphState)
    graph.add_node("load_v1_traces", node_load_v1_traces)
    graph.add_node("diagnose_failures", node_diagnose_failures)
    graph.add_node("propose_agent_v2", node_propose_agent_v2)

    graph.set_entry_point("load_v1_traces")
    graph.add_edge("load_v1_traces", "diagnose_failures")
    graph.add_edge("diagnose_failures", "propose_agent_v2")
    graph.add_edge("propose_agent_v2", END)
    return graph.compile()
