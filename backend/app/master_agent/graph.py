"""LangGraph StateGraph orchestration for D2A Creation, Execution, and Optimization."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from app.master_agent.architect import compile_agent_v1, select_tools, understand_domain
from app.master_agent.evaluator import generate_evals
from app.master_agent.optimizer import diagnose_failures, propose_agent_v2
from app.master_agent.state import (
    CreationGraphState,
    ExecutionGraphState,
    OptimizationGraphState,
)
from app.master_agent.tools_registry import execute_tool
from app.models.schemas import AgentSpec, DomainUnderstanding, FailureDiagnosis
from app.services.llm_service import LLMService, TokenUsage


# ============================================================================
# 1. Agent Creation Graph
#    understand_domain -> select_tools -> generate_evals -> compile_agent_v1
# ============================================================================

def build_creation_graph(llm_service: LLMService | None = None):
    service = llm_service or LLMService()

    def node_understand_domain(state: CreationGraphState) -> dict[str, Any]:
        understanding, mode, notice, usage = understand_domain(
            state["problem_description"], llm_service=service
        )
        steps = list(state.get("workflow_steps_executed", [])) + ["understand_domain"]
        return {
            "domain_understanding": understanding.model_dump(),
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "token_usage": usage.to_dict(service.settings),
            "workflow_steps_executed": steps,
        }

    def node_select_tools(state: CreationGraphState) -> dict[str, Any]:
        du = DomainUnderstanding.model_validate(state["domain_understanding"])
        tools = select_tools(du)
        steps = list(state.get("workflow_steps_executed", [])) + ["select_tools"]
        return {"selected_tools": tools, "workflow_steps_executed": steps}

    def node_generate_evals(state: CreationGraphState) -> dict[str, Any]:
        du = DomainUnderstanding.model_validate(state["domain_understanding"])
        criteria, mode, notice, usage = generate_evals(
            du, state["selected_tools"], llm_service=service
        )
        prev_usage = state.get("token_usage") or {}
        combined = TokenUsage(
            input_tokens=int(prev_usage.get("input_tokens", 0)) + usage.input_tokens,
            output_tokens=int(prev_usage.get("output_tokens", 0)) + usage.output_tokens,
            total_tokens=int(prev_usage.get("total_tokens", 0)) + usage.total_tokens,
            provider=mode,
            model=usage.model,
        )
        steps = list(state.get("workflow_steps_executed", [])) + ["generate_evals"]
        return {
            "evaluation_criteria": [c.model_dump() for c in criteria],
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "token_usage": combined.to_dict(service.settings),
            "workflow_steps_executed": steps,
        }

    def node_compile_agent_v1(state: CreationGraphState) -> dict[str, Any]:
        du = DomainUnderstanding.model_validate(state["domain_understanding"])
        spec = compile_agent_v1(
            problem_description=state["problem_description"],
            domain_understanding=du,
            selected_tools=state["selected_tools"],
            requested_agent_name=state.get("requested_agent_name"),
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
# 2. Specialized Agent Execution Graph
#    analyze_inputs -> classify_bottlenecks -> generate_report
# ============================================================================

def build_execution_graph():
    def node_analyze_inputs(state: ExecutionGraphState) -> dict[str, Any]:
        case = state["test_case"]
        selected = state.get("selected_tools", [])
        thresholds = state.get("thresholds", {})
        invoked: list[str] = []
        outputs: dict[str, Any] = {}

        if "analyze_rainfall_data" in selected:
            outputs["analyze_rainfall_data"] = execute_tool(
                "analyze_rainfall_data",
                {
                    "location_id": case["location_id"],
                    "rainfall_intensity_mm_hr": case["rainfall_intensity_mm_hr"],
                    "rainfall_duration_hr": case["rainfall_duration_hr"],
                    "heavy_rainfall_threshold_mm_hr": thresholds.get("heavy_rainfall_mm_hr", 35.0),
                    "extreme_rainfall_threshold_mm_hr": thresholds.get("extreme_rainfall_mm_hr", 60.0),
                    "long_duration_threshold_hr": thresholds.get("long_duration_hr", 2.0),
                },
            )
            invoked.append("analyze_rainfall_data")

        if "analyze_elevation_slope" in selected:
            outputs["analyze_elevation_slope"] = execute_tool(
                "analyze_elevation_slope",
                {
                    "location_id": case["location_id"],
                    "slope_percent": case.get("slope_percent"),
                    "elevation_m": case.get("elevation_m"),
                    "local_depression_cm": case.get("local_depression_cm"),
                    "low_slope_threshold_percent": thresholds.get("low_slope_percent", 1.5),
                    "depression_threshold_cm": thresholds.get("depression_depth_cm", 15.0),
                },
            )
            invoked.append("analyze_elevation_slope")

        if "check_culvert_capacity" in selected:
            outputs["check_culvert_capacity"] = execute_tool(
                "check_culvert_capacity",
                {
                    "location_id": case["location_id"],
                    "runoff_demand_m3_s": case.get("runoff_demand_m3_s"),
                    "culvert_capacity_m3_s": case.get("culvert_capacity_m3_s"),
                    "blockage_ratio": case.get("blockage_ratio"),
                    "drainage_connected": case.get("drainage_connected"),
                    "high_blockage_threshold": thresholds.get("high_blockage_ratio", 0.40),
                    "bottleneck_dcr_threshold": thresholds.get("bottleneck_dcr_threshold", 0.75),
                    "critical_dcr_threshold": thresholds.get("critical_dcr_threshold", 1.20),
                },
            )
            invoked.append("check_culvert_capacity")

        return {"tools_invoked": invoked, "tool_outputs": outputs}

    def node_classify_bottlenecks(state: ExecutionGraphState) -> dict[str, Any]:
        case = state["test_case"]
        outputs = dict(state.get("tool_outputs", {}))
        invoked = list(state.get("tools_invoked", []))
        thresholds = state.get("thresholds", {})

        bn_output = execute_tool(
            "identify_waterlogging_bottlenecks",
            {
                "location_id": case["location_id"],
                "rainfall_analysis": outputs.get("analyze_rainfall_data"),
                "elevation_analysis": outputs.get("analyze_elevation_slope"),
                "culvert_analysis": outputs.get("check_culvert_capacity"),
                "thresholds": thresholds,
                "site_photo_available": bool(case.get("site_photo_available", False)),
            },
        )
        outputs["identify_waterlogging_bottlenecks"] = bn_output
        invoked.append("identify_waterlogging_bottlenecks")
        return {
            "tools_invoked": invoked,
            "tool_outputs": outputs,
            "bottleneck_output": bn_output,
        }

    def node_generate_report(state: ExecutionGraphState) -> dict[str, Any]:
        case = state["test_case"]
        outputs = dict(state.get("tool_outputs", {}))
        invoked = list(state.get("tools_invoked", []))
        bn_output = state.get("bottleneck_output", {})

        report = execute_tool(
            "generate_evidence_report",
            {
                "location_id": case["location_id"],
                "location_name": case.get("location_name", ""),
                "rainfall_analysis": outputs.get("analyze_rainfall_data"),
                "elevation_analysis": outputs.get("analyze_elevation_slope"),
                "culvert_analysis": outputs.get("check_culvert_capacity"),
                "bottleneck_analysis": bn_output,
                "thresholds": state.get("thresholds", {}),
            },
        )
        outputs["generate_evidence_report"] = report
        invoked.append("generate_evidence_report")
        return {
            "tools_invoked": invoked,
            "tool_outputs": outputs,
            "evidence_report": report,
            "predicted_label": bool(report["is_bottleneck"]),
            "missing_data_flags": list(report.get("missing_data_flags", [])),
        }

    graph = StateGraph(ExecutionGraphState)
    graph.add_node("analyze_inputs", node_analyze_inputs)
    graph.add_node("classify_bottlenecks", node_classify_bottlenecks)
    graph.add_node("generate_report", node_generate_report)

    graph.set_entry_point("analyze_inputs")
    graph.add_edge("analyze_inputs", "classify_bottlenecks")
    graph.add_edge("classify_bottlenecks", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile()


# ============================================================================
# 3. Optimization Graph
#    load_v1_traces -> diagnose_failures -> propose_agent_v2
#    (followed by run_v2_tests in OptimizationService using DB persistence)
# ============================================================================

def build_optimization_graph(llm_service: LLMService | None = None):
    service = llm_service or LLMService()

    def node_load_v1_traces(state: OptimizationGraphState) -> dict[str, Any]:
        # Traces are injected from PostgreSQL repository before invoking this graph
        steps = list(state.get("workflow_steps_executed", [])) + ["load_v1_traces"]
        return {"workflow_steps_executed": steps}

    def node_diagnose_failures(state: OptimizationGraphState) -> dict[str, Any]:
        v1_spec = AgentSpec.model_validate(state["v1_spec"])
        diagnosis, mode, notice, usage = diagnose_failures(
            v1_spec=v1_spec,
            v1_metrics=state["v1_metrics"],
            v1_traces=state["v1_traces"],
            feedback_text=state["feedback_text"],
            llm_service=service,
        )
        steps = list(state.get("workflow_steps_executed", [])) + ["diagnose_failures"]
        return {
            "failure_diagnosis": diagnosis.model_dump(),
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "token_usage": usage.to_dict(service.settings),
            "workflow_steps_executed": steps,
        }

    def node_propose_agent_v2(state: OptimizationGraphState) -> dict[str, Any]:
        v1_spec = AgentSpec.model_validate(state["v1_spec"])
        diagnosis = FailureDiagnosis.model_validate(state["failure_diagnosis"])
        next_ver = int(state.get("source_version_number", 1)) + 1

        v2_spec, diffs, change_summary, no_change, mode, notice, usage = propose_agent_v2(
            v1_spec=v1_spec,
            next_version_number=next_ver,
            diagnosis=diagnosis,
            feedback_text=state["feedback_text"],
            llm_service=service,
        )
        prev_usage = state.get("token_usage") or {}
        combined = TokenUsage(
            input_tokens=int(prev_usage.get("input_tokens", 0)) + usage.input_tokens,
            output_tokens=int(prev_usage.get("output_tokens", 0)) + usage.output_tokens,
            total_tokens=int(prev_usage.get("total_tokens", 0)) + usage.total_tokens,
            provider=mode,
            model=usage.model,
        )
        steps = list(state.get("workflow_steps_executed", [])) + ["propose_agent_v2"]
        return {
            "v2_spec": v2_spec.model_dump(),
            "config_diff": [d.model_dump() for d in diffs],
            "change_summary": change_summary,
            "no_change_justified": no_change,
            "execution_mode": mode,
            "llm_mode_notice": notice,
            "token_usage": combined.to_dict(service.settings),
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
