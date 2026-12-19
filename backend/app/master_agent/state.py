"""Domain-agnostic LangGraph TypedDict state definitions for D2A Master Agent workflows."""

from __future__ import annotations

from typing import Any, TypedDict


class CreationGraphState(TypedDict, total=False):
    problem_description: str
    requested_agent_name: str | None
    threshold_overrides: dict[str, Any] | None
    domain_id: str
    domain_understanding: dict[str, Any]
    selected_tools: list[str]
    evaluation_criteria: list[dict[str, Any]]
    agent_spec: dict[str, Any]
    execution_mode: str
    llm_mode_notice: str
    token_usage: dict[str, Any]
    llm_provenance_entries: list[dict[str, Any]]
    llm_provenance: dict[str, Any]
    workflow_steps_executed: list[str]


class ExecutionGraphState(TypedDict, total=False):
    domain_id: str
    test_case: dict[str, Any]
    agent_spec: dict[str, Any]
    selected_tools: list[str]
    thresholds: dict[str, Any]
    execution_order: list[str]
    tools_invoked: list[str]
    tool_outputs: dict[str, Any]
    synthesis_output: dict[str, Any]
    evidence_report: dict[str, Any]
    predicted_label: bool | None
    missing_data_flags: list[str]
    error_message: str | None


class OptimizationGraphState(TypedDict, total=False):
    agent_id: str
    domain_id: str
    source_version_number: int
    v1_spec: dict[str, Any]
    v1_criteria: list[dict[str, Any]]
    v1_metrics: dict[str, Any]
    v1_traces: list[dict[str, Any]]
    feedback_text: str
    failure_diagnosis: dict[str, Any]
    v2_spec: dict[str, Any]
    config_diff: list[dict[str, Any]]
    change_summary: str
    no_change_justified: bool
    execution_mode: str
    llm_mode_notice: str
    token_usage: dict[str, Any]
    llm_provenance_entries: list[dict[str, Any]]
    llm_provenance: dict[str, Any]
    workflow_steps_executed: list[str]
