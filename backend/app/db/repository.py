"""Transactional repository layer for all persisted D2A entities."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.database_models import (
    AgentModel,
    AgentVersionModel,
    EvaluationCriterionModel,
    ExecutionRunModel,
    ExecutionTraceModel,
    FeedbackEventModel,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class D2ARepository:
    """Encapsulates all database queries and transactional writes."""

    def __init__(self, db: Session) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    def create_agent_with_v1(
        self,
        *,
        name: str,
        domain: str,
        problem_description: str,
        agent_spec: dict[str, Any],
        domain_understanding: dict[str, Any],
        criteria: list[dict[str, Any]],
        change_summary: str,
        execution_mode: str,
    ) -> tuple[AgentModel, AgentVersionModel, list[EvaluationCriterionModel]]:
        """Persist a new agent, its AgentSpec v1, and generated criteria atomically."""
        try:
            agent = AgentModel(
                name=name,
                domain=domain,
                problem_description=problem_description,
                status="draft",
            )
            self.db.add(agent)
            self.db.flush()

            version = AgentVersionModel(
                agent_id=agent.id,
                version_number=1,
                parent_version_id=None,
                agent_spec=agent_spec,
                domain_understanding=domain_understanding,
                change_summary=change_summary,
                status="draft",
                execution_mode=execution_mode,
            )
            self.db.add(version)
            self.db.flush()

            criterion_models: list[EvaluationCriterionModel] = []
            for item in criteria:
                c = EvaluationCriterionModel(
                    agent_version_id=version.id,
                    name=item["name"],
                    criterion_type=item["criterion_type"],
                    description=item["description"],
                    required=bool(item.get("required", True)),
                    weight=float(item.get("weight", 1.0)),
                    config=item.get("config", {}),
                )
                self.db.add(c)
                criterion_models.append(c)

            agent.active_version_id = version.id
            self.db.commit()
            self.db.refresh(agent)
            self.db.refresh(version)
            for c in criterion_models:
                self.db.refresh(c)
            return agent, version, criterion_models
        except Exception:
            self.db.rollback()
            raise

    def list_agents(self) -> list[AgentModel]:
        stmt = (
            select(AgentModel)
            .options(selectinload(AgentModel.versions))
            .order_by(AgentModel.created_at.desc())
        )
        return list(self.db.scalars(stmt).all())

    def get_agent(self, agent_id: UUID) -> AgentModel | None:
        stmt = (
            select(AgentModel)
            .where(AgentModel.id == agent_id)
            .options(
                selectinload(AgentModel.versions).selectinload(AgentVersionModel.evaluation_criteria),
                selectinload(AgentModel.versions).selectinload(AgentVersionModel.runs),
            )
        )
        return self.db.scalars(stmt).first()

    # ------------------------------------------------------------------
    # Versions & Criteria
    # ------------------------------------------------------------------

    def list_versions(self, agent_id: UUID) -> list[AgentVersionModel]:
        stmt = (
            select(AgentVersionModel)
            .where(AgentVersionModel.agent_id == agent_id)
            .options(
                selectinload(AgentVersionModel.evaluation_criteria),
                selectinload(AgentVersionModel.runs),
            )
            .order_by(AgentVersionModel.version_number.asc())
        )
        return list(self.db.scalars(stmt).all())

    def get_version(self, agent_id: UUID, version_id: UUID) -> AgentVersionModel | None:
        stmt = (
            select(AgentVersionModel)
            .where(
                AgentVersionModel.id == version_id,
                AgentVersionModel.agent_id == agent_id,
            )
            .options(
                selectinload(AgentVersionModel.evaluation_criteria),
                selectinload(AgentVersionModel.runs),
            )
        )
        return self.db.scalars(stmt).first()

    def get_next_version_number(self, agent_id: UUID) -> int:
        stmt = (
            select(AgentVersionModel.version_number)
            .where(AgentVersionModel.agent_id == agent_id)
            .order_by(AgentVersionModel.version_number.desc())
            .limit(1)
        )
        latest = self.db.scalars(stmt).first()
        return (latest or 0) + 1

    def create_new_version(
        self,
        *,
        agent_id: UUID,
        parent_version_id: UUID,
        agent_spec: dict[str, Any],
        domain_understanding: dict[str, Any],
        criteria: list[dict[str, Any]],
        change_summary: str,
        execution_mode: str,
    ) -> tuple[AgentVersionModel, list[EvaluationCriterionModel]]:
        """Insert a new immutable agent version without modifying prior versions."""
        try:
            next_num = self.get_next_version_number(agent_id)
            version = AgentVersionModel(
                agent_id=agent_id,
                version_number=next_num,
                parent_version_id=parent_version_id,
                agent_spec=agent_spec,
                domain_understanding=domain_understanding,
                change_summary=change_summary,
                status="draft",
                execution_mode=execution_mode,
            )
            self.db.add(version)
            self.db.flush()

            criterion_models: list[EvaluationCriterionModel] = []
            for item in criteria:
                c = EvaluationCriterionModel(
                    agent_version_id=version.id,
                    name=item["name"],
                    criterion_type=item["criterion_type"],
                    description=item["description"],
                    required=bool(item.get("required", True)),
                    weight=float(item.get("weight", 1.0)),
                    config=item.get("config", {}),
                )
                self.db.add(c)
                criterion_models.append(c)

            self.db.commit()
            self.db.refresh(version)
            for c in criterion_models:
                self.db.refresh(c)
            return version, criterion_models
        except Exception:
            self.db.rollback()
            raise

    def approve_version(
        self, agent_id: UUID, version_id: UUID
    ) -> tuple[AgentModel, AgentVersionModel, list[UUID]]:
        """Transactionally approve a version and mark prior approved versions superseded."""
        try:
            agent = self.db.get(AgentModel, agent_id)
            if not agent:
                raise LookupError(f"Agent {agent_id} not found")

            target = self.db.scalars(
                select(AgentVersionModel).where(
                    AgentVersionModel.id == version_id,
                    AgentVersionModel.agent_id == agent_id,
                )
            ).first()
            if not target:
                raise LookupError(f"Version {version_id} not found for agent {agent_id}")

            all_versions = self.db.scalars(
                select(AgentVersionModel).where(AgentVersionModel.agent_id == agent_id)
            ).all()

            superseded_ids: list[UUID] = []
            now = _utcnow()
            for v in all_versions:
                if v.id == target.id:
                    v.status = "approved"
                    v.approved_at = now
                elif v.status == "approved":
                    v.status = "superseded"
                    superseded_ids.append(v.id)

            agent.active_version_id = target.id
            agent.approved_version_id = target.id
            agent.status = "active"
            agent.updated_at = now

            self.db.commit()
            self.db.refresh(agent)
            self.db.refresh(target)
            return agent, target, superseded_ids
        except Exception:
            self.db.rollback()
            raise

    # ------------------------------------------------------------------
    # Execution Runs & Traces
    # ------------------------------------------------------------------

    def create_run(
        self,
        *,
        agent_id: UUID,
        agent_version_id: UUID,
        run_type: str,
        dataset_name: str,
        dataset_case_count: int,
        execution_mode: str,
    ) -> ExecutionRunModel:
        try:
            run = ExecutionRunModel(
                agent_id=agent_id,
                agent_version_id=agent_version_id,
                run_type=run_type,
                dataset_name=dataset_name,
                dataset_case_count=dataset_case_count,
                status="running",
                execution_mode=execution_mode,
                started_at=_utcnow(),
            )
            self.db.add(run)
            self.db.commit()
            self.db.refresh(run)
            return run
        except Exception:
            self.db.rollback()
            raise

    def complete_run(
        self,
        *,
        run_id: UUID,
        agent_version_id: UUID,
        metrics: dict[str, Any],
        traces: list[dict[str, Any]],
        duration_ms: float,
    ) -> ExecutionRunModel:
        """Persist all execution traces, metrics, and mark version tested if draft."""
        try:
            run = self.db.get(ExecutionRunModel, run_id)
            if not run:
                raise LookupError(f"Execution run {run_id} not found")

            trace_summaries: list[dict[str, Any]] = []
            for t in traces:
                trace_model = ExecutionTraceModel(
                    run_id=run.id,
                    case_id=t["case_id"],
                    location_id=t["location_id"],
                    ground_truth=bool(t["ground_truth"]),
                    predicted_label=t.get("predicted_label"),
                    outcome=t["outcome"],
                    input_summary=t["input_summary"],
                    tools_invoked=t.get("tools_invoked", []),
                    tool_outputs=t.get("tool_outputs", {}),
                    evidence_report=t.get("evidence_report", {}),
                    missing_data_flags=t.get("missing_data_flags", []),
                    criterion_results=t.get("criterion_results", []),
                    all_criteria_passed=bool(t.get("all_criteria_passed", False)),
                    has_missing_evidence=bool(t.get("has_missing_evidence", False)),
                    unsupported_claims_count=int(t.get("unsupported_claims_count", 0)),
                    latency_ms=float(t.get("latency_ms", 0.0)),
                    error_message=t.get("error_message"),
                )
                self.db.add(trace_model)
                trace_summaries.append(
                    {
                        "case_id": t["case_id"],
                        "location_id": t["location_id"],
                        "ground_truth": bool(t["ground_truth"]),
                        "predicted_label": t.get("predicted_label"),
                        "outcome": t["outcome"],
                        "tools_invoked": t.get("tools_invoked", []),
                        "all_criteria_passed": bool(t.get("all_criteria_passed", False)),
                        "has_missing_evidence": bool(t.get("has_missing_evidence", False)),
                        "latency_ms": float(t.get("latency_ms", 0.0)),
                    }
                )

            run.status = "completed"
            run.metrics = metrics
            run.trace_logs = trace_summaries
            run.duration_ms = round(duration_ms, 3)
            run.completed_at = _utcnow()

            version = self.db.get(AgentVersionModel, agent_version_id)
            if version and version.status == "draft":
                version.status = "tested"

            self.db.commit()
            self.db.refresh(run)
            return run
        except Exception:
            self.db.rollback()
            raise

    def fail_run(self, run_id: UUID, error_message: str, duration_ms: float = 0.0) -> None:
        try:
            run = self.db.get(ExecutionRunModel, run_id)
            if run:
                run.status = "failed"
                run.error_message = error_message
                run.duration_ms = round(duration_ms, 3)
                run.completed_at = _utcnow()
                self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def list_runs_for_version(self, agent_id: UUID, version_id: UUID) -> list[ExecutionRunModel]:
        stmt = (
            select(ExecutionRunModel)
            .where(
                ExecutionRunModel.agent_id == agent_id,
                ExecutionRunModel.agent_version_id == version_id,
            )
            .order_by(ExecutionRunModel.created_at.desc())
        )
        return list(self.db.scalars(stmt).all())

    def get_run(self, run_id: UUID) -> ExecutionRunModel | None:
        return self.db.get(ExecutionRunModel, run_id)

    def get_latest_completed_run(self, version_id: UUID) -> ExecutionRunModel | None:
        stmt = (
            select(ExecutionRunModel)
            .where(
                ExecutionRunModel.agent_version_id == version_id,
                ExecutionRunModel.status == "completed",
            )
            .order_by(ExecutionRunModel.created_at.desc())
            .limit(1)
        )
        return self.db.scalars(stmt).first()

    def get_traces(
        self, run_id: UUID, filter_mode: str | None = None
    ) -> list[ExecutionTraceModel]:
        stmt = (
            select(ExecutionTraceModel)
            .where(ExecutionTraceModel.run_id == run_id)
            .order_by(ExecutionTraceModel.case_id.asc())
        )
        if filter_mode == "passed":
            stmt = stmt.where(ExecutionTraceModel.outcome.in_(["TP", "TN"]))
        elif filter_mode == "failed":
            stmt = stmt.where(ExecutionTraceModel.outcome.in_(["FP", "FN", "ERROR"]))
        elif filter_mode == "fp":
            stmt = stmt.where(ExecutionTraceModel.outcome == "FP")
        elif filter_mode == "fn":
            stmt = stmt.where(ExecutionTraceModel.outcome == "FN")
        elif filter_mode == "missing_evidence":
            stmt = stmt.where(ExecutionTraceModel.has_missing_evidence.is_(True))
        return list(self.db.scalars(stmt).all())

    # ------------------------------------------------------------------
    # Feedback Events
    # ------------------------------------------------------------------

    def create_feedback_event(
        self,
        *,
        agent_id: UUID,
        source_version_id: UUID,
        generated_version_id: UUID | None,
        feedback_text: str,
        diagnosis: dict[str, Any],
        proposed_changes: dict[str, Any],
    ) -> FeedbackEventModel:
        try:
            event = FeedbackEventModel(
                agent_id=agent_id,
                source_version_id=source_version_id,
                generated_version_id=generated_version_id,
                feedback_text=feedback_text,
                diagnosis=diagnosis,
                proposed_changes=proposed_changes,
            )
            self.db.add(event)
            self.db.commit()
            self.db.refresh(event)
            return event
        except Exception:
            self.db.rollback()
            raise

    def list_feedback_events(self, agent_id: UUID) -> list[FeedbackEventModel]:
        stmt = (
            select(FeedbackEventModel)
            .where(FeedbackEventModel.agent_id == agent_id)
            .order_by(FeedbackEventModel.created_at.desc())
        )
        return list(self.db.scalars(stmt).all())
