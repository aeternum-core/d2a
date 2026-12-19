"""SQLAlchemy 2.0 ORM models targeting PostgreSQL with JSONB support."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# Native JSONB on PostgreSQL; standard JSON on SQLite for isolated pytest runs only.
JSONBType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    """Base declarative class for all D2A ORM models."""


class AgentModel(Base):
    __tablename__ = "agents"
    __table_args__ = (
        CheckConstraint("status IN ('draft', 'active', 'archived')", name="ck_agents_status"),
        Index("idx_agents_domain", "domain"),
        Index("idx_agents_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    domain: Mapped[str] = mapped_column(Text, nullable=False)
    problem_description: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="draft")
    active_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("agent_versions.id", ondelete="SET NULL", use_alter=True, name="fk_agents_active_version"),
        nullable=True,
    )
    approved_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("agent_versions.id", ondelete="SET NULL", use_alter=True, name="fk_agents_approved_version"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    versions: Mapped[list["AgentVersionModel"]] = relationship(
        "AgentVersionModel",
        back_populates="agent",
        foreign_keys="AgentVersionModel.agent_id",
        order_by="AgentVersionModel.version_number.asc()",
        cascade="all, delete-orphan",
    )
    runs: Mapped[list["ExecutionRunModel"]] = relationship(
        "ExecutionRunModel",
        back_populates="agent",
        cascade="all, delete-orphan",
    )
    feedback_events: Mapped[list["FeedbackEventModel"]] = relationship(
        "FeedbackEventModel",
        back_populates="agent",
        cascade="all, delete-orphan",
    )


class AgentVersionModel(Base):
    __tablename__ = "agent_versions"
    __table_args__ = (
        UniqueConstraint("agent_id", "version_number", name="uq_agent_versions_agent_number"),
        CheckConstraint("version_number >= 1", name="ck_agent_versions_number_positive"),
        CheckConstraint(
            "status IN ('draft', 'tested', 'approved', 'superseded')",
            name="ck_agent_versions_status",
        ),
        Index("idx_agent_versions_agent_id", "agent_id"),
        Index("idx_agent_versions_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    agent_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("agent_versions.id", ondelete="SET NULL"), nullable=True
    )
    agent_spec: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    domain_understanding: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    change_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="draft")
    execution_mode: Mapped[str] = mapped_column(Text, nullable=False, default="deterministic_dev")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    agent: Mapped["AgentModel"] = relationship(
        "AgentModel", back_populates="versions", foreign_keys=[agent_id]
    )
    evaluation_criteria: Mapped[list["EvaluationCriterionModel"]] = relationship(
        "EvaluationCriterionModel",
        back_populates="agent_version",
        cascade="all, delete-orphan",
        order_by="EvaluationCriterionModel.created_at.asc()",
    )
    runs: Mapped[list["ExecutionRunModel"]] = relationship(
        "ExecutionRunModel",
        back_populates="agent_version",
        cascade="all, delete-orphan",
        order_by="ExecutionRunModel.created_at.desc()",
    )


class EvaluationCriterionModel(Base):
    __tablename__ = "evaluation_criteria"
    __table_args__ = (
        CheckConstraint(
            "criterion_type IN ('tool_used','evidence_cited','uncertainty_flagged','schema_valid','prediction_accuracy','explanation_quality','custom')",
            name="ck_eval_criteria_type",
        ),
        CheckConstraint("weight >= 0", name="ck_eval_criteria_weight_non_negative"),
        Index("idx_eval_criteria_version_id", "agent_version_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    agent_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("agent_versions.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    criterion_type: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    weight: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False, default=1.0)
    config: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    agent_version: Mapped["AgentVersionModel"] = relationship(
        "AgentVersionModel", back_populates="evaluation_criteria"
    )


class ExecutionRunModel(Base):
    __tablename__ = "execution_runs"
    __table_args__ = (
        CheckConstraint(
            "run_type IN ('benchmark', 'optimization_eval', 'smoke')",
            name="ck_execution_runs_type",
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_execution_runs_status",
        ),
        CheckConstraint("dataset_case_count >= 0", name="ck_execution_runs_count_non_negative"),
        Index("idx_execution_runs_agent_id", "agent_id"),
        Index("idx_execution_runs_version_created", "agent_version_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    agent_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    agent_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("agent_versions.id", ondelete="CASCADE"), nullable=False
    )
    run_type: Mapped[str] = mapped_column(Text, nullable=False, default="benchmark")
    dataset_name: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_case_count: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    trace_logs: Mapped[list[dict[str, Any]]] = mapped_column(JSONBType, nullable=False, default=list)
    execution_mode: Mapped[str] = mapped_column(Text, nullable=False, default="deterministic_dev")
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    agent: Mapped["AgentModel"] = relationship("AgentModel", back_populates="runs")
    agent_version: Mapped["AgentVersionModel"] = relationship("AgentVersionModel", back_populates="runs")
    traces: Mapped[list["ExecutionTraceModel"]] = relationship(
        "ExecutionTraceModel",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="ExecutionTraceModel.case_id.asc()",
    )


class ExecutionTraceModel(Base):
    __tablename__ = "execution_traces"
    __table_args__ = (
        UniqueConstraint("run_id", "case_id", name="uq_execution_traces_run_case"),
        CheckConstraint(
            "outcome IN ('TP', 'TN', 'FP', 'FN', 'ERROR')",
            name="ck_execution_traces_outcome",
        ),
        Index("idx_execution_traces_run_id", "run_id"),
        Index("idx_execution_traces_run_outcome", "run_id", "outcome"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("execution_runs.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[str] = mapped_column(Text, nullable=False)
    location_id: Mapped[str] = mapped_column(Text, nullable=False)
    ground_truth: Mapped[bool] = mapped_column(Boolean, nullable=False)
    predicted_label: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    outcome: Mapped[str] = mapped_column(Text, nullable=False)
    input_summary: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    tools_invoked: Mapped[list[str]] = mapped_column(JSONBType, nullable=False, default=list)
    tool_outputs: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    evidence_report: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    missing_data_flags: Mapped[list[str]] = mapped_column(JSONBType, nullable=False, default=list)
    criterion_results: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONBType, nullable=False, default=list
    )
    all_criteria_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_missing_evidence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    unsupported_claims_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    run: Mapped["ExecutionRunModel"] = relationship("ExecutionRunModel", back_populates="traces")


class FeedbackEventModel(Base):
    __tablename__ = "feedback_events"
    __table_args__ = (
        Index("idx_feedback_events_agent_id", "agent_id"),
        Index("idx_feedback_events_source_version", "source_version_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    agent_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("agents.id", ondelete="CASCADE"), nullable=False
    )
    source_version_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("agent_versions.id", ondelete="CASCADE"), nullable=False
    )
    generated_version_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("agent_versions.id", ondelete="SET NULL"), nullable=True
    )
    feedback_text: Mapped[str] = mapped_column(Text, nullable=False)
    diagnosis: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    proposed_changes: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    agent: Mapped["AgentModel"] = relationship("AgentModel", back_populates="feedback_events")
