"""
SQLAlchemy ORM models for the QE Agent system.

Tables:
  - qe_workflow_runs       — one row per triggered QE chain run
  - subtask_solution_records — one row per completed subtask dialogue
  - execution_result_records — one row per CI test run result
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class WorkflowRun(Base):
    """Tracks a single end-to-end QE chain invocation."""

    __tablename__ = "qe_workflow_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticket_id = Column(String(64), nullable=False, index=True)
    branch_name = Column(String(255), nullable=False)
    status = Column(
        String(32), nullable=False, default="running"
    )  # running | completed | failed
    started_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    error_message = Column(Text, nullable=True)
    defects_raised = Column(Text, nullable=True)     # JSON list of ticket IDs
    phases_completed = Column(Text, nullable=True)   # JSON list of phase names

    solutions = relationship(
        "SubtaskSolutionRecord", back_populates="run", cascade="all, delete-orphan"
    )
    execution_results = relationship(
        "ExecutionResultRecord", back_populates="run", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<WorkflowRun ticket={self.ticket_id} status={self.status}>"


class SubtaskSolutionRecord(Base):
    """Persists the output of each ChatDevSubtask dialogue."""

    __tablename__ = "subtask_solution_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(
        Integer, ForeignKey("qe_workflow_runs.id", ondelete="CASCADE"), nullable=True
    )
    ticket_id = Column(String(64), nullable=False, index=True)
    subtask_name = Column(String(128), nullable=False)
    solution_key = Column(String(64), nullable=False)    # e.g. "2.1_backend_tests"
    artifact = Column(Text, nullable=True)               # the deliverable (code, doc)
    summary = Column(Text, nullable=True)
    key_decisions = Column(Text, nullable=True)          # JSON list
    clarifications = Column(Text, nullable=True)         # JSON list
    dialogue_turns = Column(Integer, nullable=True)
    dialogue_history = Column(Text, nullable=True)       # JSON array of {role, content}
    consensus_reached = Column(Boolean, nullable=True, default=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    run = relationship("WorkflowRun", back_populates="solutions")

    def __repr__(self) -> str:
        return (
            f"<SubtaskSolutionRecord "
            f"subtask={self.subtask_name} ticket={self.ticket_id}>"
        )


class ExecutionResultRecord(Base):
    """Persists CI test execution results."""

    __tablename__ = "execution_result_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(
        Integer, ForeignKey("qe_workflow_runs.id", ondelete="CASCADE"), nullable=True
    )
    ticket_id = Column(String(64), nullable=False, index=True)
    ci_run_id = Column(String(128), nullable=True)      # GitHub Actions / Jenkins run ID
    total = Column(Integer, nullable=True, default=0)
    passed = Column(Integer, nullable=True, default=0)
    failed = Column(Integer, nullable=True, default=0)
    skipped = Column(Integer, nullable=True, default=0)
    failed_tests = Column(Text, nullable=True)           # JSON list of {name, error, stack_trace}
    duration_seconds = Column(Integer, nullable=True, default=0)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    run = relationship("WorkflowRun", back_populates="execution_results")

    def __repr__(self) -> str:
        return (
            f"<ExecutionResultRecord "
            f"ticket={self.ticket_id} passed={self.passed} failed={self.failed}>"
        )
