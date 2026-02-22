"""
LangGraph state definition for the QE Chat Chain.
All subtask nodes read from and write to this shared state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from typing_extensions import TypedDict


@dataclass
class SubtaskSolution:
    """
    τ function output — the distilled result of a ChatDev Instructor↔Assistant dialogue.

    Carries both the concrete artifact (code, doc) AND the reasoning (key_decisions)
    so downstream agents can build on decisions without re-deriving them.
    """
    subtask_name: str
    artifact: str                        # Final deliverable (test code, plan doc, analysis)
    summary: str                         # 3-sentence human-readable summary
    key_decisions: list[str]             # Decisions that downstream agents must not contradict
    clarifications_requested: list[str]  # Clarification questions the assistant asked
    dialogue_turns: int                  # Number of back-and-forth turns needed
    dialogue_history: list[dict]         # Full turn-by-turn conversation log
    consensus_reached: bool = True       # False if max_turns hit without consensus


class ExecutionResults(TypedDict, total=False):
    run_id: str
    total: int
    passed: int
    failed: int
    skipped: int
    failed_tests: list[dict]            # [{name, error, stack_trace}]
    duration_seconds: float


class QEAgentState(TypedDict, total=False):
    # ── Inputs ────────────────────────────────────────────────────────────────
    ticket_id: str
    branch_name: str

    # ── Running context (updated after each subtask via PhaseBridge) ──────────
    current_context: str

    # ── Solutions keyed by subtask name ───────────────────────────────────────
    solutions: dict[str, SubtaskSolution]

    # ── Execution phase outputs ───────────────────────────────────────────────
    execution_results: ExecutionResults

    # ── Defect phase outputs ──────────────────────────────────────────────────
    defects_raised: list[str]           # Jira ticket IDs created
    auto_resolved: list[str]            # Test names where auto-fix was applied

    # ── Metadata ──────────────────────────────────────────────────────────────
    iteration_count: int
    error: Optional[str]
    completed_phases: list[str]
