"""
QEChatChain — The LangGraph orchestrator.

Formula:  Chat Chain C = <P1, P2, ..., Pn>
          Phase Pi     = <T1, T2, ..., Tm>    (sequential subtasks)
          Subtask Tj   = τ(C(I, A))           (see subtask_dialogue.py)

The StateGraph nodes correspond 1:1 to ChatDev subtasks.
Each node runs a ChatDevSubtask dialogue and updates QEAgentState.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, StateGraph

from qe_agent.agents.base import get_llm
from qe_agent.core.memory import QEMemoryStore
from qe_agent.core.state import QEAgentState
from qe_agent.phases.defect_detection import run_defect_resolution, run_failure_analysis
from qe_agent.phases.execution import run_env_validation, run_test_execution
from qe_agent.phases.generation import (
    run_api_tests,
    run_backend_tests,
    run_frontend_tests,
    run_test_review,
)
from qe_agent.phases.planning import (
    run_requirements_analysis,
    run_scope_definition,
    run_test_strategy,
)

logger = logging.getLogger(__name__)


class QEChatChain:
    """
    Assembles the full QE workflow as a LangGraph StateGraph.

    Nodes map to ChatDev subtasks; edges encode the Chat Chain sequence.
    The graph has one conditional branch: after execution, route to
    defect detection only if there are failures.

    Usage:
        chain = QEChatChain()
        result = chain.run(ticket_id="JIRA-456", branch_name="feature/payment-refund")
    """

    def __init__(
        self,
        llm: Any | None = None,
        memory: QEMemoryStore | None = None,
    ) -> None:
        self.llm = llm or get_llm()
        self.memory = memory or QEMemoryStore()
        self.graph = self._build_graph()

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self):
        workflow = StateGraph(QEAgentState)

        # ── Register all subtask nodes ──────────────────────────────────────
        workflow.add_node("requirements_analysis", self._node_requirements_analysis)
        workflow.add_node("scope_definition",      self._node_scope_definition)
        workflow.add_node("test_strategy",         self._node_test_strategy)
        workflow.add_node("backend_tests",         self._node_backend_tests)
        workflow.add_node("frontend_tests",        self._node_frontend_tests)
        workflow.add_node("api_tests",             self._node_api_tests)
        workflow.add_node("test_review",           self._node_test_review)
        workflow.add_node("env_validation",        self._node_env_validation)
        workflow.add_node("test_execution",        self._node_test_execution)
        workflow.add_node("failure_analysis",      self._node_failure_analysis)
        workflow.add_node("defect_resolution",     self._node_defect_resolution)

        # ── Phase 1: Planning ────────────────────────────────────────────────
        workflow.set_entry_point("requirements_analysis")
        workflow.add_edge("requirements_analysis", "scope_definition")
        workflow.add_edge("scope_definition",      "test_strategy")

        # ── Phase 2: Generation ──────────────────────────────────────────────
        workflow.add_edge("test_strategy",  "backend_tests")
        workflow.add_edge("backend_tests",  "frontend_tests")
        workflow.add_edge("frontend_tests", "api_tests")
        workflow.add_edge("api_tests",      "test_review")

        # ── Phase 3: Execution ───────────────────────────────────────────────
        workflow.add_edge("test_review",    "env_validation")
        workflow.add_edge("env_validation", "test_execution")

        # ── Conditional branch: failures → Phase 4, else → END ───────────────
        workflow.add_conditional_edges(
            "test_execution",
            self._route_after_execution,
            {
                "has_failures": "failure_analysis",
                "all_passed":   END,
            },
        )

        # ── Phase 4: Defect Detection ────────────────────────────────────────
        workflow.add_edge("failure_analysis",  "defect_resolution")
        workflow.add_edge("defect_resolution", END)

        return workflow.compile()

    # ── Routing function ──────────────────────────────────────────────────────

    @staticmethod
    def _route_after_execution(state: QEAgentState) -> str:
        """
        Conditional edge: route to defect detection if any tests failed,
        otherwise terminate the chain.
        """
        failed = state.get("execution_results", {}).get("failed", 0)
        if failed and failed > 0:
            logger.info(
                "Routing to failure_analysis: %d test(s) failed.", failed
            )
            return "has_failures"
        logger.info("All tests passed — chain complete.")
        return "all_passed"

    # ── Node wrappers (adapt phase functions to LangGraph node signature) ─────
    # LangGraph nodes receive state dict and must return a state dict.

    def _node_requirements_analysis(self, state: QEAgentState) -> dict:
        return run_requirements_analysis(dict(state), self.llm, self.memory)

    def _node_scope_definition(self, state: QEAgentState) -> dict:
        return run_scope_definition(dict(state), self.llm, self.memory)

    def _node_test_strategy(self, state: QEAgentState) -> dict:
        return run_test_strategy(dict(state), self.llm, self.memory)

    def _node_backend_tests(self, state: QEAgentState) -> dict:
        return run_backend_tests(dict(state), self.llm, self.memory)

    def _node_frontend_tests(self, state: QEAgentState) -> dict:
        return run_frontend_tests(dict(state), self.llm, self.memory)

    def _node_api_tests(self, state: QEAgentState) -> dict:
        return run_api_tests(dict(state), self.llm, self.memory)

    def _node_test_review(self, state: QEAgentState) -> dict:
        return run_test_review(dict(state), self.llm, self.memory)

    def _node_env_validation(self, state: QEAgentState) -> dict:
        return run_env_validation(dict(state), self.llm, self.memory)

    def _node_test_execution(self, state: QEAgentState) -> dict:
        return run_test_execution(dict(state), self.llm, self.memory)

    def _node_failure_analysis(self, state: QEAgentState) -> dict:
        return run_failure_analysis(dict(state), self.llm, self.memory)

    def _node_defect_resolution(self, state: QEAgentState) -> dict:
        return run_defect_resolution(dict(state), self.llm, self.memory)

    # ── Public entry point ────────────────────────────────────────────────────

    def run(self, ticket_id: str, branch_name: str) -> dict:
        """
        Execute the full QE Chat Chain for the given ticket and branch.

        Args:
            ticket_id:   Jira ticket key triggering this QE run (e.g. "JIRA-456").
            branch_name: Feature branch to test (e.g. "feature/payment-refund").

        Returns:
            Final QEAgentState dict with all solutions, execution results, and defects.
        """
        logger.info(
            "QE Chat Chain starting | ticket=%s branch=%s",
            ticket_id, branch_name,
        )

        initial_state: QEAgentState = {
            "ticket_id":         ticket_id,
            "branch_name":       branch_name,
            "current_context":   f"Starting QE chain for ticket {ticket_id} on branch '{branch_name}'.",
            "solutions":         {},
            "execution_results": {},
            "defects_raised":    [],
            "auto_resolved":     [],
            "iteration_count":   0,
            "error":             None,
            "completed_phases":  [],
        }

        try:
            final_state = self.graph.invoke(initial_state)
            logger.info(
                "QE Chat Chain complete | ticket=%s | phases=%s | defects=%s",
                ticket_id,
                final_state.get("completed_phases", []),
                final_state.get("defects_raised", []),
            )
            return dict(final_state)
        except Exception as exc:
            logger.exception("QE Chat Chain failed for ticket %s: %s", ticket_id, exc)
            return {
                **initial_state,
                "error": str(exc),
                "completed_phases": initial_state.get("completed_phases", []),
            }

    def get_graph_png(self) -> bytes | None:
        """Return a PNG diagram of the LangGraph state machine (requires graphviz)."""
        try:
            return self.graph.get_graph().draw_mermaid_png()
        except Exception:
            return None
