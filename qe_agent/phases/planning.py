"""
Phase 1 — Planning
Subtasks 1.1, 1.2, 1.3

Each function receives the current QEAgentState, runs a ChatDevSubtask dialogue,
persists the solution, and returns an updated state dict.
"""

from __future__ import annotations

import logging

from qe_agent.config.prompts import (
    REQUIREMENTS_ANALYST_ASSISTANT,
    REQUIREMENTS_ANALYST_INSTRUCTOR,
    SCOPE_DEFINITION_ASSISTANT,
    SCOPE_DEFINITION_INSTRUCTOR,
    TEST_STRATEGY_ASSISTANT,
    TEST_STRATEGY_INSTRUCTOR,
)
from qe_agent.core.phase_bridge import PhaseBridge
from qe_agent.core.subtask_dialogue import ChatDevSubtask
from qe_agent.tools.registry import get_tools

logger = logging.getLogger(__name__)
bridge = PhaseBridge()


# ── Subtask 1.1 — Requirements Analysis ──────────────────────────────────────

def run_requirements_analysis(state: dict, llm, memory) -> dict:
    """
    Subtask 1.1
    Instructor: QA Architect  |  Assistant: Requirements Analyst
    Deliverable: Risk assessment document, list of affected modules.
    """
    logger.info("[Phase 1.1] Requirements Analysis — ticket=%s branch=%s",
                state["ticket_id"], state["branch_name"])

    task_description = (
        f"Analyse Jira ticket {state['ticket_id']} and git branch '{state['branch_name']}'. "
        "Produce a risk assessment document listing:\n"
        "  1. Each affected module with risk level (HIGH / MEDIUM / LOW) and justification.\n"
        "  2. Acceptance criteria extracted verbatim from the ticket.\n"
        "  3. External dependencies and integration points introduced or modified.\n"
        "Use jira_fetcher and git_diff_fetcher to gather the facts before writing."
    )

    subtask = ChatDevSubtask(
        subtask_name="1.1 Requirements Analysis",
        instructor_system_prompt=REQUIREMENTS_ANALYST_INSTRUCTOR,
        assistant_system_prompt=REQUIREMENTS_ANALYST_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("1.1_requirements_analysis", "instructor"),
        assistant_tools=get_tools("1.1_requirements_analysis", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state.get("current_context", ""))
    memory.save_solution(state["ticket_id"], "1.1_requirements_analysis", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["1.1_requirements_analysis"] = solution

    new_context = bridge.build_context(solution, "1.2 Scope Definition")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["1.1"],
    }


# ── Subtask 1.2 — Scope Definition ───────────────────────────────────────────

def run_scope_definition(state: dict, llm, memory) -> dict:
    """
    Subtask 1.2
    Instructor: QA Architect  |  Assistant: Dev Lead Agent
    Deliverable: In-scope / out-of-scope confirmed, test boundaries.
    """
    logger.info("[Phase 1.2] Scope Definition — ticket=%s", state["ticket_id"])

    task_description = (
        "Using the risk assessment and affected modules from the previous subtask, "
        "define explicit test scope boundaries:\n"
        "  IN SCOPE:  List specific files, modules, endpoints, and user flows to test.\n"
        "  OUT OF SCOPE: List explicit exclusions with reasons "
        "(e.g. unchanged modules, 3rd-party integrations, deferred features).\n"
        "  TEST BOUNDARIES: Entry and exit criteria for each test type.\n"
        "Use code_reader to inspect the affected source files and "
        "confluence_reader to check existing architecture docs."
    )

    subtask = ChatDevSubtask(
        subtask_name="1.2 Scope Definition",
        instructor_system_prompt=SCOPE_DEFINITION_INSTRUCTOR,
        assistant_system_prompt=SCOPE_DEFINITION_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("1.2_scope_definition", "instructor"),
        assistant_tools=get_tools("1.2_scope_definition", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "1.2_scope_definition", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["1.2_scope_definition"] = solution

    new_context = bridge.build_context(solution, "1.3 Test Strategy")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["1.2"],
    }


# ── Subtask 1.3 — Test Strategy ──────────────────────────────────────────────

def run_test_strategy(state: dict, llm, memory) -> dict:
    """
    Subtask 1.3
    Instructor: Test Manager  |  Assistant: QA Architect
    Deliverable: Test types, effort estimate, priority, exit criteria.
    Action: Attach final test plan to Jira ticket.
    """
    logger.info("[Phase 1.3] Test Strategy — ticket=%s", state["ticket_id"])

    task_description = (
        f"Produce a complete test strategy for ticket {state['ticket_id']} based on "
        "the scope document. The strategy must specify:\n"
        "  1. Test types required: unit / integration / e2e / performance (with justification).\n"
        "  2. Estimated test case count per type.\n"
        "  3. Execution priority order.\n"
        "  4. Coverage targets (e.g. ≥85% line coverage for modified modules).\n"
        "  5. Exit criteria (pass rate threshold, zero blocker bugs, coverage met).\n"
        f"After approval, attach the strategy to Jira ticket {state['ticket_id']} "
        "using jira_attacher with filename 'test_strategy.md'."
    )

    subtask = ChatDevSubtask(
        subtask_name="1.3 Test Strategy",
        instructor_system_prompt=TEST_STRATEGY_INSTRUCTOR,
        assistant_system_prompt=TEST_STRATEGY_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("1.3_test_strategy", "instructor"),
        assistant_tools=get_tools("1.3_test_strategy", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "1.3_test_strategy", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["1.3_test_strategy"] = solution

    new_context = bridge.build_context(solution, "2.1 Backend Test Generation")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["1.3"],
    }
