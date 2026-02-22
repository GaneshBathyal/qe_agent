"""
Phase 4 — Defect Detection
Subtasks 4.1, 4.2

Analyses test failures by root cause and raises Jira bug tickets
(or flags test-level fixes) for each confirmed defect.
"""

from __future__ import annotations

import logging
import re

from qe_agent.config.prompts import (
    DEFECT_RESOLUTION_ASSISTANT,
    DEFECT_RESOLUTION_INSTRUCTOR,
    FAILURE_ANALYSIS_ASSISTANT,
    FAILURE_ANALYSIS_INSTRUCTOR,
)
from qe_agent.core.phase_bridge import PhaseBridge
from qe_agent.core.subtask_dialogue import ChatDevSubtask
from qe_agent.tools.registry import get_tools

logger = logging.getLogger(__name__)
bridge = PhaseBridge()


# ── Subtask 4.1 — Failure Analysis ───────────────────────────────────────────

def run_failure_analysis(state: dict, llm, memory) -> dict:
    """
    Subtask 4.1
    Instructor: Defect Analyst  |  Assistant: Log Reader Agent
    Deliverable: Root cause classification per failed test.
    """
    logger.info("[Phase 4.1] Failure Analysis — ticket=%s", state["ticket_id"])

    exec_results = state.get("execution_results", {})
    failed_tests = exec_results.get("failed_tests", [])
    run_id = exec_results.get("run_id", "unknown")

    if not failed_tests:
        logger.info("No failed tests to analyse. Skipping failure analysis.")
        solutions = dict(state.get("solutions", {}))
        return {
            **state,
            "solutions": solutions,
            "defects_raised": [],
            "completed_phases": state.get("completed_phases", []) + ["4.1"],
        }

    failed_summary = "\n".join(
        f"  - {t.get('name', 'unknown')}: {t.get('error', '')[:200]}"
        for t in failed_tests[:20]
    )

    task_description = (
        f"Analyse {len(failed_tests)} failed test(s) from CI run {run_id}.\n\n"
        f"Failed tests:\n{failed_summary}\n\n"
        "For each failure:\n"
        "  1. Use code_reader to read the failing test and source code at the error line.\n"
        "  2. Use git_blame to identify the responsible commit and author.\n"
        "  3. Classify the failure into one of these categories:\n"
        "       CODE_BUG       — defect in production code\n"
        "       TEST_BUG       — defect in the test itself (wrong assertion, bad mock)\n"
        "       ENV_ISSUE      — environment misconfiguration or missing dependency\n"
        "       FLAKY          — non-deterministic failure (timing, ordering, network)\n"
        "       DEPENDENCY_FAILURE — upstream service or library failure\n"
        "  4. Per failure, produce:\n"
        "       - Category\n"
        "       - Affected file and line number\n"
        "       - Responsible commit hash and author\n"
        "       - Reproduction steps (minimum steps to reproduce)\n"
        "  Never produce generic classifications without code evidence."
    )

    subtask = ChatDevSubtask(
        subtask_name="4.1 Failure Analysis",
        instructor_system_prompt=FAILURE_ANALYSIS_INSTRUCTOR,
        assistant_system_prompt=FAILURE_ANALYSIS_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("4.1_failure_analysis", "instructor"),
        assistant_tools=get_tools("4.1_failure_analysis", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "4.1_failure_analysis", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["4.1_failure_analysis"] = solution

    new_context = bridge.build_context(solution, "4.2 Defect Resolution")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["4.1"],
    }


# ── Subtask 4.2 — Defect Resolution ──────────────────────────────────────────

def run_defect_resolution(state: dict, llm, memory) -> dict:
    """
    Subtask 4.2
    Instructor: Defect Analyst  |  Assistant: Developer Agent
    Deliverable: Jira bug tickets raised for CODE_BUG and ENV_ISSUE failures.
    """
    logger.info("[Phase 4.2] Defect Resolution — ticket=%s", state["ticket_id"])

    exec_results = state.get("execution_results", {})
    failed_count = exec_results.get("failed", 0)

    task_description = (
        f"File Jira bug tickets for each confirmed defect from the failure analysis "
        f"({failed_count} failures analysed).\n\n"
        "Actions per failure category:\n"
        "  CODE_BUG:\n"
        f"    - Use jira_bug_creator to create a bug ticket linked to {state['ticket_id']}.\n"
        "    - Include: exact reproduction steps, affected file/line, responsible commit, "
        "      expected vs actual behaviour.\n"
        "    - Set severity based on impact: Critical (data loss/security), High (feature broken), "
        "      Medium (degraded), Low (cosmetic).\n"
        "  ENV_ISSUE:\n"
        "    - Create an ops/infra ticket with environment details and service health data.\n"
        "  TEST_BUG:\n"
        "    - Document the test fix needed. No Jira ticket — note it for developer action.\n"
        "  FLAKY / DEPENDENCY_FAILURE:\n"
        "    - Create a tracking ticket with flakiness evidence and retry data.\n\n"
        "After all tickets are created, use jira_comment_adder to post a QE summary comment "
        f"on ticket {state['ticket_id']} listing all created bug ticket IDs."
    )

    subtask = ChatDevSubtask(
        subtask_name="4.2 Defect Resolution",
        instructor_system_prompt=DEFECT_RESOLUTION_INSTRUCTOR,
        assistant_system_prompt=DEFECT_RESOLUTION_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("4.2_defect_resolution", "instructor"),
        assistant_tools=get_tools("4.2_defect_resolution", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "4.2_defect_resolution", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["4.2_defect_resolution"] = solution

    # Extract created ticket IDs from the artifact
    defects_raised = _extract_ticket_ids(solution.artifact)
    logger.info("Defect resolution complete. Tickets raised: %s", defects_raised)

    return {
        **state,
        "solutions": solutions,
        "defects_raised": defects_raised,
        "completed_phases": state.get("completed_phases", []) + ["4.2"],
    }


def _extract_ticket_ids(artifact: str) -> list[str]:
    """Extract Jira ticket IDs (e.g. PROJ-123) from the resolution artifact."""
    pattern = r"\b[A-Z]{2,10}-\d{1,6}\b"
    return list(set(re.findall(pattern, artifact)))
