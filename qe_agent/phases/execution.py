"""
Phase 3 — Execution
Subtasks 3.1, 3.2

Validates the test environment, triggers the CI/CD pipeline, and
collects structured execution results (passed/failed/skipped + stack traces).
"""

from __future__ import annotations

import logging

from qe_agent.config.prompts import (
    ENV_VALIDATION_ASSISTANT,
    ENV_VALIDATION_INSTRUCTOR,
    TEST_EXECUTION_ASSISTANT,
    TEST_EXECUTION_INSTRUCTOR,
)
from qe_agent.core.phase_bridge import PhaseBridge
from qe_agent.core.subtask_dialogue import ChatDevSubtask
from qe_agent.tools.registry import get_tools

logger = logging.getLogger(__name__)
bridge = PhaseBridge()


# ── Subtask 3.1 — Environment Validation ─────────────────────────────────────

def run_env_validation(state: dict, llm, memory) -> dict:
    """
    Subtask 3.1
    Instructor: Test Executor  |  Assistant: DevOps Agent
    Deliverable: Environment readiness confirmation with service health matrix.
    """
    logger.info("[Phase 3.1] Environment Validation — ticket=%s", state["ticket_id"])

    task_description = (
        "Validate that the test environment is ready for test execution.\n\n"
        "Steps:\n"
        "  1. Use env_checker to check the target environment (e.g. 'staging' or 'qa-env-1').\n"
        "  2. For any unhealthy service, use service_health_checker for detailed diagnostics.\n"
        "  3. Produce an environment readiness report:\n"
        "       - Overall status: READY / DEGRADED / NOT READY\n"
        "       - Service health matrix: service name, status, latency\n"
        "       - Any blocking issues that must be resolved before testing.\n"
        "  4. Only confirm READY if ALL required services are healthy.\n"
        "  Never approve an unhealthy environment to proceed — flag blockers explicitly."
    )

    subtask = ChatDevSubtask(
        subtask_name="3.1 Environment Validation",
        instructor_system_prompt=ENV_VALIDATION_INSTRUCTOR,
        assistant_system_prompt=ENV_VALIDATION_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("3.1_env_validation", "instructor"),
        assistant_tools=get_tools("3.1_env_validation", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "3.1_env_validation", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["3.1_env_validation"] = solution

    new_context = bridge.build_context(solution, "3.2 Test Run and Collection")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["3.1"],
    }


# ── Subtask 3.2 — Test Run and Collection ────────────────────────────────────

def run_test_execution(state: dict, llm, memory) -> dict:
    """
    Subtask 3.2
    Instructor: Test Executor  |  Assistant: CI/CD Agent
    Deliverable: Structured test results (passed/failed/skipped + stack traces).
    """
    logger.info("[Phase 3.2] Test Execution — ticket=%s branch=%s",
                state["ticket_id"], state["branch_name"])

    task_description = (
        f"Trigger and collect the test run for branch '{state['branch_name']}' "
        f"on ticket {state['ticket_id']}.\n\n"
        "Steps:\n"
        "  1. Use ci_trigger to start the appropriate pipeline with the branch name as parameter.\n"
        "     Pipeline name should match the test strategy (unit/integration/e2e).\n"
        "  2. Use result_collector with the returned run_id to wait for completion.\n"
        "  3. Produce structured execution results:\n"
        "       - Total / Passed / Failed / Skipped counts\n"
        "       - For each failed test: test name, error message, full stack trace\n"
        "       - Overall duration in seconds\n"
        "  4. Do NOT approve until result_collector returns a completed run."
    )

    subtask = ChatDevSubtask(
        subtask_name="3.2 Test Run and Collection",
        instructor_system_prompt=TEST_EXECUTION_INSTRUCTOR,
        assistant_system_prompt=TEST_EXECUTION_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("3.2_test_execution", "instructor"),
        assistant_tools=get_tools("3.2_test_execution", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "3.2_test_execution", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["3.2_test_execution"] = solution

    # Extract execution_results from the solution artifact for the state
    execution_results = _parse_execution_results(solution.artifact)
    memory.save_execution_results(state["ticket_id"], execution_results)

    new_context = bridge.build_context(solution, "4.1 Failure Analysis")

    return {
        **state,
        "solutions": solutions,
        "execution_results": execution_results,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["3.2"],
    }


def _parse_execution_results(artifact: str) -> dict:
    """
    Extract structured execution results from the assistant's artifact text.
    Falls back to a minimal dict if parsing fails (the LangGraph router handles it).
    """
    import json
    import re

    # Try to extract JSON block from the artifact
    json_match = re.search(r"```json\n([\s\S]*?)```", artifact)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try raw JSON in the artifact
    json_match = re.search(r'\{[\s\S]*"failed"[\s\S]*\}', artifact)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    # Heuristic extraction from text
    failed_count = 0
    passed_count = 0
    skipped_count = 0

    for line in artifact.splitlines():
        line_lower = line.lower()
        if "failed" in line_lower:
            nums = re.findall(r"\d+", line)
            if nums:
                failed_count = int(nums[0])
        if "passed" in line_lower:
            nums = re.findall(r"\d+", line)
            if nums:
                passed_count = int(nums[0])
        if "skipped" in line_lower:
            nums = re.findall(r"\d+", line)
            if nums:
                skipped_count = int(nums[0])

    return {
        "run_id": "unknown",
        "total": passed_count + failed_count + skipped_count,
        "passed": passed_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "failed_tests": [],
        "duration_seconds": 0.0,
    }
