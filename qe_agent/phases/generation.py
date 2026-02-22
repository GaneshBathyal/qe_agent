"""
Phase 2 — Test Generation
Subtasks 2.1, 2.2, 2.3, 2.4

Each subtask runs a ChatDevSubtask dialogue to generate a complete, reviewed
test suite for the backend, frontend, and API layers.
"""

from __future__ import annotations

import logging

from qe_agent.config.prompts import (
    API_TEST_ASSISTANT,
    API_TEST_INSTRUCTOR,
    BACKEND_TEST_ASSISTANT,
    BACKEND_TEST_INSTRUCTOR,
    FRONTEND_TEST_ASSISTANT,
    FRONTEND_TEST_INSTRUCTOR,
    TEST_REVIEW_ASSISTANT,
    TEST_REVIEW_INSTRUCTOR,
)
from qe_agent.core.phase_bridge import PhaseBridge
from qe_agent.core.subtask_dialogue import ChatDevSubtask
from qe_agent.tools.registry import get_tools

logger = logging.getLogger(__name__)
bridge = PhaseBridge()


# ── Subtask 2.1 — Backend Test Design ────────────────────────────────────────

def run_backend_tests(state: dict, llm, memory) -> dict:
    """
    Subtask 2.1
    Instructor: Test Designer  |  Assistant: Backend Test Generator
    Deliverable: pytest / JUnit 5 test files with full coverage of modified backend code.
    """
    logger.info("[Phase 2.1] Backend Test Design — ticket=%s", state["ticket_id"])

    # Pull strategy context to know case counts and which modules are in scope
    strategy = state.get("solutions", {}).get("1.3_test_strategy")
    strategy_snippet = (
        f"\nTest strategy decisions:\n{strategy.summary}\n"
        f"Key decisions: {'; '.join(strategy.key_decisions)}"
        if strategy else ""
    )

    task_description = (
        "Generate complete backend unit and integration test files for all "
        "in-scope backend modules identified in the test strategy.\n\n"
        "Requirements:\n"
        "  - Use code_reader to read every modified source file before writing tests.\n"
        "  - Use test_template_fetcher('backend') to get the project's test pattern.\n"
        "  - Use milvus_pattern_search to find similar historical test patterns.\n"
        "  - Every @Test method must have a complete body — NO stubs, NO TODO comments.\n"
        "  - Mock all external dependencies explicitly (database, HTTP clients, etc.).\n"
        "  - Cover: happy path, error/exception paths, boundary values, idempotency.\n"
        f"{strategy_snippet}"
    )

    subtask = ChatDevSubtask(
        subtask_name="2.1 Backend Test Design",
        instructor_system_prompt=BACKEND_TEST_INSTRUCTOR,
        assistant_system_prompt=BACKEND_TEST_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("2.1_backend_tests", "instructor"),
        assistant_tools=get_tools("2.1_backend_tests", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "2.1_backend_tests", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["2.1_backend_tests"] = solution

    new_context = bridge.build_context(solution, "2.2 Frontend Test Design")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["2.1"],
    }


# ── Subtask 2.2 — Frontend Test Design ───────────────────────────────────────

def run_frontend_tests(state: dict, llm, memory) -> dict:
    """
    Subtask 2.2
    Instructor: Test Designer  |  Assistant: Frontend Test Generator
    Deliverable: Playwright / Cypress / Jest test files.
    """
    logger.info("[Phase 2.2] Frontend Test Design — ticket=%s", state["ticket_id"])

    task_description = (
        "Generate complete frontend test files for all in-scope UI components "
        "and user flows identified in the test strategy.\n\n"
        "Requirements:\n"
        "  - Use code_reader to read modified component files before writing tests.\n"
        "  - Use test_template_fetcher('frontend') to get the project's Playwright/Cypress pattern.\n"
        "  - Use milvus_pattern_search for similar historical UI test patterns.\n"
        "  - Use data-testid selectors exclusively — no CSS class or XPath selectors.\n"
        "  - Handle async operations with proper Playwright waitFor or Cypress cy.wait patterns.\n"
        "  - Cover: render/mount, user interactions, form validation, error states.\n"
        "  - NO stubs, NO TODO comments — complete test bodies only."
    )

    subtask = ChatDevSubtask(
        subtask_name="2.2 Frontend Test Design",
        instructor_system_prompt=FRONTEND_TEST_INSTRUCTOR,
        assistant_system_prompt=FRONTEND_TEST_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("2.2_frontend_tests", "instructor"),
        assistant_tools=get_tools("2.2_frontend_tests", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "2.2_frontend_tests", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["2.2_frontend_tests"] = solution

    new_context = bridge.build_context(solution, "2.3 API Test Design")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["2.2"],
    }


# ── Subtask 2.3 — API Test Design ────────────────────────────────────────────

def run_api_tests(state: dict, llm, memory) -> dict:
    """
    Subtask 2.3
    Instructor: Test Designer  |  Assistant: API Test Generator
    Deliverable: k6 scripts or Postman collection for in-scope endpoints.
    """
    logger.info("[Phase 2.3] API Test Design — ticket=%s", state["ticket_id"])

    task_description = (
        "Generate complete API test scripts for all in-scope API endpoints "
        "identified in the test strategy.\n\n"
        "Requirements:\n"
        "  - Use openapi_spec_reader to get endpoint definitions, schemas, and auth.\n"
        "  - Use test_template_fetcher('api') for the k6 template pattern.\n"
        "  - Use postman_template_fetcher if a Postman collection is preferred.\n"
        "  - Cover per endpoint: success (2xx), client error (4xx), server error (5xx), "
        "    auth boundary (401/403).\n"
        "  - Use environment variables for base_url and credentials — NEVER hardcode.\n"
        "  - For performance endpoints, include load test thresholds (p95 < 500ms).\n"
        "  - NO stubs — every test must have complete assertions."
    )

    subtask = ChatDevSubtask(
        subtask_name="2.3 API Test Design",
        instructor_system_prompt=API_TEST_INSTRUCTOR,
        assistant_system_prompt=API_TEST_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("2.3_api_tests", "instructor"),
        assistant_tools=get_tools("2.3_api_tests", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "2.3_api_tests", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["2.3_api_tests"] = solution

    # For the review subtask, aggregate all generated test suites into one context block
    all_test_solutions = ["2.1_backend_tests", "2.2_frontend_tests", "2.3_api_tests"]
    combined_context = bridge.build_multi_context(
        solutions=solutions,
        next_subtask_name="2.4 Test Code Review",
        include_subtasks=all_test_solutions,
    )

    return {
        **state,
        "solutions": solutions,
        "current_context": combined_context,
        "completed_phases": state.get("completed_phases", []) + ["2.3"],
    }


# ── Subtask 2.4 — Test Code Review ───────────────────────────────────────────

def run_test_review(state: dict, llm, memory) -> dict:
    """
    Subtask 2.4
    Instructor: Senior QA Reviewer  |  Assistant: Test Generator (review mode)
    Deliverable: Approved test suite with coverage report and any applied fixes.
    """
    logger.info("[Phase 2.4] Test Code Review — ticket=%s", state["ticket_id"])

    # Gather coverage targets from test strategy
    strategy = state.get("solutions", {}).get("1.3_test_strategy")
    coverage_target = "85%" if not strategy else "per strategy"

    task_description = (
        "Review all generated test suites (backend, frontend, API) for quality issues.\n\n"
        "Review criteria:\n"
        "  1. Coverage gaps: are all in-scope modules covered?\n"
        "  2. Flaky patterns: time-dependent assertions, non-deterministic data, "
        "     missing waits, non-isolated tests.\n"
        "  3. Hardcoded values: credentials, URLs, IDs that should be env vars or fixtures.\n"
        "  4. Weak assertions: assertTrue(true), empty catch blocks, missing error messages.\n"
        "  5. Improper mocking: over-mocked tests that test nothing, under-mocked tests "
        "     that hit real services.\n"
        "  6. Missing edge cases from the risk assessment.\n\n"
        "Output:\n"
        "  A. Review report with findings (severity: BLOCKER / MAJOR / MINOR).\n"
        f"  B. Coverage estimate vs target ({coverage_target}).\n"
        "  C. Corrected test code for any BLOCKER or MAJOR findings (inline fixes).\n"
        "  Approval only when no BLOCKER issues remain."
    )

    subtask = ChatDevSubtask(
        subtask_name="2.4 Test Code Review",
        instructor_system_prompt=TEST_REVIEW_INSTRUCTOR,
        assistant_system_prompt=TEST_REVIEW_ASSISTANT,
        task_description=task_description,
        instructor_tools=get_tools("2.4_test_review", "instructor"),
        assistant_tools=get_tools("2.4_test_review", "assistant"),
        llm=llm,
    )

    solution = subtask.run(context_from_previous=state["current_context"])
    memory.save_solution(state["ticket_id"], "2.4_test_review", solution)

    solutions = dict(state.get("solutions", {}))
    solutions["2.4_test_review"] = solution

    new_context = bridge.build_context(solution, "3.1 Environment Validation")

    return {
        **state,
        "solutions": solutions,
        "current_context": new_context,
        "completed_phases": state.get("completed_phases", []) + ["2.4"],
    }
