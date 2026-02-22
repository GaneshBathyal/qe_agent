"""
Tool registry — maps each subtask to its instructor/assistant tool sets.

Every agent in every subtask has access to only the tools it needs.
Instructor agents generally have read-only tools; write tools (jira_attacher,
jira_bug_creator, ci_trigger, etc.) are assistant-only per the spec.
"""

from __future__ import annotations

import logging

from qe_agent.tools.ci import (
    ci_trigger,
    env_checker,
    log_reader,
    result_collector,
    service_health_checker,
)
from qe_agent.tools.confluence import confluence_reader, openapi_spec_reader
from qe_agent.tools.git import (
    codebase_scanner,
    code_reader,
    git_blame,
    git_diff_fetcher,
)
from qe_agent.tools.jira import (
    jira_attacher,
    jira_bug_creator,
    jira_comment_adder,
    jira_fetcher,
)
from qe_agent.tools.vector_store import (
    milvus_pattern_search,
    postman_template_fetcher,
    test_template_fetcher,
)

logger = logging.getLogger(__name__)

# ── Tool registry ─────────────────────────────────────────────────────────────
# Keys match subtask identifiers used in QEChatChain node names.
# Structure: { subtask_key: { "instructor": [...], "assistant": [...] } }

TOOL_REGISTRY: dict[str, dict[str, list]] = {

    # ── PHASE 1: PLANNING ─────────────────────────────────────────────────────

    "1.1_requirements_analysis": {
        "instructor": [jira_fetcher, git_diff_fetcher],
        "assistant":  [jira_fetcher, git_diff_fetcher, confluence_reader],
    },

    "1.2_scope_definition": {
        "instructor": [jira_fetcher],
        "assistant":  [code_reader, confluence_reader, codebase_scanner],
    },

    "1.3_test_strategy": {
        "instructor": [],
        "assistant":  [jira_attacher],
    },

    # ── PHASE 2: TEST GENERATION ──────────────────────────────────────────────

    "2.1_backend_tests": {
        "instructor": [],
        "assistant":  [code_reader, test_template_fetcher, milvus_pattern_search],
    },

    "2.2_frontend_tests": {
        "instructor": [],
        "assistant":  [code_reader, test_template_fetcher, milvus_pattern_search],
    },

    "2.3_api_tests": {
        "instructor": [],
        "assistant":  [
            code_reader,
            openapi_spec_reader,
            test_template_fetcher,
            postman_template_fetcher,
        ],
    },

    "2.4_test_review": {
        "instructor": [],
        "assistant":  [],    # Review via LLM reasoning only — no external tools needed
    },

    # ── PHASE 3: EXECUTION ────────────────────────────────────────────────────

    "3.1_env_validation": {
        "instructor": [],
        "assistant":  [env_checker, service_health_checker],
    },

    "3.2_test_execution": {
        "instructor": [],
        "assistant":  [ci_trigger, result_collector],
    },

    # ── PHASE 4: DEFECT DETECTION ─────────────────────────────────────────────

    "4.1_failure_analysis": {
        "instructor": [],
        "assistant":  [log_reader, code_reader, git_blame],
    },

    "4.2_defect_resolution": {
        "instructor": [],
        "assistant":  [jira_bug_creator, jira_comment_adder],
    },
}


def get_tools(subtask_key: str, role: str) -> list:
    """
    Retrieve the tool list for a specific subtask and role.

    Args:
        subtask_key: e.g. "2.1_backend_tests"
        role:        "instructor" | "assistant"

    Returns:
        List of LangChain tool objects, or empty list if not found.
    """
    entry = TOOL_REGISTRY.get(subtask_key, {})
    tools = entry.get(role, [])
    if not tools and role == "assistant":
        logger.debug("Subtask %s assistant has no tools (LLM reasoning only)", subtask_key)
    return tools
