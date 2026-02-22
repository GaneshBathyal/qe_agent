"""
Jira integration tools.

All tools are decorated with @tool so LangChain agents can discover and call them
based on their docstrings. Credentials are loaded from settings.
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)


def _get_jira_client():
    """Return an authenticated Jira client (lazy init)."""
    from atlassian import Jira

    s = get_settings()
    return Jira(
        url=s.jira_server,
        username=s.jira_user,
        password=s.jira_api_token,
        cloud=True,
    )


@tool
def jira_fetcher(ticket_id: str) -> dict:
    """
    Fetch Jira ticket details including summary, description, acceptance criteria,
    linked tickets, priority, assignee, and attachments.

    Use this before requirements analysis or when you need to understand
    what the ticket is asking for.

    Args:
        ticket_id: Jira ticket key, e.g. "PROJ-123".

    Returns:
        Dict with keys: id, summary, description, status, priority, assignee,
        acceptance_criteria, linked_issues, labels.
    """
    try:
        client = _get_jira_client()
        issue = client.issue(ticket_id)
        fields = issue.get("fields", {})

        # Extract acceptance criteria from description or custom field
        description = fields.get("description", "") or ""
        acceptance_criteria = ""
        if "Acceptance Criteria" in description:
            parts = description.split("Acceptance Criteria", 1)
            acceptance_criteria = parts[1][:2000] if len(parts) > 1 else ""

        # Linked issues
        links = fields.get("issuelinks", [])
        linked_issues = []
        for link in links:
            inward = link.get("inwardIssue", {})
            outward = link.get("outwardIssue", {})
            if inward:
                linked_issues.append({"key": inward.get("key"), "type": link.get("type", {}).get("name")})
            if outward:
                linked_issues.append({"key": outward.get("key"), "type": link.get("type", {}).get("name")})

        return {
            "id": ticket_id,
            "summary": fields.get("summary", ""),
            "description": description[:3000],
            "status": fields.get("status", {}).get("name", ""),
            "priority": fields.get("priority", {}).get("name", ""),
            "assignee": (fields.get("assignee") or {}).get("displayName", "Unassigned"),
            "acceptance_criteria": acceptance_criteria[:2000],
            "linked_issues": linked_issues,
            "labels": fields.get("labels", []),
            "components": [c.get("name") for c in fields.get("components", [])],
        }
    except Exception as exc:
        logger.error("jira_fetcher failed for %s: %s", ticket_id, exc)
        return {"error": str(exc), "ticket_id": ticket_id}


@tool
def jira_attacher(ticket_id: str, document: str, filename: str) -> bool:
    """
    Attach a document (test plan, report, analysis) to a Jira ticket as a file attachment.

    Use this at the end of Subtask 1.3 to attach the approved test strategy to the Jira ticket.

    Args:
        ticket_id: Jira ticket key, e.g. "PROJ-123".
        document:  Content to attach (plain text or markdown).
        filename:  Name of the attachment file, e.g. "test_strategy.md".

    Returns:
        True if attachment was successful, False otherwise.
    """
    import io

    try:
        client = _get_jira_client()
        file_obj = io.BytesIO(document.encode("utf-8"))
        client.add_attachment(issue_key=ticket_id, filename=filename, content=file_obj)
        logger.info("Attached %s to %s", filename, ticket_id)
        return True
    except Exception as exc:
        logger.error("jira_attacher failed for %s: %s", ticket_id, exc)
        return False


@tool
def jira_bug_creator(
    summary: str,
    description: str,
    severity: str,
    steps: str,
) -> str:
    """
    Create a new bug ticket in Jira with full reproduction information.

    Use this during defect resolution (Subtask 4.2) to file bug tickets
    for each confirmed CODE_BUG or ENV_ISSUE failure.

    Args:
        summary:     One-line bug description (shown as ticket title).
        description: Detailed description including affected code, expected vs actual behaviour.
        severity:    Bug severity: "Critical", "High", "Medium", or "Low".
        steps:       Step-by-step reproduction instructions.

    Returns:
        The created Jira ticket ID (e.g. "BUG-456"), or an error string.
    """
    try:
        s = get_settings()
        client = _get_jira_client()

        full_description = (
            f"{description}\n\n"
            f"*Steps to Reproduce:*\n{steps}\n\n"
            f"*Severity:* {severity}\n"
            f"*Found by:* QE Agent (automated)"
        )

        # Map severity to Jira priority
        priority_map = {
            "critical": "Highest",
            "high": "High",
            "medium": "Medium",
            "low": "Low",
        }
        priority = priority_map.get(severity.lower(), "Medium")

        issue = client.create_issue(fields={
            "project": {"key": s.jira_project_key},
            "issuetype": {"name": "Bug"},
            "summary": summary,
            "description": full_description,
            "priority": {"name": priority},
            "labels": ["qe-agent", "automated"],
        })
        ticket_key = issue.get("key", "UNKNOWN")
        logger.info("Created bug ticket %s: %s", ticket_key, summary)
        return ticket_key
    except Exception as exc:
        logger.error("jira_bug_creator failed: %s", exc)
        return f"ERROR: {exc}"


@tool
def jira_comment_adder(ticket_id: str, comment: str) -> bool:
    """
    Add a comment to a Jira ticket.

    Use this to post QE run summaries, test results, or status updates
    back to the originating ticket.

    Args:
        ticket_id: Jira ticket key.
        comment:   Markdown-formatted comment text.

    Returns:
        True if successful.
    """
    try:
        client = _get_jira_client()
        client.issue_add_comment(ticket_id, comment)
        return True
    except Exception as exc:
        logger.error("jira_comment_adder failed: %s", exc)
        return False
