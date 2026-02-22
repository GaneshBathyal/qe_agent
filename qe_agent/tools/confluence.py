"""
Confluence integration tools.

Used during scope definition and test strategy phases to pull existing
architecture documentation, runbooks, and prior test strategies.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)


def _get_confluence_client():
    """Return an authenticated Confluence client."""
    from atlassian import Confluence

    s = get_settings()
    return Confluence(
        url=s.confluence_server,
        username=s.confluence_user,
        password=s.confluence_api_token,
        cloud=True,
    )


@tool
def confluence_reader(space: str, query: str) -> str:
    """
    Search Confluence for pages matching a query and return their text content.

    Use this during scope definition (Subtask 1.2) to find architecture docs,
    existing test strategies, runbooks, or service dependency documentation.

    Args:
        space: Confluence space key (e.g. "ENG", "QA", "ARCH").
        query: Search term or page title fragment (e.g. "PaymentService architecture").

    Returns:
        Concatenated text content of the top matching pages (up to 5000 chars total).
    """
    try:
        client = _get_confluence_client()

        # Search using CQL
        cql = f'space = "{space}" AND text ~ "{query}" ORDER BY lastModified DESC'
        results = client.cql(cql, limit=5)

        if not results or not results.get("results"):
            return f"No Confluence pages found in space '{space}' matching '{query}'."

        pages_content = []
        for page_ref in results["results"][:5]:
            page_id = page_ref.get("content", {}).get("id") or page_ref.get("id")
            if not page_id:
                continue
            try:
                page = client.get_page_by_id(
                    page_id,
                    expand="body.view",
                )
                title = page.get("title", "Untitled")
                html_body = page.get("body", {}).get("view", {}).get("value", "")

                # Strip HTML tags (simple approach — no extra library needed)
                import re
                text = re.sub(r"<[^>]+>", " ", html_body)
                text = re.sub(r"\s+", " ", text).strip()

                pages_content.append(f"=== {title} ===\n{text[:1500]}")
            except Exception as page_exc:
                logger.warning("Could not fetch page %s: %s", page_id, page_exc)

        if not pages_content:
            return f"Found page references but could not retrieve content for '{query}'."

        combined = "\n\n".join(pages_content)
        return combined[:5000]

    except Exception as exc:
        logger.error("confluence_reader failed (space=%s, query=%s): %s", space, query, exc)
        return f"ERROR reading Confluence: {exc}"


@tool
def openapi_spec_reader(spec_path: str = "") -> str:
    """
    Read an OpenAPI/Swagger specification file from the repository.

    Use this during API test generation (Subtask 2.3) to understand
    endpoint definitions, request/response schemas, and authentication requirements.

    Args:
        spec_path: Path to the OpenAPI spec relative to repo root
                   (e.g. "docs/api/openapi.yaml"). Leave empty to auto-discover.

    Returns:
        YAML or JSON content of the OpenAPI spec (up to 8000 chars).
    """
    import json
    import re
    from pathlib import Path

    try:
        s = get_settings()
        repo_root = Path(s.git_repo_path)

        if spec_path:
            target = repo_root / spec_path
            if not target.exists():
                return f"ERROR: Spec not found at {spec_path}"
            with open(target, "r", encoding="utf-8") as f:
                return f.read()[:8000]

        # Auto-discover common spec locations
        candidates = [
            "openapi.yaml", "openapi.json",
            "swagger.yaml", "swagger.json",
            "docs/openapi.yaml", "docs/api/openapi.yaml",
            "api/openapi.yaml", "src/main/resources/openapi.yaml",
        ]
        for candidate in candidates:
            path = repo_root / candidate
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                logger.info("Auto-discovered OpenAPI spec at %s", candidate)
                return f"# Spec found at: {candidate}\n\n{content[:8000]}"

        return "ERROR: No OpenAPI spec found. Provide the spec_path argument."

    except Exception as exc:
        logger.error("openapi_spec_reader failed: %s", exc)
        return f"ERROR reading OpenAPI spec: {exc}"
