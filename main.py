"""
QE Agent — FastAPI entry point.

Exposes a single webhook endpoint that Jira calls when a PR or ticket
transitions to the "Ready for QA" state. The QE Chat Chain runs in the
background so the webhook responds immediately (202 Accepted).

Endpoints:
  POST /webhook/jira   — Jira webhook trigger
  GET  /health         — Service liveness check
  GET  /runs/{ticket}  — Query run status for a ticket
  GET  /graph          — PNG diagram of the LangGraph state machine
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Optional

import structlog
import uvicorn
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from qe_agent.config.settings import get_settings
from qe_agent.core.chat_chain import QEChatChain

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(level=get_settings().log_level)

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

log = structlog.get_logger(__name__)


# ── Application lifespan ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    log.info("QE Agent starting up", model=get_settings().llm_model)
    yield
    log.info("QE Agent shutting down")


app = FastAPI(
    title="QE Agent — ChatDev Architecture",
    description=(
        "Quality Engineering Agent System based on the ChatDev communicative agents "
        "architecture. Automates the full QA lifecycle via structured bilateral dialogues."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────────

class JiraWebhookPayload(BaseModel):
    """
    Payload sent by Jira automation when a ticket/PR transitions to Ready for QA.
    Configure the Jira webhook to POST to /webhook/jira with this JSON body.
    """
    ticket_id: str = Field(..., description="Jira ticket key, e.g. 'PROJ-123'")
    branch_name: str = Field(..., description="Feature branch to test, e.g. 'feature/PROJ-123'")
    event_type: str = Field(
        default="issue_updated",
        description="Jira event: 'issue_updated' | 'pr_opened' | 'status_changed'",
    )
    triggered_by: Optional[str] = Field(None, description="User who triggered the event")


class WebhookResponse(BaseModel):
    status: str
    ticket: str
    message: str


class RunStatusResponse(BaseModel):
    ticket_id: str
    phases_completed: list[str]
    defects_raised: list[str]
    execution_summary: dict
    error: Optional[str]


# ── In-memory run tracker (replace with Redis/DB in production) ───────────────

_run_results: dict[str, dict] = {}


# ── Background task ───────────────────────────────────────────────────────────

async def run_qe_chain(ticket_id: str, branch_name: str) -> None:
    """
    Execute the full QE Chat Chain in the background.
    Stores the final state in _run_results for status querying.
    """
    log.info("QE chain starting", ticket=ticket_id, branch=branch_name)
    try:
        chain = QEChatChain()
        result = chain.run(ticket_id=ticket_id, branch_name=branch_name)
        _run_results[ticket_id] = result
        log.info(
            "QE chain completed",
            ticket=ticket_id,
            phases=result.get("completed_phases", []),
            defects=result.get("defects_raised", []),
        )
    except Exception as exc:
        log.error("QE chain failed", ticket=ticket_id, error=str(exc))
        _run_results[ticket_id] = {"error": str(exc), "ticket_id": ticket_id}


# ── Webhook signature verification ────────────────────────────────────────────

def _verify_jira_signature(
    body: bytes,
    signature_header: Optional[str],
    secret: str,
) -> bool:
    """
    Verify HMAC-SHA256 signature from Jira webhook (if configured).
    Jira sends: X-Hub-Signature: sha256=<hex_digest>
    """
    if not signature_header:
        # Signature not required if WEBHOOK_SECRET is 'changeme' (dev mode)
        return secret == "changeme"

    if not signature_header.startswith("sha256="):
        return False

    expected = hmac.new(
        secret.encode(), body, hashlib.sha256
    ).hexdigest()
    received = signature_header[len("sha256="):]
    return hmac.compare_digest(expected, received)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/webhook/jira", response_model=WebhookResponse, status_code=202)
async def trigger_qe_chain(
    payload: JiraWebhookPayload,
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: Optional[str] = Header(None, alias="X-Hub-Signature-256"),
) -> WebhookResponse:
    """
    Jira webhook endpoint. Starts the QE Chat Chain in the background.

    Configure in Jira Automation:
      URL:    POST https://your-qe-agent.com/webhook/jira
      Body:   {"ticket_id": "{{issue.key}}", "branch_name": "{{issue.fields.customfield_branch}}"}
    """
    s = get_settings()

    # Validate webhook signature
    body = await request.body()
    if not _verify_jira_signature(body, x_hub_signature_256, s.webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    # Validate event type
    valid_events = {"issue_updated", "pr_opened", "status_changed", "qa_requested"}
    if payload.event_type not in valid_events:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported event_type: {payload.event_type!r}. "
                   f"Accepted: {valid_events}",
        )

    log.info(
        "Webhook received",
        ticket=payload.ticket_id,
        branch=payload.branch_name,
        event=payload.event_type,
        triggered_by=payload.triggered_by,
    )

    # Mark as running
    _run_results[payload.ticket_id] = {"status": "running"}

    # Schedule the chain to run in the background
    background_tasks.add_task(run_qe_chain, payload.ticket_id, payload.branch_name)

    return WebhookResponse(
        status="QE Chain started",
        ticket=payload.ticket_id,
        message=(
            f"QE chain triggered for {payload.ticket_id} on branch '{payload.branch_name}'. "
            "Poll GET /runs/{ticket_id} for status."
        ),
    )


@app.get("/runs/{ticket_id}", response_model=RunStatusResponse)
async def get_run_status(ticket_id: str) -> RunStatusResponse:
    """
    Query the current status of a QE chain run.

    Returns completed phases, raised defect ticket IDs, and execution summary.
    Returns 404 if no run has been triggered for this ticket.
    """
    result = _run_results.get(ticket_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No run found for ticket {ticket_id}")

    exec_results = result.get("execution_results", {})

    return RunStatusResponse(
        ticket_id=ticket_id,
        phases_completed=result.get("completed_phases", []),
        defects_raised=result.get("defects_raised", []),
        execution_summary={
            "total":   exec_results.get("total", 0),
            "passed":  exec_results.get("passed", 0),
            "failed":  exec_results.get("failed", 0),
            "skipped": exec_results.get("skipped", 0),
        },
        error=result.get("error"),
    )


@app.get("/health")
async def health_check() -> dict:
    """Liveness check endpoint."""
    s = get_settings()
    return {
        "status": "healthy",
        "llm_provider": s.llm_provider,
        "llm_model": s.llm_model,
    }


@app.get("/graph", response_class=Response)
async def get_graph_diagram() -> Response:
    """
    Return a PNG diagram of the LangGraph state machine.
    Requires graphviz system package to be installed.
    """
    chain = QEChatChain()
    png_bytes = chain.get_graph_png()
    if png_bytes is None:
        raise HTTPException(
            status_code=500,
            detail="Could not generate graph diagram. Ensure graphviz is installed.",
        )
    return Response(content=png_bytes, media_type="image/png")


@app.get("/")
async def root() -> dict:
    return {
        "service": "QE Agent",
        "architecture": "ChatDev — Communicative Agents for QA (arXiv:2307.07924)",
        "docs": "/docs",
        "health": "/health",
        "webhook": "POST /webhook/jira",
    }


# ── Dev server entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=get_settings().log_level.lower(),
    )
