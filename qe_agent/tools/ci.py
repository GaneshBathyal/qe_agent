"""
CI/CD and environment tooling.

Supports GitHub Actions and Jenkins pipelines.
Environment health checks used in Phase 3 (execution).
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import httpx
from langchain_core.tools import tool

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)


# ── Environment validation tools ──────────────────────────────────────────────

@tool
def env_checker(env_name: str) -> dict:
    """
    Check the overall health of a test environment by name.

    Returns a summary of all required services (database, API, message broker, etc.)
    and their current health status.

    Use this at the start of Subtask 3.1 to confirm the environment is ready
    before triggering test execution.

    Args:
        env_name: Environment identifier (e.g. "staging", "qa-env-1", "uat").

    Returns:
        Dict with keys:
          - environment: str
          - overall_status: "healthy" | "degraded" | "unhealthy"
          - services: list of {name, status, url, latency_ms}
          - ready_for_testing: bool
    """
    # In a real implementation, this would read an env registry (Consul, AWS Parameter Store, etc.)
    # and ping each service health endpoint. Here we provide a working skeleton.
    try:
        # Example: known service health endpoints per environment
        service_registry = {
            "staging": [
                {"name": "api-gateway", "url": "http://staging-api:8080/health"},
                {"name": "postgres",    "url": "http://staging-db:5432/health"},
                {"name": "redis",       "url": "http://staging-redis:6379/health"},
            ],
            "qa-env-1": [
                {"name": "api",         "url": "http://qa1-api:8080/actuator/health"},
                {"name": "postgres",    "url": "http://qa1-db:5432/health"},
            ],
        }

        services_to_check = service_registry.get(env_name, [])
        if not services_to_check:
            return {
                "environment": env_name,
                "overall_status": "unknown",
                "services": [],
                "ready_for_testing": False,
                "warning": f"No service registry entry found for environment '{env_name}'",
            }

        results = []
        all_healthy = True

        for svc in services_to_check:
            try:
                start = time.monotonic()
                resp = httpx.get(svc["url"], timeout=5.0)
                latency_ms = (time.monotonic() - start) * 1000
                status = "healthy" if resp.status_code < 400 else "unhealthy"
            except Exception as e:
                latency_ms = -1
                status = "unhealthy"
                logger.warning("Health check failed for %s: %s", svc["name"], e)

            if status != "healthy":
                all_healthy = False

            results.append({
                "name": svc["name"],
                "status": status,
                "url": svc["url"],
                "latency_ms": round(latency_ms, 1),
            })

        overall = "healthy" if all_healthy else "degraded" if any(
            r["status"] == "healthy" for r in results
        ) else "unhealthy"

        return {
            "environment": env_name,
            "overall_status": overall,
            "services": results,
            "ready_for_testing": all_healthy,
        }

    except Exception as exc:
        logger.error("env_checker failed for %s: %s", env_name, exc)
        return {"error": str(exc), "environment": env_name, "ready_for_testing": False}


@tool
def service_health_checker(service_url: str, service_name: str = "") -> dict:
    """
    Ping a specific service health endpoint and return the status.

    Use this for granular checks on individual service health.

    Args:
        service_url:  Full URL of the health endpoint (e.g. "http://api:8080/health").
        service_name: Human-readable name for logging (optional).

    Returns:
        Dict with: status, status_code, latency_ms, response_body.
    """
    try:
        start = time.monotonic()
        resp = httpx.get(service_url, timeout=10.0)
        latency_ms = (time.monotonic() - start) * 1000
        return {
            "service": service_name or service_url,
            "status": "healthy" if resp.status_code < 400 else "unhealthy",
            "status_code": resp.status_code,
            "latency_ms": round(latency_ms, 1),
            "response_body": resp.text[:500],
        }
    except Exception as exc:
        return {
            "service": service_name or service_url,
            "status": "unreachable",
            "error": str(exc),
            "latency_ms": -1,
        }


# ── Log reader tool ───────────────────────────────────────────────────────────

@tool
def log_reader(run_id: str, filter_level: str = "ERROR") -> list[str]:
    """
    Read execution logs for a test run, filtered by log level.

    Use this during failure analysis (Subtask 4.1) to read raw error logs
    for failed tests and identify root causes before inspecting source code.

    Args:
        run_id:       The CI run ID returned by ci_trigger.
        filter_level: Log level to filter on — "ERROR", "WARN", "INFO", or "ALL".
                      Defaults to "ERROR" to surface failures immediately.

    Returns:
        List of matching log lines (up to 200 lines).
    """
    s = get_settings()
    try:
        if s.ci_provider == "github_actions":
            return _read_github_logs(run_id, filter_level, s)
        elif s.ci_provider == "jenkins":
            return _read_jenkins_logs(run_id, filter_level, s)
        return [f"Unsupported CI provider: {s.ci_provider}"]
    except Exception as exc:
        logger.error("log_reader failed for run %s: %s", run_id, exc)
        return [f"ERROR reading logs: {exc}"]


def _read_github_logs(run_id: str, filter_level: str, s) -> list[str]:
    headers = {
        "Authorization": f"Bearer {s.github_token}",
        "Accept": "application/vnd.github.v3+json",
    }
    jobs_url = f"{s.github_actions_url}/repos/{s.github_repo}/actions/runs/{run_id}/jobs"
    jobs_resp = httpx.get(jobs_url, headers=headers)
    jobs = jobs_resp.json().get("jobs", [])
    lines = []
    for job in jobs:
        log_resp = httpx.get(
            f"{s.github_actions_url}/repos/{s.github_repo}/actions/jobs/{job['id']}/logs",
            headers=headers,
            follow_redirects=True,
        )
        if log_resp.status_code == 200:
            for line in log_resp.text.splitlines():
                if _level_matches(line, filter_level):
                    lines.append(line)
    return lines[:200]


def _read_jenkins_logs(run_id: str, filter_level: str, s) -> list[str]:
    log_url = f"{s.jenkins_url}/job/{run_id}/lastBuild/consoleText"
    resp = httpx.get(log_url, auth=(s.jenkins_user, s.jenkins_token))
    if resp.status_code != 200:
        return [f"Could not fetch Jenkins logs: {resp.status_code}"]
    return [
        line for line in resp.text.splitlines()
        if _level_matches(line, filter_level)
    ][:200]


def _level_matches(line: str, level: str) -> bool:
    return level == "ALL" or level.upper() in line.upper()


# ── CI/CD trigger tools ───────────────────────────────────────────────────────

@tool
def ci_trigger(pipeline: str, params: dict) -> str:
    """
    Trigger a CI/CD pipeline and return the run ID for result collection.

    Supports GitHub Actions workflows and Jenkins jobs.
    The pipeline parameter should be the workflow file name (GitHub Actions)
    or job name (Jenkins).

    Args:
        pipeline: Pipeline/workflow name (e.g. "run-qe-tests.yml" or "QE-Test-Suite").
        params:   Key-value parameters to pass to the pipeline
                  (e.g. {"branch": "feature/JIRA-123", "test_suite": "unit"}).

    Returns:
        Run ID string (e.g. "12345678" for GitHub Actions) or error message.
    """
    s = get_settings()
    try:
        if s.ci_provider == "github_actions":
            return _trigger_github_actions(pipeline, params, s)
        elif s.ci_provider == "jenkins":
            return _trigger_jenkins(pipeline, params, s)
        else:
            return f"ERROR: Unsupported CI provider: {s.ci_provider}"
    except Exception as exc:
        logger.error("ci_trigger failed for pipeline %s: %s", pipeline, exc)
        return f"ERROR: {exc}"


def _trigger_github_actions(pipeline: str, params: dict, s) -> str:
    """Trigger a GitHub Actions workflow_dispatch event."""
    ref = params.pop("branch", "main")
    url = f"{s.github_actions_url}/repos/{s.github_repo}/actions/workflows/{pipeline}/dispatches"
    headers = {
        "Authorization": f"Bearer {s.github_token}",
        "Accept": "application/vnd.github.v3+json",
    }
    payload = {"ref": ref, "inputs": {k: str(v) for k, v in params.items()}}

    resp = httpx.post(url, json=payload, headers=headers, timeout=30.0)
    if resp.status_code not in (204, 200):
        return f"ERROR: GitHub Actions dispatch failed: {resp.status_code} {resp.text}"

    # Retrieve the run ID of the newly triggered run (poll briefly)
    time.sleep(3)
    runs_url = f"{s.github_actions_url}/repos/{s.github_repo}/actions/workflows/{pipeline}/runs"
    runs_resp = httpx.get(runs_url, headers=headers, params={"per_page": 1})
    runs_data = runs_resp.json()
    runs = runs_data.get("workflow_runs", [])
    if runs:
        run_id = str(runs[0]["id"])
        logger.info("Triggered GitHub Actions run %s for %s", run_id, pipeline)
        return run_id
    return "TRIGGERED_NO_ID"


def _trigger_jenkins(pipeline: str, params: dict, s) -> str:
    """Trigger a Jenkins parameterised build."""
    url = f"{s.jenkins_url}/job/{pipeline}/buildWithParameters"
    resp = httpx.post(
        url,
        params=params,
        auth=(s.jenkins_user, s.jenkins_token),
        timeout=30.0,
    )
    if resp.status_code not in (200, 201):
        return f"ERROR: Jenkins trigger failed: {resp.status_code}"

    queue_url = resp.headers.get("Location", "")
    # Poll queue to get build number
    if queue_url:
        time.sleep(5)
        queue_resp = httpx.get(
            queue_url + "api/json",
            auth=(s.jenkins_user, s.jenkins_token),
        )
        build_num = queue_resp.json().get("executable", {}).get("number", "UNKNOWN")
        return str(build_num)
    return "TRIGGERED_NO_ID"


@tool
def result_collector(run_id: str) -> dict:
    """
    Collect test results from a completed CI run.

    Polls until the run completes (up to 20 minutes) and returns structured results
    including passed/failed/skipped counts and stack traces for failures.

    Args:
        run_id: The CI run ID returned by ci_trigger.

    Returns:
        Dict with: run_id, status, total, passed, failed, skipped, failed_tests,
                   duration_seconds.
    """
    s = get_settings()
    try:
        if s.ci_provider == "github_actions":
            return _collect_github_results(run_id, s)
        elif s.ci_provider == "jenkins":
            return _collect_jenkins_results(run_id, s)
        else:
            return {"error": f"Unsupported CI provider: {s.ci_provider}"}
    except Exception as exc:
        logger.error("result_collector failed for run %s: %s", run_id, exc)
        return {"error": str(exc), "run_id": run_id}


def _collect_github_results(run_id: str, s) -> dict:
    """Poll GitHub Actions run until completion, then parse test results."""
    headers = {
        "Authorization": f"Bearer {s.github_token}",
        "Accept": "application/vnd.github.v3+json",
    }
    run_url = f"{s.github_actions_url}/repos/{s.github_repo}/actions/runs/{run_id}"

    # Poll for up to 20 minutes
    max_polls = 40
    for _ in range(max_polls):
        resp = httpx.get(run_url, headers=headers)
        data = resp.json()
        conclusion = data.get("conclusion")
        status = data.get("status")

        if status == "completed":
            break
        logger.info("Run %s status: %s — waiting...", run_id, status)
        time.sleep(30)

    # Get jobs for detailed results
    jobs_resp = httpx.get(f"{run_url}/jobs", headers=headers)
    jobs_data = jobs_resp.json()

    passed = 0
    failed = 0
    skipped = 0
    failed_tests = []

    for job in jobs_data.get("jobs", []):
        for step in job.get("steps", []):
            if step.get("conclusion") == "success":
                passed += 1
            elif step.get("conclusion") == "failure":
                failed += 1
                failed_tests.append({
                    "name": step.get("name"),
                    "error": f"Step failed in job {job.get('name')}",
                    "stack_trace": "",
                })
            elif step.get("conclusion") == "skipped":
                skipped += 1

    return {
        "run_id": run_id,
        "status": data.get("conclusion", "unknown"),
        "total": passed + failed + skipped,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "failed_tests": failed_tests,
        "duration_seconds": data.get("run_duration_ms", 0) / 1000,
        "html_url": data.get("html_url", ""),
    }


def _collect_jenkins_results(run_id: str, s) -> dict:
    """Poll Jenkins build until completion and parse test report."""
    build_url = f"{s.jenkins_url}/job/{run_id}/lastBuild"
    auth = (s.jenkins_user, s.jenkins_token)

    # Poll for completion
    for _ in range(40):
        resp = httpx.get(f"{build_url}/api/json", auth=auth)
        data = resp.json()
        if not data.get("building", True):
            break
        time.sleep(30)

    # Parse test results
    test_resp = httpx.get(f"{build_url}/testReport/api/json", auth=auth)
    test_data = test_resp.json() if test_resp.status_code == 200 else {}

    failed_tests = []
    for suite in test_data.get("suites", []):
        for case in suite.get("cases", []):
            if case.get("status") in ("FAILED", "REGRESSION"):
                failed_tests.append({
                    "name": f"{case.get('className')}.{case.get('name')}",
                    "error": case.get("errorDetails", ""),
                    "stack_trace": case.get("errorStackTrace", ""),
                })

    return {
        "run_id": run_id,
        "status": "failure" if data.get("result") == "FAILURE" else "success",
        "total": test_data.get("totalCount", 0),
        "passed": test_data.get("passCount", 0),
        "failed": test_data.get("failCount", 0),
        "skipped": test_data.get("skipCount", 0),
        "failed_tests": failed_tests,
        "duration_seconds": data.get("duration", 0),
    }
