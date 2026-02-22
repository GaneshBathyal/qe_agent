"""
Git / GitHub integration tools.

Provides source code reading, diff fetching, and blame operations
for requirements analysis and defect detection phases.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)


def _get_repo():
    """Return a GitPython Repo instance for the configured repository."""
    import git

    s = get_settings()
    repo_path = s.git_repo_path
    if not os.path.exists(repo_path):
        raise FileNotFoundError(f"Git repo not found at {repo_path!r}. Set GIT_REPO_PATH in .env")
    return git.Repo(repo_path)


@tool
def git_diff_fetcher(branch: str) -> dict:
    """
    Fetch all modified files, diffs, and commit messages for a given git branch
    compared to the main branch.

    Use this during requirements analysis (Subtask 1.1) to understand what
    changed in the PR and identify which modules are affected.

    Args:
        branch: The feature/PR branch name to compare against main.

    Returns:
        Dict with keys:
          - changed_files: list of {path, change_type, lines_added, lines_removed}
          - diff_summary:  unified diff text (truncated to 8000 chars)
          - commits:       list of {hash, message, author, date} on this branch
    """
    try:
        repo = _get_repo()

        # Find the merge base between branch and main
        main_ref = "main" if "main" in [r.name for r in repo.references] else "master"
        branch_commit = repo.commit(branch)
        main_commit = repo.commit(main_ref)
        merge_base = repo.merge_base(branch_commit, main_commit)

        if not merge_base:
            raise ValueError(f"No common ancestor found between {branch} and {main_ref}")

        base = merge_base[0]
        diff_index = base.diff(branch_commit)

        changed_files = []
        for diff_item in diff_index:
            stats = diff_item.diff.decode("utf-8", errors="replace") if diff_item.diff else ""
            lines_added = stats.count("\n+") - stats.count("\n+++")
            lines_removed = stats.count("\n-") - stats.count("\n---")
            changed_files.append({
                "path": diff_item.a_path or diff_item.b_path,
                "change_type": diff_item.change_type,  # A=added, D=deleted, M=modified, R=renamed
                "lines_added": max(0, lines_added),
                "lines_removed": max(0, lines_removed),
            })

        # Full diff text (for detailed analysis)
        full_diff = repo.git.diff(str(base), branch, "--stat") + "\n\n"
        try:
            full_diff += repo.git.diff(str(base), branch, unified=3)
        except Exception:
            pass
        diff_summary = full_diff[:8000]  # truncate to avoid context overflow

        # Commits on this branch
        commits = []
        for commit in repo.iter_commits(f"{main_ref}..{branch}", max_count=20):
            commits.append({
                "hash": commit.hexsha[:8],
                "message": commit.message.strip(),
                "author": str(commit.author),
                "date": commit.committed_datetime.isoformat(),
            })

        return {
            "branch": branch,
            "base_commit": str(base)[:8],
            "changed_files": changed_files,
            "diff_summary": diff_summary,
            "commits": commits,
        }
    except Exception as exc:
        logger.error("git_diff_fetcher failed for branch %s: %s", branch, exc)
        return {"error": str(exc), "branch": branch}


@tool
def code_reader(file_path: str, start_line: int = 1, end_line: int = -1) -> str:
    """
    Read source code from the repository, with optional line range restriction.

    Use this before generating tests to understand the code under test:
    method signatures, dependencies, exception handling patterns.

    Args:
        file_path:  Path to the file relative to the repo root (e.g. "src/payment/PaymentService.java").
        start_line: First line to read (1-indexed). Defaults to 1 (start of file).
        end_line:   Last line to read. Use -1 to read to end of file.

    Returns:
        File content as a string with line numbers prefixed, or an error message.
    """
    try:
        s = get_settings()
        abs_path = Path(s.git_repo_path) / file_path

        if not abs_path.exists():
            return f"ERROR: File not found: {file_path}"

        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        start = max(0, start_line - 1)
        end = len(lines) if end_line == -1 else min(end_line, len(lines))

        numbered = [
            f"{i + start + 1:4d} | {line}"
            for i, line in enumerate(lines[start:end])
        ]
        return f"File: {file_path} (lines {start+1}-{end})\n" + "".join(numbered)

    except Exception as exc:
        logger.error("code_reader failed for %s: %s", file_path, exc)
        return f"ERROR reading {file_path}: {exc}"


@tool
def git_blame(file_path: str, line_number: int) -> dict:
    """
    Find who last modified a specific line in the source code and in which commit.

    Use this during failure analysis (Subtask 4.1) to identify the responsible
    commit and developer for a failing line of code.

    Args:
        file_path:   Path to the file relative to repo root.
        line_number: The specific line number to blame (1-indexed).

    Returns:
        Dict with: author, email, commit_hash, commit_message, commit_date, line_content.
    """
    try:
        repo = _get_repo()
        s = get_settings()
        abs_path = Path(s.git_repo_path) / file_path

        if not abs_path.exists():
            return {"error": f"File not found: {file_path}"}

        blame_output = repo.blame(repo.head.commit, str(abs_path))
        if not blame_output:
            return {"error": "blame returned empty output"}

        # blame_output is a list of (commit, list_of_lines) tuples
        current_line = 0
        for commit, lines in blame_output:
            for line in lines:
                current_line += 1
                if current_line == line_number:
                    return {
                        "author": commit.author.name,
                        "email": commit.author.email,
                        "commit_hash": commit.hexsha[:8],
                        "commit_message": commit.message.strip(),
                        "commit_date": commit.committed_datetime.isoformat(),
                        "line_content": line.decode("utf-8", errors="replace") if isinstance(line, bytes) else str(line),
                        "file_path": file_path,
                        "line_number": line_number,
                    }

        return {"error": f"Line {line_number} not found in {file_path} (file has {current_line} lines)"}

    except Exception as exc:
        logger.error("git_blame failed for %s:%d: %s", file_path, line_number, exc)
        return {"error": str(exc), "file_path": file_path, "line_number": line_number}


@tool
def codebase_scanner(pattern: str = "**/*.java", max_files: int = 50) -> list[dict]:
    """
    Scan the repository and list files matching a glob pattern.

    Use this during scope definition (Subtask 1.2) to discover which files exist
    and understand the module structure of the codebase.

    Args:
        pattern:   Glob pattern relative to repo root (e.g. "src/**/*.java", "**/*.py").
        max_files: Maximum number of files to return (defaults to 50).

    Returns:
        List of {path, size_bytes, last_modified} dicts.
    """
    try:
        s = get_settings()
        repo_root = Path(s.git_repo_path)

        matches = sorted(repo_root.glob(pattern))[:max_files]
        result = []
        for p in matches:
            try:
                stat = p.stat()
                result.append({
                    "path": str(p.relative_to(repo_root)),
                    "size_bytes": stat.st_size,
                    "last_modified": stat.st_mtime,
                })
            except OSError:
                continue

        return result
    except Exception as exc:
        logger.error("codebase_scanner failed with pattern %s: %s", pattern, exc)
        return [{"error": str(exc)}]
