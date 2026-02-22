"""
PhaseBridge — converts a SubtaskSolution into the opening context for the next subtask.

The key insight: we pass REASONING (key_decisions) alongside the artifact,
not just the artifact itself. This prevents downstream agents from re-deriving
or contradicting decisions already locked in.
"""

from __future__ import annotations

from qe_agent.core.state import SubtaskSolution


class PhaseBridge:
    """
    Serialises a SubtaskSolution into a human-readable context block
    that the next subtask's Instructor will use to open the dialogue.
    """

    def build_context(
        self,
        solution: SubtaskSolution,
        next_subtask_name: str,
    ) -> str:
        """
        Build the opening context string for the next subtask.

        Args:
            solution:           The completed SubtaskSolution from the previous subtask.
            next_subtask_name:  Name/description of the upcoming subtask.

        Returns:
            A formatted context block ready to prepend to the next subtask's task_description.
        """
        decisions_block = (
            "\n".join(f"  - {d}" for d in solution.key_decisions)
            if solution.key_decisions
            else "  (none recorded)"
        )

        clarifications_block = (
            "\n".join(f"  - {c}" for c in solution.clarifications_requested)
            if solution.clarifications_requested
            else "  (none)"
        )

        consensus_note = (
            ""
            if solution.consensus_reached
            else "\n⚠️  NOTE: Previous subtask hit max dialogue turns without full consensus. "
                 "Use the best available partial output below, but flag any gaps.\n"
        )

        return (
            f"{'='*60}\n"
            f"CONTEXT FROM PREVIOUS SUBTASK: {solution.subtask_name}\n"
            f"{'='*60}\n"
            f"{consensus_note}"
            f"\nWHAT WAS PRODUCED:\n"
            f"{solution.artifact}\n"
            f"\nSUMMARY:\n"
            f"{solution.summary}\n"
            f"\nKEY DECISIONS MADE (do not contradict these downstream):\n"
            f"{decisions_block}\n"
            f"\nCLARIFICATIONS THAT WERE NEEDED:\n"
            f"{clarifications_block}\n"
            f"\n{'='*60}\n"
            f"YOUR TASK: {next_subtask_name}\n"
            f"Build on the above context. Do not re-derive decisions already made.\n"
            f"{'='*60}\n"
        )

    def build_multi_context(
        self,
        solutions: dict[str, SubtaskSolution],
        next_subtask_name: str,
        include_subtasks: list[str],
    ) -> str:
        """
        Build context from MULTIPLE previous subtasks (useful when a subtask
        depends on more than one predecessor, e.g. test review needs all generated suites).

        Args:
            solutions:         All accumulated solutions so far.
            next_subtask_name: Name of the upcoming subtask.
            include_subtasks:  Keys from solutions to include.

        Returns:
            Combined context block.
        """
        blocks = []
        for key in include_subtasks:
            if key in solutions:
                sol = solutions[key]
                blocks.append(
                    f"--- From {sol.subtask_name} ---\n"
                    f"Summary: {sol.summary}\n"
                    f"Key Decisions:\n"
                    + "\n".join(f"  - {d}" for d in sol.key_decisions)
                    + f"\nArtifact (excerpt):\n{sol.artifact[:2000]}\n"
                )

        combined = "\n\n".join(blocks) if blocks else "(No prior context available)"

        return (
            f"{'='*60}\n"
            f"COMBINED CONTEXT FROM PREVIOUS SUBTASKS\n"
            f"{'='*60}\n"
            f"{combined}\n"
            f"\n{'='*60}\n"
            f"YOUR TASK: {next_subtask_name}\n"
            f"{'='*60}\n"
        )
