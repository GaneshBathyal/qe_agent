"""
ChatDevSubtask — the fundamental ChatDev unit.

Formula:  Subtask Tj = τ(C(I, A))
Where:    C(I, A) = <I→A, A↝I> ↺   (dialogue loop until consensus)
          τ       = extraction function (distills dialogue → SubtaskSolution)

Two agents (Instructor + Assistant) conduct a structured bilateral dialogue.
Consensus requires BOTH a CAMEL_TASK_DONE signal AND an actual artifact.
Verbal agreement alone is not consensus.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from qe_agent.config.prompts import DIALOGUE_EXTRACTION_PROMPT, TASK_DONE_SIGNAL
from qe_agent.config.settings import get_settings
from qe_agent.core.state import SubtaskSolution

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Structured extraction schema ──────────────────────────────────────────────

class _DialogueExtraction(BaseModel):
    artifact: str
    summary: str
    key_decisions: list[str]
    clarifications_requested: list[str]


# ── Main class ────────────────────────────────────────────────────────────────

class ChatDevSubtask:
    """
    The fundamental ChatDev unit.

    Usage:
        subtask = ChatDevSubtask(
            subtask_name="2.1 Backend Tests",
            instructor_system_prompt=BACKEND_TEST_INSTRUCTOR,
            assistant_system_prompt=BACKEND_TEST_ASSISTANT,
            task_description="Generate unit tests for PaymentService.refund()",
            instructor_tools=[...],
            assistant_tools=[code_reader, test_template_fetcher, milvus_pattern_search],
            llm=get_llm(),
        )
        solution = subtask.run(context_from_previous="...")
    """

    def __init__(
        self,
        subtask_name: str,
        instructor_system_prompt: str,
        assistant_system_prompt: str,
        task_description: str,
        instructor_tools: list,
        assistant_tools: list,
        llm: Any,
        max_turns: int | None = None,
    ) -> None:
        self.subtask_name = subtask_name
        self.task_description = task_description
        self.max_turns = max_turns or settings.max_dialogue_turns
        self.llm = llm
        self.dialogue_history: list[dict] = []

        # Import here to avoid circular imports; agents depend on this module
        from qe_agent.agents.base import build_langchain_agent

        self.instructor = build_langchain_agent(
            system_prompt=instructor_system_prompt,
            tools=instructor_tools,
            llm=llm,
            agent_name=f"{subtask_name}::Instructor",
        )
        self.assistant = build_langchain_agent(
            system_prompt=assistant_system_prompt,
            tools=assistant_tools,
            llm=llm,
            agent_name=f"{subtask_name}::Assistant",
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, context_from_previous: str) -> SubtaskSolution:
        """
        Execute C(I, A) = <I→A, A↝I> ↺ and return τ(dialogue).

        Args:
            context_from_previous: Context block from PhaseBridge (or empty string for first subtask).

        Returns:
            SubtaskSolution with artifact, summary, key_decisions, etc.
        """
        logger.info("Starting subtask dialogue: %s", self.subtask_name)

        chat_history: list[BaseMessage] = []

        # ── Instructor opens ──────────────────────────────────────────────────
        opening_input = self._build_instructor_opening(context_from_previous)
        instruction = self._invoke_instructor(opening_input, chat_history)
        chat_history.append(HumanMessage(content=opening_input))
        chat_history.append(AIMessage(content=instruction))
        self._record("instructor", instruction)

        consensus_reached = False

        for turn in range(self.max_turns):
            logger.debug("Subtask %s — turn %d", self.subtask_name, turn + 1)

            # ── Assistant responds ────────────────────────────────────────────
            assistant_response = self._invoke_assistant(instruction, chat_history)
            chat_history.append(HumanMessage(content=instruction))
            chat_history.append(AIMessage(content=assistant_response))
            self._record("assistant", assistant_response)

            # ── Consensus check ───────────────────────────────────────────────
            if self._consensus_reached(instruction, assistant_response):
                logger.info("Consensus reached on subtask %s after %d turns", self.subtask_name, turn + 1)
                consensus_reached = True
                break

            # ── Instructor reviews ────────────────────────────────────────────
            review_input = self._build_instructor_review(assistant_response)
            instruction = self._invoke_instructor(review_input, chat_history)
            chat_history.append(HumanMessage(content=review_input))
            chat_history.append(AIMessage(content=instruction))
            self._record("instructor", instruction)

            # Break if instructor approved in review turn
            if TASK_DONE_SIGNAL in instruction or "approved" in instruction.lower():
                logger.info("Instructor approved on subtask %s at turn %d", self.subtask_name, turn + 1)
                consensus_reached = True
                break

        if not consensus_reached:
            logger.warning(
                "Subtask %s hit max_turns (%d) without consensus. Using best partial solution.",
                self.subtask_name,
                self.max_turns,
            )

        return self._extract_solution(consensus_reached)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_instructor_opening(self, context: str) -> str:
        return (
            f"Task: {self.task_description}\n\n"
            f"{context}\n\n"
            "Begin by giving the assistant their specific, actionable instructions for this subtask. "
            "Be concrete — specify exactly what to produce, which files to read, which patterns to follow."
        )

    def _build_instructor_review(self, assistant_response: str) -> str:
        return (
            f"Assistant's response:\n{assistant_response}\n\n"
            "Review this output against the task requirements. "
            "If complete and correct, approve it with the CAMEL_TASK_DONE signal. "
            "If not, give specific feedback on exactly what needs to change. "
            "Do NOT repeat your original instruction verbatim — refine it based on what is missing."
        )

    def _invoke_instructor(self, input_text: str, history: list[BaseMessage]) -> str:
        try:
            result = self.instructor.invoke({
                "input": input_text,
                "chat_history": history,
            })
            return result.get("output", str(result))
        except Exception as exc:
            logger.error("Instructor invocation failed on %s: %s", self.subtask_name, exc)
            return f"[Instructor error: {exc}]"

    def _invoke_assistant(self, input_text: str, history: list[BaseMessage]) -> str:
        try:
            result = self.assistant.invoke({
                "input": input_text,
                "chat_history": history,
            })
            return result.get("output", str(result))
        except Exception as exc:
            logger.error("Assistant invocation failed on %s: %s", self.subtask_name, exc)
            return f"[Assistant error: {exc}]"

    def _consensus_reached(self, instructor_msg: str, assistant_msg: str) -> bool:
        """
        Consensus = task_done_signal + actual artifact + no pending corrections.
        Verbal agreement alone ("Looks good!") is NOT consensus.
        """
        has_signal = TASK_DONE_SIGNAL in assistant_msg
        has_artifact = self._contains_artifact(assistant_msg)
        # Instructor should not be asking for corrections if consensus reached
        instructor_still_correcting = self._instructor_correcting(instructor_msg)
        return has_signal and has_artifact and not instructor_still_correcting

    def _contains_artifact(self, text: str) -> bool:
        """
        Detect the presence of a concrete deliverable:
        - code block (``` fenced)
        - JSON structure
        - substantial structured document (>300 chars with list markers)
        """
        has_code_block = "```" in text
        has_json = bool(re.search(r'\{[\s\S]{100,}\}', text))
        has_document = len(text) > 300 and any(
            marker in text for marker in ["##", "- ", "* ", "1.", "###"]
        )
        return has_code_block or has_json or has_document

    def _instructor_correcting(self, instructor_msg: str) -> bool:
        """Return True if the instructor is still asking for changes."""
        correction_signals = [
            "please fix", "needs to", "is missing", "should include",
            "does not", "incomplete", "add the", "update the",
        ]
        lower = instructor_msg.lower()
        return any(sig in lower for sig in correction_signals)

    def _record(self, role: str, content: str) -> None:
        self.dialogue_history.append({"role": role, "content": content})

    def _format_history_for_extraction(self) -> str:
        lines = []
        for entry in self.dialogue_history:
            role = entry["role"].upper()
            content = entry["content"]
            lines.append(f"[{role}]\n{content}\n")
        return "\n".join(lines)

    def _extract_last_artifact(self) -> str:
        """Return the last code block or substantial text from assistant turns."""
        for entry in reversed(self.dialogue_history):
            if entry["role"] == "assistant":
                text = entry["content"]
                # Prefer code blocks
                code_blocks = re.findall(r"```[\w]*\n([\s\S]*?)```", text)
                if code_blocks:
                    return "\n\n".join(code_blocks)
                # Fall back to full assistant message if it's substantial
                if len(text) > 200:
                    return text
        return ""

    def _extract_solution(self, consensus_reached: bool) -> SubtaskSolution:
        """
        τ function: distil the full dialogue into a structured SubtaskSolution.
        Uses LLM structured output for accurate extraction.
        """
        formatted = self._format_history_for_extraction()
        extraction_prompt = DIALOGUE_EXTRACTION_PROMPT.format(dialogue=formatted)

        try:
            structured_llm = self.llm.with_structured_output(_DialogueExtraction)
            extraction: _DialogueExtraction = structured_llm.invoke(extraction_prompt)

            artifact = extraction.artifact or self._extract_last_artifact()
            summary = extraction.summary
            key_decisions = extraction.key_decisions
            clarifications = extraction.clarifications_requested

        except Exception as exc:
            logger.warning("Structured extraction failed (%s), falling back to heuristic: %s", self.subtask_name, exc)
            artifact = self._extract_last_artifact()
            summary = f"Subtask {self.subtask_name} completed in {len(self.dialogue_history)} dialogue entries."
            key_decisions = []
            clarifications = []

        return SubtaskSolution(
            subtask_name=self.subtask_name,
            artifact=artifact,
            summary=summary,
            key_decisions=key_decisions,
            clarifications_requested=clarifications,
            dialogue_turns=len(self.dialogue_history),
            dialogue_history=self.dialogue_history,
            consensus_reached=consensus_reached,
        )
