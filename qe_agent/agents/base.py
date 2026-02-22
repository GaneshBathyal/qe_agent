"""
Agent factory — build_langchain_agent().

Produces a LangChain AgentExecutor backed by a tool-calling LLM.
Every instructor/assistant in every ChatDevSubtask is built by this factory.

Supports:
  - Anthropic Claude (claude-sonnet-4-6, claude-opus-4-6)
  - OpenAI GPT-4o

The returned AgentExecutor accepts:
    agent.invoke({"input": str, "chat_history": list[BaseMessage]})
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import BaseTool

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)


def get_llm(
    temperature: float | None = None,
    model: str | None = None,
) -> Any:
    """
    Instantiate the configured LLM.

    Args:
        temperature: Override the global LLM temperature.
        model:       Override the global model name.

    Returns:
        A LangChain chat model instance.
    """
    s = get_settings()
    t = temperature if temperature is not None else s.llm_temperature
    m = model or s.llm_model

    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=m,
            temperature=t,
            max_tokens=s.llm_max_tokens,
            anthropic_api_key=s.anthropic_api_key,
        )
    elif s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=m,
            temperature=t,
            max_tokens=s.llm_max_tokens,
            openai_api_key=s.openai_api_key,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {s.llm_provider!r}. Use 'anthropic' or 'openai'.")


def build_langchain_agent(
    system_prompt: str,
    tools: list[BaseTool],
    llm: Any,
    agent_name: str = "agent",
    verbose: bool = False,
    max_iterations: int = 15,
    handle_parsing_errors: bool = True,
) -> AgentExecutor:
    """
    Build a tool-calling LangChain AgentExecutor.

    The prompt template includes:
      - system:          role + responsibilities + stability rules
      - chat_history:    running conversation (filled by ChatDevSubtask dialogue loop)
      - human:           current instruction
      - agent_scratchpad: tool call reasoning (managed by LangChain internals)

    Args:
        system_prompt:         Full system prompt (from config/prompts.py).
        tools:                 List of LangChain tools available to this agent.
        llm:                   Instantiated chat model.
        agent_name:            For logging identification.
        verbose:               Enable LangChain verbose tracing.
        max_iterations:        Max tool-call iterations per invocation.
        handle_parsing_errors: Return error string instead of raising on parse failures.

    Returns:
        Configured AgentExecutor ready for .invoke() calls.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    if tools:
        agent = create_tool_calling_agent(llm, tools, prompt)
    else:
        # No-tool agent: use a simpler chain (LLM only, no tool loop overhead)
        from langchain_core.runnables import RunnablePassthrough
        from langchain_core.output_parsers import StrOutputParser

        # Wrap as a minimal AgentExecutor-compatible object
        chain = prompt | llm | StrOutputParser()

        class _NoToolExecutor:
            """Thin wrapper to give a .invoke() interface matching AgentExecutor."""

            def __init__(self, chain, name: str) -> None:
                self._chain = chain
                self._name = name

            def invoke(self, inputs: dict, **kwargs) -> dict:
                result = self._chain.invoke({
                    "input": inputs.get("input", ""),
                    "chat_history": inputs.get("chat_history", []),
                    "agent_scratchpad": [],
                })
                return {"output": result}

        logger.debug("Agent %s has no tools — using no-tool chain.", agent_name)
        return _NoToolExecutor(chain, agent_name)  # type: ignore[return-value]

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=handle_parsing_errors,
        max_iterations=max_iterations,
        return_intermediate_steps=False,
    )

    logger.debug(
        "Built agent %s with %d tool(s): %s",
        agent_name,
        len(tools),
        [t.name for t in tools],
    )
    return executor
