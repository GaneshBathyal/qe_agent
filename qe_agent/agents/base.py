"""
Agent factory — build_langchain_agent().

Uses langgraph.prebuilt.create_react_agent (modern replacement for the deprecated
AgentExecutor) for tool-calling agents, and a plain LCEL chain for no-tool agents.

Every instructor/assistant in every ChatDevSubtask is built by this factory.

Supports:
  - Anthropic Claude (claude-sonnet-4-6, claude-opus-4-6)
  - OpenAI GPT-4o

The returned wrapper accepts:
    agent.invoke({"input": str, "chat_history": list[BaseMessage]})
and returns:
    {"output": str}
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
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
        raise ValueError(
            f"Unsupported LLM provider: {s.llm_provider!r}. Use 'anthropic' or 'openai'."
        )


class _ReactAgentWrapper:
    """
    Wraps a LangGraph ReAct agent with a simple dict-based invoke interface.

    Input:  {"input": str, "chat_history": list[BaseMessage]}
    Output: {"output": str}
    """

    def __init__(self, graph: Any, name: str) -> None:
        self._graph = graph
        self._name = name

    def invoke(self, inputs: dict, **kwargs) -> dict:
        input_text = inputs.get("input", "")
        chat_history: list[BaseMessage] = inputs.get("chat_history", [])

        messages: list[BaseMessage] = list(chat_history)
        messages.append(HumanMessage(content=input_text))

        result = self._graph.invoke({"messages": messages})

        # Extract the last AI message from the final state
        ai_messages = [
            m for m in result.get("messages", [])
            if isinstance(m, AIMessage)
        ]
        output = ai_messages[-1].content if ai_messages else ""
        return {"output": output}


class _NoToolWrapper:
    """
    Thin LCEL chain wrapper for no-tool agents.

    Input:  {"input": str, "chat_history": list[BaseMessage]}
    Output: {"output": str}
    """

    def __init__(self, chain: Any, name: str) -> None:
        self._chain = chain
        self._name = name

    def invoke(self, inputs: dict, **kwargs) -> dict:
        result = self._chain.invoke({
            "input": inputs.get("input", ""),
            "chat_history": inputs.get("chat_history", []),
            "agent_scratchpad": [],
        })
        return {"output": result}


def build_langchain_agent(
    system_prompt: str,
    tools: list[BaseTool],
    llm: Any,
    agent_name: str = "agent",
    verbose: bool = False,
    max_iterations: int = 15,
    handle_parsing_errors: bool = True,
) -> _ReactAgentWrapper | _NoToolWrapper:
    """
    Build a tool-calling agent backed by LangGraph's create_react_agent,
    or a plain LCEL chain when no tools are provided.

    Args:
        system_prompt:         Full system prompt (from config/prompts.py).
        tools:                 List of LangChain tools available to this agent.
        llm:                   Instantiated chat model.
        agent_name:            For logging identification.
        verbose:               Unused — retained for API compatibility.
        max_iterations:        Max tool-call iterations (passed to create_react_agent).
        handle_parsing_errors: Unused — LangGraph handles this internally.

    Returns:
        Wrapper with .invoke({"input": str, "chat_history": [...]}) → {"output": str}.
    """
    if not tools:
        # No-tool agent: plain prompt → LLM → string
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        chain = prompt | llm | StrOutputParser()
        logger.debug("Agent %s has no tools — using no-tool chain.", agent_name)
        return _NoToolWrapper(chain, agent_name)

    # Tool-calling agent: LangGraph ReAct agent
    from langgraph.prebuilt import create_react_agent

    graph = create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=system_prompt,
    )

    logger.debug(
        "Built agent %s with %d tool(s): %s",
        agent_name,
        len(tools),
        [t.name for t in tools],
    )
    return _ReactAgentWrapper(graph, agent_name)
