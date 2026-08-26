"""
Cortex AI — Memory Module (cortex_memory.llm.chat)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

LLM client initialisation and the ``chat_with_assistant`` helper.

Groq is the only supported provider in v1.  The client is lazily
instantiated the first time it is needed, so importing this module
does NOT require ``GROQ_API_KEY`` to be set at import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_groq import ChatGroq

from cortex_memory.prompts.templates import SYSTEM_PROMPT

if TYPE_CHECKING:
    from cortex_memory.config import CortexConfig


def build_llm_client(config: "CortexConfig") -> ChatGroq:
    """
    Instantiate a ``ChatGroq`` client from *config*.

    Parameters
    ----------
    config : CortexConfig
        Runtime configuration containing ``model`` and ``groq_api_key``.

    Returns
    -------
    ChatGroq
    """
    return ChatGroq(model=config.model, api_key=config.groq_api_key)


def chat_with_assistant(
    user_input: str,
    llm: ChatGroq,
    *,
    chat_history: list[dict] | None = None,
    memories: list[str] | None = None,
) -> str:
    """
    Send *user_input* to the LLM, optionally prepending *memories* as
    context and injecting *chat_history* for multi-turn conversations.

    Parameters
    ----------
    user_input : str
        The user's message.
    llm : ChatGroq
        A pre-built ``ChatGroq`` instance.
    chat_history : list[dict] | None
        Prior conversation messages in ``{"role": ..., "content": ...}``
        format.  Injected before the current user message.
    memories : list[str] | None
        Retrieved memory strings to inject as context.

    Returns
    -------
    str
        The assistant's reply.
    """
    messages: list = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        messages.extend(chat_history)

    memory_context = "\n".join(memories) if memories else "No relevant memories found."
    messages.append(
        {
            "role": "user",
            "content": (
                f"Memory Context from Agent:\n{memory_context}\n\n"
                f"User Input: {user_input}"
            ),
        }
    )

    resp = llm.invoke(messages)
    return resp.content
