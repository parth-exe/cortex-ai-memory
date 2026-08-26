"""
Cortex AI — Memory Module (cortex_memory.agent)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

``CortexMemory`` — the single public class that orchestrates the full
retrieval-augmented memory pipeline.

Typical usage::

    from cortex_memory import CortexMemory

    memory = CortexMemory.from_env()
    response = memory.chat("What do I know about my Japan trip?")
    memory.ingest("User booked flights to Tokyo for next March.")
    memory.close()

Or as a context manager::

    with CortexMemory.from_env() as memory:
        response = memory.chat("Remind me about my diet goals.")
        memory.ingest("User has decided to go vegan starting Monday.")
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sentence_transformers import SentenceTransformer

from cortex_memory.config import CortexConfig
from cortex_memory.ingestion.ingestor import ingest_text_to_memory_graph
from cortex_memory.llm.chat import build_llm_client, chat_with_assistant
from cortex_memory.retrieval.retriever import WeightedMemoryRetriever


class CortexMemory:
    """
    High-level orchestrator for the Cortex Memory system.

    Manages the lifecycle of the LLM client, embedder, and Neo4j
    retriever so callers don't need to wire them up manually.

    Parameters
    ----------
    config : CortexConfig
        Runtime configuration.  Build one with ``CortexConfig.from_env()``
        or pass values explicitly.
    embedder : SentenceTransformer | None
        Optional pre-loaded embedding model.  If ``None``, one is
        instantiated from ``config.embedder_model``.
    """

    def __init__(
        self,
        config: CortexConfig,
        embedder: SentenceTransformer | None = None,
    ) -> None:
        self.config = config

        # --- shared embedder (loaded once) ---
        self._embedder: SentenceTransformer = (
            embedder
            if embedder is not None
            else SentenceTransformer(config.embedder_model)
        )

        # --- LLM client ---
        self._llm = build_llm_client(config)

        # --- Neo4j retriever ---
        self._retriever = WeightedMemoryRetriever(
            config=config, embedder=self._embedder
        )

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------

    @classmethod
    def from_env(
        cls,
        dotenv_path: str | None = None,
        embedder: SentenceTransformer | None = None,
    ) -> "CortexMemory":
        """
        Convenience factory that reads configuration from environment
        variables (and an optional ``.env`` file).

        Parameters
        ----------
        dotenv_path : str | None
            Path to a custom ``.env`` file.  Defaults to the project root.
        embedder : SentenceTransformer | None
            Bring-your-own embedder (useful when you already have one
            loaded in the parent application).

        Returns
        -------
        CortexMemory
        """
        config = CortexConfig.from_env(dotenv_path=dotenv_path)
        return cls(config=config, embedder=embedder)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def chat(
        self,
        user_input: str,
        *,
        chat_history: list[dict] | None = None,
        top_k: int | None = None,
        auto_ingest: bool = True,
    ) -> str:
        """
        Retrieve relevant memories, generate an LLM response, optionally
        ingest the user's message, and reinforce retrieved memories.

        Parameters
        ----------
        user_input : str
            The user's message.
        chat_history : list[dict] | None
            Prior conversation turns for multi-turn context.
        top_k : int | None
            Override the number of memories to retrieve for this call.
        auto_ingest : bool
            Whether to automatically attempt to ingest the user's message
            after generating a response (default: ``True``).

        Returns
        -------
        str
            The assistant's response.
        """
        # 1. Retrieve
        results = self._retriever.search_weighted_memories(user_input, top_k=top_k)
        memories = [r["content"] for r in results]

        # 2. Generate response
        response = chat_with_assistant(
            user_input,
            self._llm,
            chat_history=chat_history,
            memories=memories,
        )

        # 3. Optionally ingest the query
        if auto_ingest:
            self.ingest(user_input, source="assistant_chat")

        # 4. Reinforce retrieved memories
        for result in results:
            self._retriever.reinforce_memory(result["label"])

        return response

    def ingest(
        self,
        text: str,
        *,
        source: str = "upload",
        tags: list[str] | None = None,
    ) -> bool:
        """
        Evaluate *text* and persist it to the memory graph if worthy.

        Parameters
        ----------
        text : str
            Raw text to evaluate.
        source : str
            Provenance tag (e.g. ``"upload"``, ``"assistant_chat"``).
        tags : list[str] | None
            Additional keyword tags to attach to the stored memory nodes.

        Returns
        -------
        bool
            ``True`` if at least one chunk was ingested.
        """
        return ingest_text_to_memory_graph(
            text,
            config=self.config,
            llm=self._llm,
            embedder=self._embedder,
            source=source,
            tags=tags,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Perform a raw weighted memory search without chat or ingestion.

        Parameters
        ----------
        query : str
            The search query.
        top_k : int | None
            Number of results to retrieve.

        Returns
        -------
        list[dict]
            Memory records sorted by weighted score.
        """
        return self._retriever.search_weighted_memories(query, top_k=top_k)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release Neo4j driver connections."""
        self._retriever.close()

    def __enter__(self) -> "CortexMemory":
        return self

    def __exit__(self, *_) -> None:
        self.close()
