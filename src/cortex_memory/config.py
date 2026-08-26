"""
Cortex AI — Memory Module (cortex_memory.config)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

Centralised configuration for the Cortex Memory package.

All runtime parameters live here so no individual module ever
calls os.getenv() directly.  Construct with CortexConfig.from_env()
to pull values from a .env file, or pass them explicitly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass
class CortexConfig:
    """
    Holds every tunable parameter for the Cortex Memory system.

    Parameters
    ----------
    neo4j_uri : str
        Bolt URI for the Neo4j instance (e.g. ``bolt://localhost:7687``).
    neo4j_username : str
        Neo4j username (default: ``"neo4j"``).
    neo4j_password : str
        Neo4j password.
    groq_api_key : str
        API key for Groq.
    model : str
        LLM model name served by Groq (default: ``"openai/gpt-oss-20b"``).
    embedder_model : str
        SentenceTransformer model name (default: ``"all-MiniLM-L6-v2"``).
    top_k : int
        Number of candidate memories fetched from the vector index
        before weighted re-ranking (default: 5).
    score_threshold : float
        Minimum weighted score a memory must achieve to be returned
        (default: 0.65).
    chunk_max_chars : int
        Maximum character width for text chunking (default: 400).
    """

    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    groq_api_key: str

    # --- LLM ---
    model: str = "openai/gpt-oss-20b"

    # --- Embedder ---
    embedder_model: str = "all-MiniLM-L6-v2"

    # --- Retrieval ---
    top_k: int = 5
    score_threshold: float = 0.65

    # --- Ingestion ---
    chunk_max_chars: int = 400

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls, dotenv_path: str | None = None) -> "CortexConfig":
        """
        Build a ``CortexConfig`` from environment variables.

        Loads a ``.env`` file if present (or from *dotenv_path* if given).
        Required env vars:
          - ``NEO4J_URI``
          - ``NEO4J_PASSWORD``
          - ``GROQ_API_KEY``

        Optional env vars (have sensible defaults):
          - ``NEO4J_USERNAME`` (default ``"neo4j"``)
          - ``CORTEX_MODEL``
          - ``CORTEX_EMBEDDER``
          - ``CORTEX_TOP_K``
          - ``CORTEX_SCORE_THRESHOLD``
          - ``CORTEX_CHUNK_MAX_CHARS``
        """
        load_dotenv(dotenv_path=dotenv_path)

        neo4j_uri = os.getenv("NEO4J_URI", "")
        neo4j_username = os.getenv("NEO4J_USERNAME", "neo4j")
        neo4j_password = os.getenv("NEO4J_PASSWORD", "")
        groq_api_key = os.getenv("GROQ_API_KEY", "")

        if not neo4j_uri:
            raise EnvironmentError("NEO4J_URI is not set in environment.")
        if not neo4j_password:
            raise EnvironmentError("NEO4J_PASSWORD is not set in environment.")
        if not groq_api_key:
            raise EnvironmentError("GROQ_API_KEY is not set in environment.")

        return cls(
            neo4j_uri=neo4j_uri,
            neo4j_username=neo4j_username,
            neo4j_password=neo4j_password,
            groq_api_key=groq_api_key,
            model=os.getenv("CORTEX_MODEL", "openai/gpt-oss-20b"),
            embedder_model=os.getenv("CORTEX_EMBEDDER", "all-MiniLM-L6-v2"),
            top_k=int(os.getenv("CORTEX_TOP_K", "5")),
            score_threshold=float(os.getenv("CORTEX_SCORE_THRESHOLD", "0.65")),
            chunk_max_chars=int(os.getenv("CORTEX_CHUNK_MAX_CHARS", "400")),
        )
