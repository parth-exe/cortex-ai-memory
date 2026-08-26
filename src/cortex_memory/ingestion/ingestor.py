"""
Cortex AI — Memory Module (cortex_memory.ingestion.ingestor)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

Memory ingestion pipeline:

1. Ask the LLM whether the input is worth storing and, if so, extract
   structured metadata (label, type, stability, importance, entities).
2. Chunk the content text.
3. Embed each chunk with the shared SentenceTransformer.
4. Upsert each chunk as a ``Memory`` node in Neo4j via ``MemoryGraph``.
"""

from __future__ import annotations

import datetime
import json
import re
import textwrap
import uuid
from typing import TYPE_CHECKING

from langchain_groq import ChatGroq
from neo4j import GraphDatabase

from cortex_memory.graph.memory_graph import MemoryGraph
from cortex_memory.prompts.templates import MEMORY_INGESTOR_PROMPT

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from cortex_memory.config import CortexConfig


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """
    Split *text* into chunks of at most *max_chars* characters,
    respecting word boundaries.

    Parameters
    ----------
    text : str
        The text to split.
    max_chars : int
        Maximum width of each chunk in characters.

    Returns
    -------
    list[str]
        Non-empty stripped chunks.
    """
    chunks = textwrap.wrap(
        text, width=max_chars, break_long_words=False, replace_whitespace=False
    )
    return [c.strip() for c in chunks if c.strip()]


def extract_query_tags(query_text: str) -> list[str]:
    """
    Extract simple lowercase keyword tags from *query_text* for
    tag-boosting during retrieval.

    Removes common English stop-words and words shorter than 3 characters.

    Parameters
    ----------
    query_text : str
        Raw query string from the user.

    Returns
    -------
    list[str]
        Deduplicated list of keyword tags.
    """
    words = re.findall(r"\b[a-zA-Z]{3,}\b", query_text.lower())
    stop_words = {
        "what", "show", "were", "the", "and", "about", "did", "you",
        "tell", "any", "give", "during", "for",
    }
    return list(set(w for w in words if w not in stop_words))


def get_all_entities(uri: str, username: str, password: str) -> list[str]:
    """
    Fetch all ``Entity`` node names from Neo4j.

    Parameters
    ----------
    uri, username, password : str
        Neo4j connection parameters.

    Returns
    -------
    list[str]
        Names of all entities currently in the graph.
    """
    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        with driver.session() as session:
            results = session.run("MATCH (e:Entity) RETURN e.name AS name")
            return [record["name"] for record in results]
    finally:
        driver.close()


# ---------------------------------------------------------------------------
# Core ingestion
# ---------------------------------------------------------------------------


def generate_memory_ingestion_payload(
    user_input: str,
    llm: ChatGroq,
    entities: list[str],
) -> dict | None:
    """
    Ask the LLM to decide whether *user_input* should be stored and,
    if so, return the structured metadata dictionary.

    Parameters
    ----------
    user_input : str
        Text to evaluate for ingestion.
    llm : ChatGroq
        Pre-built LLM client.
    entities : list[str]
        Existing entity names in the graph (provided to the LLM as
        context to avoid creating unnecessary duplicates).

    Returns
    -------
    dict | None
        Parsed JSON payload if ingestion is warranted, else ``None``.
    """
    prompt = MEMORY_INGESTOR_PROMPT.format(
        entities=entities, user_input=user_input
    )
    resp = llm.invoke([{"role": "user", "content": prompt}])
    content = resp.content.strip()

    if content == "NO_INGESTION_NEEDED":
        return None

    return json.loads(content)


def ingest_text_to_memory_graph(
    input_text: str,
    config: "CortexConfig",
    llm: ChatGroq,
    embedder: "SentenceTransformer",
    *,
    source: str = "upload",
    tags: list[str] | None = None,
) -> bool:
    """
    Full ingestion pipeline: LLM evaluation → chunking → embedding → Neo4j upsert.

    Parameters
    ----------
    input_text : str
        Raw text to evaluate and potentially store.
    config : CortexConfig
        Runtime configuration (Neo4j credentials, chunking settings).
    llm : ChatGroq
        Pre-built LLM client for the ingestion prompt.
    embedder : SentenceTransformer
        Embedding model instance.
    source : str
        Tag indicating where the memory originated (e.g. ``"upload"``,
        ``"assistant_chat"``).
    tags : list[str] | None
        Additional keyword tags to attach to the memory nodes.

    Returns
    -------
    bool
        ``True`` if at least one chunk was ingested, ``False`` otherwise.
    """
    entities = get_all_entities(
        config.neo4j_uri, config.neo4j_username, config.neo4j_password
    )
    payload = generate_memory_ingestion_payload(input_text, llm, entities)

    if payload is None:
        print("❌ Ingestion not needed based on the input.")
        return False

    print("✅ Ingestion parameters generated:", payload)

    label = payload.get("label", "Untitled")
    text = payload.get("content", input_text)
    related_entities: list[str] = payload.get("related_entities") or []
    stability: str = payload.get("stability", "transient")
    importance: str = payload.get("importance", "medium")
    memory_type: str = payload.get("type", "context")
    tags = tags or []

    chunks = chunk_text(text, max_chars=config.chunk_max_chars)
    now = datetime.datetime.utcnow().isoformat() + "Z"

    with MemoryGraph(config.neo4j_uri, config.neo4j_username, config.neo4j_password) as graph:
        for chunk in chunks:
            embedding = embedder.encode(chunk).tolist()
            memory = {
                "id": str(uuid.uuid4()),
                "type": memory_type,
                "label": label,
                "content": chunk,
                "source": source,
                "created_at": now,
                "last_accessed": now,
                "stability": stability,
                "status": "active",
                "tags": tags,
                "embedding": embedding,
                "related_entities": related_entities,
                "importance": importance,
            }
            graph.upsert_memory(memory)
            print(f"  Ingested: {memory['label']} | Importance: {memory['importance']}")

    return True
