"""
Cortex AI — Memory Module (cortex_memory.retrieval.retriever)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

Weighted semantic memory retrieval using Neo4j's native vector index.

``WeightedMemoryRetriever`` combines:
  - cosine similarity from the ``memory_embeddings`` vector index
  - importance weighting  (very_high → low)
  - stability weighting   (permanent → transient)
  - tag-match boosting    (query keywords vs. stored tags)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j import GraphDatabase

from cortex_memory.ingestion.ingestor import extract_query_tags

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from cortex_memory.config import CortexConfig

_VECTOR_INDEX_CYPHER = """
CREATE VECTOR INDEX memory_embeddings IF NOT EXISTS
FOR (m:Memory) ON (m.embedding)
OPTIONS {indexConfig: {
    `vector.dimensions`: 384,
    `vector.similarity_function`: 'cosine'
}}
"""

_SEARCH_CYPHER = """
CALL db.index.vector.queryNodes('memory_embeddings', $k, $embedding)
YIELD node, score
WITH node, score,
CASE node.importance
    WHEN 'very_high' THEN 1.5
    WHEN 'high'      THEN 1.2
    WHEN 'medium'    THEN 1.0
    WHEN 'low'       THEN 0.8
    ELSE 1.0
END AS importance_weight,
CASE node.stability
    WHEN 'permanent' THEN 1.3
    WHEN 'stable'    THEN 1.1
    WHEN 'transient' THEN 0.8
    ELSE 1.0
END AS stability_weight,
size([t IN node.tags WHERE t IN $query_tags]) AS tag_matches
OPTIONAL MATCH (node)-[:RELATED_TO]->(e:Entity)
WITH node, score, importance_weight, stability_weight, tag_matches,
     collect(e.name) AS entities
RETURN
    node.label    AS label,
    node.content  AS content,
    node.importance AS importance,
    node.tags     AS tags,
    entities      AS related_entities,
    score,
    importance_weight,
    stability_weight,
    tag_matches,
    round(
        score * importance_weight * stability_weight * (1 + (tag_matches * 0.1)),
        4
    ) AS weighted_score
ORDER BY weighted_score DESC
LIMIT $k
"""

_REINFORCE_CYPHER = """
MATCH (m:Memory {label: $label})
SET m.last_accessed = datetime(),
    m.stability = CASE
        WHEN m.stability = 'transient' THEN 'stable'
        ELSE m.stability END
RETURN m.label, m.stability
"""


class WeightedMemoryRetriever:
    """
    Retrieves top-k memories from Neo4j using weighted scoring.

    Parameters
    ----------
    config : CortexConfig
        Runtime config holding Neo4j credentials and thresholds.
    embedder : SentenceTransformer
        Embedding model instance.  A single shared instance should be
        passed in from ``CortexMemory`` to avoid loading the model twice.
    """

    def __init__(
        self,
        config: "CortexConfig",
        embedder: "SentenceTransformer",
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.driver = GraphDatabase.driver(
            config.neo4j_uri,
            auth=(config.neo4j_username, config.neo4j_password),
        )
        print(f"Connected to Neo4j at {config.neo4j_uri}")
        self._ensure_vector_index()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _ensure_vector_index(self) -> None:
        """Create the ``memory_embeddings`` vector index if absent."""
        with self.driver.session() as session:
            try:
                session.run(_VECTOR_INDEX_CYPHER)
                print("✅ Vector index 'memory_embeddings' verified or created.")
            except Exception as exc:
                print(f"⚠️  Vector index creation skipped: {exc}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search_weighted_memories(
        self,
        query_text: str,
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Embed *query_text*, run the weighted vector search, and return
        memories that exceed the configured score threshold.

        Parameters
        ----------
        query_text : str
            The user's query.
        top_k : int | None
            Override ``config.top_k`` for this call.

        Returns
        -------
        list[dict]
            Memories sorted by ``weighted_score`` descending.
        """
        k = top_k if top_k is not None else self.config.top_k
        embedding = self.embedder.encode(query_text).tolist()
        query_tags = extract_query_tags(query_text)
        threshold = self.config.score_threshold

        with self.driver.session() as session:
            results = session.run(
                _SEARCH_CYPHER,
                embedding=embedding,
                k=k,
                query_tags=query_tags,
            )
            memories = [r.data() for r in results]

        # Apply threshold — fall back to raw score if weighted_score not set
        filtered = (
            [m for m in memories if m.get("weighted_score", 0) >= threshold]
            or [m for m in memories if m.get("score", 0) >= threshold]
        )
        print(f"Retrieved {len(filtered)} memories above threshold {threshold}.")
        return filtered

    def reinforce_memory(self, label: str) -> None:
        """
        Refresh ``last_accessed`` and promote ``transient`` → ``stable``
        for the memory identified by *label*.

        Parameters
        ----------
        label : str
            The ``label`` property of the target ``Memory`` node.
        """
        with self.driver.session() as session:
            session.run(_REINFORCE_CYPHER, label=label)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying Neo4j driver connection."""
        self.driver.close()
        print("🔒 Retriever connection closed.")

    def __enter__(self) -> "WeightedMemoryRetriever":
        return self

    def __exit__(self, *_) -> None:
        self.close()
