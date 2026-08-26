"""
Cortex AI — Memory Module (cortex_memory.graph.memory_graph)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Authors:
    1. Parth Upadhya
    2. Devansh Chamoli

Low-level Neo4j persistence layer.

``MemoryGraph`` is the only class that knows about Cypher — every
other module calls its public methods rather than writing queries
directly.
"""

from __future__ import annotations

from neo4j import GraphDatabase


class MemoryGraph:
    """
    Thin wrapper around the Neo4j driver that handles upsert operations
    for ``Memory`` and ``Entity`` nodes.

    Parameters
    ----------
    uri : str
        Bolt URI for the Neo4j instance.
    username : str
        Neo4j username.
    password : str
        Neo4j password.
    """

    def __init__(self, uri: str, username: str, password: str) -> None:
        self.driver = GraphDatabase.driver(uri, auth=(username, password))

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert_memory(self, memory: dict) -> None:
        """
        Merge a ``Memory`` node by ``id`` and set all scalar properties.
        Each name in ``memory["related_entities"]`` is merged as an
        ``Entity`` node linked via ``:RELATED_TO``.

        Parameters
        ----------
        memory : dict
            Dictionary with keys: id, type, label, content, source,
            created_at, last_accessed, importance, stability, status,
            tags, embedding, related_entities.
        """
        query = """
        MERGE (m:Memory {id: $id})
        SET m += {
            type:          $type,
            label:         $label,
            content:       $content,
            source:        $source,
            created_at:    datetime($created_at),
            last_accessed: datetime($last_accessed),
            importance:    $importance,
            stability:     $stability,
            status:        $status,
            tags:          $tags,
            embedding:     $embedding
        }
        WITH m
        UNWIND $related_entities AS entity
        MERGE (e:Entity {name: entity})
        MERGE (m)-[:RELATED_TO]->(e)
        RETURN m.id AS id
        """
        with self.driver.session() as session:
            session.run(query, **memory)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying Neo4j driver connection."""
        self.driver.close()

    def __enter__(self) -> "MemoryGraph":
        return self

    def __exit__(self, *_) -> None:
        self.close()
