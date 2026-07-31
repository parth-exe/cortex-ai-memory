import json
from langchain_groq import ChatGroq
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os, re
import datetime
import uuid
import textwrap
from src.memory_graph import MemoryGraph
from src.helper_func import extract_query_tags

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

class WeightedMemoryRetriever:
    """
    Retrieves top-k memories from Neo4j using weighted scoring:
    """

    def __init__(self, embedder, uri=NEO4J_URI, username=NEO4J_USERNAME, password=NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.embedder = embedder
        print(f"Connected to Neo4j at {uri}")

        with self.driver.session() as session:
            try:
                session.run("""
                CALL db.index.vector.createNodeIndex(
                    'memory_embeddings', 'Memory', 'embedding', 384, 'cosine'
                )
                """)
                print("✅ Vector index 'memory_embeddings' verified or created.")
            except Exception as e:
                if "already exists" in str(e):
                    print("Vector index already exists.")
                else:
                    print("Index creation skipped:", e)

    def search_weighted_memories(self, query_text, top_k=5):
        """
        Performs semantic + weighted retrieval.
        """
        embedding = self.embedder.encode(query_text).tolist()
        query_tags = extract_query_tags(query_text)

        cypher = """
        CALL db.index.vector.queryNodes('memory_embeddings', $k, $embedding)
        YIELD node, score
        WITH node, score,
        CASE node.importance
            WHEN 'very_high' THEN 1.5
            WHEN 'high' THEN 1.2
            WHEN 'medium' THEN 1.0
            WHEN 'low' THEN 0.8
            ELSE 1.0
        END AS importance_weight,
        CASE node.stability
            WHEN 'permanent' THEN 1.3
            WHEN 'stable' THEN 1.1
            WHEN 'transient' THEN 0.8
            ELSE 1.0
        END AS stability_weight,
        size([t IN node.tags WHERE t IN $query_tags]) AS tag_matches
        OPTIONAL MATCH (node)-[:RELATED_TO]->(e:Entity)
        WITH node, score, importance_weight, stability_weight, tag_matches, collect(e.name) AS entities
        RETURN node.label AS label,
               node.content AS content,
               node.importance AS importance,
               node.tags AS tags,
               entities AS related_entities,
               score,
               importance_weight,
               stability_weight,
               tag_matches,
               round(score * importance_weight * stability_weight * (1 + (tag_matches * 0.1)), 4) AS weighted_score
        ORDER BY weighted_score DESC
        LIMIT $k;
        """

        with self.driver.session() as session:
            results = session.run(cypher, embedding=embedding, k=top_k, query_tags=query_tags)
            memories = [r.data() for r in results]
        # if memory score is less than 0.60, consider it not relevant
        memories = [m for m in memories if m['weighted_score'] >= 0.65] or [m for m in memories if m['score'] >= 0.65]
        print(f"Memories: {memories}")
        return memories

    def reinforce_memory(self, label):
        """
        Update 'last_accessed' and promote stability if recalled often.
        """
        query = """
        MATCH (m:Memory {label: $label})
        SET m.last_accessed = datetime(),
            m.stability = CASE
                WHEN m.stability = 'transient' THEN 'stable'
                ELSE m.stability END
        RETURN m.label, m.stability
        """
        with self.driver.session() as session:
            session.run(query, label=label)

    def close(self):
        self.driver.close()
        print("🔒 Connection closed.")
